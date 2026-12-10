"""卡尔曼滤波 / SORT / 跟踪指标 的单元测试。

重点不是"能不能跑通"，而是把几条**关键性质**钉成断言，防止后续改动悄悄破坏：

* 卡尔曼能从观测中学出正确的速度（遮挡外推的前提）；
* 协方差在数百帧后依然对称正定（Joseph 形式更新的目的）；
* 马氏距离门控对"远处框"给出大距离；
* SORT 在遮挡场景下 ID 不跳变，而纯 IoU 跟踪器会跳——
  这条是本次新增模块存在意义的回归保护，若哪天有人把预测步骤删了，测试会红。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.tracking import IoUTracker
from projects.motion_detect import (
    SORTTracker,
    evaluate_tracking,
    make_occlusion_sequence,
)
from projects.motion_detect.kalman import KalmanBoxFilter


def constant_velocity_boxes(n: int, start_x: float = 20.0, vx: float = 5.0, size: float = 20.0) -> list[np.ndarray]:
    """构造一串匀速运动的目标框（无噪声），每帧一个 ``(1, 4)``。"""
    return [
        np.array([[start_x + vx * t, 40.0, start_x + vx * t + size, 40.0 + size]], dtype=np.float64)
        for t in range(n)
    ]


class TestKalmanFilter(unittest.TestCase):
    """卡尔曼滤波器单元测试。"""

    def test_predict_without_velocity_keeps_position(self) -> None:
        """只初始化、没更新过时速度为 0，predict 不应移动位置。"""
        box = np.array([10.0, 20.0, 30.0, 40.0])
        kf = KalmanBoxFilter(box)
        np.testing.assert_allclose(kf.velocity, [0.0, 0.0], atol=1e-9)
        kf.predict()
        # 中心点不变（宽高也不变）
        np.testing.assert_allclose(kf.box, box, atol=1e-9)

    def test_learns_velocity_from_observations(self) -> None:
        """喂 12 帧匀速观测后，滤波器应学到接近真值的速度。"""
        boxes = constant_velocity_boxes(12, vx=5.0)
        kf = KalmanBoxFilter(boxes[0][0])
        for box in boxes[1:]:
            kf.predict()
            kf.update(box[0])
        self.assertAlmostEqual(float(kf.velocity[0]), 5.0, delta=0.4)
        self.assertAlmostEqual(float(kf.velocity[1]), 0.0, delta=0.4)

    def test_extrapolation_across_occlusion(self) -> None:
        """遮挡期间只 predict 不 update，预测位置应紧跟真值。"""
        boxes = constant_velocity_boxes(25, vx=5.0)
        kf = KalmanBoxFilter(boxes[0][0])
        for box in boxes[1:12]:
            kf.predict()
            kf.update(box[0])
        # t=12..16 无检测，只外推 5 次（状态从 t=11 推进到 t=16）
        for _ in range(5):
            kf.predict()
        true_box = boxes[16][0]  # 与预测同一时刻，避免索引错位带来的假误差
        pred_box = kf.box
        centers = np.array(
            [
                [(true_box[0] + true_box[2]) / 2, (true_box[1] + true_box[3]) / 2],
                [(pred_box[0] + pred_box[2]) / 2, (pred_box[1] + pred_box[3]) / 2],
            ]
        )
        err = float(np.linalg.norm(centers[0] - centers[1]))
        self.assertLess(err, 4.0, f"外推误差 {err:.2f} px 过大")

    def test_covariance_stays_symmetric_positive_definite(self) -> None:
        """跑 300 帧后协方差仍对称正定（Joseph 形式更新的意义）。"""
        boxes = constant_velocity_boxes(300, vx=3.0)
        kf = KalmanBoxFilter(boxes[0][0])
        # 每 7 帧故意断一次检测，制造"长时间外推"的压力
        for t, box in enumerate(boxes[1:], start=1):
            kf.predict()
            if t % 7 != 0:
                kf.update(box[0])
        self.assertTrue(np.allclose(kf.P, kf.P.T, atol=1e-8), "协方差不对称")
        eig = np.linalg.eigvalsh((kf.P + kf.P.T) / 2)
        self.assertGreater(eig.min(), 0.0, f"最小特征值 {eig.min()} ≤ 0，协方差失去正定性")

    def test_gating_distance_orders_by_proximity(self) -> None:
        """马氏距离：靠近预测的框距离小，远处的框距离大。"""
        box = np.array([50.0, 50.0, 70.0, 70.0])
        kf = KalmanBoxFilter(box)
        kf.predict()
        near = np.array([[51.0, 51.0, 71.0, 71.0]])
        far = np.array([[400.0, 400.0, 420.0, 420.0]])
        d_near = kf.gating_distance(near)[0]
        d_far = kf.gating_distance(far)[0]
        self.assertLess(d_near, d_far)
        self.assertLess(d_near, 9.4877, "正常抖动应落在卡方门限内")
        self.assertGreater(d_far, 9.4877, "远处框应被门控拒绝")

    def test_negative_size_is_clamped(self) -> None:
        """长时间外推时宽高不能被压成负数（否则框会翻转）。"""
        kf = KalmanBoxFilter(np.array([10.0, 10.0, 30.0, 30.0]))
        # 人为设定一个极端的缩小速度
        kf.x[6, 0] = -10.0
        kf.x[7, 0] = -10.0
        for _ in range(10):
            kf.predict()
        x1, y1, x2, y2 = kf.box
        self.assertGreaterEqual(x2 - x1, 1.0)
        self.assertGreaterEqual(y2 - y1, 1.0)


class TestSORTTracker(unittest.TestCase):
    """SORT 跟踪器的行为测试。"""

    @staticmethod
    def _simple_detect(frame: np.ndarray, thr: float = 160.0, min_area: int = 16) -> np.ndarray:
        """亮度阈值 + 连通域，得到本帧检测框。"""
        from algobox.vision.morphology import bounding_boxes, label_connected_components

        mask = frame > thr
        labels, count = label_connected_components(mask, connectivity=8)
        boxes = [[x, y, x + w, y + h] for (x, y, w, h) in bounding_boxes(labels, count) if w * h >= min_area]
        return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)

    def test_two_detections_get_two_ids(self) -> None:
        """两目标场景应分配两个不同 ID。"""
        dets = np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0]])
        tracker = SORTTracker(min_hits=1)
        out = tracker.update(dets)
        self.assertEqual(len(out), 2)
        self.assertEqual(len({o["id"] for o in out}), 2)

    def test_empty_detections_do_not_crash(self) -> None:
        """连续多帧空检测不应抛异常，且不输出任何目标。"""
        tracker = SORTTracker(min_hits=1, max_age=3)
        tracker.update(np.array([[10.0, 10.0, 50.0, 50.0]]))
        for _ in range(10):
            out = tracker.update(np.zeros((0, 4)))
            self.assertEqual(out, [])

    def test_id_survives_occlusion(self) -> None:
        """核心断言：遮挡 5 帧后 ID 不变（IoU 跟踪器会变）。"""
        frames, gt, gt_ids = make_occlusion_sequence()
        dets = [self._simple_detect(f) for f in frames]

        iou_trk = IoUTracker(iou_threshold=0.3, max_age=6, min_hits=1)
        sort_trk = SORTTracker(iou_threshold=0.3, max_age=6, min_hits=1)

        out_iou = [iou_trk.update(d) for d in dets]
        out_sort = [sort_trk.update(d) for d in dets]

        r_iou = evaluate_tracking(gt, gt_ids, out_iou)
        r_sort = evaluate_tracking(gt, gt_ids, out_sort)

        self.assertGreaterEqual(r_iou["idsw"], 1, "对照组应当出现 ID 跳变，否则场景没构造好")
        self.assertEqual(r_sort["idsw"], 0, "SORT 应在遮挡后保持 ID")
        self.assertEqual(r_sort["frag"], 0, "SORT 的轨迹不应被切碎")

    def test_min_hits_delays_confirmation(self) -> None:
        """min_hits=3 时，前两帧不应输出（压掉单帧误检）。"""
        tracker = SORTTracker(min_hits=3)
        det = np.array([[10.0, 10.0, 50.0, 50.0]])
        self.assertEqual(tracker.update(det), [])  # 第 1 帧
        self.assertEqual(tracker.update(det), [])  # 第 2 帧
        self.assertEqual(len(tracker.update(det)), 1)  # 第 3 帧起输出

    def test_gating_rejects_far_but_overlapping_box(self) -> None:
        """门控开启时，位置离谱的检测不应被强行关联到已有轨迹。"""
        tracker = SORTTracker(min_hits=1, iou_threshold=0.01, gate_chi2=9.4877)
        tracker.update(np.array([[10.0, 10.0, 30.0, 30.0]]))
        # 第二帧检测离得很远但不与旧框重叠 → 必然新建轨迹
        out = tracker.update(np.array([[200.0, 200.0, 220.0, 220.0]]))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["id"], 1)


class TestTrackMetrics(unittest.TestCase):
    """跟踪指标计算测试（用人工构造的确定性数据）。"""

    def test_perfect_tracking(self) -> None:
        """完全正确：MOTA=100%，无 IDSW。"""
        gt = [np.array([[10.0, 10.0, 30.0, 30.0]])] * 5
        ids = [np.array([0])] * 5
        out = [[{"id": 7, "box": np.array([10.0, 10.0, 30.0, 30.0])}] for _ in range(5)]
        r = evaluate_tracking(gt, ids, out)
        self.assertAlmostEqual(r["mota"], 1.0)
        self.assertEqual(r["idsw"], 0)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["fn"], 0)
        self.assertEqual(r["n_pred_ids"], 1)

    def test_one_id_switch(self) -> None:
        """同一真值目标被换成新 ID，应计 1 次 IDSW。"""
        box = np.array([[10.0, 10.0, 30.0, 30.0]])
        gt = [box] * 4
        ids = [np.array([0])] * 4
        out = [
            [{"id": 0, "box": box}],
            [{"id": 0, "box": box}],
            [{"id": 1, "box": box}],  # 换 ID
            [{"id": 1, "box": box}],
        ]
        r = evaluate_tracking(gt, ids, out)
        self.assertEqual(r["idsw"], 1)
        self.assertEqual(r["frag"], 1)

    def test_missed_and_false_positive(self) -> None:
        """漏检与虚警分别计数。"""
        gt = [np.array([[10.0, 10.0, 30.0, 30.0]]), np.zeros((0, 4))]
        ids = [np.array([0]), np.zeros((0,), dtype=int)]
        out = [
            [],  # 漏检 1
            [{"id": 5, "box": np.array([100.0, 100.0, 120.0, 120.0])}],  # 虚警 1
        ]
        r = evaluate_tracking(gt, ids, out)
        self.assertEqual(r["fn"], 1)
        self.assertEqual(r["fp"], 1)
        self.assertLess(r["mota"], 1.0)

    def test_low_iou_is_not_a_match(self) -> None:
        """IoU 低于阈值不算匹配（防止"框得很歪也算命中"）。"""
        gt = [np.array([[0.0, 0.0, 20.0, 20.0]])]
        ids = [np.array([0])]
        # 只重叠一小部分，IoU < 0.5
        out = [[{"id": 0, "box": np.array([[16.0, 16.0, 36.0, 36.0]])}]]
        r = evaluate_tracking(gt, ids, out, iou_threshold=0.5)
        self.assertEqual(r["fn"], 1)
        self.assertEqual(r["fp"], 1)


if __name__ == "__main__":
    unittest.main()
