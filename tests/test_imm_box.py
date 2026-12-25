"""框级 IMM 滤波及其与 SORT/DeepSORT/HybridReID 集成的单元测试。

钉住四类性质，防止后续改动悄悄破坏：
    1. 直线 / 左转 / 右转三种运动下，对应模型（CV / CT+ / CT−）概率占优；
    2. 尺度自适应噪声、宽高正约束、马氏门控取三模型最小值等数值性质；
    3. 工厂函数与非法参数处理；
    4. 圆弧 + 遮挡场景下，同一套关联参数下 IMM 相对 CV 卡尔曼的 IDSW 与
       MOTA 增益，且三个跟踪器都能通过 ``motion_model="imm"`` 接入。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.estimation import EKF, IMMFilter
from projects.motion_detect import (
    DeepSortTracker,
    HybridReIDTracker,
    IMMBoxFilter,
    KalmanBoxFilter,
    SORTTracker,
    evaluate_tracking,
    make_box_filter,
)
from projects.motion_detect.imm_box import (
    _box_f_ct,
    _box_jac_ct,
    _box_process_noise,
)


def make_turning_clip(
    omega: float = 0.3,
    speed: float = 6.0,
    size: float = 20.0,
    n_frames: int = 70,
    occlusion: tuple[int, int] = (25, 30),
    noise: float = 0.5,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """生成圆弧运动 + 中段遮挡的合成序列（含 RGB 帧，供外观跟踪器使用）。

    真值中心按固定角速度 ``omega`` 沿圆弧推进：

    ``cx_{k+1} = cx_k + (vx·sin(ω) + vy·(cos(ω)−1)) / ω``
    ``cy_{k+1} = cy_k + (vx·(1−cos(ω)) + vy·sin(ω)) / ω``

    其中 ``(vx, vy) = speed·(cos(ωk), sin(ωk))``。

    Args:
        omega: 圆弧角速度（rad/帧，左正右负）。
        speed: 线速度（像素/帧）。
        size: 方形目标边长（像素）。
        n_frames: 序列长度。
        occlusion: 检测缺失区间 ``[start, end)``。
        noise: 检测框四边高斯抖动标准差。
        seed: 随机种子。

    Returns:
        ``(gt_boxes, gt_ids, detections, frames)``：真值框列表、真值编号列表、
        每帧检测数组（遮挡帧为 ``(0, 4)``）、每帧 RGB 图。
    """
    rng = np.random.default_rng(seed)
    cx, cy = 60.0, 60.0
    gt_boxes: list[np.ndarray] = []
    gt_ids: list[np.ndarray] = []
    detections: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    c, s = np.cos(omega), np.sin(omega)
    for k in range(n_frames):
        if k:
            vx, vy = speed * np.cos(omega * k), speed * np.sin(omega * k)
            cx += (vx * s + vy * (c - 1.0)) / omega
            cy += (vx * (1.0 - c) + vy * s) / omega
        box = np.array([cx - size / 2, cy - size / 2,
                        cx + size / 2, cy + size / 2], dtype=np.float64)
        gt_boxes.append(box.reshape(1, 4))
        gt_ids.append(np.array([1], dtype=np.int64))

        frame = np.full((240, 240, 3), 40, dtype=np.uint8)
        x1, y1, x2, y2 = np.clip(box, 0, 240).astype(int)
        frame[y1:y2, x1:x2] = (220, 40, 40)
        frames.append(frame)

        if occlusion[0] <= k < occlusion[1]:
            detections.append(np.zeros((0, 4), dtype=np.float64))
        else:
            detections.append((box + rng.normal(0, noise, 4)).reshape(1, 4))
    return gt_boxes, gt_ids, detections, frames


class TestIMMBoxFilter(unittest.TestCase):
    """框级 IMM 滤波器数值性质。"""

    def test_cv_model_dominates_straight_motion(self) -> None:
        """匀速直线运动下 CV 模型概率应占优，并学到正确速度。"""
        box = np.array([10.0, 20.0, 30.0, 40.0])
        f = IMMBoxFilter(box, dt=1.0, omega=0.3)
        for k in range(1, 15):
            f.predict()
            f.update(np.array([10.0 + 5.0 * k, 20.0, 30.0 + 5.0 * k, 40.0]))
        self.assertGreater(f.mode_probabilities[0], 0.8)
        self.assertAlmostEqual(float(f.velocity[0]), 5.0, delta=0.6)
        self.assertAlmostEqual(float(f.velocity[1]), 0.0, delta=0.6)

    def test_ct_model_dominates_left_and_right_turn(self) -> None:
        """左转 / 右转圆弧运动下 CT+ / CT− 应分别占优，角速度符号正确。"""
        for omega, idx in [(0.3, 1), (-0.3, 2)]:
            gt, _, dets, _ = make_turning_clip(
                omega=omega, occlusion=(999, 1000)
            )
            f = IMMBoxFilter(dets[0][0], dt=1.0, omega=abs(omega))
            errs: list[float] = []
            for k in range(1, len(dets)):
                f.predict()
                f.update(dets[k][0])
                errs.append(float(np.linalg.norm(f.box[:2] - gt[k][0, :2])))
            self.assertGreater(f.mode_probabilities[idx], 0.8)
            self.assertAlmostEqual(f.turn_rate, omega, delta=0.08)
            self.assertLess(float(np.sqrt(np.mean(np.square(errs)))), 1.5)

    def test_gating_distance_min_over_models(self) -> None:
        """批量门控距离 = 各模型马氏距离平方的最小值，近小远大。"""
        f = IMMBoxFilter(np.array([10.0, 10.0, 30.0, 30.0]), omega=0.3)
        f.predict()
        f.update(np.array([14.0, 12.0, 34.0, 32.0]))
        f.predict()
        test_dets = np.array([
            [15.0, 12.0, 35.0, 32.0],
            [115.0, 112.0, 135.0, 132.0],
        ])
        got = f.gating_distance(test_dets)
        self.assertEqual(got.shape, (2,))
        # 手工按"任一模型可解释"口径复算
        z = np.stack([
            [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]]
            for b in test_dets
        ], axis=1)
        expected = np.full(2, np.inf)
        for mdl in f.imm.models:
            H = np.eye(4, 9)
            y = z - mdl.x[:4].reshape(4, 1)
            S = H @ mdl.P @ H.T + mdl.R
            expected = np.minimum(expected, np.einsum("ij,jk,ik->i", y.T, np.linalg.inv(S), y.T))
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)
        self.assertLess(got[0], 9.4877)
        self.assertGreater(got[1], 100.0)
        self.assertEqual(f.gating_distance(np.zeros((0, 4))).shape, (0,))

    def test_positive_size_under_shrinking_boxes(self) -> None:
        """持续喂收缩框时宽高仍被钉在 ≥ 1 px，且无 NaN。"""
        f = IMMBoxFilter(np.array([50.0, 50.0, 70.0, 70.0]), omega=0.3)
        for k in range(1, 25):
            half = max(0.2, 10.0 - 0.5 * k)
            f.predict()
            f.update(np.array([50.0 - half, 50.0 - half, 50.0 + half, 50.0 + half]))
            self.assertGreaterEqual(f.box[2] - f.box[0], 1.0 - 1e-9)
            self.assertGreaterEqual(f.box[3] - f.box[1], 1.0 - 1e-9)
            self.assertTrue(np.all(np.isfinite(f.imm.state)))

    def test_scale_adaptive_noise(self) -> None:
        """框尺度放大 100 倍后，过程/观测噪声按尺度² 同比例放大。"""
        q_small = _box_process_noise(10.0, 10.0)
        q_large = _box_process_noise(1000.0, 1000.0)
        # 第 9 维 ω 噪声与框尺度无关（此处为 0），只比较前 8 维对角元
        np.testing.assert_allclose(
            np.diag(q_large)[:8] / np.diag(q_small)[:8], 1e4, rtol=1e-12
        )
        f = IMMBoxFilter(np.array([0.0, 0.0, 1000.0, 1000.0]), omega=0.3)
        f.predict()
        self.assertTrue(np.all(np.diag(f.imm.models[0].R) > 0))

    def test_ct_jacobian_matches_finite_difference(self) -> None:
        """CT 模型解析 Jacobian 与有限差分一致（含 ω 列为零的性质）。"""
        x = np.array([12.0, 34.0, 20.0, 20.0, 5.0, 2.0, 0.0, 0.0, 0.3])
        F = _box_jac_ct(x, dt=1.0, omega=0.3)
        J = np.zeros((9, 9))
        eps = 1e-6
        for i in range(9):
            xp, xm = x.copy(), x.copy()
            xp[i] += eps
            xm[i] -= eps
            J[:, i] = (_box_f_ct(xp, 1.0, 0.3) - _box_f_ct(xm, 1.0, 0.3)) / (2 * eps)
        np.testing.assert_allclose(F, J, atol=1e-6)
        np.testing.assert_allclose(F[8, :], 0.0, atol=1e-12)

    def test_predict_no_observation_freezes_mode_and_keeps_arc(self) -> None:
        """无观测外推冻结模型概率、沿原圆弧继续外推，且协方差随遮挡增长。"""
        gt, _, dets, _ = make_turning_clip(omega=0.3, occlusion=(999, 1000))
        f = IMMBoxFilter(dets[0][0], dt=1.0, omega=0.3)
        for k in range(1, 16):
            f.predict()
            f.update(dets[k][0])
        mu_before = f.mode_probabilities
        P_before = np.trace(f.imm.covariance)
        for _ in range(10):
            f.predict_no_observation()
        np.testing.assert_allclose(f.mode_probabilities, mu_before, atol=1e-12)
        self.assertGreater(f.turn_rate, 0.2)
        self.assertGreater(np.trace(f.imm.covariance), P_before)
        # 遮挡 10 帧后仍应贴近真值圆弧；与标准交互混合做相对对照
        freeze_err = float(np.linalg.norm(f.box[:2] - gt[25][0, :2]))
        f_interact = IMMBoxFilter(dets[0][0], dt=1.0, omega=0.3)
        for k in range(1, 16):
            f_interact.predict()
            f_interact.update(dets[k][0])
        for _ in range(10):
            f_interact.predict()
        interact_err = float(np.linalg.norm(f_interact.box[:2] - gt[25][0, :2]))
        self.assertLess(freeze_err, 10.0)
        self.assertLess(freeze_err, 0.5 * interact_err)

    def test_predict_interact_false_equals_no_observation(self) -> None:
        """predict(interact=False) 与 predict_no_observation() 数值完全一致。"""
        f1 = IMMBoxFilter(np.array([10.0, 10.0, 30.0, 30.0]), omega=0.3)
        f2 = IMMBoxFilter(np.array([10.0, 10.0, 30.0, 30.0]), omega=0.3)
        for f in (f1, f2):
            f.predict()
            f.update(np.array([13.0, 12.0, 33.0, 32.0]))
        np.testing.assert_allclose(f1.predict(interact=False), f2.predict_no_observation())
        np.testing.assert_allclose(f1.mode_probabilities, f2.mode_probabilities)

    def test_kalman_no_observation_alias(self) -> None:
        """CV 卡尔曼的无观测接口与 predict 等价（无模式概率可扩散）。"""
        kf = KalmanBoxFilter(np.array([10.0, 20.0, 30.0, 40.0]))
        kf.predict()
        kf.update(np.array([15.0, 20.0, 35.0, 40.0]))
        kf.predict()
        expected = kf.box.copy()
        kf2 = KalmanBoxFilter(np.array([10.0, 20.0, 30.0, 40.0]))
        kf2.predict()
        kf2.update(np.array([15.0, 20.0, 35.0, 40.0]))
        kf2.predict_no_observation()
        np.testing.assert_allclose(kf2.box, expected)

    def test_invalid_params(self) -> None:
        """非法角速度/切换概率/噪声倍率抛 ValueError。"""
        box = np.array([0.0, 0.0, 20.0, 20.0])
        with self.assertRaises(ValueError):
            IMMBoxFilter(box, omega=0.0)
        with self.assertRaises(ValueError):
            IMMBoxFilter(box, switch_prob=0.6)
        with self.assertRaises(ValueError):
            IMMBoxFilter(box, q_cv=0.0)

    def test_recombine_refreshes_mixed_output(self) -> None:
        """外部裁剪模型状态后 recombine 应刷新混合状态与协方差。"""
        x0 = np.array([10.0, 10.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        P0 = np.eye(9)
        models = [EKF(x0.copy(), P0.copy(), lambda x, d: x, lambda x: x[:2],
                      lambda x, d: np.eye(9), lambda x: np.hstack([np.eye(2), np.zeros((2, 7))]),
                      np.eye(9) * 0.1, np.eye(2)) for _ in range(2)]
        imm = IMMFilter(models, np.array([0.5, 0.5]), np.full((2, 2), 0.1) + np.eye(2) * 0.8)
        old = imm.state.copy()
        models[0].x[0] += 10.0
        new = imm.recombine()
        self.assertAlmostEqual(float(new[0] - old[0]), 5.0, places=9)
        np.testing.assert_allclose(imm.state, new)


class TestIMMTrackerIntegration(unittest.TestCase):
    """IMM 与 SORT / DeepSORT / HybridReID 的集成。"""

    def test_make_box_filter_factory(self) -> None:
        """工厂按名称返回对应滤波器，非法名称抛错。"""
        box = np.array([0.0, 0.0, 20.0, 20.0])
        self.assertIsInstance(make_box_filter(box, motion_model="kf"), KalmanBoxFilter)
        self.assertIsInstance(make_box_filter(box, motion_model="kalman"), KalmanBoxFilter)
        imm = make_box_filter(box, motion_model="imm", omega=0.4)
        self.assertIsInstance(imm, IMMBoxFilter)
        self.assertAlmostEqual(imm.omega, 0.4)
        with self.assertRaises(ValueError):
            make_box_filter(box, motion_model="ukf")

    def test_sort_imm_reduces_idsw_on_turning_occlusion(self) -> None:
        """圆弧 + 遮挡：相同关联参数下 IMM 消除 IDSW 并提升 MOTA。"""
        gt_boxes, gt_ids, dets, _ = make_turning_clip()
        metrics = {}
        for model in ("kf", "imm"):
            tracker = SORTTracker(
                min_hits=1, max_age=25, iou_threshold=0.2,
                motion_model=model, imm_omega=0.3,
            )
            out = [tracker.update(d) for d in dets]
            metrics[model] = evaluate_tracking(gt_boxes, gt_ids, out)
            expected_cls = KalmanBoxFilter if model == "kf" else IMMBoxFilter
            self.assertIsInstance(tracker.tracks[0].kf, expected_cls)
        self.assertEqual(metrics["imm"]["idsw"], 0)
        self.assertGreaterEqual(metrics["kf"]["idsw"], 5)
        self.assertGreater(metrics["imm"]["mota"], metrics["kf"]["mota"])
        self.assertEqual(metrics["imm"]["n_pred_ids"], 1)

    def test_deepsort_and_hybrid_reid_accept_imm(self) -> None:
        """外观级联与 λ 混合代价两条链路都能挂 IMM 预测步。"""
        gt_boxes, gt_ids, dets, frames = make_turning_clip()
        for cls in (DeepSortTracker, HybridReIDTracker):
            tracker = cls(
                min_hits=1, max_age=25, appearance_threshold=0.5,
                motion_model="imm", imm_omega=0.3,
            )
            out = [tracker.update(d, image=img) for d, img in zip(dets, frames)]
            self.assertIsInstance(tracker.tracks[0].kf, IMMBoxFilter)
            m = evaluate_tracking(gt_boxes, gt_ids, out)
            self.assertEqual(m["idsw"], 0)
            self.assertEqual(m["n_pred_ids"], 1)
            self.assertGreater(m["mota"], 0.9)

    def test_freeze_on_miss_reduces_idsw_long_occlusion(self) -> None:
        """15 帧长遮挡消融：无观测冻结模型概率应优于标准交互与 CV 卡尔曼。"""
        gt_boxes, gt_ids, dets, _ = make_turning_clip(occlusion=(25, 40))
        common = dict(min_hits=1, max_age=30, iou_threshold=0.1)
        metrics = {}
        for name, model, freeze in [
            ("kf", "kf", True), ("imm_interact", "imm", False), ("imm_freeze", "imm", True)
        ]:
            tracker = SORTTracker(
                motion_model=model, imm_omega=0.3,
                imm_freeze_on_miss=freeze, **common,
            )
            out = [tracker.update(d) for d in dets]
            metrics[name] = evaluate_tracking(gt_boxes, gt_ids, out)
        self.assertEqual(metrics["imm_freeze"]["idsw"], 0)
        self.assertGreater(metrics["imm_interact"]["idsw"], 0)
        self.assertGreater(metrics["kf"]["idsw"], 0)
        self.assertGreater(metrics["imm_freeze"]["mota"], metrics["imm_interact"]["mota"])
        self.assertGreater(metrics["imm_interact"]["mota"], metrics["kf"]["mota"])

    def test_appearance_trackers_support_freeze_on_miss(self) -> None:
        """DeepSORT / HybridReID 同样接受 imm_freeze_on_miss 开关。"""
        gt_boxes, gt_ids, dets, frames = make_turning_clip(occlusion=(25, 40))
        for cls in (DeepSortTracker, HybridReIDTracker):
            kwargs = dict(
                min_hits=1, max_age=30, appearance_threshold=0.5,
                motion_model="imm", imm_omega=0.3, imm_freeze_on_miss=True,
            )
            if cls is DeepSortTracker:
                kwargs["iou_threshold"] = 0.1
            tracker = cls(**kwargs)
            out = [tracker.update(d, image=img) for d, img in zip(dets, frames)]
            m = evaluate_tracking(gt_boxes, gt_ids, out)
            self.assertEqual(m["idsw"], 0)
            self.assertGreater(m["mota"], 0.75)

    def test_invalid_motion_model_in_trackers(self) -> None:
        """三种跟踪器均拒绝未知运动模型名称。"""
        for cls in (SORTTracker, DeepSortTracker, HybridReIDTracker):
            with self.assertRaises(ValueError):
                cls(motion_model="unknown")


if __name__ == "__main__":
    unittest.main()
