"""示例项目（projects/）的单元测试。

三个项目各自覆盖"算法行为是否正确"，而不是只跑通不报错：

* 红外小目标：已知真值场景下 Pd / Fa，以及顶帽对常量图的响应必须为 0；
* 文档矫正：单应重投影误差、角点精度、矫正后 PSNR；
* 运动检测：背景建模精度、轨迹数量与 ID 稳定性。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision import psnr
from projects.doc_scan import (
    find_document_corners,
    homography,
    make_document,
    order_quad,
    photograph,
    rectify_document,
    warp_perspective,
)
from projects.ir_small_target import (
    detect,
    evaluate_detection,
    synthesize_scene,
    white_tophat,
)
from projects.motion_detect import (
    make_background,
    make_sequence,
    running_average_background,
    summarize_tracks,
    temporal_median_background,
    track_sequence,
)


class TestIRSmallTarget(unittest.TestCase):
    """红外小目标检测。"""

    def test_tophat_of_constant_image_is_zero(self):
        """常量图没有小尺寸亮斑，顶帽响应应处处为 0。"""
        img = np.full((64, 64), 128.0)
        th = white_tophat(img, size=7)
        self.assertLess(np.abs(th).max(), 1e-9, "常量图顶帽响应应恒为 0")

    def test_detects_targets_in_clean_scene(self):
        img, gt = synthesize_scene(seed=7)
        boxes, _ = detect(img, tophat_size=7, k=4.0)
        res = evaluate_detection(boxes, gt)
        self.assertEqual(res["pd"], 1.0, "干净场景应全部检出")
        self.assertEqual(res["fa"], 0.0, "干净场景不应有虚警")

    def test_detects_targets_under_cloud_clutter(self):
        """云杂波场景：顶帽应仍能检出，且虚警受控。"""
        img, gt = synthesize_scene(
            seed=7, clutter=18.0, noise=3.0, amplitudes=[30.0, 26.0, 34.0]
        )
        boxes, _ = detect(img, tophat_size=7, k=4.0)
        res = evaluate_detection(boxes, gt)
        self.assertEqual(res["pd"], 1.0)
        self.assertLessEqual(res["fa"], 1.0)

    def test_no_false_alarms_on_pure_background(self):
        """纯背景（无目标）不应报出目标。"""
        img, _ = synthesize_scene(seed=11, centers=[], amplitudes=[])
        boxes, _ = detect(img, tophat_size=7, k=4.0)
        self.assertLessEqual(len(boxes), 2, "无目标的场景应几乎没有检测输出")

    def test_evaluate_handles_empty_ground_truth(self):
        res = evaluate_detection(np.zeros((0, 4)), np.zeros((0, 4)))
        self.assertEqual(res["n_gt"], 0)


class TestDocScan(unittest.TestCase):
    """文档透视矫正。"""

    def test_order_quad_is_canonical(self):
        """乱序输入的角点必须被整理成 TL/TR/BR/BL。"""
        quad = np.array([[430.0, 80.0], [85.0, 425.0], [110.0, 55.0], [405.0, 450.0]])
        ordered = order_quad(quad)
        self.assertTrue(np.allclose(ordered, [[110, 55], [430, 80], [405, 450], [85, 425]]))

    def test_homography_reprojects_exactly(self):
        """由 4 组对应点解出的 H，应能把源点精确映射到目标点。"""
        src = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=float)
        dst = np.array([[10, 5], [120, 12], [115, 95], [5, 88]], dtype=float)
        h = homography(src, dst)
        proj = (h @ np.hstack([src, np.ones((4, 1))]).T).T
        proj = proj[:, :2] / proj[:, 2:3]
        self.assertLess(np.abs(proj - dst).max(), 1e-8)

    def test_warp_identity_keeps_image(self):
        """H = I 时变换结果应与原图一致（边界内）。"""
        img = np.arange(30.0, dtype=float).reshape(5, 6)
        out = warp_perspective(img, np.eye(3), (5, 6))
        self.assertTrue(np.allclose(out, img))

    def test_rectify_reduces_geometric_error(self):
        """矫正后应与原始纸面高度相似，角点误差在 1 像素内。"""
        page = make_document()
        photo, quad_true, _ = photograph(page)
        corners = find_document_corners(photo, refine=True)
        self.assertIsNotNone(corners)

        err = np.linalg.norm(corners - order_quad(quad_true), axis=1)
        self.assertLess(err.max(), 1.0, "精修后的角点误差应小于 1 像素")

        rect, _ = rectify_document(photo, out_size=page.shape, refine=True)
        self.assertEqual(rect.shape, page.shape)
        self.assertGreater(psnr(page, rect), 20.0, "矫正后 PSNR 应高于 20 dB")


class TestMotionDetect(unittest.TestCase):
    """运动目标检测与跟踪。"""

    def test_median_background_beats_running_average(self):
        """时间中位数背景比滑动平均更接近真值背景（无鬼影）。"""
        frames, _ = make_sequence()
        truth = make_background()
        bg_median = temporal_median_background(frames, n_frames=20)
        bg_running = running_average_background(frames[:20], alpha=0.05)
        self.assertLess(np.abs(bg_median - truth).mean(), np.abs(bg_running - truth).mean())

    def test_tracking_keeps_one_id_per_object(self):
        """两个真实目标应得到两条轨迹，且 ID 不来回切换。"""
        frames, gt = make_sequence()
        results = track_sequence(frames)
        stats = summarize_tracks(results)
        self.assertEqual(stats["n_ids"], 2, "应恰好两条轨迹")

        # 目标 A 在 2~28 帧内应始终是同一个 ID
        ids_a = {obj["id"] for t in range(2, 28) for obj in results[t]}
        self.assertEqual(len(ids_a), 1, "同一目标的 ID 不应跳变")

    def test_no_detections_on_static_sequence(self):
        """完全静止的画面不应报出运动目标。"""
        frames, _ = make_sequence(n_frames=12, speed_a=0.0, speed_b=0.0)
        results = track_sequence(frames)
        self.assertEqual(sum(len(r) for r in results), 0, "静止画面不应有轨迹输出")


if __name__ == "__main__":
    unittest.main()
