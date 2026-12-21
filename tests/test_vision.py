"""视觉算子模块的单元测试。

策略：用**可解析的合成数据**（常数图、阶跃边缘、已知直线、已知框）
验证算子行为，避免依赖随机数带来的不确定性。
"""

from __future__ import annotations

import numpy as np
import unittest

from algobox.vision import (
    average_precision,
    bbox_iou,
    bilateral_filter,
    bounding_boxes,
    canny,
    closing,
    convolve2d,
    dilate,
    erode,
    gaussian_kernel,
    hough_lines,
    iou_matrix,
    label_connected_components,
    linear_assignment,
    mean_average_precision,
    median_filter,
    mse,
    ms_ssim,
    nms,
    opening,
    psnr,
    soft_nms,
    sobel_gradients,
    ssim,
    xywh_to_xyxy,
    xyxy_to_xywh,
    IoUTracker,
)


class TestFilters(unittest.TestCase):
    def test_identity_kernel(self) -> None:
        # 中心为 1、其余为 0 的核应原样返回图像
        img = np.arange(25, dtype=np.float64).reshape(5, 5)
        kernel = np.zeros((3, 3))
        kernel[1, 1] = 1.0
        out = convolve2d(img, kernel)
        np.testing.assert_array_equal(out, img)

    def test_mean_kernel_preserves_constant(self) -> None:
        # 常数图经过任何归一化核后仍是该常数
        img = np.full((10, 10), 7.0)
        kernel = np.ones((3, 3)) / 9.0
        out = convolve2d(img, kernel)
        np.testing.assert_allclose(out, 7.0, atol=1e-9)

    def test_gaussian_kernel_normalized(self) -> None:
        k = gaussian_kernel(5, 1.0)
        self.assertAlmostEqual(float(k.sum()), 1.0, places=9)
        # 峰值必须在中心，且关于中心对称
        self.assertEqual(int(np.argmax(k)), 12)
        np.testing.assert_allclose(k, k[::-1, ::-1], atol=1e-12)

    def test_gaussian_kernel_bad_size(self) -> None:
        with self.assertRaises(ValueError):
            gaussian_kernel(4)  # 偶数尺寸

    def test_median_removes_salt_noise(self) -> None:
        # 全 0 图上撒几个孤立亮点，中值滤波应把它们抹掉
        img = np.zeros((11, 11))
        img[3, 3] = 255; img[7, 8] = 255; img[5, 5] = 255
        out = median_filter(img, 3)
        self.assertEqual(float(np.count_nonzero(out)), 0.0)

    def test_bilateral_preserves_edges(self) -> None:
        # 左右两半亮度差很大的阶跃图，双边滤波不应把边界抹平
        img = np.zeros((21, 21))
        img[:, 11:] = 200.0
        out = bilateral_filter(img, d=5, sigma_space=2.0, sigma_color=10.0)
        # 边界两侧仍应有明显差异
        self.assertGreater(out[10, 10], -1)  # 左半仍接近 0
        self.assertGreater(out[10, 11], 100)  # 右半仍接近 200


class TestMorphology(unittest.TestCase):
    def setUp(self) -> None:
        # 一个 6x6 的方形前景块
        self.square = np.zeros((20, 20), dtype=bool)
        self.square[5:11, 5:11] = True

    def test_erode_shrinks(self) -> None:
        out = erode(self.square, size=3)
        self.assertLess(out.sum(), self.square.sum())
        # 腐蚀一圈后应为 4x4
        self.assertEqual(int(out.sum()), 16)

    def test_dilate_expands(self) -> None:
        out = dilate(self.square, size=3)
        self.assertGreater(out.sum(), self.square.sum())
        self.assertEqual(int(out.sum()), 64)  # 8x8

    def test_opening_removes_small_noise(self) -> None:
        img = self.square.copy()
        img[1, 1] = True  # 孤立噪点
        out = opening(img, size=3)
        self.assertFalse(out[1, 1])       # 噪点被去掉
        self.assertTrue(out[5:11, 5:11].all())  # 主体保留

    def test_closing_fills_hole(self) -> None:
        img = self.square.copy()
        img[7, 7] = False  # 制造一个孔洞
        out = closing(img, size=3)
        self.assertTrue(out[7, 7])  # 孔洞被填上

    def test_connected_components_8_vs_4(self) -> None:
        # 对角相邻的两个像素：8 邻域连通为 1 个，4 邻域为 2 个
        img = np.zeros((10, 10), dtype=bool)
        img[3, 3] = True
        img[4, 4] = True
        _, k8 = label_connected_components(img, connectivity=8)
        _, k4 = label_connected_components(img, connectivity=4)
        self.assertEqual(k8, 1)
        self.assertEqual(k4, 2)

    def test_bounding_boxes(self) -> None:
        img = np.zeros((30, 30), dtype=bool)
        img[2:6, 3:9] = True   # x=3..8, y=2..5
        img[20:25, 22:26] = True
        labels, k = label_connected_components(img, 8)
        boxes = bounding_boxes(labels, k)
        self.assertEqual(k, 2)
        # 第一块外接框 (x=3, y=2, w=6, h=4)，按标签顺序输出
        self.assertIn((3, 2, 6, 4), boxes)
        self.assertIn((22, 20, 4, 5), boxes)


class TestEdges(unittest.TestCase):
    def test_sobel_detects_vertical_edge(self) -> None:
        # 左右亮度不同 → 竖直边缘 → gx 应显著大于 gy
        img = np.zeros((20, 20))
        img[:, 10:] = 255.0
        gx, gy, mag, _ = sobel_gradients(img)
        self.assertGreater(np.abs(gx).max(), 100)
        self.assertAlmostEqual(float(np.abs(gy).max()), 0.0, places=6)

    def test_canny_finds_edge(self) -> None:
        img = np.zeros((30, 30))
        img[:, 15:] = 255.0
        edges = canny(img, low_threshold=10, high_threshold=40, sigma=1.0)
        # 边缘应集中在第 14/15 列附近
        cols = np.where(edges)[1]
        self.assertTrue(cols.size > 0)
        self.assertTrue(13 <= int(np.median(cols)) <= 16)

    def test_canny_threshold_order(self) -> None:
        with self.assertRaises(ValueError):
            canny(np.zeros((10, 10)), low_threshold=100, high_threshold=10)


class TestHough(unittest.TestCase):
    def test_detect_horizontal_line(self) -> None:
        # 一条 y=30 的水平线段；θ=90° 时 ρ = y = 30
        edges = np.zeros((60, 60), dtype=bool)
        edges[30, 5:55] = True
        lines = hough_lines(edges, theta_step=1.0, threshold_ratio=0.3)
        self.assertTrue(len(lines) > 0)
        theta, rho, votes = lines[0]
        # 允许 1° / 1px 的量化误差
        self.assertAlmostEqual(theta, 90.0, delta=2.0)
        self.assertAlmostEqual(rho, 30.0, delta=2.0)
        self.assertGreater(votes, 40)

    def test_empty_edges(self) -> None:
        self.assertEqual(hough_lines(np.zeros((10, 10))), [])


class TestDetection(unittest.TestCase):
    def test_bbox_iou(self) -> None:
        a = np.array([0, 0, 2, 2], dtype=float)
        b = np.array([1, 1, 3, 3], dtype=float)
        self.assertAlmostEqual(bbox_iou(a, b), 1 / 7, places=6)
        # 完全重合
        self.assertAlmostEqual(bbox_iou(a, a), 1.0)
        # 完全不相交
        self.assertAlmostEqual(bbox_iou(a, np.array([10, 10, 12, 12])), 0.0)

    def test_iou_matrix_shape_and_values(self) -> None:
        a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
        b = np.array([[0, 0, 10, 10]], dtype=float)
        m = iou_matrix(a, b)
        self.assertEqual(m.shape, (2, 1))
        self.assertAlmostEqual(m[0, 0], 1.0)
        self.assertAlmostEqual(m[1, 0], 0.0)

    def test_nms_suppresses_overlap(self) -> None:
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
        scores = np.array([0.9, 0.8, 0.7])
        keep = nms(boxes, scores, iou_threshold=0.5)
        self.assertEqual(keep, [0, 2])  # 第二个与第一个重叠被抑制

    def test_soft_nms_decays_scores(self) -> None:
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=float)
        scores = np.array([0.9, 0.8])
        keep, new_scores = soft_nms(boxes, scores, sigma=0.5)
        self.assertIn(0, keep)
        # 重叠框的分数应被衰减到小于原始值
        self.assertLess(new_scores[1], 0.8)

    def test_average_precision_perfect(self) -> None:
        # 预测与真值完全一致 → AP = 1
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
        scores = np.array([0.9, 0.8])
        ap, _, _ = average_precision(boxes, scores, boxes, iou_threshold=0.5)
        self.assertAlmostEqual(ap, 1.0, places=6)

    def test_average_precision_no_detection(self) -> None:
        ap, _, _ = average_precision(
            np.zeros((0, 4)), np.zeros(0), np.array([[0, 0, 10, 10]], dtype=float)
        )
        self.assertEqual(ap, 0.0)

    def test_mean_ap_two_classes(self) -> None:
        gts = [np.array([[0, 0, 10, 10]], dtype=float), np.array([[50, 50, 60, 60]], dtype=float)]
        preds = [
            (np.array([[0, 0, 10, 10]], dtype=float), np.array([0.9])),
            (np.array([[50, 50, 60, 60]], dtype=float), np.array([0.9])),
        ]
        self.assertAlmostEqual(mean_average_precision(preds, gts), 1.0, places=6)

    def test_coordinate_conversion_roundtrip(self) -> None:
        boxes = np.array([[10, 20, 40, 60]], dtype=float)
        xywh = xyxy_to_xywh(boxes)
        np.testing.assert_allclose(xywh, [[10, 20, 30, 40]])
        np.testing.assert_allclose(xywh_to_xyxy(xywh), boxes)


class TestMetrics(unittest.TestCase):
    def test_mse_zero_for_identical(self) -> None:
        img = np.random.RandomState(0).rand(16, 16)
        self.assertEqual(mse(img, img), 0.0)

    def test_psnr_identical_is_inf(self) -> None:
        img = np.random.RandomState(1).rand(8, 8)
        self.assertEqual(psnr(img, img), float("inf"))

    def test_psnr_decreases_with_noise(self) -> None:
        rs = np.random.RandomState(2)
        img = rs.rand(32, 32)
        noise_small = img + rs.normal(0, 0.01, img.shape)
        noise_big = img + rs.normal(0, 0.1, img.shape)
        self.assertGreater(psnr(img, noise_small, max_value=1.0), psnr(img, noise_big, max_value=1.0))

    def test_ssim_identical_is_one(self) -> None:
        img = np.random.RandomState(3).rand(24, 24)
        self.assertAlmostEqual(ssim(img, img), 1.0, places=6)

    def test_ssim_drops_with_blur(self) -> None:
        from algobox.vision import gaussian_blur

        img = np.random.RandomState(4).rand(32, 32)
        blurred = gaussian_blur(img, size=7, sigma=3.0)
        self.assertLess(ssim(img, blurred), 0.9)


class TestMSSSIM(unittest.TestCase):
    """多尺度结构相似性：数值性质 + 相对单尺度的差异。"""

    def test_identical_is_one(self) -> None:
        img = np.random.default_rng(10).random((128, 128))
        self.assertAlmostEqual(ms_ssim(img, img), 1.0, places=6)

    def test_monotonic_with_noise(self) -> None:
        """噪声越大得分越低（5 级尺度都要参与，不能只在某一级有效）。"""
        rng = np.random.default_rng(11)
        img = rng.random((128, 128))
        scores = [
            ms_ssim(img, np.clip(img + rng.normal(0, sd, img.shape), 0, 1))
            for sd in (0.02, 0.08, 0.20)
        ]
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertLess(scores[-1], 0.9)

    def test_small_image_auto_reduces_scales(self) -> None:
        """16×16 的小图放不下 5 级，应自动降尺度而不是抛错或全 0。"""
        img = np.random.default_rng(12).random((16, 16))
        self.assertAlmostEqual(ms_ssim(img, img), 1.0, places=6)
        noisy = np.clip(img + np.random.default_rng(13).normal(0, 0.1, img.shape), 0, 1)
        self.assertLess(ms_ssim(img, noisy), 1.0)

    def test_multichannel_and_singleton_dim(self) -> None:
        """多通道逐通道平均；(H,W,1) 与 (H,W) 结果必须一致。"""
        rng = np.random.default_rng(14)
        rgb = rng.random((64, 64, 3))
        self.assertAlmostEqual(ms_ssim(rgb, rgb), 1.0, places=6)
        gray = rng.random((64, 64))
        self.assertAlmostEqual(ms_ssim(gray[..., None], gray[..., None]), 1.0, places=6)

    def test_scales_one_reduces_to_single_scale(self) -> None:
        """scales=1 退化为单尺度，恒等图仍为 1；与默认 5 级得分不同。"""
        img = np.random.default_rng(15).random((128, 128))
        blurred = np.asarray(
            np.fromfunction(lambda i, j: (i + j) * 0.0, img.shape)
        ) + 0.5  # 常数图：结构项全 0，得分明显低于 1
        self.assertAlmostEqual(ms_ssim(img, img, scales=1), 1.0, places=6)
        self.assertLess(ms_ssim(img, blurred, scales=1), 0.9)

    def test_evaluate_restoration_optional(self) -> None:
        """默认不含 ms_ssim（省算力），显式打开才加入。"""
        from algobox.vision import evaluate_restoration

        img = np.random.default_rng(16).random((64, 64))
        self.assertNotIn("ms_ssim", evaluate_restoration(img, img))
        self.assertIn("ms_ssim", evaluate_restoration(img, img, include_ms_ssim=True))

    def test_invalid_inputs_raise(self) -> None:
        img = np.random.default_rng(17).random((64, 64))
        with self.assertRaises(ValueError):
            ms_ssim(img, img[:32])
        with self.assertRaises(ValueError):
            ms_ssim(img, img, weights=(0.5, 0.5))  # 长度 < scales
        with self.assertRaises(ValueError):
            ms_ssim(img, img, scales=0)
        with self.assertRaises(ValueError):
            ms_ssim(img, img, win_size=10)         # 必须正奇数


class TestTracking(unittest.TestCase):
    def test_linear_assignment_optimal(self) -> None:
        # 代价矩阵 [[1,2],[2,1]] 的最优解是 (0,0)+(1,1)
        pairs = linear_assignment(np.array([[1.0, 2.0], [2.0, 1.0]]))
        got = sorted(map(tuple, pairs.tolist()))
        self.assertEqual(got, [(0, 0), (1, 1)])

    def test_linear_assignment_rectangular(self) -> None:
        # 行多列少：转置内部处理，最终配对数 = min(行, 列)
        pairs = linear_assignment(np.array([[1.0], [2.0], [3.0]]))
        self.assertEqual(pairs.shape[0], 1)
        # 最优应让代价最小的第 0 行匹配唯一的列
        self.assertEqual(tuple(pairs[0].tolist()), (0, 0))

    def test_tracker_keeps_id_across_frames(self) -> None:
        tracker = IoUTracker(iou_threshold=0.3)
        out1 = tracker.update(np.array([[10, 10, 50, 50]], dtype=float))
        self.assertEqual(len(out1), 1)
        first_id = out1[0]["id"]
        # 目标移动 2 像素，IoU 仍很高，应保持同一 ID
        out2 = tracker.update(np.array([[12, 12, 52, 52]], dtype=float))
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0]["id"], first_id)

    def test_tracker_creates_new_id_for_far_object(self) -> None:
        tracker = IoUTracker(iou_threshold=0.3)
        tracker.update(np.array([[0, 0, 20, 20]], dtype=float))
        # 远处出现新目标，IoU 为 0 → 新 ID
        out = tracker.update(np.array([[200, 200, 220, 220]], dtype=float))
        ids = {o["id"] for o in out}
        self.assertIn(1, ids)

    def test_track_removed_after_max_age(self) -> None:
        tracker = IoUTracker(iou_threshold=0.3, max_age=2)
        tracker.update(np.array([[0, 0, 20, 20]], dtype=float))
        # 连续 3 帧无检测，轨迹应被清除
        for _ in range(3):
            tracker.update(np.zeros((0, 4)))
        self.assertEqual(len(tracker.tracks), 0)


if __name__ == "__main__":
    unittest.main()
