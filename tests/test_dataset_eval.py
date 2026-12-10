"""真实数据集评测工具链的单元测试。

不依赖磁盘上的真实数据集：用临时目录造一个"迷你数据集"（几张小图 + 二值掩码），
端到端跑一遍，把"读图 → 提真值 → 跑检测器 → 算指标"这条链路钉住。

这样 CI 里不需要下载几 GB 的红外数据，也能保证评测脚本本身是对的——
评测代码写错（例如连通域坐标换算出错、IoU 累加漏项）比模型效果差更隐蔽。
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from projects.ir_small_target.dataset_eval import (
    DatasetSpec,
    PixelAccumulator,
    boxes_to_mask,
    evaluate_split,
    f1_score,
    load_gray,
    load_mask,
    mask_to_boxes,
)


class TestMaskToBoxes(unittest.TestCase):
    """掩码 → 真值框。"""

    def test_single_rectangle(self) -> None:
        mask = np.zeros((40, 50), dtype=bool)
        mask[10:20, 5:15] = True  # y=10..19, x=5..14 → 10×10
        boxes = mask_to_boxes(mask)
        self.assertEqual(boxes.shape, (1, 4))
        np.testing.assert_allclose(boxes[0], [5, 10, 15, 20])

    def test_two_components(self) -> None:
        mask = np.zeros((40, 40), dtype=bool)
        mask[2:6, 2:6] = True
        mask[20:24, 30:34] = True
        boxes = mask_to_boxes(mask)
        self.assertEqual(len(boxes), 2)

    def test_empty_mask(self) -> None:
        boxes = mask_to_boxes(np.zeros((10, 10), dtype=bool))
        self.assertEqual(boxes.shape, (0, 4))


class TestBoxesToMask(unittest.TestCase):
    """预测框 → 矩形掩码。"""

    def test_fills_exact_rectangle(self) -> None:
        boxes = np.array([[2.0, 3.0, 6.0, 8.0]])
        mask = boxes_to_mask(boxes, (20, 20))
        self.assertEqual(int(mask.sum()), 4 * 5)  # 宽 4 × 高 5
        self.assertTrue(mask[3, 2])
        self.assertFalse(mask[8, 2])  # y2 是开区间

    def test_clipped_to_image_bounds(self) -> None:
        """超出画面的框要被裁剪，不能抛异常或写出界。"""
        boxes = np.array([[-5.0, -5.0, 5.0, 5.0]])
        mask = boxes_to_mask(boxes, (10, 10))
        self.assertEqual(mask.shape, (10, 10))
        self.assertEqual(int(mask.sum()), 25)

    def test_empty_boxes(self) -> None:
        mask = boxes_to_mask(np.zeros((0, 4)), (8, 8))
        self.assertEqual(int(mask.sum()), 0)


class TestPixelAccumulator(unittest.TestCase):
    """像素级指标累积器。"""

    def test_perfect_overlap(self) -> None:
        m = np.zeros((10, 10), dtype=bool)
        m[2:5, 2:5] = True
        acc = PixelAccumulator()
        acc.add(m, m)
        self.assertAlmostEqual(acc.iou, 1.0)
        self.assertAlmostEqual(acc.niou, 1.0)
        self.assertAlmostEqual(acc.pd_pixel, 1.0)
        self.assertAlmostEqual(acc.fa_pixel_ppm, 0.0)

    def test_disjoint_sets(self) -> None:
        a = np.zeros((10, 10), dtype=bool)
        a[0:2, 0:2] = True
        b = np.zeros((10, 10), dtype=bool)
        b[8:10, 8:10] = True
        acc = PixelAccumulator()
        acc.add(a, b)
        self.assertAlmostEqual(acc.iou, 0.0)
        self.assertAlmostEqual(acc.pd_pixel, 0.0)
        self.assertGreater(acc.fa_pixel_ppm, 0.0)

    def test_niou_averages_over_nonempty_images(self) -> None:
        """nIoU 是逐图平均：一张 IoU=1、一张 IoU=0.5，结果应为 0.75。"""
        acc = PixelAccumulator()
        gt = np.zeros((4, 4), dtype=bool)
        gt[0:2, 0:2] = True
        acc.add(gt, gt)  # 完全命中 → IoU 1
        pred = np.zeros((4, 4), dtype=bool)
        pred[0:2, 0:2] = True
        pred[2:4, 2:4] = True  # 一半虚警 → IoU = 4/8 = 0.5
        acc.add(pred, gt)
        self.assertAlmostEqual(acc.niou, 0.75)

    def test_blank_image_not_penalized_in_niou(self) -> None:
        """空白图上"什么都没报"不应拉低 nIoU（并集为 0 不计入平均）。"""
        acc = PixelAccumulator()
        blank = np.zeros((5, 5), dtype=bool)
        acc.add(blank, blank)
        self.assertEqual(acc.nonempty, 0)
        self.assertAlmostEqual(acc.niou, 0.0)


class TestF1(unittest.TestCase):
    """F1 计算。"""

    def test_perfect(self) -> None:
        self.assertAlmostEqual(f1_score({"tp": 10, "fp": 0, "fn": 0}), 1.0)

    def test_zero(self) -> None:
        self.assertAlmostEqual(f1_score({"tp": 0, "fp": 5, "fn": 5}), 0.0)

    def test_balanced(self) -> None:
        # TP=6, FP=2, FN=2 → P=0.75, R=0.75, F1=0.75
        self.assertAlmostEqual(f1_score({"tp": 6, "fp": 2, "fn": 2}), 0.75)


class TestEndToEnd(unittest.TestCase):
    """用临时目录造迷你数据集，端到端跑评测。"""

    def _make_dataset(self, root: str, n: int = 4) -> None:
        """造 n 张小图：每张一个 5×5 亮斑，真值掩码对应同位置。"""
        img_dir = os.path.join(root, "test", "images")
        msk_dir = os.path.join(root, "test", "masks")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(msk_dir, exist_ok=True)

        rng = np.random.default_rng(1)
        for i in range(n):
            img = np.full((64, 64), 100, dtype=np.uint8) + rng.integers(-3, 4, (64, 64)).astype(np.uint8)
            mask = np.zeros((64, 64), dtype=np.uint8)
            y0, x0 = 10 + 8 * i, 12 + 6 * i
            img[y0 : y0 + 5, x0 : x0 + 5] = 220
            mask[y0 : y0 + 5, x0 : x0 + 5] = 255
            Image.fromarray(img, mode="L").save(os.path.join(img_dir, f"{i:06d}.png"))
            Image.fromarray(mask, mode="L").save(os.path.join(msk_dir, f"{i:06d}.png"))

    def test_full_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset(tmp)
            spec = DatasetSpec(name="MiniSet", dirname="mini", root=tmp)
            self.assertEqual(len(spec.pairs()), 4)

            # 完美检测器：直接把真值框返回（测试评测链路本身，不测检测器）
            def oracle(image: np.ndarray) -> np.ndarray:
                mask = image > 180
                return mask_to_boxes(mask)

            r = evaluate_split(spec, oracle, progress_every=0)
            self.assertEqual(r["n_images"], 4)
            self.assertEqual(r["n_gt"], 4)
            self.assertAlmostEqual(r["pd"], 1.0)
            self.assertEqual(r["fp"], 0)
            self.assertGreater(r["iou"], 0.9)
            self.assertEqual(r["tp"], 4)

    def test_empty_detector_reports_zero_pd(self) -> None:
        """检测器什么都不报时，Pd 应为 0、FN 等于真值数。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset(tmp)
            spec = DatasetSpec(name="MiniSet", dirname="mini", root=tmp)

            def blind(image: np.ndarray) -> np.ndarray:
                return np.zeros((0, 4))

            r = evaluate_split(spec, blind, progress_every=0)
            self.assertAlmostEqual(r["pd"], 0.0)
            self.assertEqual(r["fn"], r["n_gt"])
            self.assertEqual(r["fp"], 0)

    def test_rgb_image_converted_to_gray(self) -> None:
        """三通道图应被正确转成单通道灰度（真实数据集里 IRSTD/NUDT 是 RGB）。"""
        with tempfile.TemporaryDirectory() as tmp:
            rgb = np.zeros((8, 8, 3), dtype=np.uint8)
            rgb[:, :, 0] = 255  # 纯红
            path = os.path.join(tmp, "rgb.png")
            Image.fromarray(rgb, mode="RGB").save(path)
            gray = load_gray(path)
            self.assertEqual(gray.shape, (8, 8))
            # 纯红的亮度按 0.299 权重应约为 76
            self.assertAlmostEqual(float(gray.mean()), 76.0, delta=2.0)

    def test_mask_loading_is_boolean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mask = np.zeros((8, 8), dtype=np.uint8)
            mask[2:4, 2:4] = 255
            path = os.path.join(tmp, "m.png")
            Image.fromarray(mask, mode="L").save(path)
            loaded = load_mask(path)
            self.assertEqual(loaded.dtype, np.bool_)
            self.assertEqual(int(loaded.sum()), 4)


if __name__ == "__main__":
    unittest.main()
