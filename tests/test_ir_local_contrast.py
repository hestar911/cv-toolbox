"""LCM（Chen 2014）/ MPCM（Wei 2016）局部对比度显著图的单元测试。

覆盖四点：
    1. 亮目标增强、暗目标响应差异（LCM 只亮、MPCM 亮暗皆可）；
    2. 单向背景边缘抑制（相对方向配对的核心价值）；
    3. 多尺度覆盖、边界填充与非法参数；
    4. detect_contrast 端到端检测与 SCRG 增益口径。
"""

from __future__ import annotations

import unittest

import numpy as np

from projects.ir_small_target.detector import synthesize_scene, white_tophat
from projects.ir_small_target.patch_contrast import (
    _shift_blocks,
    detect_contrast,
    lcm_map,
    mpcm_map,
    scr_gain,
)


def _scene_with_target(sign: float = 1.0, shape: tuple[int, int] = (96, 96),
                       amp: float = 60.0) -> tuple[np.ndarray, int, int]:
    """平坦背景 + 单个 5×5 亮/暗小目标，返回 (图像, cx, cy)。"""
    img = np.full(shape, 100.0, dtype=np.float64)
    cx, cy = shape[1] // 2, shape[0] // 2
    img[cy - 2 : cy + 3, cx - 2 : cx + 3] += sign * amp
    return img, cx, cy


class TestLocalContrastMaps(unittest.TestCase):
    """显著图的数值性质与物理语义。"""

    def test_lcm_bright_target_and_dark_target(self) -> None:
        """LCM 假设目标更亮：亮目标响应强，暗目标被置 0。"""
        bright, cx, cy = _scene_with_target(+1.0)
        dark, _, _ = _scene_with_target(-1.0)
        r_bright = lcm_map(bright)
        r_dark = lcm_map(dark)
        self.assertGreater(float(r_bright[cy, cx]), 10.0)
        self.assertAlmostEqual(float(r_bright[10, 10]), 0.0)
        self.assertAlmostEqual(float(r_dark[cy, cx]), 0.0)

    def test_mpcm_detects_both_bright_and_dark_targets(self) -> None:
        """MPCM 的相对方向差值乘积对亮/暗目标对称响应。"""
        bright, cx, cy = _scene_with_target(+1.0)
        dark, _, _ = _scene_with_target(-1.0)
        rb = mpcm_map(bright, patch_sizes=(3, 5, 7))
        rd = mpcm_map(dark, patch_sizes=(3, 5, 7))
        self.assertGreater(float(rb[cy, cx]), 1e3)
        self.assertGreater(float(rd[cy, cx]), 1e3)
        self.assertAlmostEqual(float(rb[10, 10]), 0.0)
        self.assertAlmostEqual(float(rd[10, 10]), 0.0)

    def test_step_edge_is_suppressed(self) -> None:
        """单向亮/暗阶跃边缘：4 对相对方向必有一对异号，响应被压成 0。"""
        step = np.full((96, 96), 100.0)
        step[:, 48:] = 180.0
        for fn in (lcm_map, mpcm_map):
            r = fn(step)
            self.assertAlmostEqual(float(r.max()), 0.0, places=9)

    def test_shift_blocks_edge_padding(self) -> None:
        """常数图平移后仍为常数：edge 填充不制造人为暗边。"""
        m = np.full((16, 16), 42.0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                np.testing.assert_allclose(_shift_blocks(m, dy, dx, 3), 42.0)

    def test_multiscale_covers_larger_target(self) -> None:
        """大目标（15×15）需要大尺度子块：多尺度响应高于单尺度 3。"""
        img = np.full((96, 96), 100.0)
        img[40:55, 40:55] = 170.0
        small = mpcm_map(img, patch_sizes=(3,))
        multi = mpcm_map(img, patch_sizes=(3, 5, 7, 9))
        self.assertGreaterEqual(float(multi.max()), float(small.max()))
        self.assertGreater(float(multi.max()), 0.0)

    def test_invalid_params_raise(self) -> None:
        img = np.zeros((16, 16))
        with self.assertRaises(ValueError):
            lcm_map(img, patch_size=4)
        with self.assertRaises(ValueError):
            mpcm_map(img, patch_sizes=())
        with self.assertRaises(ValueError):
            mpcm_map(img, patch_sizes=(3, 6))
        with self.assertRaises(ValueError):
            mpcm_map(img, smooth_size=2)


class TestDetectContrast(unittest.TestCase):
    """端到端检测与 SCRG 指标。"""

    def test_detect_contrast_on_synthetic_sequence(self) -> None:
        """云杂波合成图上 LCM/MPCM 都能检出目标且输出合法框。

        LCM 的比值响应在非均匀背景上基线高（均值≈96），阈值系数需更小；
        MPCM 的乘积响应背景接近 0（均值≈0.36），可用更大 k 压虚警。
        """
        img, _ = synthesize_scene(clutter=20.0, seed=0)
        for method, k in (("lcm", 3.0), ("mpcm", 8.0)):
            boxes, scores = detect_contrast(
                img, method=method, k=k, min_area=2, max_area=64, threshold="std",
            )
            self.assertEqual(boxes.shape[1], 4)
            self.assertEqual(len(boxes), len(scores))
            self.assertGreater(len(boxes), 0)

    def test_scr_gain_mpcm_beats_tophat(self) -> None:
        """云杂波场景下 MPCM 的 SCRG 明显高于顶帽。"""
        img, gt = synthesize_scene(clutter=20.0, seed=0)
        g_top = scr_gain(img, white_tophat(img, 7), gt)
        g_mpcm = scr_gain(img, mpcm_map(img), gt)
        self.assertGreater(g_mpcm, g_top)
        self.assertGreater(g_mpcm, 0.0)

    def test_method_validation(self) -> None:
        with self.assertRaises(ValueError):
            detect_contrast(np.zeros((16, 16)), method="unknown")


if __name__ == "__main__":
    unittest.main()
