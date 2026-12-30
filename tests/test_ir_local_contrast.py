"""LCM（Chen 2014）/ MPCM（Wei 2016）/ RLCM（Han 2018）局部对比度显著图的单元测试。

覆盖五点：
    1. 亮目标增强、暗目标响应差异（LCM/RLCM 只亮、MPCM 亮暗皆可）；
    2. 单向背景边缘抑制、均匀高亮背景消除（比差联合的核心价值）；
    3. PNHB（单像素高亮噪声）抑制与 top-K 块均值数值正确性；
    4. 多尺度覆盖、边界填充与非法参数；
    5. detect_contrast 端到端检测与 SCRG 增益口径。
"""

from __future__ import annotations

import unittest

import numpy as np

from projects.ir_small_target.detector import synthesize_scene, white_tophat
from projects.ir_small_target.patch_contrast import (
    _shift_blocks,
    _topk_pair_mean,
    detect_contrast,
    lcm_map,
    mpcm_map,
    rlcm_map,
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
        with self.assertRaises(ValueError):
            rlcm_map(img, scales=())
        with self.assertRaises(ValueError):
            rlcm_map(img, scales=((3, 2, 10),))
        with self.assertRaises(ValueError):
            _topk_pair_mean(img, 4, 1, 2)


class TestRLCM(unittest.TestCase):
    """Han 2018 比差联合相对局部对比度的数值性质。"""

    def test_topk_pair_mean_matches_brute_force(self) -> None:
        """分块 partition 的 top-K 均值与直接排序逐像素一致。"""
        rng = np.random.default_rng(7)
        img = rng.normal(100.0, 15.0, size=(23, 29))
        size, k1, k2 = 5, 3, 7
        m1, m2 = _topk_pair_mean(img, size, k1, k2)
        pad = size // 2
        padded = np.pad(img, pad, mode="edge")
        for y in (0, 3, 11, 22):
            for x in (0, 7, 14, 28):
                block = np.sort(padded[y:y + size, x:x + size].ravel())[::-1]
                # partition 用 float32 提速，允许 ~1e-5 的累加误差
                self.assertAlmostEqual(float(m1[y, x]), float(block[:k1].mean()), places=4)
                self.assertAlmostEqual(float(m2[y, x]), float(block[:k2].mean()), places=4)

    def test_bright_target_and_uniform_bright_background(self) -> None:
        """亮目标响应强；均匀高亮背景响应恒为 0（LCM 则会随背景灰度放大）。"""
        bright, cx, cy = _scene_with_target(+1.0)
        r = rlcm_map(bright)
        self.assertGreater(float(r[cy, cx]), 10.0)
        self.assertAlmostEqual(float(r[10, 10]), 0.0, places=9)
        for level in (50.0, 200.0, 1000.0):
            flat = np.full((48, 48), level)
            self.assertAlmostEqual(float(rlcm_map(flat).max()), 0.0, places=9)

    def test_step_edge_is_suppressed(self) -> None:
        """单向亮/暗阶跃边缘被 8 方向 min 压为 0。"""
        step = np.full((96, 96), 100.0)
        step[:, 48:] = 180.0
        self.assertAlmostEqual(float(rlcm_map(step).max()), 0.0, places=9)

    def test_pnhb_suppressed_by_k1_ge_2(self) -> None:
        """K₁≥2 时 2×2 真实目标强于单像素高亮噪声（PNHB）。"""
        img = np.full((64, 64), 100.0)
        img[20:22, 20:22] = 180.0
        img[40, 40] = 190.0
        r = rlcm_map(img)
        self.assertGreater(float(r[21, 21]), float(r[40, 40]))
        # K₁=1 会把单像素噪声放大到超过目标，这正是论文要求 K₁>1 的原因
        r_k1 = rlcm_map(img, scales=((3, 1, 2),))
        self.assertGreater(float(r_k1[40, 40]), float(r_k1[21, 21]))

    def test_bright_cloud_gradient_residual_is_small(self) -> None:
        """平滑高亮亮云（无目标）：RLCM 比差联合的梯度残留远低于 LCM。"""
        yy, xx = np.mgrid[0:64, 0:64]
        cloud = 150.0 + 60.0 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 12.0 ** 2))
        self.assertLess(float(rlcm_map(cloud).max()), float(lcm_map(cloud).max()) / 10.0)

    def test_dark_target_is_zero(self) -> None:
        """RLCM 沿用 LCM 的亮目标假设，暗目标响应为 0。"""
        dark, cx, cy = _scene_with_target(-1.0)
        self.assertAlmostEqual(float(rlcm_map(dark)[cy, cx]), 0.0, places=9)


class TestDetectContrast(unittest.TestCase):
    """端到端检测与 SCRG 指标。"""

    def test_detect_contrast_on_synthetic_sequence(self) -> None:
        """云杂波合成图上 LCM/MPCM/RLCM 都能检出目标且输出合法框。

        LCM 的比值响应在非均匀背景上基线高（均值≈96），阈值系数需更小；
        MPCM 的乘积响应背景接近 0（均值≈0.36），可用更大 k 压虚警；
        RLCM 响应更稀疏（多数像素严格为 0，MAD=0 不能用），且低 k 下目标与
        杂波会连成超过面积上限的大块，需 k≈18 才分离出目标核心。
        """
        img, _ = synthesize_scene(clutter=20.0, seed=0)
        for method, k in (("lcm", 3.0), ("mpcm", 8.0), ("rlcm", 18.0)):
            boxes, scores = detect_contrast(
                img, method=method, k=k, min_area=2, max_area=64, threshold="std",
            )
            self.assertEqual(boxes.shape[1], 4)
            self.assertEqual(len(boxes), len(scores))
            self.assertGreater(len(boxes), 0)

    def test_scr_gain_mpcm_beats_tophat(self) -> None:
        """云杂波场景下 MPCM/RLCM 的 SCRG 明显高于顶帽。"""
        img, gt = synthesize_scene(clutter=20.0, seed=0)
        g_top = scr_gain(img, white_tophat(img, 7), gt)
        g_mpcm = scr_gain(img, mpcm_map(img), gt)
        g_rlcm = scr_gain(img, rlcm_map(img), gt)
        self.assertGreater(g_mpcm, g_top)
        self.assertGreater(g_rlcm, g_top)
        self.assertGreater(g_mpcm, 0.0)

    def test_method_validation(self) -> None:
        with self.assertRaises(ValueError):
            detect_contrast(np.zeros((16, 16)), method="unknown")


if __name__ == "__main__":
    unittest.main()
