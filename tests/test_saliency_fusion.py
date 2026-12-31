"""多算子显著图归一化加权融合的单元测试。

覆盖四点：
    1. 四种归一化模式（std / mad / quantile / minmax）的数值正确性与常数图退化；
    2. build_saliency_maps 的算子分派、非法方法及参数透传；
    3. fuse_saliency 的加权求和语义、权重校验与共识增强性质；
    4. detect_fused 与 detect(response=...) 的端到端口径一致性。
"""

from __future__ import annotations

import unittest

import numpy as np

from projects.ir_small_target.detector import detect, synthesize_scene
from projects.ir_small_target.saliency_fusion import (
    DEFAULT_METHODS,
    DEFAULT_WEIGHTS,
    build_saliency_maps,
    detect_fused,
    fuse_saliency,
    normalize_saliency,
)


class TestNormalizeSaliency(unittest.TestCase):
    """归一化映射的数值性质。"""

    def test_constant_map_is_zero(self) -> None:
        """常数图没有起伏，所有模式都应输出全零。"""
        flat = np.full((12, 12), 37.0)
        for mode in ("std", "mad", "quantile", "minmax"):
            np.testing.assert_allclose(normalize_saliency(flat, mode=mode), 0.0, atol=1e-9)

    def test_std_matches_zscore_clipped(self) -> None:
        """std 模式等于截断负值后的 z-score。"""
        rng = np.random.default_rng(3)
        s = rng.uniform(0.0, 10.0, size=(16, 16))
        expected = np.clip((s - s.mean()) / s.std(), 0.0, None)
        np.testing.assert_allclose(normalize_saliency(s, mode="std", cap=None), expected)

    def test_minmax_rescales_to_unit_interval(self) -> None:
        """minmax 把最小值映到 0、最大值映到 1。"""
        s = np.array([[1.0, 3.0], [5.0, 9.0]])
        out = normalize_saliency(s, mode="minmax", cap=None)
        np.testing.assert_allclose(out, (s - 1.0) / 8.0)
        self.assertAlmostEqual(float(out.max()), 1.0)

    def test_mad_falls_back_on_sparse_map(self) -> None:
        """稀疏图（>50% 像素相同）MAD=0，回退到 std 而不是除 eps 爆炸。"""
        s = np.zeros((16, 16))
        s[4, 4] = 100.0
        out = normalize_saliency(s, mode="mad", cap=None)
        np.testing.assert_allclose(out, np.clip((s - np.median(s)) / s.std(), 0.0, None))

    def test_cap_and_invalid_mode(self) -> None:
        """限幅抑制极端尖峰；未知模式报错。"""
        s = np.array([[0.0, 100.0], [0.0, 0.0]])
        self.assertLessEqual(float(normalize_saliency(s, mode="quantile", cap=5.0).max()), 5.0)
        with self.assertRaises(ValueError):
            normalize_saliency(s, mode="unknown")


class TestBuildAndFuse(unittest.TestCase):
    """算子分派与加权融合语义。"""

    def test_build_maps_keys_and_shapes(self) -> None:
        """默认三个算子都返回与输入同形状的非负显著图。"""
        img = np.full((48, 48), 100.0)
        img[22:26, 22:26] = 180.0
        maps = build_saliency_maps(img, methods=DEFAULT_METHODS)
        self.assertEqual(tuple(maps), DEFAULT_METHODS)
        for arr in maps.values():
            self.assertEqual(arr.shape, img.shape)
            self.assertGreaterEqual(float(arr.min()), 0.0)
        with self.assertRaises(ValueError):
            build_saliency_maps(img, methods=("nope",))

    def test_fuse_matches_weighted_sum_of_normalized(self) -> None:
        """融合结果严格等于各路归一化后的加权和。"""
        img = np.full((48, 48), 100.0)
        img[22:26, 22:26] = 180.0
        maps = build_saliency_maps(img, methods=("tophat", "mpcm", "rlcm"))
        weights = (0.7, 0.2, 1.3)
        expected = sum(
            w * normalize_saliency(maps[m], mode="quantile", cap=20.0)
            for m, w in zip(("tophat", "mpcm", "rlcm"), weights)
        )
        np.testing.assert_allclose(fuse_saliency(maps=maps, weights=weights), expected)

    def test_weight_dict_and_zero_weight(self) -> None:
        """字典权重按方法名取值，未列出默认 1.0；0 权重不贡献。"""
        maps = {"tophat": np.ones((8, 8)) * 10.0, "rlcm": np.ones((8, 8)) * 50.0}
        only_top = fuse_saliency(
            maps=maps, methods=("tophat", "rlcm"), weights={"tophat": 1.0, "rlcm": 0.0},
        )
        np.testing.assert_allclose(only_top, normalize_saliency(maps["tophat"]))

    def test_consensus_boosts_multi_map_agreement(self) -> None:
        """同等幅度的凸起：三路共识的融合响应 ~3 倍于单路噪声尖峰。"""
        rng = np.random.default_rng(5)
        bg = rng.uniform(9.0, 11.0, size=(48, 48))
        maps = {m: bg.copy() for m in DEFAULT_METHODS}
        delta = 8.0
        # 单路虚警：只在 tophat 一路凸起
        maps["tophat"][6, 6] += delta
        # 真目标：三路算子同时凸起
        for m in DEFAULT_METHODS:
            maps[m][24, 24] += delta
        fused = fuse_saliency(maps=maps, weights=(1.0, 1.0, 1.0), cap=None)
        self.assertGreater(float(fused[24, 24]), float(fused[6, 6]) * 2.0)
        self.assertLess(float(fused[0, 0]), float(fused[6, 6]))

    def test_default_weights_and_validation(self) -> None:
        """默认权重与常见非法输入校验。"""
        self.assertEqual(set(DEFAULT_WEIGHTS), set(DEFAULT_METHODS))
        maps = {"tophat": np.ones((8, 8)), "mpcm": np.ones((8, 8)), "rlcm": np.ones((8, 8))}
        with self.assertRaises(ValueError):
            fuse_saliency()  # image 与 maps 同时缺失
        with self.assertRaises(ValueError):
            fuse_saliency(maps=maps, weights=(-1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            fuse_saliency(maps=maps, weights=(1.0, 1.0))
        with self.assertRaises(ValueError):
            fuse_saliency(maps=maps, methods=("tophat", "unknown"))
        with self.assertRaises(ValueError):
            fuse_saliency(maps={"tophat": np.ones((8, 8)), "mpcm": np.ones((9, 9))},
                          methods=("tophat", "mpcm"))
        # 全零权重返回全零图而不报错
        np.testing.assert_allclose(
            fuse_saliency(maps=maps, weights=(0.0, 0.0, 0.0)),
            np.zeros((8, 8)),
        )


class TestDetectFused(unittest.TestCase):
    """端到端检测口径与 detect(response=...) 一致。"""

    def test_detect_fused_matches_detect_response(self) -> None:
        """给定相同显著图与阈值，detect_fused 与 detect 输出逐元素一致。"""
        img, _ = synthesize_scene(clutter=20.0, seed=0)
        boxes_a, scores_a = detect_fused(img, k=8.0, min_area=2, max_area=64)
        fused = fuse_saliency(img)
        boxes_b, scores_b = detect(
            img, k=8.0, min_area=2, max_area=64, threshold="std", response=fused,
        )
        np.testing.assert_allclose(boxes_a, boxes_b)
        np.testing.assert_allclose(scores_a, scores_b)
        self.assertEqual(boxes_a.shape[1], 4)
        self.assertEqual(len(boxes_a), len(scores_a))

    def test_detect_fused_with_precomputed_maps(self) -> None:
        """预计算显著图路径与直接从图像计算的结果一致。"""
        img, _ = synthesize_scene(clutter=15.0, seed=1)
        maps = build_saliency_maps(img)
        b1, s1 = detect_fused(img, k=8.0, min_area=2, max_area=64, maps=maps)
        b2, s2 = detect_fused(img, k=8.0, min_area=2, max_area=64)
        np.testing.assert_allclose(b1, b2)
        np.testing.assert_allclose(s1, s2)


if __name__ == "__main__":
    unittest.main()
