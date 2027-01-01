"""低秩稀疏 IPI（Gao 2013）与局部先验加权 IPI 的单元测试。

覆盖五点：
    1. patch-image 构造与折叠的严格互逆（stride=1/2，mean/max）；
    2. IALM 在"低秩背景 + 稀疏目标"合成矩阵上的分离正确性；
    3. 灰度增益不变性（归一化求解使 0~1 与 0~255 图像同参数可用）；
    4. 局部对比度先验权重在目标处更小、在平坦背景处更大；
    5. ipi_map 亮目标增强与 detect_ipi 端到端口径一致性。
"""

from __future__ import annotations

import unittest

import numpy as np

from projects.ir_small_target.detector import detect, synthesize_scene
from projects.ir_small_target.low_rank_sparse import (
    detect_ipi,
    fold_patches,
    ipi_decompose,
    ipi_map,
    local_prior_weights,
    patch_image,
)


class TestPatchImage(unittest.TestCase):
    """patch-image 构造、中心索引与折叠的数值正确性。"""

    def test_patch_image_mean_fold_roundtrip(self) -> None:
        """stride=1 / 2 全覆盖时，mean 折叠严格还原原图。"""
        rng = np.random.default_rng(11)
        img = rng.normal(100.0, 20.0, size=(17, 17))
        for stride in (1, 2):
            d, centers = patch_image(img, patch_size=5, stride=stride)
            self.assertEqual(d.shape[0], 25)
            np.testing.assert_allclose(fold_patches(d, img.shape, 5, stride, mode="mean"), img)
            # 抽查中心坐标与对应补丁左上角一致
            self.assertTrue(np.all(centers >= 2))
            self.assertTrue(np.all(centers <= 14))

    def test_fold_max_preserves_peak(self) -> None:
        """max 折叠保留单块峰值，不小于 mean 折叠。"""
        img = np.zeros((17, 17))
        img[8, 8] = 50.0
        d, _ = patch_image(img, patch_size=5, stride=2)
        f_mean = fold_patches(d, img.shape, 5, 2, mode="mean")
        f_max = fold_patches(d, img.shape, 5, 2, mode="max")
        self.assertAlmostEqual(float(f_max[8, 8]), 50.0)
        self.assertGreaterEqual(float(f_max[8, 8]), float(f_mean[8, 8]))


class TestIALM(unittest.TestCase):
    """RPCA / IALM 求解器的分离能力与尺度不变性。"""

    def test_recovers_low_rank_plus_sparse(self) -> None:
        """给定秩 2 背景 + 1% 大幅稀疏目标，IALM 能分离出稀疏支撑。"""
        rng = np.random.default_rng(0)
        d1, d2 = 9, 80
        u = rng.normal(size=(d1, 2))
        v = rng.normal(size=(2, d2))
        b_true = u @ v
        t_true = np.zeros((d1, d2))
        t_true[3, 10] = 20.0
        t_true[5, 42] = -18.0
        d = b_true + t_true
        b, t, info = ipi_decompose(d, max_iter=100, tol=1e-6)
        # 稀疏分量在真目标处显著，在其余位置接近 0
        self.assertGreater(float(abs(t[3, 10])), 10.0)
        self.assertGreater(float(abs(t[5, 42])), 10.0)
        self.assertLess(float(np.abs(t).max() - max(abs(t[3, 10]), abs(t[5, 42]))), 1.0)
        self.assertLess(float(np.linalg.norm(d - b - t) / np.linalg.norm(d)), 1e-5)
        self.assertGreater(info["iterations"], 0)
        self.assertAlmostEqual(info["lambda"], 1.0 / np.sqrt(d2))

    def test_scale_invariance(self) -> None:
        """Frobenius 归一化后，图像整体乘 10 只让显著图乘 10。"""
        img = np.full((48, 48), 100.0)
        img[22:26, 22:26] = 180.0
        s1, _ = ipi_map(img, patch_size=5, stride=2, max_iter=15)
        s2, _ = ipi_map(img * 10.0, patch_size=5, stride=2, max_iter=15)
        np.testing.assert_allclose(s2 / 10.0, s1, rtol=1e-5, atol=1e-6)

    def test_column_weights_reject_bad_input(self) -> None:
        """列权重形状/非负性校验。"""
        d = np.random.default_rng(1).normal(size=(9, 20))
        with self.assertRaises(ValueError):
            ipi_decompose(d, column_weights=np.ones(19))
        with self.assertRaises(ValueError):
            ipi_decompose(d, column_weights=np.full(20, -1.0))


class TestPriorAndMap(unittest.TestCase):
    """局部先验权重与端到端显著图/检测。"""

    def test_local_prior_weights_target_smaller(self) -> None:
        """RLCM 对比度先验在目标中心给出更小的惩罚权重，且均值为 1。"""
        img = np.full((64, 64), 100.0)
        img[30:35, 30:35] = 180.0
        w_none = local_prior_weights(img, patch_size=5, stride=2, prior="none")
        np.testing.assert_allclose(w_none, 1.0)
        w = local_prior_weights(img, patch_size=5, stride=2, prior="contrast", strength=5.0)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=6)
        # patch_image 的列为 (y0, x0) 的字典序，中心 (32,32) 对应左上角 (30,30)
        centers = [
            (y + 2, x + 2)
            for y in range(0, 64 - 5 + 1, 2)
            for x in range(0, 64 - 5 + 1, 2)
        ]
        w_at_target = w[centers.index((32, 32))]
        self.assertLess(float(w_at_target), float(w.mean()))

    def test_ipi_map_enhances_bright_target(self) -> None:
        """平坦背景上的亮目标经 IPI 分离后显著值远高于背景。"""
        img = np.full((64, 64), 100.0)
        img[30:35, 30:35] = 180.0
        for prior in ("none", "contrast"):
            s, info = ipi_map(img, patch_size=5, stride=2, max_iter=20, prior=prior)
            self.assertGreater(float(s[32, 32]), 10.0)
            self.assertAlmostEqual(float(s[5, 5]), 0.0, places=6)
            self.assertGreater(info["iterations"], 0)

    def test_detect_ipi_matches_detect_response(self) -> None:
        """detect_ipi 与 detect(response=ipi_map) 输出逐元素一致。"""
        img, _ = synthesize_scene(clutter=10.0, seed=0)
        boxes_a, scores_a = detect_ipi(
            img, k=5.0, min_area=2, max_area=64,
            patch_size=5, stride=3, max_iter=10,
        )
        sal, _ = ipi_map(img, patch_size=5, stride=3, max_iter=10)
        boxes_b, scores_b = detect(
            img, k=5.0, min_area=2, max_area=64, threshold="std", response=sal,
        )
        np.testing.assert_allclose(boxes_a, boxes_b)
        np.testing.assert_allclose(scores_a, scores_b)
        self.assertEqual(boxes_a.shape[1], 4)

    def test_invalid_params_raise(self) -> None:
        img = np.zeros((16, 16))
        with self.assertRaises(ValueError):
            patch_image(img, patch_size=4)
        with self.assertRaises(ValueError):
            patch_image(img, patch_size=5, stride=0)
        with self.assertRaises(ValueError):
            patch_image(img, patch_size=17)
        with self.assertRaises(ValueError):
            fold_patches(np.zeros((25, 1)), img.shape, 5, 1, mode="unknown")
        with self.assertRaises(ValueError):
            local_prior_weights(img, prior="unknown")
        with self.assertRaises(ValueError):
            ipi_map(img, patch_size=4)


if __name__ == "__main__":
    unittest.main()
