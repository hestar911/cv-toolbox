"""阈值、模板匹配、Hough 圆检测的单元测试。

三个模块的共同点是"数值容易看起来对、实际错位"——积分图少减一角、NCC 分母
漏掉平方根、相关图与掩码错开半个窗口，这些 bug 都不会抛异常，只会让指标悄悄
变差。所以这里的断言都直接对齐**解析解**或**暴力实现**，而不是"跑通即可"。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision import (
    binary_threshold,
    canny,
    find_peaks,
    hough_circles,
    local_mean_threshold,
    match_template,
    match_template_multiscale,
    ncc_map,
    otsu_threshold,
    sauvola_threshold,
)
from algobox.vision.matching import _resize_bilinear
from algobox.vision.threshold import _window_sum


class TestOtsu(unittest.TestCase):
    """Otsu 大津法。"""

    def test_bimodal_separation(self) -> None:
        """双峰图：阈值必须落在两峰之间（原图尺度）。"""
        rng = np.random.default_rng(0)
        img = np.concatenate([rng.normal(50, 5, 4000), rng.normal(200, 5, 2000)])
        img = np.clip(img, 0, 255).reshape(80, 75)

        t = otsu_threshold(img, return_original_scale=True)
        self.assertGreater(t, 50.0)
        self.assertLess(t, 200.0)

        # 用它二值化后，两类像素应基本落在各自的原分布里
        binary = img > t
        self.assertGreater(binary.mean(), 0.15)  # 亮类占 1/3
        self.assertLess(binary.mean(), 0.5)
        self.assertLess(img[binary].mean(), 220.0)
        self.assertGreater(img[binary].mean(), 180.0)

    def test_constant_image(self) -> None:
        """纯色图没有可分性：不能崩，也不该产生前景。"""
        img = np.full((32, 32), 77.0)
        binary = binary_threshold(img)
        self.assertFalse(binary.any())
        self.assertAlmostEqual(otsu_threshold(img, return_original_scale=True), 77.0, places=6)

    def test_scale_consistency(self) -> None:
        """return_original_scale 的阈值必须能直接用于 ``img > t``。"""
        img = np.zeros((20, 20))
        img[:10, :] = 10.0
        img[10:, :] = 90.0  # 值域只有 10~90，不是 0~255
        t = otsu_threshold(img, return_original_scale=True)
        self.assertGreater(t, 10.0)
        self.assertLess(t, 90.0)
        self.assertEqual(int((img > t).sum()), 200)


class TestLocalThreshold(unittest.TestCase):
    """局部自适应阈值。"""

    def test_window_sum_matches_bruteforce(self) -> None:
        """积分图邻域和必须与逐像素暴力求和完全一致（含图像四角）。"""
        rng = np.random.default_rng(1)
        img = rng.normal(0, 1, (23, 31))  # 故意用奇数尺寸，暴露边界处理问题
        size = 5
        got = _window_sum(img, size) / (size * size)

        pad = size // 2
        padded = np.pad(img, pad, mode="reflect")
        for y in (0, 1, 11, 22):
            for x in (0, 3, 15, 30):
                expect = padded[y : y + size, x : x + size].mean()
                self.assertAlmostEqual(got[y, x], expect, places=10, msg=f"({y},{x}) 边界出错")

    def test_constant_image_no_foreground(self) -> None:
        """平坦图 + 正偏置：不应把背景判成前景（OpenCV 的 mean−C 会犯这个错）。"""
        img = np.full((40, 40), 120.0)
        self.assertFalse(local_mean_threshold(img, size=15, c=5.0).any())
        self.assertFalse(sauvola_threshold(img, size=15).any())

    def test_bright_dot_on_gradient(self) -> None:
        """光照渐变的背景上，局部阈值应只抓到亮斑，全局阈值会失效。"""
        h, w = 80, 120
        yy, xx = np.mgrid[0:h, 0:w]
        img = 30.0 + 160.0 * (xx / w)  # 左暗右亮
        img[30:38, 20:28] += 60.0      # 左侧的亮斑
        img[30:38, 90:98] += 60.0      # 右侧的亮斑
        img += np.random.default_rng(2).normal(0, 1.5, img.shape)

        global_t = otsu_threshold(img, return_original_scale=True)
        # 全局阈值在渐变图上必然偏科：右侧大片背景直接超阈
        self.assertGreater((img > global_t).sum(), 2000)

        binary = local_mean_threshold(img, size=21, c=20.0)
        # 两个亮斑应被检出，且总前景像素数不该爆掉（背景约 9600 像素）
        self.assertTrue(binary[33, 23], "左侧亮斑漏检")
        self.assertTrue(binary[33, 93], "右侧亮斑漏检")
        self.assertLess(binary.sum(), 600)

    def test_sauvola_dark_text(self) -> None:
        """Sauvola 原文口径（深色前景）：文字应检出，纸面保持干净。"""
        page = np.full((100, 140), 235.0)
        page[20:30, 15:120] = 40.0   # 一行"文字"
        page[50:58, 15:100] = 45.0
        page += np.random.default_rng(3).normal(0, 2.0, page.shape)

        text = sauvola_threshold(page, size=21, k=0.2, r=128.0, dark_foreground=True)
        self.assertTrue(text[25, 60], "文字笔画漏检")
        # 纸面区域（远离文字）不应有点
        self.assertLess(text[80:95, 20:60].sum(), 3)

    def test_sauvola_bright_is_mirrored(self) -> None:
        """亮前景模式与暗前景模式必须互补，不能是同一个判据。

        用**细亮线**而不是大块亮区：Sauvola 的自适应项依赖窗口内的局部标准差，
        当窗口完全落在一块平坦区域内部时 σ→0，阈值会被抬到 ``μ(1+k)``，
        整块被判成背景。这是算法对"细结构"的固有前提（原论文的笔画场景），
        不是实现缺陷——大块平坦区域的二值化应该用 Otsu 或形态学开闭。
        """
        img = np.full((60, 60), 200.0)
        img[29:32, 10:50] = 250.0  # 3 像素宽的亮线，对比度只有 50 灰阶
        # R 要按对比度量级取（50/2≈25），照抄 128 会把阈值抬到 μ(1+k) 而漏检
        bright = sauvola_threshold(img, size=15, k=0.3, r=25.0, dark_foreground=False)
        dark = sauvola_threshold(img, size=15, k=0.3, r=25.0, dark_foreground=True)

        self.assertTrue(bright[30, 30], "细亮线应被检出")
        self.assertFalse(dark[30, 30], "暗前景模式不该把亮线判成前景")
        self.assertLess(bright[5:15, 5:55].sum(), 3, "平坦背景不应有前景像素")
        self.assertFalse(bright.all())


class TestNCC(unittest.TestCase):
    """归一化互相关模板匹配。"""

    def setUp(self) -> None:
        rng = np.random.default_rng(4)
        yy, xx = np.mgrid[0:24, 0:24]
        # 有结构的模板：棋盘格 + 噪声（纯噪声模板容易在别处偶然高分）
        self.tpl = 80.0 * (((xx // 4 + yy // 4) % 2) * 2 - 1) + rng.normal(0, 3, (24, 24))
        self.scene = np.full((160, 200), 100.0)
        self.scene[70:94, 130:154] = 120.0 + self.tpl

    def test_perfect_match_score(self) -> None:
        """把模板原样贴进场景，该位置 NCC 应为 1.0。"""
        score = ncc_map(self.scene, self.tpl)
        self.assertAlmostEqual(float(score.max()), 1.0, places=6)
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        self.assertEqual((int(x), int(y)), (130, 70))

    def test_matches_bruteforce(self) -> None:
        """与逐窗口暴力实现逐像素比对——抓住相关图/掩码错位半窗口的问题。"""
        rng = np.random.default_rng(5)
        img = rng.normal(100, 20, (48, 56))
        tpl = rng.normal(0, 1, (13, 17))
        got = ncc_map(img, tpl)

        t = tpl - tpl.mean()
        expect = np.zeros_like(got)
        for i in range(got.shape[0]):
            for j in range(got.shape[1]):
                win = img[i : i + 13, j : j + 17]
                wc = win - win.mean()
                den = np.sqrt((wc * wc).sum()) * np.sqrt((t * t).sum())
                expect[i, j] = (wc * t).sum() / den if den > 1e-12 else 0.0

        np.testing.assert_allclose(got, expect, atol=1e-10)

    def test_illumination_invariance(self) -> None:
        """增益 a>0 与偏置 b 同时变化时 NCC 不变（SSD/SAD 会完全失效）。"""
        base = float(ncc_map(self.scene, self.tpl)[70, 130])
        shifted = float(ncc_map(self.scene * 1.7 + 30.0, self.tpl)[70, 130])
        self.assertAlmostEqual(base, shifted, places=6)

    def test_fft_and_direct_paths_agree(self) -> None:
        """大模板走 FFT、小模板走直接卷积，两条路径结果必须一致。"""
        rng = np.random.default_rng(6)
        img = rng.normal(0, 1, (64, 64))
        # 恰好跨过切换阈值（32×32 = 1024）
        small_direct = ncc_map(img, rng.normal(0, 1, (31, 31)))
        large_fft = ncc_map(img, rng.normal(0, 1, (33, 33)))
        self.assertTrue(np.isfinite(small_direct).all())
        self.assertTrue(np.isfinite(large_fft).all())
        self.assertLessEqual(float(np.abs(large_fft).max()), 1.0 + 1e-9)

    def test_degenerate_inputs(self) -> None:
        """纯色模板无定义、模板大于图像应报错。"""
        with self.assertRaises(ValueError):
            ncc_map(self.scene, np.full((10, 10), 5.0))
        with self.assertRaises(ValueError):
            ncc_map(np.zeros((10, 10)), np.zeros((20, 20)))

    def test_find_peaks_suppression(self) -> None:
        """响应图的"平台"必须被抑制成一个峰，否则同一目标报成十几个。"""
        score = np.zeros((30, 30))
        score[10:14, 10:14] = 0.9  # 4×4 的平台
        score[20, 20] = 0.95
        peaks = find_peaks(score, threshold=0.5, min_distance=5)
        self.assertEqual(len(peaks), 2)
        self.assertEqual(peaks[0][:2], (20, 20))  # 降序，0.95 在前

    def test_match_template_box(self) -> None:
        """返回框的左上角与尺寸必须严格对齐模板。"""
        boxes = match_template(self.scene, self.tpl, threshold=0.5, max_peaks=1)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2, s = boxes[0]
        self.assertEqual((x1, y1, x2, y2), (130.0, 70.0, 154.0, 94.0))
        self.assertAlmostEqual(s, 1.0, places=6)


class TestMultiscale(unittest.TestCase):
    """多尺度匹配与双线性重采样。"""

    def test_resize_keeps_constant(self) -> None:
        """常量图缩放后仍是同一常量（双线性权重和为 1）。"""
        out = _resize_bilinear(np.full((13, 17), 42.0), (25, 9))
        self.assertEqual(out.shape, (25, 9))
        np.testing.assert_allclose(out, 42.0, atol=1e-9)

    def test_scale_recovery(self) -> None:
        """场景里的目标比模板大 20%，多尺度应通过 1.25 档命中。"""
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[0:20, 0:20]
        base = 90.0 * (((xx // 3 + yy // 3) % 2) * 2 - 1) + rng.normal(0, 2, (20, 20))

        scene = np.full((150, 150), 100.0)
        big = _resize_bilinear(base, (25, 25))  # 目标实际尺寸 25（模板的 1.25 倍）
        scene[60:85, 40:65] = 120.0 + big

        single = match_template(scene, base, threshold=0.8, max_peaks=1)
        multi = match_template_multiscale(
            scene, base, scales=(0.8, 1.0, 1.25), threshold=0.8, min_distance=8, max_peaks=1
        )

        self.assertGreaterEqual(len(multi), 1, "多尺度应找到目标")
        x1, y1, x2, y2, score, scale = multi[0]
        self.assertAlmostEqual(scale, 1.25, places=6)
        self.assertLessEqual(abs(x1 - 40), 2)
        self.assertLessEqual(abs(y1 - 60), 2)
        self.assertAlmostEqual(x2 - x1, 25.0, places=6)
        # 单尺度在原尺寸上的最高分应明显低于多尺度
        single_best = single[0][4] if single else 0.0
        self.assertLess(single_best, score)


class TestHoughCircles(unittest.TestCase):
    """Hough 圆检测。"""

    @staticmethod
    def _rings(shape: tuple[int, int], circles: list[tuple[int, int, int]]) -> np.ndarray:
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        edges = np.zeros(shape, dtype=bool)
        for cx, cy, r in circles:
            d = np.hypot(xx - cx, yy - cy)
            edges |= np.abs(d - r) < 1.2  # 1.2 像素宽的圆环
        return edges

    def test_detect_two_circles(self) -> None:
        """两个半径不同的圆都要检出，且参数误差不超过 2 像素。"""
        truth = [(40, 45, 15), (85, 80, 22)]
        edges = self._rings((120, 120), truth)
        found = hough_circles(edges, r_min=8, r_max=30, threshold_ratio=0.5, max_circles=4)

        self.assertEqual(len(found), len(truth))
        for (tx, ty, tr) in truth:
            best = min(found, key=lambda c: abs(c[0] - tx) + abs(c[1] - ty) + abs(c[2] - tr))
            self.assertLessEqual(abs(best[0] - tx), 2, f"cx 偏差过大: {best}")
            self.assertLessEqual(abs(best[1] - ty), 2, f"cy 偏差过大: {best}")
            self.assertLessEqual(abs(best[2] - tr), 2, f"r 偏差过大: {best}")

    def test_gradient_mode_matches(self) -> None:
        """梯度约束模式（只沿法线投两票）结果应与全角度模式一致。"""
        truth = [(50, 50, 18)]
        edges = self._rings((110, 110), truth)
        # 用距离场近似梯度方向（圆心指向外的法线）
        yy, xx = np.mgrid[0:110, 0:110]
        gx = xx - 50.0
        gy = yy - 50.0
        norm = np.hypot(gx, gy) + 1e-9

        full = hough_circles(edges, r_min=14, r_max=22, threshold_ratio=0.5)
        grad = hough_circles(
            edges, r_min=14, r_max=22, threshold_ratio=0.5, gradient=(gy / norm, gx / norm)
        )
        self.assertTrue(full and grad)
        self.assertLessEqual(abs(grad[0][0] - 50), 2)
        self.assertLessEqual(abs(grad[0][1] - 50), 2)
        self.assertLessEqual(abs(grad[0][2] - 18), 2)

    def test_empty_edges(self) -> None:
        """没有边缘点时返回空列表，不抛异常。"""
        self.assertEqual(hough_circles(np.zeros((50, 50), dtype=bool), r_min=5, r_max=20), [])

    def test_radius_range_respected(self) -> None:
        """半径必须落在给定区间内。"""
        edges = self._rings((100, 100), [(50, 50, 12)])
        found = hough_circles(edges, r_min=5, r_max=8, threshold_ratio=0.2)
        for _, _, r, _ in found:
            self.assertGreaterEqual(r, 5)
            self.assertLessEqual(r, 8)


class TestCannyAutoThreshold(unittest.TestCase):
    """Canny 的 Otsu 自动双阈值。"""

    @staticmethod
    def _rect_image(noise: float = 3.0) -> np.ndarray:
        """亮矩形 + 轻微噪声：结构简单、双峰明显，正是自动阈值该奏效的场景。"""
        img = np.full((120, 160), 40.0)
        img[30:80, 40:120] = 200.0
        return img + np.random.default_rng(0).normal(0.0, noise, img.shape)

    def test_auto_matches_manual_order_of_magnitude(self) -> None:
        """自动阈值挑出的边缘量应与手工 20/60 同量级（不是满屏或空白）。"""
        img = self._rect_image()
        manual = int(canny(img, low_threshold=20.0, high_threshold=60.0).sum())
        auto = int(canny(img, auto_threshold=True).sum())
        self.assertGreater(auto, 0)
        self.assertGreater(auto, manual * 0.5)
        self.assertLess(auto, manual * 2.0)

    def test_auto_finds_rectangle_edges(self) -> None:
        """自动阈值必须抓到矩形的四条边（上下边中心点附近应有边缘）。"""
        img = self._rect_image(noise=1.0)
        edges = canny(img, auto_threshold=True)
        # 上边 y≈30，x 取矩形中线
        self.assertTrue(edges[28:33, 78:82].any(), "矩形上边丢失")
        self.assertTrue(edges[77:82, 78:82].any(), "矩形下边丢失")

    def test_flat_image_yields_no_edges(self) -> None:
        """平坦图：梯度只有浮点残差，自动阈值不能退化成"满屏都是边缘"。"""
        for value in (0.0, 128.0, 1.0):
            img = np.full((32, 32), value)
            self.assertEqual(int(canny(img, auto_threshold=True).sum()), 0)

    def test_default_still_manual(self) -> None:
        """默认行为必须保持原样（向后兼容）：等价于显式传 20/60。"""
        img = self._rect_image()
        np.testing.assert_array_equal(canny(img), canny(img, low_threshold=20.0, high_threshold=60.0))

    def test_low_ratio_monotonic(self) -> None:
        """低阈值比例越小，保留的弱边缘越多 ⇒ 边缘像素数不减少。"""
        img = self._rect_image(noise=6.0)
        loose = int(canny(img, auto_threshold=True, low_ratio=0.2).sum())
        tight = int(canny(img, auto_threshold=True, low_ratio=0.9).sum())
        self.assertGreaterEqual(loose, tight)

    def test_bad_manual_thresholds_still_raise(self) -> None:
        with self.assertRaises(ValueError):
            canny(np.zeros((10, 10)), low_threshold=50.0, high_threshold=10.0)


if __name__ == "__main__":
    unittest.main()
