"""128 维 ReID 特征与 λ 加权混合代价的单元测试。

覆盖三件事：
    1. 描述子接口（128 维、L2 归一化、可插拔）与余弦距离的数值性质；
    2. 空间直方图相对全局 HSV 的关键增益——同色不同布局能分开、亮度变化不敏感；
    3. λ 混合代价的边界/线性性，以及 HybridReIDTracker 在减速遮挡与交叉场景
       里相对 SORT 的行为（IDSW 不退化、交叉场景外观权重更高时更稳）。
"""

from __future__ import annotations

import unittest

import numpy as np

from projects.motion_detect import evaluate_tracking, make_slowdown_clip
from projects.motion_detect.appearance import bhattacharyya, color_histogram
from projects.motion_detect.reid import (
    HybridReIDTracker,
    ReIDGallery,
    SpatialHistogramReID,
    adaptive_lambd,
    cosine_distance,
    cosine_distance_matrix,
    fuse_costs,
)


def _make_crossing_clip(seed: int = 3, n_frames: int = 60) -> dict:
    """合成"两目标同速相向、中途交叉"的序列，用于检验外观能否防止 ID 互换。

    与减速遮挡场景的区别：这里目标全程可见，外观证据始终干净；但交叉前后
    位置线索会互换（纯位置方法把两个 ID 对调），因此是 λ 外观权重的用武之地。
    真值行序固定为 [红 A(id=1), 青 B(id=2)]。

    Args:
        seed: 检测框抖动随机种子。
        n_frames: 序列长度。

    Returns:
        含 ``frames / gt_boxes / gt_ids / detections`` 的字典。
    """
    rng = np.random.default_rng(seed)
    h, w, side = 200, 320, 40
    frames, gt_boxes, gt_ids, dets = [], [], [], []
    for t in range(n_frames):
        image = np.full((h, w, 3), 0.55) + rng.normal(0, 0.01, (h, w, 3))
        ax, bx = 30 + t * 4.3, 270 - t * 4.3
        a_box = np.array([ax, 70, ax + side, 70 + side], dtype=np.float64)
        b_box = np.array([bx, 70, bx + side, 70 + side], dtype=np.float64)
        image[70:110, int(ax):int(ax) + side] = (0.9, 0.12, 0.10)
        image[70:110, int(bx):int(bx) + side] = (0.10, 0.65, 0.85)
        frames.append(np.clip(image, 0.0, 1.0))
        gt_boxes.append(np.stack([a_box, b_box]))
        gt_ids.append(np.array([1, 2], dtype=np.int64))
        dets.append(np.stack([a_box, b_box]) + rng.normal(0, 0.8, (2, 4)))
    return {
        "frames": frames, "gt_boxes": gt_boxes, "gt_ids": gt_ids, "detections": dets,
    }


class TestReIDDescriptors(unittest.TestCase):
    """128 维描述子与余弦距离的数值性质。"""

    def setUp(self) -> None:
        # 2×2 彩色方块 + 灰背景；box 覆盖两个目标
        self.image = np.full((100, 100, 3), 0.55, dtype=np.float64)
        self.image[20:60, 20:60] = (0.9, 0.12, 0.10)     # 红
        self.image[20:60, 60:100] = (0.10, 0.65, 0.85)   # 青
        self.boxes = np.array([[20, 20, 60, 60], [60, 20, 100, 60]], dtype=np.float64)
        self.extractor = SpatialHistogramReID()

    def test_descriptor_shape_and_l2_norm(self) -> None:
        """默认 128 维且每行 L2 归一化；空输入返回 (0,128) 不报错。"""
        desc = self.extractor(self.image, self.boxes)
        self.assertEqual(desc.shape, (2, 128))
        np.testing.assert_allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-12)
        empty = self.extractor(self.image, np.zeros((0, 4)))
        self.assertEqual(empty.shape, (0, 128))

    def test_cosine_distance_bounds_and_zero_vector(self) -> None:
        """余弦距离：同向量 0、正交 1、反向 2；零向量视为最不像。"""
        a = np.array([1.0, 0.0])
        self.assertAlmostEqual(cosine_distance(a, a), 0.0, places=12)
        self.assertAlmostEqual(cosine_distance(a, np.array([0.0, 1.0])), 1.0, places=12)
        self.assertAlmostEqual(cosine_distance(a, -a), 2.0, places=12)
        self.assertAlmostEqual(cosine_distance(a, np.zeros(2)), 2.0, places=12)
        with self.assertRaises(ValueError):
            cosine_distance(np.zeros(2), np.zeros(3))

    def test_cosine_matrix_matches_pairwise(self) -> None:
        """批量矩阵与逐对结果一致；零向量行列强制为 2。"""
        desc = self.extractor(self.image, self.boxes)
        mat = cosine_distance_matrix(desc, desc)
        self.assertEqual(mat.shape, (2, 2))
        np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-12)
        self.assertAlmostEqual(mat[0, 1], cosine_distance(desc[0], desc[1]), places=12)
        with_zero = cosine_distance_matrix(np.vstack([desc, np.zeros(128)]), desc)
        np.testing.assert_allclose(with_zero[2], 2.0)
        with self.assertRaises(ValueError):
            cosine_distance_matrix(np.zeros((2, 3)), np.zeros((2, 4)))

    def test_spatial_beats_global_histogram_on_layout(self) -> None:
        """同色但左右布局相反：全局 HSV 距离 0，空间特征距离接近 1。"""
        base = np.full((100, 100, 3), 0.55, dtype=np.float64)
        left_red = base.copy()
        left_red[20:80, 20:50] = (0.9, 0.10, 0.10)
        right_red = base.copy()
        right_red[20:80, 50:80] = (0.9, 0.10, 0.10)
        box = np.array([20, 20, 80, 80], dtype=np.float64)

        global_dist = bhattacharyya(color_histogram(left_red, box),
                                    color_histogram(right_red, box))
        spatial_dist = cosine_distance(
            self.extractor(left_red, box[None, :])[0],
            self.extractor(right_red, box[None, :])[0],
        )
        self.assertAlmostEqual(global_dist, 0.0, places=6)
        self.assertGreater(spatial_dist, 0.8)

    def test_illumination_robustness(self) -> None:
        """同一目标亮度减半后距离仍接近 0（V 不入特征，与 appearance.py 一致）。"""
        bright = self.image.copy()
        dark = self.image.copy()
        dark[20:60, 20:60] *= 0.5
        d1 = self.extractor(bright, self.boxes[:1])[0]
        d2 = self.extractor(dark, self.boxes[:1])[0]
        self.assertLess(cosine_distance(d1, d2), 0.05)

    def test_invalid_image_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.extractor(np.zeros((10, 10)), self.boxes)
        with self.assertRaises(ValueError):
            SpatialHistogramReID(grid=(0, 4))


class TestReIDGallery(unittest.TestCase):
    """多帧特征库的最小距离语义。"""

    def test_empty_and_zero_descriptor(self) -> None:
        gal = ReIDGallery(size=4)
        self.assertEqual(gal.distance(np.ones(128)), 2.0)
        gal.update(None)
        gal.update(np.zeros(128))
        self.assertEqual(len(gal), 0)
        self.assertEqual(gal.as_array().shape, (0, 0))

    def test_min_distance_and_capacity(self) -> None:
        """库满后只留最近 size 帧；距离取与历史任一帧的最小值。"""
        gal = ReIDGallery(size=2)
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        gal.update(a)
        gal.update(b)
        gal.update(np.array([1.0, 1.0]) / np.sqrt(2))
        self.assertEqual(len(gal), 2)
        self.assertAlmostEqual(gal.distance(a), 1.0 - 1 / np.sqrt(2), places=12)
        np.testing.assert_allclose(gal.as_array(), np.stack([b, np.array([1.0, 1.0]) / np.sqrt(2)]))

    def test_invalid_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            ReIDGallery(size=0)

    def test_topk_and_decay_against_polluted_frame(self) -> None:
        """库中混入 1 帧异身份特征：min 被一票拉到 0，topk/decay 抗住。"""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        for mode, kw in (("min", {}), ("topk", {"top_k": 2}), ("decay", {"decay": 0.6})):
            gal = ReIDGallery(size=8, mode=mode, **kw)
            for _ in range(7):
                gal.update(a)         # 7 帧真身份
            gal.update(b)             # 最后混入 1 帧污染特征
            d = gal.distance(b)       # 查询污染目标的描述子
            if mode == "min":
                self.assertAlmostEqual(d, 0.0, places=12)
            else:
                self.assertGreater(d, 0.3, f"{mode} 应抵抗单帧污染，得到 {d}")
        # 库为空/零向量仍返回 2；非法参数应抛错
        self.assertEqual(ReIDGallery(mode="decay").distance(b), 2.0)
        with self.assertRaises(ValueError):
            ReIDGallery(mode="unknown")
        with self.assertRaises(ValueError):
            ReIDGallery(mode="decay", decay=0.0)


class TestFuseCosts(unittest.TestCase):
    """λ 混合代价的边界与线性性。"""

    def setUp(self) -> None:
        self.app = np.array([[0.1, 0.9], [0.8, 0.2]])
        self.motion = np.array([[0.9, 0.1], [0.2, 0.8]])

    def test_boundaries(self) -> None:
        np.testing.assert_allclose(fuse_costs(self.app, self.motion, 0.0), self.motion)
        np.testing.assert_allclose(fuse_costs(self.app, self.motion, 1.0), self.app)

    def test_linearity(self) -> None:
        half = fuse_costs(self.app, self.motion, 0.5)
        np.testing.assert_allclose(half, (self.app + self.motion) / 2.0)
        self.assertLessEqual(half.max(), 1.0)
        self.assertGreaterEqual(half.min(), 0.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            fuse_costs(self.app, np.zeros((3, 2)), 0.5)
        with self.assertRaises(ValueError):
            fuse_costs(self.app, self.motion, 1.5)
        with self.assertRaises(ValueError):
            fuse_costs(self.app, self.motion, -0.1)

    def test_pairwise_lambda(self) -> None:
        """逐对 λ 矩阵按元素融合，形状不符或越界抛错。"""
        w = np.array([[0.0, 1.0], [0.25, 0.75]])
        expected = w * self.app + (1.0 - w) * self.motion
        np.testing.assert_allclose(fuse_costs(self.app, self.motion, w), expected)
        with self.assertRaises(ValueError):
            fuse_costs(self.app, self.motion, np.array([0.5, 0.5]))
        with self.assertRaises(ValueError):
            fuse_costs(self.app, self.motion, np.full((2, 2), 1.2))


class TestAdaptiveLambda(unittest.TestCase):
    """按证据质量逐对调权的数值性质。"""

    def test_polluted_detection_drops_lambda(self) -> None:
        """所有轨迹与检测的外观都远（污染帧）→ λ 压到下限，交给位置。"""
        app = np.array([[0.55], [0.60]])   # 超过 appearance_threshold/2 = 0.25
        mot = np.array([[0.02], [0.90]])
        w = adaptive_lambd(app, mot, lambd=0.7)
        np.testing.assert_allclose(w, np.zeros((2, 1)), atol=1e-12)
        np.testing.assert_allclose(fuse_costs(app, mot, w), mot)

    def test_clean_appearance_keeps_high_lambda(self) -> None:
        """外观干净且对正确配对有判别优势时，λ 向上接近上限。"""
        app = np.array([[0.02, 0.90], [0.90, 0.02]])
        mot = np.array([[0.05, 0.05], [0.05, 0.05]])   # 位置无判别力
        w = adaptive_lambd(app, mot, lambd=0.7, adapt_strength=0.6)
        self.assertGreater(float(w[0, 0]), 0.9)
        self.assertGreater(float(w[0, 0]) - float(w[0, 1]), 0.25)
        cost = fuse_costs(app, mot, w)
        # 正确配对的总代价明显低于互换配对
        self.assertLess(cost[0, 0] + cost[1, 1], cost[0, 1] + cost[1, 0])

    def test_motion_dominant_lowers_lambda(self) -> None:
        """位置拉开差距、外观无判别力时 λ 下压，避免外观噪声干扰。"""
        app = np.full((2, 2), 0.05)
        mot = np.array([[0.02, 0.90], [0.90, 0.02]])
        w = adaptive_lambd(app, mot, lambd=0.7, adapt_strength=0.6)
        self.assertLess(float(w[0, 0]), 0.3)
        self.assertGreater(float(w[0, 1]) - float(w[0, 0]), 0.2)

    def test_bounds_and_invalid_params(self) -> None:
        """单候选退化到 λ 下限（质量调制），非法参数抛错。"""
        w = adaptive_lambd(np.array([[0.02]]), np.array([[0.1]]),
                           lambd=0.7, lambd_min=0.2, lambd_max=0.8)
        self.assertGreaterEqual(float(w[0, 0]), 0.2)
        self.assertLessEqual(float(w[0, 0]), 0.8)
        with self.assertRaises(ValueError):
            adaptive_lambd(np.ones((1, 2)), np.ones((2, 2)), 0.5)
        with self.assertRaises(ValueError):
            adaptive_lambd(np.ones((1, 1)), np.ones((1, 1)), 1.5)
        with self.assertRaises(ValueError):
            adaptive_lambd(np.ones((1, 1)), np.ones((1, 1)), 0.5, lambd_min=0.8, lambd_max=0.2)


class TestHybridReIDTracker(unittest.TestCase):
    """端到端跟踪：λ 边界、可插拔注入、交叉场景不退化。"""

    def test_lambda_validation(self) -> None:
        with self.assertRaises(ValueError):
            HybridReIDTracker(lambd=2.0)

    def test_pluggable_extractor(self) -> None:
        """注入自定义 extractor（含 CNN 形状的 128 维向量）能直接驱动关联。"""
        class ConstantExtractor:
            """给所有检测返回同一个 128 维单位向量，模拟零区分度的 CNN。"""

            def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
                v = np.zeros(128, dtype=np.float64)
                v[0] = 1.0
                return np.tile(v, (len(boxes), 1))

        tracker = HybridReIDTracker(
            lambd=1.0, extractor=ConstantExtractor(), max_age=30, min_hits=1,
            appearance_threshold=0.5,
        )
        dets = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float64)
        outs = tracker.update(dets, image=np.zeros((100, 200, 3)))
        self.assertEqual(len(outs), 2)
        # 全同特征下不产生期望之外的 ID 跳变：再次更新同一组框，ID 应沿用
        outs2 = tracker.update(dets, image=np.zeros((100, 200, 3)))
        self.assertEqual({o["id"] for o in outs}, {o["id"] for o in outs2})

    def test_crossing_scene_appearance_weight_helps(self) -> None:
        """交叉场景：λ=1（纯外观）的 IDSW 不高于 λ=0（纯位置）。"""
        clip = _make_crossing_clip()
        idsw = {}
        for lam in (0.0, 1.0):
            tracker = HybridReIDTracker(
                lambd=lam, max_age=10, min_hits=1, appearance_threshold=0.5,
            )
            outs = [
                tracker.update(d, image=f)
                for f, d in zip(clip["frames"], clip["detections"])
            ]
            idsw[lam] = evaluate_tracking(clip["gt_boxes"], clip["gt_ids"], outs)["idsw"]
        self.assertLessEqual(idsw[1.0], idsw[0.0])
        self.assertGreaterEqual(idsw[0.0], 0)

    def test_no_image_falls_back_to_iou(self) -> None:
        """不传图像/描述子时退回 SORT 的 IoU + 马氏兜底，不崩且输出稳定。"""
        tracker = HybridReIDTracker(max_age=10, min_hits=1)
        dets = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float64)
        out1 = tracker.update(dets)
        out2 = tracker.update(dets)
        self.assertEqual(len(out1), 2)
        self.assertEqual({o["id"] for o in out1}, {o["id"] for o in out2})

    def test_adaptive_lambda_helps_polluted_reappearance(self) -> None:
        """减速遮挡重现帧外观被污染：自适应 λ 的 IDSW 不高于常数 λ=0.7。"""
        clip = make_slowdown_clip()
        idsw = {}
        for adaptive in (False, True):
            tracker = HybridReIDTracker(
                lambd=0.7, adaptive=adaptive, max_age=30, min_hits=1,
                appearance_threshold=0.5,
            )
            outs = [
                tracker.update(d, image=f)
                for f, d in zip(clip["frames"], clip["detections"])
            ]
            idsw[adaptive] = evaluate_tracking(
                clip["gt_boxes"], clip["gt_ids"], outs
            )["idsw"]
        self.assertLessEqual(idsw[True], idsw[False])
        self.assertEqual(idsw[True], 0)

    def test_gallery_modes_are_wired_into_tracker(self) -> None:
        """三种 gallery 口径都能驱动跟踪，且轨迹特征库继承了配置。"""
        dets = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float64)
        img = np.zeros((100, 160, 3), dtype=np.float64)
        img[10:50, 10:50] = (0.9, 0.1, 0.1)
        img[10:50, 100:140] = (0.1, 0.6, 0.9)
        for mode in ("min", "topk", "decay"):
            tracker = HybridReIDTracker(
                lambd=0.7, adaptive=True, gallery_mode=mode, max_age=10, min_hits=1
            )
            outs = tracker.update(dets, image=img)
            self.assertEqual(len(outs), 2)
            self.assertTrue(all(t.gallery.mode == mode for t in tracker.tracks))


if __name__ == "__main__":
    unittest.main()
