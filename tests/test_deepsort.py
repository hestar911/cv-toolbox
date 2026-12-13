"""外观特征与 DeepSORT 级联的单元测试。

断言分三层，全部锚在"能自己算出来的量"上：

* 数学性质：直方图归一化、Bhattacharyya 有界/对称/同分布为 0、色相环形不分家；
* 构件行为：特征库取最小距离、零描述子不入库、SORT 的代价矩阵接口保持向后兼容；
* 端到端：在带真值的合成序列上，DeepSORT 的 IDSW 必须严格少于 SORT 与 IoU 跟踪器，
  并且当 ``max_age`` 小于遮挡长度时**必须同样失败**（外观救不了一条已被删除的轨迹）。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.tracking import IoUTracker
from projects.motion_detect import (
    AppearanceGallery,
    DeepSortTracker,
    SORTTracker,
    bhattacharyya,
    color_histogram,
    describe_boxes,
    evaluate_tracking,
    make_slowdown_clip,
)
from projects.motion_detect.appearance import rgb_to_hsv
from projects.motion_detect.appearance_scene import SCENE

RED = (0.86, 0.10, 0.10)
ORANGE = (0.86, 0.44, 0.16)


def _solid(color: tuple[float, float, float], size: int = 40) -> np.ndarray:
    """生成一张纯色小图（RGB，[0,1]）。"""
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[:] = color
    return img


class TestRgbToHsv(unittest.TestCase):
    """HSV 转换的解析值。"""

    def test_primaries(self) -> None:
        self.assertAlmostEqual(float(rgb_to_hsv(np.array([[[1.0, 0.0, 0.0]]]))[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(rgb_to_hsv(np.array([[[0.0, 1.0, 0.0]]]))[0, 0, 0]), 1 / 3)
        self.assertAlmostEqual(float(rgb_to_hsv(np.array([[[0.0, 0.0, 1.0]]]))[0, 0, 0]), 2 / 3)

    def test_gray_has_zero_saturation(self) -> None:
        hsv = rgb_to_hsv(np.array([[[0.4, 0.4, 0.4]]]))[0, 0]
        self.assertAlmostEqual(float(hsv[1]), 0.0)
        self.assertAlmostEqual(float(hsv[2]), 0.4)

    def test_scaling_is_hue_invariant(self) -> None:
        """整体乘一个系数（均匀变亮/变暗）不改变 H 与 S——这是选 HSV 的理由。"""
        base = np.array([[[0.8, 0.2, 0.1]]])
        dim = np.array([[[0.4, 0.1, 0.05]]])
        h1, s1 = rgb_to_hsv(base)[0, 0, :2]
        h2, s2 = rgb_to_hsv(dim)[0, 0, :2]
        self.assertAlmostEqual(float(h1), float(h2), places=9)
        self.assertAlmostEqual(float(s1), float(s2), places=9)


class TestColorHistogram(unittest.TestCase):
    """直方图的归一化、维度与退化行为。"""

    def test_normalized_and_sized(self) -> None:
        hist = color_histogram(_solid(RED), [0, 0, 40, 40])
        self.assertEqual(hist.shape, (12 * 4,))
        self.assertAlmostEqual(float(hist.sum()), 1.0, places=12)

    def test_gray_returns_empty(self) -> None:
        """灰度目标的 S≈0，全部像素被丢弃 → 全零直方图（不是崩溃）。"""
        hist = color_histogram(_solid((0.5, 0.5, 0.5)), [0, 0, 40, 40])
        self.assertFalse(np.any(hist > 0))

    def test_box_clipped_to_image(self) -> None:
        """框越界要裁剪，不能抛 IndexError。"""
        hist = color_histogram(_solid(RED), [-20, -20, 200, 200])
        self.assertAlmostEqual(float(hist.sum()), 1.0, places=12)

    def test_hue_wraparound_is_not_split(self) -> None:
        """色相 0.999 与 0.001 只差一个 bin：软分箱后距离应远小于硬分箱的 1.0。"""
        near_zero = _solid((0.9, 0.1, 0.1))          # 红，色相 ≈ 0
        near_one = _solid((0.9, 0.098, 0.1))         # 仍红，色相略偏负 → 环绕到 ~1
        dist = bhattacharyya(
            color_histogram(near_zero, [0, 0, 40, 40]),
            color_histogram(near_one, [0, 0, 40, 40]),
        )
        self.assertLess(dist, 0.2, f"环形边界处被劈开了：距离 {dist:.3f}")

    def test_describe_boxes_empty(self) -> None:
        feats = describe_boxes(_solid(RED), np.zeros((0, 4)))
        self.assertEqual(feats.shape, (0, 48))


class TestBhattacharyya(unittest.TestCase):
    """距离的有界性、对称性与区分度。"""

    def test_bounds_and_symmetry(self) -> None:
        a = color_histogram(_solid(RED), [0, 0, 40, 40])
        b = color_histogram(_solid(ORANGE), [0, 0, 40, 40])
        self.assertAlmostEqual(bhattacharyya(a, a), 0.0, places=12)
        self.assertAlmostEqual(bhattacharyya(a, b), bhattacharyya(b, a), places=12)
        self.assertLessEqual(bhattacharyya(a, b), 1.0)
        self.assertGreaterEqual(bhattacharyya(a, b), 0.0)

    def test_disjoint_histograms_reach_one(self) -> None:
        a = color_histogram(_solid(RED), [0, 0, 40, 40])
        b = color_histogram(_solid((0.1, 0.2, 0.9)), [0, 0, 40, 40])   # 蓝
        self.assertGreater(bhattacharyya(a, b), 0.95)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            bhattacharyya(np.zeros(4), np.zeros(5))


class TestAppearanceGallery(unittest.TestCase):
    """特征库的检索语义。"""

    def test_empty_gallery_is_maximally_dissimilar(self) -> None:
        gallery = AppearanceGallery()
        self.assertEqual(gallery.distance(color_histogram(_solid(RED), [0, 0, 40, 40])), 1.0)

    def test_returns_min_over_history(self) -> None:
        red = color_histogram(_solid(RED), [0, 0, 40, 40])
        orange = color_histogram(_solid(ORANGE), [0, 0, 40, 40])
        gallery = AppearanceGallery(size=4)
        gallery.update(orange)
        self.assertGreater(gallery.distance(red), 0.3)
        gallery.update(red)
        # 库里一旦有红的，最近距离就应当掉到 0
        self.assertAlmostEqual(gallery.distance(red), 0.0, places=12)

    def test_zero_descriptor_skipped(self) -> None:
        gallery = AppearanceGallery()
        gallery.update(np.zeros(48))       # 灰色目标没有外观证据
        self.assertEqual(len(gallery), 0)
        self.assertEqual(gallery.distance(np.zeros(48)), 1.0)

    def test_window_size_respected(self) -> None:
        gallery = AppearanceGallery(size=2)
        for _ in range(5):
            gallery.update(np.full(48, 1.0 / 48.0))
        self.assertEqual(len(gallery), 2)
        self.assertEqual(gallery.as_array().shape, (2, 48))


class TestSortCostOverride(unittest.TestCase):
    """SORT 的关联接口扩展后必须向后兼容（默认仍走 1 − IoU）。"""

    def test_sparse_cost_forbids_pairing(self) -> None:
        tracker = SORTTracker(min_hits=1, max_age=3)
        tracker.update(np.array([[0.0, 0.0, 20.0, 20.0]]))
        # 同一位置给一个检测，但代价矩阵写满 1.0（表示"完全不像"）
        cost = np.ones((1, 1))
        matched, unmatched_t, unmatched_d = tracker._associate(
            tracker.tracks, np.array([[0.0, 0.0, 20.0, 20.0]]), cost=cost, gate_iou=False
        )
        self.assertEqual(matched, [])
        self.assertEqual(unmatched_t, [0])
        self.assertEqual(unmatched_d, [0])


class TestDeepSortEndToEnd(unittest.TestCase):
    """端到端：带真值的合成序列（目标遮挡期间减速）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.clip = make_slowdown_clip()
        cls.gt = cls.clip["gt_boxes"]
        cls.ids = cls.clip["gt_ids"]

    def _run(self, tracker, use_image: bool) -> list[list[dict]]:
        outs = []
        for image, det in zip(self.clip["frames"], self.clip["detections"]):
            outs.append(tracker.update(det, image=image) if use_image else tracker.update(det))
        return outs

    def test_scene_has_a_long_occlusion(self) -> None:
        """场景前提：存在一段够长的完全遮挡，且目标在此期间确实移动了。"""
        hidden = self.clip["hidden"]
        self.assertGreaterEqual(int(hidden.sum()), 20)
        t0 = int(np.argmax(hidden))
        t1 = int(len(hidden) - 1 - np.argmax(hidden[::-1]))
        # 目标在遮挡前后位置不同（否则"停下"的巧合会让 IoU 跟踪器蒙对）
        self.assertGreater(abs(float(self.gt[t1 + 1][1, 0] - self.gt[t0 - 1][1, 0])), 44.0)
        # 遮挡帧的检测数确实少一个
        self.assertEqual(len(self.clip["detections"][t0]), len(self.gt[t0]) - 1)

    def test_deepsort_beats_sort_and_iou_on_idsw(self) -> None:
        """核心结论：位置线索双双失效时，外观特征把 ID 续上。"""
        r_iou = evaluate_tracking(
            self.gt, self.ids,
            self._run(IoUTracker(iou_threshold=0.3, max_age=30, min_hits=1), use_image=False),
        )
        r_sort = evaluate_tracking(
            self.gt, self.ids,
            self._run(SORTTracker(max_age=30, min_hits=1), use_image=False),
        )
        r_deep = evaluate_tracking(
            self.gt, self.ids,
            self._run(DeepSortTracker(max_age=30, min_hits=1), use_image=True),
        )
        self.assertGreaterEqual(r_iou["idsw"], 1, "IoU 跟踪器本应在这条场景上断轨")
        self.assertGreaterEqual(r_sort["idsw"], 1, "SORT 本应在这条场景上断轨")
        self.assertEqual(r_deep["idsw"], 0, f"DeepSORT 仍跳变 {r_deep['idsw']} 次")
        self.assertEqual(r_deep["n_pred_ids"], 2, "两个目标应各得一条轨迹")
        # 遮挡帧的 FN 三者相同（没有检测，谁也算不出来）
        self.assertEqual(r_deep["fn"], r_sort["fn"])

    def test_appearance_cannot_resurrect_deleted_track(self) -> None:
        """max_age 小于遮挡长度时，DeepSORT 必须同样失败——不能宣称它万能。"""
        n_hidden = int(self.clip["hidden"].sum())
        r_deep = evaluate_tracking(
            self.gt, self.ids,
            self._run(DeepSortTracker(max_age=max(n_hidden - 1, 3), min_hits=1), use_image=True),
        )
        self.assertGreaterEqual(r_deep["idsw"], 1)

    def test_precomputed_descriptors_match_image_path(self) -> None:
        """``descriptors=`` 与 ``image=`` 两条入口必须给出一模一样的结果。"""
        tracker_a = DeepSortTracker(max_age=30, min_hits=1)
        tracker_b = DeepSortTracker(max_age=30, min_hits=1)
        for image, det in zip(self.clip["frames"], self.clip["detections"]):
            out_a = tracker_a.update(det, image=image)
            descs = describe_boxes(image, det) if len(det) else np.zeros((0, 48))
            out_b = tracker_b.update(det, descriptors=descs)
            self.assertEqual([o["id"] for o in out_a], [o["id"] for o in out_b])

    def test_gray_detections_fall_back_to_iou(self) -> None:
        """无外观证据（全灰）时不崩、且仍能靠 IoU 维持单目标跟踪。"""
        gray = np.full((100, 120, 3), 0.5, dtype=np.float64)
        tracker = DeepSortTracker(min_hits=1, max_age=5)
        box = np.array([[20.0, 20.0, 60.0, 60.0]])
        ids = [tracker.update(box, image=gray)[0]["id"]]
        for i in range(1, 5):
            moved = box + np.array([5.0 * i, 0.0, 5.0 * i, 0.0])
            out = tracker.update(moved, image=gray)
            self.assertEqual(len(out), 1)
            ids.append(out[0]["id"])
        self.assertEqual(len(set(ids)), 1, "无外观证据时应靠 IoU 兜底保持同一 ID")

    def test_default_max_age_covers_scene(self) -> None:
        """默认 max_age 必须大于本场景的遮挡长度，否则开箱即用就会失败。"""
        self.assertGreater(DeepSortTracker().max_age, int(self.clip["hidden"].sum()))
        self.assertGreater(SCENE["slow_frames"], 0)


if __name__ == "__main__":
    unittest.main()
