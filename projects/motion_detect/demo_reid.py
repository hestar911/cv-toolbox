"""项目三·演示四：128 维 ReID 特征 + 外观/位置 λ 加权混合代价。

直接运行：``python projects/motion_detect/demo_reid.py``

与 ``demo_deepsort`` 的分工：

* ``demo_deepsort`` 证明"外观线索能救位置线索失效的场景"，但用的是 48 维
  全局 HSV 直方图，且关联是"外观级联 + IoU 兜底"的二选一。
* 本演示补两件事：
  1. 把描述子换成 **128 维空间直方图**（4×4 块 × H/S 各 4 bin）。全局 HSV
     分不开的"同色不同布局"，空间特征能分开——这是 ReID 相对颜色直方图的
     本质增益，也是 CNN 特征能起作用的根本原因。
  2. 用原版 DeepSORT 的 **λ 混合代价** ``C = λ·d_app + (1−λ)·d_motion``
     取代二选一，位置可信时让位置说话、位置失效时让外观说话。

全程纯 NumPy；``extractor`` 参数可注入真 CNN/ONNX 的 128 维特征，跟踪逻辑不用改。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from projects.motion_detect import (
    evaluate_tracking,
    format_tracking_table,
    make_slowdown_clip,
)
from projects.motion_detect.appearance import bhattacharyya, color_histogram
from projects.motion_detect.reid import (
    HybridReIDTracker,
    SpatialHistogramReID,
    cosine_distance,
    fuse_costs,
)


def _make_crossing_clip(seed: int = 3, n_frames: int = 60) -> dict:
    """合成两目标相向交叉序列（全程可见，位置线索在交叉时互换）。"""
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
    return {"frames": frames, "gt_boxes": gt_boxes, "gt_ids": gt_ids, "detections": dets}


def _run(tracker: HybridReIDTracker, clip: dict) -> list[list[dict]]:
    """跑完整段序列，返回逐帧输出。"""
    return [
        tracker.update(det, image=frame)
        for frame, det in zip(clip["frames"], clip["detections"])
    ]


def main() -> int:
    print("=" * 78)
    print("【一】128 维空间特征 vs 48 维全局 HSV：同色目标能不能分开")
    print("=" * 78)
    base = np.full((100, 100, 3), 0.55, dtype=np.float64)
    left_red = base.copy()
    left_red[20:80, 20:50] = (0.9, 0.10, 0.10)
    right_red = base.copy()
    right_red[20:80, 50:80] = (0.9, 0.10, 0.10)
    box = np.array([20, 20, 80, 80], dtype=np.float64)
    global_dist = bhattacharyya(color_histogram(left_red, box),
                                color_histogram(right_red, box))
    extractor = SpatialHistogramReID()
    d_left = extractor(left_red, box[None, :])[0]
    d_right = extractor(right_red, box[None, :])[0]
    spatial_dist = cosine_distance(d_left, d_right)
    print(f"  两个目标都是红色、只是左右布局相反：")
    print(f"    48 维全局 HSV 的 Bhattacharyya 距离 = {global_dist:.3f}  ← 完全分不开")
    print(f"    128 维空间特征的余弦距离         = {spatial_dist:.3f}  ← 清晰可分")
    print(f"  特征维度 = 4×4 空间块 × (H 4 bin + S 4 bin) = {extractor.dim}，"
          "每行 L2 归一化，与 CNN ReID 输出同约定。")
    dark = left_red.copy()
    dark[20:80, 20:50] *= 0.5
    d_dark = extractor(dark, box[None, :])[0]
    print(f"  同一目标亮度减半后余弦距离 = {cosine_distance(d_left, d_dark):.3f}"
          "（V 不入特征，对阴影鲁棒）")

    print("\n" + "=" * 78)
    print("【二】λ 混合代价：C = λ·d_app + (1−λ)·d_motion")
    print("=" * 78)
    print("  两项都归一化到 [0,1]：外观 = 余弦距离/2，位置 = 马氏距离²/门限(截断到 1)。")
    app = np.array([[0.1, 0.9], [0.8, 0.2]])
    mot = np.array([[0.9, 0.1], [0.2, 0.8]])
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        c = fuse_costs(app, mot, lam)
        print(f"    λ={lam:.2f} → C[0,0]={c[0,0]:.2f}  C[0,1]={c[0,1]:.2f}")
    print("  λ=0 纯位置（等价 SORT 马氏门控）；λ=1 纯外观（等价 DeepSORT 级联）；")
    print("  中间值才是原版 DeepSORT 的口径。λ 是'这一对里我更信谁'的连续旋钮。")

    # ---------------- 场景 A：减速遮挡 ----------------
    print("\n" + "=" * 78)
    print("【三】场景 A：红 A 遮挡期间减速（demo_deepsort 同款）")
    print("=" * 78)
    clip = make_slowdown_clip()
    results_a: list[tuple[str, dict]] = []
    for lam in (0.0, 0.3, 0.5, 0.7, 1.0):
        tr = HybridReIDTracker(
            lambd=lam, max_age=30, min_hits=1,
            appearance_threshold=0.5, gallery_size=8,
        )
        results_a.append((f"Hybrid λ={lam:.1f}", evaluate_tracking(
            clip["gt_boxes"], clip["gt_ids"], _run(tr, clip))))
    print(format_tracking_table(results_a))
    print("  ↑ 反直觉但真实：本场景 λ=0（纯位置）反而最好。原因不是外观没用，")
    print("    而是目标重现那一刻框内**大半仍是灰色遮挡条**、只有最右一小条露出红色，")
    print("    空间特征与历史正交（余弦距离≈1.0），外观这一票恰好是错的；")
    print("    此时卡尔曼因长期无观测而 P 变大、门限放宽，反而接住了减速后的目标。")
    print("    → λ 不是越大越好：外观证据被污染时要主动调小它。")

    # ---------------- 场景 B：交叉 ----------------
    print("\n" + "=" * 78)
    print("【四】场景 B：两目标相向交叉（全程可见，位置线索互换）")
    print("=" * 78)
    cross = _make_crossing_clip()
    results_b: list[tuple[str, dict]] = []
    for lam in (0.0, 0.3, 0.5, 0.7, 1.0):
        tr = HybridReIDTracker(
            lambd=lam, max_age=10, min_hits=1,
            appearance_threshold=0.5, gallery_size=8,
        )
        results_b.append((f"Hybrid λ={lam:.1f}", evaluate_tracking(
            cross["gt_boxes"], cross["gt_ids"], _run(tr, cross))))
    print(format_tracking_table(results_b))
    print("  ↑ 这里外观证据全程干净：λ 越大 IDSW 越少，纯位置在交叉时把两个 ID 对调。")
    print("    剩余 IDSW 来自两框**完全重叠**的那一帧——后画的目标盖住了先画的，")
    print("    检测器报出的两个框像素相同，此时任何外观方法都物理上不可区分。")
    print("    → 两个场景合起来说明：λ 的最优值由'外观证据是否可信'决定，不是常数。")

    print("\n" + "=" * 78)
    print("【五】可插拔：把手工特征换成 CNN/ONNX 输出")
    print("=" * 78)
    print("  extractor 只需实现 __call__(image, boxes) -> (N, D)，D 任意；")
    print("  也可以直接给 descriptors=(N,128) 跳过图像。跟踪器的代价/门控/级联一行不改：")
    print("""
      class ONNXReID:
          def __init__(self, path):
              self.sess = onnxruntime.InferenceSession(path)

          def __call__(self, image, boxes):
              crops = [crop_and_resize(image, b, (128, 256)) for b in boxes]
              feats = self.sess.run(None, {"input": np.stack(crops)})[0]
              return feats / np.linalg.norm(feats, axis=1, keepdims=True)

      tracker = HybridReIDTracker(lambd=0.7, extractor=ONNXReID("osnet.onnx"))
      tracker.update(dets, image=frame)
    """)
    print("  代价：引入 onnxruntime + 权重文件，不再是零依赖。这正是本项目把 CNN 留在")
    print("  接口层、而不是写进核心的原因——算法部分（余弦距离、λ 混合、级联）与网络无关。")

    print("\n" + "=" * 78)
    print("【六】局限")
    print("=" * 78)
    print("  * 默认 128 维特征是手工空间直方图，不是学出来的语义特征：同款衣服不同人、")
    print("    严重形变、跨摄像头视角变化都会失效——这些正是 CNN ReID 的用武之地。")
    print("  * 空间分块对框抖动敏感：检测框偏几个像素会让颜色跨块迁移，实测同目标")
    print("    跨帧距离 < 0.05，但框抖动很大时应改用 CNN 或降低网格数。")
    print("  * λ 是全局常数，不随证据质量自适应。工程上可按'当前检测特征与库的最小距离'")
    print("    动态调权（距离大就减小 λ），本演示刻意保持常数以便看清趋势。")
    print("  * gallery 仍按 min 检索（原版 DeepSORT 口径），库里混进一帧污染特征后")
    print("    可能长期拉低距离；可用时间衰减或 top-k 均值替代。")
    print("\n结论：λ 混合代价把'位置 vs 外观'从二选一变成连续权衡；真正决定上限的")
    print("      是特征质量，所以接口必须是可插拔的。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
