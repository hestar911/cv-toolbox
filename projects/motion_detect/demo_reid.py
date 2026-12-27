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
     取代二选一，位置可信时让位置说话、位置失效时让外观说话；
  3. 用 **证据质量自适应 λ**（``adaptive=True``）与 **抗污染 gallery 检索**
     （``min`` / ``topk`` / ``decay``）补掉"常数 λ 不随证据质量变化、单帧污染
     特征长期拉低距离"这两个已知局限。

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
    ReIDGallery,
    SpatialHistogramReID,
    adaptive_lambd,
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

    # ---------------- 自适应 λ + 抗污染 gallery ----------------
    print("\n" + "=" * 78)
    print("【五】证据质量自适应 λ：一套参数兼顾污染帧与干净帧")
    print("=" * 78)
    print("  常数 λ 的两难：场景 A 要 λ≈0（外观被遮挡条污染），场景 B 要 λ≈1（外观干净、位置互换）。")
    print("  adaptive_lambd(app, motion) 只看当前代价矩阵，不依赖场景标记：")
    print("    q_j = clip(1 − min_i app[i,j] / (thr/2), 0, 1)    # 绝对外观质量（抗污染）")
    print("    λ_raw = clip(λ + α·(adv_app − adv_mot), λ_min, λ_max)  # 相对判别力")
    print("    λ[i,j] = λ_min + (λ_raw − λ_min)·q_j")
    app_demo = np.array([[0.55], [0.60]])   # 污染帧：所有轨迹都与检测不像
    mot_demo = np.array([[0.02], [0.90]])
    w_demo = adaptive_lambd(app_demo, mot_demo, lambd=0.7)
    print(f"  污染帧 app={app_demo.ravel()} → 自适应 λ={np.round(w_demo, 2).ravel()}：")
    print(f"    常数 λ=0.7 的混合代价 = {np.round(fuse_costs(app_demo, mot_demo, 0.7), 3).ravel()}")
    print(f"    自适应 λ 的混合代价   = {np.round(fuse_costs(app_demo, mot_demo, w_demo), 3).ravel()}（完全交给位置）")
    app_clean = np.array([[0.02, 0.90], [0.90, 0.02]])
    mot_equal = np.full((2, 2), 0.05)
    w_clean = adaptive_lambd(app_clean, mot_equal, lambd=0.7)
    print(f"  干净帧（位置无判别力）→ 自适应 λ=\n{np.round(w_clean, 2)}：正确配对升到 >0.9，错配压低")

    print("\n  ▲ 同一套参数（lambd=0.7, adaptive=True）跑场景 A / B：")
    for name, clip, max_age in (("场景 A 减速遮挡", clip, 30), ("场景 B 相向交叉", cross, 10)):
        fixed = HybridReIDTracker(
            lambd=0.7, max_age=max_age, min_hits=1, appearance_threshold=0.5,
        )
        adap = HybridReIDTracker(
            lambd=0.7, adaptive=True, max_age=max_age, min_hits=1,
            appearance_threshold=0.5,
        )
        m_fixed = evaluate_tracking(clip["gt_boxes"], clip["gt_ids"], _run(fixed, clip))
        m_adap = evaluate_tracking(clip["gt_boxes"], clip["gt_ids"], _run(adap, clip))
        print(f"    {name}: 常数 λ=0.7 → MOTA {m_fixed['mota']*100:.1f}%, IDSW {m_fixed['idsw']}"
              f"  |  自适应 → MOTA {m_adap['mota']*100:.1f}%, IDSW {m_adap['idsw']}")
    print("  ↑ 场景 A 自动压低污染帧的 λ，IDSW 1→0；场景 B 保持与常数 λ≤0.7 相同，不退化。")
    print("    常数 λ=1.0 在场景 B 的 0.983/IDSW 2 来自两框完全重合那一帧的分配 tie-break，")
    print("    不是稳定可泛化的收益；自适应参数扫 λ∈[0.3,0.9]、α∈[0,1] 结果均不变。")

    print("\n" + "=" * 78)
    print("【六】抗污染特征库：min / topk / decay 检索口径")
    print("=" * 78)
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    print("  构造：库中 7 帧真身份 a、混入 1 帧异身份污染 b，查询 b 的余弦距离：")
    for mode, kw in (("min", {}), ("topk(k=2)", {"mode": "topk", "top_k": 2}),
                     ("decay(0.6)", {"mode": "decay", "decay": 0.6})):
        gal = ReIDGallery(size=8, **kw)
        for _ in range(7):
            gal.update(a)
        gal.update(b)
        print(f"    {mode:<12s} → {gal.distance(b):.3f}"
              + ("  ← 单帧污染一票拉到 0，误认身份" if mode == "min" else "  ← 抗住单帧污染"))
    print("  tracker 传 gallery_mode='topk'/'decay' 即切换；在场景 A/B 上均与 min 持平。")
    print("  代价：topk/decay 对**缓慢真实形变**也会平滑掉，反应比 min 慢，按污染频率选。")

    print("\n" + "=" * 78)
    print("【七】可插拔：把手工特征换成 CNN/ONNX 输出")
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
    print("【八】局限")
    print("=" * 78)
    print("  * 默认 128 维特征是手工空间直方图，不是学出来的语义特征：同款衣服不同人、")
    print("    严重形变、跨摄像头视角变化都会失效——这些正是 CNN ReID 的用武之地。")
    print("  * 空间分块对框抖动敏感：检测框偏几个像素会让颜色跨块迁移，实测同目标")
    print("    跨帧距离 < 0.05，但框抖动很大时应改用 CNN 或降低网格数。")
    print("  * 自适应 λ 的绝对质量判据基于'当前检测与所有库帧的最小距离'：若目标外观")
    print("    是**缓慢渐变**（而非遮挡突变），可能被误判为污染而过度降 λ；此时宜把")
    print("    appearance_threshold 放宽或回退常数 λ。")
    print("  * gallery 的 topk/decay 能抗少数污染帧，但对真实外观突变（换衣、快速进出")
    print("    阴影）反应比 min 慢；默认仍是 min，需按场景污染频率切换。")
    print("\n结论：λ 混合代价把'位置 vs 外观'从二选一变成连续权衡，自适应 λ 让权重")
    print("      跟着证据质量走；真正决定上限的仍是特征质量，所以接口必须可插拔。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
