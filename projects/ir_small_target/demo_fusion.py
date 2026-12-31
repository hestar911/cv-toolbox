"""红外小目标检测·演示：多算子显著图归一化加权融合（顶帽 + MPCM + RLCM）。

直接运行：``python projects/ir_small_target/demo_fusion.py``

与 ``demo_local_contrast.py`` 的分工：
    局部对比度演示单个算子的物理性质；本演示解决"多个算子如何协同"：
    各算子的绝对量纲完全不同（顶帽是灰度差、MPCM 是方向差值乘积、RLCM 是
    比差联合），直接相加等于让量级最大的算子独吞权重。先做**鲁棒归一化**
    再线性加权，构造"多路共识检测器"——真目标在多个算子上同时凸起被叠加，
    单算子虚警则被 ``mean + k·std`` 的融合阈值压掉。全程纯 NumPy。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from projects.ir_small_target.detector import evaluate_detection, synthesize_scene
from projects.ir_small_target.saliency_fusion import (
    DEFAULT_METHODS,
    DEFAULT_WEIGHTS,
    build_saliency_maps,
    detect_fused,
    fuse_saliency,
    normalize_saliency,
)


def main() -> int:
    print("=" * 78)
    print("【一】为什么先归一化再融合：三个算子的量纲完全不可比")
    print("=" * 78)
    print("  顶帽  : T = I − opening(I)                      灰度差量纲（0~几十）")
    print("  MPCM  : max_k max(0, min_pair d_i·d_{i+4})      差值平方量纲（0~1e4）")
    print("  RLCM  : max_s min_i (I0²/I_i − I0)              比差联合量纲（0~1e5）")
    print("  统一映射：Ŝ_j = clip((S_j − center_j) / scale_j, 0, cap)")
    print("    默认 quantile：center = median，scale = q0.995 − median（<0.5% 亮斑回退 std）")
    print("  融合图：F = Σ w_j · Ŝ_j，默认权重 " + str(DEFAULT_WEIGHTS))
    print("  → 真目标多路同时凸起叠加；单路噪声只贡献 1 份，被融合阈值 mean + k·std 挡住")

    print("\n" + "=" * 78)
    print("【二】合成云杂波图：单路原始量纲 vs 归一化后（cap=20）")
    print("=" * 78)
    img, gt = synthesize_scene(clutter=20.0, seed=0)
    raw = build_saliency_maps(img, methods=DEFAULT_METHODS)
    print(f"  {'算子':<10}{'原始均值':>12}{'原始 std':>12}{'原始 max':>12}"
          f"{'归一化均值':>12}{'归一化 max':>12}")
    for name in DEFAULT_METHODS:
        s = raw[name]
        n = normalize_saliency(s, mode="quantile", cap=20.0)
        print(f"  {name:<10}{s.mean():>12.3f}{s.std():>12.3f}{s.max():>12.1f}"
              f"{n.mean():>12.3f}{n.max():>12.3f}")
    fused = fuse_saliency(maps=raw)
    print(f"  融合后：均值 {fused.mean():.3f} / std {fused.std():.3f} / max {fused.max():.3f}"
          f"；cap 限制单路极端尖峰 ≤20，避免一路独大")

    print("\n" + "=" * 78)
    print("【三】共识效应：同等幅度的凸起，三路同时出现 vs 只在一路出现")
    print("=" * 78)
    rng = np.random.default_rng(5)
    bg = rng.uniform(9.0, 11.0, size=(48, 48))
    maps = {m: bg.copy() for m in DEFAULT_METHODS}
    maps["tophat"][6, 6] += 8.0            # 单路虚警
    for m in DEFAULT_METHODS:
        maps[m][24, 24] += 8.0             # 真目标：三路同响
    consensus = fuse_saliency(maps=maps, cap=None)
    print(f"  单路虚警 (6,6) 融合响应 = {consensus[6, 6]:.2f}")
    print(f"  三路共识 (24,24) 融合响应 = {consensus[24, 24]:.2f}"
          f"（约 {consensus[24, 24] / consensus[6, 6]:.1f} 倍）")
    print(f"  平坦背景 (0,0) 融合响应 = {consensus[0, 0]:.2f}")

    print("\n" + "=" * 78)
    print("【四】云杂波合成图：单算子 vs 融合检测（统一后处理）")
    print("=" * 78)
    for name, k in (("tophat", 8.0), ("mpcm", 8.0), ("rlcm", 18.0), ("fusion", 10.0)):
        if name == "fusion":
            boxes, _ = detect_fused(img, k=k, min_area=2, max_area=64)
        else:
            from projects.ir_small_target.patch_contrast import detect_contrast
            from projects.ir_small_target.detector import detect
            if name == "tophat":
                boxes, _ = detect(img, k=k, min_area=2, max_area=64, threshold="std")
            else:
                boxes, _ = detect_contrast(img, method=name, k=k, min_area=2, max_area=64)
        r = evaluate_detection(boxes, gt, dist_thresh=4.0)
        print(f"  {name:<8} k={k:<4} → Pd {r['pd']*100:>5.1f}% / "
              f"Fa {r['fa']:>4.1f} / 输出 {r['n_pred']:>2d} 框")
    print("  ↑ 合成图上融合反而不如顶帽：固定 9×9 子块稀释了合成 3×3 小目标的 RLCM")
    print("    响应，共识阈值 k=10 只留下最强的 1 个目标；真实数据集的目标对比度更高，")
    print("    因此同一套参数在真实三数据集上拿到 85.7~97.0 的 Pd（见下一节）。")
    print("    这再次说明：合成场景验证物理机制，不给真实方法排序或迁移阈值。")

    print("\n" + "=" * 78)
    print("【五】真实三数据集统一超参实测（无逐数据集调参）")
    print("=" * 78)
    print("  全部共用 tophat_size=11、MPCM(3,5,7,9)、RLCM(9×9;2/4,5/9,9/16)、")
    print("  quantile 归一化、cap=20、权重 (1, 0.5, 1)、mean+k·std / 8 连通域 / 面积 4~1%")
    print("  | k  | 数据集       | Pd(%) | Fa(每图) | F1(%) | IoU(%) |")
    print("  |----|--------------|-------|----------|-------|--------|")
    rows = [
        (8.0,  "NUAA-SIRST", 97.94, 0.62, 80.04, 44.74),
        (8.0,  "IRSTD-1k",   95.96, 11.44, 19.78, 11.77),
        (8.0,  "NUDT-SIRST", 88.36, 3.08, 43.63, 15.01),
        (10.0, "NUAA-SIRST", 97.94, 0.37, 86.67, 45.63),
        (10.0, "IRSTD-1k",   96.97, 7.60, 27.26, 15.34),
        (10.0, "NUDT-SIRST", 85.71, 1.84, 54.36, 18.12),
        (12.0, "NUAA-SIRST", 97.25, 0.26, 89.66, 45.30),
        (12.0, "IRSTD-1k",   95.96, 5.39, 34.21, 17.96),
        (12.0, "NUDT-SIRST", 81.80, 1.13, 62.67, 20.15),
    ]
    for k, ds, pd, fa, f1, iou in rows:
        print(f"  | {k:<4g}| {ds:<12} | {pd:>5.2f} | {fa:>8.2f} | {f1:>5.2f} | {iou:>6.2f} |")
    print("  统一 k=10 与最佳单算子对照（顶帽统一 k=8 / RLCM 统一 k=8）：")
    print("    NUAA    顶帽 98.49 / 0.50 / 53.56  →  融合 97.94 / 0.37 / 45.63")
    print("    IRSTD   顶帽 84.85 / 13.21 / 6.83，RLCM 92.26 / 5.75 / 12.26  →  融合 96.97 / 7.60 / 15.34")
    print("    NUDT    顶帽 66.67 / 1.83 / 17.18，RLCM 86.46 / 2.54 / 13.85  →  融合 85.71 / 1.84 / 18.12")
    print("  复现命令：")
    print("    python -m projects.ir_small_target.dataset_eval --method fusion --k 10 --dataset all")
    print("    --fusion-norm quantile --fusion-weights tophat:1,mpcm:0.5,rlcm:1 --fusion-cap 20")
    print("  结论：共识融合给出三数据集零调参的稳健折中——相对顶帽压低虚警、")
    print("        相对 RLCM 抬高 IRSTD-1k 的 Pd 与三数据集 IoU；代价是三路显著图")
    print("        计算量叠加，NUAA 上的框定位 IoU 仍低于单顶帽。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
