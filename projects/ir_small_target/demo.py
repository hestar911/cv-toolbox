"""项目一演示：红外小目标检测（灰度顶帽 + CFAR 自适应阈值）。

直接运行：``python projects/ir_small_target/demo.py``
"""

from __future__ import annotations

import os
import sys

# 以脚本方式运行时，把项目根目录加入模块搜索路径（否则 import projects 失败）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认 cp936/cp1252，打印中文会抛 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision.morphology import bounding_boxes, label_connected_components
from projects.ir_small_target import detect, evaluate_detection, local_contrast, synthesize_scene, white_tophat


def naive_threshold_baseline(image: np.ndarray, k: float = 3.0,
                             min_area: int = 2, max_area: int = 64) -> np.ndarray:
    """对照组：不做背景抑制，直接对灰度图做全局自适应阈值。

    失败模式很典型——云层比小目标亮得多，全局阈值被整体亮度带偏：
    要么把整片云判成目标，要么只留下云的碎边，同时漏掉弱目标。
    """
    img = np.asarray(image, dtype=np.float64)
    binary = img > (img.mean() + k * img.std())
    labels, count = label_connected_components(binary, connectivity=8)
    boxes = []
    for (x, y, w, h) in bounding_boxes(labels, count):
        if min_area <= w * h <= max_area:
            boxes.append([x, y, x + w, y + h])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def report(title: str, image: np.ndarray, gt: np.ndarray, k: float = 4.0) -> None:
    """对一个场景分别跑本方法与对照组，并打印指标。"""
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}")
    print(f"图像 {image.shape[1]}×{image.shape[0]}  真值 {len(gt)} 个目标  "
          f"灰度 {image.min():.0f}~{image.max():.0f}")

    th = white_tophat(image, size=7)
    print(f"顶帽响应: 中位数 {np.median(th):.2f}  σ_MAD {1.4826*np.median(np.abs(th-np.median(th))):.2f}  "
          f"峰值 {th.max():.2f}")

    boxes, scores = detect(image, tophat_size=7, k=k)
    mine = evaluate_detection(boxes, gt)
    base_boxes = naive_threshold_baseline(image, k=3.0)
    base = evaluate_detection(base_boxes, gt)

    header = f"{'方法':<14}{'检测数':>6}{'Pd':>8}{'Fa':>6}{'Precision':>11}"
    print("\n" + header)
    print("-" * 46)
    print(f"{'顶帽+CFAR':<14}{mine['n_pred']:>6}{mine['pd']*100:>7.1f}%{mine['fa']:>6.0f}"
          f"{mine['precision']*100:>10.1f}%")
    print(f"{'全局阈值':<14}{base['n_pred']:>6}{base['pd']*100:>7.1f}%{base['fa']:>6.0f}"
          f"{base['precision']*100:>10.1f}%")

    for (x1, y1, x2, y2), s in zip(boxes, scores):
        print(f"  命中框 ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})  响应 {s:.1f}")


def main() -> None:
    print("=" * 64)
    print("项目一 · 红外小目标检测（IRSTD）")
    print("=" * 64)
    print("结论先行：干净天空下全局阈值也能工作；一旦背景出现云杂波，")
    print("        顶帽先把低频背景压平，才是小目标可分的必要条件。")

    # ---------- 场景 A：干净天空，高对比度目标 ----------
    img_a, gt_a = synthesize_scene(seed=7)
    report("场景 A · 干净天空（目标振幅 45~70）", img_a, gt_a)

    # ---------- 场景 B：云杂波 + 弱目标 ----------
    img_b, gt_b = synthesize_scene(
        seed=7, clutter=18.0, noise=3.0, amplitudes=[30.0, 26.0, 34.0]
    )
    report("场景 B · 云杂波背景（目标振幅 26~34，含 4 块亮云团）", img_b, gt_b)

    # ---------- 阈值系数敏感性（场景 B）----------
    print("\n" + "=" * 64)
    print("阈值系数 k 的敏感性（场景 B）")
    print("=" * 64)
    print(f" {'k':>4} | {'检测数':>6} | {'Pd':>7} | {'Fa':>4}")
    print(" " + "-" * 32)
    for k in (2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        b, _ = detect(img_b, tophat_size=7, k=k)
        r = evaluate_detection(b, gt_b)
        print(f" {k:>4.1f} | {r['n_pred']:>6} | {r['pd']*100:>6.1f}% | {r['fa']:>4.0f}")
    print(" k 越大越保守：虚警下降、弱目标先被牺牲。k≈3.5~4.5 是折中区。")

    # ---------- 局部对比度：能增强，但不适合硬门控 ----------
    print("\n" + "=" * 64)
    print("附：局部对比度特征（可选增强，主流程未使用）")
    print("=" * 64)
    contrast = local_contrast(img_b, size=35)
    for i, (x1, y1, x2, y2) in enumerate(gt_b):
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        patch = contrast[max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3]
        print(f"  目标 {i}: 对比度峰值 {patch.max():6.2f}   背景中位数 {np.median(contrast):6.2f}")
    print("  说明：该特征能抬高目标信噪比，但背景梯度强时内窗均值可能低于外环，")
    print("        被截断为 0 → 直接做硬门控会成片丢检，故仅作为可选增强导出。")


if __name__ == "__main__":
    main()
