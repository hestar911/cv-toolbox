"""红外小目标检测·演示：经典局部对比度 LCM（Chen 2014）、MPCM（Wei 2016）、RLCM（Han 2018）。

直接运行：``python projects/ir_small_target/demo_local_contrast.py``

与 ``demo.py``（顶帽 + CFAR）的分工：
    顶帽靠"目标比结构元小"的**尺度差**压背景；局部对比度靠"目标比周围 8 个
    方向都突出"的**邻域差**。本演示用合成图先讲清三种算子的物理行为（亮/暗
    目标、单向亮云边、高亮背景与点噪声），再给出三个真实数据集上的实测对照。
    全程纯 NumPy。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from projects.ir_small_target.detector import evaluate_detection, synthesize_scene, white_tophat
from projects.ir_small_target.patch_contrast import (
    detect_contrast,
    lcm_map,
    mpcm_map,
    rlcm_map,
    scr_gain,
)


def _flat_target(sign: float = 1.0, amp: float = 60.0) -> np.ndarray:
    """96×96 平坦背景 + 中心 5×5 亮/暗目标。"""
    img = np.full((96, 96), 100.0, dtype=np.float64)
    img[45:50, 45:50] += sign * amp
    return img


def main() -> int:
    print("=" * 78)
    print("【一】窗结构与公式：LCM（Chen 2014）/ MPCM（Wei 2016）/ RLCM（Han 2018）")
    print("=" * 78)
    print("  3×3 大窗切成 9 个 k×k 子块：中心 T + 周围 8 邻域 B1..B8")
    print("    LCM : C = L0² / max_i m_i  (L0=max(T), m_i=mean(B_i), 仅亮目标)")
    print("    MPCM: D_i = (m_T−m_Bi)·(m_T−m_B(i+4)), PCM_k = max(0, min_i D_i)")
    print("          MPCM = max_k PCM_k，相对方向配对压单向背景边缘，亮/暗目标均可")
    print("    RLCM: I0=top-K1(T), Ii=top-K2(Bi) (K2 略大于 K1，K1≥2 抑点噪声)")
    print("          RLCM = max(0, min_i (I0²/Ii − I0)),  SM = max_s RLCM_s")
    print("          比差联合：均匀高亮背景 I0≈Ii → 响应≈0，无需 DoG/LoG 预处理")
    print("  LCM/MPCM 用积分图 O(1) 块均值；RLCM 用一次 partition 同时得 K1/K2 块均值，")
    print("  8 邻域均由中心块均值图平移 k 像素得到。")

    print("\n" + "=" * 78)
    print("【二】物理性质：亮目标 / 暗目标 / 单向亮云边 / 高亮背景 / 点噪声")
    print("=" * 78)
    bright = _flat_target(+1.0)
    dark = _flat_target(-1.0)
    step = np.full((96, 96), 100.0)
    step[:, 48:] = 180.0
    print(f"  {'显著图':<12}{'亮目标中心':>12}{'暗目标中心':>12}{'平坦背景':>12}{'阶跃边缘最大值':>16}")
    for name, fn in (("LCM", lcm_map), ("MPCM", mpcm_map), ("RLCM", rlcm_map)):
        rb, rd, rs = fn(bright), fn(dark), fn(step)
        print(f"  {name:<12}{rb[47,47]:>12.2f}{rd[47,47]:>12.2f}{rb[10,10]:>12.2f}{rs.max():>16.2f}")
    print("  ↑ LCM/RLCM 只响应亮目标；MPCM 亮/暗目标对称；三者对单向阶跃边缘均为 0。")
    # 高亮亮云与 PNHB：RLCM 相对差分的两个关键卖点
    yy, xx = np.mgrid[0:64, 0:64]
    bright_bg = 150.0 + 60.0 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 12.0 ** 2))
    pnhb = np.full((64, 64), 100.0)
    pnhb[20:22, 20:22] = 180.0  # 2×2 真实目标
    pnhb[40, 40] = 190.0        # 单像素高亮噪声
    rl_bright = rlcm_map(bright_bg)
    rl_pnhb = rlcm_map(pnhb)
    print(f"  平滑高亮亮云(150~210，无目标)：LCM 背景峰值 = {lcm_map(bright_bg).max():.2f}"
          f"，RLCM 背景峰值 = {rl_bright.max():.2f}（比差联合压掉梯度残留）")
    print(f"  RLCM 2×2 目标 = {rl_pnhb[21,21]:.1f} > 单像素高亮噪声 PNHB = {rl_pnhb[40,40]:.1f}"
          f"（K1=2 时反超，K1=1 时噪声会盖过目标）")

    print("\n" + "=" * 78)
    print("【三】云杂波合成场景：SCRG 信杂比增益（dB）与检测数")
    print("=" * 78)
    img, gt = synthesize_scene(clutter=20.0, seed=0)
    for name, resp in (
        ("顶帽(size=7)", white_tophat(img, 7)),
        ("LCM(k=3)", lcm_map(img)),
        ("MPCM(3,5,7,9)", mpcm_map(img)),
        ("RLCM(9x9,3组K)", rlcm_map(img)),
    ):
        g = scr_gain(img, resp, gt)
        print(f"  {name:<18} SCRG = {g:>7.2f} dB")
    print("  ↑ MPCM 的相对方向配对与 RLCM 的比差联合对大块亮云杂波有强抑制；")
    print("    LCM 的比值响应在非均匀背景上基线很高（≈灰度均值），SCRG 可能为负。")
    for name, method, k in (("LCM", "lcm", 3.0), ("MPCM", "mpcm", 8.0), ("RLCM", "rlcm", 18.0)):
        boxes, _ = detect_contrast(img, method=method, k=k, min_area=2, max_area=64, threshold="std")
        m = evaluate_detection(boxes, gt, dist_thresh=4.0)
        print(f"  {name:<4} k={k:<4} → Pd {m['pd']*100:.1f}% / Fa {m['fa']:.1f} / 输出 {m['n_pred']} 框")
    print("  ↑ RLCM 显著图多数像素严格为 0，MAD=0 不能用，须用 mean+k·std；")
    print("    9×9 子块会稀释 3×3 小目标的响应，低 k 下目标与杂波连成超面积上限的")
    print("    大块，k≈18 才分离出目标核心（真实数据集上目标对比更强，k≈8 即可）。")

    print("\n" + "=" * 78)
    print("【四】真实数据集对照与复现命令")
    print("=" * 78)
    print("  真实三数据集（NUAA-SIRST / IRSTD-1k / NUDT-SIRST）完整评测见")
    print("  projects/ir_small_target/results/RESULTS.md 与 local_contrast_results.md：")
    print("    python -m projects.ir_small_target.dataset_eval --method mpcm --k 8 --preset adapted")
    print("    python -m projects.ir_small_target.dataset_eval --method lcm  --k 3 --preset adapted")
    print("    python -m projects.ir_small_target.dataset_eval --method rlcm --k 8 --dataset all")
    print("  三种方法复用顶帽的同一套后处理（mean+k·std、8 连通域、面积过滤），")
    print("  因此差异完全来自显著图本身。")
    print("\n结论：MPCM 用'相对方向差值乘积'兼顾亮/暗目标与边缘抑制；RLCM 用'比差")
    print("      联合 + top-K 统计'消除高亮背景与点噪声；LCM 的纯比值口径在复杂")
    print("      云背景下明显吃亏。合成 SCRG 只验证物理性质，不给真实方法排序。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
