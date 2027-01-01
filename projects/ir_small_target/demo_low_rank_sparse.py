"""红外小目标检测·演示：低秩稀疏 IPI（Gao 2013）与局部对比度先验加权 IPI。

直接运行：``python projects/ir_small_target/demo_low_rank_sparse.py``

与 ``demo_local_contrast.py`` / ``demo_fusion.py`` 的分工：
    顶帽与局部对比度把目标定义为"局部灰度异常"；IPI 把整幅图建模成
    "低秩背景 + 稀疏目标"的矩阵恢复问题，走的是**全局低秩先验**路线。
    本演示先用合成矩阵验证 IALM 分离能力，再展示 RLCM 局部先验如何缓解
    原始 IPI 对弱目标的过度收缩。全程纯 NumPy。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from projects.ir_small_target.detector import (
    evaluate_detection,
    synthesize_scene,
    white_tophat,
)
from projects.ir_small_target.low_rank_sparse import (
    detect_ipi,
    ipi_decompose,
    ipi_map,
    local_prior_weights,
)
from projects.ir_small_target.patch_contrast import rlcm_map, scr_gain


def main() -> int:
    print("=" * 78)
    print("【一】IPI 建模：把红外图切成 patch-image，做低秩 + 稀疏分离")
    print("=" * 78)
    print("  D ∈ R^{p²×N}：p×p 滑窗补丁拉直成列；平滑云层/天空高度冗余 → 低秩 B；")
    print("  小目标只影响少数补丁的少数像素 → 稀疏 T。")
    print("  min_{B,T} ‖B‖_* + λ‖W ⊙ T‖_1  s.t.  D = B + T,  λ = 1/√max(p²,N)")
    print("  IALM：B ← SVT_{1/μ}(D−T+Y/μ)；T ← soft_{λW/μ}(D−B+Y/μ)；")
    print("        Y ← Y + μ(D−B−T)，μ ← ρμ；先按 ‖D‖_F 归一化再解，灰度尺度无关。")
    print("  W=1 为原始 IPI；W_j = 1/(1+α·RLCM中心对比度) 即局部先验加权 IPI：")
    print("  目标处对比度强 → 权重小、少收缩；云边对比度弱 → 权重大、压成背景。")

    print("\n" + "=" * 78)
    print("【二】合成矩阵：IALM 能否从低秩背景中抠出稀疏目标")
    print("=" * 78)
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=(9, 2)), rng.normal(size=(2, 80))
    b_true = u @ v
    t_true = np.zeros((9, 80))
    t_true[3, 10], t_true[5, 42] = 20.0, -18.0
    b_hat, t_hat, info = ipi_decompose(b_true + t_true, max_iter=100, tol=1e-6)
    rel_b = np.linalg.norm(b_hat - b_true) / np.linalg.norm(b_true)
    rel_d = np.linalg.norm((b_true + t_true) - b_hat - t_hat) / np.linalg.norm(b_true + t_true)
    print(f"  秩 2 背景 + 2 个稀疏脉冲：迭代 {info['iterations']} 轮，λ={info['lambda']:.4f}")
    print(f"  背景相对误差 {rel_b:.2e}，重构残差 {rel_d:.2e}")
    print(f"  脉冲 (3,10) 真值 20 → 恢复 {t_hat[3,10]:.2f}；"
          f"(5,42) 真值 −18 → 恢复 {t_hat[5,42]:.2f}")

    print("\n" + "=" * 78)
    print("【三】合成云杂波图：先验权重与 SCRG 增益")
    print("=" * 78)
    img, gt = synthesize_scene(clutter=20.0, seed=0)
    w_none = local_prior_weights(img, patch_size=5, stride=2, prior="none")
    w_prior = local_prior_weights(img, patch_size=5, stride=2, prior="contrast", strength=3.0)
    print(f"  原始 IPI 权重：均值 {w_none.mean():.3f} / 最小 {w_none.min():.3f} / 最大 {w_none.max():.3f}")
    print(f"  局部先验权重：均值 {w_prior.mean():.3f} / 最小 {w_prior.min():.3f} / 最大 {w_prior.max():.3f}"
          f"（目标补丁权重更低，保留弱目标）")
    for prior, strength in (("none", 0.0), ("contrast", 3.0)):
        sal, info = ipi_map(img, patch_size=5, stride=3, max_iter=15,
                            prior=prior, prior_strength=strength, fold_mode="max")
        g = scr_gain(img, sal, gt)
        print(f"  prior={prior:<8} strength={strength:<4} SCRG={g:>7.2f} dB "
              f"({info['iterations']} 轮, 残差 {info['rel_error']:.4f})")
    print(f"  参考：顶帽 SCRG={scr_gain(img, white_tophat(img, 7), gt):.2f} dB，"
          f"RLCM SCRG={scr_gain(img, rlcm_map(img), gt):.2f} dB")
    boxes, _ = detect_ipi(
        img, k=4.0, min_area=2, max_area=64, patch_size=5, stride=3,
        max_iter=15, prior="none", fold_mode="max",
    )
    r = evaluate_detection(boxes, gt, dist_thresh=4.0)
    print(f"  合成图检测（原始 IPI, k=4）：Pd {r['pd']*100:.1f}% / Fa {r['fa']:.1f} / {r['n_pred']} 框")
    print("  ↑ 局部先验虽抬高 SCRG，却也放大了少数杂波尖峰（std 1.99→6.96），")
    print("    使 mean+k·std 阈值行为改变；和局部对比度一样，阈值必须与算子联合标定。")

    print("\n" + "=" * 78)
    print("【四】真实三数据集全量实测（统一参数，k=12）")
    print("=" * 78)
    print("  patch=5, stride=2, iter=15, prior=contrast:3.0, fold=mean")
    print("  | 数据集       | Pd(%) | Fa(每图) | F1(%) | IoU(%) | 耗时(s) |")
    print("  |--------------|-------|----------|-------|--------|---------|")
    for ds, pd, fa, f1, iou, sec in (
        ("NUAA-SIRST", 92.30, 1.03, 68.57, 39.91, 498),
        ("IRSTD-1k",   89.23, 7.84, 24.79, 10.93, 653),
        ("NUDT-SIRST", 83.07, 2.16, 49.57, 18.84, 613),
    ):
        print(f"  | {ds:<12} | {pd:>5.2f} | {fa:>8.2f} | {f1:>5.2f} | {iou:>6.2f} | {sec:>6.0f} |")
    print("  与统一超参的 RLCM(k=8) / 融合(k=10) 对照（Pd / Fa / IoU）：")
    print("    NUAA    RLCM 92.30 / 0.63 / 38.57，融合 97.94 / 0.37 / 45.63 → IPI 92.30 / 1.03 / 39.91")
    print("    IRSTD   RLCM 92.26 / 5.75 / 12.26，融合 96.97 / 7.60 / 15.34 → IPI 89.23 / 7.84 / 10.93")
    print("    NUDT    RLCM 86.46 / 2.54 / 13.85，融合 85.71 / 1.84 / 18.12 → IPI 83.07 / 2.16 / 18.84")
    print("  结论：IPI 的全局低秩假设在 NUAA 上能与 RLCM 打平，NUDT 上 IoU 18.84 甚至")
    print("        是统一超参最高；但 IRSTD-1k 复杂云杂波下明显落后，且 15 轮 SVD 使")
    print("        它比顶帽慢约两百倍，适合离线对照而非实时前端。详见 results/ipi_results.md。")
    print("  复现命令：")
    print("    python -m projects.ir_small_target.dataset_eval --method ipi --k 12 --dataset all")
    print("    --ipi-patch-size 5 --ipi-stride 2 --ipi-iter 15 --ipi-prior contrast")
    print("    --ipi-strength 3.0 --ipi-fold mean")
    print("    # 关掉局部先验即原始 IPI：--ipi-prior none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
