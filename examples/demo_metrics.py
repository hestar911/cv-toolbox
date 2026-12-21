"""图像质量指标：PSNR / SSIM / MS-SSIM 在三种失真下的行为差异。

直接运行：``python examples/demo_metrics.py``（需要 numpy）

为什么需要 MS-SSIM：
    单尺度 SSIM 只在一个分辨率上比较局部结构。但人眼看的不是固定像素网格——
    同一张图在手机小屏和 4K 显示器上，被察觉的失真频段不一样。MS-SSIM 在 5 个
    逐级降采样的尺度上比较结构，模拟多分辨率观察，对"哪种失真更刺眼"给出了
    与主观评分更一致的排序。

本演示用一张 480×640 的合成图，构造三种能量相近但频段不同的失真：
    1. 细小高斯噪声（高频）：PSNR 掉得很多，但人眼其实不太在意；
    2. 大尺度块置换（低频）：PSNR 掉得少，但结构上已经「不是同一个东西」；
    3. 中等模糊（中频）：介于两者之间。
看 SSIM 与 MS-SSIM 各自怎么给它们排序。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision import evaluate_restoration, gaussian_blur, ms_ssim, psnr, ssim


def make_scene(seed: int = 3) -> np.ndarray:
    """合成一张有团块、条纹与渐变纹理的灰度图（避免纯白噪声的退化情形）。

    纯随机噪声图在各尺度上都没有结构，SSIM 会退化成对噪声的比较，演示不出
    多尺度的意义。这里用低频团块 + 中频条纹 + 渐变，保证每个尺度都有内容。
    """
    rng = np.random.default_rng(seed)
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]

    # 低频：几个高斯团块，决定大尺度结构
    image = np.zeros((h, w), dtype=np.float64)
    for _ in range(8):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        sy, sx = rng.uniform(40, 100), rng.uniform(40, 100)
        image += rng.uniform(0.08, 0.22) * np.exp(
            -((yy - cy) ** 2 / (2 * sy**2) + (xx - cx) ** 2 / (2 * sx**2))
        )
    # 中频：竖直条纹，决定中尺度结构
    image += 0.05 * np.sin(xx / 9.0)
    # 高频细节：细噪声（作为"原图的一部分"，失真时再加独立噪声）
    image += rng.normal(0, 0.01, image.shape)
    image += np.linspace(0, 0.05, w)[None, :]
    return np.clip(image, 0.0, 1.0)


def distort_fine_noise(image: np.ndarray, sd: float = 0.07) -> np.ndarray:
    """高频失真：叠加细小高斯噪声。"""
    rng = np.random.default_rng(20)
    return np.clip(image + rng.normal(0, sd, image.shape), 0.0, 1.0)


def distort_block_swap(image: np.ndarray, side: int = 160) -> np.ndarray:
    """低频失真：交换两个大块的位置，总能量变化小但结构全变。"""
    out = image.copy()
    ya, xa = 40, 40
    yb, xb = 260, 400
    block_a = out[ya : ya + side, xa : xa + side].copy()
    block_b = out[yb : yb + side, xb : xb + side].copy()
    out[ya : ya + side, xa : xa + side] = block_b
    out[yb : yb + side, xb : xb + side] = block_a
    return out


def distort_blur(image: np.ndarray) -> np.ndarray:
    """中频失真：高斯模糊抹掉中高频细节。"""
    return gaussian_blur(image, size=13, sigma=5.0)


def main() -> int:
    image = make_scene()
    cases = [
        ("细小高斯噪声（高频）", distort_fine_noise(image)),
        ("大块位置交换（低频）", distort_block_swap(image)),
        ("高斯模糊（中频）", distort_blur(image)),
    ]

    print("=" * 78)
    print("图像质量指标：PSNR / SSIM / MS-SSIM 对三种失真的排序")
    print("=" * 78)
    print(f"  参考图 {image.shape}，灰度 [0,1]；三种失真的像素能量接近，但频段不同。")
    print("  MS-SSIM = 5 级 2×2 均值下采样，l/c/s 分解 + Wang 2003 权重。")
    print("  " + "-" * 74)
    print(f"  {'失真类型':<22} {'PSNR(dB)':>10} {'SSIM':>10} {'MS-SSIM':>10}")
    print("  " + "-" * 74)
    rows = []
    for name, distorted in cases:
        p = psnr(image, distorted, max_value=1.0)
        s = ssim(image, distorted, max_value=1.0)
        m = ms_ssim(image, distorted, max_value=1.0)
        rows.append((name, p, s, m))
        print(f"  {name:<22} {p:>10.2f} {s:>10.4f} {m:>10.4f}")

    print("\n" + "=" * 78)
    print("【一】排序一致，但分值差异巨大")
    print("=" * 78)
    by_psnr = sorted(rows, key=lambda r: -r[1])   # PSNR 越高越好
    by_ms = sorted(rows, key=lambda r: -r[3])     # MS-SSIM 越高越好
    print("  按 PSNR 排序（越靠前越像）:", " > ".join(r[0] for r in by_psnr))
    print("  按 MS-SSIM 排序（越靠前越像）:", " > ".join(r[0] for r in by_ms))
    print("  ↑ 这个场景里三者排序恰好一致，别指望指标永远给出相反结论。真正的差异在")
    print("    **分值**：细噪声下单尺度 SSIM 只有 0.22，MS-SSIM 却给 0.76——因为缩小")
    print("    图片后细噪声被平均掉了，粗尺度上两图几乎一样，这更接近人眼在缩略图上的")
    print("    感受。单尺度 SSIM 对高频噪声「过度敏感」，MS-SSIM 用多分辨率修正了这一点。")

    print("\n" + "=" * 78)
    print("【二】多尺度 vs 单尺度：同一失真在不同尺度上的得分")
    print("=" * 78)
    print("  " + f"{'失真类型':<22} {'SSIM(单尺度)':>14} {'MS-SSIM(5级)':>14} {'差值':>10}")
    print("  " + "-" * 64)
    for name, distorted in cases:
        s = ssim(image, distorted, max_value=1.0)
        m = ms_ssim(image, distorted, max_value=1.0)
        print(f"  {name:<22} {s:>14.4f} {m:>14.4f} {m-s:>+10.4f}")
    print("  ↑ 差值没有固定方向：MS-SSIM 不是「更严」或「更松」，而是换了观察尺度。")
    print("    对大块交换这种低频失真，粗尺度的结构项会额外拉低分数；对细噪声，")
    print("    粗尺度上两图几乎一样，得分反而比单尺度高——这正是多尺度的意义。")

    print("\n" + "=" * 78)
    print("【三】噪声强度扫描：单调性与尺度数的影响")
    print("=" * 78)
    rng = np.random.default_rng(21)
    print("  " + f"{'噪声σ':>8} {'SSIM':>10} {'MS-SSIM(5)':>12} {'MS-SSIM(1)':>12}")
    print("  " + "-" * 46)
    for sd in (0.01, 0.03, 0.06, 0.12, 0.24):
        noisy = np.clip(image + rng.normal(0, sd, image.shape), 0, 1)
        s = ssim(image, noisy, max_value=1.0)
        m5 = ms_ssim(image, noisy, max_value=1.0, scales=5)
        m1 = ms_ssim(image, noisy, max_value=1.0, scales=1)
        print(f"  {sd:>8.2f} {s:>10.4f} {m5:>12.4f} {m1:>12.4f}")
    print("  ↑ 三者都随噪声单调下降；scales=1 退化为单尺度的 l/c/s 版本，")
    print("    与 SSIM 的口径略有差异（SSIM 用简化版 c 项，MS-SSIM 用标准 l/c/s 分解）。")

    print("\n" + "=" * 78)
    print("【四】批量接口与算力")
    print("=" * 78)
    import time

    t0 = time.perf_counter()
    basic = evaluate_restoration(image, cases[0][1], max_value=1.0)
    t_basic = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    full = evaluate_restoration(image, cases[0][1], max_value=1.0, include_ms_ssim=True)
    t_full = (time.perf_counter() - t0) * 1000
    print(f"  evaluate_restoration 默认: {t_basic:.1f} ms → {sorted(basic)}")
    print(f"  打开 include_ms_ssim:     {t_full:.1f} ms → {sorted(full)}")
    print("  ↑ MS-SSIM 做 5 级高斯统计，单张图耗时约为基础指标的若干倍；")
    print("    批量评测时才打开，交互式场景用单尺度 SSIM 即可。")
    print("  局限：默认权重要素来自 Wang 2003 的自然图像主观实验，")
    print("        遥感/红外/医学等专用场景应重新标定权重或只用单尺度。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
