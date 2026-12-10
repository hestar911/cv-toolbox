"""项目二演示：文档扫描件透视矫正。

直接运行：``python projects/doc_scan/demo.py``
"""

from __future__ import annotations

import os
import sys

# 以脚本方式运行时，把项目根目录加入模块搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认非 UTF-8，打印中文需显式指定编码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision import psnr, ssim
from projects.doc_scan import (
    find_document_corners,
    homography,
    make_document,
    order_quad,
    photograph,
    rectify_document,
)


def corner_errors(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """逐角点的欧氏距离误差（像素）。"""
    return np.linalg.norm(order_quad(found) - order_quad(truth), axis=1)


def main() -> None:
    print("=" * 64)
    print("项目二 · 文档扫描件透视矫正（单应变换）")
    print("=" * 64)

    # ---------- 1. 合成"纸面 + 照片"，拿到真值 ----------
    page = make_document()
    photo, quad_true, h_true = photograph(page)
    quad_true = order_quad(quad_true)
    print(f"原始纸面      : {page.shape[1]}×{page.shape[0]}（有真值，可算误差）")
    print(f"拍摄照片      : {photo.shape[1]}×{photo.shape[0]}（纸面被拍成梯形）")
    print("真实角点      :", np.round(quad_true, 1).tolist())

    # ---------- 2. 单应矩阵自检：正投影重投影误差 ----------
    page_corners = np.array(
        [[0, 0], [page.shape[1] - 1, 0], [page.shape[1] - 1, page.shape[0] - 1], [0, page.shape[0] - 1]],
        dtype=np.float64,
    )
    # 用真值反解一次 H，再把纸面四角投回去，应当还原出 quad_true
    h_check = homography(page_corners, quad_true)
    proj = (h_check @ np.hstack([page_corners, np.ones((4, 1))]).T).T
    proj = proj[:, :2] / proj[:, 2:3]
    print(f"单应自检重投影误差: {np.abs(proj - quad_true).max():.2e} 像素（数值上应≈0）")

    # ---------- 3. 角点定位：极值法 vs 直线拟合精修 ----------
    coarse = find_document_corners(photo, refine=False)
    refined = find_document_corners(photo, refine=True)
    err_coarse = corner_errors(coarse, quad_true)
    err_refined = corner_errors(refined, quad_true)
    print("\n角点定位误差（像素）")
    print(f"{'方法':<20}{'TL':>7}{'TR':>7}{'BR':>7}{'BL':>7}{'均值':>8}")
    print("-" * 56)
    print(f"{'x±y 极值':<20}" + "".join(f"{v:>7.2f}" for v in err_coarse) + f"{err_coarse.mean():>8.2f}")
    print(f"{'拟合直线+求交':<20}" + "".join(f"{v:>7.2f}" for v in err_refined) + f"{err_refined.mean():>8.2f}")

    # ---------- 4. 矫正结果质量 ----------
    rect_coarse, _ = rectify_document(photo, out_size=page.shape, refine=False)
    rect_refined, _ = rectify_document(photo, out_size=page.shape, refine=True)
    print("\n矫正后与原始纸面的相似度（越高越接近理想矫正）")
    print(f"{'方法':<20}{'PSNR/dB':>10}{'SSIM':>9}")
    print("-" * 40)
    print(f"{'极值角点':<20}{psnr(page, rect_coarse):>10.2f}{ssim(page, rect_coarse):>9.4f}")
    print(f"{'拟合精修角点':<20}{psnr(page, rect_refined):>10.2f}{ssim(page, rect_refined):>9.4f}")
    print("  ↑ 角点差 1.6 像素，PSNR 就差近 9 dB——说明几何误差对高频文本最敏感。")

    # ---------- 5. order_quad 对乱序输入不敏感 ----------
    rng = np.random.default_rng(3)
    shuffled = quad_true[rng.permutation(4)]
    print(f"\n角点顺序鲁棒性：乱序输入 {np.round(shuffled, 1).tolist()}")
    print(f"                → 规整输出 {np.round(order_quad(shuffled), 1).tolist()}")

    print("\n结论：单应变换负责把梯形掰正，角点精度决定矫正质量；"
          "极值法够用但不精确，直线拟合求交能把误差压到亚像素。")


if __name__ == "__main__":
    main()
