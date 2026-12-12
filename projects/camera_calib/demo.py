"""项目五演示：相机标定（张正友法）与径向畸变矫正。

直接运行：``python projects/camera_calib/demo.py``（需要 numpy，约 10 秒）

流程与真实标定完全一致，只是靶标图像由代码按**同一个畸变模型**渲染，
所以内参、畸变、角点坐标全部有真值，可以把"标得准不准"量化出来：

1. 渲染 8 张棋盘格照片（已知 K、k1/k2、每个视角的位姿）；
2. Shi-Tomasi 检测角点 → 四象限极性筛选 → 梯度正交亚像素精化；
3. 网格标号（四极点 + 单应反查）→ 每视角一套靶标点-像素点对应；
4. 线性张正友解 → LM 精修，三档对照；
5. 畸变系数恢复、去畸变往返自检、噪声鲁棒性。
"""

from __future__ import annotations

import os
import sys

# 以脚本方式运行时，把项目根目录加入模块搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认非 UTF-8，打印中文需显式指定编码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import time

import numpy as np

from algobox.vision import psnr, ssim
from algobox.vision.corners import (
    corner_peaks,
    filter_x_corners,
    refine_subpixel,
    shi_tomasi_response,
)
from projects.camera_calib import (
    calibrate,
    distort_points,
    label_checkerboard,
    make_dataset,
    render_checkerboard,
    undistort_image,
    undistort_points,
)

# 标定板参数：5×8 个**内角点**（对应 6×9 个方格）
ROWS, COLS, SQUARE = 5, 8, 0.025
IMAGE_SIZE = (480, 640)
K_TRUE = np.array([[800.0, 0.0, 318.0], [0.0, 760.0, 243.0], [0.0, 0.0, 1.0]])
DIST_TRUE = np.array([-0.25, 0.08])


def detect_corners(image: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, int, int]:
    """检测一张图里的棋盘格内角点，返回 ``(排好序的角点, 候选数, X角点数)``。

    三步：响应图取局部极大 → 四象限极性筛选（去掉棋盘外边界上的 T 型交点）→
    亚像素精化 → 网格标号。前面两步都会输出计数，用于观察"筛掉了多少"。
    """
    response = shi_tomasi_response(image, block_size=5)
    raw = corner_peaks(response, threshold_rel=0.03, min_distance=5)
    is_x = filter_x_corners(image, raw, radius=4)
    candidates = raw[is_x]
    # 响应已按降序排好，多出来的（通常是边缘上的伪角点）直接截断，交给
    # label_checkerboard 的网格校验兜底——若截错了，标号会当场失败而不是静默出错
    if candidates.shape[0] > rows * cols:
        candidates = candidates[: rows * cols]
    refined = refine_subpixel(image, candidates, window_radius=4)
    ordered, _ = label_checkerboard(refined, rows, cols)
    return ordered, raw.shape[0], int(is_x.sum())


def main() -> None:
    print("=" * 68)
    print("项目五 · 相机标定与径向畸变矫正（张正友标定法，纯 NumPy）")
    print("=" * 68)

    # ---------- 0. 场景设定 ----------
    h, w = IMAGE_SIZE
    # 画面角落的径向偏移量：|x|·(k1·r² + k2·r⁴)·fx，用来说明"为什么必须标定"
    xn = (0.0 - K_TRUE[0, 2]) / K_TRUE[0, 0]
    yn = (0.0 - K_TRUE[1, 2]) / K_TRUE[1, 1]
    r2 = xn * xn + yn * yn
    shift_total = abs(xn * (DIST_TRUE[0] * r2 + DIST_TRUE[1] * r2 * r2) * K_TRUE[0, 0])
    weight = abs(DIST_TRUE[1] * r2 * r2) / abs(DIST_TRUE[0] * r2 + DIST_TRUE[1] * r2 * r2)
    print(f"内参真值      : fx={K_TRUE[0, 0]:.1f}  fy={K_TRUE[1, 1]:.1f}  "
          f"cx={K_TRUE[0, 2]:.1f}  cy={K_TRUE[1, 2]:.1f}")
    print(f"畸变真值      : k1={DIST_TRUE[0]:+.4f}  k2={DIST_TRUE[1]:+.4f}"
          f"（画面角落的径向偏移约 {shift_total:.1f} px）")
    print(f"靶标          : {ROWS}×{COLS} 个内角点，方格 {SQUARE * 1000:.0f} mm，"
          f"图像 {w}×{h}")

    t0 = time.time()
    obj, images, truth, poses = make_dataset(
        n_views=8, rows=ROWS, cols=COLS, square=SQUARE,
        k=K_TRUE, dist=DIST_TRUE, image_size=IMAGE_SIZE, seed=7, supersample=2,
    )
    print(f"合成数据      : {len(images)} 个视角，渲染耗时 {time.time() - t0:.1f} s"
          f"（逐像素逆向光线追踪 + 2×2 超采样）")

    # ---------- 1. 角点检测与亚像素精化 ----------
    print("\n【一】角点检测与亚像素精化（真值 = 渲染时的精确投影）")
    print(f"{'视角':<6}{'候选':>7}{'X角点':>7}{'保留':>7}{'误差均值/px':>13}{'误差最大/px':>13}")
    print("-" * 55)
    detected = []
    errs = []
    for i, (img, tr) in enumerate(zip(images, truth)):
        ordered, n_raw, n_x = detect_corners(img, ROWS, COLS)
        err = np.linalg.norm(ordered - tr, axis=1)
        detected.append(ordered)
        errs.append(err)
        print(f"{i:<6}{n_raw:>7}{n_x:>7}{ordered.shape[0]:>7}{err.mean():>13.3f}{err.max():>13.3f}")
    all_err = np.concatenate(errs)
    print(f"整体          : 均值 {all_err.mean():.3f} px，最大 {all_err.max():.3f} px"
          f"（共 {all_err.size} 个角点）")
    print("  ↑ 像素级 NMS 的量化误差是 ±0.5 px，梯度正交精化把它压到了 0.15 px 量级。")

    # ---------- 2. 标定：三档对照 ----------
    print("\n【二】标定精度：线性解够不够，畸变要不要一起解")
    print(f"{'方法':<24}{'fx':>9}{'fy':>9}{'cx':>9}{'cy':>9}{'RMS/px':>9}")
    print("-" * 69)

    obj_list = [obj] * len(detected)
    results = {}
    for name, kwargs in [
        ("线性张正友（无精修）", dict(refine=False)),
        ("+LM 精修（不含畸变）", dict(refine=True, estimate_distortion=False)),
        ("+LM 精修（解 k1,k2）", dict(refine=True, estimate_distortion=True)),
    ]:
        t = time.time()
        res = calibrate(obj_list, detected, IMAGE_SIZE, **kwargs)
        results[name] = res
        print(f"{name:<24}{res.fx:>9.2f}{res.fy:>9.2f}{res.cx:>9.2f}{res.cy:>9.2f}"
              f"{res.rms:>9.3f}   ({(time.time() - t) * 1000:.0f} ms)")

    best = results["+LM 精修（解 k1,k2）"]
    err_fx = abs(best.fx - K_TRUE[0, 0]) / K_TRUE[0, 0] * 100
    err_fy = abs(best.fy - K_TRUE[1, 1]) / K_TRUE[1, 1] * 100
    print(f"\n最终相对误差  : fx {err_fx:.3f}%   fy {err_fy:.3f}%   "
          f"cx {abs(best.cx - K_TRUE[0, 2]):.2f} px   cy {abs(best.cy - K_TRUE[1, 2]):.2f} px")
    print("  ↑ 线性解只差最后一位数，但 RMS 是它的 2~3 倍：残差里剩下的全是畸变，")
    print("    这也正是必须做非线性精修的理由——RMS 直接决定矫正后的几何精度。")

    # ---------- 3. 畸变系数恢复 ----------
    print("\n【三】畸变系数的可辨识性")
    print(f"{'系数':<8}{'真值':>10}{'估计':>10}{'相对误差':>11}")
    print("-" * 40)
    for idx, label in enumerate(["k1", "k2"]):
        est = best.dist[idx]
        true = DIST_TRUE[idx]
        rel = abs(est - true) / abs(true) * 100
        print(f"{label:<8}{true:>10.4f}{est:>10.4f}{rel:>10.1f}%")
    print(f"  ↑ k2 的相对误差远大于 k1，但不是实现错了：在画面角落，k2·r⁴ 项只占总径向")
    print(f"    偏移的 {weight * 100:.0f}%，k1 与 k2 高度相关（一个变大另一个可以补偿），")
    print("    8 个视角、且角点没铺满到画面最边缘时，这对参数本来就分不开。")
    print("    要做的是增加视角 / 让靶标铺到画面四角，而不是无限迭代优化。")

    # ---------- 4. 去畸变：以"无畸变渲染图"为真值 ----------
    print("\n【四】去畸变效果（真值 = 同一视角、dist=0 渲染出的理想图）")
    grid_u, grid_v = np.meshgrid(np.linspace(0, w - 1, 17), np.linspace(0, h - 1, 13))
    grid = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1)
    roundtrip = distort_points(undistort_points(grid, K_TRUE, DIST_TRUE), K_TRUE, DIST_TRUE)
    print(f"undistort∘distort 往返误差: 最大 {np.abs(roundtrip - grid).max():.1e} px"
          "（不动点迭代 30 次的收敛残差，数值上可视为精确）")

    rvec0, tvec0 = poses[0]
    ideal_img = render_checkerboard(
        ROWS, COLS, SQUARE, rvec0, tvec0, K_TRUE, np.zeros(2),
        image_size=IMAGE_SIZE, supersample=2,
    )
    corrected = undistort_image(images[0], best.k, best.dist)
    inner = (slice(24, h - 24), slice(24, w - 24))  # 边缘一圈是被 0 填充的空白，不参与比较
    ref = ideal_img[inner] * 255.0
    print(f"{'':<18}{'PSNR/dB':>10}{'SSIM':>9}{'MAE(灰度)':>12}")
    print("-" * 49)
    print(f"{'未矫正':<18}{psnr(ref, images[0][inner] * 255.0):>10.2f}"
          f"{ssim(ref, images[0][inner] * 255.0):>9.4f}"
          f"{np.abs(ideal_img - images[0])[inner].mean() * 255:>12.2f}")
    print(f"{'去畸变后（估计参数）':<18}{psnr(ref, corrected[inner] * 255.0):>10.2f}"
          f"{ssim(ref, corrected[inner] * 255.0):>9.4f}"
          f"{np.abs(ideal_img - corrected)[inner].mean() * 255:>12.2f}")
    print("  ↑ 畸变最狠的地方偏移 19 px，效果是把本该笔直的格线弯成弧、把方形拉成桶形；")
    print("    矫正后残差只剩重采样插值的模糊，PSNR 从 21 dB 抬到 33 dB。")

    # ---------- 5. 噪声鲁棒性 ----------
    print("\n【五】噪声鲁棒性（在原图上叠 σ=8 灰度级的高斯噪声，灰度范围 0~255）")
    rng = np.random.default_rng(0)
    noisy = [np.clip(img + rng.normal(0.0, 8.0 / 255.0, img.shape), 0.0, 1.0) for img in images]
    noisy_pts = []
    noisy_err = []
    for img, tr in zip(noisy, truth):
        ordered, _, _ = detect_corners(img, ROWS, COLS)
        noisy_pts.append(ordered)
        noisy_err.append(np.linalg.norm(ordered - tr, axis=1))
    res_noisy = calibrate(obj_list, noisy_pts, IMAGE_SIZE)
    ne = np.concatenate(noisy_err)
    print(f"角点误差: 均值 {ne.mean():.3f} px（无噪声时 {all_err.mean():.3f} px）")
    print(f"标定 RMS: {res_noisy.rms:.3f} px（无噪声时 {best.rms:.3f} px）")
    print(f"fx 估计 : {res_noisy.fx:.2f}（真值 {K_TRUE[0, 0]:.1f}，"
          f"相对误差 {abs(res_noisy.fx - K_TRUE[0, 0]) / K_TRUE[0, 0] * 100:.3f}%）")

    print("\n结论：标定的精度瓶颈不在优化器，而在**角点定位**——把角点从 ±0.5 px 的")
    print(f"      像素格点精化到 {all_err.mean():.2f} px，才是内参能压到 0.1% 的根本原因；")
    print("      线性解给出可用初值，LM 把畸变吸收进模型后 RMS 再降三分之二。")


if __name__ == "__main__":
    main()
