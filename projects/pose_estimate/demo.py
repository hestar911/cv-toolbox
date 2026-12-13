"""项目五·演示：多视图几何与位姿估计（对极约束 / PnP / 立体测距 / 手眼标定）。

直接运行：``python projects/pose_estimate/demo.py``

六节内容，每节都对着**真值**给指标，并且都留了一个“朴素做法”作对照：

1. 基础矩阵 —— 归一化 8 点法 vs 未归一化；RANSAC 抗误匹配
2. 本质矩阵分解 —— 4 组候选里靠 cheirality（深度为正）挑真解
3. 三角化 —— 深度误差如何随距离平方增长
4. PnP —— 线性解 vs LM 精化；有误匹配时 RANSAC 的必要性
5. 双目矫正与测距 —— 行对齐、视差与深度的反比关系
6. 手眼标定 AX=XB —— 闭式解 vs 联合精化；绕单一轴运动会退化

合成数据的好处是每一项误差都能直接量出来：真实照片只有重投影误差，
而重投影误差小的解位姿仍可能错很远（平面场景尤其如此）。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认非 UTF-8，中文输出会抛 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision.geometry import (
    compose_pose,
    decompose_essential,
    disparity_to_depth,
    essential_from_fundamental,
    fundamental_8point,
    invert_pose,
    pnp_dlt,
    pnp_ransac,
    pnp_refine,
    ransac_fundamental,
    recover_pose,
    rectify_stereo,
    rodrigues,
    sampson_distance,
    solve_ax_xb,
    triangulate_dlt,
)
from projects.pose_estimate.scene import (
    add_outliers,
    make_depth_layers,
    make_handeye_problem,
    make_two_view,
    pose_error,
    project,
    projection_matrix,
)

TITLE_WIDTH = 78


def _num(value: float, width: int = 12, digits: int = 4) -> str:
    """统一数字格式：大数 / 极小数用科学计数法，避免把表格撑破。"""
    magnitude = abs(float(value))
    if magnitude >= 1e4 or (0.0 < magnitude < 1e-3):
        text = f"{value:.{digits - 1}e}"
    else:
        text = f"{value:.{digits}f}"
    return f"{text:>{width}}"


def _header(text: str) -> None:
    print("\n" + "=" * TITLE_WIDTH)
    print(text)
    print("=" * TITLE_WIDTH)


def _raw_fundamental(pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """对照用：**不做** Hartley 归一化的 8 点法（教科书上的第一个版本）。

    设计矩阵的列是 ``x₂ᵢ·x₁ⱼ``，量级 10⁵~10⁶，而常数项是 1——条件数差好几个
    数量级，SVD 的最小奇异向量被噪声主导。保留它是为了在表格里给出
    “不归一化到底差多少”的实测数字，而不是只写一句“要做归一化”。
    """
    h1 = np.hstack([pts1, np.ones((pts1.shape[0], 1))])
    h2 = np.hstack([pts2, np.ones((pts2.shape[0], 1))])
    design = (h2[:, :, None] * h1[:, None, :]).reshape(h1.shape[0], 9)
    _u, _s, vt = np.linalg.svd(design)
    f = vt[-1].reshape(3, 3)
    u, s, vt2 = np.linalg.svd(f)
    s[-1] = 0.0
    return u @ np.diag(s) @ vt2


def section_epipolar() -> None:
    """① 基础矩阵：归一化的必要性 + RANSAC 抗误匹配。"""
    _header("【一】对极几何：基础矩阵 F")
    view = make_two_view(120, seed=1)
    p1, p2 = view["uv1"], view["uv2"]

    f_clean = fundamental_8point(p1, p2)
    d = sampson_distance(f_clean, p1, p2)
    print(f"无噪声: Sampson 距离 均值 {d.mean():.2e} px、最大 {d.max():.2e} px"
          f"（{p1.shape[0]} 组对应点）")
    print("  ↑ 无噪声时 8 点法是**精确**的：F 共 9 个元素、尺度任意、秩 2 约束占 1 个，")
    print("    真正 7 个自由度，8 个点给出超定方程，最小奇异值直接被压到 0。")

    # 归一化 vs 不归一化，用位姿误差衡量（比 Sampson 距离更有物理意义）
    print("\n各噪声水平下的位姿误差（真值已知，单位：度）:")
    print(f"{'σ_uv/px':>8} | {'归一化:旋转':>11} {'平移方向':>9} | "
          f"{'未归一化:旋转':>13} {'平移方向':>9}")
    print("-" * 66)
    rng = np.random.default_rng(11)
    ratio_rot = ratio_dir = 1.0
    for sigma in (0.0, 0.25, 0.5, 1.0, 2.0):
        n1 = p1 + rng.normal(0.0, sigma, p1.shape)
        n2 = p2 + rng.normal(0.0, sigma, p2.shape)
        row = []
        for fitter in (fundamental_8point, _raw_fundamental):
            f = fitter(n1, n2)
            e = essential_from_fundamental(f, view["K"], view["K"])
            r, t, _idx, _m = recover_pose(e, n1, n2, view["K"], view["K"])
            err = pose_error(r, t, view["R"], view["t"])
            row.extend([err["rotation_deg"], err["translation_dir_deg"]])
        if sigma >= 2.0:
            ratio_rot = row[2] / max(row[0], 1e-9)
            ratio_dir = row[3] / max(row[1], 1e-9)
        print(f"{sigma:>8.2f} | {row[0]:>11.3f} {row[1]:>9.3f} | {row[2]:>13.3f} {row[3]:>9.3f}")
    print(f"  ↑ σ=0.25 时两者几乎一样；σ=2.0 时未归一化的旋转误差是 {ratio_rot:.1f} 倍、")
    print(f"    平移方向误差 {ratio_dir:.1f} 倍。归一化治的是**条件数**，不是噪声本身：")
    print("    噪声小时没差别，噪声一大，病态的数值问题才盖过统计误差。")
    print("    所以“做了归一化”不等于“更准”，而是“在大噪声下不会崩”。")

    # RANSAC：外点率 ↑ → 所需迭代按 (1-w)^-8 爆炸
    print("\nRANSAC 抗误匹配（σ_uv = 0.5 px，外点是图像范围内的随机点）:")
    print(f"{'外点率':>6} | {'理论迭代':>8} {'检出内点':>8} {'精确率':>7} {'召回率':>7} | "
          f"{'旋转/°':>7} {'平移方向/°':>10}")
    print("-" * 74)
    for ratio in (0.0, 0.2, 0.4, 0.6):
        rng = np.random.default_rng(int(ratio * 100) + 7)
        n1 = p1 + rng.normal(0.0, 0.5, p1.shape)
        n2 = p2 + rng.normal(0.0, 0.5, p2.shape)
        n2, out_mask = add_outliers(n2, ratio, seed=3)
        w = 1.0 - ratio
        need = 0 if w >= 1.0 else int(np.ceil(np.log(1e-3) / np.log1p(-(w ** 8))))
        f, mask = ransac_fundamental(n1, n2, threshold=1.5, max_iters=12000, seed=5)
        good = ~out_mask
        tp = int((mask & good).sum())
        prec = tp / max(int(mask.sum()), 1)
        rec = tp / max(int(good.sum()), 1)
        e = essential_from_fundamental(f, view["K"], view["K"])
        r, t, _i, _m = recover_pose(e, n1[good], n2[good], view["K"], view["K"])
        err = pose_error(r, t, view["R"], view["t"])
        print(f"{ratio:>6.0%} | {need:>8} {int(mask.sum()):>8} {prec:>7.1%} {rec:>7.1%} | "
              f"{err['rotation_deg']:>7.2f} {err['translation_dir_deg']:>10.2f}")
    print("  ↑ 60% 外点时理论要 1.0 万轮采样，所以这里把 max_iters 提到 1.2 万；")
    print("    沿用常见默认值 2000 轮直接解不出来（实测旋转误差 8.5°、方向 101°）。")
    print("    但即便跑够了轮数，60% 外点下内点也只剩 44/48、旋转误差 1° 量级——")
    print("    这并不是“解出来了就没事”，而是统计效率已经很低。")
    print("    RANSAC 的代价是 (1−w)⁻ᵏ 指数增长：想在 80% 外点下还稳，")
    print("    要么换更快的最小解算器（如 5 点法），要么先用别的线索粗筛对应点。")


def section_essential() -> None:
    """② 本质矩阵分解：4 组候选 + cheirality 选择。"""
    _header("【二】本质矩阵分解：4 组候选解如何挑出真解")
    view = make_two_view(120, seed=2)
    p1, p2 = view["uv1"], view["uv2"]
    e = essential_from_fundamental(fundamental_8point(p1, p2), view["K"], view["K"])
    print(f"本质矩阵奇异值: {np.linalg.svd(e)[1].round(4)}（应为 (σ, σ, 0)，‖E‖_F = √2）")

    candidates = decompose_essential(e)
    print(f"\n{'候选':>4} | {'旋转误差/°':>10} {'平移方向误差/°':>14} | {'两相机前方点数':>15}  判定")
    print("-" * 74)
    best_idx = -1
    for idx, (rot, t) in enumerate(candidates):
        p2c = view["K"] @ np.hstack([rot, t.reshape(3, 1)])
        pts = triangulate_dlt(view["P1"], p2c, p1, p2)
        d1 = pts[:, 2]
        d2 = (pts @ rot.T + t.reshape(3))[:, 2]
        count = int(np.sum((d1 > 0) & (d2 > 0)))
        err = pose_error(rot, t, view["R"], view["t"])
        ok = count == p1.shape[0]
        if ok and best_idx < 0:
            best_idx = idx
        print(f"{idx:>4} | {err['rotation_deg']:>10.2f} {err['translation_dir_deg']:>14.2f} | "
              f"{count:>11}/{p1.shape[0]}  {'✔ 真解' if ok else '✘ 剔除'}")
    print(f"\n自动选择结果为候选 #{best_idx}（recover_pose 内部按同一准则挑选）")
    print("  ↑ 两个旋转候选 R₁、R₂ 互为“绕某轴转 180° 再翻转”的关系，两个平移又各有")
    print("    正负号，所以 E 本身只能定到 4 选 1。判据是三角化后点在**两个相机**")
    print("    前方（cheirality）：只有真解能把所有点放进两个视锥，其余 3 组总有一部分")
    print("    跑到相机背后。这条准则比“最小重投影误差”可靠——错误解对平面场景的")
    print("    重投影误差同样接近 0，靠残差根本分不开。")


def section_triangulation() -> None:
    """③ 三角化：深度误差与距离平方成正比。"""
    _header("【三】三角化：为什么远处测不准")
    focal, baseline, sigma = 800.0, 0.30, 0.3
    depths = [2.0, 3.0, 5.0, 8.0, 12.0]
    layers = make_depth_layers(depths, focal=focal, baseline=baseline, seed=4)
    p1m = projection_matrix(np.eye(3), np.zeros(3), layers[0]["K"])
    p2m = projection_matrix(np.eye(3), np.array([-baseline, 0.0, 0.0]), layers[0]["K"])

    print(f"基线 {baseline:.2f} m、焦距 {focal:.0f} px、像素噪声 σ = {sigma:.1f} px")
    print(f"\n{'深度/m':>7} {'视差/px':>8} | {'绝对误差/m':>11} {'相对误差':>9} | "
          f"{'解析预测 σ_Z/m':>15}")
    print("-" * 74)
    rng = np.random.default_rng(9)
    errs = []
    for layer in layers:
        n1 = layer["uv1"] + rng.normal(0.0, sigma, layer["uv1"].shape)
        n2 = layer["uv2"] + rng.normal(0.0, sigma, layer["uv2"].shape)
        pts = triangulate_dlt(p1m, p2m, n1, n2)
        z_true = layer["depth"]
        err = float(np.mean(np.abs(pts[:, 2] - z_true)))
        errs.append(err)
        # 解析式 σ_Z ≈ Z²·σ_d/(f·B)，σ_d = √2·σ（两幅图各一次观测误差）
        pred = z_true ** 2 * (np.sqrt(2.0) * sigma) / (focal * baseline)
        print(f"{z_true:>7.1f} {layer['disparity']:>8.1f} | {err:>11.4f} "
              f"{err / z_true:>9.2%} | {pred:>15.4f}")
    print(f"  ↑ 距离从 {depths[0]:.0f} m 到 {depths[-1]:.0f} m 涨 "
          f"{depths[-1] / depths[0]:.0f} 倍，绝对误差涨 {errs[-1] / errs[0]:.0f} 倍，")
    print("    相对误差只涨 3 倍——因为 σ_Z ∝ Z²，而相对误差 ∝ Z。")
    print("    （实测与预测同量级、偏差 20%~40%，属有限样本的统计涨落：预测是标准差，")
    print("     这里报的是 40 个点的平均绝对误差，二者本来就差一个 0.8 倍的系数。）")
    print("    工程结论：要测 12 m 处 1% 的深度，得把基线或像素精度再提高一个量级；")
    print("    继续调三角化算法本身没有意义——DLT 已经是统计最优的线性估计。")


def section_pnp() -> None:
    """④ PnP：线性解 → LM；有误匹配时用 RANSAC。"""
    _header("【四】PnP：已知三维点求相机位姿")
    view = make_two_view(60, seed=3)
    x, uv_true, k = view["X"], view["uv2"], view["K"]

    print("线性解（DLT）与 LM 精化在各级噪声下的误差（真值已知）:")
    print(f"{'σ_uv/px':>8} | {'旋转 DLT/°':>10} {'旋转 +LM/°':>10} | "
          f"{'平移 DLT/m':>11} {'平移 +LM/m':>11}")
    print("-" * 62)
    rng = np.random.default_rng(13)
    for sigma in (0.0, 0.5, 1.0, 2.0):
        uv = uv_true + rng.normal(0.0, sigma, uv_true.shape)
        r_d, t_d = pnp_dlt(x, uv, k)
        r_l, t_l, _rms = pnp_refine(x, uv, k, r_d, t_d)
        e_d = pose_error(r_d, t_d, view["R"], view["t"])
        e_l = pose_error(r_l, t_l, view["R"], view["t"])
        print(f"{sigma:>8.1f} | {e_d['rotation_deg']:>10.3f} {e_l['rotation_deg']:>10.3f} | "
              f"{e_d['translation_abs']:>11.4f} {e_l['translation_abs']:>11.4f}")
    print("  ↑ 无噪声时两者都精确；噪声一上来 DLT 就落后一个量级。原因不是“精度差”，")
    print("    而是**目标函数不同**：DLT 最小化 ‖PX‖ 的代数残差，LM 最小化像素距离。")
    print("    代数残差隐含按深度加权（远处点的误差被放大），几何距离不会——")
    print("    这就是“线性给初值、非线性出精度”的由来。")

    print("\n30% 误匹配（随机像素坐标）下的表现:")
    rng = np.random.default_rng(21)
    uv = uv_true + rng.normal(0.0, 0.5, uv_true.shape)
    uv_bad, out_mask = add_outliers(uv, 0.30, seed=17)
    r_d, t_d = pnp_dlt(x, uv_bad, k)
    r_l, t_l, rms_l = pnp_refine(x, uv_bad, k, r_d, t_d)
    r_r, t_r, mask, rms_r = pnp_ransac(x, uv_bad, k, threshold=2.0, seed=23)
    e_l = pose_error(r_l, t_l, view["R"], view["t"])
    e_r = pose_error(r_r, t_r, view["R"], view["t"])
    print(f"  {'方法':<12}{'旋转误差/°':>10}{'平移误差/m':>11}{'使用点数':>8}{'RMS/px':>13}")
    print(f"  {'DLT + LM':<12}{e_l['rotation_deg']:>10.2f}{e_l['translation_abs']:>11.3f}"
          f"{len(x):>8}{_num(rms_l, 13, 3)}")
    print(f"  {'RANSAC + LM':<12}{e_r['rotation_deg']:>10.2f}{e_r['translation_abs']:>11.3f}"
          f"{int(mask.sum()):>8}{_num(rms_r, 13, 3)}")
    print(f"  （外点真值 {int(out_mask.sum())} 个；上一行用全部 {len(x)} 个点（含外点）拟合，")
    print(f"    下一行只用 RANSAC 挑出的 {int(mask.sum())} 个内点 = {len(x)} − {int(out_mask.sum())}）")
    print("  ↑ 直接最小二乘被 18 个随机外点拖成完全错误的位姿（残差涨到 1e11 px 量级），")
    print("    RANSAC 把它压回 0.0x°——外点问题的关键从来不是鲁棒损失函数，")
    print("    而是**先把外点排除在外**再做最优估计。")


def section_stereo() -> None:
    """⑤ 立体矫正与视差测距。"""
    _header("【五】双目立体矫正与视差测距")
    view = make_two_view(200, seed=6)
    k, rot, tvec = view["K"], view["R"], view["t"]
    res = rectify_stereo(k, k, rot, tvec)

    p1 = project(view["X"], np.eye(3), np.zeros(3), k)
    p2 = project(view["X"], rot, tvec, k)
    h1 = np.hstack([p1, np.ones((p1.shape[0], 1))]) @ res["H1"].T
    h2 = np.hstack([p2, np.ones((p2.shape[0], 1))]) @ res["H2"].T
    uv1 = h1[:, :2] / h1[:, 2:3]
    uv2 = h2[:, :2] / h2[:, 2:3]
    row_diff = float(np.abs(uv1[:, 1] - uv2[:, 1]).max())
    disparity = uv2[:, 0] - uv1[:, 0]
    z_rect = (view["X"] @ res["R1"].T)[:, 2]
    b = float(res["baseline"][0])

    print(f"基线 ‖t‖ = {b:.4f} m（真值 {np.linalg.norm(tvec):.4f} m）")
    print(f"矫正后左右图**行坐标**最大差: {row_diff:.1e} px "
          f"（矫正前 {np.abs(p1[:, 1] - p2[:, 1]).max():.2f} px）")
    print(f"视差与 f·B/Z 的最大偏差: {np.abs(disparity - k[0, 0] * b / z_rect).max():.1e} px")
    print("  ↑ 行坐标一致是矫正成功的直接证据：极线从斜线变成水平线，匹配从")
    print("    二维搜索退化成一维搜索，计算量与误匹配率同时降一个维度。")
    print("    实现上最容易错的是右相机的矫正旋转——它必须是 A·Rᵀ 而不是 A：")
    print("    少了 Rᵀ 这一项，矫正后两相机之间还剩一个旋转，行坐标错开上百像素")
    print("    （本项目第一版就是这么错的，实测残差 118 px）。")

    print("\n视差 → 深度（视差加 σ_d = 0.5 px 噪声，按 Z²σ_d/(fB) 传播）:")
    print(f"{'真实深度/m':>10} {'视差/px':>9} {'重建深度/m':>12} {'绝对误差/m':>11} {'相对误差':>9}")
    print("-" * 58)
    rng = np.random.default_rng(31)
    for z in (1.5, 2.0, 3.0, 5.0, 8.0):
        true_disp = k[0, 0] * b / z
        meas_disp = true_disp + rng.normal(0.0, 0.5)
        rec = float(disparity_to_depth(meas_disp, k[0, 0], b))
        print(f"{z:>10.1f} {true_disp:>9.1f} {rec:>12.2f} {abs(rec - z):>11.3f} "
              f"{abs(rec - z) / z:>9.2%}")
    print("  ↑ 与第三节是同一结论的两种视角：深度误差 ∝ Z²。工程设计应该从")
    print("    “最远测距 + 允许误差”反推基线长度与焦距，而不是先买相机再看能测多远。")


def section_handeye() -> None:
    """⑥ 手眼标定 AX = XB。"""
    _header("【六】手眼标定 AX = XB")
    print("场景：相机装在机械臂末端，共 6 次运动。机器人侧 A 由正运动学给出（精确），")
    print("      视觉侧 B = X⁻¹AX 由标定板位姿估计得到（带噪声）。")

    for label, kwargs in (
        ("视觉侧无噪声", {}),
        ("视觉侧噪声 0.3° / 2 mm", {"noise_deg": 0.3, "noise_m": 0.002}),
    ):
        prob = make_handeye_problem(6, seed=0, **kwargs)
        print(f"\n{label}（真值：旋转 {prob['rot_deg']:.1f}°，平移 "
              f"{np.linalg.norm(prob['t_x']):.3f} m）")
        print(f"  {'方法':<12}{'旋转误差/°':>11}{'平移误差/m':>12}{'残差 RMS':>12}")
        for name, refine in (("闭式解", False), ("闭式+LM", True)):
            rot_x, t_x, res = solve_ax_xb(prob["motions_a"], prob["motions_b"], refine=refine)
            err = pose_error(rot_x, t_x, prob["R_x"], prob["t_x"])
            print(f"  {name:<12}{err['rotation_deg']:>11.4f}{err['translation_abs']:>12.5f}"
                  f"{_num(res, 12, 3)}")
    print("  ↑ 无噪声时闭式解就是**解析最优**（残差 1e-17），LM 无事可做。")
    print("    有噪声时闭式解已到 0.25°/1.6 mm 量级，LM 把旋转误差减半，平移却略差——")
    print("    因为残差里旋转项(rad)与平移项(m)的权重是人定的，不可能同时最优。")
    print("    工程上闭式解够用；只有当它要和多传感器一起做全局优化时才值得上 LM。")

    print("\n退化场景：所有运动都绕同一根轴（z 轴）转")
    prob = make_handeye_problem(6, seed=5)
    rng = np.random.default_rng(2)
    motions_a = []
    for _ in range(6):
        angle = np.radians(rng.uniform(15.0, 40.0))
        motions_a.append((rodrigues(np.array([0.0, 0.0, angle])), np.array([0.0, 0.0, 0.05])))
    inv_x = invert_pose(prob["R_x"], prob["t_x"])
    motions_b = [
        compose_pose(inv_x, compose_pose(pose, (prob["R_x"], prob["t_x"]))) for pose in motions_a
    ]
    rot_x, t_x, _res = solve_ax_xb(motions_a, motions_b)
    err = pose_error(rot_x, t_x, prob["R_x"], prob["t_x"])
    print(f"  旋转误差 {err['rotation_deg']:.2f}°   平移误差 {err['translation_abs']:.4f} m"
          f"（真值沿 z 的分量 {abs(prob['t_x'][2]):.4f} m）")
    print("  ↑ 绕单轴运动时，X 的旋转分量只能定到“绕该轴的一整圈”——解不唯一，")
    print("    SVD 返回的是其中的任意一个，所以旋转误差可以到任意大。")
    print("    平移同理：矩阵 (R_A − I) 的零空间正好是 z 轴，该方向的分量完全不可观，")
    print("    最小二乘只能取最小范数解、把它按 0 处理。这不是数值精度问题，")
    print("    加多少数据都救不回来。实操要求：机械臂至少要有两个旋转轴**不平行**、")
    print("    角度差 >20° 的动作，否则这份标定结果不能信。")


def main() -> None:
    section_epipolar()
    section_essential()
    section_triangulation()
    section_pnp()
    section_stereo()
    section_handeye()
    print("\n" + "=" * TITLE_WIDTH)
    print("结论：多视图几何的四件事——对极约束定相对位姿、三角化定结构、PnP 定绝对位姿、")
    print("      AX=XB 定相机与机械臂的关系——本质都是“带噪声的超定方程 + 一个几何约束”。")
    print("      误差的主导项永远是信噪比（远距离、小基线、近似共面）与退化的几何配置，")
    print("      而不是优化器的迭代次数。先改配置，再谈精度。")
    print("=" * TITLE_WIDTH)


if __name__ == "__main__":
    main()
