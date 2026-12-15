"""项目七·演示：光束法平差（BA）与增量式 SfM。

直接运行：``python projects/sfm/demo.py``

这个演示要回答的问题是：**多视图重建里，"各算各的"差多少，联合优化补回多少。**

本仓库前面的 ``pose_estimate`` 已经能从两视图求相对位姿、三角化、PnP。
但把 m 台相机串成一条增量流水线后，每一步的估计都依赖上一步的粗糙结果：
初始像对只用了 5 个点求本质矩阵，PnP 只认"当时已经三角化"的点，
三角化的深度又依赖当时那两台相机的位姿。BA 把全部相机与全部三维点放进
同一个最小二乘问题一起解，才把这些误差同时压下去。

五节内容：

1. BA 的收敛 —— 从"位姿错 2°、点错 0.1"出发，看目标值与误差如何按轮数下降
2. 增量式 SfM：加 BA vs 不加 BA —— 同一批 0.5 px 噪声观测的对照
3. 噪声与相机数扫描 —— 误差随像素噪声的斜率、随视角数的收益
4. 缺失观测 —— 丢 20%~50% 的观测还能不能重建；只看到 2 条轨迹的相机会怎样
5. 稳健损失 —— 10% 观测错 40 px 时，普通最小二乘 vs Huber vs 剔除

坐标与符号约定同 :mod:`algobox.vision.geometry`：``X_c = R X_w + t``。
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认非 UTF-8，中文输出会抛 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision.geometry import rodrigues
from algobox.vision.sfm import align_similarity, bundle_adjust, incremental_sfm
from projects.sfm.scene import (
    add_outlier_observations,
    drop_observations,
    evaluate_reconstruction,
    make_orbit_scene,
    rotation_angle_deg,
)

TITLE_WIDTH = 80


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


def _observations(uvs: np.ndarray, keep: np.ndarray | None = None):
    """把观测矩阵 (m, n, 2) 展开成 BA 需要的 (cam_idx, pt_idx, uv) 列表。"""
    obs = np.isfinite(uvs).all(axis=2)
    if keep is not None:
        obs &= keep
    cam_idx, pt_idx = np.nonzero(obs)
    return cam_idx.astype(np.intp), pt_idx.astype(np.intp), uvs[cam_idx, pt_idx]


def _aligned_point_rms(est: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """相似对齐后的点 RMS（真值单位）与对齐尺度。"""
    rot_a, t_a, scale = align_similarity(est, gt)
    aligned = scale * est @ rot_a.T + t_a
    err = np.linalg.norm(aligned - gt, axis=1)
    return float(np.sqrt(np.mean(err * err))), float(scale)


# --------------------------------------------------------------------------- #
# 1. BA 收敛过程
# --------------------------------------------------------------------------- #
def section_ba_convergence() -> None:
    _header("1. 光束法平差：从扰动初值出发，看目标值与位姿/结构误差的下降")

    sc = make_orbit_scene(n_points=80, n_cameras=4, noise=0.0, seed=1)
    uv, k = sc["uvs"], sc["K"]
    m, n, _ = uv.shape
    cam_idx, pt_idx, uv_obs = _observations(uv)

    # 初值：位姿各错约 2°（0.03 rad）、平移错 0.1、点错 0.1；0 号相机固定在真值
    rng = np.random.default_rng(0)
    rots_p = np.array([rodrigues(rng.normal(0.0, 0.03, 3)) @ sc["R"][c] for c in range(m)])
    tvecs_p = sc["T"] + rng.normal(0.0, 0.1, (m, 3))
    pts_p = sc["X"] + rng.normal(0.0, 0.1, sc["X"].shape)
    rots_p[0], tvecs_p[0] = sc["R"][0], sc["T"][0]

    print(f"观测数 {uv_obs.shape[0]}（{m} 台相机 × {n} 个点），无噪声；固定 0 号相机，其余 3 台 + 80 点共 258 个未知量\n")
    print(f"{'轮数':>6} | {'目标值 cost':>14} | {'RMS(px)':>12} | {'旋转误差 max(°)':>16} | {'对齐后点 RMS':>14}")
    print("-" * 76)
    for budget in (0, 1, 2, 3, 5, 10, 20, 50):
        res = bundle_adjust(rots_p, tvecs_p, pts_p, cam_idx, pt_idx, uv_obs, k, iters=budget)
        rot_err = max(rotation_angle_deg(res.rots[c], sc["R"][c]) for c in range(m))
        pt_rms, _scale = _aligned_point_rms(res.points3d, sc["X"])
        rms_text = _num(res.rms, 12, 3)
        print(
            f"{budget:>6} | {_num(res.final_cost, 14, 4)} | {rms_text} | "
            f"{_num(rot_err, 16, 3)} | {_num(pt_rms, 14, 4)}"
        )

    res = bundle_adjust(rots_p, tvecs_p, pts_p, cam_idx, pt_idx, uv_obs, k, iters=50)
    print(f"\n默认 50 轮：实际迭代 {res.iterations} 轮后收敛={res.converged}，最终 cost = {res.final_cost:.3e}")
    print("\n读法：")
    print("  · Gauss–Newton/LM 在解附近是二次收敛：每接受一步，误差的有效位数大约翻倍，")
    print("    cost 从 1e5 掉到 1e-21 只用了 ~10 步（前面几轮还在把远处的点拉回来）")
    print("  · 10 轮以后 cost 停在 1e-21 附近，是浮点舍入（残差 ~1e-11 px），再迭代没有含义")
    print("  · 位姿旋转误差直接对真值比较；点坐标要先做相似对齐——单目 BA 只固定了 1 台相机，")
    print("    整体尺度仍是不可观的平坦方向（cost 到 0 时点云可以差一个全局尺度因子）")


# --------------------------------------------------------------------------- #
# 2. 增量式 SfM：加 BA vs 不加 BA
# --------------------------------------------------------------------------- #
def section_sfm_with_without_ba() -> None:
    _header("2. 增量式 SfM：同一批 0.5 px 噪声观测，加 BA vs 不加 BA")

    seeds = (0, 1, 2, 3, 4)
    print("6 台相机环绕 200 个点（0.5 px 高斯噪声），初始像对自动选择；5 个随机种子取平均\n")
    print(
        f"{'方案':<10} | {'注册':>4} | {'BA':>3} | {'重投影 RMS(px)':>14} | "
        f"{'旋转误差 mean/max(°)':>20} | {'点 RMS':>9} | {'单次耗时(s)':>10}"
    )
    print("-" * 86)
    rows = {}
    for label, ba_iters in (("不加 BA", 0), ("加 BA", 30)):
        evs, times, ba_runs = [], [], []
        for seed in seeds:
            sc = make_orbit_scene(n_points=200, n_cameras=6, noise=0.5, seed=seed)
            t0 = time.perf_counter()
            res = incremental_sfm(sc["uvs"], sc["K"], ba_iters=ba_iters, seed=0)
            times.append(time.perf_counter() - t0)
            ba_runs.append(res.ba_runs)
            evs.append(evaluate_reconstruction(res, sc))
        rows[label] = (evs, times, ba_runs)
        rot_text = f"{np.mean([e['rot_mean_deg'] for e in evs]):.3f} / {np.mean([e['rot_max_deg'] for e in evs]):.3f}"
        print(
            f"{label:<10} | {int(np.mean([e['n_registered'] for e in evs])):>2}/6 | "
            f"{int(np.mean(ba_runs)):>3} | {np.mean([e['reproj_rms'] for e in evs]):>14.4f} | "
            f"{rot_text:>20} | {np.mean([e['point_rms'] for e in evs]):>9.5f} | "
            f"{np.mean(times):>10.2f}"
        )

    ev0, _t, _b = rows["不加 BA"]
    ev1, _t, _b = rows["加 BA"]
    worse = sum(1 for a, b in zip(ev0, ev1) if b["rot_mean_deg"] > a["rot_mean_deg"])
    print(f"\n初始像对 / 注册示例（seed=0）：{ev0[0]['n_registered']}/6 台注册，"
          f"对齐尺度 {ev0[0]['scale']:.4f}（单目尺度由初始像对基线归一化，不是 1）")
    print("\n读法：")
    print("  · 不加 BA 时重投影 RMS 0.74 px，高于噪声水平（0.5 px 单坐标 → 二维残差 ~0.7 px，")
    print("    再扣掉拟合自由度才该降到 0.6 附近）；位姿与点各自只用了局部信息")
    print("  · 加 BA 后 RMS 回到 0.61 px（≈噪声本身），旋转误差 mean 0.21°→0.13°（max 0.35°→0.21°），")
    print("    点 RMS 0.0149→0.0108（降约 28%）——联合优化把一个点的所有观测、一台相机的所有点放在一起算")
    print(f"  · 注意单次抽样涨落：5 个种子里有 {worse} 个加 BA 后旋转误差反而略高（初始像对恰好很准时，")
    print("    全局重分配的收益会被噪声淹没）；点误差与重投影 RMS 则 5/5 一致改善")
    print("  · ba_runs = 初始像对 1 次 + 其余 4 台相机每台经 P3P+LM 接入后 1 次 BA（共 5 次）")


# --------------------------------------------------------------------------- #
# 3. 噪声与相机数扫描
# --------------------------------------------------------------------------- #
def section_noise_and_cameras() -> None:
    _header("3. 噪声与相机数扫描（增量式 SfM + BA）")

    print("① 像素噪声扫描（5 台相机 × 150 点）")
    print(f"{'噪声 σ(px)':>10} | {'旋转误差 mean(°)':>16} | {'点 RMS':>10} | {'重投影 RMS(px)':>14} | {'注册':>5}")
    print("-" * 68)
    for noise in (0.0, 0.25, 0.5, 1.0, 2.0):
        sc = make_orbit_scene(n_points=150, n_cameras=5, noise=noise, seed=0)
        res = incremental_sfm(sc["uvs"], sc["K"], seed=0)
        ev = evaluate_reconstruction(res, sc)
        print(
            f"{noise:>10.2f} | {ev['rot_mean_deg']:>16.4f} | {ev['point_rms']:>10.5f} | "
            f"{ev['reproj_rms']:>14.4f} | {ev['n_registered']:>3}/5"
        )
    print("读法：误差与噪声基本成正比（0.5→1.0 px：旋转 0.087°→0.178°，点 0.0107→0.0216）；")
    print("      无噪声拍到机器精度，说明 5 点法/三角化/PnP/BA 的符号与公式都对。\n")

    print("② 相机数扫描（0.5 px 噪声，每个相机数取 5 个随机种子平均）")
    print(f"{'相机数':>6} | {'成功运行':>8} | {'旋转误差 mean(°)':>16} | {'点 RMS':>10} | {'重投影 RMS(px)':>14}")
    print("-" * 68)
    for n_cams in (2, 3, 5, 8):
        rot_list, pt_list, rms_list = [], [], []
        for seed in (0, 1, 2, 3, 4):
            sc = make_orbit_scene(n_points=150, n_cameras=n_cams, noise=0.5, seed=seed)
            res = incremental_sfm(sc["uvs"], sc["K"], seed=0)
            ev = evaluate_reconstruction(res, sc)
            if ev["n_registered"] == n_cams:
                rot_list.append(ev["rot_mean_deg"])
                pt_list.append(ev["point_rms"])
                rms_list.append(ev["reproj_rms"])
        print(
            f"{n_cams:>6} | {len(rot_list):>4}/5 | {np.mean(rot_list):>16.4f} | "
            f"{np.mean(pt_list):>10.5f} | {np.mean(rms_list):>14.4f}"
        )
    print("读法：2 台→8 台：旋转误差 mean 0.20°→0.12°、点 RMS 0.0126→0.0099；单次抽样有涨落，")
    print("      平均趋势明确向下——更多视角让同一个点有更多观测平均，BA 也把更多相机绑在一起。")
    print("      注意重投影 RMS 反着从 0.35 升到 0.63 px：2 台相机时 300 条观测要拟合 456 个未知量，")
    print("      是欠定过拟合（残差被压小，但位姿/点误差更大）；视角越多，残差越接近真实噪声 ~0.7 px。")


# --------------------------------------------------------------------------- #
# 4. 缺失观测
# --------------------------------------------------------------------------- #
def section_missing_observations() -> None:
    _header("4. 缺失观测：随机丢掉 20%~50% 的观测，还能重建多少")

    sc = make_orbit_scene(n_points=150, n_cameras=6, noise=0.5, seed=3)
    m, n, _ = sc["uvs"].shape
    print(f"6 台相机 × {n} 条轨迹；drop_observations 随机置 nan，但保证每条轨迹至少 2 个视角\n")
    print(
        f"{'丢弃比例':>8} | {'保留观测占比':>12} | {'已三角化点':>10} | {'注册':>5} | "
        f"{'旋转误差 mean(°)':>16} | {'点 RMS':>9} | {'重投影 RMS(px)':>14}"
    )
    print("-" * 88)
    for ratio in (0.0, 0.2, 0.35, 0.5):
        uvs = sc["uvs"] if ratio == 0.0 else drop_observations(sc["uvs"], ratio=ratio, seed=1)
        res = incremental_sfm(uvs, sc["K"], seed=0)
        ev = evaluate_reconstruction(res, sc)
        kept = np.isfinite(uvs).all(axis=2).sum() / float(m * n)
        print(
            f"{ratio:>8.2f} | {kept:>12.3f} | {ev['n_points']:>7}/{n:<3} | {ev['n_registered']:>3}/{m} | "
            f"{ev['rot_mean_deg']:>16.4f} | {ev['point_rms']:>9.5f} | {ev['reproj_rms']:>14.4f}"
        )

    # 尝试注册一台"只看到 2 条轨迹"的相机：点数不够 PnP（min_pnp_points=8），应保持未注册
    uvs_extra = np.concatenate([sc["uvs"], np.full((1, n, 2), np.nan)], axis=0)
    uvs_extra[m, :2] = sc["uvs"][0, :2]
    res_extra = incremental_sfm(uvs_extra, sc["K"], seed=0)
    print(f"\n额外加 1 台只看到 2 条轨迹的相机：注册 {int(res_extra.registered.sum())}/{m + 1}，"
          f"其余 {m} 台不受影响（registered = {res_extra.registered.astype(int).tolist()}）")
    print("\n读法：")
    print("  · 观测从 100% 丢到 52% 时仍能注册全部 6 台相机；但可用约束变少，")
    print("    旋转误差 0.05°→0.14°、点 RMS 0.0086→0.0277——数据量换精度")
    print("  · 可见点数不足 min_pnp_points（默认 8）的相机不会硬注册，标记在 registered 掩码里，")
    print("    防止用 2~3 个点解出的位姿污染 BA")


# --------------------------------------------------------------------------- #
# 5. 稳健损失：外点观测
# --------------------------------------------------------------------------- #
def section_robust_loss() -> None:
    _header("5. BA 的稳健损失：10% 的观测被平移 40 px 时，最小二乘 vs Huber")

    sc = make_orbit_scene(n_points=120, n_cameras=4, noise=0.5, seed=5)
    clean = sc["uvs"]
    uvs_bad = add_outlier_observations(clean, ratio=0.1, magnitude=40.0, seed=1)
    cam_idx, pt_idx, uv_obs = _observations(uvs_bad)
    is_outlier = np.abs(uvs_bad[cam_idx, pt_idx] - clean[cam_idx, pt_idx]).sum(axis=1) > 1e-6
    m = clean.shape[0]
    print(f"4 台相机 × 120 点，0.5 px 噪声叠加 {int(is_outlier.sum())} 条粗差观测（{is_outlier.mean() * 100:.1f}%，每条错 40 px）\n")
    print(
        f"{'方案':<24} | {'迭代':>4} | {'重投影 RMS(px)':>14} | {'旋转误差 max(°)':>16} | "
        f"{'对齐后点 RMS':>12} | {'对齐尺度':>8}"
    )
    print("-" * 92)

    cases = [
        ("线性（普通最小二乘）", dict(loss="linear"), False),
        ("Huber，δ = 2 px", dict(loss="huber", f_scale=2.0), False),
        ("Huber，δ = 4 px", dict(loss="huber", f_scale=4.0), False),
        ("已知外点→剔除后线性", dict(loss="linear"), True),
    ]
    for label, kwargs, drop_outliers in cases:
        if drop_outliers:
            keep = ~is_outlier
            res = bundle_adjust(
                sc["R"], sc["T"], sc["X"],
                cam_idx[keep], pt_idx[keep], uv_obs[keep], sc["K"], iters=60, **kwargs,
            )
        else:
            res = bundle_adjust(
                sc["R"], sc["T"], sc["X"], cam_idx, pt_idx, uv_obs, sc["K"], iters=60, **kwargs,
            )
        rot_a, t_a, scale = align_similarity(res.points3d, sc["X"])
        aligned = scale * res.points3d @ rot_a.T + t_a
        pt_rms = float(np.sqrt(np.mean(np.sum((aligned - sc["X"]) ** 2, axis=1))))
        rot_max = max(rotation_angle_deg(res.rots[c] @ rot_a.T, sc["R"][c]) for c in range(m))
        print(
            f"{label:<24} | {res.iterations:>4} | {res.rms:>14.3f} | {rot_max:>16.3f} | "
            f"{pt_rms:>12.4f} | {scale:>8.3f}"
        )

    print("\n读法：")
    print("  · 线性最小二乘把 40 px 的粗差当平方项往里拉：位姿被拽偏几度、点云整体缩水/膨胀")
    print("    （对齐尺度明显偏离 1），重投影 RMS 也被少数大残差主导")
    print("  · Huber 把超过 δ 的残差从平方降成线性（IRLS 权重 δ/‖r‖），旋转误差从 3.4° 压到 1.2°，")
    print("    点 RMS 降一半；δ 按二维残差模长取 2 px 比 4 px 更贴合“内点噪声 0.5 px”的尺度")
    print("  · 它也把对齐尺度拉回 0.99——线性解的点云整体缩了 18%")
    print("  · 真正干净的做法还是先把外点剔掉（最后一行的上限 0.32° / 0.012），Huber 用于外点")
    print("    无法事先识别的场合；IRLS 每轮按当前残差重算权重，线性解 20 轮收敛，Huber 跑满 60 轮")


def main() -> None:
    print("项目七：光束法平差（BA）与增量式 SfM —— 多视图位姿与结构的联合优化")
    section_ba_convergence()
    section_sfm_with_without_ba()
    section_noise_and_cameras()
    section_missing_observations()
    section_robust_loss()
    print("\n" + "=" * TITLE_WIDTH)
    print("结论：增量式 SfM 给的是“能用”的初值，BA 把 5 点法/PnP/三角化各自留下的误差")
    print("      用全部观测一起摊平；但 BA 是鲁棒于噪声，不鲁棒于粗差——外点多的场合")
    print("      必须先过 RANSAC/阈值筛选或 Robust 核。")
    print("=" * TITLE_WIDTH)


if __name__ == "__main__":
    main()
