"""项目六·演示：最小配置求解器（5 点法本质矩阵 / P3P 透视位姿）。

直接运行：``python projects/minimal_solver/demo.py``

这个演示要回答的问题只有一个：**为什么要把 8 点、6 点换成 5 点、3 点。**

答案不是"精度更高"——线性方法在内点上重拟合之后精度其实差不多。答案在
**采样成本**：RANSAC 需要抽到一组"全内点"样本的概率是 ``wᵏ``，``k`` 每减
1，成本就乘一个 ``1/w``。外点率 30% 时：

* 8 点法 ``w⁸ = 5.8e-5`` → 需要 1.2e5 次采样（还要再乘 8 点法的 SVD 开销）
* 5 点法 ``w⁵ = 2.4e-3``  → 2.9e3 次
* 6 点 DLT ``w⁶ = 7.3e-4`` → 9.5e3 次
* 3 点 P3P ``w³ = 0.343`` → 19 次

九节内容：

1. 5 点法 —— 单次求解的精度（无噪声要打到机器精度，否则说明消元写错了）
2. 采样成本 —— 解析公式与实际耗时/成功率的对照
3. P3P 的四解歧义 —— 三点定不了位姿，第四点才定得下来
4. P3P vs 6 点 DLT —— 外点率扫描，找出两者的交叉点
5. 5 点法在低内点率两视图恢复里的收益
6. EPnP —— 4 点起、O(n) 的 PnP：用全部点平均噪声，而不是继续压采样点数
7. 广义相机 gP3P —— 射线原点可以不同（多相机 rig），3 点解位姿与 RANSAC
8. 已知旋转轴的 2 点 PnP —— 有重力/旋转轴先验时位姿只剩 4 自由度，2 点即最小配置
9. 广义相机 6 点相对位姿 —— 两台 rig 各 6 条对应射线，15 个六次式 → 64 维商环

第 3 节最值得看：它展示了"最小配置"的另一面代价——解不唯一。最小配置
求解器从来不是单独用的，它必须配一个 RANSAC，这是方法本身的性质，不是
工程上的偷懒。第 6 节是反向补充：当内点已经足够多时，更好的做法不是
继续压低采样点数，而是换一个能吃下全部点的线性求解器（EPnP）。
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

from algobox.vision.geometry import (
    essential_from_fundamental,
    fundamental_8point,
    pnp_ransac,
    ransac_fundamental,
    recover_pose,
    rodrigues,
    sampson_distance,
)
from algobox.vision.minimal_solvers import (
    bearings_from_pixels,
    epnp,
    essential_5point,
    gen_relpose_6pt,
    gp3p,
    gpnp_ransac,
    normalize_observations,
    p3p,
    pnp_known_axis,
    pnp_known_axis_ransac,
    ransac_essential_5point,
)
from projects.pose_estimate.scene import (
    add_outliers,
    camera_matrix,
    direction_angle_deg,
    make_two_view,
    project,
    rotation_angle_deg,
    scene_points,
)

TITLE_WIDTH = 78


def _num(value: float, width: int = 11, digits: int = 4) -> str:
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


def _ransac_iters(inlier_ratio: float, sample_size: int, confidence: float = 0.999) -> int:
    """解析采样次数 ``N = log(1−p) / log(1−wᵏ)``，超上限返回 ``inf``。

    和 ``geometry._adaptive_iters`` 是同一个公式，这里单独写一份是为了能让
    ``max_iters`` 不封顶——本节要展示的正是"封顶之后就跑不通"。
    """
    w = float(inlier_ratio)
    if w >= 1.0:
        return 1
    if w <= 0.0:
        return float("inf")
    denom = np.log1p(-(w ** sample_size))
    if denom >= 0.0:
        return float("inf")
    return int(np.ceil(np.log(1.0 - confidence) / denom))


def section_five_point() -> None:
    """① 5 点法单次求解：无噪声要打到机器精度。"""
    _header("【一】5 点法：从 5 组对应点直接解本质矩阵 E")

    view = make_two_view(60, seed=2)
    k = view["K"]
    r_gt, t_gt = view["R"], view["t"]
    a, b = view["uv1"][:5], view["uv2"][:5]

    print("为什么不能先做 Hartley 归一化（8 点法能做，5 点法不能）:")
    print("  F 没有流形约束，T₂ᵀ F T₁ 仍是一个合法的基础矩阵；")
    print("  但 E 必须满足'两个相等奇异值 + 一个零'，而 T 是带平移的非相似变换，")
    print("  T₂⁻ᵀ E T₁⁻¹ 一般**不在** E 的流形上——归一化后真值就不在解集里了。")
    print("  归一化相机坐标本身量级就是 1，条件数够用，不需要也不允许再做一步。")

    solutions = essential_5point(a, b, k, k)
    print(f"\n5 组对应点 → {len(solutions)} 个候选 E（三次方程组最多 10 个根，其余是复根）")

    # 真值 E = [t]× R（右相机相对左相机）
    t_norm = t_gt / np.linalg.norm(t_gt)
    e_gt = np.array(
        [
            [0.0, -t_norm[2], t_norm[1]],
            [t_norm[2], 0.0, -t_norm[0]],
            [-t_norm[1], t_norm[0], 0.0],
        ]
    ) @ r_gt
    e_gt = e_gt / np.linalg.norm(e_gt)

    print(f"\n{'候选':>4} {'‖E−E_gt‖':>12} {'sampson 均值/px':>16} {'旋转误差/°':>12}")
    rows = []
    p1n = normalize_observations(view["uv1"], k)
    p2n = normalize_observations(view["uv2"], k)
    for idx, emat in enumerate(solutions):
        err = min(np.linalg.norm(emat - e_gt), np.linalg.norm(emat + e_gt))
        d = sampson_distance(emat, p1n, p2n)
        try:
            rot_err = rotation_angle_deg(r_gt, recover_pose(emat, view["uv1"], view["uv2"], k, k)[0])
        except RuntimeError:
            rot_err = float("nan")
        rows.append((err, idx))
        print(f"{idx:>4} {_num(err, 12)} {_num(float(np.mean(d)) * k[0, 0], 16)} {_num(rot_err, 12)}")
    print(f"\n最小的 ‖E−E_gt‖ = {min(r[0] for r in rows):.2e}")
    print("  ↑ 无噪声时应该到 1e-10 量级。如果只到 1e-2，说明多项式消元或")
    print("    action matrix 的构造有错——这个量级差是判断 5 点法写没写对的唯一硬指标，")
    print("    因为它在有噪声时的表现和'差不多对'的实现几乎一样。")
    print("  注意只有一个是真解，其余 5 个同样精确满足这 5 组对应点。")

    # 8 点法对照：秩 2 约束是事后投影的，E 还要再投影回流形
    f8 = fundamental_8point(view["uv1"], view["uv2"])
    e8 = essential_from_fundamental(f8, k, k)
    e8 = e8 / np.linalg.norm(e8)
    err8 = min(np.linalg.norm(e8 - e_gt), np.linalg.norm(e8 + e_gt))
    print(f"\n8 点法（60 点、无噪声）对照: ‖E−E_gt‖ = {err8:.2e}")
    print("  两者都是机器精度——**精度不是换 5 点法的理由**，成本才是。下一节展开。")


def section_sampling_cost() -> None:
    """② 采样成本：解析公式 vs 实测耗时。"""
    _header("【二】采样成本：k 每减 1，成本乘一个 1/w")

    print("达到 99.9% 置信度所需的 RANSAC 采样次数 N = log(0.001) / log(1−wᵏ):")
    print(f"\n{'内点率 w':>8} | {'8 点法':>12} {'6 点 DLT':>12} {'5 点法':>12} {'3 点 P3P':>12}")
    print("-" * 66)
    for w in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        cells = []
        for size in (8, 6, 5, 3):
            n = _ransac_iters(w, size)
            cells.append("∞" if not np.isfinite(n) else f"{n:,}")
        print(f"{w:>8.1f} | {cells[0]:>12} {cells[1]:>12} {cells[2]:>12} {cells[3]:>12}")

    n8 = _ransac_iters(0.7, 8)
    n5 = _ransac_iters(0.7, 5)
    n3 = _ransac_iters(0.7, 3)
    print(f"\n外点率 30%（w=0.7）时: 8 点法 {n8:,} 次、5 点法 {n5:,} 次、P3P {n3} 次。")
    print("注意 N 只是**采样次数**，每次还要做一次求解（SVD 或多项式消元），")
    print("所以真实耗时比还要再乘上单次求解的代价——5 点法单次比 8 点法慢几倍，")
    print("这个差距会吃掉一部分收益。下面给实测的单项耗时。")

    # 单次求解耗时
    view = make_two_view(60, seed=4)
    k = view["K"]
    pts3d = view["X"]
    bearings = bearings_from_pixels(view["uv1"], k)

    n_rep = 100
    t0 = time.perf_counter()
    for _ in range(n_rep):
        essential_5point(view["uv1"][:5], view["uv2"][:5], k, k)
    t_5pt = (time.perf_counter() - t0) / n_rep * 1000.0

    t0 = time.perf_counter()
    for _ in range(n_rep * 10):
        fundamental_8point(view["uv1"][:8], view["uv2"][:8])
    t_8pt = (time.perf_counter() - t0) / (n_rep * 10) * 1000.0

    t0 = time.perf_counter()
    for _ in range(n_rep * 4):
        p3p(pts3d[:3], bearings[:3])
    t_p3p = (time.perf_counter() - t0) / (n_rep * 4) * 1000.0

    print(f"\n单次求解耗时（本机实测，含所有候选解）:")
    print(f"  8 点法    {t_8pt:7.3f} ms   （一次 8×9 SVD + 秩 2 投影）")
    print(f"  5 点法    {t_5pt:7.3f} ms   （4 维零空间 + 10×20 消元 + 10 阶特征值）")
    print(f"  P3P       {t_p3p:7.3f} ms   （四次多项式求根 × 最多 4 个候选）")
    print(f"  5 点法 / 8 点法 = {t_5pt / t_8pt:.1f}×   P3P / 8 点法 = {t_p3p / t_8pt:.1f}×")
    print("  ↑ 这解释了为什么高内点率下 5 点法**未必更快**：迭代次数已经只剩十几次，")
    print("    单次贵几倍的代价就可能压过采样收益。第 4、5 节会看到交叉点在哪。")


def section_p3p_ambiguity() -> None:
    """③ P3P 的四解：三点定不了位姿。"""
    _header("【三】P3P：3 个点给出 4 组位姿，第 4 个点才能定解")

    rng = np.random.default_rng(46)
    pts = np.column_stack(
        [rng.uniform(-0.35, 0.35, 4), rng.uniform(-0.3, 0.3, 4), rng.uniform(1.0, 1.6, 4)]
    )
    r_gt = rodrigues(rng.normal(0, 0.3, 3))
    t_gt = rng.normal(0, 0.3, 3)
    k = camera_matrix()

    xc = pts @ r_gt.T + t_gt
    uv = project(pts, r_gt, t_gt, k)
    bearings = bearings_from_pixels(uv[:3], k)

    solutions = p3p(pts[:3], bearings)
    print(f"3 个点 → {len(solutions)} 组位姿候选（理论上最多 4 组）")
    print("  这 4 组解都**精确满足**三个点的射线约束，用前三个点无法区分：")
    print("  几何上对应三角形绕'视线方向'的几种等价摆法。\n")

    print(f"{'候选':>4} {'旋转误差/°':>12} {'平移误差':>12} {'第 4 点重投影/px':>18}")
    best_idx = None
    best_err = np.inf
    for idx, (rot, tvec) in enumerate(solutions):
        pred = project(pts[3:4], rot, tvec, k)[0]
        reproj = float(np.linalg.norm(pred - uv[3]))
        rot_err = rotation_angle_deg(r_gt, rot)
        print(f"{idx:>4} {_num(rot_err, 12)} {_num(np.linalg.norm(tvec - t_gt), 12)} {_num(reproj, 18)}")
        if reproj < best_err:
            best_err, best_idx = reproj, idx

    print(f"\n第 4 个点一投，只剩候选 {best_idx}（重投影 {best_err:.1e} px），其余差 1e1~1e2 px。")
    print("  ↑ 这就是最小配置求解器**必须**配 RANSAC 的原因：")
    print("    它不返回唯一解，只返回一个解集；判别只能靠'更多点'或'另一份数据'。")
    print("    P3P 论文里把这叫 ambiguous case；有先验时（重力 / 旋转轴）可以解析消歧，见第 8 节。")


def section_p3p_vs_dlt() -> None:
    """④ P3P vs 6 点 DLT：外点率扫描。"""
    _header("【四】P3P vs 6 点 DLT：外点率扫描（200 个点，内含真值）")

    k = camera_matrix()
    r_gt = rodrigues(np.array([0.12, -0.08, 0.15]))
    t_gt = np.array([0.1, 0.05, 0.4])
    pts = scene_points(200, seed=1)
    uv = project(pts, r_gt, t_gt, k)

    print(f"{'外点率':>7} | {'6 点 DLT':>22} | {'3 点 P3P':>22}")
    print(f"{'':>7} | {'旋转/°':>8} {'内点':>5} {'耗时':>7} | {'旋转/°':>8} {'内点':>5} {'耗时':>7}")
    print("-" * 66)
    for ratio in (0.2, 0.4, 0.5, 0.6, 0.7, 0.8):
        uv_bad, _outliers = add_outliers(uv, ratio, seed=5)
        cells = []
        for solver in ("dlt", "p3p"):
            t0 = time.perf_counter()
            rot, tvec, mask, _rms = pnp_ransac(
                pts, uv_bad, k, threshold=2.0, seed=7, solver=solver, max_iters=3000
            )
            dt = (time.perf_counter() - t0) * 1000.0
            cells.append((rotation_angle_deg(r_gt, rot), int(mask.sum()), dt))
        (r1, c1, d1), (r2, c2, d2) = cells
        print(
            f"{ratio * 100:>6.0f}% | {r1:>8.3f} {c1:>5} {d1:>6.0f}ms "
            f"| {r2:>8.3f} {c2:>5} {d2:>6.0f}ms"
        )

    print("\n读法：")
    print("  · 外点 ≤ 30%：两者都对，DLT 略快（6 点线性解只需一次 SVD）")
    print("  · 外点 50~60%：DLT 的耗时开始爆炸，P3P 反超")
    print("  · 外点 ≥ 70%：DLT 在 3000 次采样内根本抽不到全内点样本 → 解都解不出来")
    print("    （旋转误差 160°、内点 0），P3P 仍然稳定收敛")
    print("  ↑ 所以'哪个更好'没有统一答案，取决于内点率。工程上用哪个，")
    print("    先估一下内点率再决定——这个结论本身就是这个演示最有价值的部分。")


def section_five_point_ransac() -> None:
    """⑤ 5 点法在低内点率两视图恢复里的收益。"""
    _header("【五】两视图恢复：8 点法 RANSAC vs 5 点法 RANSAC（160 点）")

    view = make_two_view(160, seed=3)
    k = view["K"]
    r_gt, t_gt = view["R"], view["t"]
    a = view["uv1"]

    print(f"{'外点率':>7} | {'8 点法':>30} | {'5 点法':>30}")
    print(f"{'':>7} | {'旋转/°':>8} {'方向/°':>8} {'内点':>5} {'耗时':>7} | "
          f"{'旋转/°':>8} {'方向/°':>8} {'内点':>5} {'耗时':>7}")
    print("-" * 78)
    for ratio in (0.2, 0.4, 0.5, 0.6, 0.7):
        b, _out = add_outliers(view["uv2"], ratio, seed=11)

        t0 = time.perf_counter()
        f8, mask8 = ransac_fundamental(a, b, threshold=2.0, seed=5)
        d8 = (time.perf_counter() - t0) * 1000.0
        e8 = essential_from_fundamental(f8, k, k)
        r8, t8, _, _ = recover_pose(e8, a, b, k, k)

        t0 = time.perf_counter()
        e5, mask5, _rms = ransac_essential_5point(a, b, k, k, threshold=2.0, seed=5)
        d5 = (time.perf_counter() - t0) * 1000.0
        r5, t5, _, _ = recover_pose(e5, a, b, k, k)

        print(
            f"{ratio * 100:>6.0f}% | {rotation_angle_deg(r_gt, r8):>8.2f} "
            f"{direction_angle_deg(t_gt, t8):>8.2f} {int(mask8.sum()):>5} {d8:>6.0f}ms | "
            f"{rotation_angle_deg(r_gt, r5):>8.2f} {direction_angle_deg(t_gt, t5):>8.2f} "
            f"{int(mask5.sum()):>5} {d5:>6.0f}ms"
        )

    print("\n读法：")
    print("  · 外点 ≤ 20%：8 点法更快，精度相当（内点集上都要再用 8 点法重拟合）")
    print("  · 外点 50~60%：5 点法开始占优；60% 时两者接近，70% 时 8 点法直接崩")
    print("  · 外点 70%：8 点法要么超时要么给出错解（113°），5 点法还能收敛到 1° 以内")
    print("  · 平移方向误差普遍比旋转误差大 2~4 倍——本质矩阵的平移本来只有方向")
    print("    可观、尺度不可观，噪声全堆在方向上，这是方法的内在限制，不是实现问题")



def section_epnp() -> None:
    """⑥ EPnP：4 个虚拟控制点 + O(n) 线性系统——用全部点把噪声平均掉。"""
    _header("【六】EPnP：4 点起、O(n) 的 PnP——采样少一点，精度靠全点平均")

    k = camera_matrix()
    r_gt = rodrigues(np.array([0.12, -0.08, 0.15]))
    t_gt = np.array([0.1, 0.05, 0.4])

    pts_all = scene_points(50, seed=1)
    print("① 无噪声：4 点最小配置与多点解都必须到机器精度")
    print(f"{'点数':>5} {'候选':>5} {'旋转误差/°':>13} {'平移误差':>13} {'重投影/px':>13}")
    for n in (4, 5, 6, 50):
        pts = pts_all[:n]
        uv = project(pts, r_gt, t_gt, k)
        sols = epnp(pts, uv, k)
        rot, tvec = sols[0]
        reproj = float(np.sqrt(np.mean(np.sum((project(pts, rot, tvec, k) - uv) ** 2, axis=1))))
        print(
            f"{n:>5} {len(sols):>5} {_num(rotation_angle_deg(r_gt, rot), 13)} "
            f"{_num(float(np.linalg.norm(tvec - t_gt)), 13)} {_num(reproj, 13)}"
        )
    print("  ↑ n=4 时 M 是 8×12，零空间 4 维，所以理论上仍可能多解（4 点 P4P 有至多 5 解）；")
    print("    n≥6 时零空间被压到 1 维，解唯一。本实现先对 10 个二次单项式线性化求近似初值，")
    print("    再对 6 个距离约束做 4 维阻尼 Gauss–Newton 精化。")

    print("\n② 1 px 像素噪声：n 越大，O(n) 线性系统把噪声平均得越干净（12 组种子中位数）")
    clouds: list[tuple[np.ndarray, np.ndarray]] = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        pts = np.column_stack(
            [
                rng.uniform(-1.5, 1.5, 200),
                rng.uniform(-1.0, 1.0, 200),
                rng.uniform(3.0, 7.0, 200),
            ]
        )
        uv = project(pts, r_gt, t_gt, k) + rng.normal(0, 1.0, (200, 2))
        clouds.append((pts, uv))
    print(f"{'点数 n':>6} {'EPnP 全点/°':>13} {'EPnP 仅前 4 点/°':>18}")
    for n in (4, 8, 16, 50, 200):
        err_all: list[float] = []
        err_four: list[float] = []
        for pts, uv in clouds:
            err_all.append(rotation_angle_deg(r_gt, epnp(pts[:n], uv[:n], k)[0][0]))
            err_four.append(rotation_angle_deg(r_gt, epnp(pts[:4], uv[:4], k)[0][0]))
        print(f"{n:>6} {_num(float(np.median(err_all)), 13)} {_num(float(np.median(err_four)), 18)}")
    print("  ↑ 右列不随 n 变（始终只用同一组前 4 个点），数值等于左列 n=4 那一行；")
    print("    左列按 ~1/√n 下降。")
    print("    这就是 EPnP 相对 P3P 的核心优势：P3P 只吃 3 个点，位姿精度完全取决于那 3 个点；")
    print("    EPnP 把全部 n 个点压进同一个 12 列线性系统里，噪声自然平均。")

    print("\n③ 单次求解耗时：非线性精化只作用在 4 维 β 上，n 只以 O(n) 进线性代数")
    print(f"{'点数 n':>8} {'耗时/ms':>10}")
    for n in (10, 100, 1000, 5000):
        pts = scene_points(n, seed=2)
        uv = project(pts, r_gt, t_gt, k)
        epnp(pts, uv, k)                                   # 预热
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            epnp(pts, uv, k)
        dt = (time.perf_counter() - t0) * 1000.0 / reps
        print(f"{n:>8} {dt:>10.2f}")
    print("  ↑ 10 → 5000 点耗时只涨约 2 倍；真正随 n 增长的只是 2n×12 的 SVD（列数固定）")
    print("    和全体点的重投影打分，没有随 n 放大的非线性方程组。")
    print("    （实现细节：n≥6 时 SVD 必须传 full_matrices=False，否则会生成 (2n)×(2n)")
    print("     的左奇异矩阵，n=1000 就从 7 ms 变成 100 ms。）")

    print("\n④ RANSAC 外点率扫描（120 点，max_iters=3000，内点集上统一再过一遍 LM）")
    print(f"{'外点率':>6} | {'6 点 DLT':>22} | {'3 点 P3P':>22} | {'4 点 EPnP':>22}")
    print(
        f"{'':>6} | {'旋转/°':>7} {'内点':>4} {'耗时':>7} | "
        f"{'旋转/°':>7} {'内点':>4} {'耗时':>7} | {'旋转/°':>7} {'内点':>4} {'耗时':>7}"
    )
    print("-" * 92)
    pts = scene_points(120, seed=1)
    uv = project(pts, r_gt, t_gt, k)
    for ratio in (0.2, 0.4, 0.5, 0.6):
        uv_bad, _out = add_outliers(uv, ratio, seed=5)
        cells = []
        for solver in ("dlt", "p3p", "epnp"):
            t0 = time.perf_counter()
            rot, _tvec, mask, _rms = pnp_ransac(
                pts, uv_bad, k, threshold=2.0, seed=7, solver=solver, max_iters=3000
            )
            dt = (time.perf_counter() - t0) * 1000.0
            cells.append((rotation_angle_deg(r_gt, rot), int(mask.sum()), dt))
        (r1, c1, d1), (r2, c2, d2), (r3, c3, d3) = cells
        print(
            f"{ratio * 100:>5.0f}% | {r1:>7.3f} {c1:>4} {d1:>6.0f}ms | "
            f"{r2:>7.3f} {c2:>4} {d2:>6.0f}ms | {r3:>7.3f} {c3:>4} {d3:>6.0f}ms"
        )

    print("\n读法：")
    print("  · 三种采样最终都收敛到 0.0°——内点上再 LM 精化后，最终精度与采样器无关")
    print("  · 外点 ≤40%：6 点 DLT 最快，单次只需一次 SVD")
    print("  · 外点率上升：采样成本按 wᵏ 指数爆炸，P3P 凭 3 点采样最先反超且最快；")
    print("    EPnP 是 4 点采样（w⁴）且单次要做几轮 4 维 Gauss–Newton，比 P3P 贵一档")
    print("  · 外点 ≥70% 时 EPnP 明显不划算（k=4 vs k=3，还要多次精化），这一档交给 P3P/5 点法")
    print("  · EPnP 的定位：不是极低内点率下的采样器，而是**常规 PnP 的主力**——")
    print("    内点够多时用全部点平均噪声（4 点→200 点误差降 10 倍），且对退化更宽容")


def _ray_perp_error(
    rot: np.ndarray,
    tvec: np.ndarray,
    points: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
) -> np.ndarray:
    """点到观测射线 ``o + s d`` 的垂距（广义相机下的几何残差）。"""
    q = points @ rot.T + tvec
    v = q - origins
    depth = np.einsum("ij,ij->i", v, directions)
    perp = v - depth[:, None] * directions
    return np.linalg.norm(perp, axis=1)


def section_gp3p() -> None:
    """⑦ 广义相机 P3P：射线原点不同时，中心相机假设直接失效。"""
    _header("【七】广义相机 gP3P：3 条非共点射线也能解位姿，最多 8 组解")

    # 一个 3 相机 rig：三台相机在 rig 系下原点各不相同（非共点）
    cam_origins = np.array([[0.0, 0.0, 0.0], [0.55, 0.05, 0.0], [0.05, 0.45, 0.15]])
    points = np.array(
        [[-0.4, 0.2, 2.0], [0.5, -0.1, 2.4], [0.1, 0.35, 2.9], [0.55, 0.15, 2.6]]
    )
    rot_gt = rodrigues(np.array([0.15, -0.10, 0.25]))
    t_gt = np.array([0.2, -0.1, 0.6])
    cam_of = np.array([0, 1, 2, 1])
    ray_o = cam_origins[cam_of]
    q_gt = points @ rot_gt.T + t_gt
    dirs = q_gt - ray_o
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)

    print("模型：R X_i + t = o_i + s_i d_i（每条观测有自己的射线原点 o_i）")
    print("普通 P3P 是 o_i 全为 0 的特例；下面 3 个点分别由 3 台不同的相机看到。")

    sols = gp3p(points[:3], ray_o[:3], dirs[:3])
    print(f"\n3 条广义射线 → {len(sols)} 组候选位姿（三个二次方程最多 8 组解）")
    print(f"{'候选':>4} {'旋转误差/°':>14} {'平移误差':>14} {'第 4 条射线垂距':>18}")
    best_err = np.inf
    best_idx = 0
    for idx, (rot, tvec) in enumerate(sols):
        e4 = float(_ray_perp_error(rot, tvec, points[3:4], ray_o[3:4], dirs[3:4])[0])
        print(
            f"{idx:>4} {_num(rotation_angle_deg(rot_gt, rot), 14)} "
            f"{_num(float(np.linalg.norm(tvec - t_gt)), 14)} {_num(e4, 18)}"
        )
        if e4 < best_err:
            best_err, best_idx = e4, idx
    print(f"  第 4 条射线一打分，只剩候选 {best_idx}（垂距 {best_err:.2e}，其余差 1e-1 量级）。")

    central = p3p(points[:3], dirs[:3])
    central_errs = [
        float(np.max(_ray_perp_error(rot, tvec, points[:3], ray_o[:3], dirs[:3])))
        for rot, tvec in central
    ]
    print(
        "\n把 3 条射线当成从同一点（原点 0）出发、直接套普通 P3P: "
        f"{len(central)} 组候选，最好的也对真实射线差 {min(central_errs) if central_errs else float('nan'):.3f} 单位。"
    )
    print("  ↑ 非共点射线没有共同的光心，中心模型根本不存在精确解；")
    print("    gP3P 把每条射线的 o_i 都放进方程，3 条垂距是 1e-16。")

    # RANSAC：4 台相机的 rig，80 个点，0.2° 方向噪声 + 不同比例外点
    print("\nRANSAC：80 个点（4 相机 rig），0.2° 方向噪声 + 随机外点；阈值 = 0.10（场景长度单位）")
    print(f"{'外点率':>6} | {'旋转误差/°':>10} {'平移误差':>10} {'内点':>5} {'垂距 RMS':>10} {'耗时/ms':>9}")
    print("-" * 66)
    rng = np.random.default_rng(7)
    pts_rs = np.column_stack(
        [
            rng.uniform(-1.4, 1.4, 80),
            rng.uniform(-0.9, 0.9, 80),
            rng.uniform(1.8, 6.0, 80),
        ]
    )
    rot2 = rodrigues(np.array([0.12, -0.08, 0.15]))
    t2 = np.array([0.15, 0.05, 0.45])
    cam_o = np.array([[0.0, 0.0, 0.0], [0.55, 0.05, 0.0], [0.05, 0.45, 0.15], [0.0, 0.1, 0.5]])
    orig = cam_o[rng.integers(0, cam_o.shape[0], 80)]
    q2 = pts_rs @ rot2.T + t2
    v2 = q2 - orig
    d2 = v2 / np.linalg.norm(v2, axis=1, keepdims=True)
    # 每条方向加 0.2° 的随机小扰动（切向高斯）
    tangent = rng.normal(size=d2.shape)
    tangent -= np.sum(tangent * d2, axis=1, keepdims=True) * d2
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    theta = np.radians(0.2) * rng.normal(size=80)
    d2 = d2 * np.cos(theta)[:, None] + tangent * np.sin(theta)[:, None]
    d2 /= np.linalg.norm(d2, axis=1, keepdims=True)

    for ratio in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6):
        rng_out = np.random.default_rng(int(100 * ratio) + 5)
        d_bad = d2.copy()
        o_bad = orig.copy()
        n_out = int(round(ratio * 80))
        if n_out:
            idx = rng_out.choice(80, size=n_out, replace=False)
            d_bad[idx] = rng_out.normal(size=(n_out, 3))
            d_bad[idx] /= np.linalg.norm(d_bad[idx], axis=1, keepdims=True)
            o_bad[idx] = rng_out.normal(0.0, 0.6, size=(n_out, 3))
        t0 = time.perf_counter()
        rot, tvec, mask, rms = gpnp_ransac(
            pts_rs, o_bad, d_bad, threshold=0.10, max_iters=3000, seed=3
        )
        dt = (time.perf_counter() - t0) * 1000.0
        print(
            f"{ratio * 100:>5.0f}% | {rotation_angle_deg(rot2, rot):>10.3f} "
            f"{float(np.linalg.norm(tvec - t2)):>10.4f} {int(mask.sum()):>5} "
            f"{rms:>10.4f} {dt:>8.0f}"
        )
    print("\n读法：")
    print("  · 3 点采样（w³）+ 3 点 gP3P 消元（≤8 次多项式求根），外点 60% 仍能收敛")
    print("  · 每条观测带自己的原点 o_i，因此 3 个点就足以定出尺度：这是广义相机")
    print("    相对中心相机多出来的几何信息（中心相机从 3 条方向定不了基线长度）")
    print("  · 非共点射线下中心模型（把 o_i 当 0）给出的位姿对真实射线差 0.5 量级，")
    print("    不能靠'先当普通 P3P 再精化'补救，必须换模型")


WORLD_UP = np.array([0.0, 1.0, 0.0])


def _axis_scene(
    n: int = 60,
    noise_deg: float = 0.25,
    seed: int = 0,
    outlier_ratio: float = 0.0,
    prior_tilt_deg: float = 0.0,
) -> dict:
    """重力先验场景：先在相机系撒点再反算到世界系，保证所有点在相机前方。

    ``cam_up`` 是世界“上”方向 ``WORLD_UP`` 在相机系里的方向（``R w``，模拟 IMU）；
    ``prior_tilt_deg > 0`` 把它绕随机水平轴偏转，用来模拟先验误差。
    """
    rng = np.random.default_rng(seed)
    rot_gt = rodrigues(rng.normal(0.0, 0.4, size=3))
    t_gt = rng.normal(0.0, 0.5, size=3)
    pc = np.column_stack(
        [rng.uniform(-1.5, 1.5, n), rng.uniform(-1.0, 1.0, n), rng.uniform(2.5, 6.0, n)]
    )
    pts = (pc - t_gt) @ rot_gt
    dirs = pc / np.linalg.norm(pc, axis=1, keepdims=True)
    if noise_deg > 0.0:
        tangent = rng.normal(size=(n, 3))
        tangent -= np.sum(tangent * dirs, axis=1, keepdims=True) * dirs
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        theta = np.radians(noise_deg) * rng.normal(size=n)
        dirs = dirs * np.cos(theta)[:, None] + tangent * np.sin(theta)[:, None]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out_idx = np.array([], dtype=np.intp)
    if outlier_ratio > 0.0:
        n_out = int(round(outlier_ratio * n))
        out_idx = rng.choice(n, size=n_out, replace=False)
        dirs[out_idx] = rng.normal(size=(n_out, 3))
        dirs[out_idx] /= np.linalg.norm(dirs[out_idx], axis=1, keepdims=True)
    cam_up = rot_gt @ WORLD_UP
    if prior_tilt_deg > 0.0:
        axis = rng.normal(size=3)
        axis -= (axis @ cam_up) * cam_up
        axis /= np.linalg.norm(axis)
        cam_up = rodrigues(axis * np.radians(prior_tilt_deg)) @ cam_up
    return {"pts": pts, "dirs": dirs, "R": rot_gt, "t": t_gt, "cam_up": cam_up, "out": out_idx}


def _pixels_from_bearings(directions: np.ndarray, k: np.ndarray) -> np.ndarray:
    """相机系射线 → 像素（``K d`` 齐次归一化）；外点的 z 可能非正，夹住分母避免除零。"""
    q = directions @ k.T
    z = q[:, 2:3]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return q[:, :2] / z


def section_known_axis() -> None:
    """⑧ 已知旋转轴（重力先验）的 2 点 PnP：位姿只剩 4 自由度，2 点就够。"""
    _header("【八】已知旋转轴（重力先验）的 2 点 PnP：采样成本 w²，前提是先验可信")

    print("先验：世界系“上”方向 w=(0,1,0) 在相机系里指向 c（IMU 给出），即 R w = c。")
    print("满足它的旋转是一维族 R = Rot(c,θ) R0（只剩转角 θ），加上平移共 4 个未知量，")
    print("每个点 2 个约束 → 2 个点就是最小配置。RANSAC 采样成本从 P3P 的 w³ 降到 w²。\n")

    # ① 两个点给 1–2 组候选；第 3 个点分开它们
    sc = _axis_scene(n=3, noise_deg=0.0, seed=39)
    sols = pnp_known_axis(sc["pts"][:2], sc["dirs"][:2], WORLD_UP, sc["cam_up"])
    print(f"2 个无噪声点 → {len(sols)} 组候选（随机构型约 4 成有 2 组正深度解）:")
    print(
        f"{'候选':>4} {'旋转误差/°':>12} {'平移误差':>12} "
        f"{'先验角(Rw,c)/°':>16} {'两点最大角残差/°':>18} {'第3点角误差/°':>15}"
    )
    third_errs: list[float] = []
    for idx, (rot, tvec) in enumerate(sols):
        q = sc["pts"][:2] @ rot.T + tvec
        res2 = max(direction_angle_deg(q[i], sc["dirs"][i]) for i in range(2))
        res3 = direction_angle_deg(rot @ sc["pts"][2] + tvec, sc["dirs"][2])
        third_errs.append(res3)
        prior = direction_angle_deg(rot @ WORLD_UP, sc["cam_up"])
        print(
            f"{idx:>4} {_num(rotation_angle_deg(sc['R'], rot), 12)} "
            f"{_num(float(np.linalg.norm(tvec - sc['t'])), 12)} {_num(prior, 16)} "
            f"{_num(res2, 18)} {_num(res3, 15)}"
        )
    print("  · 两个候选都精确满足先验与 2 个点的射线约束（角残差 ~1e-12° 量级）；")
    print(
        f"    第 3 个点一投，真解 ~1e-12°、另一个差 {max(third_errs):.1f}° "
        "→ 2 点解不唯一，一样要靠 RANSAC / 第 3 点。"
    )

    # ② 同一批点用 P3P：先验把多解砍成唯一解（解析消歧）
    sols3 = p3p(sc["pts"], sc["dirs"])
    print(f"\n同一批 3 个点交给 P3P → {len(sols3)} 组候选，按先验角 angle(R w, c) 看:")
    print(f"{'候选':>4} {'旋转误差/°':>12} {'先验角(Rw,c)/°':>16} {'三点最大角残差/°':>18}")
    for idx, (rot, tvec) in enumerate(sols3):
        q = sc["pts"] @ rot.T + tvec
        res3 = max(direction_angle_deg(q[i], sc["dirs"][i]) for i in range(3))
        prior = direction_angle_deg(rot @ WORLD_UP, sc["cam_up"])
        print(
            f"{idx:>4} {_num(rotation_angle_deg(sc['R'], rot), 12)} "
            f"{_num(prior, 16)} {_num(res3, 18)}"
        )
    print("  · P3P 的几组解对 3 个点都精确；只有 1 组满足先验（先验角 ~1e-12° 量级，")
    print("    其余差几十度）→ 有先验时第 4 个点都不需要：先验本身就是消歧器。")
    print("    2 点 P2P 更进一步：连第 3 个点也不要，直接把先验写进方程。")

    # ③ 采样成本
    print("\n采样次数 N = log(0.001) / log(1−wᵏ)（99.9% 置信度）:")
    print(f"\n{'内点率 w':>8} | {'6 点 DLT':>12} {'4 点 EPnP':>12} {'3 点 P3P':>12} {'2 点已知轴':>12}")
    print("-" * 68)
    for w in (0.9, 0.7, 0.5, 0.3, 0.2):
        cells = []
        for size in (6, 4, 3, 2):
            n_it = _ransac_iters(w, size)
            cells.append("∞" if not np.isfinite(n_it) else f"{n_it:,}")
        print(f"{w:>8.1f} | {cells[0]:>12} {cells[1]:>12} {cells[2]:>12} {cells[3]:>12}")
    print(f"\n外点率 70%（w=0.3）: P3P 要 {_ransac_iters(0.3, 3)} 次 → 已知轴只要 {_ransac_iters(0.3, 2)} 次；")
    print(f"外点率 80%（w=0.2）: P3P 要 {_ransac_iters(0.2, 3)} 次 → 已知轴只要 {_ransac_iters(0.2, 2)} 次。")

    # ④ RANSAC 实测对照（同一批数据、同一内点阈值 0.01 rad）
    k = camera_matrix()
    print("\nRANSAC 对照：60 点、0.25° 角噪声、同一批外点；已知轴 P2P 用 2 点采样 + 0.01 rad 角阈值，")
    print("  P3P 用 3 点采样 + 8 px 阈值（= 0.01 rad @ f=800）；耗时取 3 次重复的最小值。")
    print(f"\n{'外点率':>6} | {'2 点已知轴 P2P':>30} | {'3 点 P3P':>30}")
    print(f"{'':>6} | {'旋转/°':>9} {'内点':>5} {'耗时/ms':>10} | {'旋转/°':>9} {'内点':>5} {'耗时/ms':>10}")
    print("-" * 76)
    for ratio in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7):
        sc = _axis_scene(n=60, noise_deg=0.25, seed=11, outlier_ratio=ratio)
        uv = _pixels_from_bearings(sc["dirs"], k)
        best_ax = None
        for _ in range(3):
            t0 = time.perf_counter()
            rot, tvec, mask, rms = pnp_known_axis_ransac(
                sc["pts"], sc["dirs"], WORLD_UP, sc["cam_up"],
                threshold=0.01, max_iters=3000, seed=0, min_inliers=4,
            )
            dt_axis = (time.perf_counter() - t0) * 1000.0
            if best_ax is None or dt_axis < best_ax[0]:
                best_ax = (dt_axis, rot, mask)
        best_p3p = None
        for _ in range(3):
            t0 = time.perf_counter()
            rot_p, tvec_p, mask_p, rms_p = pnp_ransac(
                sc["pts"], uv, k, threshold=8.0, max_iters=3000, seed=0,
                solver="p3p", min_inliers=4,
            )
            dt_p3p = (time.perf_counter() - t0) * 1000.0
            if best_p3p is None or dt_p3p < best_p3p[0]:
                best_p3p = (dt_p3p, rot_p, mask_p)
        print(
            f"{ratio * 100:>5.0f}% | {rotation_angle_deg(sc['R'], best_ax[1]):>9.4f} "
            f"{int(best_ax[2].sum()):>5} {best_ax[0]:>10.1f} | "
            f"{rotation_angle_deg(sc['R'], best_p3p[1]):>9.4f} "
            f"{int(best_p3p[2].sum()):>5} {best_p3p[0]:>10.1f}"
        )

    # ⑤ 先验本身不准时（IMU 偏了 Δ）：误差 1:1 传到位姿
    print("\n先验误差的影响：把 IMU 测到的“上”方向绕随机水平轴偏转 Δ；")
    print("  40 点、0.25° 噪声，10 组种子取中位数，并列出最差一组:")
    print(f"{'Δ/°':>6} | {'2 点 P2P 旋转误差/°':>20} {'（最大）':>10} | {'3 点 P3P 旋转误差/°':>18}")
    print("-" * 68)
    for tilt in (0.0, 0.5, 2.0, 5.0, 10.0):
        axis_errs: list[float] = []
        p3p_errs: list[float] = []
        for trial in range(10):
            sc = _axis_scene(n=40, noise_deg=0.25, seed=100 + trial, prior_tilt_deg=tilt)
            rot, _t, mask, _rms = pnp_known_axis_ransac(
                sc["pts"], sc["dirs"], WORLD_UP, sc["cam_up"],
                threshold=0.01, max_iters=1000, seed=trial,
            )
            if mask.any():
                axis_errs.append(rotation_angle_deg(sc["R"], rot))
            uv = _pixels_from_bearings(sc["dirs"], k)
            rot_p, _tp, _mp, _rp = pnp_ransac(
                sc["pts"], uv, k, threshold=8.0, max_iters=3000, seed=trial,
                solver="p3p", min_inliers=4,
            )
            p3p_errs.append(rotation_angle_deg(sc["R"], rot_p))
        print(
            f"{tilt:>6.1f} | {_num(float(np.median(axis_errs)), 20)} "
            f"{_num(float(np.max(axis_errs)), 10)} | {_num(float(np.median(p3p_errs)), 18)}"
        )

    print("\n读法：")
    print("  · 采样成本：2 点采样 w² 又比 3 点 P3P 便宜一个 1/w（外点 70%: 253 → 74 次），")
    print("    而且先验准的时候多数档也更准——旋转被钉在 1 维族里，少了 2 个自由度")
    print("  · 代价写在最后一张表：先验把旋转钉死，误差几乎 1:1 传到位姿，P3P 完全不受影响")
    print("    → IMU 够准（~0.1–0.5°）才值得用；先验误差不确定时要把它算进阈值，或退回 P3P")


def _gen_scene(
    seed: int = 0,
    rot_gt: np.ndarray | None = None,
    t_gt: np.ndarray | None = None,
) -> dict:
    """两台广义相机的 6 条对应射线：o1+s1 d1 与 o2+s2 d2 是同一个世界点。"""
    rng = np.random.default_rng(seed)
    if rot_gt is None:
        mat = rng.normal(size=(3, 3))
        q, _ = np.linalg.qr(mat)
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        rot_gt = q
    if t_gt is None:
        t_gt = rng.normal(size=3)
    o1 = rng.normal(scale=0.5, size=(6, 3))
    d1 = rng.normal(size=(6, 3))
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    depth1 = rng.uniform(2.0, 5.0, size=6)
    points = o1 + depth1[:, None] * d1
    points2 = points @ rot_gt.T + t_gt
    o2 = rng.normal(scale=0.5, size=(6, 3))
    v = points2 - o2
    d2 = v / np.linalg.norm(v, axis=1, keepdims=True)
    return {
        "o1": o1,
        "d1": d1,
        "o2": o2,
        "d2": d2,
        "R": rot_gt,
        "t": t_gt,
    }


def _gen_ray_max_distance(rot: np.ndarray, tvec: np.ndarray, sc: dict) -> float:
    """变换后的射线 (R o1+t, R d1) 与目标射线 (o2, d2) 的最大异面距离。"""
    errs = []
    for i in range(6):
        a = rot @ sc["o1"][i] + tvec
        v = rot @ sc["d1"][i]
        w = sc["d2"][i]
        n = np.cross(v, w)
        errs.append(abs(float((sc["o2"][i] - a) @ n)) / max(float(np.linalg.norm(n)), 1e-15))
    return float(max(errs))


def section_gen_relpose() -> None:
    """⑨ 广义相机 6 点相对位姿：6 条非共心射线对 → 15 个六次式 → 64 维商环。"""
    _header("【九】广义相机 6 点相对位姿：射线对不再共心，15 六次式 → 64 维商环")

    print("模型：R(o1_i + s_i d1_i) + t = o2_i + s'_i d2_i，i=1..6；R,t 把相机 1 系变到相机 2 系。")
    print("两台 rig 的射线原点坐标是已知的度量坐标，所以 t 有绝对尺度（共 6 自由度）；")
    print("每个射线对消去两个深度后剩 1 个相交约束，6 对是最小配置，最多 64 组复解（Stewénius 等）。")

    sc = _gen_scene(seed=3)
    t0 = time.perf_counter()
    sols = gen_relpose_6pt(sc["o1"], sc["d1"], sc["o2"], sc["d2"])
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"\n① 无噪声 6 对射线 → {len(sols)} 组正深度候选，单次求解 {dt:.1f} ms")
    print(f"{'候选':>4} {'旋转误差/°':>13} {'平移误差':>12} {'最大异面距离':>14}")
    best_rot = np.inf
    for idx, (rot, tvec) in enumerate(sols):
        ang = rotation_angle_deg(sc["R"], rot)
        best_rot = min(best_rot, ang)
        print(
            f"{idx:>4} {_num(ang, 13)} "
            f"{_num(float(np.linalg.norm(tvec - sc['t'])), 12)} "
            f"{_num(_gen_ray_max_distance(rot, tvec, sc), 14)}"
        )
    print("  ↑ 真解到机器精度（旋转 ~1e-12°、平移 ~1e-15、射线异面距离 ~1e-15）；")
    print("    完整代数系统有 64 组复解、实测约十几个实解，正深度过滤后剩 1~3 组——")
    print("    和 P3P 一样：最小配置解不唯一，实际还要靠 RANSAC 或第 7 对射线消歧。")

    print("\n② 精确 180° 旋转（q0=0，Cayley 参数 tan(θ/2) 发散）：齐次四元数 + 固定换元仍可解")
    t_fix = np.array([0.3, -0.7, 1.2])
    print(f"{'旋转轴':>14} {'候选':>5} {'旋转误差/°':>13} {'平移误差':>12}")
    for label, axis in (
        ("x", (1.0, 0.0, 0.0)),
        ("y", (0.0, 1.0, 0.0)),
        ("z", (0.0, 0.0, 1.0)),
        ("(1,1,1)/√3", (1.0, 1.0, 1.0)),
    ):
        a = np.array(axis, dtype=np.float64)
        a /= np.linalg.norm(a)
        sc_pi = _gen_scene(seed=3, rot_gt=rodrigues(a * np.pi), t_gt=t_fix)
        sols_pi = gen_relpose_6pt(sc_pi["o1"], sc_pi["d1"], sc_pi["o2"], sc_pi["d2"])
        best_ang = min(rotation_angle_deg(sc_pi["R"], r) for r, _t in sols_pi)
        best_t = min(float(np.linalg.norm(tv - t_fix)) for _r, tv in sols_pi)
        print(f"{label:>14} {len(sols_pi):>5} {_num(best_ang, 13)} {_num(best_t, 12)}")
    print("  ↑ 直接 Cayley 图 q0=1 会把 180° 解丢到无穷远；这里先做固定 4×4 换元 q = M q'，")
    print("    把仿射图 q0'=1 移开奇点，再解 15 个六次式的 64 维商环。")

    print("\n③ 原点各乘 1000 并加不同平移：旋转不变，t 按 t' = s t − R shift₁ + shift₂ 还原")
    rng = np.random.default_rng(5)
    sc_eq = _gen_scene(seed=5)
    shift1 = rng.normal(size=3)
    shift2 = rng.normal(size=3)
    scale = 1000.0
    sols_eq = gen_relpose_6pt(
        sc_eq["o1"] * scale + shift1,
        sc_eq["d1"],
        sc_eq["o2"] * scale + shift2,
        sc_eq["d2"],
    )
    t_exp = scale * sc_eq["t"] - sc_eq["R"] @ shift1 + shift2
    best_ang = min(rotation_angle_deg(sc_eq["R"], r) for r, _t in sols_eq)
    best_t = min(float(np.linalg.norm(tv - t_exp)) for _r, tv in sols_eq)
    print(f"  候选 {len(sols_eq)} 组；旋转误差 {_num(best_ang, 12)}°，平移还原误差 {_num(best_t, 12)}")
    print("  ↑ 原点先各自去质心、按合并 RMS 归一化再求解，最后按 t = s t' + c₂ − R c₁ 还原；")
    print("    所以几千倍的尺度差不会把 Macaulay 矩阵的条件数拖垮。")

    print("\n④ 8 组随机场景（无噪声）：候选数 1~3、真解全部到机器精度，单次耗时约几十毫秒")
    print(f"{'场景':>4} {'候选':>5} {'旋转误差/°':>13} {'平移误差':>12} {'耗时/ms':>9}")
    for seed in range(8):
        sc_r = _gen_scene(seed=40 + seed)
        t0 = time.perf_counter()
        sols_r = gen_relpose_6pt(sc_r["o1"], sc_r["d1"], sc_r["o2"], sc_r["d2"])
        dt_r = (time.perf_counter() - t0) * 1000.0
        best_ang = min(rotation_angle_deg(sc_r["R"], r) for r, _t in sols_r)
        best_t = min(float(np.linalg.norm(tv - sc_r["t"])) for _r, tv in sols_r)
        print(
            f"{seed:>4} {len(sols_r):>5} {_num(best_ang, 13)} "
            f"{_num(best_t, 12)} {dt_r:>9.1f}"
        )
    print("  ↑ 首行含一次性常量表的构建；之后单次 30~80 ms（150×165 lstsq + 64 阶 eig + 精化）。")

    print("\n读法：")
    print("  · 与中心相机本质矩阵的区别：每条观测自带原点 o_i，t 有绝对尺度（不是齐次方向）；")
    print("    对应地最小配置从 5 对点变成 6 对射线，最多 64 组复解而不是 10 组。")
    print("  · 15 个六次式来自 C(6,4)=15 个四元组的 t 线性方程相容条件；150×165 Macaulay")
    print("    矩阵秩 101、商环 64 维，恰好等于代数解个数；64 阶特征值一次给出全部候选。")
    print("  · 6 对射线仍可能有多组正深度解 → 实际使用要配 RANSAC（采样成本 w⁶）或更多射线；")
    print("    单次求解比 P3P / gP3P 贵一个量级，属于低内点率下不得已才动用的最小配置。")


def main() -> None:
    print(
        "项目六：最小配置求解器（5 点法 / P3P / EPnP / gP3P / 已知轴 P2P / 广义相对位姿 6 点）"
        "——采样点数与全点平均的两条路"
    )
    section_five_point()
    section_sampling_cost()
    section_p3p_ambiguity()
    section_p3p_vs_dlt()
    section_five_point_ransac()
    section_epnp()
    section_gp3p()
    section_known_axis()
    section_gen_relpose()
    print("\n" + "=" * TITLE_WIDTH)
    print("结论：最小配置求解器买的不是精度，是低内点率下的**可行性**。")
    print("      代价是单次求解贵 1~2 个数量级，且解不唯一、必须配 RANSAC。")
    print("=" * TITLE_WIDTH)


if __name__ == "__main__":
    main()
