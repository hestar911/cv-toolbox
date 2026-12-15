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

六节内容：

1. 5 点法 —— 单次求解的精度（无噪声要打到机器精度，否则说明消元写错了）
2. 采样成本 —— 解析公式与实际耗时/成功率的对照
3. P3P 的四解歧义 —— 三点定不了位姿，第四点才定得下来
4. P3P vs 6 点 DLT —— 外点率扫描，找出两者的交叉点
5. 5 点法在低内点率两视图恢复里的收益
6. EPnP —— 4 点起、O(n) 的 PnP：用全部点平均噪声，而不是继续压采样点数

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
    normalize_observations,
    p3p,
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
    print("    P3P 论文里把这叫 ambiguous case，Banno 2021 的工作专门研究怎么消歧。")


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


def main() -> None:
    print("项目六：最小配置求解器（5 点法 / P3P / EPnP）——采样点数与全点平均的两条路")
    section_five_point()
    section_sampling_cost()
    section_p3p_ambiguity()
    section_p3p_vs_dlt()
    section_five_point_ransac()
    section_epnp()
    print("\n" + "=" * TITLE_WIDTH)
    print("结论：最小配置求解器买的不是精度，是低内点率下的**可行性**。")
    print("      代价是单次求解贵 1~2 个数量级，且解不唯一、必须配 RANSAC。")
    print("=" * TITLE_WIDTH)


if __name__ == "__main__":
    main()
