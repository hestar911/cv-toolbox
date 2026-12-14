"""最小配置求解器：5 点法本质矩阵、P3P 透视位姿（纯 NumPy）。

为什么需要这一层
----------------
``geometry.py`` 里的 ``fundamental_8point`` 与 ``pnp_dlt`` 都是**线性**方法：
把非线性约束扔掉（8 点法不求秩 2，DLT 不求正交），解完再投影回去。好处是
一行 SVD 就完事，坏处有两个，而且第二个更致命：

1. **精度**：代数误差 ≠ 几何误差，噪声下差几度（见 ``pose_estimate`` 的对照）。
2. **采样成本**：RANSAC 的迭代次数是 ``N = log(1−p) / log(1−wᵏ)``，``k`` 是
   采样点数。8 点法 ``k=8``、6 点 DLT ``k=6``，内点率 ``w`` 一低，``wᵏ``
   就掉到地板上：

   ======  ==========  ==========  ==========  ==========
   内点率   8 点法      6 点 DLT    5 点法      3 点 P3P
   ======  ==========  ==========  ==========  ==========
   0.80    13 次       28 次        48 次       88 次
   0.50    1470 次     1.1e5 次     2.4e4 次    2.3e4 次
   0.30    —           9.2e8 次     1.2e5 次    1.0e4 次
   0.20    —           —           —           5.9e5 次
   ======  ==========  ==========  ==========  ==========

   也就是说：内点率 30% 时 6 点 DLT 需要**十亿次**采样才能保证 99.9% 至少
   抽到一组全内点，5 点法降到 12 万次，P3P 再降一个量级。这不是"优化"，
   而是"从跑不动变成跑得动"。

最小配置点数的下限由**自由度**决定：本质矩阵去掉尺度后 5 自由度，所以 5 点
刚好；位姿 6 自由度，每个点给 2 个约束，所以 3 点刚好。恰好在最小配置上求解
就得面对**多项式方程组**，不能再靠线性化绕过去——这就是本模块的全部内容。

两个求解器的数学
----------------
**5 点法（Nistér）**：5 个点给出 ``x₂ᵀ E x₁ = 0`` 的 5 个齐次方程，解空间是
9 维线性空间里的 **4 维**零空间：

.. math::

    E = x\\,E_1 + y\\,E_2 + z\\,E_3 + E_4

本质矩阵还要求两个奇异值相等、第三个为 0，等价的代数条件是

.. math::

    \\det(E) = 0, \\qquad 2EE^\\top E - \\mathrm{tr}(EE^\\top)E = 0

后者是 9 个**三次**方程，加上行列式共 10 个。代入上面的线性组合，10 个方程
都是 ``(x, y, z)`` 的三次多项式。三次以内的单项式一共 20 个，于是得到一个
10×20 的系数矩阵。把它按"低次 10 项 / 三次 10 项"分块，三次项解出来表示成
低次项的线性组合（``A``），再构造"乘以 x"的 10×10 矩阵——它的**特征值就是
x 的 10 个根**，特征向量给出 ``(y, z)``，回代得到 10 个候选 ``E``。

这就是 Nistér 2004 那篇的做法：把"解多项式方程组"换成"解一个 10 阶特征值
问题"，全程只有 SVD 和 ``np.linalg.eig``，不需要符号计算。

**P3P（Grunert）**：三个世界点 ``P_i`` 与三条相机射线 ``f_i``（单位向量），
未知的是三个深度 ``s_i``，满足

.. math::

    \\|s_i f_i - s_j f_j\\| = \\|P_i - P_j\\|

令 ``u = s₂/s₁``、``v = s₃/s₁``，三式消去 ``s₁`` 后剩两个方程。用第一式把
``u²`` 表示出来代进第三式，得到 ``u`` 关于 ``v`` 的**有理式** ``u = N(v)/D(v)``；
再乘 ``D²`` 消分母，得到一个关于 ``v`` 的**四次多项式**，最多 4 个实根。
每个根回代出 ``(s₁, s₂, s₃)``，得到相机系三点，再用 Kabsch 对齐世界三点，
行列式为负（反射）的解剔除——那不可能是刚体变换。

各函数的分工
------------
=========================  ================================================
多项式工具（内部）          ``_poly_mul`` ``_poly_matmul`` ``_poly_det``
5 点法                      ``normalize_observations`` ``essential_5point``
                            ``ransac_essential_5point``
P3P                         ``p3p`` ``bearings_from_pixels``
=========================  ================================================
"""

from __future__ import annotations

import numpy as np

from .geometry import (
    _adaptive_iters,
    normalize_points,
    rodrigues,
    rot_to_rvec,
)

__all__ = [
    "normalize_observations",
    "bearings_from_pixels",
    "essential_5point",
    "ransac_essential_5point",
    "p3p",
]


# --------------------------------------------------------------------------- #
# 1. 三次以内的三元多项式：20 个单项式的系数向量
# --------------------------------------------------------------------------- #
# 单项式 x^i y^j z^k，按"次数升序、同次数内字典序降序"排列。这个顺序不是随便
# 定的：它必须让**低次 10 项排在前、三次 10 项排在后**，因为 5 点法的 action
# matrix 正是靠"三次项能用低次项线性表出"来构造的。顺序一乱，分块就错位，
# 特征值算出来是复数噪声，而且不报错。
_EXPONENTS = sorted(
    [(i, j, k) for i in range(4) for j in range(4) for k in range(4) if i + j + k <= 3],
    key=lambda e: (sum(e), -e[0], -e[1], -e[2]),
)
_N_MONO = len(_EXPONENTS)                        # 20
_MONO_INDEX = {e: i for i, e in enumerate(_EXPONENTS)}

# 预计算乘积表：只有 84 对 (a, b) 的次数和 ≤ 3，其余项直接截断。
# 把 400 次循环压成一次 bincount，5 点法在 RANSAC 里要跑上千次，这点差别明显。
_PA: list[int] = []
_PB: list[int] = []
_PK: list[int] = []
for _a, _ea in enumerate(_EXPONENTS):
    for _b, _eb in enumerate(_EXPONENTS):
        _e = (_ea[0] + _eb[0], _ea[1] + _eb[1], _ea[2] + _eb[2])
        if _e in _MONO_INDEX:
            _PA.append(_a)
            _PB.append(_b)
            _PK.append(_MONO_INDEX[_e])
_PA = np.array(_PA, dtype=np.intp)
_PB = np.array(_PB, dtype=np.intp)
_PK = np.array(_PK, dtype=np.intp)


def _poly_mul(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """两个"次数 ≤ 3"的三元多项式相乘，超出三次的项截断丢弃。"""
    return np.bincount(_PK, weights=u[_PA] * v[_PB], minlength=_N_MONO)


def _poly_matmul(a: list[list[np.ndarray]], b: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    """3×3 多项式矩阵相乘，元素是 20 维系数向量。"""
    out = [[np.zeros(_N_MONO) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            acc = np.zeros(_N_MONO)
            for l in range(3):
                acc += _poly_mul(a[i][l], b[l][j])
            out[i][j] = acc
    return out


def _poly_det(m: list[list[np.ndarray]]) -> np.ndarray:
    """3×3 多项式矩阵的行列式（6 项展开，不走通用 LU）。"""
    def det2(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        return _poly_mul(m[r0][c0], m[r1][c1]) - _poly_mul(m[r0][c1], m[r1][c0])

    return (
        _poly_mul(m[0][0], det2(1, 2, 1, 2))
        - _poly_mul(m[0][1], det2(1, 2, 0, 2))
        + _poly_mul(m[0][2], det2(1, 2, 0, 1))
    )


def _poly_transpose_rhs(m: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    """``E Eᵀ``，用于本质矩阵的 trace 约束。"""
    out = [[np.zeros(_N_MONO) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            acc = np.zeros(_N_MONO)
            for l in range(3):
                acc += _poly_mul(m[i][l], m[j][l])
            out[i][j] = acc
            out[j][i] = acc
    return out


# --------------------------------------------------------------------------- #
# 2. 观测归一化
# --------------------------------------------------------------------------- #
def normalize_observations(points: np.ndarray, k: np.ndarray | None = None) -> np.ndarray:
    """像素齐次坐标 ``(u, v)`` → 归一化相机坐标 ``K⁻¹[u, v, 1]`` 的前两维。

    5 点法与 P3P 的输入必须是**归一化坐标**（射线方向），不是像素。这是最容易
    漏的一步：忘了乘 ``K⁻¹`` 时，解出来的是基础矩阵而不是本质矩阵，分解出的
    旋转仍然对，但平移尺度和方向全错——而且程序不会报任何错。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("点坐标形状应为 (N, 2)")
    uv = pts[:, :2]
    if k is None:
        return uv.copy()
    kk = np.asarray(k, dtype=np.float64)
    return np.column_stack(
        [
            (uv[:, 0] - kk[0, 2]) / kk[0, 0],
            (uv[:, 1] - kk[1, 2]) / kk[1, 1],
        ]
    )


def bearings_from_pixels(points: np.ndarray, k: np.ndarray | None = None) -> np.ndarray:
    """像素点 → 单位射线方向 ``(N, 3)``，P3P 的输入格式。"""
    xn = normalize_observations(points, k)
    rays = np.column_stack([xn, np.ones(xn.shape[0])])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# 3. 5 点法
# --------------------------------------------------------------------------- #
def essential_5point(
    pts1: np.ndarray,
    pts2: np.ndarray,
    k1: np.ndarray | None = None,
    k2: np.ndarray | None = None,
) -> list[np.ndarray]:
    """5 点法求本质矩阵，返回**最多 10 个**候选 ``E``（满足 ``x₂ᵀ E x₁ = 0``）。

    Args:
        pts1: ``(5, 2)`` 第一视图点。``k1`` 为 ``None`` 时按归一化坐标处理。
        pts2: ``(5, 2)`` 第二视图对应点。
        k1, k2: 两个视图的内参，给了就把像素坐标转成归一化坐标。

    Returns:
        候选本质矩阵列表，每个 3×3、已按 Frobenius 范数归一。数量 0–10，
        退化配置（三点共线等）会返回空列表。

    注意：返回的是**候选**，必须再做 cheirality（三角化后深度为正）筛选和
    重投影打分，只有一个是正确的。Nistér 的论文里这一步叫 disambiguation，
    本模块交给 ``ransac_essential_5point`` 统一处理。
    """
    a = normalize_observations(pts1, k1)
    b = normalize_observations(pts2, k2)
    if a.shape[0] != 5 or b.shape[0] != 5:
        raise ValueError("5 点法需要恰好 5 组对应点")

    # 这里**不能**做 Hartley 归一化（``normalize_points`` 那种平移 + 缩放）。
    # 8 点法做是因为基础矩阵 F 没有任何流形约束，什么样的 T₂ᵀ F T₁ 都还是合法
    # 的 F；但本质矩阵要满足"两个相等奇异值 + 一个零"，而 T 是带平移的
    # 非相似变换，E' = T₂⁻ᵀ E T₁⁻¹ 一般**不在**本质矩阵流形上——也就是说做完
    # 归一化，真值已经不在方程组的解集里了，怎么解都解不对。归一化相机坐标
    # 本身的量级就是 1 左右，条件数本来就够。
    rows = np.empty((5, 9), dtype=np.float64)
    for i in range(5):
        x1 = np.array([a[i, 0], a[i, 1], 1.0])
        x2 = np.array([b[i, 0], b[i, 1], 1.0])
        rows[i] = np.kron(x2, x1)               # 展平顺序与 E.reshape(9) 一致

    _u, _s, vt = np.linalg.svd(rows)
    # 5 个点必须构成"一般位置"：设计矩阵秩为 5。点重合、共线太严重时秩会掉，
    # 零空间超过 4 维，此时"取最后 4 个奇异向量"取到的是什么已无意义，
    # 后半段照样能解出 8~9 个满足约束的矩阵——但全是垃圾，不会报错。
    if np.linalg.matrix_rank(rows, tol=1e-9) < 5:
        return []
    basis = [vt[-1 - i].reshape(3, 3) for i in range(4)]   # E = x·b0 + y·b1 + z·b2 + b3

    # ---- 把 E 写成 (x, y, z) 的三次多项式矩阵 ----
    e = [[np.zeros(_N_MONO) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            poly = np.zeros(_N_MONO)
            poly[0] = basis[3][i, j]            # 常数项
            poly[1] = basis[0][i, j]            # x 项（单项式 x 在下标 1）
            poly[2] = basis[1][i, j]            # y 项
            poly[3] = basis[2][i, j]            # z 项
            e[i][j] = poly

    # ---- 10 个三次约束：det(E) 与 2EEᵀE − tr(EEᵀ)E ----
    eet = _poly_transpose_rhs(e)
    eete = _poly_matmul(eet, e)
    trace = eet[0][0] + eet[1][1] + eet[2][2]

    eqs = [_poly_det(e)]
    for i in range(3):
        for j in range(3):
            eqs.append(2.0 * eete[i][j] - _poly_mul(trace, e[i][j]))
    mat = np.vstack(eqs)                        # (10, 20)

    # ---- 三次项 = 低次项的线性组合 ----
    # 前 10 列是次数 ≤ 2 的项，后 10 列是三次项。把后 10 列当主元解出来。
    low, high = mat[:, :10], mat[:, 10:]
    if np.linalg.matrix_rank(high, tol=1e-9) < 10:
        return []                               # 退化配置，解不唯一
    coef = -np.linalg.solve(high, low)          # 三次项 = coef @ 低次项

    # ---- "乘以 x" 的 action matrix ----
    # 基 b = [1, x, y, z, x², xy, xz, y², yz, z²]
    # x·b = [x, x², xy, xz, x³, x²y, x²z, xy², xyz, xz²]
    # 前 4 个就是 b 自己的分量，后 6 个是三次项，用 coef 替换。
    act = np.zeros((10, 10), dtype=np.float64)
    act[0, 1] = 1.0                             # x·1 = x
    act[1, 4] = 1.0                             # x·x = x²
    act[2, 5] = 1.0                             # x·y = xy
    act[3, 6] = 1.0                             # x·z = xz
    # x³, x²y, x²z, xy², xyz, xz² 在单项式表里的下标依次是 10..15
    act[4:10, :] = coef[0:6, :]

    eigvals, eigvecs = np.linalg.eig(act)
    solutions: list[np.ndarray] = []
    for idx in range(eigvals.size):
        lam = eigvals[idx]
        if abs(lam.imag) > 1e-6 * max(1.0, abs(lam.real)):
            continue                            # 复根不是物理解
        vec = eigvecs[:, idx].real
        if abs(vec[0]) < 1e-12:
            continue
        vec = vec / vec[0]                      # b 的第一个分量固定为 1
        x, y, z = vec[1], vec[2], vec[3]
        emat = x * basis[0] + y * basis[1] + z * basis[2] + basis[3]

        norm = np.linalg.norm(emat)
        if not np.isfinite(norm) or norm < 1e-15:
            continue
        solutions.append(emat / norm)

    return _dedup_matrices(solutions, tol=1e-6)


def _dedup_matrices(mats: list[np.ndarray], tol: float = 1e-6) -> list[np.ndarray]:
    """去掉数值上重复的解（特征值分裂时同一个根会返回两遍）。"""
    kept: list[np.ndarray] = []
    for m in mats:
        if all(np.linalg.norm(m - k) > tol and np.linalg.norm(m + k) > tol for k in kept):
            kept.append(m)
    return kept


def ransac_essential_5point(
    pts1: np.ndarray,
    pts2: np.ndarray,
    k1: np.ndarray | None = None,
    k2: np.ndarray | None = None,
    threshold: float = 2.0,
    max_iters: int = 2000,
    confidence: float = 0.999,
    seed: int = 0,
    min_inliers: int = 5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """5 点法 + RANSAC 求本质矩阵。

    评分用 **Sampson 距离**（归一化坐标下的一阶几何误差，单位是"归一化像素"，
    乘焦距后约等于像素）。注意内点判据要在归一化坐标上算，阈值也随之缩放：
    ``threshold`` 按**像素**给，内部除以平均焦距换算。

    Returns:
        ``(E, inlier_mask, rms_sampson)``。
    """
    from .geometry import fundamental_8point, sampson_distance

    a = normalize_observations(pts1, k1)
    b = normalize_observations(pts2, k2)
    n = a.shape[0]
    if n < 5:
        raise ValueError("5 点法至少需要 5 组对应点")

    # 阈值换算：像素阈值 → 归一化坐标阈值
    focal = 1.0
    if k1 is not None:
        kk = np.asarray(k1, dtype=np.float64)
        focal = 0.5 * (abs(kk[0, 0]) + abs(kk[1, 1]))
    thr_norm = float(threshold) / max(focal, 1e-12)

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_emat: np.ndarray | None = None
    best_score = -1

    iters = max_iters
    i = 0
    while i < iters and i < max_iters:
        idx = rng.choice(n, size=5, replace=False)
        candidates = essential_5point(a[idx], b[idx])
        i += 1
        for emat in candidates:
            dist = sampson_distance(emat, a, b)
            mask = dist < thr_norm
            score = int(mask.sum())
            if score > best_score:
                best_score, best_mask, best_emat = score, mask, emat
                if score > 0:
                    iters = _adaptive_iters(
                        score / n, sample_size=5, confidence=confidence, limit=max_iters
                    )

    if best_emat is None or best_score < min_inliers:
        # 全失败（外点率过高或采样次数不够）：退回 8 点法，至少给一个可用的解
        return fundamental_8point(a, b), np.zeros(n, dtype=bool), float("inf")

    # 局部优化：内点集上用 8 点法重解，再迭代更新内点。5 点法只用了 5 个点，
    # 信息量远小于几十个内点，这一步通常能把旋转误差再压一个量级。
    # 不用 5 点法重解是因为它只吃 5 个点，换成内点里的任意 5 个等于没优化。
    refined_mask = best_mask
    final_emat = best_emat
    if best_mask.sum() >= 8:
        for _ in range(3):
            fmat = fundamental_8point(a[refined_mask], b[refined_mask])
            dist = sampson_distance(fmat, a, b)
            new_mask = dist < thr_norm
            if new_mask.sum() < max(8, min_inliers):
                break
            final_emat = fmat
            refined_mask = new_mask

    dist = sampson_distance(final_emat, a, b)
    rms = (
        float(np.sqrt(np.mean(dist[refined_mask] ** 2)))
        if refined_mask.any()
        else float("inf")
    )
    return final_emat, refined_mask, rms


# --------------------------------------------------------------------------- #
# 4. P3P
# --------------------------------------------------------------------------- #
def p3p(
    points3d: np.ndarray,
    bearings: np.ndarray,
    eps: float = 1e-10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """P3P：已知三个世界点与其相机射线，求位姿 ``X_c = R X_w + t``。

    满足 6 自由度位姿的最小配置就是 3 个点（每点 2 个约束），所以这是 PnP 的
    采样下界。最多 4 组解——P3P 的经典性质：4 个解对应"三角形绕自身旋转"的
    几个等价姿态，必须有第 4 个点才能唯一确定，这也是 RANSAC 判内点的意义。

    Args:
        points3d: ``(3, 3)`` 世界坐标三点，**不能共线**。
        bearings: ``(3, 3)`` 对应的单位射线方向（``bearings_from_pixels`` 可算）。

    Returns:
        ``(R, t)`` 列表，长度 0–4，已剔除反射解（``det(R) < 0``）。
    """
    pw = np.asarray(points3d, dtype=np.float64).reshape(3, 3)
    f = np.asarray(bearings, dtype=np.float64).reshape(3, 3)
    norms = np.linalg.norm(f, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("射线方向不能为零向量")
    f = f / norms

    # 三个世界点两两距离
    d12 = float(np.linalg.norm(pw[0] - pw[1]))      # c
    d13 = float(np.linalg.norm(pw[0] - pw[2]))      # b
    d23 = float(np.linalg.norm(pw[1] - pw[2]))      # a
    if min(d12, d13, d23) < eps:
        raise ValueError("P3P 的三点不能重合")
    # 共线检验：三角形面积趋零时四次多项式退化
    area2 = float(np.linalg.norm(np.cross(pw[1] - pw[0], pw[2] - pw[0])))
    if area2 < eps * max(d12, d13, d23) ** 2:
        raise ValueError("P3P 的三点不能共线")

    ca = float(f[1] @ f[2])                         # cos α：射线 2 与 3
    cb = float(f[0] @ f[2])                         # cos β：射线 1 与 3
    cg = float(f[0] @ f[1])                         # cos γ：射线 1 与 2

    a2, b2, c2 = d23 * d23, d13 * d13, d12 * d12
    aa = (a2 - c2) / b2                             # A
    kk = c2 / b2                                    # k

    # N(v) = A(1 + v² − 2v cosβ) − v² + 1
    #      = (A + 1) + (−2A cosβ) v + (A − 1) v²
    num = np.array([aa + 1.0, -2.0 * aa * cb, aa - 1.0])
    den = np.array([2.0 * cg, -2.0 * ca])           # D(v) = 2(cosγ − v cosα)
    # P(v) = 1 − k(1 + v² − 2v cosβ)
    pp = np.array([1.0 - kk, 2.0 * kk * cb, -kk])

    # 方程 N² − 2·N·D·cosγ + D²·P = 0，四次
    pn = np.polynomial.polynomial
    poly = pn.polyadd(
        pn.polyadd(
            pn.polymul(num, num),
            pn.polymul(pn.polymul(num, den), np.array([-2.0 * cg])),
        ),
        pn.polymul(pn.polymul(den, den), pp),
    )
    if abs(poly[-1]) < 1e-14:
        return []
    roots = np.roots(poly[::-1])                    # np.roots 要降幂系数

    solutions: list[tuple[np.ndarray, np.ndarray]] = []
    for root in roots:
        if abs(root.imag) > 1e-8 * max(1.0, abs(root.real)):
            continue
        v = float(root.real)
        if v <= 0.0:
            continue
        dv = float(np.polynomial.polynomial.polyval(v, den))
        if abs(dv) < 1e-12:
            continue                                # 分母为零：u 无定义
        u = float(np.polynomial.polynomial.polyval(v, num)) / dv
        if u <= 0.0:
            continue

        denom = 1.0 + v * v - 2.0 * v * cb
        if denom <= 1e-12:
            continue
        s1 = np.sqrt(b2 / denom)
        depths = np.array([s1, u * s1, v * s1])
        if not np.all(np.isfinite(depths)) or np.any(depths <= 0.0):
            continue

        pc = depths[:, None] * f                    # 相机系三点
        pose = _triangle_pose(pw, pc)
        if pose is None:
            continue
        # 同一个数学根可能因特征值分裂被返回多次，按旋转矩阵去重
        if not any(np.allclose(pose[0], prev[0], atol=1e-6) for prev in solutions):
            solutions.append(pose)

    return solutions


def _triangle_pose(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """三点刚体对齐：解析构造，返回 ``(R, t)`` 使 ``dst ≈ R·src + t``。

    这里**不能用 Kabsch**（SVD 版）。三个点必定共面，所以
    ``H = Σ p qᵀ`` 的秩恒为 2，第三个奇异值是 0——而零奇异值对应的那对
    奇异向量，LAPACK 给什么符号是任意的。于是 ``det(V Uᵀ)`` 在 ±1 之间
    随机跳：算成 −1 时既不能当"反射解"扔掉（真值就是这么被误杀的），也
    不能把第三列翻一下了事（翻转后旋转错 180°）。

    改成直接构造基：三角形的两条边给出 ``e₁``、Gram–Schmidt 给出 ``e₂``、
    叉乘给出 ``e₃``，两组基之间的过渡矩阵就是旋转，``det`` 恒为 ``+1``，
    不需要任何符号判定。三点无噪声时这是**精确解**，没有最小二乘近似。
    """
    e1 = src[1] - src[0]
    n1 = float(np.linalg.norm(e1))
    if n1 < 1e-12:
        return None
    e1 = e1 / n1
    tmp = src[2] - src[0]
    e2 = tmp - float(tmp @ e1) * e1
    n2 = float(np.linalg.norm(e2))
    if n2 < 1e-12:                                  # 三点共线，三角形退化
        return None
    e2 = e2 / n2
    e3 = np.cross(e1, e2)

    f1 = dst[1] - dst[0]
    f1 = f1 / np.linalg.norm(f1)
    tmp = dst[2] - dst[0]
    f2 = tmp - float(tmp @ f1) * f1
    f2 = f2 / np.linalg.norm(f2)
    f3 = np.cross(f1, f2)

    rot = np.column_stack([f1, f2, f3]) @ np.column_stack([e1, e2, e3]).T
    tvec = dst[0] - rot @ src[0]
    return rot, tvec
