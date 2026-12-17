"""最小配置求解器：5 点法本质矩阵、P3P 透视位姿、EPnP（纯 NumPy）。

为什么需要这一层
----------------
``geometry.py`` 里的 ``fundamental_8point`` 与 ``pnp_dlt`` 都是**线性**方法：
把非线性约束扔掉（8 点法不求秩 2，DLT 不求正交），解完再投影回去。好处是
一行 SVD 就完事，坏处有两个，而且第二个更致命：

1. **精度**：代数误差 ≠ 几何误差，噪声下差几度（见 ``pose_estimate`` 的对照）。
2. **采样成本**：RANSAC 的迭代次数是 ``N = log(1−p) / log(1−wᵏ)``，``k`` 是
   采样点数。8 点法 ``k=8``、6 点 DLT ``k=6``，内点率 ``w`` 一低，``wᵏ``
   就掉到地板上：

   ======  ==========  ==========  ==========  ==========  ==========  ====================
   内点率   8 点法      6 点 DLT    5 点法      4 点 EPnP   3 点 P3P    2 点（已知轴，w²）
   ======  ==========  ==========  ==========  ==========  ==========  ====================
   0.90    13 次       10 次        8 次        7 次        6 次        5 次
   0.70    117 次      56 次        38 次       26 次       17 次       11 次
   0.50    1765 次     439 次       218 次      107 次      52 次       25 次
   0.30    10.5 万次   9473 次      2840 次     850 次      253 次      74 次
   0.20    270 万次    10.8 万次    2.2 万次    4314 次     861 次      170 次
   ======  ==========  ==========  ==========  ==========  ==========  ====================

   也就是说：内点率 30% 时 8 点法要约 10 万次采样才能保证 99.9% 至少抽到
   一组全内点，6 点 DLT 约 9.5 千次，5 点法 2.8 千次，P3P 只要 253 次。
   这不是"优化"，而是"从跑不动变成跑得动"。

最小配置点数的下限由**自由度**决定：本质矩阵去掉尺度后 5 自由度，所以 5 点
刚好；位姿 6 自由度，每个点给 2 个约束，所以 3 点刚好。恰好在最小配置上求解
就得面对**多项式方程组**，不能再靠线性化绕过去——这是前两个求解器的内容。
第三个求解器 EPnP 走的是另一条路：它 4 点起、复杂度 O(n)，用 4 个虚拟控制点
把全部对应点压进一个 12 列的线性系统，主要价值是内点够多时用全点平均噪声。
第四个求解器 gP3P 把 P3P 推广到**广义相机**：每条观测射线有自己的原点 `o_i`
与方向 `d_i`（多相机 rig、全景相机），模型 ``R X_i + t = o_i + s_i d_i``；三个
距离约束仍是三个二次方程，消元到 8 次一元多项式，最多 8 组解。
第五个求解器 ``pnp_known_axis`` 走的是**先验**这条路：已知旋转轴（IMU 的重力
方向、地平面法向等）时，旋转只剩 1 个自由度（绕该轴的转角），位姿从 6 自由度
降到 4 自由度，2 个点给 4 个方程就够了（``w²``）；代价是模型把先验当硬约束，
先验偏了多少，位姿就偏多少。

各求解器的数学
--------------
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
每个根回代出 ``(s₁, s₂, s₃)``，得到相机系三点；再用三角形两条边构造正交基
做三点刚体对齐（不能用 Kabsch，三点共面时第三个奇异向量符号随机）。

**EPnP（Lepetit 2009）**：取点云质心与散布矩阵三个主轴，构造 4 个虚拟控制点
``c₁..c₄``（世界坐标与两两距离事先已知），每个点的重心坐标 ``α_i`` 与位姿无关。
4 个控制点在相机系的坐标是 12 个未知量，每个对应点提供 2 个线性投影方程，
组成 ``2n×12`` 的齐次系统 ``M c = 0``；取最小 4 个右奇异向量 ``v^(1..4)`` 作
零空间基底，写 ``c = β₁v^(1)+…+β₄v^(4)``。控制点的 6 对距离给出 6 个关于 β
的二次方程，先用 10 个二次单项式 ``β_iβ_j`` 线性化求几组近似初值，再用
4 维阻尼 Gauss–Newton 批量精化；最后对 ``±β`` 各做一次四点 Kabsch 对齐
（强制 ``det=+1``，反射侧会被对齐残差过滤），按全体点重投影 RMS 排序返回。

**已知旋转轴的 2 点 PnP（P2P）**：先验写成 ``R w = c``（世界方向 ``w`` 在相机系
里指向 ``c``），把旋转分解为 ``R = Rot(c,θ) R0``（``R0`` 把 ``w`` 转到 ``c``），
未知量只剩转角 ``θ`` 与平移 ``t``。记 ``Y_i = R0 X_i``，两点观测满足

.. math::

    s_0 d_0 - s_1 d_1 = \\mathrm{Rot}(c,\\theta)(Y_0 - Y_1)

向 ``c`` 投影（旋转不改变 ``c`` 分量）得到深度的**线性方程**
``(c·d_0) s_0 − (c·d_1) s_1 = c·(Y_0 − Y_1)``，取模得到深度的二次方程
``s_0²+s_1²−2(d_0·d_1)s_0s_1 = ‖Y_0−Y_1‖²``；消元得 ≤2 个正深度解，再由
``s_0d_0 − s_1d_1`` 去掉 ``c`` 分量后的方向定出 ``θ = atan2(q·(c×p), q·p)``。
先验若被误用（比如倾斜角错 2°），模型里没有别的自由度能吸收它，误差就按 1:1
进到位姿——这是它和"用先验做消歧的 P3P"的本质区别。

各函数的分工
------------
=========================  ================================================
多项式工具（内部）          ``_poly_mul`` ``_poly_matmul`` ``_poly_det``
5 点法                      ``normalize_observations`` ``essential_5point``
                            ``ransac_essential_5point``
P3P                         ``p3p`` ``bearings_from_pixels``
EPnP                        ``epnp``（4 个控制点 + 零空间 + 批量 GN，O(n)）
广义相机 P3P                ``gp3p``（非共点射线：消元到 8 次一元多项式 + 三角对齐）
                            ``gpnp_refine`` ``gpnp_ransac``（3 点采样 + 垂距内点）
已知旋转轴 P2P              ``pnp_known_axis``（2 点 + 先验 ``R w = c``，二次方程）
                            ``pnp_known_axis_refine`` ``pnp_known_axis_ransac``
=========================  ================================================
"""

from __future__ import annotations

import numpy as np

from .geometry import _adaptive_iters, _levenberg_marquardt, rodrigues, rot_to_rvec

__all__ = [
    "normalize_observations",
    "bearings_from_pixels",
    "essential_5point",
    "ransac_essential_5point",
    "p3p",
    "epnp",
    "gp3p",
    "gpnp_refine",
    "gpnp_ransac",
    "pnp_known_axis",
    "pnp_known_axis_refine",
    "pnp_known_axis_ransac",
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


# --------------------------------------------------------------------------- #
# 5. EPnP：4 个控制点 + O(n) 的 PnP
# --------------------------------------------------------------------------- #
def epnp(
    points3d: np.ndarray,
    points2d: np.ndarray,
    k: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """EPnP（Lepetit et al. 2009）：**4 点起、复杂度 O(n)** 的 PnP。

    和 P3P 的关系：P3P 是 3 点恰好解出 6 自由度位姿（最多 4 组解，每点都要
    参与多项式运算）；EPnP 把已知三维点先"压缩"到 4 个虚拟控制点上——
    世界坐标下控制点的位置与两两距离都是**事先已知**的，未知量只剩 4 个控制点
    在相机系下的坐标（12 个），每个对应点给 2 个线性投影方程。因为控制点之间
    的 6 个距离不随相机运动改变，解完线性方程后用这 6 个距离约束把解从
    零空间里挑出来即可。整个过程只对 12 列的矩阵做一次 SVD，与点数 n 无关，
    所以从 4 个点到上千个点，单次求解耗时几乎一样。

    四个控制点怎么来
    ----------------
    取点云质心 ``c₁``，再取散布矩阵的三个主轴方向 ``v₁,v₂,v₃``，令
    ``c_{j+1} = c₁ + s_j·v_j``（``s_j`` 为该方向标准差）。质心精确落在点的
    中心，四个控制点张成一个四面体；每个点的重心坐标
    ``α_i``（`Σ_j α_ij c_j = p_i, Σ_j α_ij = 1`）在 EPnP 里是常量，不随位姿变。

    零空间与 β
    ----------
    记 4 个控制点的相机坐标为 12 维向量 ``c``，则 ``M c = 0``（M 是 2n×12）。
    取 M 最小的 4 个右奇异向量 ``v^(1..4)``，写成 ``c = β₁v^(1)+…+β₄v^(4)``。
    6 对控制点距离给出 6 个关于 β 的二次方程
    ``‖(B_j−B_l)β‖² = ‖c_j^w−c_l^w‖²``。本实现先用二次单项式 ``β_iβ_j``
    把方程线性化求几组近似初值，再用阻尼 Gauss–Newton 精化，得到候选 β。

    两个必须保留的细节
    ------------------
    1. **±β 都要试**：M c = 0 与距离约束在 c → −c 下都不变，所以 β 与 −β
       给出同一组距离残差；但点云绕相机中心反演是 det=−1 的反射，只有其中
       一个符号经 Kabsch 对齐（强制 det=+1）后才是真位姿，另一个符号只能勉强
       拼出一个错旋转。本实现在对齐阶段对 ±β 各做一次 Kabsch 并按重投影误差
       排序，而不是在 β 阶段就把符号定死。
    2. **对齐残差过滤**：Kabsch 对齐后的控制点残差相对点云尺度超过阈值说明
       这个 β 根本不是一个刚体变换的相机系坐标（例如上面那个错误符号），
       直接丢弃，避免给 RANSAC 递一个"恰好有点在相机前"的假候选。

    为什么不用 4 点就完事
    --------------------
    4 点时 M 是 8×12，零空间恰好 4 维，等价于最小配置，所以同样有多解；
    n 越大，M 多出的行把零空间压得越窄，β 越唯一、噪声平均得越好。
    这正是它相对 P3P 的价值：**用 4 个点采样（比 3 点更抗噪、更少退化），
    又用全部 n 个点解同一个线性系统（比只用 4 个点准确得多）**。

    Args:
        points3d: ``(N, 3)`` 世界点，``N ≥ 4``。
        points2d: ``(N, 2)`` 像素坐标。
        k: ``3×3`` 内参。``None`` 时 ``points2d`` 按归一化相机坐标处理。

    Returns:
        候选 ``(R, t)`` 列表，按**全体点的重投影 RMS** 升序；通常只有 1 个，
        噪声大或 4 点最小配置时可能多个。

    Raises:
        ValueError: 点数不足 4、数量不匹配，或点云完全退化（全部重合）。
    """
    x = np.asarray(points3d, dtype=np.float64)
    uv_full = np.asarray(points2d, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("三维点形状应为 (N, 3)")
    if uv_full.ndim != 2 or uv_full.shape[1] < 2:
        raise ValueError("像素点形状应为 (N, 2)")
    x = x.reshape(-1, 3)
    uv_pix = uv_full[:, :2]
    if x.shape[0] != uv_pix.shape[0]:
        raise ValueError("三维点与像素点数量不一致")
    n = x.shape[0]
    if n < 4:
        raise ValueError("EPnP 至少需要 4 个点")
    uv = normalize_observations(uv_pix, k)

    # ---- 1. 控制点（世界系）：质心 + 三个主轴 ----
    center = x.mean(axis=0)
    centered = x - center
    cov = centered.T @ centered / n
    eigvals, eigvecs = np.linalg.eigh(cov)           # eigh 返回升序
    eigvals = eigvals[::-1]
    axes = eigvecs[:, ::-1].T                        # (3, 3) 每行一个主轴
    sig = np.sqrt(np.maximum(eigvals, 0.0))
    if sig[0] < 1e-12:
        raise ValueError("EPnP 退化：所有三维点重合")
    # 共面点（标定板、桌面）的第三个特征值为 0。取一个 5% 的托底尺度，
    # 保证控制点四面体不退化（Kabsch 才能稳定判 det），而点的重心坐标
    # 在第四个控制点上接近 0，不会引入虚假信息。
    sig = np.maximum(sig, 0.05 * sig[0])
    ctrl_w = np.vstack([center] + [center + sig[i] * axes[i] for i in range(3)])

    # ---- 2. 重心坐标 α（n×4），与位姿无关，算一次 ----
    basis_w = (ctrl_w[1:] - ctrl_w[0]).T             # 3×3，列是 c₂−c₁, c₃−c₁, c₄−c₁
    lam = np.linalg.solve(basis_w, centered.T).T     # (n, 3)
    alpha = np.column_stack([1.0 - lam.sum(axis=1), lam])

    # ---- 3. 线性系统 M·c = 0（2n×12） ----
    # 未知量排列：[c₁x,c₁y,c₁z, c₂x,…,c₄z]。
    # 投影方程：Σ_j α_ij c_jx − u_i Σ_j α_ij c_jz = 0（y 同理）。
    m_mat = np.zeros((2 * n, 12), dtype=np.float64)
    for j in range(4):
        aj = alpha[:, j]
        m_mat[0::2, 3 * j] = aj
        m_mat[0::2, 3 * j + 2] = -uv[:, 0] * aj
        m_mat[1::2, 3 * j + 1] = aj
        m_mat[1::2, 3 * j + 2] = -uv[:, 1] * aj
    # 注意 full_matrices：n≥6 时 2n≥12，关掉它避免生成 (2n)×(2n) 的左奇异矩阵
    # （n=1000 默认要好几秒、内存也撑爆）；但 n=4/5 时 2n<12，零空间那 12−2n 维
    # 只存在于补全后的右奇异矩阵里，此时必须保留 full_matrices=True 才有 12 行 vt。
    _u, _s, vt = np.linalg.svd(m_mat, full_matrices=(2 * n < 12))
    # 最小奇异值在前：无噪声且 n≥6 时第一列就是真解方向，后三列是零空间残余
    basis = vt[-4:][::-1].T                          # (12, 4)
    blocks = [basis[3 * j : 3 * j + 3, :] for j in range(4)]   # 每个控制点 3×4

    # ---- 4. 6 个距离约束：βᵀ Q_p β = d_p² ----
    pairs = [(j, l) for j in range(4) for l in range(j + 1, 4)]
    qs = np.empty((6, 4, 4), dtype=np.float64)
    d2 = np.empty(6, dtype=np.float64)
    for p, (j, l) in enumerate(pairs):
        diff = blocks[j] - blocks[l]
        qs[p] = diff.T @ diff
        d = float(np.linalg.norm(ctrl_w[j] - ctrl_w[l]))
        d2[p] = d * d

    inv_d2 = 1.0 / d2
    two_inv_d2 = 2.0 * inv_d2

    def _residuals_batch(beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """批量相对距离残差与雅可比。

        ``beta`` 形状 ``(S, 4)``，返回 ``val (S, 6)`` 与 ``jac (S, 6, 4)``：
        ``r_p = βᵀQ_pβ/d_p² − 1``，``∂r_p/∂β = 2Q_pβ/d_p²``。
        """
        quad = np.einsum("pij,sj->spi", qs, beta)     # (S, 6, 4) = Q_p·β_s
        val = np.einsum("spi,si->sp", quad, beta) * inv_d2[None, :] - 1.0
        jac = quad * two_inv_d2[None, :, None]
        return val, jac

    def _refine_betas(beta0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """批量阻尼 Gauss–Newton：所有初值并排迭代，避免几十次 Python 循环。

        每个初值独立维护自己的阻尼系数 ``lam``：某一步让残差下降就接受并
        缩小阻尼，否则拒绝并放大阻尼。四维法方程只有 4×4，用一次
        ``np.linalg.solve`` 批量解掉 S 个线性系统。
        """
        beta = np.array(beta0, dtype=np.float64, copy=True)   # (S, 4)
        s_count = beta.shape[0]
        lam = np.full(s_count, 1e-3)
        val, jac = _residuals_batch(beta)
        cost = np.sum(val * val, axis=1)
        active = np.ones(s_count, dtype=bool)
        stall = np.zeros(s_count, dtype=np.intp)          # 连续被拒次数
        eye_idx = np.arange(4)
        for _ in range(15):
            if not active.any():
                break
            idx = np.nonzero(active)[0]
            j = jac[idx]                                  # (m, 6, 4)
            v = val[idx]                                  # (m, 6)
            jtj = np.einsum("spi,spj->sij", j, j)        # (m, 4, 4)
            g = np.einsum("spi,sp->si", j, v)            # (m, 4)
            reg = jtj.copy()
            # 对角阻尼按 JᵀJ 的对角量级缩放（Marquardt），β 各分量量级差大时也稳
            diag = np.maximum(np.einsum("sii->si", jtj), 1e-18)
            reg[:, eye_idx, eye_idx] += lam[idx, None] * diag
            try:
                step = np.linalg.solve(reg, -g[..., None])[..., 0]
            except np.linalg.LinAlgError:
                # 极端退化时逐项注释掉无法求解的，继续跑其余的
                step = np.zeros_like(g)
                for t in range(idx.size):
                    try:
                        step[t] = np.linalg.solve(reg[t], -g[t])
                    except np.linalg.LinAlgError:
                        step[t] = 0.0
            trial = beta[idx] + step
            tv, tj = _residuals_batch(trial)
            tc = np.sum(tv * tv, axis=1)
            accept = tc < cost[idx]
            acc_idx = idx[accept]
            beta[acc_idx] = trial[accept]
            val[acc_idx] = tv[accept]
            jac[acc_idx] = tj[accept]
            cost[acc_idx] = tc[accept]
            step_norm = np.sqrt(np.sum(step * step, axis=1))
            beta_norm = np.sqrt(np.sum(beta[idx] * beta[idx], axis=1))
            converged = accept & (step_norm < 1e-9 * (1.0 + beta_norm))
            lam[acc_idx] = np.maximum(lam[acc_idx] * 0.3, 1e-12)
            stall[acc_idx] = 0
            rej_idx = idx[~accept]
            lam[rej_idx] *= 10.0
            stall[rej_idx] += 1
            # 连续 5 次都降不下去 → 已在局部极小附近，停止浪费迭代
            active[rej_idx[stall[rej_idx] >= 5]] = False
            active[acc_idx[converged[accept]]] = False
        return beta, cost

    # ---- 5. 初值：把 10 个二次单项式 β_iβ_j 线性化 ----
    # 6 个方程对 10 个二次单项式欠定，不能直接定出 β。这里照 EPnP 的标准
    # 做法：先在"假设 β_m 与其余变量相乘"的 4 维子空间上求最小二乘近似
    #   L[:, (m,0)…(m,3)] · b ≈ d²  ⇒  β_m² = b_m,  β_j = b_j / β_m
    # 对 m=0..3 各做一次，再补上只用两个变量的近似（β_a,β_b，其余为 0）。
    # 这些初值结构上贴近真实 β；若只用"最小范数解取最大特征向量"作初值，
    # 本仓库实测会落进残差 1e3 的坏极小值。
    mono_pairs = [(a, b) for a in range(4) for b in range(a, 4)]
    mono_index = {pair: idx for idx, pair in enumerate(mono_pairs)}
    l_mat = np.zeros((6, 10), dtype=np.float64)
    for p in range(6):
        q = qs[p]
        for m, (a, b) in enumerate(mono_pairs):
            l_mat[p, m] = q[a, a] if a == b else 2.0 * q[a, b]

    starts: list[np.ndarray] = []

    def _add_start(beta0: np.ndarray) -> None:
        if np.all(np.isfinite(beta0)) and float(np.linalg.norm(beta0)) > 1e-12:
            starts.append(beta0)

    for m in range(4):
        cols = [mono_index[(min(m, j), max(m, j))] for j in range(4)]
        b4, *_ = np.linalg.lstsq(l_mat[:, cols], d2, rcond=None)
        # 近似解允许 b4[m] 为负（最小二乘近似在噪声下不保证正定），取绝对值
        # 开根；正负号交给第 6 步分别试。只跳过硬零（那一维根本不可观）。
        if abs(float(b4[m])) < 1e-12:
            continue
        s = np.sqrt(abs(float(b4[m])))
        beta0 = np.zeros(4, dtype=np.float64)
        beta0[m] = s
        for j in range(4):
            if j != m:
                beta0[j] = b4[j] / s
        _add_start(beta0)
    for a in range(4):
        for b in range(a + 1, 4):
            cols = [mono_index[(a, a)], mono_index[(a, b)], mono_index[(b, b)]]
            b3, *_ = np.linalg.lstsq(l_mat[:, cols], d2, rcond=None)
            sa, sb = float(np.sqrt(abs(b3[0]))), float(np.sqrt(abs(b3[2])))
            if sa < 1e-12 or sb < 1e-12:
                continue
            if b3[1] < 0.0:
                sa = -sa
            beta0 = np.zeros(4, dtype=np.float64)
            beta0[a] = sa
            beta0[b] = sb
            _add_start(beta0)
    # 再补一组与具体数值无关的"均衡方向"（4 阶 Hadamard 的 4 行），按最优尺度
    # 缩放。上面两组初值都建立在"某个 β_m 主导"的假设上，当 4 点最小配置下
    # 四个分量都很显著（真实情况）时可能全部落进错误盆地；这 4 个方向是纯
    # 几何上的兜底，不做任何分量主导假设。
    for row in (
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([1.0, -1.0, 1.0, -1.0]),
        np.array([1.0, 1.0, -1.0, -1.0]),
        np.array([1.0, -1.0, -1.0, 1.0]),
    ):
        u = row / 2.0
        a_p = np.einsum("i,pij,j->p", u, qs, u)
        if float(np.mean(a_p)) <= 1e-15:
            continue
        scale = float(np.sqrt(np.mean(d2) / np.mean(a_p)))
        _add_start(scale * u)

    # 批量精化所有初值，再合并收敛到同一方向的解
    beta_sols: list[tuple[np.ndarray, float]] = []
    starts_arr = np.array([b0 for b0 in starts if np.all(np.isfinite(b0))], dtype=np.float64)
    if starts_arr.size:
        beta_all, cost_all = _refine_betas(starts_arr)
        for k in np.argsort(cost_all):
            beta = beta_all[k]
            cost = float(cost_all[k])
            nd = float(np.sqrt(beta @ beta))
            if not np.all(np.isfinite(beta)) or nd < 1e-12:
                continue
            duplicate = False
            for prev, _c in beta_sols:
                cos = abs(float(beta @ prev)) / (nd * float(np.sqrt(prev @ prev)))
                if cos > 1.0 - 1e-8:
                    duplicate = True
                    break
            if not duplicate:
                beta_sols.append((beta, cost))

    # 只保留距离约束残差在最优点附近的解：无噪声时真解 cost ~ 1e-28，
    # 其余局部极小值动辄 1e-1 —— 它们满足 Kabsch 的几何过滤，但重投影
    # 达几百像素，作为候选只会拖慢 RANSAC 打分。留 100 倍余量给多解歧义。
    if beta_sols:
        best_cost = beta_sols[0][1]
        cutoff = max(best_cost * 100.0, best_cost + 1e-8)
        beta_sols = [item for item in beta_sols if item[1] <= cutoff]

    # ---- 6. β → 控制点相机坐标 → Kabsch → (R, t) ----
    if not beta_sols:
        return []
    ctrl_scale = float(np.sqrt(np.mean(np.sum((ctrl_w - center) ** 2, axis=1))))
    block_arr = np.stack(blocks, axis=0)                  # (4, 3, 4)
    # 每个 β 方向都试 + 与 − 两个符号：目标函数在 β→−β 下不变（M c = 0 与距离
    # 约束都齐次），但 Kabsch 强制 det = +1，只有一侧能对齐成真正的刚体变换
    betas = np.array([b for b, _c in beta_sols], dtype=np.float64)
    betas = np.vstack([betas, -betas])                    # (S, 4)
    ctrl_c = np.einsum("jab,kb->kja", block_arr, betas)   # (S, 4, 3)

    # 批量 Kabsch（一次对 S 个 3×3 协方差做 SVD），避免逐候选做 Python 循环
    mu_w = ctrl_w.mean(axis=0)
    hs = ctrl_w - mu_w                                    # (4, 3)
    mu_c = ctrl_c.mean(axis=1)                            # (S, 3)
    hd = ctrl_c - mu_c[:, None, :]                        # (S, 4, 3)
    h_mat = np.einsum("ia,sib->sab", hs, hd)              # (S, 3, 3) = hsᵀ·hd
    u_svd, _sv, vt_svd = np.linalg.svd(h_mat)
    det = np.linalg.det(np.matmul(vt_svd.transpose(0, 2, 1), u_svd.transpose(0, 2, 1)))
    det_sign = np.where(det < 0.0, -1.0, 1.0)             # 强制 det(R) = +1
    dmat = np.zeros_like(h_mat)
    dmat[:, 0, 0] = 1.0
    dmat[:, 1, 1] = 1.0
    dmat[:, 2, 2] = det_sign
    rot_all = vt_svd.transpose(0, 2, 1) @ dmat @ u_svd.transpose(0, 2, 1)   # (S, 3, 3)
    t_all = mu_c - np.einsum("sab,b->sa", rot_all, mu_w)                    # (S, 3)

    # 过滤 1：对齐残差。反射侧（错符号）的 Kabsch 对不上，残差是点云尺度量级
    aligned = ctrl_w @ rot_all.transpose(0, 2, 1) + t_all[:, None, :]      # (S, 4, 3)
    align_rms = np.sqrt(np.mean(np.sum((aligned - ctrl_c) ** 2, axis=2), axis=1))
    keep = align_rms <= 0.2 * ctrl_scale

    # 过滤 2：全体点必须在相机前方；顺便批量算出每个候选的重投影 RMS 供排序
    # 用 matmul（BLAS 批处理）而不是 einsum：n=1000 时前者快一个数量级
    xc_all = x @ rot_all.transpose(0, 2, 1) + t_all[:, None, :]           # (S, n, 3)
    depth_ok = np.all(xc_all[..., 2] > 1e-9, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pred_all = xc_all[..., :2] / xc_all[..., 2:3]
        rms_all = np.sqrt(np.mean(np.sum((pred_all - uv[None, :, :]) ** 2, axis=2), axis=1))
    keep &= depth_ok & np.isfinite(rms_all)

    poses_with_rms: list[tuple[np.ndarray, np.ndarray, float]] = []
    for s_idx in np.nonzero(keep)[0]:
        rot = rot_all[s_idx]
        tvec = t_all[s_idx]
        duplicate = False
        for prev_rot, prev_t, _prev_rms in poses_with_rms:
            if (
                float(np.linalg.norm(rot - prev_rot)) < 1e-6
                and float(np.linalg.norm(tvec - prev_t)) < 1e-6 * (1.0 + ctrl_scale)
            ):
                duplicate = True
                break
        if not duplicate:
            poses_with_rms.append((rot, tvec, float(rms_all[s_idx])))

    poses_with_rms.sort(key=lambda item: item[2])
    return [(rot, tvec) for rot, tvec, _rms in poses_with_rms]


# --------------------------------------------------------------------------- #
# 6. 广义相机 P3P（gP3P）：每条观测自带射线原点与方向
# --------------------------------------------------------------------------- #
# 一元多项式在 s0 上的系数（升幂排列）：a[0] + a[1] s0 + a[2] s0² + ...
def _upoly_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=np.float64)
    out[: len(a)] += a
    out[: len(b)] += b
    return out


def _upoly_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _upoly_add(a, -np.asarray(b, dtype=np.float64))


def _upoly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.convolve(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))


def _pair_mul(
    x: tuple[np.ndarray, np.ndarray],
    y: tuple[np.ndarray, np.ndarray],
    q1: np.ndarray,
    q0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """在商环 ``R[s0][s1]/(s1² + q1(s0)s1 + q0(s0))`` 里做乘法。

    元素写成 ``x0(s0) + x1(s0)·s1``（每个分量都是 s0 的多项式，升幂排列）。
    乘积里出现 ``s1²`` 时用关系 ``s1² = −q1·s1 − q0`` 消掉，结果仍是一次。
    """
    a0, a1 = x
    b0, b1 = y
    c0 = _upoly_mul(a0, b0)
    c1 = _upoly_add(_upoly_mul(a0, b1), _upoly_mul(a1, b0))
    c2 = _upoly_mul(a1, b1)
    c0 = _upoly_sub(c0, _upoly_mul(c2, q0))
    c1 = _upoly_sub(c1, _upoly_mul(c2, q1))
    return c0, c1


def _upoly_eval(p: np.ndarray, x: float) -> float:
    """升幂系数多项式在 x 处的值（Horner）。"""
    acc = 0.0
    for c in p[::-1]:
        acc = acc * x + float(c)
    return acc


def gp3p(
    points3d: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    eps: float = 1e-10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """广义相机 P3P（gP3P）：3 个世界点 + 3 条**非共点**射线，求 rig 位姿。

    普通相机的主光线都交于唯一光心，观测只能表示成方向 `f_i`（原点是 0）。
    多相机 rig / 全景 / 镜像相机不同：每条观测射线有自己的**原点** `o_i` 与方向 `d_i`，
    模型变成

    .. math::

        R X_i + t = o_i + s_i d_i,\\qquad s_i>0

    未知量是位姿 6 自由度 + 三个深度 `s_1,s_2,s_3`；每点给 3 个方程，共 9 个。
    对每个 `i,j` 要求相机系三点 `c_i=o_i+s_i d_i` 之间的距离等于世界系距离，
    得到 3 个关于 `s_i` 的二次方程（每个只有 `s_i²+s_j²`、交叉项 `s_i s_j`、
    线性项与常数项）：

    .. math::

        s_i^2+s_j^2-2(d_i\\cdot d_j)s_i s_j
        +2(v_{ij}\\cdot d_i)s_i-2(v_{ij}\\cdot d_j)s_j
        +\\|v_{ij}\\|^2-\\|X_i-X_j\\|^2=0,\\qquad v_{ij}=o_i-o_j

    三个二次方程在三维空间里按 Bezout 最多 8 组解。本实现的消元链条：

    1. `E_{01}` 对 `s_1` 是首一的：`s_1² = −q1(s0)s1 − q0(s0)`，用来把一切多项式
       化到 `s0` 的多项式 + `s1` 一次的商环里；
    2. `E_{02} − E_{12}` 消去 `s_2²` 后对 `s_2` 是线性的：`D s_2 + N = 0`；
    3. 把 `s_2 = −N/D` 代回 `E_{02}` 并清分母，得到 `P4(s0,s1)`；把它按第 1 步的
       关系约成 `A(s0) s1 + B(s0)`；
    4. `A s1 + B = 0` 与 `E_{01}` 有公共根的条件是结式
       `B² − q1·A·B + q0·A² = 0`，这是只含 `s0` 的一元多项式（≤ 8 次）；
    5. 每个实根回代求 `s1`、`s2`，Newton 精化 3 个二次方程，要求深度全为正；
       再由 `c_i = o_i + s_i d_i` 与 `_triangle_pose` 做三点刚体对齐得到 `(R,t)`。

    和 `p3p` 的关系：所有 `o_i` 相同时退化为普通 P3P（最多 4 个正深度解）。
    每个深度解都给出一个位姿，所以一次求解最多 8 个候选（实测正深度解 1~6 个），
    仍然需要第 4 个点 / RANSAC 打分消歧。

    Args:
        points3d: ``(3, 3)`` 世界坐标三点，不能共线。
        origins: ``(3, 3)`` 三条射线在相机 rig 坐标系下的原点（同一普通相机填全 0）。
        directions: ``(3, 3)`` 射线方向（任意非零向量，内部归一化）。

    Returns:
        ``(R, t)`` 列表，长度 0–8（只保留正深度、残差通过且去重后的解）。

    Raises:
        ValueError: 形状不对、射线方向为零、世界点重合或共线。
    """
    pw = np.asarray(points3d, dtype=np.float64).reshape(3, 3)
    oo = np.asarray(origins, dtype=np.float64).reshape(3, 3)
    dd = np.asarray(directions, dtype=np.float64).reshape(3, 3)
    if not (np.all(np.isfinite(pw)) and np.all(np.isfinite(oo)) and np.all(np.isfinite(dd))):
        raise ValueError("输入包含非有限值")
    dn = np.linalg.norm(dd, axis=1, keepdims=True)
    if np.any(dn < 1e-12):
        raise ValueError("射线方向不能为零向量")
    d = dd / dn

    # 与 p3p 相同的非退化检查：三点不能重合、不能共线
    d01 = float(np.linalg.norm(pw[0] - pw[1]))
    d02 = float(np.linalg.norm(pw[0] - pw[2]))
    d12 = float(np.linalg.norm(pw[1] - pw[2]))
    if min(d01, d02, d12) < eps:
        raise ValueError("gP3P 的三个世界点不能重合")
    area2 = float(np.linalg.norm(np.cross(pw[1] - pw[0], pw[2] - pw[0])))
    if area2 < eps * max(d01, d02, d12) ** 2:
        raise ValueError("gP3P 的三个世界点不能共线")

    # 数值尺度：把世界点与射线原点同除 L，深度变量按同一比例缩放，方程系数回到 O(1)。
    # 否则大场景下 s0 的 8 次一元多项式系数跨十几个数量级，求根精度会明显下降。
    scale = (d01 + d02 + d12) / 3.0
    ps = pw / scale
    os_ = oo / scale

    # 三个二次方程的系数：对 (i,j)=(0,1),(0,2),(1,2)
    coeff: dict[tuple[int, int], dict[str, float]] = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        v = os_[i] - os_[j]
        coeff[(i, j)] = {
            "a": -2.0 * float(d[i] @ d[j]),
            "bi": 2.0 * float(v @ d[i]),
            "bj": -2.0 * float(v @ d[j]),
            "c": float(v @ v) - float(np.sum((ps[i] - ps[j]) ** 2)),
        }
    c01 = coeff[(0, 1)]
    c02 = coeff[(0, 2)]
    c12 = coeff[(1, 2)]

    # 第 1 步：E01 对 s1 首一：s1² + q1(s0) s1 + q0(s0) = 0
    # E01 = s0² + s1² + a01 s0 s1 + b0_01 s0 + b1_01 s1 + c01
    #     = s0² + (a01 s0 + b1_01) s1 + (s0² + b0_01 s0 + c01)
    q1 = np.array([c01["bj"], c01["a"]], dtype=np.float64)
    q0 = np.array([c01["c"], c01["bi"], 1.0], dtype=np.float64)

    # 第 2 步：E02 − E12 = D·s2 + N = 0
    # N = (s0² − s1²) + b0_02 s0 − b1_12 s1 + (c02 − c12)
    # 用 s1² = −q1 s1 − q0 换成 (N0 + N1·s1)
    n0 = _upoly_add(
        np.array([0.0, 0.0, 1.0]), np.array([c02["c"] - c12["c"], c02["bi"]], dtype=np.float64)
    )
    n0 = _upoly_add(n0, q0)
    n1 = _upoly_sub(q1, np.array([c12["bi"]], dtype=np.float64))
    n_pair = (n0, n1)
    # D = (a02 s0 + b2_02) − (a12 s1 + b2_12)
    d_pair = (
        np.array([c02["bj"] - c12["bj"], c02["a"]], dtype=np.float64),
        np.array([-c12["a"]], dtype=np.float64),
    )
    # E02 = s2² + L s2 + Q，其中 L=a02 s0 + b2_02，Q=s0² + b0_02 s0 + c02
    l_pair = (np.array([c02["bj"], c02["a"]], dtype=np.float64), np.zeros(1))
    q_pair = (np.array([c02["c"], c02["bi"], 1.0], dtype=np.float64), np.zeros(1))

    # 第 3 步：s2 = −N/D 代入 E02，乘 D²：N² − L N D + Q D² ≡ A(s0) s1 + B(s0) (mod E01)
    nn = _pair_mul(n_pair, n_pair, q1, q0)
    nd = _pair_mul(n_pair, d_pair, q1, q0)
    lnd = _pair_mul(l_pair, nd, q1, q0)
    dd_pair = _pair_mul(d_pair, d_pair, q1, q0)
    qdd = _pair_mul(q_pair, dd_pair, q1, q0)
    p_pair = (
        _upoly_sub(_upoly_add(nn[0], qdd[0]), lnd[0]),
        _upoly_sub(_upoly_add(nn[1], qdd[1]), lnd[1]),
    )
    a_poly, b_poly = p_pair[1], p_pair[0]

    # 第 4 步：结式 B² − q1 A B + q0 A² = 0（只含 s0）
    res_poly = _upoly_add(
        _upoly_sub(_upoly_mul(b_poly, b_poly), _upoly_mul(q1, _upoly_mul(a_poly, b_poly))),
        _upoly_mul(q0, _upoly_mul(a_poly, a_poly)),
    )
    max_c = float(np.max(np.abs(res_poly))) if res_poly.size else 0.0
    if not np.isfinite(max_c) or max_c < 1e-30:
        return []
    # 去掉高次端的零系数（退化配置下首项可能数值为 0）
    while res_poly.size > 1 and abs(res_poly[-1]) < 1e-12 * max_c:
        res_poly = res_poly[:-1]
    if res_poly.size < 2:
        return []
    roots = np.roots(res_poly[::-1])

    def residuals(s: np.ndarray) -> np.ndarray:
        out = np.empty(3, dtype=np.float64)
        for row, ((i, j), c) in enumerate(coeff.items()):
            out[row] = (
                s[i] ** 2
                + s[j] ** 2
                + c["a"] * s[i] * s[j]
                + c["bi"] * s[i]
                + c["bj"] * s[j]
                + c["c"]
            )
        return out

    solutions: list[tuple[np.ndarray, np.ndarray]] = []
    for root in roots:
        if abs(root.imag) > 1e-6 * max(1.0, abs(root.real)):
            continue
        s0 = float(root.real)
        av = _upoly_eval(a_poly, s0)
        bv = _upoly_eval(b_poly, s0)
        if abs(av) < 1e-10 * max(1.0, max_c):
            continue
        s1 = -bv / av
        nv = _upoly_eval(n0, s0) + _upoly_eval(n1, s0) * s1
        dv = _upoly_eval(d_pair[0], s0) + _upoly_eval(d_pair[1], s0) * s1
        if abs(dv) < 1e-12:
            continue
        s2 = -nv / dv
        s = np.array([s0, s1, s2], dtype=np.float64)
        if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
            continue
        # 回代验证 + 3 步 Newton 精化（把 ~1e-8 的求根误差压到机器精度）
        r0 = residuals(s)
        if float(np.linalg.norm(r0)) > 1e-3 * max(1.0, float(np.linalg.norm(s)) ** 2):
            continue
        for _ in range(4):
            jac = np.zeros((3, 3), dtype=np.float64)
            for row, ((i, j), c) in enumerate(coeff.items()):
                jac[row, i] = 2.0 * s[i] + c["a"] * s[j] + c["bi"]
                jac[row, j] = 2.0 * s[j] + c["a"] * s[i] + c["bj"]
            try:
                step = np.linalg.solve(jac, -residuals(s))
            except np.linalg.LinAlgError:
                break
            s = s + step
            if float(np.linalg.norm(step)) < 1e-14 * max(1.0, float(np.linalg.norm(s))):
                break
        if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
            continue
        if float(np.linalg.norm(residuals(s))) > 1e-8 * max(1.0, float(np.linalg.norm(s)) ** 2):
            continue
        if any(
            float(np.linalg.norm(s - prev_s)) < 1e-6 * max(1.0, float(np.linalg.norm(s)))
            for prev_s, _prev_pose in solutions
        ):
            continue

        # 相机系三点（仍在缩放坐标下）与三点刚体对齐；三点无噪声时这是精确解
        cam_pts = os_ + s[:, None] * d
        pose = _triangle_pose(ps, cam_pts)
        if pose is None:
            continue
        rot, tvec_scaled = pose
        tvec = tvec_scaled * scale
        # 验证对齐残差与正深度（数值上防退化根混入）
        align = ps @ rot.T + tvec_scaled
        if float(np.max(np.linalg.norm(align - cam_pts, axis=1))) > 1e-6 * max(
            1.0, float(np.linalg.norm(ps))
        ):
            continue
        if any(
            float(np.linalg.norm(rot - prev_rot)) < 1e-6
            and float(np.linalg.norm(tvec - prev_t)) < 1e-6 * max(1.0, scale)
            for prev_rot, prev_t in solutions
        ):
            continue
        solutions.append((rot, tvec))
    return solutions


def _ray_point_errors(
    rot: np.ndarray,
    tvec: np.ndarray,
    points3d: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """广义相机下每个点的重投影残差：点到观测射线的垂距与沿射线深度。

    ``q = R X + t`` 应在射线 ``o + s d`` 上：``v = q − o``，``s = v·d``，
    垂距是 ``‖v − s d‖``。深度 ``s`` 用于要求点在射线前方（s > 0）。
    """
    q = points3d @ rot.T + tvec
    v = q - origins
    depth = np.einsum("ij,ij->i", v, directions)
    perp = v - depth[:, None] * directions
    return np.linalg.norm(perp, axis=1), depth


def gpnp_refine(
    points3d: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    rot: np.ndarray,
    tvec: np.ndarray,
    iters: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """广义相机 PnP 的 LM 精化：最小化所有点到各自观测射线的垂距平方和。

    参数化与 ``pnp_refine`` 一致：``R = exp([θ]×)``，``t`` 加性更新；
    残差取三维向量 ``e_i = (I − d_i d_iᵀ)(R X_i + t − o_i)``（垂直于射线，
    只有两个独立分量）。用数值 Jacobian 通用 LM，点数上百时仍是毫秒级。

    Returns:
        ``(R, t, rms)``，rms 是内点上垂距的均方根。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    o = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / np.maximum(dn, 1e-12)
    if not (x.shape[0] == o.shape[0] == d.shape[0]):
        raise ValueError("points3d / origins / directions 数量不一致")
    proj = np.eye(3)[None, :, :] - d[:, :, None] * d[:, None, :]   # 每点 (I − ddᵀ)

    def residuals(params: np.ndarray) -> np.ndarray:
        rmat = rodrigues(params[:3])
        q = x @ rmat.T + params[3:6] - o
        return np.einsum("nij,nj->ni", proj, q).ravel()

    params = _levenberg_marquardt(
        residuals,
        np.concatenate([rot_to_rvec(rot), np.asarray(tvec, dtype=np.float64).reshape(3)]),
        iters=iters,
    )
    rot_out = rodrigues(params[:3])
    t_out = params[3:6].copy()
    e = residuals(params).reshape(-1, 3)
    rms = float(np.sqrt(np.mean(np.sum(e * e, axis=1))))
    return rot_out, t_out, rms


def gpnp_ransac(
    points3d: np.ndarray,
    origins: np.ndarray,
    directions: np.ndarray,
    threshold: float = 0.05,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: int = 0,
    min_inliers: int = 4,
    refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """广义相机 PnP 的 RANSAC：3 点 gP3P 采样 + 垂距内点判据 + LM 精化。

    每个对应是 (世界点 ``X_i``, 射线 ``o_i + s_i d_i``)，不要求所有射线共点。
    内点判据是**点到射线的垂距 < threshold**（与场景同单位）且沿射线深度为正。
    采样大小为 3，迭代次数按 ``w³`` 自适应。

    Returns:
        ``(R, t, inlier_mask, rms)``；找不到 ≥ min_inliers 的模型时返回零掩码与 inf。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    o = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    if x.shape[0] != o.shape[0] or x.shape[0] != d.shape[0]:
        raise ValueError("points3d / origins / directions 数量不一致")
    if threshold <= 0.0:
        raise ValueError("threshold 必须为正")
    if max_iters < 1 or min_inliers < 3:
        raise ValueError("max_iters 至少 1，min_inliers 至少 3")
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(dn < 1e-12):
        raise ValueError("射线方向不能为零向量")
    d = d / dn
    n = x.shape[0]
    if n < max(3, min_inliers):
        raise ValueError("gP3P RANSAC 至少需要 max(3, min_inliers) 个对应")

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_pose: tuple[np.ndarray, np.ndarray] | None = None

    iters = max_iters
    i = 0
    while i < iters and i < max_iters:
        idx = rng.choice(n, size=3, replace=False)
        try:
            poses = gp3p(x[idx], o[idx], d[idx])
        except ValueError:                       # 三点共线/重合等退化配置
            poses = []
        i += 1
        for rot, tvec in poses:
            err, depth = _ray_point_errors(rot, tvec, x, o, d)
            mask = (err < threshold) & (depth > 0.0)
            count = int(mask.sum())
            if count > best_count:
                best_count, best_mask, best_pose = count, mask, (rot, tvec)
                iters = _adaptive_iters(
                    count / n, sample_size=3, confidence=confidence, limit=max_iters
                )

    if best_pose is None or best_count < min_inliers:
        return np.eye(3), np.zeros(3), np.zeros(n, dtype=bool), float("inf")

    rot, tvec = best_pose
    if refine:
        rot, tvec, _rms = gpnp_refine(x[best_mask], o[best_mask], d[best_mask], rot, tvec)
    err, depth = _ray_point_errors(rot, tvec, x, o, d)
    mask = (err < threshold) & (depth > 0.0)
    # 内点集变了 → 用新内点再精化一次，让位姿与内点判据自洽
    if refine and mask.sum() >= min_inliers and not np.array_equal(mask, best_mask):
        rot, tvec, _rms = gpnp_refine(x[mask], o[mask], d[mask], rot, tvec)
        err, depth = _ray_point_errors(rot, tvec, x, o, d)
        mask = (err < threshold) & (depth > 0.0)
    if not mask.any():
        return rot, tvec, mask, float("inf")
    rms = float(np.sqrt(np.mean(err[mask] ** 2)))
    return rot, tvec, mask, rms


# --------------------------------------------------------------------------- #
# 7. 已知旋转轴的 2 点 PnP（重力 / IMU 先验）
# --------------------------------------------------------------------------- #
def _rotation_between(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """把方向 ``a`` 转到方向 ``b`` 的最小旋转（``R a = b``，转轴 ``a × b``）。

    两方向同向返回单位阵；反向（``a·b = −1``）时转轴不唯一，任取一条与 ``a``
    垂直的单位轴转 180°。它只作为 ``R = Rot(c,θ) R0`` 的基准 ``R0`` 出现，
    基准的任意性会被后面优化的转角 θ 吸收，所以反向情形怎么选都不影响解集。
    """
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(a @ b)
    if s < eps:
        if c > 0.0:
            return np.eye(3)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, tmp)
        axis = axis / np.linalg.norm(axis)
        return rodrigues(axis * np.pi)
    return rodrigues(v / s * np.arctan2(s, c))


def _prior_frame(
    world_dir: np.ndarray, cam_dir: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    """把"已知方向先验"化成标准形 ``R = Rot(u,θ) R0``，返回 ``(u, R0)``。

    先验是 ``R w = c``（``w`` 是世界系里的已知方向，``c`` 是它在相机系里的方向）。
    取 ``R0`` 为把 ``w`` 转到 ``c`` 的最小旋转，则所有满足先验的旋转恰好构成
    一维族 ``R = Rot(c,θ) R0``——多出来的那一维就是绕 ``c`` 的转角 θ。
    """
    w = np.asarray(world_dir, dtype=np.float64).reshape(3)
    c = np.asarray(cam_dir, dtype=np.float64).reshape(3)
    nw = float(np.linalg.norm(w))
    nc = float(np.linalg.norm(c))
    if nw < eps or nc < eps:
        raise ValueError("world_dir / cam_dir 不能为零向量")
    u = c / nc
    return u, _rotation_between(w / nw, u)


def _bearing_errors(
    rot: np.ndarray, tvec: np.ndarray, points3d: np.ndarray, bearings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """每个对应点的角残差（弧度）与沿射线深度。

    用 ``atan2(‖q̂×d‖, q̂·d)`` 而不是 ``arccos(q̂·d)``：夹角接近 0 时 ``arccos``
    会把 ``1−ε`` 开方放大成 ``√(2ε)``（1e-8 量级的假误差），而且 ``atan2``
    在 0 与 π 附近都稳定。深度用 ``‖q‖·cos`` 即 ``q·d``，为正说明点在相机前方。
    """
    q = points3d @ rot.T + tvec
    nq = np.linalg.norm(q, axis=1)
    qhat = q / np.maximum(nq, 1e-30)[:, None]
    cross = np.linalg.norm(np.cross(qhat, bearings), axis=1)
    dot = np.einsum("ij,ij->i", qhat, bearings)
    angles = np.arctan2(cross, dot)
    depths = nq * dot
    return angles, depths


def _quadratic_real_roots(a: float, b: float, c: float) -> list[float]:
    """实系数二次方程 ``a x² + b x + c = 0`` 的实根（数值稳定形式）。

    ``a≈0`` 时退化成一次方程。求根用韦达形式 ``q = −½(b + sign(b)√Δ)``，
    两根为 ``q/a`` 与 ``c/q``：直接算 ``(−b ± √Δ)/(2a)`` 在 ``b`` 与 ``√Δ``
    量级接近时会发生相消，小根的有效数字丢光。
    """
    scale = max(abs(a), abs(b), abs(c), 1e-300)
    if abs(a) <= 1e-14 * scale:
        if abs(b) <= 1e-14 * scale:
            return []
        return [-c / b]
    disc = b * b - 4.0 * a * c
    if disc < -1e-10 * max(b * b, abs(4.0 * a * c), 1e-300):
        return []
    root_disc = float(np.sqrt(max(disc, 0.0)))
    q = -0.5 * (b + (root_disc if b >= 0.0 else -root_disc))
    if q == 0.0:
        return [0.0]
    r1 = q / a
    r2 = c / q
    if abs(r1 - r2) <= 1e-12 * max(1.0, abs(r1), abs(r2)):
        return [r1]
    return [r1, r2]


def _axis_rotation_angle(rot: np.ndarray, u: np.ndarray) -> float:
    """把旋转 ``rot`` 投影到"绕 ``u`` 的旋转"这一维族上的转角 θ。

    取的是测地意义下离 ``rot`` 最近的 ``Rot(u,θ)``（最大化 ``tr(Rot(u,θ)ᵀ rot)``）：
    记 ``M = rot``，最优解满足 ``tan(θ/2) = u·vee(M−Mᵀ) / (1 + tr M)``，
    即 ``θ = 2·atan2(u·vee(M−Mᵀ), 1+tr M)``；对 ``M = Rot(u,θ₀)`` 精确还原 θ₀。
    写成 ``atan2`` 而不是 ``arccos((tr−1)/2)``，避免 0/π 附近的开方放大。
    """
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    skew = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    return float(2.0 * np.arctan2(float(u @ skew), 1.0 + float(np.trace(m))))


def pnp_known_axis(
    points3d: np.ndarray,
    bearings: np.ndarray,
    world_dir: np.ndarray,
    cam_dir: np.ndarray,
    eps: float = 1e-10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """已知旋转轴的 2 点 PnP（P2P，重力 / IMU 先验）：一对点给出位姿候选。

    先验：世界方向 ``w`` 在相机系里指向 ``c``，即 ``R w = c``。满足它的旋转是
    绕 ``c`` 的一维族 ``R = Rot(c,θ) R0``（``R0`` 把 ``w`` 转到 ``c``），于是
    未知量只剩 4 个（θ 与 ``t``），两个对应点（各 2 个约束）就是**最小配置**，
    RANSAC 采样成本从 P3P 的 ``w³`` 降到 ``w²``。

    推导：记 ``Y_i = R0 X_i``，``a_i = c·d_i``，``k = c·(Y_0 − Y_1)``。两点给出

    .. math::

        s_0 d_0 - s_1 d_1 = \\mathrm{Rot}(c,\\theta)(Y_0 - Y_1)

    * 向 ``c`` 投影（旋转不改 ``c`` 分量）→ 深度的**线性方程**
      ``a_0 s_0 − a_1 s_1 = k``；
    * 两边取模 → 深度的二次方程 ``s_0² + s_1² − 2(d_0·d_1)s_0s_1 = ‖Y_0−Y_1‖²``。

    线性式代进二次式就是一个关于其中一个深度的一元二次方程（≤2 个正根）。
    每个根给出 ``Rot(c,θ)(Y_0−Y_1) = s_0d_0 − s_1d_1``，去掉 ``c`` 分量后是
    平面内的二维旋转，``θ = atan2(q·(c×p), q·p)``，最后 ``t = s_0 d_0 − R X_0``。

    Args:
        points3d: ``(2, 3)`` 世界坐标，两点不能重合。
        bearings: ``(2, 3)`` 对应的相机射线方向（非零即可，函数内会归一化）。
        world_dir: ``(3,)`` 世界系里的已知方向（如重力方向在世界的表示）。
        cam_dir: ``(3,)`` 该方向在相机系中的方向（如 IMU 测得的重力方向）。

    Returns:
        ``(R, t)`` 列表，长度 0–2（随机构型约一半有两个正深度解）。
        需要第 3 个点或 RANSAC 才能在这 1–2 个候选里分出真假。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(bearings, dtype=np.float64).reshape(-1, 3)
    if x.shape[0] != 2 or d.shape[0] != 2:
        raise ValueError("pnp_known_axis 需要恰好 2 个三维点与 2 条射线")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(d))):
        raise ValueError("points3d / bearings 必须有限")
    u, r0 = _prior_frame(world_dir, cam_dir)
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(dn < eps):
        raise ValueError("射线方向不能为零向量")
    d = d / dn

    length = float(np.linalg.norm(x[0] - x[1]))
    if length < eps:
        raise ValueError("pnp_known_axis 的两点不能重合")
    y = x @ r0.T
    dy = y[0] - y[1]
    n2 = float(dy @ dy)                       # = length²（R0 保长度）

    k = float(u @ dy)                         # c·(Y0 − Y1)
    a0 = float(u @ d[0])                      # c·d0
    a1 = float(u @ d[1])                      # c·d1
    c01 = float(d[0] @ d[1])

    # 两条射线都垂直于旋转轴时，线性方程退化成 0 = k，深度不可定 → 无解/退化
    if max(abs(a0), abs(a1)) < 1e-12:
        return []

    # 线性式 a0 s0 − a1 s1 = k：选 |a| 大的那个深度当主元（数值稳定）
    aq = a0 * a0 + a1 * a1 - 2.0 * c01 * a0 * a1
    if abs(a1) >= abs(a0):
        # s1 = (a0 s0 − k)/a1 代入二次式
        bq = 2.0 * k * (c01 * a1 - a0)
        cq = k * k - n2 * a1 * a1
        pairs = [(s0, (a0 * s0 - k) / a1) for s0 in _quadratic_real_roots(aq, bq, cq)]
    else:
        # s0 = (k + a1 s1)/a0 代入二次式
        bq = 2.0 * k * (a1 - c01 * a0)
        cq = k * k - n2 * a0 * a0
        pairs = [((k + a1 * s1) / a0, s1) for s1 in _quadratic_real_roots(aq, bq, cq)]

    # ΔY 去掉 c 分量后的部分；ΔY ∥ c 时绕 c 旋转不改变 ΔY，θ 不可观
    p = dy - k * u
    p2 = float(p @ p)
    if p2 < 1e-24 * max(1.0, n2):
        return []

    solutions: list[tuple[np.ndarray, np.ndarray]] = []
    for s0, s1 in pairs:
        if not (np.isfinite(s0) and np.isfinite(s1)):
            continue
        if s0 <= 0.0 or s1 <= 0.0:           # 点在相机后方，不是物理解
            continue
        qv = (s0 * d[0] - s1 * d[1]) - k * u
        # 模长一致性检查：线性式保证 c 分量一致，模一致等价于垂直分量模一致
        if abs(float(qv @ qv) - p2) > 1e-6 * max(1.0, p2):
            continue
        theta = float(np.arctan2(float(qv @ np.cross(u, p)), float(qv @ p)))
        rot = rodrigues(u * theta) @ r0
        tvec = s0 * d[0] - rot @ x[0]
        # 回代两个原始约束（防御数值上混进来的伪根）
        ang, depth = _bearing_errors(rot, tvec, x, d)
        if np.any(ang > 1e-5) or np.any(depth <= 0.0):
            continue
        # 重根 / 数值重根只留一个
        if any(
            np.allclose(rot, prev_r, atol=1e-7) and np.allclose(tvec, prev_t, atol=1e-7)
            for prev_r, prev_t in solutions
        ):
            continue
        solutions.append((rot, tvec))
    return solutions


def pnp_known_axis_refine(
    points3d: np.ndarray,
    bearings: np.ndarray,
    world_dir: np.ndarray,
    cam_dir: np.ndarray,
    rot: np.ndarray,
    tvec: np.ndarray,
    iters: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """已知轴 P2P 的 LM 精化：只在 ``R = Rot(c,θ) R0`` 这一维旋转族里优化。

    参数 4 维 ``(θ, t_x, t_y, t_z)``，所以无论多少点都只优化 4 个量（P3P 的普通
    LM 优化 6 个）。初始转角取输入旋转在约束族上的测地投影（``_axis_rotation_angle``），
    因此**任意**初始旋转（包括 P3P / EPnP 的 6 自由度解）都可以当起点；先验约束
    在这里是硬约束，精化不会离开 ``R w = c``。

    残差用单位化视线在观测射线法平面上的投影 ``e_i = (I − d_i d_iᵀ) q̂_i``
    （每点 3 个分量、只有 2 个独立），``‖e_i‖ = sin(角误差) ≈ 角误差``。

    Returns:
        ``(R, t, rms)``，``rms`` 为角误差均方根（弧度）。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(bearings, dtype=np.float64).reshape(-1, 3)
    if x.shape[0] != d.shape[0]:
        raise ValueError("points3d / bearings 数量不一致")
    if x.shape[0] == 0:
        raise ValueError("至少需要 1 个对应点")
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(dn < 1e-12):
        raise ValueError("射线方向不能为零向量")
    d = d / dn
    u, r0 = _prior_frame(world_dir, cam_dir)
    r_in = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    theta0 = _axis_rotation_angle(r_in @ r0.T, u)
    t0 = np.asarray(tvec, dtype=np.float64).reshape(3)
    proj = np.eye(3)[None, :, :] - d[:, :, None] * d[:, None, :]   # 每点 (I − ddᵀ)

    def residuals(params: np.ndarray) -> np.ndarray:
        rmat = rodrigues(u * params[0]) @ r0
        q = x @ rmat.T + params[1:4]
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        qhat = q / np.maximum(nq, 1e-30)
        return np.einsum("nij,nj->ni", proj, qhat).ravel()

    params = _levenberg_marquardt(residuals, np.concatenate([[theta0], t0]), iters=iters)
    rot_out = rodrigues(u * params[0]) @ r0
    t_out = params[1:4].copy()
    ang, _depth = _bearing_errors(rot_out, t_out, x, d)
    return rot_out, t_out, float(np.sqrt(np.mean(ang * ang)))


def pnp_known_axis_ransac(
    points3d: np.ndarray,
    bearings: np.ndarray,
    world_dir: np.ndarray,
    cam_dir: np.ndarray,
    threshold: float = 0.01,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: int = 0,
    min_inliers: int = 4,
    refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """已知轴 2 点 PnP 的 RANSAC：2 点采样（``w²``）+ 角误差内点 + 4 维 LM。

    每对采样点由 ``pnp_known_axis`` 给出 1–2 个候选，内点判据是**角误差**
    ``angle(q̂, d) < threshold``（弧度）且点在相机前方；迭代次数按 ``w²`` 自适应。
    先验方向是硬约束，所以阈值要同时容得下测量噪声与先验本身的误差。

    Args:
        threshold: 角误差阈值（弧度）。2 px @ f=800 约为 2.5e-3 rad。
        refine: 是否在内点上做约束 LM 精化（``pnp_known_axis_refine``）。

    Returns:
        ``(R, t, inlier_mask, rms)``；``rms`` 为内点角误差的均方根（弧度）。
        找不到 ≥ ``min_inliers`` 的模型时返回单位阵、零平移、全零掩码与 ``inf``。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(bearings, dtype=np.float64).reshape(-1, 3)
    if x.shape[0] != d.shape[0]:
        raise ValueError("points3d / bearings 数量不一致")
    if threshold <= 0.0:
        raise ValueError("threshold 必须为正")
    if max_iters < 1 or min_inliers < 3:
        raise ValueError("max_iters 至少 1，min_inliers 至少 3")
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(dn < 1e-12):
        raise ValueError("射线方向不能为零向量")
    d = d / dn
    _prior_frame(world_dir, cam_dir)          # 提前校验先验向量
    n = x.shape[0]
    if n < max(2, min_inliers):
        raise ValueError("已知轴 RANSAC 至少需要 max(2, min_inliers) 个对应点")

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_pose: tuple[np.ndarray, np.ndarray] | None = None

    iters = max_iters
    i = 0
    while i < iters and i < max_iters:
        idx = rng.choice(n, size=2, replace=False)
        try:
            poses = pnp_known_axis(x[idx], d[idx], world_dir, cam_dir)
        except ValueError:                    # 两点重合等退化配置
            poses = []
        i += 1
        for rot, tvec in poses:
            ang, depth = _bearing_errors(rot, tvec, x, d)
            mask = (ang < threshold) & (depth > 0.0)
            count = int(mask.sum())
            if count > best_count:
                best_count, best_mask, best_pose = count, mask, (rot, tvec)
                iters = _adaptive_iters(
                    count / n, sample_size=2, confidence=confidence, limit=max_iters
                )

    if best_pose is None or best_count < min_inliers:
        return np.eye(3), np.zeros(3), np.zeros(n, dtype=bool), float("inf")

    rot, tvec = best_pose
    if refine:
        rot, tvec, _rms = pnp_known_axis_refine(
            x[best_mask], d[best_mask], world_dir, cam_dir, rot, tvec
        )
    ang, depth = _bearing_errors(rot, tvec, x, d)
    mask = (ang < threshold) & (depth > 0.0)
    # 内点集变了 → 用新内点再精化一次，让位姿与内点判据自洽
    if refine and mask.sum() >= min_inliers and not np.array_equal(mask, best_mask):
        rot, tvec, _rms = pnp_known_axis_refine(
            x[mask], d[mask], world_dir, cam_dir, rot, tvec
        )
        ang, depth = _bearing_errors(rot, tvec, x, d)
        mask = (ang < threshold) & (depth > 0.0)
    if not mask.any():
        return rot, tvec, mask, float("inf")
    rms = float(np.sqrt(np.mean(ang[mask] ** 2)))
    return rot, tvec, mask, rms
