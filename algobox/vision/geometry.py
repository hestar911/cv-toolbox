"""多视图几何：对极约束、本质矩阵、三角化、PnP 与手眼标定（纯 NumPy）。

为什么需要这一层
----------------
相机标定解决了"**一台**相机怎么把三维点投到像素"，但真实任务几乎都是多视图的：

* 两个视角看到同一批点 → 用**对极几何**求相对位姿（双目、SfM、视觉里程计的地基）
* 已知三维结构与像素 → 求相机在场景中的位姿（**PnP**，AR、机器人抓取、装配定位）
* 相机装在机械臂末端 → 求"相机 ↔ 末端"的固定变换（**手眼标定 AX = XB**）

本模块把这些都实现在同一套坐标约定下，全部只用 NumPy。所有位姿都用
``(R, t)``，含义是**世界系 → 相机系**：

.. math::

    X_c = R\\,X_w + t, \\qquad x \\sim K\\,[R \\mid t]\\,X_w

投影矩阵记 ``P = K[R|t]``。三角化、重投影、PnP 全部沿用这个约定，
不出现"世界到相机 / 相机到世界"两套符号混用的情况——这类符号错误在
多视图几何里是最常见的 bug 来源，而且它不报错，只是结果全错。

各函数的分工
------------
======================  ==============================================
基础                    ``skew`` ``rodrigues`` ``rot_to_rvec`` ``project_to_so3``
坐标归一化              ``normalize_points``
两视图几何              ``fundamental_8point`` ``sampson_distance``
                        ``ransac_fundamental`` ``essential_from_fundamental``
                        ``decompose_essential`` ``recover_pose``
三角化                  ``triangulate_dlt`` ``reprojection_error``
立体矫正与测距          ``rectify_stereo`` ``disparity_to_depth``
位姿                    ``pnp_dlt`` ``pnp_refine`` ``pnp_ransac``
手眼标定                ``solve_ax_xb``
======================  ==============================================
"""

from __future__ import annotations

import numpy as np

__all__ = [
    # 基础
    "skew",
    "rodrigues",
    "rot_to_rvec",
    "project_to_so3",
    "transform_points",
    "invert_pose",
    "compose_pose",
    # 两视图
    "normalize_points",
    "fundamental_8point",
    "sampson_distance",
    "ransac_fundamental",
    "essential_from_fundamental",
    "decompose_essential",
    "recover_pose",
    "triangulate_dlt",
    "reprojection_error",
    "rectify_stereo",
    "disparity_to_depth",
    # PnP
    "pnp_dlt",
    "pnp_refine",
    "pnp_ransac",
    # 手眼
    "solve_ax_xb",
]


# --------------------------------------------------------------------------- #
# 1. 基础：反对称矩阵、旋转表示、SO(3) 投影
# --------------------------------------------------------------------------- #
def skew(v: np.ndarray) -> np.ndarray:
    """三维向量 → 反对称矩阵 ``[v]_×``，满足 ``[v]_× u = v × u``。"""
    a = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64
    )


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """旋转向量（单位轴 × 角度）→ 旋转矩阵，Rodrigues 闭式公式。"""
    r = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    kx = skew(r / theta)
    # R = I + sinθ·[k]× + (1-cosθ)·[k]×²
    return np.eye(3) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * (kx @ kx)


def rot_to_rvec(rot: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 旋转向量（``rodrigues`` 的逆），对 180° 附近单独处理。

    角度用 ``atan2(sinθ, cosθ)`` 而不是 ``arccos(cosθ)``：单位矩阵的
    ``cosθ`` 会算成 ``1 − ε``（ε 是 1e-16 量级的舍入），``arccos`` 把它开方
    放大成 ``√(2ε) ≈ 1.5e-8 rad`` 的**假旋转**；``sinθ`` 取自反对称部分
    ``(R − Rᵀ)/2``，同一情形下只有 1e-16 量级，``atan2`` 因此不会放大。
    实测：单位矩阵输入时 ``arccos`` 版返回 1.5e-8 rad，``atan2`` 版返回 0。
    """
    rot = np.asarray(rot, dtype=np.float64)
    cos_t = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    # sinθ 从反对称部分取（三个分量拼出 2·sinθ·axis，取模即为 2|sinθ|）
    skew_norm = float(np.linalg.norm(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]
    ))
    theta = float(np.arctan2(0.5 * skew_norm, cos_t))
    if theta < 1e-9:
        return np.zeros(3)
    if abs(theta - np.pi) < 1e-6:
        # 此时 sinθ → 0，用 (R + I)/2 = k kᵀ 取轴，避免除零
        m = (rot + np.eye(3)) / 2.0
        diag = np.sqrt(np.maximum(np.diag(m), 0.0))
        idx = int(np.argmax(diag))
        axis = m[:, idx] / max(diag[idx], 1e-12)
        return axis / max(np.linalg.norm(axis), 1e-12) * theta
    axis = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]],
        dtype=np.float64,
    ) / skew_norm      # 等于 vector / (2 sinθ)，但不必再算一次 sin(θ)
    return axis * theta


def project_to_so3(matrix: np.ndarray) -> np.ndarray:
    """把任意 3×3 矩阵投影到最近的旋转矩阵（Frobenius 范数意义下最优）。

    线性解（DLT / Kronecker 零空间）给出的"旋转"只是近似正交：数值误差、
    尺度因子、噪声都会让它带一点缩放或剪切。做法是 SVD ``M = UΣVᵀ``，
    取 ``R = U·diag(1, 1, det(UVᵀ))·Vᵀ``——最后那个 ``det`` 项保证反射
    矩阵（det = -1）被翻成真旋转，否则求出来的"位姿"是镜像的。
    """
    u, _s, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt)) or 1.0
    return u @ d @ vt


def transform_points(points: np.ndarray, rot: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """按 ``X' = R X + t`` 批量变换三维点，``points`` 形状 ``(N, 3)``。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ np.asarray(rot, dtype=np.float64).T + np.asarray(tvec, dtype=np.float64).reshape(1, 3)


def invert_pose(rot: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """位姿求逆：``(R, t)`` 的逆仍是 ``(Rᵀ, -Rᵀt)``，不用通用矩阵求逆。"""
    rt = np.asarray(rot, dtype=np.float64).T
    return rt, -rt @ np.asarray(tvec, dtype=np.float64).reshape(3)


def compose_pose(
    pose_a: tuple[np.ndarray, np.ndarray], pose_b: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """位姿复合 ``A ∘ B``：先作用 B 再作用 A，即 ``(R_A R_B, R_A t_B + t_A)``。"""
    ra, ta = pose_a
    rb, tb = pose_b
    ra = np.asarray(ra, dtype=np.float64)
    rb = np.asarray(rb, dtype=np.float64)
    return ra @ rb, ra @ np.asarray(tb, dtype=np.float64).reshape(3) + np.asarray(ta, dtype=np.float64).reshape(3)


# --------------------------------------------------------------------------- #
# 2. 坐标归一化（Hartley）
# --------------------------------------------------------------------------- #
def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley 归一化：平移到质心、缩放到平均距离 ``√2``。

    原始像素坐标的量级是 10²~10³，直接塞进 SVD 会让设计矩阵的条件数爆掉
    （8 点法在未归一化时几乎必错）。返回 ``(归一化点, 3×3 变换 T)``，
    满足 ``[x_n, 1] ∝ T [x, 1]``；模型求出后要按 ``T`` 反变换回去。

    Args:
        points: ``(N, 2)`` 二维点。

    Returns:
        ``(归一化点 (N,2), T (3,3))``。

    Raises:
        ValueError: 点数不足或所有点重合（无法定尺度）。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 1:
        raise ValueError("至少需要 1 个点")
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if mean_dist < 1e-12:
        raise ValueError("所有点重合，无法归一化")
    scale = np.sqrt(2.0) / mean_dist
    t = np.array(
        [[scale, 0.0, -scale * centroid[0]], [0.0, scale, -scale * centroid[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return shifted * scale, t


# --------------------------------------------------------------------------- #
# 3. 两视图几何：基础矩阵、本质矩阵、三角化
# --------------------------------------------------------------------------- #
def fundamental_8point(pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """归一化 8 点法求基础矩阵 ``F``，满足 ``x₂ᵀ F x₁ = 0``。

    对每个点对，``x₂ᵀ F x₁`` 是关于 ``F`` 九个元素的一次式，系数是
    ``x₂ᵢ · x₁ⱼ``（对应 ``F`` 的第 ``i`` 行第 ``j`` 列）。堆成 ``N × 9``
    矩阵后取最小奇异向量即可。数值上有两处必须做：

    1. **Hartley 归一化**——否则条件数差 3~4 个数量级；
    2. **强制秩 2**——理论上 ``det F = 0``（``F = K⁻ᵀ[t]×RK⁻¹``，``[t]×`` 秩 2），
       但噪声解会是满秩的，秩 3 的 "F" 对应的极线不共点，三角化会崩。

    Args:
        pts1: 第一幅图的 ``(N, 2)`` 点。
        pts2: 第二幅图对应的 ``(N, 2)`` 点。

    Returns:
        归一化的 ``3×3`` 基础矩阵（``‖F‖_F = 1``，尺度本身无意义）。

    Raises:
        ValueError: 少于 8 个点或形状不匹配。
    """
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if p1.shape != p2.shape:
        raise ValueError(f"两组点数必须一致，得到 {p1.shape} 与 {p2.shape}")
    if p1.shape[0] < 8:
        raise ValueError("8 点法至少需要 8 组对应点")

    n1, t1 = normalize_points(p1)
    n2, t2 = normalize_points(p2)
    h1 = np.hstack([n1, np.ones((n1.shape[0], 1))])
    h2 = np.hstack([n2, np.ones((n2.shape[0], 1))])

    # 第 k 行第 (3i+j) 列 = x2_i · x1_j，正是 F_ij 的系数
    design = (h2[:, :, None] * h1[:, None, :]).reshape(h1.shape[0], 9)
    _u, _s, vt = np.linalg.svd(design)
    f_n = vt[-1].reshape(3, 3)

    # 秩 2 投影：把最小奇异值按 0 处理
    u2, s2, vt2 = np.linalg.svd(f_n)
    s2[-1] = 0.0
    f_n = u2 @ np.diag(s2) @ vt2

    f = t2.T @ f_n @ t1  # 反归一化
    norm = np.linalg.norm(f)
    if norm < 1e-12:
        raise ValueError("退化配置：求出的 F 接近零矩阵")
    return f / norm


def sampson_distance(fmat: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Sampson 一阶近似几何距离（像素），比代数残差 ``x₂ᵀFx₁`` 更适合做内点判据。

    .. math::

        d = \\frac{(x_2^\\top F x_1)^2}
                 {(Fx_1)_1^2 + (Fx_1)_2^2 + (F^\\top x_2)_1^2 + (F^\\top x_2)_2^2}

    这是"点到极线距离"的一阶近似：分母拿掉了两幅图之间的尺度差，
    所以两幅图焦距不同时也能公平比较。

    Args:
        fmat: ``3×3`` 基础矩阵或本质矩阵。
        pts1: ``(N, 2)`` 第一幅图的点。
        pts2: ``(N, 2)`` 第二幅图的点。

    Returns:
        ``(N,)`` 距离（开方后的像素量纲）。
    """
    f = np.asarray(fmat, dtype=np.float64)
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    h1 = np.hstack([p1, np.ones((p1.shape[0], 1))])
    h2 = np.hstack([p2, np.ones((p2.shape[0], 1))])

    f_x1 = h1 @ f.T          # 每行是 F x₁
    ft_x2 = h2 @ f           # 每行是 Fᵀ x₂
    numer = np.sum(h2 * f_x1, axis=1) ** 2
    denom = (
        f_x1[:, 0] ** 2 + f_x1[:, 1] ** 2 + ft_x2[:, 0] ** 2 + ft_x2[:, 1] ** 2
    )
    return np.sqrt(numer / np.maximum(denom, 1e-12))


def ransac_fundamental(
    pts1: np.ndarray,
    pts2: np.ndarray,
    threshold: float = 1.0,
    max_iters: int = 2000,
    confidence: float = 0.999,
    seed: int = 0,
    min_inliers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC + Sampson 距离求鲁棒的 ``F``，可抗大量误匹配。

    自适应迭代次数：每轮用当前内点率 ``w`` 更新所需采样数
    ``N = log(1-p) / log(1-w⁸)``（8 点全内点的概率是 ``w⁸``），
    内点率高时几轮就停，不必跑满 ``max_iters``。

    Args:
        pts1, pts2: ``(N, 2)`` 对应点。
        threshold: 内点阈值（Sampson 距离，像素）。
        max_iters: 迭代上限。
        confidence: 期望的置信度。
        seed: 随机种子（保证可复现）。
        min_inliers: 判定成功所需最少内点数。

    Returns:
        ``(F, inlier_mask)``；内点不足时 ``F`` 为在全部点上拟合的结果、
        mask 为全 False。

    Raises:
        ValueError: 点数少于 8。
    """
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if p1.shape[0] < 8:
        raise ValueError("RANSAC 求 F 至少需要 8 组对应点")

    rng = np.random.default_rng(seed)
    n = p1.shape[0]
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_f = None
    iters = max_iters

    i = 0
    while i < iters and i < max_iters:
        idx = rng.choice(n, size=8, replace=False)
        try:
            f = fundamental_8point(p1[idx], p2[idx])
        except ValueError:
            i += 1
            continue
        dist = sampson_distance(f, p1, p2)
        mask = dist < threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            best_f = f
            iters = _adaptive_iters(count / n, sample_size=8, confidence=confidence, limit=max_iters)
        i += 1

    if best_f is None or best_count < min_inliers:
        return fundamental_8point(p1, p2), np.zeros(n, dtype=bool)

    # 用全部内点重拟合：8 点法只用了 8 个点，重拟合能把精度拉回来
    refined = fundamental_8point(p1[best_mask], p2[best_mask])
    mask = sampson_distance(refined, p1, p2) < threshold
    if mask.sum() >= min_inliers:
        refined = fundamental_8point(p1[mask], p2[mask])
        mask = sampson_distance(refined, p1, p2) < threshold
    return refined, mask


def essential_from_fundamental(fmat: np.ndarray, k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    """``E = K₂ᵀ F K₁``，并投影回本质矩阵流形（两个相等奇异值 + 一个 0）。

    这一步不是可选的：``E = [t]× R`` 的奇异值必须是 ``(σ, σ, 0)``。
    由噪声得到的 ``F`` 转过来通常不满足，直接分解会在两组解里挑错，
    或者分解出的 ``R`` 不是正交阵。所以先把两个非零奇异值取平均。

    Returns:
        ``3×3`` 本质矩阵，``‖E‖_F = √2``（等价于 ``‖t‖ = 1``）。
    """
    e = np.asarray(k2, dtype=np.float64).T @ np.asarray(fmat, dtype=np.float64) @ np.asarray(k1, dtype=np.float64)
    u, s, vt = np.linalg.svd(e)
    sigma = 0.5 * (s[0] + s[1])
    if sigma < 1e-12:
        raise ValueError("本质矩阵退化（奇异值为零）")
    # 除以 sigma 把尺度归一化：E = [t]×R 且 ‖t‖ = 1 时 ‖E‖_F = √2，
    # 于是"奇异值为 (1,1,0)"与"平移是单位向量"这两件事同时成立，
    # 下游（分解、Sampson 距离）拿到的 E 有一个确定不变的尺度。
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def decompose_essential(emat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """分解本质矩阵，得到 4 组候选位姿（2 个旋转 × 2 个平移符号）。

    因为 ``E`` 与 ``-E`` 等价，且 ``[t]×`` 只定出平移的**方向线**而非方向，
    单靠 ``E`` 只能定到"旋转二选一、平移正负二选一"。
    真正的选择要靠三角化后的**深度为正**（cheirality）来定，
    见 :func:`recover_pose`。

    Returns:
        长度为 4 的列表，元素为 ``(R, t)``，``t`` 为单位向量。
    """
    u, _s, vt = np.linalg.svd(np.asarray(emat, dtype=np.float64))
    # U、V 的符号可以任意翻转，固定成行列式 +1 便于比较
    if np.linalg.det(u) < 0:
        u = -u
    if np.linalg.det(vt) < 0:
        vt = -vt

    w = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r1 = u @ w @ vt
    r2 = u @ w.T @ vt
    t = u[:, 2].reshape(3, 1)
    return [(r1, t.copy()), (r1, -t.copy()), (r2, t.copy()), (r2, -t.copy())]


def recover_pose(
    emat: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """从本质矩阵恢复唯一位姿：4 个候选里挑"两个相机前方点数最多"的那个。

    判定标准是三角化后的点在**两个相机坐标系下 z 都为正**。这条准则
    比"最小重投影误差"可靠得多——平面上重投影误差对错误解也可能很小。

    Returns:
        ``(R, t, 最佳候选下标, 该候选的 cheirality 通过掩码)``。
        ``t`` 为单位向量，真实尺度（基线长度）单目无法确定。
    """
    e = np.asarray(emat, dtype=np.float64)
    p1c = np.asarray(k1, dtype=np.float64) @ np.eye(3, 4)
    candidates = decompose_essential(e)
    best_idx, best_count, best_mask, best = 0, -1, None, None
    for idx, (rot, tvec) in enumerate(candidates):
        p2c = np.asarray(k2, dtype=np.float64) @ np.hstack([rot, tvec.reshape(3, 1)])
        pts3d = triangulate_dlt(p1c, p2c, pts1, pts2)
        valid = np.isfinite(pts3d).all(axis=1)
        depth1 = np.where(valid, pts3d[:, 2], -1.0)
        depth2 = np.where(valid, (pts3d @ rot.T + tvec.reshape(3))[:, 2], -1.0)
        mask = valid & (depth1 > 0) & (depth2 > 0)
        count = int(mask.sum())
        if count > best_count:
            best_idx, best_count, best_mask, best = idx, count, mask, (rot, tvec)
    if best is None:  # 4 个候选必然有解，理论上到不了这里（也不用 assert：-O 会把它删掉）
        raise RuntimeError("本质矩阵分解失败：4 个候选都没有通过深度判据")
    return best[0], best[1], best_idx, best_mask


def triangulate_dlt(
    proj1: np.ndarray,
    proj2: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
) -> np.ndarray:
    """批量线性三角化（DLT）：每个点解一个 4×4 齐次方程的最小奇异向量。

    对单个观测 ``x = P X``，叉乘消去尺度得两个独立方程::

        u·P₃ᵀ − P₁ᵀ
        v·P₃ᵀ − P₂ᵀ

    两个视角共 4 行，``X`` 是这 4 行的零空间。用 SVD 取右奇异向量
    （等价于最小二乘），比解正规方程稳。

    Returns:
        ``(N, 3)`` 三维点；视差为零（深度不定）的点为 ``nan``。
    """
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    m1 = np.asarray(proj1, dtype=np.float64).reshape(3, 4)
    m2 = np.asarray(proj2, dtype=np.float64).reshape(3, 4)
    n = p1.shape[0]

    a = np.empty((n, 4, 4), dtype=np.float64)
    a[:, 0] = p1[:, 0:1] * m1[2] - m1[0]
    a[:, 1] = p1[:, 1:2] * m1[2] - m1[1]
    a[:, 2] = p2[:, 0:1] * m2[2] - m2[0]
    a[:, 3] = p2[:, 1:2] * m2[2] - m2[1]

    vt = np.linalg.svd(a)[2]        # 批量 SVD：(N, 4, 4)
    homog = vt[:, -1, :]            # 最小奇异向量 = 齐次坐标
    w = homog[:, 3:4]
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homog[:, :3] / w
    xyz[np.abs(w[:, 0]) < 1e-12] = np.nan
    return xyz


def reprojection_error(
    proj: np.ndarray, points3d: np.ndarray, points2d: np.ndarray
) -> np.ndarray:
    """重投影误差（像素），``points3d`` 为 ``(N, 3)``。

    Returns:
        ``(N,)`` 欧氏距离；深度非正或为 ``nan`` 的点返回 ``inf``。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(proj, dtype=np.float64).reshape(3, 4)
    xc = x @ m[:, :3].T + m[:, 3]
    depth = xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = xc[:, :2] / depth[:, None]
    err = np.linalg.norm(uv - np.asarray(points2d, dtype=np.float64).reshape(-1, 2), axis=1)
    err[~np.isfinite(err) | (depth <= 0)] = np.inf
    return err


def _rotation_mapping_to_x(direction: np.ndarray) -> np.ndarray:
    """内部用：构造一个把 ``direction`` 转到 x 轴正方向的旋转矩阵。

    取行向量 ``[e₁ᵀ; e₂ᵀ; e₃ᵀ]``，其中 ``e₁`` 是方向单位向量、
    ``e₂`` 与光轴 z 垂直、``e₃ = e₁ × e₂``，三者构成右手正交基。
    """
    e1 = direction / np.linalg.norm(direction)
    horizontal = np.array([-e1[1], e1[0], 0.0], dtype=np.float64)
    norm_h = np.linalg.norm(horizontal)
    # 方向与 z 轴平行时（纯前向运动）e₂ 退化，退回 y 轴
    e2 = horizontal / norm_h if norm_h > 1e-9 else np.array([0.0, 1.0, 0.0])
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=0)


def rectify_stereo(
    k1: np.ndarray, k2: np.ndarray, rot: np.ndarray, tvec: np.ndarray
) -> dict[str, np.ndarray]:
    """双目立体矫正：把两幅图旋转到"光轴平行、极线水平"的规范构型。

    矫正后同一物点在左右图的**行坐标完全相同**，视差只沿 u 方向，
    一维沿极线搜索就替代了二维匹配，这是传统双目测距的核心步骤。

    推导（关键在"右相机用哪个旋转"）：右相机相对左相机有旋转 ``R`` 时，
    相机 1 中的**极点方向**是 ``Rᵀt`` 而不是 ``t``——物点在相机 1 的射线
    方向要经过 ``R`` 旋转后才与基线相交。于是定义 ``A`` 为"把 ``Rᵀt`` 转到
    x 轴"的旋转，并令

    .. math::

        R_1 = A, \\qquad R_2 = A R^\\top, \\qquad t_2 = A R^\\top t

    这里 ``R₂`` **不是** ``A``：右相机得额外把自己相对左相机的旋转转回去。
    写成 ``R₂ = A`` 时矫正后两相机之间还剩一个旋转，行坐标依然对不齐
    （实测残差 118 px，正确写法为 0）。有了 ``R₂ = A Rᵀ`` 就有

    .. math::

        X_2'' = A R^\\top (R X + t) = A X + A R^\\top t = X_1'' + (b, 0, 0)^\\top

    两个相机只差一个纯 x 平移，行坐标必然一致，视差恰为 ``f·b/Z``。

    注意这只矫正**朝向**，不统一焦距：两相机内参不同时还要额外把焦距拉到
    一致（Bouguet 的 ``alpha`` 参数），这里不做。

    Args:
        k1, k2: 左右相机内参。
        rot, tvec: 右相机相对左相机的位姿（``X₂ = R X₁ + t``）。
            ``‖t‖`` 就是**基线长度**（真实尺度由标定给出）。

    Returns:
        字典，含 ``R1``/``R2``（左右相机各自的矫正旋转）、``t2``（矫正后的
        基线向量）、``P1``/``P2``（矫正后的投影矩阵）、``H1``/``H2``
        （图像矫正单应，可直接拿去 warp 图像）、``baseline``（标量数组）。

    Raises:
        ValueError: 基线为零（两视角重合）。
    """
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    baseline = float(np.linalg.norm(t))
    if baseline < 1e-12:
        raise ValueError("基线为零：两个视角完全重合，无法做立体矫正")
    r = np.asarray(rot, dtype=np.float64)
    # 左相机：把极点方向 Rᵀt 转到 x 轴；右相机：再多转一个 Rᵀ
    a = _rotation_mapping_to_x(r.T @ t)
    r1 = a
    r2 = a @ r.T
    t2 = r2 @ t

    kk1 = np.asarray(k1, dtype=np.float64)
    kk2 = np.asarray(k2, dtype=np.float64)
    p1 = kk1 @ np.hstack([r1, np.zeros((3, 1))])
    p2 = kk2 @ np.hstack([r2, t2.reshape(3, 1)])
    return {
        "R1": r1,
        "R2": r2,
        "t2": t2,
        "P1": p1,
        "P2": p2,
        "H1": kk1 @ r1 @ np.linalg.inv(kk1),
        "H2": kk2 @ r2 @ np.linalg.inv(kk2),
        "baseline": np.array([baseline]),
    }


def disparity_to_depth(disparity: np.ndarray, focal: float, baseline: float) -> np.ndarray:
    """视差 → 深度 ``Z = f·B / d``。

    这个式子说明双目的**精度如何随距离衰减**：``∂Z/∂d = −fB/d² = −Z²/(fB)``，
    即深度误差与距离的**平方**成正比，所以基线越长、焦距越长，远距离才越准。
    """
    d = np.asarray(disparity, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = float(focal) * float(baseline) / d
    return np.where(np.abs(d) > 1e-12, depth, np.inf)


# --------------------------------------------------------------------------- #
# 4. PnP：已知三维点与像素，解相机位姿
# --------------------------------------------------------------------------- #
def _project(rot: np.ndarray, tvec: np.ndarray, k: np.ndarray, points3d: np.ndarray) -> np.ndarray:
    """内部用：世界点 → 像素（无畸变），返回 ``(N, 2)``。"""
    xc = points3d @ rot.T + tvec.reshape(1, 3)
    depth = xc[:, 2:3]
    if np.any(depth <= 1e-9):
        # 点跑到相机背后：投影无意义，用很小的正深度让残差变成大数，
        # 优化器会自己把它推回去，而不是产生 inf/nan
        depth = np.maximum(depth, 1e-9)
    xn = xc[:, :2] / depth
    return xn @ np.asarray(k, dtype=np.float64)[:2, :2].T + np.asarray(k, dtype=np.float64)[:2, 2]


def pnp_dlt(points3d: np.ndarray, points2d: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """线性 PnP（6 点以上）：直接解 ``3×4`` 投影矩阵，再拆出 ``R, t``。

    用**归一化像平面坐标**（``K⁻¹`` 乘过去）解 ``P_n = [R|t]``，这样
    ``P_n`` 的前三列就该是正交阵，拆解更直接。每点两行::

        [ X̃ᵀ   0   −u X̃ᵀ ]
        [  0   −X̃ᵀ  v X̃ᵀ ]

    ``P`` 只在尺度意义下确定，所以要用 ``det(P[:, :3])^(1/3)`` 归一化
    （用行列式而不是范数：范数对三个奇异值的分布敏感，行列式只对整体尺度敏感）。

    Args:
        points3d: ``(N, 3)`` 世界点，``N ≥ 6``。
        points2d: ``(N, 2)`` 对应像素。
        k: ``3×3`` 内参。

    Returns:
        ``(R, t)``，``R`` 已投影到 SO(3)。

    Raises:
        ValueError: 点数不足 6 或配置退化。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
    if x.shape[0] < 6:
        raise ValueError("线性 PnP 至少需要 6 个点（12 个方程解 12 个未知量）")
    if x.shape[0] != uv.shape[0]:
        raise ValueError("三维点与像素点数量不一致")

    kk = np.asarray(k, dtype=np.float64)
    # 像素 → 归一化像平面：x_n = (u - cx)/fx, y_n = (v - cy)/fy
    xn = np.stack(
        [(uv[:, 0] - kk[0, 2]) / kk[0, 0], (uv[:, 1] - kk[1, 2]) / kk[1, 1]], axis=1
    )
    xh = np.hstack([x, np.ones((x.shape[0], 1))])       # (N, 4)

    a = np.zeros((2 * x.shape[0], 12), dtype=np.float64)
    a[0::2, 0:4] = xh
    a[0::2, 8:12] = -xn[:, 0:1] * xh
    a[1::2, 4:8] = -xh
    a[1::2, 8:12] = xn[:, 1:2] * xh

    _u, _s, vt = np.linalg.svd(a)
    p = vt[-1].reshape(3, 4)

    scale = np.linalg.det(p[:, :3])
    if abs(scale) < 1e-15:
        raise ValueError("PnP 退化：解出的投影矩阵前 3 列奇异")
    scale = np.cbrt(scale)          # 保留符号：det<0 时整体取反，翻成正旋转
    p = p / scale
    rot = project_to_so3(p[:, :3])
    return rot, p[:, 3].copy()


def pnp_refine(
    points3d: np.ndarray,
    points2d: np.ndarray,
    k: np.ndarray,
    rot: np.ndarray,
    tvec: np.ndarray,
    iters: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Levenberg–Marquardt 精化 PnP 位姿，直接最小化**像素**重投影误差。

    线性解对噪声很敏感（DLT 在代数误差下最优，不是几何误差下最优），
    通常差几度。LM 用数值雅可比（6 个参数，``2N`` 个残差）就够，
    代价是每轮 6 次函数求值，但点数上百时仍是毫秒级。

    Returns:
        ``(R, t, RMS 像素误差)``。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
    kk = np.asarray(k, dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        r = rodrigues(params[:3])
        return (_project(r, params[3:6], kk, x) - uv).ravel()

    params = np.concatenate([rot_to_rvec(rot), np.asarray(tvec, dtype=np.float64).reshape(3)])
    params = _levenberg_marquardt(residuals, params, iters=iters)

    rot_out = rodrigues(params[:3])
    t_out = params[3:6].copy()
    rms = float(np.sqrt(np.mean(residuals(params) ** 2)))
    return rot_out, t_out, rms


def pnp_ransac(
    points3d: np.ndarray,
    points2d: np.ndarray,
    k: np.ndarray,
    threshold: float = 2.0,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: int = 0,
    min_inliers: int = 6,
    solver: str = "dlt",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """RANSAC PnP：抗误匹配 / 遮挡造成的错误对应，内点上再做 LM。

    内点判据是**像素重投影误差**。采样大小由 ``solver`` 决定：

    * ``"dlt"``：6 点线性 PnP，采样概率按 ``w⁶`` 更新
    * ``"p3p"``：3 点 P3P（需要 ``minimal_solvers.p3p``），按 ``w³`` 更新
    * ``"epnp"``：4 点 EPnP（``minimal_solvers.epnp``），按 ``w⁴`` 更新

    内点率 50% 时 ``w⁶ = 1.6e-2``、``w⁴ = 6.2e-2``、``w³ = 0.125``，迭代次数
    从 1.1e5 次降到 107 次（EPnP）/ 52 次（P3P）——差的不是常数，是三个数量级。
    代价是 P3P / EPnP 一次给多个候选解，每个都要打分，单次迭代更贵；
    低内点率下仍然大幅占优。EPnP 的单次求解还要做几步小型 Gauss–Newton，
    比 P3P 的闭式四次求根慢，但换来的好处是**四个点而非三个点**采样、
    退化更少；外点率非常高时 P3P 仍然更快。

    Args:
        solver: ``"dlt"``、``"p3p"`` 或 ``"epnp"``。默认 ``"dlt"`` 保持向后兼容。

    Returns:
        ``(R, t, inlier_mask, rms)``。
    """
    x = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
    if solver not in ("dlt", "p3p", "epnp"):
        raise ValueError("solver 只能是 'dlt'、'p3p' 或 'epnp'")
    sample_size = {"dlt": 6, "p3p": 3, "epnp": 4}[solver]
    if x.shape[0] < max(sample_size, min_inliers):
        raise ValueError(f"RANSAC PnP（{solver}）至少需要 {max(sample_size, min_inliers)} 个点")

    rng = np.random.default_rng(seed)
    n = x.shape[0]
    kk = np.asarray(k, dtype=np.float64)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_pose: tuple[np.ndarray, np.ndarray] | None = None

    iters = max_iters
    i = 0
    bearings = None
    if solver == "p3p":
        # 延迟 import：minimal_solvers 反过来依赖本模块的 _adaptive_iters，
        # 在文件顶部互相 import 会成环
        from .minimal_solvers import bearings_from_pixels, p3p as _p3p

        bearings = bearings_from_pixels(uv, kk)
    elif solver == "epnp":
        from .minimal_solvers import epnp as _epnp

    while i < iters and i < max_iters:
        idx = rng.choice(n, size=sample_size, replace=False)
        poses: list[tuple[np.ndarray, np.ndarray]] = []
        if solver == "dlt":
            try:
                poses = [pnp_dlt(x[idx], uv[idx], kk)]
            except ValueError:
                poses = []
        elif solver == "p3p":
            try:
                poses = _p3p(x[idx], bearings[idx])
            except ValueError:                   # 三点共线等退化配置
                poses = []
        else:
            try:
                poses = _epnp(x[idx], uv[idx], kk)
            except ValueError:                   # 四点共线等退化配置
                poses = []
        i += 1
        for rot, tvec in poses:
            proj = kk @ np.hstack([rot, tvec.reshape(3, 1)])
            mask = reprojection_error(proj, x, uv) < threshold
            count = int(mask.sum())
            if count > best_count:
                best_count, best_mask, best_pose = count, mask, (rot, tvec)
                iters = _adaptive_iters(
                    count / n, sample_size=sample_size, confidence=confidence, limit=max_iters
                )

    if best_pose is None or best_count < min_inliers:
        rot, tvec = pnp_dlt(x, uv, kk)
        rot, tvec, rms = pnp_refine(x, uv, kk, rot, tvec)
        return rot, tvec, np.zeros(n, dtype=bool), rms

    rot, tvec = best_pose
    rot, tvec, _rms = pnp_refine(x[best_mask], uv[best_mask], kk, rot, tvec)
    proj = kk @ np.hstack([rot, tvec.reshape(3, 1)])
    mask = reprojection_error(proj, x, uv) < threshold

    # 内点集变了 → 用新内点再精化一次，让位姿与判据自洽
    if mask.sum() >= min_inliers and not np.array_equal(mask, best_mask):
        rot, tvec, _rms = pnp_refine(x[mask], uv[mask], kk, rot, tvec)
        # 位姿变了，投影矩阵必须跟着重建——否则下面报的 RMS 是旧位姿的残差
        proj = kk @ np.hstack([rot, tvec.reshape(3, 1)])
    if not mask.any():
        return rot, tvec, mask, float("inf")
    err = reprojection_error(proj, x[mask], uv[mask])
    rms = float(np.sqrt(np.mean(err[np.isfinite(err)] ** 2)))
    return rot, tvec, mask, rms


# --------------------------------------------------------------------------- #
# 5. 手眼标定：AX = XB
# --------------------------------------------------------------------------- #
def solve_ax_xb(
    motions_a: list[tuple[np.ndarray, np.ndarray]],
    motions_b: list[tuple[np.ndarray, np.ndarray]],
    refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """手眼标定 ``A X = X B``，闭式解 + LM 精化。

    典型场景：相机装在机械臂末端，机械臂动一次得到一个**已知**的末端位姿
    变化 ``A``（机器人正运动学），相机看到标定板得到一个**估计**的位姿变化
    ``B``（视觉）。两者描述的是同一个物理运动在不同坐标系下的表达，于是

    .. math::

        R_A R_X = R_X R_B, \\qquad R_A t_X + t_A = R_X t_B + t_X

    **旋转**：用 ``vec(ABC) = (Cᵀ ⊗ A) vec(B)`` 把上式转成线性齐次方程

    .. math::

        \\big(I \\otimes R_A - R_B^\\top \\otimes I\\big)\\,\\mathrm{vec}(R_X) = 0

    多组运动堆起来取最小奇异向量，再投影到 ``SO(3)``——**不需要迭代**，
    也不需要像 Tsai 法那样把旋转向量乘 ``2sin(θ/2)`` 做特殊处理。

    **平移**：``(R_A − I) t_X = R_X t_B − t_A`` 是线性方程组，直接最小二乘。

    Args:
        motions_a: 长度 ≥ 2 的 ``(R, t)`` 列表，机器人侧运动。
        motions_b: 同长度的 ``(R, t)`` 列表，视觉侧运动。
        refine: 是否再用 LM 联合精化 6 个参数。

    Returns:
        ``(R_X, t_X, 残差)``，残差是"旋转误差(rad)"与"平移误差/尺度"的
        均方根合并值。

    Raises:
        ValueError: 运动组数不足或旋转轴过于单一（退化）。

    退化提示：所有运动都是**绕同一根轴**转时，``R_X`` 的旋转轴可以任意，
    解不唯一。实践中要让机械臂做两个姿态差异大、轴不平行的运动。
    """
    m = len(motions_a)
    if m != len(motions_b):
        raise ValueError("两组运动数量必须一致")
    if m < 2:
        raise ValueError("AX=XB 至少需要 2 组运动（单组只能定到旋转轴）")

    # ---- 旋转：Kronecker 零空间 ----
    blocks = []
    for (ra, _ta), (rb, _tb) in zip(motions_a, motions_b):
        ra = np.asarray(ra, dtype=np.float64)
        rb = np.asarray(rb, dtype=np.float64)
        blocks.append(np.kron(np.eye(3), ra) - np.kron(rb.T, np.eye(3)))
    _u, _s, vt = np.linalg.svd(np.vstack(blocks))
    rot_x = vt[-1].reshape(3, 3, order="F")
    # 齐次方程的 ±vec(R) 都是解，直接投影会挑错分支：若行列式为 -1，
    # 说明取到了 -R 这一支（project_to_so3 会把反射"修"成正交阵，
    # 但修出来的既不是 R 也不是 -R，实测误差正好 180°）。先翻转回来。
    if np.linalg.det(rot_x) < 0:
        rot_x = -rot_x
    rot_x = project_to_so3(rot_x)

    # ---- 平移：把已求出的 R_X 代进去，线性最小二乘 ----
    lhs = []
    rhs = []
    for (ra, ta), (_rb, tb) in zip(motions_a, motions_b):
        ra = np.asarray(ra, dtype=np.float64)
        lhs.append(ra - np.eye(3))
        rhs.append(rot_x @ np.asarray(tb, dtype=np.float64).reshape(3) - np.asarray(ta, dtype=np.float64).reshape(3))
    # rcond 必须给：所有运动绕同一轴时，堆叠的 (R_A − I) 只有一个零空间方向，
    # 秩亏 → 若不截断，那个 ~1e-16 的奇异值会被求逆放大成上万米的平移。
    # 截断后得到最小范数解，即"该方向不可观、按 0 处理"。
    t_x = np.linalg.lstsq(np.vstack(lhs), np.concatenate(rhs), rcond=1e-10)[0]

    # ---- LM 联合精化 ----
    if refine:
        scale = max(1.0, float(np.mean([np.linalg.norm(np.asarray(ta).reshape(3)) for _r, ta in motions_a])))

        def residuals(params: np.ndarray) -> np.ndarray:
            r = rodrigues(params[:3])
            t = params[3:6]
            res = []
            for (ra, ta), (rb, tb) in zip(motions_a, motions_b):
                ra = np.asarray(ra, dtype=np.float64)
                rb = np.asarray(rb, dtype=np.float64)
                # 旋转残差：R_A R_X R_Bᵀ R_Xᵀ 应为单位阵，取旋转向量
                res.append(rot_to_rvec(ra @ r @ rb.T @ r.T))
                # 平移残差除以尺度，让两项量纲可比（否则平移项的数值主导优化）
                res.append(
                    (
                        ra @ t + np.asarray(ta, dtype=np.float64).reshape(3)
                        - r @ np.asarray(tb, dtype=np.float64).reshape(3)
                        - t
                    )
                    / scale
                )
            return np.concatenate(res)

        params = _levenberg_marquardt(
            residuals, np.concatenate([rot_to_rvec(rot_x), t_x]), iters=50
        )
        rot_x = rodrigues(params[:3])
        t_x = params[3:6].copy()

    res = []
    for (ra, ta), (rb, tb) in zip(motions_a, motions_b):
        ra = np.asarray(ra, dtype=np.float64)
        rb = np.asarray(rb, dtype=np.float64)
        res.append(rot_to_rvec(ra @ rot_x @ rb.T @ rot_x.T))
        res.append(
            ra @ t_x + np.asarray(ta, dtype=np.float64).reshape(3)
            - rot_x @ np.asarray(tb, dtype=np.float64).reshape(3)
            - t_x
        )
    res_arr = np.concatenate(res)
    return rot_x, t_x, float(np.sqrt(np.mean(res_arr ** 2)))


# --------------------------------------------------------------------------- #
# 6. 内部工具：数值 Jacobian + Levenberg–Marquardt
# --------------------------------------------------------------------------- #
def _adaptive_iters(
    inlier_ratio: float, sample_size: int, confidence: float, limit: int
) -> int:
    """RANSAC 自适应迭代次数：``N = log(1−p) / log(1−wᵏ)``。

    这里有个容易踩的数值坑：内点率很高时 ``wᵏ`` 会小到让 ``1 − wᵏ``
    在双精度下**恰好等于 1.0**（下溢），``log(1.0) = 0``，随后就是除零 →
    ``inf`` → ``int()`` 抛 OverflowError。所以分母必须用 ``log1p(-wᵏ)``，
    它直接算 ``log(1 − wᵏ)``，不经过"先减后取对数"的抵消。
    """
    w = float(inlier_ratio)
    if w >= 1.0:
        return 0
    if w <= 0.0:
        return limit
    denom = np.log1p(-(w ** sample_size))
    if denom >= 0.0:                      # 理论上不会发生，防御性处理
        return limit
    needed = np.log(1.0 - confidence) / denom
    return int(min(float(limit), max(1.0, np.ceil(needed))))


def _numeric_jacobian(fn, params: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """中心差分求 Jacobian，步长按参数自身量级缩放。"""
    base = np.asarray(params, dtype=np.float64).reshape(-1)
    r0 = np.asarray(fn(base), dtype=np.float64).reshape(-1)
    jac = np.zeros((r0.size, base.size), dtype=np.float64)
    for i in range(base.size):
        step = eps * max(1.0, abs(base[i]))
        delta = np.zeros_like(base)
        delta[i] = step
        jac[:, i] = (np.asarray(fn(base + delta)).ravel() - np.asarray(fn(base - delta)).ravel()) / (2.0 * step)
    return jac


def _levenberg_marquardt(fn, params: np.ndarray, iters: int = 40) -> np.ndarray:
    """通用 LM：最小化 ``½‖fn(x)‖²``，阻尼系数按增益比自适应调整。

    只依赖数值 Jacobian，所以对任意参数化都适用；代价是每轮 ``6`` 次
    额外求值（6 参数时），在本模块的规模（点数 ≤ 数百）完全可接受。
    """
    x = np.asarray(params, dtype=np.float64).reshape(-1).copy()
    r = np.asarray(fn(x), dtype=np.float64).reshape(-1)
    cost = 0.5 * float(r @ r)
    lam = 1e-3

    for _ in range(iters):
        jac = _numeric_jacobian(fn, x)
        jtj = jac.T @ jac
        grad = jac.T @ r
        improved = False
        for _try in range(10):
            try:
                step = np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-12), -grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            candidate = x + step
            r_new = np.asarray(fn(candidate), dtype=np.float64).reshape(-1)
            cost_new = 0.5 * float(r_new @ r_new)
            if cost_new < cost:
                # 增益比 ρ 粗略地用代价下降比例代替，够用且稳
                x, r, cost = candidate, r_new, cost_new
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam = min(lam * 5.0, 1e9)
        if not improved or np.linalg.norm(step) < 1e-10:
            break
    return x
