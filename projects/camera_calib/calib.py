"""相机标定：张正友标定法 + 5 参数 Brown–Conrady 畸变矫正（纯 NumPy 实现，不用 OpenCV）。

为什么要标定
------------
相机把三维世界压成二维像素，这个过程由**内参** ``K``（焦距、主点、像素纵横比）
和**畸变**描述。不做标定，所有"用像素算出的物理量"都会系统性偏——测量尺寸差百分比、
拼接错位、位姿估计发散。工业视觉里标定是所有几何任务的第 0 步。

完整流水线
----------

.. code-block:: text

    棋盘格多视角照片 ──▶ 角点检测 + 亚像素精化   （algobox.vision.corners）
                          │
                          ▼
                    每视角单应 H_i（DLT）
                          │
                          ▼
            绝对二次曲线约束 ──▶ 内参初值 K    （Zhang 1999 线性解）
                          │
                          ▼
                 K + H_i ──▶ 外参 R_i, t_i    （正交化投影回 SO(3)）
                          │
                          ▼
       Levenberg–Marquardt 最小化重投影误差 ──▶ K, k1, k2 (+ p1, p2, k3)
                          │
                          ▼
                    去畸变（逆向映射 + 双线性重采样）

数学模型
--------
三维点 ``X`` 先经外参到相机系，再归一化投影，最后加**完整 Brown–Conrady 畸变**
（径向 ``k1,k2,k3`` + 切向 ``p1,p2``）并乘内参：

.. math::

    X_c = R X + t, \\quad
    x = X_c/X_c^z, \\ y = Y_c/X_c^z, \\quad
    r^2 = x^2 + y^2

    d_r = 1 + k_1 r^2 + k_2 r^4 + k_3 r^6

    x_d = x\\,d_r + \\underbrace{2p_1xy + p_2(r^2 + 2x^2)}_{\\text{切向}}
    \\\\
    y_d = y\\,d_r + \\underbrace{p_1(r^2 + 2y^2) + 2p_2xy}_{\\text{切向}}

    \\begin{bmatrix} u \\\\ v \\\\ 1 \\end{bmatrix}
    = K \\begin{bmatrix} x_d \\\\ y_d \\\\ 1 \\end{bmatrix},
    \\qquad
    K = \\begin{bmatrix} f_x & 0 & c_x \\\\ 0 & f_y & c_y \\\\ 0 & 0 & 1 \\end{bmatrix}

畸变参数按 OpenCV 的顺序组织：``dist = (k1, k2, p1, p2, k3)``；也接受只给
``(k1, k2)`` 的旧写法（缺的项按 0 处理）。切向项来自镜头与传感器平面不平行，
``k3`` 控制离轴更远处的径向弯曲，广角镜头缺了它们会在画面边缘留下几个像素的
系统残差。

未知量最多 9 个（``fx, fy, cx, cy, k1, k2, p1, p2, k3``）加每个视角 6 个外参，
而每个视角贡献 40 个角点 × 2 个方程——严重超定，所以标定本质上是个
**非线性最小二乘**问题，线性解只用来当初始值。``calibrate`` 的 ``dist_mode``
可以选择只解径向（默认 ``"radial2"``）、加上切向（``"tangential"``）或全 5 项
（``"full"``）。

实现边界（写在前面，避免过度承诺）
----------------------------------
* 畸变模型是 Brown–Conrady 多项式（含切向与 ``k3``），不是鱼眼的等距/立体投影
  模型；视野接近 180° 的超广角镜头仍会出现模型外残差。
* 假设像素是**正方形**、无倾斜（LM 精修里把 ``γ`` 固定为 0），工业相机加
  非方形像元时 ``fx ≠ fy`` 仍能解出，但 ``γ`` 会被吸收进 ``fx``。
* 棋盘格**网格标号**依赖靶标在图中大致正立（见 ``projects/camera_calib`` 的说明），
  不是 OpenCV ``findChessboardCorners`` 那种全自动检测。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "homography_dlt",
    "zhang_intrinsics",
    "extrinsics_from_homography",
    "rodrigues",
    "rot_to_rvec",
    "project_points",
    "reprojection_rms",
    "calibrate",
    "distort_points",
    "undistort_points",
    "undistort_image",
    "CalibrationResult",
]


# --------------------------------------------------------------------------- #
# 1. 单应矩阵：归一化 DLT
# --------------------------------------------------------------------------- #
def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley 归一化：平移到质心、缩放到平均距离 √2。

    为什么要归一化：DLT 的方程里同时出现像素坐标（量级 10²）和它们的乘积
    （量级 10⁴），设计矩阵的条件数能到 10⁶ 以上，SVD 出来的解在数值上不可信。
    归一化后所有坐标量级都是 1，条件数立刻回到 10¹ 量级——这是实现 DLT 时
    **最容易漏掉、后果最严重**的一步。
    """
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.sqrt((shifted**2).sum(axis=1)).mean()
    scale = np.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0
    t = np.array(
        [[scale, 0.0, -scale * centroid[0]], [0.0, scale, -scale * centroid[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    homo = np.hstack([pts, np.ones((pts.shape[0], 1))])
    return (t @ homo.T).T[:, :2], t


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """由 ≥4 组对应点解单应矩阵 ``H``（``dst ~ H · src``）。

    每组对应点给两个线性方程：

    .. math::

        \\begin{bmatrix}
        -x & -y & -1 & 0 & 0 & 0 & ux & uy & u \\\\
         0 &  0 &  0 & -x & -y & -1 & vx & vy & v
        \\end{bmatrix} h = 0

    ``h`` 是 ``H`` 拉直后的 9 维向量，在约束 ``|h| = 1`` 下取 ``A^T A`` 最小
    特征向量——即 ``A`` 的最小奇异值对应的右奇异向量。

    Args:
        src: ``(N, 2)`` 源点（平面靶标坐标）。
        dst: ``(N, 2)`` 目标点（像素坐标）。

    Returns:
        ``(3, 3)`` 单应矩阵，``H[2, 2] = 1``。

    Raises:
        ValueError: 点数不足 4 或点共线（退化）。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 4 or src.shape != dst.shape:
        raise ValueError("单应矩阵至少需要 4 组对应点，且两组点形状一致")

    s_n, t_s = _normalize_points(src)
    d_n, t_d = _normalize_points(dst)

    n = s_n.shape[0]
    a = np.zeros((2 * n, 9), dtype=np.float64)
    x, y = s_n[:, 0], s_n[:, 1]
    u, v = d_n[:, 0], d_n[:, 1]
    a[0::2, 0:3] = np.stack([-x, -y, -np.ones(n)], axis=1)
    a[0::2, 6:9] = np.stack([u * x, u * y, u], axis=1)
    a[1::2, 3:5] = np.stack([-x, -y], axis=1)
    a[1::2, 5] = -1.0
    a[1::2, 6:9] = np.stack([v * x, v * y, v], axis=1)

    _, s, vt = np.linalg.svd(a)
    if s[-2] < 1e-12:  # 有效秩不足 → 点退化（共线）
        raise ValueError("对应点退化（共线或重复），无法求解单应")
    h_n = vt[-1].reshape(3, 3)

    # 反归一化：H = T_dst⁻¹ · H_n · T_src
    h = np.linalg.inv(t_d) @ h_n @ t_s
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    return h


# --------------------------------------------------------------------------- #
# 2. 张正友线性解内参
# --------------------------------------------------------------------------- #
def _v_row(h: np.ndarray, i: int, j: int) -> np.ndarray:
    """绝对二次曲线约束的系数行 ``v_ij``。

    ``H = [h1 h2 h3]``，约束来自旋转矩阵列向量的正交性
    ``h_iᵀ K⁻ᵀ K⁻¹ h_j = 0``（i≠j）与等长性 ``h1ᵀ B h1 = h2ᵀ B h2``，
    其中 ``B = K⁻ᵀ K⁻¹`` 是 3×3 对称阵，只有 6 个独立元：

    .. math::

        B = \\begin{bmatrix} B_{11} & B_{12} & B_{13} \\\\
                            B_{12} & B_{22} & B_{23} \\\\
                            B_{13} & B_{23} & B_{33} \\end{bmatrix}
    """
    return np.array(
        [
            h[0, i] * h[0, j],
            h[0, i] * h[1, j] + h[1, i] * h[0, j],
            h[1, i] * h[1, j],
            h[2, i] * h[0, j] + h[0, i] * h[2, j],
            h[2, i] * h[1, j] + h[1, i] * h[2, j],
            h[2, i] * h[2, j],
        ],
        dtype=np.float64,
    )


def zhang_intrinsics(homographies: list[np.ndarray]) -> np.ndarray:
    """由多个视角的单应矩阵线性求解内参 ``K``。

    每个视角给两行方程 ``[v12ᵀ; (v11 − v22)ᵀ] b = 0``，``b`` 是 ``B`` 的 6 个
    独立元。两个视角就够定 6 个未知量，实际用 3 个以上视角让解更稳。

    得到 ``B`` 后按闭式公式反解内参（Zhang 1999, Appendix A）：

    .. math::

        v_0 = \\frac{B_{12}B_{13} - B_{11}B_{23}}{B_{11}B_{22} - B_{12}^2}, \\qquad
        \\lambda = B_{33} - \\frac{B_{13}^2 + v_0(B_{12}B_{13} - B_{11}B_{23})}{B_{11}}

        \\alpha = \\sqrt{\\lambda / B_{11}}, \\quad
        \\beta = \\sqrt{\\frac{\\lambda B_{11}}{B_{11}B_{22} - B_{12}^2}}

    Args:
        homographies: 每个视角一个 ``(3, 3)`` 单应矩阵（靶标平面 → 像素）。

    Returns:
        ``(3, 3)`` 内参矩阵 ``K``。

    Raises:
        ValueError: 视角少于 2 个，或解出的焦距不是实数（说明配置退化）。
    """
    if len(homographies) < 2:
        raise ValueError("线性解内参至少需要 2 个视角")

    rows = []
    for h in homographies:
        rows.append(_v_row(h, 0, 1))
        rows.append(_v_row(h, 0, 0) - _v_row(h, 1, 1))
    a = np.asarray(rows, dtype=np.float64)

    _, _, vt = np.linalg.svd(a)
    b = vt[-1]
    # b 的符号任意，统一成 B11 > 0（等价于 λ > 0，焦距才有实数解）
    if b[0] < 0:
        b = -b
    b11, b12, b22, b13, b23, b33 = b

    denom = b11 * b22 - b12 * b12
    if abs(denom) < 1e-15 or abs(b11) < 1e-15:
        raise ValueError("内参退化：单应矩阵的旋转约束不足（视角太接近或靶标尺寸未知）")

    v0 = (b12 * b13 - b11 * b23) / denom
    lam = b33 - (b13 * b13 + v0 * (b12 * b13 - b11 * b23)) / b11
    if lam / b11 <= 0:
        raise ValueError("内参退化：λ/B11 ≤ 0，焦距无实数解")

    alpha = np.sqrt(lam / b11)
    beta = np.sqrt(lam * b11 / denom)
    gamma = -b12 * alpha * alpha * beta / lam
    u0 = gamma * v0 / beta - b13 * alpha * alpha / lam

    return np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 3. 外参：从单应矩阵分解出 R, t
# --------------------------------------------------------------------------- #
def extrinsics_from_homography(h: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """由 ``H = λ K [r1 r2 t]`` 分解出旋转与平移。

    直接由 ``K⁻¹H`` 取三列会得到**数值上不正交**的 ``r1, r2``（噪声导致），
    必须再投影回 SO(3)：对 ``[r1 r2 r3]`` 做 SVD ``U S Vᵀ``，取 ``R = U Vᵀ``，
    并强制 ``det(R) = +1``（否则会得到"镜像"的相机位姿）。

    Returns:
        ``(R, t)``：``(3, 3)`` 旋转、``(3,)`` 平移，满足 ``X_cam = R X + t``。
    """
    k_inv = np.linalg.inv(np.asarray(k, dtype=np.float64))
    h = np.asarray(h, dtype=np.float64)
    h1 = k_inv @ h[:, 0]
    h2 = k_inv @ h[:, 1]
    h3 = k_inv @ h[:, 2]

    lam = 1.0 / max(np.linalg.norm(h1), np.linalg.norm(h2), 1e-12)
    r1, r2, t = lam * h1, lam * h2, lam * h3

    # 靶标必须在相机前方：t_z < 0 说明整体符号取反了，把 r1、r2、t 一起翻
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t

    r3 = np.cross(r1, r2)
    rot = np.stack([r1, r2, r3], axis=1)

    u, _, vt = np.linalg.svd(rot)
    rot = u @ vt
    if np.linalg.det(rot) < 0:  # 反射修正
        rot = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return rot, t


# 旋转表示（旋转向量 ↔ 旋转矩阵）与多视图几何共用同一份实现，
# 避免"标定用一套公式、位姿估计用另一套"的分叉——这类重复实现
# 往往在 180° 附近或零旋转处表现不一致，是很难查的 bug。
from algobox.vision.geometry import rodrigues, rot_to_rvec  # noqa: E402


# --------------------------------------------------------------------------- #
# 4. 投影与畸变（5 参数 Brown–Conrady：k1, k2, p1, p2, k3）
# --------------------------------------------------------------------------- #
def _unpack_dist(dist: np.ndarray | None) -> tuple[float, float, float, float, float]:
    """把任意长度（0~5）的畸变向量补零成 ``(k1, k2, p1, p2, k3)``。

    缺省项为 0 意味着旧的 ``dist = (k1, k2)`` 写法仍然有效（等价于无切向、
    无 k3），而新代码可以直接传 5 个参数，对齐 OpenCV ``distCoeffs`` 的顺序。
    """
    if dist is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    d = np.asarray(dist, dtype=np.float64).ravel()
    if d.size > 5:
        raise ValueError("畸变参数最多 5 个，顺序为 (k1, k2, p1, p2, k3)")
    vals = [0.0, 0.0, 0.0, 0.0, 0.0]
    vals[: d.size] = [float(v) for v in d]
    return vals[0], vals[1], vals[2], vals[3], vals[4]


def _distort_normalized(
    x: np.ndarray, y: np.ndarray, k1: float, k2: float, p1: float, p2: float, k3: float
) -> tuple[np.ndarray, np.ndarray]:
    """归一化坐标加 Brown–Conrady 畸变（径向三阶 + 切向二阶）。"""
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def project_points(
    object_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    """三维点 → 像素坐标（含 5 参数畸变）。

    Args:
        object_points: ``(N, 3)`` 世界坐标（棋盘格用 ``z = 0`` 的平面点）。
        rvec: 旋转向量，长度 3。
        tvec: 平移向量，长度 3。
        k: ``(3, 3)`` 内参。
        dist: ``(k1, k2, p1, p2, k3)``，可只给前 2 项；``None`` 表示无畸变。

    Returns:
        ``(N, 2)`` 像素坐标。
    """
    pts = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    rot = rodrigues(rvec)
    cam = pts @ rot.T + np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    z = cam[:, 2]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)  # 防除零（理论上靶标都在前方）
    x = cam[:, 0] / z
    y = cam[:, 1] / z

    k1, k2, p1, p2, k3 = _unpack_dist(dist)
    xd, yd = _distort_normalized(x, y, k1, k2, p1, p2, k3)

    kmat = np.asarray(k, dtype=np.float64)
    return np.stack(
        [
            kmat[0, 0] * xd + kmat[0, 1] * yd + kmat[0, 2],
            kmat[1, 1] * yd + kmat[1, 2],
        ],
        axis=1,
    )


def distort_points(points: np.ndarray, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """理想（针孔）像素坐标 → 带畸变的像素坐标，与 ``project_points`` 同模型。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    kmat = np.asarray(k, dtype=np.float64)
    x = (pts[:, 0] - kmat[0, 2]) / kmat[0, 0]
    y = (pts[:, 1] - kmat[1, 2]) / kmat[1, 1]
    k1, k2, p1, p2, k3 = _unpack_dist(dist)
    xd, yd = _distort_normalized(x, y, k1, k2, p1, p2, k3)
    return np.stack([kmat[0, 0] * xd + kmat[0, 2], kmat[1, 1] * yd + kmat[1, 2]], axis=1)


def undistort_points(
    points: np.ndarray, k: np.ndarray, dist: np.ndarray, iterations: int = 30
) -> np.ndarray:
    """带畸变像素坐标 → 理想像素坐标（二维牛顿法反解）。

    畸变模型是正向解析式

    .. math::

        x_d = x\\,d_r + 2p_1xy + p_2(r^2 + 2x^2), \\quad
        y_d = y\\,d_r + p_1(r^2 + 2y^2) + 2p_2xy

    **没有解析反函数**。只有径向项时可以把径向因子提到左边做不动点迭代
    ``x ← x_d / d_r``；一旦加上切向项，``x_d`` 同时依赖 ``x`` 和 ``y``，把
    ``2p1xy + …`` 减掉再除 ``d_r`` 的固定点迭代对强畸变会震荡。这里改用
    **二维牛顿法**：解 ``F(x, y) = (x_d(x, y), y_d(x, y)) − (x_d^*, y_d^*)=0``，
    每步用 2×2 解析 Jacobian（见下）做一次线性求解：

    .. math::

        \\frac{\\partial x_d}{\\partial x} = d_r + 2x^2 d_r' + 2p_1 y + 6p_2 x, \\qquad
        \\frac{\\partial x_d}{\\partial y} = 2xy\\,d_r' + 2p_1 x + 2p_2 y

        d_r' = \\frac{\\partial d_r}{\\partial(r^2)} = k_1 + 2k_2 r^2 + 3k_3 r^4

    从 ``(x_d, y_d)`` 出发，对常规广角畸变 4~6 次迭代到机器精度；带一步回溯
    （整步残差变大则减半），避免极端畸变下过冲到无实根区。

    Args:
        points: ``(N, 2)`` 像素坐标。
        k: 内参。
        dist: ``(k1, k2, p1, p2, k3)``（可只给前 2 项）。
        iterations: 最大牛顿迭代次数，默认 30。

    Returns:
        ``(N, 2)`` 无畸变模型下的坐标。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    kmat = np.asarray(k, dtype=np.float64)
    k1, k2, p1, p2, k3 = _unpack_dist(dist)
    if max(abs(k1), abs(k2), abs(p1), abs(p2), abs(k3)) < 1e-15:
        return pts.copy()

    xd_t = (pts[:, 0] - kmat[0, 2]) / kmat[0, 0]
    yd_t = (pts[:, 1] - kmat[1, 2]) / kmat[1, 1]
    x, y = xd_t.copy(), yd_t.copy()

    def evaluate(xv: np.ndarray, yv: np.ndarray):
        xt, yt = _distort_normalized(xv, yv, k1, k2, p1, p2, k3)
        fx = xt - xd_t
        fy = yt - yd_t
        r2 = xv * xv + yv * yv
        dr = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        # d d_r / d r²；不是 d d_r / d x（后者还要乘 2x）
        drp = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2
        j11 = dr + 2.0 * xv * xv * drp + 2.0 * p1 * yv + 6.0 * p2 * xv
        j12 = 2.0 * xv * yv * drp + 2.0 * p1 * xv + 2.0 * p2 * yv
        j22 = dr + 2.0 * yv * yv * drp + 6.0 * p1 * yv + 2.0 * p2 * xv
        return fx, fy, j11, j12, j22

    for _ in range(int(iterations)):
        fx, fy, j11, j12, j22 = evaluate(x, y)
        err = np.maximum(np.abs(fx), np.abs(fy))
        if err.size == 0 or float(err.max()) < 1e-13:
            break
        det = j11 * j22 - j12 * j12
        # Jacobian 退化（极端畸变折叠处）保持原值，不改坏其余点
        safe = np.abs(det) > 1e-14
        inv = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)
        dx = (j22 * fx - j12 * fy) * inv
        dy = (-j12 * fx + j11 * fy) * inv
        # 回溯：整步残差变大（过冲到无实根区）就减半，最多退两次
        base = fx * fx + fy * fy
        scale = np.ones_like(x)
        for _ in range(2):
            x_try = x - scale * dx
            y_try = y - scale * dy
            xt, yt = _distort_normalized(x_try, y_try, k1, k2, p1, p2, k3)
            new = (xt - xd_t) ** 2 + (yt - yd_t) ** 2
            improve = new < base
            scale = np.where(improve | (scale < 1.0), scale, scale * 0.5)
            if scale.size == 0 or not np.any(~improve):
                break
        x = x - scale * dx
        y = y - scale * dy

    return np.stack([kmat[0, 0] * x + kmat[0, 2], kmat[1, 1] * y + kmat[1, 2]], axis=1)


def _sample_bilinear(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """双线性插值采样，越界返回 0。支持 2D 与 3D（H, W, C）。"""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0

    def at(yy, xx):
        # 越界像素取 0（去畸变后图像边缘会略微收缩，留一圈背景比拉伸便宜）
        valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        out = img[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
        if img.ndim == 3:
            valid = valid[..., None]  # 让掩码沿通道广播
        return np.where(valid, out, 0.0)

    def blend(a, b, t):
        # 3D 图（H,W,C）时把权重扩成 (H,W,1)，与通道维对齐
        return a * (1.0 - (t[..., None] if img.ndim == 3 else t)) + b * (
            t[..., None] if img.ndim == 3 else t
        )

    top = blend(at(y0, x0), at(y0, x0 + 1), fx)
    bottom = blend(at(y0 + 1, x0), at(y0 + 1, x0 + 1), fx)
    return blend(top, bottom, fy)


def undistort_image(
    image: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
    new_k: np.ndarray | None = None,
    out_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """去畸变：**逆向映射**重采样。

    正向映射（把源像素投到目标位置）会在目标图留下空洞——畸变拉伸处像素
    被拉稀，采样点不落在整数网格上。所以必须反过来：遍历**目标**像素，
    计算它对应源图的哪个位置，再双线性取值。这样目标图每个像素都被填满。

    Args:
        image: ``(H, W)`` 或 ``(H, W, C)`` 的畸变图像。
        k: 内参。
        dist: ``(k1, k2)``。
        new_k: 输出图的"理想内参"，默认与 ``k`` 相同。若传入 ``cx' = W/2``
            这类修正值，可把主点拉回图像中心。
        out_shape: ``(H, W)``，默认与输入一致。

    Returns:
        去畸变后的图像，尺寸 ``out_shape``。
    """
    img = np.asarray(image, dtype=np.float64)
    src_h, src_w = img.shape[:2]
    out_h, out_w = out_shape if out_shape is not None else (src_h, src_w)
    kmat = np.asarray(k, dtype=np.float64)
    k_new = kmat if new_k is None else np.asarray(new_k, dtype=np.float64)

    # 目标像素网格（= 理想模型下的像素坐标）。
    # 坐标约定：像素索引 k 的**连续坐标就是 k**（与 project_points 一致），
    # 所以这里不加 0.5，下面的采样也不减 0.5。
    us = np.arange(out_w, dtype=np.float64)
    vs = np.arange(out_h, dtype=np.float64)
    grid_u, grid_v = np.meshgrid(us, vs)
    xn = (grid_u - k_new[0, 2]) / k_new[0, 0]
    yn = (grid_v - k_new[1, 2]) / k_new[1, 1]
    # 归一化坐标换回**原相机**的像素坐标，才能加畸变（distort_points 收像素坐标）
    u0 = kmat[0, 0] * xn + kmat[0, 2]
    v0 = kmat[1, 1] * yn + kmat[1, 2]
    pts = distort_points(np.stack([u0.ravel(), v0.ravel()], axis=1), kmat, dist)
    xs = pts[:, 0].reshape(out_h, out_w)
    ys = pts[:, 1].reshape(out_h, out_w)
    return _sample_bilinear(img, xs, ys)


# --------------------------------------------------------------------------- #
# 5. 标定主流程
# --------------------------------------------------------------------------- #
@dataclass
class CalibrationResult:
    """标定结果。字段命名与 OpenCV ``calibrateCamera`` 的输出对齐，便于对照。

    ``dist`` 始终是 5 维 ``(k1, k2, p1, p2, k3)``；``dist_mode`` 没有估计的项为 0。
    """

    k: np.ndarray
    dist: np.ndarray
    rvecs: list[np.ndarray]
    tvecs: list[np.ndarray]
    rms: float
    per_view_rms: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def fx(self) -> float:
        return float(self.k[0, 0])

    @property
    def fy(self) -> float:
        return float(self.k[1, 1])

    @property
    def cx(self) -> float:
        return float(self.k[0, 2])

    @property
    def cy(self) -> float:
        return float(self.k[1, 2])

    @property
    def k1(self) -> float:
        return float(self.dist[0])

    @property
    def k2(self) -> float:
        return float(self.dist[1])

    @property
    def p1(self) -> float:
        return float(self.dist[2])

    @property
    def p2(self) -> float:
        return float(self.dist[3])

    @property
    def k3(self) -> float:
        return float(self.dist[4])


def reprojection_rms(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray | None = None,
) -> float:
    """单视角重投影 RMS（像素）。"""
    proj = project_points(object_points, rvec, tvec, k, dist)
    err = np.linalg.norm(proj - np.asarray(image_points, dtype=np.float64), axis=1)
    return float(np.sqrt((err * err).mean()))


# 畸变参数顺序固定为 OpenCV 的 (k1, k2, p1, p2, k3)
_DIST_NAMES = ("k1", "k2", "p1", "p2", "k3")
# 各档 dist_mode 允许自由优化的畸变下标（固定项保持 0）
_DIST_MODES: dict[str, tuple[int, ...]] = {
    "none": (),
    "radial2": (0, 1),
    "tangential": (0, 1, 2, 3),
    "full": (0, 1, 2, 3, 4),
}
_INTRINSIC_DIM = 9  # fx, fy, cx, cy, k1, k2, p1, p2, k3


def _params_to_state(params: np.ndarray, n_views: int) -> tuple[np.ndarray, list, list]:
    """把平铺的参数向量拆成 ``(K, rvecs, tvecs)``。

    布局：``[fx, fy, cx, cy, k1, k2, p1, p2, k3]`` + 每个视角 ``[rvec(3), tvec(3)]``。
    内参块长度是 9（前 4 个是内参、后 5 个是畸变），所以外参从下标 9 开始——
    这里写成 ``4 + 6i`` 会让 ``rvec`` 与畸变参数重叠，是最容易写错的一处。
    """
    fx, fy, cx, cy = params[0:4]
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    base = _INTRINSIC_DIM
    rvecs = [params[base + 6 * i : base + 3 + 6 * i].copy() for i in range(n_views)]
    tvecs = [params[base + 3 + 6 * i : base + 6 + 6 * i].copy() for i in range(n_views)]
    return k, rvecs, tvecs


def _residuals(
    params: np.ndarray,
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
) -> np.ndarray:
    """把所有视角的重投影残差拼成一个长向量（LM 优化的目标）。

    ``params[4:9]`` 始终作为 5 维畸变向量传入；哪些分量参与优化由 ``free_mask``
    决定（未估计的分量恒为 0，对投影没有影响），不需要在这里分情况。
    """
    n_views = len(object_points)
    k, rvecs, tvecs = _params_to_state(params, n_views)
    dist = params[4:9]
    chunks = []
    for i in range(n_views):
        proj = project_points(object_points[i], rvecs[i], tvecs[i], k, dist)
        chunks.append((proj - image_points[i]).ravel())
    return np.concatenate(chunks)


def _levenberg_marquardt(
    params0: np.ndarray,
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    free_mask: np.ndarray,
    max_iter: int = 60,
    tol: float = 1e-10,
) -> np.ndarray:
    """Levenberg–Marquardt 精修。雅可比用**前向差分**近似。

    为什么不用解析雅可比：参数里有 ``rvec``，要把 ``∂R/∂r`` 展开成 3×3×3
    张量再和点的坐标做缩并，推导长、易错，而这里参数只有
    ``9 + 6·视角数`` 个（10 个视角也就 69 个），一次前向差分只多花一次残差
    计算（几十微秒），完全不影响结果。工程上用数值雅可比是合理选择。

    LM 相比高斯-牛顿多了一个阻尼项 ``λ·diag(JᵀJ)``：残差下降就减小 ``λ``
    趋向高斯-牛顿（二阶收敛），发散就加大 ``λ`` 退化成一阶梯度下降，
    两种极端之间自动切换，是标定这类"初值不完全可信"问题的稳妥选择。
    """
    params = params0.copy()
    r = _residuals(params, object_points, image_points)
    cost = float(r @ r)
    lam = 1e-3

    def jacobian(p: np.ndarray) -> np.ndarray:
        n = p.size
        j = np.zeros((r.size, n), dtype=np.float64)
        for idx in range(n):
            if not free_mask[idx]:
                continue
            h = 1e-6 * max(1.0, abs(p[idx]))
            step = np.zeros(n)
            step[idx] = h
            j[:, idx] = (_residuals(p + step, object_points, image_points) - r) / h
        return j

    for _ in range(int(max_iter)):
        free = np.flatnonzero(free_mask)
        if free.size == 0:
            break
        j = jacobian(params)
        jf = j[:, free]
        a = jf.T @ jf
        g = jf.T @ r
        improved = False
        for _ in range(8):  # 内层：调 λ 直到这一步确实下降
            damp = a + lam * np.diag(np.maximum(np.diag(a), 1e-12))
            try:
                delta = np.linalg.solve(damp, -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            trial = params.copy()
            trial[free] += delta
            r_try = _residuals(trial, object_points, image_points)
            cost_try = float(r_try @ r_try)
            if cost_try < cost:
                params, r = trial, r_try
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 10.0
        if not improved or abs(cost - cost_try) < tol * max(cost, 1e-12):
            break
        cost = cost_try
    return params


def calibrate(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int] | None = None,
    refine: bool = True,
    estimate_distortion: bool = True,
    dist_mode: str = "radial2",
    max_iter: int = 60,
) -> CalibrationResult:
    """完整标定：线性张正友解 → （可选）LM 精修。

    Args:
        object_points: 每个视角的 ``(N, 3)`` 靶标坐标（``z = 0``），顺序必须一致。
        image_points: 每个视角的 ``(N, 2)`` 检测到的像素坐标，与上者一一对应。
        image_size: ``(H, W)``，目前只用于校验角点是否越界，可为 ``None``。
        refine: 是否做 LM 非线性精修。``False`` 时只输出线性解，
            用于对照"线性解够不够"。
        estimate_distortion: 是否估计畸变。``False`` 等价于 ``dist_mode="none"``
            （保留这个参数是为了兼容旧调用）。
        dist_mode: 估计哪些畸变分量：

            * ``"none"`` —— 针孔模型，5 个畸变参数全为 0；
            * ``"radial2"``（默认）—— 只解 ``k1, k2``，与旧版行为一致；
            * ``"tangential"`` —— 解 ``k1, k2, p1, p2``（加切向、不含 k3）；
            * ``"full"`` —— 解全部 5 个 ``k1, k2, p1, p2, k3``，广角镜头用。
        max_iter: LM 最大迭代轮数，默认 60。

    Returns:
        :class:`CalibrationResult`，``dist`` 固定为 ``(k1, k2, p1, p2, k3)``。

    Raises:
        ValueError: 输入视角数不一致、点数不匹配，或某视角少于 4 个点；
            ``dist_mode`` 非法。
    """
    if not estimate_distortion:
        dist_mode = "none"
    if dist_mode not in _DIST_MODES:
        raise ValueError(f"未知的 dist_mode {dist_mode!r}，可选：{sorted(_DIST_MODES)}")
    if len(object_points) != len(image_points):
        raise ValueError("object_points 与 image_points 的视角数必须一致")
    if len(object_points) < 2:
        raise ValueError("至少需要 2 个视角")

    obj_list = [np.asarray(o, dtype=np.float64).reshape(-1, 3) for o in object_points]
    img_list = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in image_points]
    for i, (o, p) in enumerate(zip(obj_list, img_list)):
        if o.shape[0] != p.shape[0] or o.shape[0] < 4:
            raise ValueError(f"第 {i} 个视角的靶标点数与角点数不匹配（或少于 4 个）")
    if image_size is not None:
        h, w = image_size
        for i, p in enumerate(img_list):
            if np.any(p[:, 0] < -1) or np.any(p[:, 0] > w) or np.any(p[:, 1] < -1) or np.any(p[:, 1] > h):
                raise ValueError(f"第 {i} 个视角的角点越出图像边界")

    # --- 线性初值 ---
    homographies = [
        homography_dlt(o[:, :2], p) for o, p in zip(obj_list, img_list)
    ]
    k0 = zhang_intrinsics(homographies)
    rvecs, tvecs = [], []
    for h in homographies:
        rot, t = extrinsics_from_homography(h, k0)
        rvecs.append(rot_to_rvec(rot))
        tvecs.append(t)

    params = np.concatenate(
        [[k0[0, 0], k0[1, 1], k0[0, 2], k0[1, 2], 0.0, 0.0, 0.0, 0.0, 0.0]]
        + [np.concatenate([rvecs[i], tvecs[i]]) for i in range(len(obj_list))]
    )

    if refine:
        # 自由度：内参 4 个（γ 固定为 0）+ 选定的畸变分量 + 每视角 6 个外参
        free = np.ones(params.size, dtype=bool)
        active = set(_DIST_MODES[dist_mode])
        for j, name in enumerate(_DIST_NAMES):
            if j not in active:
                free[4 + j] = False
                params[4 + j] = 0.0
        params = _levenberg_marquardt(
            params, obj_list, img_list, free, max_iter=max_iter
        )

    k_est, rvecs, tvecs = _params_to_state(params, len(obj_list))
    dist = params[4:9].copy()
    per_view = np.array(
        [reprojection_rms(o, p, r, t, k_est, dist) for o, p, r, t in zip(obj_list, img_list, rvecs, tvecs)],
        dtype=np.float64,
    )
    return CalibrationResult(
        k=k_est,
        dist=dist,
        rvecs=rvecs,
        tvecs=tvecs,
        rms=float(np.sqrt((per_view**2).mean())),
        per_view_rms=per_view,
    )
