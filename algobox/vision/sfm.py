"""光束法平差（BA）与增量式 SfM（纯 NumPy）。

为什么需要这一层
----------------
``geometry`` 与 ``minimal_solvers`` 解决的都是**一次只看一两个视图**的问题：
两视图求相对位姿、三角化一个点、PnP 求一台相机的位姿。真实的多视图重建里，
这些估计互相依赖又各自带噪声：

* 三角化出来的点，精度取决于当时用来三角化的那两个相机位姿；
* PnP 用的三维点，是从前面粗糙的三角化来的；
* 每台相机只和"注册那一刻"的少数点发生过关系，后面的点没参与。

**光束法平差**（Bundle Adjustment）把"所有相机位姿 + 所有三维点"放进同一个
最小二乘问题，同时优化：最小化每条观测的重投影误差

.. math::

    \\min_{\\{R_c, t_c\\}, \\{X_p\\}} \\; \\sum_{(c,p)} \\rho\\left(
    \\left\\| \\pi(K, R_c, t_c, X_p) - u_{cp} \\right\\|_2 \\right)

本模块的三件事：

======================  ==========================================================
``bundle_adjust``       一般稀疏 BA：解析 Jacobian + Schur 补消元 + LM 阻尼
``triangulate_multiview`` 多视图线性三角化（N 个点 × V 个视角，批量 SVD）
``incremental_sfm``     增量式 SfM：初始像对 → PnP 逐台注册 → 三角化新点 → BA
``align_similarity``    Umeyama 相似对齐（评估单目重建，尺度不可观）
======================  ==========================================================

几个关键设计
------------
**问题规模不大，但结构必须用对。** 直接对 ``6m + 3n`` 个未知量建稠密
Hessian 在 ``n`` 上千时就慢得没法用。``bundle_adjust`` 用 Schur 补把点块
消掉：每个点的 3×3 块只在它自己的观测里出现，求逆是逐点 3×3；消元后只剩
``6m × 6m`` 的相机系统（几台到几十台相机，稠密解也很便宜）。

**解析 Jacobian。** 每条观测只有 2 个残差，对相机 6 个、对点 3 个参数。
用中心差分数值求导每轮要 9 次重投影，解析式（6 个参数一次算完）快一个量级，
而且没有步长调参。相机旋转用**左乘扰动** ``R ← exp([δω]×) R``，平移加性；
点加性。推导与符号见 :func:`bundle_adjust`。

**规范自由度（gauge）。** 单目 BA 有 7 个不可观的自由度：整体旋转 3、平移 3、
尺度 1。本模块默认固定 0 号相机（不优化它的 6 个参数），尺度自由度靠 LM 的
阻尼项稳住（初值已经在解附近时不会漂）。若你想固定别的相机，用
``fixed_cameras`` 指定。

**鲁棒损失。** ``loss="huber"`` 用 IRLS 权重压住少量粗差观测——BA 的最小二乘
目标对重投影粗差非常敏感，一个错 50 px 的观测就足以把点拉偏。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import (
    pnp_ransac,
    recover_pose,
    reprojection_error,
    rodrigues,
    triangulate_dlt,
)
from .minimal_solvers import ransac_essential_5point

__all__ = [
    "BundleAdjustResult",
    "bundle_adjust",
    "triangulate_multiview",
    "align_similarity",
    "SfmResult",
    "incremental_sfm",
]


# --------------------------------------------------------------------------- #
# 1. 小工具
# --------------------------------------------------------------------------- #
def _skew_batch(v: np.ndarray) -> np.ndarray:
    """批量反对称矩阵：``(..., 3) → (..., 3, 3)``，满足 ``[v]× u = v × u``。"""
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros(v.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 1] = -v[..., 2]
    out[..., 0, 2] = v[..., 1]
    out[..., 1, 0] = v[..., 2]
    out[..., 1, 2] = -v[..., 0]
    out[..., 2, 0] = -v[..., 1]
    out[..., 2, 1] = v[..., 0]
    return out


def _project_indexed(
    rots: np.ndarray,
    tvecs: np.ndarray,
    points3d: np.ndarray,
    cam_idx: np.ndarray,
    pt_idx: np.ndarray,
    k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """内部用：按观测列表投影。

    返回 ``(xc, rx, uv_pred)``：

    * ``xc = R_c X_p + t_c``：点在该相机下的坐标 ``(N, 3)``
    * ``rx = R_c X_p``：旋转后的世界点（旋转扰动作用在它上面，不含 ``t``）
    * ``uv_pred``：像素投影 ``(N, 2)``
    """
    rx = np.einsum("kij,kj->ki", rots[cam_idx], points3d[pt_idx])
    xc = rx + tvecs[cam_idx]
    # 深度非正时夹到很小的正数：投影仍是有限值，残差变成大数把解推回去，
    # 而不是产生 inf/nan 污染整个正规方程（与 geometry._project 同一约定）
    depth = np.maximum(xc[:, 2], 1e-9)
    xn = xc[:, :2] / depth[:, None]
    uv_pred = xn @ k[:2, :2].T + k[:2, 2]
    return xc, rx, uv_pred


def _huber_cost(err: np.ndarray, delta: float) -> float:
    """Huber 损失（按每条观测的二维残差模长 ``err`` 计，单位：像素²）。

    ``err <= δ`` 时为 ``½err²``，否则为线性 ``δ(err − ½δ)``。
    """
    inside = err <= delta
    return float(np.sum(np.where(inside, 0.5 * err * err, delta * (err - 0.5 * delta))))


# --------------------------------------------------------------------------- #
# 2. 光束法平差
# --------------------------------------------------------------------------- #
@dataclass
class BundleAdjustResult:
    """``bundle_adjust`` 的输出（数组都是新拷贝，不修改输入）。"""

    rots: np.ndarray        # (m, 3, 3) 世界 → 相机旋转
    tvecs: np.ndarray       # (m, 3) 世界 → 相机平移
    points3d: np.ndarray    # (n, 3) 三维点
    initial_cost: float     # 初始目标值
    final_cost: float       # 终止目标值
    rms: float              # 终止时所有观测的重投影 RMS（像素）
    iterations: int         # 实际尝试的 LM 轮数（含被拒绝的试探步）
    converged: bool         # 是否因收敛判据提前停止（False = 用完迭代预算/阻尼上限）


def bundle_adjust(
    rots: np.ndarray,
    tvecs: np.ndarray,
    points3d: np.ndarray,
    cam_idx: np.ndarray,
    pt_idx: np.ndarray,
    uv: np.ndarray,
    k: np.ndarray,
    *,
    iters: int = 50,
    tol: float = 1e-10,
    fixed_cameras: tuple[int, ...] | None = (0,),
    loss: str = "linear",
    f_scale: float = 1.0,
) -> BundleAdjustResult:
    """光束法平差：同时优化所有相机位姿与三维点，最小化重投影误差。

    观测用三元组列表给出：第 ``i`` 条观测是"相机 ``cam_idx[i]`` 看到点
    ``pt_idx[i]``，像素为 ``uv[i]``"。同一 (相机, 点) 出现多次会按多条观测
    一起累加（一般不需要）。

    参数化与 Jacobian
    -----------------
    相机位姿 ``(R, t)`` 的更新为**左乘扰动**::

        R' = exp([δω]×) R,    t' = t + δt

    令 ``x_c = R X + t``、``q = R X``，则 ``x_c' ≈ x_c + δω × q + δt``，
    所以残差 ``r = π(K, x_c) − u`` 的导数为::

        ∂r/∂δω = J_π · (−[q]×)      （3×3：δω × q = −[q]× δω）
        ∂r/∂δt = J_π
        ∂r/∂X  = J_π · R
        J_π    = K_{1:2} · [[1/z, 0, −x/z²], [0, 1/z, −y/z²]]

    正规方程用 Schur 补消去点块::

        [U  W] [δ_c]   [g_c]                 S = U_d − W V_d⁻¹ Wᵀ
        [Wᵀ V] [δ_p] = [g_p]   ⇒   δ_p = V_d⁻¹(−g_p − Wᵀ δ_c)
                                   S δ_c = −g_c + W V_d⁻¹ g_p

    ``V`` 是逐点 3×3 块对角，``V⁻¹`` 只是批量 3×3 求逆；最后解的是
    ``6m × 6m`` 的稠密相机系统。阻尼采用 Marquardt 对角缩放
    ``D += λ·max(diag, ε)``，λ 按试探步是否让目标下降自适应（除以 3 / 乘 5）。

    Args:
        rots: ``(m, 3, 3)`` 相机旋转（世界 → 相机）。
        tvecs: ``(m, 3)`` 相机平移。
        points3d: ``(n, 3)`` 三维点。
        cam_idx: ``(N,)`` 每条观测的相机下标。
        pt_idx: ``(N,)`` 每条观测的点下标。
        uv: ``(N, 2)`` 观测像素。
        k: ``3×3`` 内参（无畸变）。
        iters: 最大 LM 轮数。
        tol: 相对目标值下降低于它即认为收敛（``Δcost ≤ tol·cost``）。
        fixed_cameras: 固定不优化的相机下标，默认 ``(0,)`` 固定 0 号相机。
            没有任何观测的相机自动视为固定。传 ``None`` 或 ``()`` 则不额外固定
            （此时整体位姿规范自由度没被钉住，一般只在已有先验时用）。
        loss: ``"linear"``（普通最小二乘）或 ``"huber"``（IRLS 鲁棒损失）。
        f_scale: Huber 阈值 ``δ``，按**二维残差模长**（像素）比较。

    Returns:
        :class:`BundleAdjustResult`；``rms`` 为终止时按当前参数重算的像素
        重投影 RMS（不丢弃任何观测，也不含鲁棒权重）。

    Raises:
        ValueError: 形状不匹配、观测为空、下标越界、``loss`` 取值非法等。
    """
    rots0 = np.asarray(rots, dtype=np.float64)
    tvecs0 = np.asarray(tvecs, dtype=np.float64)
    pts0 = np.asarray(points3d, dtype=np.float64)
    if rots0.ndim != 3 or rots0.shape[1:] != (3, 3):
        raise ValueError("rots 形状应为 (m, 3, 3)")
    m = rots0.shape[0]
    if tvecs0.shape != (m, 3):
        raise ValueError("tvecs 形状应为 (m, 3)")
    if pts0.ndim != 2 or pts0.shape[1] != 3:
        raise ValueError("points3d 形状应为 (n, 3)")
    n = pts0.shape[0]

    cam_idx = np.asarray(cam_idx)
    pt_idx = np.asarray(pt_idx)
    if cam_idx.ndim != 1 or pt_idx.ndim != 1 or cam_idx.shape != pt_idx.shape:
        raise ValueError("cam_idx 与 pt_idx 应为等长一维数组")
    if not np.issubdtype(cam_idx.dtype, np.integer) or not np.issubdtype(pt_idx.dtype, np.integer):
        raise ValueError("cam_idx / pt_idx 必须是整数下标")
    cam_idx = cam_idx.astype(np.intp)
    pt_idx = pt_idx.astype(np.intp)
    nobs = cam_idx.size
    if nobs == 0:
        raise ValueError("至少需要一条观测")
    if cam_idx.min() < 0 or cam_idx.max() >= m:
        raise ValueError("cam_idx 越界")
    if pt_idx.min() < 0 or pt_idx.max() >= n:
        raise ValueError("pt_idx 越界")

    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape != (nobs, 2):
        raise ValueError("uv 形状应为 (观测数, 2)")
    if not np.isfinite(uv).all():
        raise ValueError("uv 中不能有 nan / inf")

    kk = np.asarray(k, dtype=np.float64)
    if kk.shape != (3, 3):
        raise ValueError("k 应为 3×3 内参矩阵")
    if loss not in ("linear", "huber"):
        raise ValueError("loss 只能是 'linear' 或 'huber'")
    if loss == "huber" and not (np.isfinite(f_scale) and f_scale > 0):
        raise ValueError("f_scale 必须为正有限数")
    if iters < 0:
        raise ValueError("iters 不能为负")

    fixed = set() if fixed_cameras is None else {int(c) for c in fixed_cameras}
    bad_fixed = [c for c in fixed if c < 0 or c >= m]
    if bad_fixed:
        raise ValueError(f"fixed_cameras 越界: {bad_fixed}")

    # 有观测的相机才可能自由；固定相机与无观测相机不进优化变量
    observed_cam = np.zeros(m, dtype=bool)
    observed_cam[cam_idx] = True
    free = observed_cam.copy()
    for c in fixed:
        free[c] = False
    slot = np.full(m, -1, dtype=np.intp)
    mf = int(free.sum())
    slot[free] = np.arange(mf)
    obs_slot = slot[cam_idx]
    free_obs = obs_slot >= 0

    delta = float(f_scale)
    lam = 1e-3
    rots_cur = rots0.copy()
    tvecs_cur = tvecs0.copy()
    pts_cur = pts0.copy()

    def residuals(rots_: np.ndarray, tvecs_: np.ndarray, pts_: np.ndarray) -> np.ndarray:
        """当前参数下每条观测的二维残差 ``π − u``（不做任何夹断以外的处理）。"""
        _xc, _rx, uv_pred = _project_indexed(rots_, tvecs_, pts_, cam_idx, pt_idx, kk)
        return uv_pred - uv

    def cost_from(res: np.ndarray) -> tuple[float, np.ndarray]:
        err = np.linalg.norm(res, axis=1)
        if loss == "linear":
            return 0.5 * float(np.sum(res * res)), err
        return _huber_cost(err, delta), err

    res_cur = residuals(rots_cur, tvecs_cur, pts_cur)
    cost, err_cur = cost_from(res_cur)
    initial_cost = cost

    # 预建逐点累加用的常量
    idx3 = np.arange(3)

    converged = False
    iterations = 0
    for it in range(iters):
        iterations = it + 1

        # ---- 线性化（解析 Jacobian，含 IRLS 权重） ----
        if loss == "huber":
            w = np.where(err_cur <= delta, 1.0, delta / np.maximum(err_cur, 1e-12))
        else:
            w = None
        xc, rx, uv_pred = _project_indexed(rots_cur, tvecs_cur, pts_cur, cam_idx, pt_idx, kk)
        r = uv_pred - uv                                   # (N, 2)
        z = np.maximum(xc[:, 2], 1e-9)
        inv_z = 1.0 / z
        jxn = np.zeros((nobs, 2, 3), dtype=np.float64)     # ∂(x/z, y/z)/∂x_c
        jxn[:, 0, 0] = inv_z
        jxn[:, 1, 1] = inv_z
        jxn[:, 0, 2] = -xc[:, 0] * inv_z * inv_z
        jxn[:, 1, 2] = -xc[:, 1] * inv_z * inv_z
        jp = np.einsum("ab,kbc->kac", kk[:2, :2], jxn)     # (N, 2, 3) ∂uv/∂x_c
        rcam = rots_cur[cam_idx]                           # (N, 3, 3)
        j_rot = -np.einsum("kab,kbc->kac", jp, _skew_batch(rx))
        j_cam = np.concatenate([j_rot, jp], axis=2)        # (N, 2, 6)
        j_pt = np.einsum("kab,kbc->kac", jp, rcam)         # (N, 2, 3)
        if w is not None:
            sw = np.sqrt(w)
            rw = r * sw[:, None]
            j_cam *= sw[:, None, None]
            j_pt *= sw[:, None, None]
        else:
            rw = r

        # ---- 正规方程分块累加 ----
        # U_c = Σ Gᵀ G, g_c = Σ Gᵀ r
        gtg = np.einsum("kai,kaj->kij", j_cam, j_cam)
        gtr = np.einsum("kai,ka->ki", j_cam, rw)
        U = np.zeros((mf, 6, 6), dtype=np.float64)
        g_c = np.zeros((mf, 6), dtype=np.float64)
        if mf:
            np.add.at(U, obs_slot[free_obs], gtg[free_obs])
            # 按槽位累加：U 的第一维是相机槽，每条观测的 6 维梯度加到对应相机
            np.add.at(g_c, obs_slot[free_obs], gtr[free_obs])
        # V_p = Σ Bᵀ B, g_p = Σ Bᵀ r（固定相机的观测也要贡献点的梯度）
        btb = np.einsum("kai,kaj->kij", j_pt, j_pt)
        btr = np.einsum("kai,ka->ki", j_pt, rw)
        V = np.zeros((n, 3, 3), dtype=np.float64)
        g_p = np.zeros((n, 3), dtype=np.float64)
        np.add.at(V, pt_idx, btb)
        np.add.at(g_p, pt_idx, btr)

        # 交叉块 W（只与自由相机的观测有关），按 (相机槽, 点) 去重累加
        fsel = np.flatnonzero(free_obs)
        if fsel.size:
            key = obs_slot[fsel] * n + pt_idx[fsel]
            uniq, inverse = np.unique(key, return_inverse=True)
            W = np.zeros((uniq.size, 6, 3), dtype=np.float64)
            np.add.at(W, inverse, np.einsum("kai,kaj->kij", j_cam[fsel], j_pt[fsel]))
            pair_cam = uniq // n
            pair_pt = uniq % n
        else:
            W = np.zeros((0, 6, 3), dtype=np.float64)
            pair_cam = np.zeros(0, dtype=np.intp)
            pair_pt = np.zeros(0, dtype=np.intp)

        # ---- 阻尼 + Schur 补 ----
        v_diag = np.diagonal(V, axis1=1, axis2=2)
        Vd = V.copy()
        Vd[:, idx3, idx3] = v_diag + lam * np.maximum(v_diag, 1e-12)
        Vinv = np.linalg.inv(Vd)                           # (n, 3, 3)
        Vinv_g = np.einsum("nij,nj->ni", Vinv, g_p)        # (n, 3)

        if mf:
            # 消去点块后的相机系统 S = U − Σ_p W_p V_p⁻¹ W_pᵀ 是 6m×6m 的稠密矩阵：
            # 同一个点被多台相机看到时，这些相机之间会出现非零交叉块
            # W_{c1,p} V_p⁻¹ W_{c2,p}ᵀ。所以必须按"点"把它的全部相机堆起来算，
            # 不能按 (相机, 点) 对各自成块（那样只剩对角块）。
            S4 = np.zeros((mf, 6, mf, 6), dtype=np.float64)
            for c in range(mf):
                S4[c, :, c, :] = U[c]
            rhs = -g_c.reshape(-1).copy()
            if pair_cam.size:
                W_blk = np.zeros((mf, n, 6, 3), dtype=np.float64)
                np.add.at(W_blk, (pair_cam, pair_pt), W)
                # B = W_blk V⁻¹ : (mf, n, 6, 3)
                B = np.einsum("cnij,njk->cnik", W_blk, Vinv)
                # S4[c, :, l, :] −= Σ_n W_{c,n} V_n⁻¹ W_{l,n}ᵀ
                S4 -= np.einsum("cnik,lnjk->cilj", B, W_blk)
                # rhs += W V⁻¹ g_p
                rhs += np.einsum("cnik,nk->ci", B, g_p).reshape(-1)
            S = S4.reshape(6 * mf, 6 * mf)
            u_diag = np.concatenate([np.diag(U[c]) for c in range(mf)])
            diag_idx = np.arange(6 * mf)
            S[diag_idx, diag_idx] += lam * np.maximum(u_diag, 1e-12)
            try:
                delta_c = np.linalg.solve(S, rhs).reshape(mf, 6)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e12)
                if lam >= 1e12:
                    break
                continue
            delta_p = -Vinv_g.copy()
            if pair_cam.size:
                # δ_p = −V⁻¹(g_p + Wᵀ δ_c)
                wt_dc = np.einsum("cnik,ci->nk", W_blk, delta_c)
                delta_p -= np.einsum("nij,nj->ni", Vinv, wt_dc)
        else:
            delta_c = np.zeros((0, 6), dtype=np.float64)
            delta_p = -Vinv_g

        step_norm = float(np.linalg.norm(delta_p))
        if mf:
            step_norm = max(step_norm, float(np.linalg.norm(delta_c)))
        if step_norm < 1e-12:
            converged = True
            break

        # ---- 试探步 ----
        rots_new = rots_cur.copy()
        tvecs_new = tvecs_cur.copy()
        for c in np.flatnonzero(free):
            s = slot[c]
            rv = delta_c[s, :3]
            if np.any(rv != 0.0):
                rots_new[c] = rodrigues(rv) @ rots_cur[c]
            tvecs_new[c] = tvecs_cur[c] + delta_c[s, 3:6]
        pts_new = pts_cur + delta_p

        res_new = residuals(rots_new, tvecs_new, pts_new)
        cost_new, err_new = cost_from(res_new)
        if cost_new < cost:
            decrease = cost - cost_new
            rots_cur, tvecs_cur, pts_cur = rots_new, tvecs_new, pts_new
            res_cur, cost, err_cur = res_new, cost_new, err_new
            lam = max(lam / 3.0, 1e-12)
            if decrease <= tol * max(cost, 1e-30):
                converged = True
                break
        else:
            lam = min(lam * 5.0, 1e12)
            if lam >= 1e12:
                break

    err_final = np.linalg.norm(res_cur, axis=1)
    rms = float(np.sqrt(np.mean(err_final * err_final)))
    return BundleAdjustResult(
        rots=rots_cur,
        tvecs=tvecs_cur,
        points3d=pts_cur,
        initial_cost=float(initial_cost),
        final_cost=float(cost),
        rms=rms,
        iterations=int(iterations),
        converged=bool(converged),
    )


# --------------------------------------------------------------------------- #
# 3. 多视图三角化
# --------------------------------------------------------------------------- #
def triangulate_multiview(projs: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    """批量线性三角化（DLT），支持每个点用任意多个视角。

    与 :func:`algobox.vision.geometry.triangulate_dlt` 的区别：后者一次只接受
    两个投影矩阵；多视图时把 V 个视角的 2V 行拼在一起取零空间，等价于同时
    使用所有视角的线性约束——视角越多，对像素噪声的平均越好。

    每行（每个视角）两个方程::

        u·P₃ᵀ − P₁ᵀ
        v·P₃ᵀ − P₂ᵀ

    Args:
        projs: ``(N, V, 3, 4)`` 投影矩阵 ``P = K[R|t]``，``V ≥ 2``。
        uvs: ``(N, V, 2)`` 像素观测。

    Returns:
        ``(N, 3)`` 三维点；齐次坐标第 4 分量近似为零（深度不定）的点为 ``nan``。
    """
    p = np.asarray(projs, dtype=np.float64)
    q = np.asarray(uvs, dtype=np.float64)
    if p.ndim != 4 or p.shape[2:] != (3, 4):
        raise ValueError("projs 形状应为 (N, V, 3, 4)")
    n_pts, n_views = p.shape[0], p.shape[1]
    if n_views < 2:
        raise ValueError("至少需要 2 个视角")
    if q.shape != (n_pts, n_views, 2):
        raise ValueError("uvs 形状应为 (N, V, 2)")

    a = np.empty((n_pts, 2 * n_views, 4), dtype=np.float64)
    a[:, 0::2, :] = q[:, :, 0:1] * p[:, :, 2, :] - p[:, :, 0, :]
    a[:, 1::2, :] = q[:, :, 1:2] * p[:, :, 2, :] - p[:, :, 1, :]
    # 2V ≥ 4：full_matrices=False 时 vt 恰为 (N, 4, 4)，最后一行就是零空间向量
    vt = np.linalg.svd(a, full_matrices=False)[2]
    homog = vt[:, -1, :]
    w = homog[:, 3:4]
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homog[:, :3] / w
    xyz[np.abs(w[:, 0]) < 1e-12] = np.nan
    return xyz


# --------------------------------------------------------------------------- #
# 4. 相似对齐（单目重建评估）
# --------------------------------------------------------------------------- #
def align_similarity(
    est: np.ndarray, gt: np.ndarray, with_scale: bool = True
) -> tuple[np.ndarray, np.ndarray, float]:
    """Umeyama 相似对齐：求 ``(R, t, s)`` 使 ``s · est @ R.T + t ≈ gt``。

    单目 SfM 只有相似变换意义下确定（尺度由初始像对基线归一化为 1），
    拿估计与真值比精度前必须先对齐。用最小二乘闭式解（Umeyama 1991）：
    去质心 → 协方差 ``Σ = Y_cᵀ X_c / N`` → SVD ``U D Vᵀ`` →
    ``R = U·diag(1, 1, sign(det(U Vᵀ)))·Vᵀ``（**保证 det(R)=+1**，不出现镜像），
    ``s = tr(D·E) / σ_x²``，``t = μ_y − s R μ_x``。

    Args:
        est: ``(N, 3)`` 估计点。
        gt: ``(N, 3)`` 对应真值点。
        with_scale: ``False`` 时强制 ``s = 1``（只求刚体对齐）。

    Returns:
        ``(R, t, s)``；对齐后的点 = ``s * est @ R.T + t``。

    Raises:
        ValueError: 点数少于 2、形状不匹配或 ``est`` 方差为零（无法定尺度）。
    """
    x = np.asarray(est, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(gt, dtype=np.float64).reshape(-1, 3)
    if x.shape != y.shape:
        raise ValueError("est 与 gt 形状必须一致")
    if x.shape[0] < 2:
        raise ValueError("至少需要 2 个对应点")
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    xc = x - mu_x
    yc = y - mu_y
    var_x = float(np.mean(np.sum(xc * xc, axis=1)))
    if with_scale and var_x < 1e-24:
        raise ValueError("est 点云方差为零，无法确定尺度")

    cov = (yc.T @ xc) / x.shape[0]                      # (3, 3)
    u, d, vt = np.linalg.svd(cov)
    sign = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    e = np.diag([1.0, 1.0, sign])
    rot = u @ e @ vt
    scale = float(np.sum(d * np.diag(e)) / var_x) if with_scale else 1.0
    tvec = mu_y - scale * (rot @ mu_x)
    return rot, tvec, scale


# --------------------------------------------------------------------------- #
# 5. 增量式 SfM
# --------------------------------------------------------------------------- #
@dataclass
class SfmResult:
    """``incremental_sfm`` 的输出。

    未注册的相机保持单位旋转与零平移（**务必用 ``registered`` 掩码过滤**）；
    未三角化的轨迹在 ``points3d`` 中为 ``nan``。
    """

    rots: np.ndarray        # (m, 3, 3) 世界 → 相机
    tvecs: np.ndarray       # (m, 3)
    points3d: np.ndarray    # (n, 3)，nan = 未三角化
    registered: np.ndarray  # (m,) bool，是否成功注册
    initial_pair: tuple[int, int]   # 初始化用的两台相机
    rms: float              # 最终内点观测的重投影 RMS（像素）
    ba_runs: int            # 调用 bundle_adjust 的次数


def _parallax_angles(points: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """内部用：点 ``X`` 处两条视线 ``X→C1`` 与 ``X→C2`` 的夹角（度）。"""
    v1 = c1 - points
    v2 = c2 - points
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos = np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _stage_pair(
    uv: np.ndarray,
    obs: np.ndarray,
    k: np.ndarray,
    max_err: float,
    min_parallax_deg: float,
    seed: int,
    init_pair: tuple[int, int] | None,
) -> dict:
    """挑初始像对并做两视图重建（5 点法 RANSAC → 本质分解 → 三角化 → 两视图 BA）。

    对候选像对逐个评估：公共轨迹数够多（≥ 最大公共数的 1/4 且 ≥ 12）、
    5 点法内点率 ≥ 一半、三角化后中位视差角 ≥ ``min_parallax_deg``。
    打分用**中位视差角**而不是内点数：基线短的像对虽然也能解出位姿，
    但三角化精度差，重建会以很差的深度分布开头。

    选中像对后再用它的全部内点做一次**两视图 BA**（固定第一台相机）：E 的
    代数解在窄视场 + 噪声下可能让 150 个点的三角化残差全部超过 4 px 阈值，
    不精化的话初始像对会被自己的内点阈值误杀。
    """
    m = obs.shape[0]
    if init_pair is not None:
        a, b = int(init_pair[0]), int(init_pair[1])
        if not (0 <= a < m and 0 <= b < m) or a == b:
            raise ValueError("init_pair 必须是两个不同的合法相机下标")
        candidates = [(a, b, int((obs[a] & obs[b]).sum()))]
    else:
        counts = obs.astype(np.int64) @ obs.astype(np.int64).T
        pairs = [
            (int(counts[i, j]), i, j) for i in range(m) for j in range(i + 1, m)
        ]
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        if not pairs or pairs[0][0] < 12:
            raise ValueError("公共轨迹不足（至少 12 条）——无法选出初始像对")
        floor = max(12, int(np.ceil(0.25 * pairs[0][0])))
        candidates = [(i, j, c) for c, i, j in pairs if c >= floor][:8]

    p1 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    zeros3 = np.zeros(3)
    best: dict | None = None
    for i, j, _cnt in candidates:
        ids = np.flatnonzero(obs[i] & obs[j])
        if ids.size < 12:
            continue
        emat, inliers, _ = ransac_essential_5point(
            uv[i, ids], uv[j, ids], k, k, threshold=max_err, max_iters=1000, seed=seed
        )
        if int(inliers.sum()) < max(12, int(0.5 * ids.size)):
            continue
        r_ij, t_ij, _, cheir = recover_pose(
            emat, uv[i, ids][inliers], uv[j, ids][inliers], k, k
        )
        t_ij = np.asarray(t_ij, dtype=np.float64).reshape(3)   # recover_pose 返回 (3, 1)
        good = ids[np.flatnonzero(inliers)[cheir]]
        if good.size < 12:
            continue
        p2 = k @ np.hstack([r_ij, t_ij.reshape(3, 1)])
        pts = triangulate_dlt(p1, p2, uv[i, good], uv[j, good])
        depth1 = pts[:, 2]
        depth2 = (pts @ r_ij.T + t_ij)[:, 2]
        # 这里只检查"几何上可用"（有限、两视图深度为正），不卡重投影阈值：
        # 8 点法/5 点法代数解在窄视场 + 噪声下可能偏零点几度，三角化残差能到
        # 5 px（阈值 4 px 会整对误杀），要等下面两视图 BA 把位姿拉回几何最优
        keep = np.isfinite(pts).all(axis=1) & (depth1 > 1e-9) & (depth2 > 1e-9)
        if int(keep.sum()) < 12:
            continue
        good = good[keep]
        pts = pts[keep]
        angles = _parallax_angles(pts, zeros3, -r_ij.T @ t_ij)
        score = float(np.median(angles))
        cand = {
            "pair": (i, j),
            "rot": r_ij,
            "tvec": t_ij,
            "ids": good,
            "points": pts,
            "score": score,
        }
        if best is None or (score, int(good.size)) > (best["score"], int(best["ids"].size)):
            best = cand
    if best is None:
        raise ValueError("找不到可用于初始化的像对（公共内点不足或本质矩阵估计失败）")

    # 两视图 BA 精化：初始相对位姿来自 E 的代数解，只用了 5 个点（RANSAC 样本）
    # 或 8 点代数最小化，旋转可能偏零点几度。用全部 RANSAC 内点对 (R, t) 与点
    # 一起解一次小 BA（固定第一台相机），把几何残差压回噪声水平。
    i, j = best["pair"]
    good = best["ids"]
    n_good = good.size
    cam_idx = np.concatenate([np.zeros(n_good, dtype=np.intp), np.ones(n_good, dtype=np.intp)])
    pt_idx = np.concatenate([np.arange(n_good), np.arange(n_good)])
    uv_obs = np.vstack([uv[i, good], uv[j, good]])
    init_rots = np.stack([np.eye(3), best["rot"]])
    init_t = np.stack([np.zeros(3), best["tvec"]])
    res = bundle_adjust(
        init_rots, init_t, best["points"], cam_idx, pt_idx, uv_obs, k,
        iters=30, fixed_cameras=(0,),
    )
    rot_ref = res.rots[1]
    t_ref = res.tvecs[1]
    pts_ref = res.points3d

    depth1 = pts_ref[:, 2]
    depth2 = (pts_ref @ rot_ref.T + t_ref)[:, 2]
    p2 = k @ np.hstack([rot_ref, t_ref.reshape(3, 1)])
    e1 = reprojection_error(p1, pts_ref, uv[i, good])
    e2 = reprojection_error(p2, pts_ref, uv[j, good])
    angles = _parallax_angles(pts_ref, zeros3, -rot_ref.T @ t_ref)
    valid = (
        np.isfinite(pts_ref).all(axis=1)
        & (depth1 > 1e-9)
        & (depth2 > 1e-9)
        & (e1 <= max_err)
        & (e2 <= max_err)
        & (angles >= min_parallax_deg)
    )
    if int(valid.sum()) < 12:
        raise ValueError(
            "初始像对经两视图 BA 后可用点仍不足 12 个"
            f"（阈值 {max_err:.2f} px / 视差 ≥ {min_parallax_deg:.2f}°）"
        )
    score = float(np.median(angles[valid]))
    if score < min_parallax_deg:
        raise ValueError(
            f"初始像对中位视差只有 {score:.2f}°，低于 min_parallax_deg="
            f"{min_parallax_deg}°；请检查相机基线或轨迹重叠"
        )
    return {
        "pair": (i, j),
        "rot": rot_ref,
        "tvec": t_ref,
        "ids": good[valid],
        "points": pts_ref[valid],
        "score": score,
    }


def _collect_observations(
    rots: np.ndarray,
    tvecs: np.ndarray,
    points: np.ndarray,
    registered: np.ndarray,
    uv: np.ndarray,
    obs: np.ndarray,
    k: np.ndarray,
    max_err: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """内部用：收集"已注册相机 × 已三角化点"中当前重投影误差合格的观测。

    深度非正或误差超过 ``max_err`` 的观测不进入 BA（相当于一次硬内点筛选），
    避免一个坏观测把整条正规方程拉偏。
    """
    valid_pts = np.flatnonzero(np.isfinite(points).all(axis=1))
    cam_list: list[np.ndarray] = []
    pt_list: list[np.ndarray] = []
    uv_list: list[np.ndarray] = []
    if valid_pts.size:
        x = points[valid_pts]
        for c in np.flatnonzero(registered):
            xc = x @ rots[c].T + tvecs[c]
            depth = xc[:, 2]
            z = np.maximum(depth, 1e-9)
            pred = (xc[:, :2] / z[:, None]) @ k[:2, :2].T + k[:2, 2]
            err = np.linalg.norm(uv[c, valid_pts] - pred, axis=1)
            keep = obs[c, valid_pts] & np.isfinite(err) & (depth > 1e-9) & (err <= max_err)
            sel = valid_pts[keep]
            cam_list.append(np.full(sel.size, c, dtype=np.intp))
            pt_list.append(sel)
            uv_list.append(uv[c, sel])
    if not cam_list:
        return (
            np.zeros(0, dtype=np.intp),
            np.zeros(0, dtype=np.intp),
            np.zeros((0, 2), dtype=np.float64),
        )
    return np.concatenate(cam_list), np.concatenate(pt_list), np.vstack(uv_list)


def _ba_registered(
    rots: np.ndarray,
    tvecs: np.ndarray,
    points: np.ndarray,
    registered: np.ndarray,
    uv: np.ndarray,
    obs: np.ndarray,
    k: np.ndarray,
    fixed_cam: int,
    max_err: float,
    ba_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """内部用：对"已注册相机 + 已三角化点"跑一次 BA，未注册相机保持固定。"""
    cam_idx, pt_idx, uv_obs = _collect_observations(
        rots, tvecs, points, registered, uv, obs, k, max_err
    )
    if cam_idx.size == 0:
        return rots, tvecs, points
    fixed = tuple(np.flatnonzero(~registered).tolist() + [int(fixed_cam)])
    res = bundle_adjust(
        rots,
        tvecs,
        points,
        cam_idx,
        pt_idx,
        uv_obs,
        k,
        iters=ba_iters,
        fixed_cameras=fixed,
    )
    return res.rots, res.tvecs, res.points3d


def _triangulate_new_tracks(
    rots: np.ndarray,
    tvecs: np.ndarray,
    points: np.ndarray,
    registered: np.ndarray,
    uv: np.ndarray,
    obs: np.ndarray,
    k: np.ndarray,
    max_err: float,
    min_parallax_deg: float,
) -> np.ndarray:
    """内部用：给尚未三角化的轨迹做多视图三角化。

    每条轨迹在"观测到它的已注册相机"里挑**世界系视线夹角最大**的一对
    （夹角即三角化视差角；太小的话交点对像素噪声极敏感，直接跳过留 nan）。
    三角化后还要过两关：在所有已注册观测相机下深度为正、重投影误差
    ≤ ``max_err``，否则整条轨迹丢弃。
    """
    valid = np.isfinite(points).all(axis=1)
    reg = np.flatnonzero(registered)
    enough = obs[reg].sum(axis=0) >= 2
    cand = np.flatnonzero(~valid & enough)
    if cand.size == 0 or reg.size < 2:
        return points

    kinv = np.linalg.inv(k)
    projs = {c: k @ np.hstack([rots[c], tvecs[c].reshape(3, 1)]) for c in reg}

    pair_a: list[int] = []
    pair_b: list[int] = []
    pair_track: list[int] = []
    for p in cand:
        cams = reg[obs[reg, p]]
        if cams.size < 2:
            continue
        pix = np.hstack([uv[cams, p], np.ones((cams.size, 1))])
        d_cam = pix @ kinv.T                                   # (v, 3)
        # 世界系视线：d_world = Rᵀ d_cam，分量形式 d_cam @ R
        d_world = np.einsum("vi,vij->vj", d_cam, rots[cams])
        d_world /= np.maximum(np.linalg.norm(d_world, axis=1, keepdims=True), 1e-12)
        cos_mat = np.clip(d_world @ d_world.T, -1.0, 1.0)
        np.fill_diagonal(cos_mat, 2.0)                         # 对角线不参与取最小
        ia, ib = np.unravel_index(int(np.argmin(cos_mat)), cos_mat.shape)
        ang = float(np.degrees(np.arccos(np.clip(cos_mat[ia, ib], -1.0, 1.0))))
        if ang < min_parallax_deg:
            continue
        pair_a.append(int(cams[ia]))
        pair_b.append(int(cams[ib]))
        pair_track.append(int(p))

    if not pair_track:
        return points
    pa = np.asarray(pair_a)
    pb = np.asarray(pair_b)
    tr = np.asarray(pair_track)
    projs_stack = np.stack([np.array([projs[c] for c in pa]), np.array([projs[c] for c in pb])], axis=1)
    uvs_stack = np.stack([uv[pa, tr], uv[pb, tr]], axis=1)
    x = triangulate_multiview(projs_stack, uvs_stack)
    ok = np.isfinite(x).all(axis=1)
    x_safe = np.where(ok[:, None], x, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        for c in reg:
            sel = obs[c, tr]
            if not sel.any():
                continue
            xc = x_safe[sel] @ rots[c].T + tvecs[c]
            depth = xc[:, 2]
            z = np.maximum(depth, 1e-9)
            pred = (xc[:, :2] / z[:, None]) @ k[:2, :2].T + k[:2, 2]
            err = np.linalg.norm(pred - uv[c, tr[sel]], axis=1)
            bad = (depth <= 1e-9) | ~(err <= max_err)
            idx_sel = np.flatnonzero(sel)
            ok[idx_sel[bad]] = False
    points[tr[ok]] = x[ok]
    return points


def incremental_sfm(
    uvs: np.ndarray,
    k: np.ndarray,
    *,
    max_reproj_error: float = 4.0,
    min_parallax_deg: float = 2.0,
    ba_iters: int = 30,
    min_pnp_points: int = 8,
    init_pair: tuple[int, int] | None = None,
    seed: int = 0,
) -> SfmResult:
    """增量式 SfM：从轨迹（多视图 2D 观测）重建相机位姿与三维点。

    输入只有 2D 观测矩阵——特征提取与帧间匹配由别的模块负责（真实流水线里
    是角点 + 描述子 + 匹配，本仓库的合成实验直接给轨迹）。算法步骤：

    1. **初始像对**：在重叠最多的候选像对里，用 5 点法 RANSAC 估计本质矩阵、
       分解并靠 cheirality 挑位姿、三角化公共轨迹；按中位视差角挑最好的一对。
       尺度规范化为该像对基线长度 = 1。
    2. **逐台注册**：选"当前已三角化点里可见最多"的未注册相机，用
       :func:`~algobox.vision.geometry.pnp_ransac`（``solver="p3p"``）求位姿，
       内点数不足的相机跳过。
    3. **三角化新轨迹**：新相机加入后，对已有多视角观测但仍未三角化的轨迹，
       选视差最大的一对相机做线性三角化，检查深度为正且重投影误差合格。
    4. **BA**：每注册一台相机跑一次 :func:`bundle_adjust`（固定初始像对的首台
       相机，其余已注册相机与已三角化点一起优化）。

    重复 2–4 直到没有相机能注册。最后若 0 号相机已注册，把整个重建变换到
    0 号相机坐标系（输出里 ``rots[0] = I, tvecs[0] = 0``）。

    Args:
        uvs: ``(m, n, 2)`` 像素观测；``nan`` 表示该相机没看到该轨迹。
        k: ``3×3`` 内参（所有相机共用，无畸变）。
        max_reproj_error: 内点阈值（像素），用于本质矩阵 RANSAC、PnP、
            三角化与 BA 的观测筛选。
        min_parallax_deg: 最小视差角（度）。低于它的像对不用于初始化，
            低于它的轨迹不三角化。
        ba_iters: 每次 BA 的最大迭代轮数；传 ``0`` 可关闭 BA（用于对照实验）。
        min_pnp_points: PnP 至少需要的内点数（也是注册相机的最少可见点数）。
        init_pair: 手动指定初始像对 ``(i, j)``；``None`` 时自动选择。
        seed: 传给 5 点法 RANSAC 与 PnP RANSAC 的随机种子。

    Returns:
        :class:`SfmResult`。``registered`` 标出成功注册的相机；未注册相机的
        位姿为单位阵/零向量，不可直接使用。未三角化的点在 ``points3d`` 中为
        ``nan``。

    Raises:
        ValueError: 输入形状非法、相机数不足、观测为空或找不到可用初始像对。
    """
    uv = np.asarray(uvs, dtype=np.float64)
    if uv.ndim != 3 or uv.shape[2] != 2:
        raise ValueError("uvs 形状应为 (相机数, 轨迹数, 2)")
    m, n, _ = uv.shape
    if m < 2:
        raise ValueError("至少需要 2 台相机")
    if n < 2:
        raise ValueError("至少需要 2 条轨迹")
    if not np.isfinite(uv).any():
        raise ValueError("uvs 中没有任何有效观测")
    kk = np.asarray(k, dtype=np.float64)
    if kk.shape != (3, 3):
        raise ValueError("k 应为 3×3 内参矩阵")
    if not (np.isfinite(max_reproj_error) and max_reproj_error > 0):
        raise ValueError("max_reproj_error 必须为正有限数")
    if not (np.isfinite(min_parallax_deg) and min_parallax_deg > 0):
        raise ValueError("min_parallax_deg 必须为正有限数")
    if int(ba_iters) < 0:
        raise ValueError("ba_iters 不能为负")
    if int(min_pnp_points) < 3:
        raise ValueError("min_pnp_points 至少为 3（P3P 的最小样本）")

    obs = np.isfinite(uv).all(axis=2)
    init = _stage_pair(
        uv, obs, kk, max_reproj_error, min_parallax_deg, seed, init_pair
    )
    a, b = init["pair"]

    rots = np.tile(np.eye(3), (m, 1, 1))
    tvecs = np.zeros((m, 3), dtype=np.float64)
    registered = np.zeros(m, dtype=bool)
    rots[a] = np.eye(3)
    tvecs[a] = np.zeros(3)
    rots[b] = init["rot"]
    tvecs[b] = init["tvec"]
    registered[a] = True
    registered[b] = True
    fixed_cam = a

    points = np.full((n, 3), np.nan, dtype=np.float64)
    points[init["ids"]] = init["points"]

    ba_runs = 0
    if ba_iters > 0:
        rots, tvecs, points = _ba_registered(
            rots, tvecs, points, registered, uv, obs, kk,
            fixed_cam, max_reproj_error, ba_iters,
        )
        ba_runs += 1

    while True:
        valid_pts = np.isfinite(points).all(axis=1)
        unreg = np.flatnonzero(~registered)
        if unreg.size == 0 or not valid_pts.any():
            break
        counts = (obs[unreg] & valid_pts[None, :]).sum(axis=1)
        order = np.argsort(-counts, kind="stable")
        added = False
        for oi in order:
            c = int(unreg[oi])
            if counts[oi] < max(3, min_pnp_points):
                break                                       # 后面只会更少
            ids = np.flatnonzero(obs[c] & valid_pts)
            try:
                rot_c, t_c, mask, _rms = pnp_ransac(
                    points[ids],
                    uv[c, ids],
                    kk,
                    threshold=max_reproj_error,
                    seed=seed + 17 * c,
                    min_inliers=min_pnp_points,
                    solver="p3p",
                )
            except ValueError:
                continue
            if int(mask.sum()) < min_pnp_points:
                continue
            rots[c] = rot_c
            tvecs[c] = t_c
            registered[c] = True

            points = _triangulate_new_tracks(
                rots, tvecs, points, registered, uv, obs, kk,
                max_reproj_error, min_parallax_deg,
            )
            if ba_iters > 0:
                rots, tvecs, points = _ba_registered(
                    rots, tvecs, points, registered, uv, obs, kk,
                    fixed_cam, max_reproj_error, ba_iters,
                )
                ba_runs += 1
            added = True
            break
        if not added:
            break

    # 把整个重建变换到 0 号相机坐标系（0 号相机若已注册）
    if registered[0]:
        r0 = rots[0].copy()
        t0 = tvecs[0].copy()
        for c in np.flatnonzero(registered):
            r_new = rots[c] @ r0.T
            rots[c] = r_new
            tvecs[c] = tvecs[c] - r_new @ t0
        valid_pts = np.isfinite(points).all(axis=1)
        if valid_pts.any():
            points[valid_pts] = points[valid_pts] @ r0.T + t0
        rots[0] = np.eye(3)
        tvecs[0] = np.zeros(3)

    # 最终 RMS：按当前参数重算合格观测的重投影误差
    cam_idx, pt_idx, uv_obs = _collect_observations(
        rots, tvecs, points, registered, uv, obs, kk, max_reproj_error
    )
    if cam_idx.size:
        _xc, _rx, uv_pred = _project_indexed(rots, tvecs, points, cam_idx, pt_idx, kk)
        err = np.linalg.norm(uv_pred - uv_obs, axis=1)
        rms = float(np.sqrt(np.mean(err * err)))
    else:
        rms = float("nan")

    return SfmResult(
        rots=rots,
        tvecs=tvecs,
        points3d=points,
        registered=registered,
        initial_pair=(a, b),
        rms=rms,
        ba_runs=ba_runs,
    )
