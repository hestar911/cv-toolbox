"""非线性状态估计：扩展卡尔曼滤波（EKF）与无迹卡尔曼滤波（UKF），纯 NumPy。

为什么需要非线性滤波器？
------------------------
``projects/motion_detect/kalman.py`` 里的 8 维卡尔曼是**线性**的：状态转移
``xₖ₊₁ = F xₖ``、观测 ``zₖ = H xₖ`` 都是矩阵乘法。但真实运动/传感器常常非线性：

* **目标急转弯**：匀速直线模型外推会越来越偏；恒定转弯率（CTRV）模型里
  位置更新含 ``sin(ω dt)``、``cos(ω dt)``，是状态 ``ω`` 的非线性函数；
* **雷达/声呐观测**：测的是距离 ``r = √(pₓ²+pᵧ²)`` 与方位 ``θ = atan2(pᵧ,pₓ)``，
  观测方程本身非线性，且 ``r→0`` 处雅可比奇异。

两条主流解法：

* **EKF**：在当前估计点把 ``f``/``h`` 一阶泰勒展开，用解析 Jacobian ``F``/``H``
  代替非线性函数，之后照搬线性卡尔曼公式。代价是要手推 Jacobian，且强非线性
  或大初始误差下线性化误差会累积；
* **UKF**：不做线性化，而是取 ``2n+1`` 个**西格玛点**（sigma points）沿真实非线性
  函数传播，再用加权样本统计量重构均值与协方差。无需 Jacobian，对任意非线性
  达到三阶矩精度（高斯噪声下），代价是每步 ``2n+1`` 次函数求值。

本模块的分层
------------
* :class:`EKF` / :class:`UKF`：**通用**滤波器骨架，接受任意 ``f(x,dt)``、
  ``h(x)``（EKF 另需 ``jac_f``/``jac_h``），过程噪声 ``Q`` 与观测噪声 ``R``
  为加性高斯（additive noise），这是工程里最常见的设定；
* 一组现成的 **CTRV / CV / CT 模型函数**与**两种观测模型**（笛卡尔位置 / 极坐标距离方位），
  可直接喂给上述滤波器，也可作为自定义模型的 Jacobian 写法参考；
* :class:`IMMFilter`：**交互多模型**滤波器，把匀速（CV）与左/右常转弯（CT±）并行滤波、
  按似然切换模型概率，解决单一 CTRV 在"直走 ↔ 急转"机动切换时的滞后。

状态约定：CTRV 用 ``[px, py, vx, vy, ω]``（速度**矢量**形式），而不是
``[px, py, v, ψ, ω]``（速度**大小** + 航向角）。后者在 UKF 里对航向角做 sigma
点加权平均时会遇到 ``±π`` 环绕（wrap-around）问题，前者完全没有这个麻烦。

实测边界（见 ``examples/demo_filtering.py``）
--------------------------------------------
* 圆周运动 + 位置观测：线性卡尔曼 RMSE ≈ 1.05，EKF/UKF ≈ 0.31–0.43；
* 极坐标观测且目标经过原点：``r→0`` 时 EKF 的 ``H`` 奇异会失效，UKF 无需 Jacobian
  仍能稳定跟踪；
* 在温和非线性下 EKF 与 UKF 精度**相当**——UKF 的优势在强非线性/原点奇异处，
  不在一般场景；不要为了"用 UKF"而盲目替换更便宜的 EKF；
* 机动切换轨迹（直走 → 左转 → 直走 → 右转 → 直走）：CV 的 RMSE ≈ 2.05，
  自适应单 CTRV-EKF ≈ 0.86，CV + CT+ + CT− 三模型 IMM ≈ 0.36；
  IMM 的模型概率在左转/右转段自动切到对应 CT 模型。

参考：Julier & Uhlmann (1997) *A New Extension of the Kalman Filter to Nonlinear
Systems*；Wan & Merwe (2000) *The Unscented Kalman Filter for Nonlinear Estimation*；
Blom, H. A. P. & Bar-Shalom, Y. (1988) *The Interacting Multiple Model Algorithm for
Systems with Markovian Switching Coefficients*。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "EKF",
    "UKF",
    "IMMFilter",
    "make_imm_models",
    "ctrv_f",
    "ctrv_jacobian",
    "cv_f",
    "cv_jacobian",
    "ct_f",
    "ct_jacobian",
    "cartesian_h",
    "cartesian_jacobian",
    "polar_h",
    "polar_jacobian",
    "ukf_weights",
]


# --------------------------------------------------------------------------- #
# CTRV 状态转移：恒定转弯率 + 恒定速率
# --------------------------------------------------------------------------- #
# omega 小于该阈值时按匀速直线处理：解析式里 (·)/omega 在 omega→0 处是 0/0，
# 必须用极限值（一阶泰勒展开），否则数值上会爆炸。
_CTRV_EPS = 1e-6


def ctrv_f(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """CTRV 状态转移（解析积分）：``[px, py, vx, vy, ω] → [px', py', vx', vy', ω']``。

    角速度 ``ω`` 恒定时，速度矢量绕原点匀速旋转，位置是旋转的解析积分：

    .. math::

        v_x' &= v_x \\cos(\\omega\\,dt) - v_y \\sin(\\omega\\,dt) \\\\
        v_y' &= v_x \\sin(\\omega\\,dt) + v_y \\cos(\\omega\\,dt) \\\\
        p_x' &= p_x + \\frac{v_x \\sin(\\omega\\,dt) + v_y(\\cos(\\omega\\,dt)-1)}{\\omega} \\\\
        p_y' &= p_y + \\frac{v_x (1-\\cos(\\omega\\,dt)) + v_y \\sin(\\omega\\,dt)}{\\omega}

    ``|ω| < 1e-6`` 时退化为匀速直线 ``p += v·dt``（上式在 ω→0 的极限）。

    Args:
        x: ``(5,)`` 状态 ``[px, py, vx, vy, ω]``。
        dt: 步长（秒/帧）。

    Returns:
        ``(5,)`` 推进后的状态。
    """
    px, py, vx, vy, w = np.asarray(x, dtype=np.float64)
    if abs(w) < _CTRV_EPS:
        return np.array([px + vx * dt, py + vy * dt, vx, vy, w], dtype=np.float64)
    c = np.cos(w * dt)
    s = np.sin(w * dt)
    return np.array(
        [
            px + (vx * s + vy * (c - 1.0)) / w,
            py + (vx * (1.0 - c) + vy * s) / w,
            vx * c - vy * s,
            vx * s + vy * c,
            w,
        ],
        dtype=np.float64,
    )


def ctrv_jacobian(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """``ctrv_f`` 对状态的 ``5×5`` 解析 Jacobian ``F = ∂f/∂x``（EKF 用）。

    记 ``c = cos(ω dt)``、``s = sin(ω dt)``、``D = ω dt``，非零 ``ω`` 时：

    .. math::

        \\frac{\\partial p_x'}{\\partial \\omega} =
        \\frac{v_x(Dc - s) - v_y(Ds + c - 1)}{\\omega^2}, \\qquad
        \\frac{\\partial p_y'}{\\partial \\omega} =
        \\frac{v_x(Ds + c - 1) + v_y(Dc - s)}{\\omega^2}

    ``|ω| < 1e-6`` 时用 ω→0 的极限值，避免 0/0：

    .. math::

        \\partial p_x'/\\partial \\omega \\to -v_y dt^2/2, \\quad
        \\partial p_y'/\\partial \\omega \\to v_x dt^2/2, \\quad
        \\partial v_x'/\\partial \\omega \\to -v_y dt, \\quad
        \\partial v_y'/\\partial \\omega \\to v_x dt

    已与中心差分逐项核对（``|ω| ≥ 0.05`` 时最大误差 ~1e-10）。

    Args:
        x: ``(5,)`` 状态 ``[px, py, vx, vy, ω]``。
        dt: 步长。

    Returns:
        ``(5, 5)`` Jacobian 矩阵。
    """
    px, py, vx, vy, w = np.asarray(x, dtype=np.float64)
    F = np.eye(5, dtype=np.float64)
    if abs(w) < _CTRV_EPS:
        # ω→0 极限：位置对速度是 dt，对 ω 是 ∓v·dt²/2；速度对 ω 是 ∓v·dt
        F[0, 2] = dt
        F[1, 3] = dt
        F[0, 4] = -0.5 * vy * dt * dt
        F[1, 4] = 0.5 * vx * dt * dt
        F[2, 4] = -vy * dt
        F[3, 4] = vx * dt
        return F

    c = np.cos(w * dt)
    s = np.sin(w * dt)
    D = w * dt
    # 位置对速度：sin(ωdt)/ω 与 (cos(ωdt)−1)/ω
    F[0, 2] = s / w
    F[0, 3] = (c - 1.0) / w
    F[1, 2] = (1.0 - c) / w
    F[1, 3] = s / w
    # 位置对 ω：商的导数 [(d分子)·ω − 分子]/ω²
    F[0, 4] = (vx * (D * c - s) - vy * (D * s + c - 1.0)) / (w * w)
    F[1, 4] = (vx * (D * s + c - 1.0) + vy * (D * c - s)) / (w * w)
    # 速度是纯旋转，对速度/ω 的导数直接来自旋转矩阵
    F[2, 2], F[2, 3], F[2, 4] = c, -s, -dt * (vx * s + vy * c)
    F[3, 2], F[3, 3], F[3, 4] = s, c, dt * (vx * c - vy * s)
    return F


# --------------------------------------------------------------------------- #
# 观测模型 1：笛卡尔位置（线性）
# --------------------------------------------------------------------------- #
def cartesian_h(x: np.ndarray) -> np.ndarray:
    """取状态的前两维作为观测 ``[px, py]``（线性观测，``H`` 是常数）。"""
    x = np.asarray(x, dtype=np.float64)
    return np.array([x[0], x[1]], dtype=np.float64)


def cartesian_jacobian(x: np.ndarray) -> np.ndarray:
    """``cartesian_h`` 的 Jacobian：``2×5`` 矩阵，前两行是对角 1。"""
    H = np.zeros((2, 5), dtype=np.float64)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    return H


# --------------------------------------------------------------------------- #
# 观测模型 2：极坐标距离 + 方位角（非线性）
# --------------------------------------------------------------------------- #
def polar_h(x: np.ndarray) -> np.ndarray:
    """极坐标观测 ``[r, θ] = [√(px²+py²), atan2(py, px)]``（非线性）。

    ``atan2`` 返回弧度，范围 ``(-π, π]``。若把方位角单独用作新息，调用方需自行
    处理 ``±π`` 环绕（例如 ``(θ_z − θ_pred + π) % (2π) − π``）；本函数按原值返回。
    """
    px, py = np.asarray(x, dtype=np.float64)[:2]
    return np.array([np.hypot(px, py), np.arctan2(py, px)], dtype=np.float64)


def polar_jacobian(x: np.ndarray) -> np.ndarray:
    """``polar_h`` 的 ``2×5`` Jacobian（EKF 用）。

    .. math::

        H = \\begin{bmatrix}
        p_x/r & p_y/r & 0 & 0 & 0 \\\\
        -p_y/r^2 & p_x/r^2 & 0 & 0 & 0
        \\end{bmatrix}, \\qquad r = \\sqrt{p_x^2 + p_y^2}

    Raises:
        ValueError: ``r < 1e-8`` 时 Jacobian 奇异（目标在传感器原点）。此时
            应改用 :class:`UKF`（无需 Jacobian）或 :func:`cartesian_h`。
    """
    px, py = np.asarray(x, dtype=np.float64)[:2]
    r2 = px * px + py * py
    if np.sqrt(r2) < 1e-8:
        raise ValueError("极坐标观测在 r→0 处 Jacobian 奇异，请改用 UKF 或笛卡尔观测")
    H = np.zeros((2, 5), dtype=np.float64)
    H[0, 0], H[0, 1] = px / np.sqrt(r2), py / np.sqrt(r2)
    H[1, 0], H[1, 1] = -py / r2, px / r2
    return H


# --------------------------------------------------------------------------- #
# UKF 权重
# --------------------------------------------------------------------------- #
def ukf_weights(
    n: int, alpha: float = 1e-3, beta: float = 2.0, kappa: float = 0.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """计算缩放无迹变换（scaled UT）的 lambda 与均值/协方差权重。

    .. math::

        \\lambda &= \\alpha^2 (n+\\kappa) - n \\\\
        W_0^{(m)} &= \\lambda/(n+\\lambda), \\quad
        W_0^{(c)} = \\lambda/(n+\\lambda) + (1-\\alpha^2+\\beta) \\\\
        W_i^{(m)} &= W_i^{(c)} = 1/[2(n+\\lambda)], \\quad i=1,\\dots,2n

    ``beta=2`` 对高斯分布最优；``alpha`` 控制 sigma 点散布（通常 1e-3）；
    ``kappa=0`` 是常用默认值。权重之和 ``ΣWᵐ = 1``。

    Args:
        n: 状态维度。
        alpha: 散布参数，``>0``。
        beta: 分布先验，高斯取 2。
        kappa: 次级散布参数。

    Returns:
        ``(lambda, Wm, Wc)``，两个权重数组长度均为 ``2n+1``。
    """
    if n < 1:
        raise ValueError("状态维度 n 必须 >= 1")
    if alpha <= 0:
        raise ValueError("alpha 必须 > 0")
    lam = alpha * alpha * (n + kappa) - n
    if n + lam <= 0:
        raise ValueError("n + lambda 必须 > 0，请增大 alpha 或 kappa")
    wm = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)), dtype=np.float64)
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + (1.0 - alpha * alpha + beta)
    return lam, wm, wc


# --------------------------------------------------------------------------- #
# 通用滤波器骨架
# --------------------------------------------------------------------------- #
class EKF:
    """扩展卡尔曼滤波：在当前估计点一阶线性化，其余同线性卡尔曼。

    用法（CTRV + 笛卡尔位置观测）：

    .. code-block:: python

        from algobox.vision.estimation import EKF, ctrv_f, ctrv_jacobian, cartesian_h, cartesian_jacobian
        x0 = np.array([50., 20., 10., 0., 0.3])       # 起点、速度、角速度
        ekf = EKF(x0, np.eye(5), ctrv_f, cartesian_h, ctrv_jacobian, cartesian_jacobian,
                  Q=np.eye(5) * 0.05, R=np.eye(2) * 0.25, dt=0.1)
        ekf.predict()                                 # 外推一步（无需观测）
        ekf.update(np.array([51.2, 20.3]))            # 用本帧观测修正
        print(ekf.state, ekf.covariance)

    协方差更新用 **Joseph 形式** ``P = (I−KH)P(I−KH)ᵀ + KRKᵀ``，保证对称正定；
    新息协方差求逆用 ``np.linalg.solve`` 而非显式 ``inv``（更快、数值更稳）。

    Attributes:
        state: ``(n,)`` 当前状态估计。
        covariance: ``(n, n)`` 状态协方差。
    """

    def __init__(
        self,
        x: np.ndarray,
        P: np.ndarray,
        f,
        h,
        jac_f,
        jac_h,
        Q: np.ndarray,
        R: np.ndarray,
        dt: float = 1.0,
    ) -> None:
        self.x = np.asarray(x, dtype=np.float64).ravel().copy()
        self.P = np.asarray(P, dtype=np.float64).copy()
        self.f = f
        self.h = h
        self.jac_f = jac_f
        self.jac_h = jac_h
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.dt = float(dt)
        self.n = self.x.size
        if self.P.shape != (self.n, self.n):
            raise ValueError(f"P 形状应为 {(self.n, self.n)}，实际 {self.P.shape}")
        if self.Q.shape != (self.n, self.n):
            raise ValueError(f"Q 形状应为 {(self.n, self.n)}，实际 {self.Q.shape}")
        if self.R.ndim != 2 or self.R.shape[0] != self.R.shape[1]:
            raise ValueError("R 必须是方阵")

    def predict(self) -> np.ndarray:
        """按 ``f(x, dt)`` 外推状态，并传播协方差 ``P = F P Fᵀ + Q``。

        Returns:
            预测后的 ``(n,)`` 状态。
        """
        F = np.asarray(self.jac_f(self.x, self.dt), dtype=np.float64)
        self.x = np.asarray(self.f(self.x, self.dt), dtype=np.float64).ravel()
        self.P = F @ self.P @ F.T + self.Q
        return self.x.copy()

    def innovation(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """计算新息 ``y = z − h(x)`` 与新息协方差 ``S = H P Hᵀ + R``（不修改状态）。

        IMM 需要每个模型的 ``(y, S)`` 来算高斯似然，这里抽成独立方法避免重复代码。

        Args:
            z: ``(m,)`` 观测向量。

        Returns:
            ``(y, S)``：``(m,)`` 新息与 ``(m, m)`` 新息协方差。
        """
        z = np.asarray(z, dtype=np.float64).ravel()
        H = np.asarray(self.jac_h(self.x), dtype=np.float64)
        y = z - np.asarray(self.h(self.x), dtype=np.float64).ravel()
        S = H @ self.P @ H.T + self.R
        return y, S

    def update(
        self, z: np.ndarray, return_cov: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """用一帧观测 ``z`` 修正状态（EKF 增益 + Joseph 协方差）。

        计算链：新息 ``y = z − h(x)`` → 新息协方差 ``S = H P Hᵀ + R`` →
        增益 ``K = P Hᵀ S⁻¹`` → 状态 ``x += K y`` → Joseph 协方差。

        Args:
            z: ``(m,)`` 观测向量。
            return_cov: 为 ``True`` 时同时返回更新前算出的 ``S``（IMM 算模型似然用），
                避免重复计算 ``H P Hᵀ + R``。

        Returns:
            默认返回新息 ``(m,)``；``return_cov=True`` 时返回 ``(y, S)``。
        """
        z = np.asarray(z, dtype=np.float64).ravel()
        H = np.asarray(self.jac_h(self.x), dtype=np.float64)
        y, S = self.innovation(z)
        # K = P Hᵀ S⁻¹  ← 用 solve 解 K S = P Hᵀ，避免显式求逆
        PHt = self.P @ H.T
        K = np.linalg.solve(S.T, PHt.T).T
        self.x = self.x + K @ y
        IKH = np.eye(self.n) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        return (y, S) if return_cov else y

    def gating_distance(self, z: np.ndarray) -> float:
        """观测 ``z`` 相对当前预测的马氏距离平方 ``yᵀ S⁻¹ y``（门控用）。"""
        z = np.asarray(z, dtype=np.float64).ravel()
        H = np.asarray(self.jac_h(self.x), dtype=np.float64)
        y = z - np.asarray(self.h(self.x), dtype=np.float64).ravel()
        S = H @ self.P @ H.T + self.R
        return float(y @ np.linalg.solve(S, y))

    @property
    def state(self) -> np.ndarray:
        """当前状态估计 ``(n,)``（副本，防止外部改写内部状态）。"""
        return self.x.copy()

    @property
    def covariance(self) -> np.ndarray:
        """当前状态协方差 ``(n, n)``（副本）。"""
        return self.P.copy()


class UKF:
    """无迹卡尔曼滤波：sigma 点传播真实非线性，无需 Jacobian。

    用法（CTRV + 极坐标观测，EKF 在原点附近会奇异而 UKF 不会）：

    .. code-block:: python

        from algobox.vision.estimation import UKF, ctrv_f, polar_h
        ukf = UKF(x0, np.eye(5), ctrv_f, polar_h,
                  Q=np.eye(5) * 0.05, R=np.diag([0.25, 0.01]), dt=0.1)
        ukf.predict()
        ukf.update(np.array([53.1, 0.38]))

    每一轮：

    1. ``predict``：由 ``(n+λ)P`` 的 Cholesky 生成 ``2n+1`` 个 sigma 点 →
       逐点过 ``f`` → 加权和得先验均值/协方差（加 ``Q``）；
    2. ``update``：先验 sigma 点逐点过 ``h`` → 加权得预测观测均值、新息协方差
       ``S`` 与互协方差 ``C`` → ``K = C S⁻¹`` → Joseph 等价形式更新。

    Attributes:
        state: ``(n,)`` 当前状态估计。
        covariance: ``(n, n)`` 状态协方差。
    """

    def __init__(
        self,
        x: np.ndarray,
        P: np.ndarray,
        f,
        h,
        Q: np.ndarray,
        R: np.ndarray,
        dt: float = 1.0,
        alpha: float = 1e-3,
        beta: float = 2.0,
        kappa: float = 0.0,
    ) -> None:
        self.x = np.asarray(x, dtype=np.float64).ravel().copy()
        self.P = np.asarray(P, dtype=np.float64).copy()
        self.f = f
        self.h = h
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.dt = float(dt)
        self.n = self.x.size
        if self.P.shape != (self.n, self.n):
            raise ValueError(f"P 形状应为 {(self.n, self.n)}，实际 {self.P.shape}")
        if self.Q.shape != (self.n, self.n):
            raise ValueError(f"Q 形状应为 {(self.n, self.n)}，实际 {self.Q.shape}")
        if self.R.ndim != 2 or self.R.shape[0] != self.R.shape[1]:
            raise ValueError("R 必须是方阵")

        self.lam, self.wm, self.wc = ukf_weights(self.n, alpha, beta, kappa)
        # 先验 sigma 点：允许在第一次 predict 之前就 update（标准贝叶斯用法）
        self._chi = self._sigma_points()

    def _sigma_points(self) -> np.ndarray:
        """由当前 ``x, P`` 生成 ``(2n+1, n)`` 个 sigma 点。

        第 0 个点是均值本身，其余 ``±√(n+λ)·P`` 的 Cholesky 列成对展开，
        保证样本协方差严格等于 ``P``（加性噪声设定）。
        """
        L = np.linalg.cholesky((self.n + self.lam) * self.P)
        chi = np.empty((2 * self.n + 1, self.n), dtype=np.float64)
        chi[0] = self.x
        for i in range(self.n):
            chi[1 + 2 * i] = self.x + L[:, i]
            chi[2 + 2 * i] = self.x - L[:, i]
        return chi

    def predict(self) -> np.ndarray:
        """sigma 点过 ``f`` 后加权，得到先验均值与协方差（加 ``Q``）。"""
        chi = np.array([self.f(c, self.dt) for c in self._sigma_points()])
        x = self.wm @ chi
        P = np.zeros((self.n, self.n), dtype=np.float64)
        for i in range(len(chi)):
            d = (chi[i] - x).reshape(-1, 1)
            P += self.wc[i] * (d @ d.T)
        self.x = x
        self.P = P + self.Q
        self._chi = chi  # 更新后的 sigma 点留给 update 用（观测非线性在这里传播）
        return self.x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """sigma 点过 ``h`` 后加权，计算 kalman 增益并修正状态/协方差。

        与 EKF 的关键区别：这里 ``h`` 作用在**每个 sigma 点**上，不需要 ``H``
        矩阵，因此在 ``polar_h`` 的 ``r→0`` 奇异处依然可用。

        Args:
            z: ``(m,)`` 观测向量。

        Returns:
            新息 ``(m,)``。
        """
        z = np.asarray(z, dtype=np.float64).ravel()
        chi = self._chi
        Z = np.array([np.asarray(self.h(c), dtype=np.float64).ravel() for c in chi])
        zhat = self.wm @ Z
        m = z.size
        S = np.zeros((m, m), dtype=np.float64)
        C = np.zeros((self.n, m), dtype=np.float64)
        for i in range(len(chi)):
            dz = (Z[i] - zhat).reshape(-1, 1)
            dx = (chi[i] - self.x).reshape(-1, 1)
            S += self.wc[i] * (dz @ dz.T)
            C += self.wc[i] * (dx @ dz.T)
        S += self.R
        y = z - zhat
        K = np.linalg.solve(S.T, C.T).T  # K = C S⁻¹
        self.x = self.x + K @ y
        # UKF 没有显式 H，用 P − K S Kᵀ（等价于 Joseph 形式，对称正定）
        self.P = self.P - K @ S @ K.T
        # 浮点累加可能带来非对称项，显式对称化
        self.P = 0.5 * (self.P + self.P.T)
        return y

    def gating_distance(self, z: np.ndarray) -> float:
        """观测 ``z`` 相对 sigma 点预测分布的马氏距离平方（门控用）。"""
        z = np.asarray(z, dtype=np.float64).ravel()
        Z = np.array([np.asarray(self.h(c), dtype=np.float64).ravel() for c in self._chi])
        zhat = self.wm @ Z
        y = z - zhat
        m = z.size
        S = np.zeros((m, m), dtype=np.float64)
        for i in range(len(Z)):
            dz = (Z[i] - zhat).reshape(-1, 1)
            S += self.wc[i] * (dz @ dz.T)
        S += self.R
        return float(y @ np.linalg.solve(S, y))

    @property
    def state(self) -> np.ndarray:
        """当前状态估计 ``(n,)``（副本）。"""
        return self.x.copy()

    @property
    def covariance(self) -> np.ndarray:
        """当前状态协方差 ``(n, n)``（副本）。"""
        return self.P.copy()


# --------------------------------------------------------------------------- #
# IMM 用的定常运动模型：CV（ω=0）与 CT（ω 为固定模型参数）
# --------------------------------------------------------------------------- #
# 与 CTRV 共享 5 维状态 [px, py, vx, vy, ω]，使各模型的状态与协方差可直接交互混合。
# 区别：CTRV 把 ω 当作待估状态，而 CT 把 ω 当作模型参数（左转 +ω / 右转 −ω），
# 因此 CT 的输出 ω 与输入状态无关，其 Jacobian 第 5 列恒为零。
def cv_f(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """匀速直线（CV）状态转移：位置按 ``p += v·dt`` 推进，角速度置 0。

    Args:
        x: ``(5,)`` 状态 ``[px, py, vx, vy, ω]``。
        dt: 步长。

    Returns:
        ``(5,)`` 推进后的状态（``ω=0``）。
    """
    px, py, vx, vy, _ = np.asarray(x, dtype=np.float64)
    return np.array([px + vx * dt, py + vy * dt, vx, vy, 0.0], dtype=np.float64)


def cv_jacobian(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """``cv_f`` 的 ``5×5`` 常数 Jacobian（与输入状态无关，第 5 列/行均为 0）。"""
    F = np.eye(5, dtype=np.float64)
    F[0, 2] = dt
    F[1, 3] = dt
    F[4, 4] = 0.0  # 输出 ω 恒为 0，与输入 ω 无关
    return F


def ct_f(x: np.ndarray, dt: float = 1.0, omega: float = 0.3) -> np.ndarray:
    """常转弯率（CT）状态转移：角速度固定为模型参数 ``omega``，按圆弧解析积分。

    与 :func:`ctrv_f` 的公式相同，只是 ``ω`` 不取状态值而取模型参数，
    输出的第 5 维也固定为 ``omega``。

    Args:
        x: ``(5,)`` 状态 ``[px, py, vx, vy, ω]``。
        dt: 步长。
        omega: 该模型的固定角速度（左转正、右转负）。

    Returns:
        ``(5,)`` 推进后的状态。
    """
    px, py, vx, vy, _ = np.asarray(x, dtype=np.float64)
    if abs(omega) < _CTRV_EPS:
        return np.array([px + vx * dt, py + vy * dt, vx, vy, omega], dtype=np.float64)
    c = np.cos(omega * dt)
    s = np.sin(omega * dt)
    return np.array(
        [
            px + (vx * s + vy * (c - 1.0)) / omega,
            py + (vx * (1.0 - c) + vy * s) / omega,
            vx * c - vy * s,
            vx * s + vy * c,
            omega,
        ],
        dtype=np.float64,
    )


def ct_jacobian(x: np.ndarray, dt: float = 1.0, omega: float = 0.3) -> np.ndarray:
    """``ct_f`` 的 ``5×5`` Jacobian（EKF 用）。

    ``ω`` 是模型参数而非状态，故 ``∂x'/∂ω_state = 0``（第 5 列全零），
    且输出 ``ω' = omega`` 与状态无关（第 5 行也只有对角 0）。
    位置/速度对 ``[px,py,vx,vy]`` 的 4×4 块与 :func:`ctrv_jacobian` 在 ``ω=omega`` 处一致。

    Args:
        x: ``(5,)`` 状态 ``[px, py, vx, vy, ω]``。
        dt: 步长。
        omega: 该模型的固定角速度。

    Returns:
        ``(5, 5)`` Jacobian 矩阵。
    """
    F = np.eye(5, dtype=np.float64)
    F[4, 4] = 0.0
    if abs(omega) < _CTRV_EPS:
        F[0, 2] = dt
        F[1, 3] = dt
        return F
    c = np.cos(omega * dt)
    s = np.sin(omega * dt)
    F[0, 2], F[0, 3] = s / omega, (c - 1.0) / omega
    F[1, 2], F[1, 3] = (1.0 - c) / omega, s / omega
    F[2, 2], F[2, 3] = c, -s
    F[3, 2], F[3, 3] = s, c
    return F


def _imm_process_noise(dt: float, accel_var: float, omega_var: float = 0.0) -> np.ndarray:
    """连续白加速度噪声离散化得到的 ``5×5`` 过程噪声 ``Q``。

    匀速/常转弯模型的状态误差主要来自未建模加速度，其离散积分协方差为
    ``Q[0:4,0:4] = q·[[dt⁴/4, dt³/2], [dt³/2, dt²]] ⊗ I₂``（按位置/速度分块）；
    ``omega_var`` 只给 CT 模型留一点角速度容差（CV 模型通常取 0）。
    """
    q = np.zeros((5, 5), dtype=np.float64)
    q[0, 0] = q[1, 1] = accel_var * dt**4 / 4.0
    q[0, 2] = q[2, 0] = q[1, 3] = q[3, 1] = accel_var * dt**3 / 2.0
    q[2, 2] = q[3, 3] = accel_var * dt**2
    q[4, 4] = omega_var
    return q


def make_imm_models(
    x0: np.ndarray,
    P0: np.ndarray,
    R: np.ndarray,
    dt: float = 1.0,
    omega: float = 0.6,
    q_cv: float = 0.5,
    q_ct: float = 0.5,
    switch_prob: float = 0.05,
    h=cartesian_h,
    jac_h=cartesian_jacobian,
) -> tuple[list[EKF], np.ndarray, np.ndarray]:
    """构造经典 **CV + CT+ + CT−** 三模型 IMM 的组件。

    Args:
        x0: ``(5,)`` 初始状态 ``[px, py, vx, vy, ω]``。
        P0: ``(5, 5)`` 初始协方差。
        R: ``(m, m)`` 观测噪声协方差。
        dt: 步长。
        omega: 左右转弯模型的固定角速度幅值（``±omega``）。
        q_cv: CV 模型的白加速度噪声强度。
        q_ct: CT 模型的白加速度噪声强度。
        switch_prob: 每步从任一模型切换到另一特定模型的概率 ``p``，
            转移矩阵为 ``(1−2p)I + p(J−I)``（对角 ``1−2p``、非对角 ``p``）。
        h: 观测函数，默认笛卡尔位置。
        jac_h: 观测 Jacobian，默认 ``cartesian_jacobian``。

    Returns:
        ``(models, mu, transition)``，可直接喂给 :class:`IMMFilter`。
    """
    if omega <= 0:
        raise ValueError("omega 必须 > 0")
    if not 0.0 <= switch_prob <= 0.5:
        raise ValueError("switch_prob 必须在 [0, 0.5] 内")
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    P0 = np.asarray(P0, dtype=np.float64)
    specs = [
        (cv_f, cv_jacobian, _imm_process_noise(dt, q_cv, 0.0)),
        (lambda x, d: ct_f(x, d, omega), lambda x, d: ct_jacobian(x, d, omega),
         _imm_process_noise(dt, q_ct, 1e-4)),
        (lambda x, d: ct_f(x, d, -omega), lambda x, d: ct_jacobian(x, d, -omega),
         _imm_process_noise(dt, q_ct, 1e-4)),
    ]
    models = [
        EKF(x0.copy(), P0.copy(), f, h, jf, jac_h, Q, R, dt)
        for f, jf, Q in specs
    ]
    mu = np.array([0.8, 0.1, 0.1], dtype=np.float64)
    transition = np.full((3, 3), switch_prob, dtype=np.float64)
    np.fill_diagonal(transition, 1.0 - 2.0 * switch_prob)
    return models, mu, transition


# --------------------------------------------------------------------------- #
# IMM 交互多模型滤波器（Blom & Bar-Shalom, 1988）
# --------------------------------------------------------------------------- #
class IMMFilter:
    """交互多模型滤波器：多个 EKF 并行 + 马尔可夫切换 + 似然加权混合。

    单一运动模型无法同时描述"直走"与"急转"：CV 遇到转弯会滞后，CTRV 虽有
    ``ω`` 状态但在模式切换瞬间需要时间收敛。IMM 让 ``r`` 个模型（如 CV/CT+/CT−）
    共享同一状态空间，每步做四件事：

    1. **交互（mixing）**：按混合概率 ``μ_{i|j} = μ_i Π_{ij} / c_j`` 把
       所有模型的估计 ``(x_i, P_i)`` 融合成模型 ``j`` 的滤波初值
       ``(x_{0j}, P_{0j})``，协方差里加上模型间均值差的外积（扩宽以覆盖切换）；
    2. **并行滤波**：各模型独立执行 :meth:`EKF.predict`（此时模型概率先验变 ``c``）；
    3. **观测更新与概率修正**：各模型对同一观测算高斯似然
       ``Λ_j = N(y_j; 0, S_j)``，按 ``μ_j ∝ c_j Λ_j`` 贝叶斯更新模型概率；
    4. **输出混合**：``x = Σ μ_j x_j``，``P = Σ μ_j [P_j + (x_j−x)(x_j−x)ᵀ]``。

    每个模型都是 :class:`EKF` 实例，因此观测模型、过程/观测噪声都可逐模型定制。

    用法：

    .. code-block:: python

        from algobox.vision.estimation import IMMFilter, make_imm_models
        models, mu, Pi = make_imm_models(x0, P0, R=np.eye(2) * 0.25, dt=0.1, omega=0.6)
        imm = IMMFilter(models, mu, Pi)
        imm.predict()
        imm.update(np.array([51.2, 20.3]))
        print(imm.state, imm.mode_probabilities)

    Attributes:
        models: ``r`` 个 :class:`EKF` 模型（滤波后状态存在各自内部）。
        mode_probabilities: 当前 ``(r,)`` 模型概率。
    """

    def __init__(
        self,
        models: list[EKF],
        mu: np.ndarray,
        transition: np.ndarray,
    ) -> None:
        if len(models) == 0:
            raise ValueError("models 不能为空")
        self.models = list(models)
        self.r = len(self.models)
        self.n = self.models[0].x.size
        if any(m.x.size != self.n or m.P.shape != (self.n, self.n) for m in self.models):
            raise ValueError("所有模型的状态维度与协方差形状必须一致")

        mu = np.asarray(mu, dtype=np.float64).ravel()
        Pi = np.asarray(transition, dtype=np.float64)
        if mu.shape != (self.r,):
            raise ValueError(f"mu 形状应为 {(self.r,)}，实际 {mu.shape}")
        if Pi.shape != (self.r, self.r):
            raise ValueError(f"transition 形状应为 {(self.r, self.r)}，实际 {Pi.shape}")
        if np.any(mu < 0) or mu.sum() <= 0:
            raise ValueError("mu 必须非负且总和 > 0")
        if np.any(Pi < 0) or not np.allclose(Pi.sum(axis=1), 1.0, atol=1e-9):
            raise ValueError("transition 必须非负且每行和为 1")
        self.mu = mu / mu.sum()
        self.Pi = Pi.copy()
        self._x = self._mix_states()
        self._P = self._mix_covs()

    def _mix_states(self) -> np.ndarray:
        """按当前模型概率 ``μ`` 融合各模型状态：``x = Σ μ_j x_j``。"""
        return sum(self.mu[j] * self.models[j].x for j in range(self.r))

    def _mix_covs(self, weights: np.ndarray | None = None, mean: np.ndarray | None = None) -> np.ndarray:
        """按给定权重融合协方差，含模型间均值差项 ``(x_j−x)(x_j−x)ᵀ``。"""
        w = self.mu if weights is None else weights
        x = self._mix_states() if mean is None else mean
        P = np.zeros((self.n, self.n), dtype=np.float64)
        for j, mdl in enumerate(self.models):
            d = (mdl.x - x).reshape(-1, 1)
            P += w[j] * (mdl.P + d @ d.T)
        return 0.5 * (P + P.T)

    def recombine(self) -> np.ndarray:
        """外部直接修改各模型状态后，重新计算混合输出 ``(x, P)``。

        跟踪器里常有物理约束（如检测框宽高必须 > 0）需要直接裁剪某个模型的
        状态分量；裁剪会破坏 ``IMMFilter`` 内部缓存的 ``_x / _P``，调用本方法
        即可按当前模型概率重新混合，而不必额外推进一帧。

        Returns:
            刷新后的 ``(n,)`` 混合状态估计。
        """
        self._x = self._mix_states()
        self._P = self._mix_covs()
        return self._x.copy()

    def predict_no_observation(self) -> np.ndarray:
        """无观测外推：各模型独立预测，跳过交互混合与模型概率马尔可夫扩散。

        标准 IMM 的 ``predict`` 假设"模式也可能在步间随机切换"，因此每步都用
        ``μ_pred = Πᵀμ`` 扩散概率，并把三个模型的状态按混合概率平均成下一步初值。
        在**连续多帧没有观测**的遮挡期，这个假设会带来系统性偏差：概率迅速趋向
        均匀，几条不同曲率的轨迹被平均成近似直线，目标回归时预测框已偏离圆弧。

        本方法对应"无观测期间模式保持不变"（相当于暂时把转移矩阵置为单位阵）：
        每个模型只用自己的 ``f / Q`` 外推，``μ`` 冻结，最后按 :meth:`recombine`
        重新输出混合估计与协方差（协方差含模型间均值差，仍会随遮挡增长而变宽，
        保证门控不会过紧）。检测回归后的下一次 ``predict`` 自动恢复标准交互。

        Returns:
            混合后的 ``(n,)`` 状态估计。
        """
        for mdl in self.models:
            mdl.predict()
        return self.recombine()

    def predict(self) -> np.ndarray:
        """一步交互 + 各模型外推 + 模型概率先验预测。

        混合概率 ``W[i,j] = μ_i Π_{ij} / c_j``，其中 ``c_j = Σ_i μ_i Π_{ij}``
        既是模型 ``j`` 的混合权重，也是下一步预测的模型概率先验 ``μ_pred_j``。
        """
        c = self.Pi.T @ self.mu
        if np.any(c <= 1e-300):
            raise ValueError("转移矩阵与当前模型概率导致某些模型不可达（混合概率为 0）")
        W = (self.mu[:, None] * self.Pi) / c[None, :]  # W[i,j] = μ_{i|j}
        stacked_x = np.array([m.x for m in self.models])
        for j, mdl in enumerate(self.models):
            x0 = W[:, j] @ stacked_x
            P0 = self._mix_covs(weights=W[:, j], mean=x0)
            mdl.x, mdl.P = x0, P0
            mdl.predict()
        self.mu = c / c.sum()
        self._x = self._mix_states()
        self._P = self._mix_covs()
        return self._x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """用一帧观测修正各模型，按高斯似然更新模型概率并输出混合估计。

        似然在 log 域计算（``log μ_j − ½[m·ln(2π) + ln det S_j + y_jᵀS_j⁻¹y_j]``），
        再用 log-sum-exp 归一化，避免弱似然连乘导致数值下溢。

        Args:
            z: ``(m,)`` 观测向量。

        Returns:
            混合后的 ``(n,)`` 状态估计。
        """
        z = np.asarray(z, dtype=np.float64).ravel()
        m = z.size
        loglik = np.empty(self.r, dtype=np.float64)
        for j, mdl in enumerate(self.models):
            y, S = mdl.update(z, return_cov=True)
            sign, logdet = np.linalg.slogdet(S)
            if sign <= 0:
                raise ValueError(f"模型 {j} 的新息协方差非正定")
            quad = float(y @ np.linalg.solve(S, y))
            loglik[j] = -0.5 * (m * np.log(2.0 * np.pi) + logdet + quad)
        logw = np.log(np.maximum(self.mu, 1e-300)) + loglik
        logw -= logw.max()
        w = np.exp(logw)
        self.mu = w / w.sum()
        self._x = self._mix_states()
        self._P = self._mix_covs()
        return self._x.copy()

    def step(self, z: np.ndarray) -> np.ndarray:
        """先预测再更新一帧（等价于 ``predict(); update(z)``）。"""
        self.predict()
        return self.update(z)

    def gating_distance(self, z: np.ndarray) -> float:
        """任一模型能解释该观测即可通过门控：返回各模型马氏距离平方的最小值。"""
        return min(float(m.gating_distance(z)) for m in self.models)

    @property
    def state(self) -> np.ndarray:
        """混合状态估计 ``(n,)``（副本）。"""
        return self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        """混合状态协方差 ``(n, n)``（副本）。"""
        return self._P.copy()

    @property
    def mode_probabilities(self) -> np.ndarray:
        """当前模型概率 ``(r,)``（副本，顺序与 ``models`` 一致）。"""
        return self.mu.copy()
