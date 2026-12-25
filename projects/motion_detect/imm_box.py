"""框级 IMM 交互多模型滤波（纯 NumPy）：把 CV/CT± 机动估计接进 SORT/DeepSORT。

为什么需要它？ :class:`~projects.motion_detect.kalman.KalmanBoxFilter` 用的是
**常量速度（CV）**模型：目标一旦转弯，卡尔曼仍沿旧方向直线外推，遮挡期间预测框
越飘越远，检测回归后 IoU 归零、轨迹断掉重建（IDSW）。增大过程噪声虽然能让预测
"跟得上转弯"，但直走段会被观测抖动带偏，属于两头顾不上的折中。

:class:`IMMBoxFilter` 用三个并行模型共享同一个 9 维框状态：

.. code-block:: text

    x = [cx, cy, w, h, vx, vy, vw, vh, ω]      观测 z = [cx, cy, w, h]

    模型 0  CV   ：中心匀速直线，ω = 0
    模型 1  CT+  ：中心按固定角速度 +ω 做圆弧，宽高仍匀速变化
    模型 2  CT−  ：中心按固定角速度 −ω 做圆弧，宽高仍匀速变化

每帧做：交互混合 → 三个 EKF 各自预测 → 用同一观测更新并算高斯似然 →
按模型概率加权输出。直走时 CV 占优，转弯时对应 CT 占优，无需人工切换。

对外接口与 :class:`KalmanBoxFilter` 完全一致（``predict / update / box /
velocity / gating_distance``），所以 SORT、DeepSORT、HybridReIDTracker 只需
把 ``motion_model="imm"`` 传进去即可替换预测步，关联层一行都不用改。
"""

from __future__ import annotations

import numpy as np

from algobox.vision.estimation import EKF, IMMFilter
from projects.motion_detect.kalman import (
    KalmanBoxFilter,
    _cxcywh_to_xyxy,
    _xyxy_to_cxcywh,
)

__all__ = ["IMMBoxFilter", "make_box_filter"]

# 与 KalmanBoxFilter 一致的尺度相对噪声：位置 σ = 框尺度/20，速度 σ = 框尺度/160。
# 用比例而非绝对像素，20 px 小目标和 500 px 大目标都能直接用同一套参数。
_STD_POS = 1.0 / 20
_STD_VEL = 1.0 / 160
_CTRV_EPS = 1e-9


# --------------------------------------------------------------------------- #
# 9 维框状态转移与观测模型（供 EKF 使用）
# --------------------------------------------------------------------------- #
def _box_f_cv(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """CV 模型：中心与宽高都做匀速外推，角速度输出 0。

    Args:
        x: ``(9,)`` 状态 ``[cx, cy, w, h, vx, vy, vw, vh, ω]``。
        dt: 帧间步长。

    Returns:
        ``(9,)`` 推进后的状态。
    """
    cx, cy, w, h, vx, vy, vw, vh, _ = np.asarray(x, dtype=np.float64)
    return np.array(
        [cx + vx * dt, cy + vy * dt, w + vw * dt, h + vh * dt,
         vx, vy, vw, vh, 0.0],
        dtype=np.float64,
    )


def _box_jac_cv(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """``_box_f_cv`` 的 ``9×9`` 常数 Jacobian（含 ω 输出恒为 0 的零行）。"""
    F = np.eye(9, dtype=np.float64)
    F[0, 4] = F[1, 5] = F[2, 6] = F[3, 7] = dt
    F[8, 8] = 0.0
    return F


def _box_f_ct(x: np.ndarray, dt: float = 1.0, omega: float = 0.6) -> np.ndarray:
    """CT(ω) 模型：中心按固定角速度做圆弧解析积分，宽高继续匀速变化。

    圆弧积分（与 :func:`algobox.vision.estimation.ct_f` 同源）：

    ``cx' = cx + (vx·sin(ωdt) + vy·(cos(ωdt)−1)) / ω``
    ``cy' = cy + (vx·(1−cos(ωdt)) + vy·sin(ωdt)) / ω``
    ``vx' = vx·cos(ωdt) − vy·sin(ωdt)``, ``vy' = vx·sin(ωdt) + vy·cos(ωdt)``

    Args:
        x: ``(9,)`` 状态。
        dt: 帧间步长。
        omega: 固定角速度（左转正、右转负）。

    Returns:
        ``(9,)`` 推进后的状态。
    """
    cx, cy, w, h, vx, vy, vw, vh, _ = np.asarray(x, dtype=np.float64)
    if abs(omega) < _CTRV_EPS:
        # ω→0 的极限退化为匀速直线，避免除零
        return np.array(
            [cx + vx * dt, cy + vy * dt, w + vw * dt, h + vh * dt,
             vx, vy, vw, vh, omega],
            dtype=np.float64,
        )
    c = np.cos(omega * dt)
    s = np.sin(omega * dt)
    return np.array(
        [
            cx + (vx * s + vy * (c - 1.0)) / omega,
            cy + (vx * (1.0 - c) + vy * s) / omega,
            w + vw * dt,
            h + vh * dt,
            vx * c - vy * s,
            vx * s + vy * c,
            vw,
            vh,
            omega,
        ],
        dtype=np.float64,
    )


def _box_jac_ct(x: np.ndarray, dt: float = 1.0, omega: float = 0.6) -> np.ndarray:
    """``_box_f_ct`` 的 ``9×9`` Jacobian（ω 是模型参数，故第 9 行/列为零）。"""
    F = np.eye(9, dtype=np.float64)
    F[2, 6] = F[3, 7] = dt
    F[8, 8] = 0.0
    if abs(omega) < _CTRV_EPS:
        F[0, 4] = F[1, 5] = dt
        return F
    c = np.cos(omega * dt)
    s = np.sin(omega * dt)
    F[0, 4], F[0, 5] = s / omega, (c - 1.0) / omega
    F[1, 4], F[1, 5] = (1.0 - c) / omega, s / omega
    F[4, 4], F[4, 5] = c, -s
    F[5, 4], F[5, 5] = s, c
    return F


def _box_h(x: np.ndarray) -> np.ndarray:
    """观测函数：检测框只给 ``[cx, cy, w, h]``，看不到速度与角速度。"""
    return np.asarray(x, dtype=np.float64)[:4].copy()


def _box_jac_h(x: np.ndarray) -> np.ndarray:
    """``_box_h`` 的 ``4×9`` Jacobian ``[I₄  0₅]``（与状态无关的常数矩阵）。"""
    return np.hstack([np.eye(4, dtype=np.float64), np.zeros((4, 5), dtype=np.float64)])


# --------------------------------------------------------------------------- #
# 噪声协方差：按当前估计框尺度在线更新，实现尺度自适应
# --------------------------------------------------------------------------- #
def _box_process_noise(w: float, h: float, omega_var: float = 0.0) -> np.ndarray:
    """``9×9`` 过程噪声 ``Q``：对角阵，位置/速度噪声按框的宽高缩放。"""
    q = np.array(
        [
            (_STD_POS * w) ** 2, (_STD_POS * h) ** 2,
            (_STD_POS * w) ** 2, (_STD_POS * h) ** 2,
            (_STD_VEL * w) ** 2, (_STD_VEL * h) ** 2,
            (_STD_VEL * w) ** 2, (_STD_VEL * h) ** 2,
            omega_var,
        ],
        dtype=np.float64,
    )
    return np.diag(q)


def _box_measurement_noise(w: float, h: float) -> np.ndarray:
    """``4×4`` 观测噪声 ``R``：取标准位置噪声的 4 倍方差（σ 的 2 倍）。

    与 :class:`KalmanBoxFilter` 口径一致：检测框比运动模型更不可信，滤波器
    因而更愿意相信"CV/CT 运动外推"而不是单帧抖动的检测。
    """
    r = np.array(
        [(_STD_POS * w) ** 2, (_STD_POS * h) ** 2,
         (_STD_POS * w) ** 2, (_STD_POS * h) ** 2],
        dtype=np.float64,
    )
    return np.diag(r * 4.0)


class IMMBoxFilter:
    """单个检测框的 CV + CT+ + CT− 交互多模型滤波器。

    用法与 :class:`KalmanBoxFilter` 完全相同：

    .. code-block:: python

        imm = IMMBoxFilter(np.array([10., 20., 50., 60.]), dt=1.0, omega=0.6)
        imm.predict()                          # 无检测也能外推
        imm.update(np.array([25., 35., 50., 60.]))
        print(imm.box, imm.mode_probabilities) # 当前框与三模型概率

    Attributes:
        imm: 底层 :class:`~algobox.vision.estimation.IMMFilter`，含 3 个 :class:`EKF`。
        omega: 左右转弯模型角速度幅值。
        dt: 帧间步长。
    """

    def __init__(
        self,
        box_xyxy: np.ndarray,
        dt: float = 1.0,
        omega: float = 0.6,
        switch_prob: float = 0.05,
        q_cv: float = 1.0,
        q_ct: float = 1.0,
    ) -> None:
        """
        Args:
            box_xyxy: ``(4,)`` 初始检测框 xyxy。
            dt: 状态转移步长。
            omega: CT± 模型的固定角速度幅值（rad/帧），需 > 0。
            switch_prob: 每步切换到另一特定模型的概率，转移矩阵对角 ``1−2p``、
                非对角 ``p``；需落在 ``[0, 0.5]``。
            q_cv: CV 模型过程噪声倍率（> 0 可容忍轻度直线加减速）。
            q_ct: CT 模型过程噪声倍率。
        """
        if omega <= 0:
            raise ValueError(f"omega 必须 > 0，得到 {omega}")
        if not 0.0 <= switch_prob <= 0.5:
            raise ValueError(f"switch_prob 必须在 [0, 0.5]，得到 {switch_prob}")
        if q_cv <= 0 or q_ct <= 0:
            raise ValueError("q_cv 与 q_ct 必须 > 0")

        self.dt = float(dt)
        self.omega = float(omega)
        self.q_cv = float(q_cv)
        self.q_ct = float(q_ct)
        cx, cy, w, h = _xyxy_to_cxcywh(np.asarray(box_xyxy, dtype=np.float64))
        w, h = max(w, 1.0), max(h, 1.0)

        # ---- 9 维初始状态：无速度、无角速度先验；ω 不确定性覆盖 ±omega ----
        x0 = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        P0 = np.diag(
            np.array(
                [
                    (2 * _STD_POS * w) ** 2, (2 * _STD_POS * h) ** 2,
                    (2 * _STD_POS * w) ** 2, (2 * _STD_POS * h) ** 2,
                    (10 * _STD_VEL * w) ** 2, (10 * _STD_VEL * h) ** 2,
                    (10 * _STD_VEL * w) ** 2, (10 * _STD_VEL * h) ** 2,
                    self.omega ** 2,
                ],
                dtype=np.float64,
            )
        )
        R = _box_measurement_noise(w, h)
        specs = [
            (_box_f_cv, _box_jac_cv, self.q_cv, 0.0),
            (lambda x, d: _box_f_ct(x, d, self.omega),
             lambda x, d: _box_jac_ct(x, d, self.omega), self.q_ct, 1e-4),
            (lambda x, d: _box_f_ct(x, d, -self.omega),
             lambda x, d: _box_jac_ct(x, d, -self.omega), self.q_ct, 1e-4),
        ]
        models = [
            EKF(x0.copy(), P0.copy(), f, _box_h, jf, _box_jac_h,
                q_scale * _box_process_noise(w, h, omega_var),
                R.copy(), self.dt)
            for f, jf, q_scale, omega_var in specs
        ]
        mu = np.array([0.8, 0.1, 0.1], dtype=np.float64)
        Pi = np.full((3, 3), switch_prob, dtype=np.float64)
        np.fill_diagonal(Pi, 1.0 - 2.0 * switch_prob)
        self.imm = IMMFilter(models, mu, Pi)

    def _refresh_noise(self) -> None:
        """按当前各模型的框尺度重设 Q/R（尺度自适应，避免固定像素噪声）。"""
        for j, mdl in enumerate(self.imm.models):
            w = max(float(mdl.x[2]), 1.0)
            h = max(float(mdl.x[3]), 1.0)
            q_scale = self.q_cv if j == 0 else self.q_ct
            omega_var = 0.0 if j == 0 else 1e-4
            mdl.Q = q_scale * _box_process_noise(w, h, omega_var)
            mdl.R = _box_measurement_noise(w, h)

    def _enforce_positive_size(self) -> None:
        """裁剪宽高 ≥ 1 px 并重新混合：cxcywh 表示下宽高为负会让框翻转。

        每个模型单独裁剪，再调用 :meth:`IMMFilter.recombine` 刷新缓存的
        混合状态/协方差；只动状态量不动协方差，与 KalmanBoxFilter 口径一致。
        """
        for mdl in self.imm.models:
            if mdl.x[2] < 1.0:
                mdl.x[2] = 1.0
                mdl.x[6] = 0.0
            if mdl.x[3] < 1.0:
                mdl.x[3] = 1.0
                mdl.x[7] = 0.0
        self.imm.recombine()

    def predict(self, interact: bool = True) -> np.ndarray:
        """三模型外推一步；``interact=False`` 时冻结模型概率（长遮挡模式持久化）。

        Args:
            interact: 为 ``True``（默认）执行标准 IMM 交互混合与马尔可夫概率扩散；
                为 ``False`` 调用 :meth:`predict_no_observation`，各模型独立外推、
                ``μ`` 保持不变，避免长遮挡期间概率趋匀把圆弧平均成直线。

        Returns:
            混合后的 ``(9,)`` 状态估计。
        """
        if interact:
            self._refresh_noise()
            x = self.imm.predict()
            self._enforce_positive_size()
            return x
        return self.predict_no_observation()

    def predict_no_observation(self) -> np.ndarray:
        """无观测外推：各模型独立推进 + 冻结模型概率 + 宽高正约束。

        对应 :meth:`algobox.vision.estimation.IMMFilter.predict_no_observation`
        的框级封装，供跟踪器在连续缺检帧使用。

        Returns:
            混合后的 ``(9,)`` 状态估计。
        """
        self._refresh_noise()
        x = self.imm.predict_no_observation()
        self._enforce_positive_size()
        return x

    def update(self, box_xyxy: np.ndarray) -> None:
        """用一帧检测更新三个模型，并按高斯似然修正模型概率。

        Args:
            box_xyxy: ``(4,)`` 检测框 xyxy。
        """
        self._refresh_noise()
        z = _xyxy_to_cxcywh(np.asarray(box_xyxy, dtype=np.float64)).reshape(4, 1)
        self.imm.update(z.ravel())
        self._enforce_positive_size()

    def gating_distance(self, measurements: np.ndarray) -> np.ndarray:
        """批量计算各检测到当前预测的马氏距离平方，取三模型中的**最小值**。

        IMM 的门控语义是"只要有一个模型能解释该观测，就不该拒绝"——例如目标
        刚开始左转时，CV 尚不准而 CT+ 已经贴得很近。每个模型的 4 维新息协方差
        ``S = H P Hᵀ + R`` 用 Cholesky 分解后解三角线性方程求二次型，
        比逐个 ``np.linalg.inv`` 更快、数值更稳。

        Args:
            measurements: ``(N, 4)`` xyxy 检测框。

        Returns:
            ``(N,)`` 距离平方。与 KalmanBoxFilter 一样，4 自由度卡方 95%
            分位点为 **9.4877**。
        """
        meas = np.asarray(measurements, dtype=np.float64).reshape(-1, 4)
        if len(meas) == 0:
            return np.zeros((0,), dtype=np.float64)
        z = np.stack([_xyxy_to_cxcywh(m) for m in meas], axis=1)  # (4, N)
        d2 = np.full(len(meas), np.inf, dtype=np.float64)
        for mdl in self.imm.models:
            H = _box_jac_h(mdl.x)
            y = z - np.asarray(_box_h(mdl.x), dtype=np.float64).reshape(4, 1)
            S = H @ mdl.P @ H.T + mdl.R
            L = np.linalg.cholesky(0.5 * (S + S.T))
            whitened = np.linalg.solve(L, y)
            d2 = np.minimum(d2, np.sum(whitened * whitened, axis=0))
        return d2

    @property
    def box(self) -> np.ndarray:
        """混合估计对应的 xyxy 框 ``(4,)``。"""
        return _cxcywh_to_xyxy(self.imm.state[:4])

    @property
    def velocity(self) -> np.ndarray:
        """混合估计的中心速度 ``(vx, vy)``（像素/帧）。"""
        return self.imm.state[4:6].copy()

    @property
    def turn_rate(self) -> float:
        """混合估计的角速度分量 ``ω``（像素坐标系 rad/帧，左正右负）。"""
        return float(self.imm.state[8])

    @property
    def mode_probabilities(self) -> np.ndarray:
        """三模型当前概率 ``[μ_CV, μ_CT+, μ_CT−]``。"""
        return self.imm.mode_probabilities


def make_box_filter(
    box_xyxy: np.ndarray,
    dt: float = 1.0,
    motion_model: str = "kf",
    **kwargs,
) -> KalmanBoxFilter | IMMBoxFilter:
    """按名称构造框滤波器：``"kf"`` 常量速度 or ``"imm"`` CV + CT± 多模型。

    跟踪器统一通过本工厂创建 ``track.kf``，使两种运动模型对外完全可替。

    Args:
        box_xyxy: ``(4,)`` 初始检测框 xyxy。
        dt: 帧间步长。
        motion_model: ``"kf"``（别名 ``"kalman"``）或 ``"imm"``。
        **kwargs: 透传给 :class:`IMMBoxFilter` 的 ``omega / switch_prob /
            q_cv / q_ct``（``"kf"`` 模式下忽略或报错由构造函数决定）。

    Returns:
        :class:`KalmanBoxFilter` 或 :class:`IMMBoxFilter` 实例。

    Raises:
        ValueError: ``motion_model`` 不是支持的名称。
    """
    key = str(motion_model).lower()
    if key in ("kf", "kalman"):
        return KalmanBoxFilter(box_xyxy, dt=dt)
    if key == "imm":
        return IMMBoxFilter(box_xyxy, dt=dt, **kwargs)
    raise ValueError(f"未知 motion_model={motion_model!r}，可选 'kf' 或 'imm'")
