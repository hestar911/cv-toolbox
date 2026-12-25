"""线性卡尔曼滤波（纯 NumPy），用于多目标跟踪中的运动状态预测。

为什么跟踪需要卡尔曼滤波？一句话：**检测会断，但运动不会消失**。

* 目标被遮挡、短暂变暗、运动模糊时，检测器这一帧**报不出来**；
* 若跟踪器只靠"上一帧的框"去和本帧检测做 IoU 匹配，那遮挡期间没有检测可匹配，
  轨迹只能被删除；遮挡结束后目标重新出现，跟踪器给它分配一个**新 ID**——
  这就是视频监控里"同一个行人 ID 不停跳"的典型原因（ID switch）。
* 卡尔曼滤波维护一个带**速度**的状态，遮挡期间可以按速度**外推**（predict）出
  目标应该在哪；遮挡结束时检测一回来，就能和预测框对上，ID 保持连续。

本实现采用**常量速度模型**（constant velocity），状态 8 维、观测 4 维：

.. code-block:: text

    状态 x = [cx, cy, w, h,  vx, vy, vw, vh]     ← 中心、宽高、各自的每帧变化率
    观测 z = [cx, cy, w, h]                      ← 检测框（只有位置和大小，没有速度）

    状态转移 F：位置 += 速度 · dt，速度保持不变
    观测矩阵 H：[I₄  0₄]，即只观测得到前四维

协方差更新用 **Joseph 形式** ``P = (I−KH)P(I−KH)ᵀ + KRKᵀ``，而不是课本上的
``P = (I−KH)P``。两者在数学上等价，但后者在浮点运算下会累积舍入误差，几百帧后
``P`` 可能失去对称正定性——表现为预测框突然跳飞。Joseph 形式因为显式保留了
正定项，实测稳定得多，这也是工程实现里的通行做法。

噪声参数沿用 SORT/DeepSORT 的**尺度相对**设定：噪声标准差取框宽高的固定比例，
而不是绝对像素。这样同一个跟踪器既能处理 20 像素的小目标，也能处理 500 像素
的大目标，不需要按场景重新标定。
"""

from __future__ import annotations

import numpy as np


class KalmanBoxFilter:
    """单个目标框的 8 维卡尔曼滤波（常量速度模型）。

    用法是标准的"预测 / 更新"两段式：

    .. code-block:: python

        kf = KalmanBoxFilter(np.array([10, 20, 50, 60]))   # xyxy 初始化
        kf.predict()                     # 推进一帧，得到外推位置
        kf.update(np.array([12, 21, 51, 60]))  # 用本帧检测修正
        print(kf.box)                    # 当前最佳估计（xyxy）

    Attributes:
        x: ``(8, 1)`` 状态向量。
        P: ``(8, 8)`` 状态协方差。
        F: ``(8, 8)`` 状态转移矩阵。
        H: ``(4, 8)`` 观测矩阵。
    """

    # 噪声强度：位置/尺寸噪声 = 框尺度 × 1/20，速度噪声 = 框尺度 × 1/160。
    # 速度噪声更小，意味着"相信匀速运动"的假设更强，靠预测能撑更久的遮挡。
    _STD_POS = 1.0 / 20
    _STD_VEL = 1.0 / 160

    def __init__(self, box_xyxy: np.ndarray, dt: float = 1.0) -> None:
        self.dt = float(dt)
        cx, cy, w, h = _xyxy_to_cxcywh(np.asarray(box_xyxy, dtype=np.float64))

        # ---- 状态与协方差初始化 ----
        # 初始速度置 0（第一帧无从得知速度，从零开始让它自己学）
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(8, 1)

        std_pos = self._STD_POS
        std_vel = self._STD_VEL
        # 初始不确定性：位置取 2 倍标准噪声，速度取 10 倍（完全没依据，给大一点）
        self.P = np.diag(
            np.array(
                [
                    (2 * std_pos * w) ** 2,
                    (2 * std_pos * h) ** 2,
                    (2 * std_pos * w) ** 2,
                    (2 * std_pos * h) ** 2,
                    (10 * std_vel * w) ** 2,
                    (10 * std_vel * h) ** 2,
                    (10 * std_vel * w) ** 2,
                    (10 * std_vel * h) ** 2,
                ]
            )
        )

        # ---- 状态转移矩阵 F：位置 ← 位置 + 速度·dt ----
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        # ---- 观测矩阵 H：只看得到前四维 ----
        self.H = np.hstack([np.eye(4, dtype=np.float64), np.zeros((4, 4), dtype=np.float64)])

    # ------------------------------------------------------------------ #
    # 过程/观测噪声：每步按当前框尺度重新计算，实现尺度自适应
    # ------------------------------------------------------------------ #
    def _process_noise(self) -> np.ndarray:
        """过程噪声协方差 Q：模型本身的不准（目标可能加速、转向）。"""
        w = max(self.x[2, 0], 1.0)  # 防止宽高退化为 0 导致噪声矩阵奇异
        h = max(self.x[3, 0], 1.0)
        q = np.array(
            [
                (self._STD_POS * w) ** 2,
                (self._STD_POS * h) ** 2,
                (self._STD_POS * w) ** 2,
                (self._STD_POS * h) ** 2,
                (self._STD_VEL * w) ** 2,
                (self._STD_VEL * h) ** 2,
                (self._STD_VEL * w) ** 2,
                (self._STD_VEL * h) ** 2,
            ]
        )
        return np.diag(q)

    def _measurement_noise(self) -> np.ndarray:
        """观测噪声协方差 R：检测框本身的抖动（边框回归误差）。"""
        w = max(self.x[2, 0], 1.0)
        h = max(self.x[3, 0], 1.0)
        r = np.array(
            [
                (self._STD_POS * w) ** 2,
                (self._STD_POS * h) ** 2,
                (self._STD_POS * w) ** 2,
                (self._STD_POS * h) ** 2,
            ]
        )
        # 观测噪声取标准噪声的 2 倍：检测框比预测更不可信是常见设定，
        # 让滤波器更愿意相信"匀速运动"而不是单帧抖动的检测结果。
        return np.diag(r * 4.0)

    # ------------------------------------------------------------------ #
    # 预测与更新
    # ------------------------------------------------------------------ #
    def predict(self) -> np.ndarray:
        """按常量速度模型外推一步（**不需要检测**，遮挡期间照常调用）。

        Returns:
            预测后的状态 ``(8,)``。
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self._process_noise()
        self._enforce_positive_size()
        return self.x.ravel()

    def predict_no_observation(self) -> np.ndarray:
        """无观测外推接口，与 :class:`~projects.motion_detect.imm_box.IMMBoxFilter` 对齐。

        常量速度模型本身没有"模式概率"可扩散，因此直接等价于 :meth:`predict`，
        这样跟踪器可以用同一套调用口径处理两种滤波器，不必做类型判断。
        """
        return self.predict()

    def update(self, box_xyxy: np.ndarray) -> None:
        """用一帧检测修正状态（卡尔曼增益 + Joseph 形式协方差更新）。

        Args:
            box_xyxy: 本帧该目标的检测框，``(4,)`` 的 xyxy。
        """
        z = _xyxy_to_cxcywh(np.asarray(box_xyxy, dtype=np.float64)).reshape(4, 1)
        R = self._measurement_noise()

        # 新息（innovation）：检测与预测之差
        y = z - self.H @ self.x
        # 新息协方差 S = HPHᵀ + R
        S = self.H @ self.P @ self.H.T + R
        # 卡尔曼增益 K = P Hᵀ S⁻¹
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y

        # Joseph 形式：P = (I−KH)P(I−KH)ᵀ + KRKᵀ
        # 比简化式 P = (I−KH)P 多一次右乘，但能保证 P 始终对称正定
        I_KH = np.eye(8) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        self._enforce_positive_size()

    def _enforce_positive_size(self) -> None:
        """宽高必须为正——这是 cxcywh 表示的硬约束，否则框会翻转。

        卡尔曼滤波本身不知道"宽不能为负"，遮挡久了预测的宽高可能被速度外推
        到 0 以下。这里做物理约束裁剪：宽高至少 1 像素。裁剪只动状态量、不动
        协方差，属于工程上可接受的近似（严格做法是约束卡尔曼，代价高得多）。
        """
        if self.x[2, 0] < 1.0:
            self.x[2, 0] = 1.0
            self.x[6, 0] = 0.0  # 宽度不能继续缩小
        if self.x[3, 0] < 1.0:
            self.x[3, 0] = 1.0
            self.x[7, 0] = 0.0

    # ------------------------------------------------------------------ #
    # 读取接口
    # ------------------------------------------------------------------ #
    @property
    def box(self) -> np.ndarray:
        """当前状态对应的 xyxy 框，``(4,)``。"""
        cx, cy, w, h = self.x[:4, 0]
        return _cxcywh_to_xyxy(np.array([cx, cy, w, h], dtype=np.float64))

    @property
    def velocity(self) -> np.ndarray:
        """中心点速度 ``(vx, vy)``（像素/帧），便于分析目标运动方向。"""
        return self.x[4:6, 0].copy()

    def gating_distance(self, measurements: np.ndarray) -> np.ndarray:
        """计算各检测到当前预测的**马氏距离平方**（用于级联匹配门控）。

        马氏距离考虑了不确定度：预测很确定时（P 小），检测稍微偏一点就算远；
        预测很不确定时（长时间遮挡后），同样的偏移也不算远。这正是"门控"想要的
        行为——比固定像素阈值合理。

        Args:
            measurements: ``(N, 4)`` 的 xyxy 检测框。

        Returns:
            ``(N,)`` 距离平方。4 自由度下卡方 95% 分位点约为 **9.4877**，
            超过它的配对应当拒绝。
        """
        meas = np.asarray(measurements, dtype=np.float64).reshape(-1, 4)
        if len(meas) == 0:
            return np.zeros((0,), dtype=np.float64)

        z = np.stack([_xyxy_to_cxcywh(m) for m in meas], axis=1)  # (4, N)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self._measurement_noise()
        S_inv = np.linalg.inv(S)
        # 批量算二次型 dᵀ S⁻¹ d
        return np.einsum("ij,jk,ik->i", y.T, S_inv, y.T)


# --------------------------------------------------------------------------- #
# 坐标转换工具
# --------------------------------------------------------------------------- #
def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    """``[x1, y1, x2, y2]`` → ``[cx, cy, w, h]``。"""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], dtype=np.float64)


def _cxcywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    """``[cx, cy, w, h]`` → ``[x1, y1, x2, y2]``。"""
    cx, cy, w, h = box
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float64)
