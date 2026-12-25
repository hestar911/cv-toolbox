"""SORT 跟踪器（Simple Online and Realtime Tracking）的纯 NumPy 实现。

与项目里已有的 :class:`algobox.vision.tracking.IoUTracker` 相比，唯一但关键的
差别是**多了一步运动预测**：

.. code-block:: text

    IoU Tracker:  上一帧的框 ──────────────┐
                                            ├── IoU 匹配 ──▶ 匈牙利分配
    本帧检测框 ─────────────────────────────┘

    SORT:         上一帧的框 ──卡尔曼预测──▶ 预测框 ─┐
                                                    ├── IoU 匹配 ──▶ 匈牙利分配
                     本帧检测框 ─────────────────────┘

这一步在目标**短暂消失**时决定成败：遮挡期间没有检测，IoU Tracker 的轨迹只能
靠"上一帧的框"硬撑几帧然后被删；SORT 则用预测框去接，因为预测框跟着目标运动，
遮挡结束后检测出现在预测位置附近，IoU 依然够高，**ID 得以保持**。

实现上还做了两件原论文里的关键设计：

1. **两阶段匹配**：先用已确认轨迹（``hits ≥ min_hits``）与检测匹配，剩下的检测
   再和未确认轨迹（刚建立的）匹配一次。避免"一个刚出现的误检抢走了老轨迹的检测"。
2. **马氏距离门控**：IoU 够高但空间上离预测太远的配对依然拒绝（卡方 95% 分位点
   9.4877，4 自由度）。这一步挡掉"两个目标擦身而过时交换 ID"的经典错误。
"""

from __future__ import annotations

import numpy as np

from algobox.vision.detection import iou_matrix
from algobox.vision.tracking import linear_assignment
from projects.motion_detect.imm_box import make_box_filter


class SortTrack:
    """SORT 中的一条轨迹：卡尔曼状态 + 生命周期计数。

    Attributes:
        id: 轨迹编号（全局唯一，新建时分配）。
        hits: 累计被检测匹配上的次数，用来判断轨迹是否"确认"。
        age: 存在过的总帧数。
        time_since_update: 距上次被检测更新的帧数，为 0 表示本帧刚更新过。
    """

    __slots__ = ("id", "kf", "hits", "age", "time_since_update", "motion_model")

    def __init__(
        self,
        track_id: int,
        box: np.ndarray,
        dt: float = 1.0,
        motion_model: str = "kf",
        **filter_kwargs,
    ) -> None:
        """
        Args:
            track_id: 轨迹编号。
            box: ``(4,)`` 初始检测框 xyxy。
            dt: 帧间步长。
            motion_model: ``"kf"``（CV 常量速度）或 ``"imm"``（CV + CT± 多模型）。
            **filter_kwargs: 透传给 :class:`~projects.motion_detect.imm_box.IMMBoxFilter`
                的参数（如 ``omega``、``switch_prob``）。
        """
        self.id = track_id
        self.motion_model = str(motion_model).lower()
        # 统一走工厂：两种滤波器对外都是 predict / update / box / gating_distance
        self.kf = make_box_filter(box, dt=dt, motion_model=self.motion_model, **filter_kwargs)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

    def predict(self, interact: bool = True) -> None:
        """推进一帧（无检测也照常调用，用于穿越遮挡）。

        Args:
            interact: 仅对 IMM 滤波器有意义。为 ``False`` 时调用
                ``predict_no_observation()``，各运动模型独立外推、冻结模型概率；
                CV 卡尔曼无模式概率，两种口径完全等价。
        """
        if interact:
            self.kf.predict()
        else:
            self.kf.predict_no_observation()
        self.age += 1
        self.time_since_update += 1

    def update(self, box: np.ndarray) -> None:
        """用本帧检测修正状态。"""
        self.kf.update(box)
        self.hits += 1
        self.time_since_update = 0

    @property
    def box(self) -> np.ndarray:
        """当前估计框（未更新的轨迹给出的是**预测框**）。"""
        return self.kf.box


class SORTTracker:
    """SORT 多目标跟踪器，调用接口与 IoUTracker 一致，便于直接替换对照。

    Example:
        >>> tracker = SORTTracker(min_hits=1)
        >>> dets = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=float)
        >>> out = tracker.update(dets)
        >>> len(out)
        2
        >>> _ = tracker.update(np.zeros((0, 4)))   # 本帧检测全丢（遮挡）
        >>> tracker.update(dets)[0]["id"]          # 遮挡结束后 ID 不变
        0
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 3,
        min_hits: int = 3,
        gate_chi2: float = 9.4877,
        dt: float = 1.0,
        use_gating: bool = True,
        motion_model: str = "kf",
        imm_omega: float = 0.6,
        imm_switch_prob: float = 0.05,
        imm_freeze_on_miss: bool = True,
    ) -> None:
        """
        Args:
            iou_threshold: IoU 匹配下限。
            max_age: 允许连续多少帧没有检测而不删除轨迹。穿越遮挡的能力主要由
                它和卡尔曼的预测精度共同决定：设太小，遮挡超过 3 帧就断；
                设太大，目标真的离开画面后轨迹还会"幽灵"式存在很久。
            min_hits: 轨迹被确认为"真实目标"所需的累计命中次数，用于压掉单帧误检。
            gate_chi2: 马氏距离门限（4 自由度卡方 95% = 9.4877）。
            dt: 状态转移的时间步长，帧间等间隔时取 1。
            use_gating: 是否启用马氏距离门控。关掉后退化为"纯 IoU + 卡尔曼"，
                可用于消融实验，观察门控到底挡掉了什么。
            motion_model: 预测步运动模型：``"kf"``（默认 CV 卡尔曼）或
                ``"imm"``（CV + CT± 交互多模型，适合频繁机动目标）。
            imm_omega: ``motion_model="imm"`` 时 CT± 的固定角速度幅值（rad/帧）。
            imm_switch_prob: ``motion_model="imm"`` 时的模型切换概率。
            imm_freeze_on_miss: 连续缺检帧是否冻结 IMM 模型概率（不做交互混合）。
                默认 ``True``：遮挡期间假定机动模式不变，避免概率趋匀、圆弧被平均成
                直线；设 ``False`` 可复现每帧都做标准交互混合的消融基线。
        """
        key = str(motion_model).lower()
        if key not in ("kf", "kalman", "imm"):
            raise ValueError(f"未知 motion_model={motion_model!r}，可选 'kf' 或 'imm'")
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.gate_chi2 = gate_chi2
        self.dt = dt
        self.use_gating = use_gating
        self.motion_model = key
        self.imm_freeze_on_miss = bool(imm_freeze_on_miss)
        self._filter_kwargs = (
            {"omega": imm_omega, "switch_prob": imm_switch_prob} if key == "imm" else {}
        )
        self.tracks: list[SortTrack] = []
        self._next_id = 0
        self.frame_count = 0

    # ------------------------------------------------------------------ #
    # 核心更新
    # ------------------------------------------------------------------ #
    def update(self, detections: np.ndarray) -> list[dict]:
        """输入本帧检测框，输出已确认目标列表。

        Args:
            detections: ``(N, 4)`` 的 xyxy 检测框；本帧无检测传空数组即可。

        Returns:
            ``[{"id": int, "box": np.ndarray}, ...]``，只包含本帧被检测更新过
            且累计命中数达到 ``min_hits`` 的轨迹。
        """
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float64).reshape(-1, 4)

        # 0) 所有轨迹先做一步预测（遮挡期间这就是唯一的运动来源）
        #    连续缺检的轨迹用"无观测外推"冻结 IMM 模型概率，避免多路圆弧被平均成直线
        for trk in self.tracks:
            freeze = self.imm_freeze_on_miss and trk.time_since_update > 0
            trk.predict(interact=not freeze)

        # 1) 按"是否已确认"分成两组：已确认的先匹配，优先级更高
        confirmed = [t for t in self.tracks if t.hits >= self.min_hits]
        unconfirmed = [t for t in self.tracks if t.hits < self.min_hits]

        # 2) 第一轮：已确认轨迹 × 全部检测
        matched_c, unmatched_c, rest = self._associate(confirmed, dets)

        # 3) 第二轮：未确认轨迹 × 第一轮剩下的检测
        #    这一步的意义：新目标出现时，它的轨迹还没攒够 hits，如果直接和
        #    老轨迹放在一起竞争，可能被 Hungarian 的错误分配抢走检测。
        if len(unconfirmed) and len(rest):
            rest_idx = np.asarray(rest, dtype=np.int64)
            matched_u, _, rest_idx2 = self._associate(unconfirmed, dets[rest_idx])
            # 把局部索引映射回原始检测索引
            matched_u = [(t, int(rest_idx[d])) for t, d in matched_u]
            rest = [int(rest_idx[d]) for d in rest_idx2]
        else:
            matched_u = []

        # 4) 更新匹配成功的轨迹
        for t_idx, d_idx in matched_c:
            confirmed[t_idx].update(dets[d_idx])
        for t_idx, d_idx in matched_u:
            unconfirmed[t_idx].update(dets[d_idx])

        # 5) 仍未匹配的检测：新建轨迹（沿用本跟踪器选定的预测模型）
        for d_idx in rest:
            self.tracks.append(
                SortTrack(
                    self._next_id, dets[d_idx], dt=self.dt,
                    motion_model=self.motion_model, **self._filter_kwargs,
                )
            )
            self._next_id += 1

        # 6) 清理：连续 max_age 帧没有检测的轨迹删除
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 7) 输出：本帧刚更新 且 已确认
        output: list[dict] = []
        for trk in self.tracks:
            if trk.time_since_update == 0 and trk.hits >= self.min_hits:
                output.append({"id": trk.id, "box": trk.kf.box})
        return output

    # ------------------------------------------------------------------ #
    # 关联：IoU 代价 + 匈牙利 + 马氏门控
    # ------------------------------------------------------------------ #
    def _associate(
        self,
        tracks: list[SortTrack],
        dets: np.ndarray,
        cost: np.ndarray | None = None,
        gate_iou: bool = True,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """在给定轨迹组与检测之间做一次带门控的一对一匹配。

        Args:
            tracks: 参与匹配的轨迹（其 ``box`` 应已做过 predict）。
            dets: 本帧检测框，``(N, 4)``。
            cost: 可选的代价矩阵，形状 ``(len(tracks), len(dets))``。为 None 时
                用 ``1 − IoU``；子类（DeepSORT 的外观级联）可传入外观距离，
                让同一套匈牙利实现服务两种代价。
            gate_iou: 是否用 IoU 下限做硬门控。外观代价下不适用（目标遮挡后
                位移可能很大而 IoU 为零），由调用方置 False。

        Returns:
            ``(匹配对, 未匹配轨迹索引, 未匹配检测索引)``。
        """
        n_t, n_d = len(tracks), len(dets)
        if n_t == 0 or n_d == 0:
            return [], list(range(n_t)), list(range(n_d))

        # 轨迹用**预测框**（predict 已在上一步做过）参与匹配
        track_boxes = np.stack([t.box for t in tracks])
        iou = iou_matrix(track_boxes, dets)

        # 代价矩阵：默认 1 - IoU。匈牙利算法求总代价最小的分配
        matrix = 1.0 - iou if cost is None else np.asarray(cost, dtype=np.float64)
        pairs = linear_assignment(matrix)

        matched: list[tuple[int, int]] = []
        unmatched_t = set(range(n_t))
        unmatched_d = set(range(n_d))

        for t, d in pairs:
            # 条件一：IoU 必须够高（外观代价模式下跳过这一条）
            if gate_iou and iou[t, d] < self.iou_threshold:
                continue
            # 条件一·补：代价达到上界（1.0）意味着"完全不像"，直接拒绝
            if cost is not None and matrix[t, d] >= 1.0:
                continue
            # 条件二（可选）：马氏距离门控，挡住"位置离谱但 IoU 尚可"的配对
            if self.use_gating:
                d2 = tracks[t].kf.gating_distance(dets[d : d + 1])
                if d2.size and d2[0] > self.gate_chi2:
                    continue
            matched.append((t, d))
            unmatched_t.discard(t)
            unmatched_d.discard(d)

        return matched, sorted(unmatched_t), sorted(unmatched_d)

    def reset(self) -> None:
        """清空状态，便于处理新序列。"""
        self.tracks.clear()
        self._next_id = 0
        self.frame_count = 0
