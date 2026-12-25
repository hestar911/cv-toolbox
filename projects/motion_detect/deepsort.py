"""DeepSORT 的核心改动：把"外观"接进关联，用**级联匹配**取代单一 IoU。

SORT 的关联只看位置：``代价 = 1 − IoU(预测框, 检测框)``。它失效的场景很具体——
**目标在遮挡期间改变了运动状态**（停下、加速、转向）。此时卡尔曼会按旧速度继续
外推，预测框与目标真实位置越差越远，遮挡结束后 IoU 归零，轨迹只能断掉重建，
ID 跳变（IDSW）随之而来。

DeepSORT 的做法是：位置不可信时，改看"长什么样"。

.. code-block:: text

    逐级匹配（level = 距上次更新的帧数，由近及远）
    ┌──────────────────────────────────────────────────────────────┐
    │ level 1: 轨迹 × 检测 ──外观代价 + 匈牙利──▶ 接受剩余检测      │
    │ level 2: 剩余轨迹 × 剩余检测 ──同上──▶ ...                    │
    │ ...                                                          │
    │ level n: 仍无主的轨迹 ──IoU 兜底（外观特征为空时）            │
    └──────────────────────────────────────────────────────────────┘

三点实现约束：

1. **必须由近及远（级联）**。若把所有轨迹与所有检测放进一个矩阵，"刚丢 1 帧"
   和"丢了 15 帧"的轨迹会被平等竞争——近期轨迹的位置信息更可靠，应该先选。
2. **外观代价不能用 IoU 门控**。目标停下被遮挡时，预测框已经飘到 50 px 之外，
   IoU 恰好是 0，而这正是需要外观出手的时刻。
3. **门控值要卡在"不像"上**。Bhattacharyya 距离达到 1.0 表示两个分布毫无重叠
   （比如红衣 vs 蓝衣），必须直接拒绝，否则会拿颜色完全不同的检测去续命。
"""

from __future__ import annotations

import numpy as np

from projects.motion_detect.appearance import AppearanceGallery, describe_boxes
from projects.motion_detect.sort_tracker import SortTrack, SORTTracker

__all__ = ["DeepSortTrack", "DeepSortTracker"]


class DeepSortTrack(SortTrack):
    """带外观特征库的轨迹。运动部分完全复用 SORT，只多一个 gallery。"""

    __slots__ = ("gallery",)

    def __init__(
        self,
        track_id: int,
        box: np.ndarray,
        descriptor: np.ndarray | None = None,
        gallery_size: int = 8,
        dt: float = 1.0,
        motion_model: str = "kf",
        **filter_kwargs,
    ) -> None:
        super().__init__(track_id, box, dt=dt, motion_model=motion_model, **filter_kwargs)
        self.gallery = AppearanceGallery(size=gallery_size)
        if descriptor is not None:
            self.gallery.update(descriptor)

    def update(self, box: np.ndarray, descriptor: np.ndarray | None = None) -> None:
        """用检测修正运动状态，并把外观描述子追加进特征库。"""
        super().update(box)
        if descriptor is not None:
            self.gallery.update(descriptor)


class DeepSortTracker(SORTTracker):
    """SORT + 外观级联匹配。

    Example:
        >>> import numpy as np
        >>> from projects.motion_detect.deepsort import DeepSortTracker
        >>> tracker = DeepSortTracker(min_hits=1, max_age=15)
        >>> frame = np.zeros((100, 100, 3))
        >>> frame[20:60, 20:60] = (0.9, 0.1, 0.1)      # 一个红色方块
        >>> _ = tracker.update(np.array([[20, 20, 60, 60]], dtype=float), image=frame)
        >>> _ = tracker.update(np.zeros((0, 4)), image=frame)     # 遮挡 1 帧
        >>> tracker.update(np.array([[20, 20, 60, 60]], dtype=float), image=frame)[0]["id"]
        0
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 30,
        min_hits: int = 1,
        gate_chi2: float = 9.4877,
        dt: float = 1.0,
        use_gating: bool = True,
        appearance_threshold: float = 0.25,
        gallery_size: int = 8,
        motion_model: str = "kf",
        imm_omega: float = 0.6,
        imm_switch_prob: float = 0.05,
        imm_freeze_on_miss: bool = True,
    ) -> None:
        """
        Args:
            iou_threshold: 兜底 IoU 匹配的下限。
            max_age: 允许连续多少帧没有检测而不删除轨迹。**默认 30，与原文一致**：
                外观匹配的意义之一就是"允许轨迹等更久"，但实际上界由场景里
                最长遮挡决定——本项目合成场景的遮挡是 24 帧，设成 15 时
                DeepSORT 同样会失败（轨迹先被删掉，外观再准也没有对象可续）。
            min_hits: 轨迹确认为真实目标所需的累计命中次数。
            gate_chi2: 马氏距离门限（仅用于 IoU 兜底阶段）。
            dt: 卡尔曼的时间步长。
            use_gating: IoU 兜底阶段是否启用马氏门控。
            appearance_threshold: 外观距离上限，超过就认为"不是同一个目标"。
                本项目实测：同一目标在噪声/阴影下距离 ≈ 0.0~0.05，
                不同颜色之间 ≈ 1.0，0.25 留了很宽的余量。
            gallery_size: 每条轨迹保留最近多少帧描述子。
            motion_model: 预测步运动模型 ``"kf"`` / ``"imm"``，见 :class:`SORTTracker`。
            imm_omega: IMM 的 CT± 角速度幅值（仅 ``motion_model="imm"`` 生效）。
            imm_switch_prob: IMM 的模型切换概率（仅 ``motion_model="imm"`` 生效）。
            imm_freeze_on_miss: 连续缺检帧是否冻结 IMM 模型概率（见 :class:`SORTTracker`）。
        """
        super().__init__(
            iou_threshold=iou_threshold,
            max_age=max_age,
            min_hits=min_hits,
            gate_chi2=gate_chi2,
            dt=dt,
            use_gating=use_gating,
            motion_model=motion_model,
            imm_omega=imm_omega,
            imm_switch_prob=imm_switch_prob,
            imm_freeze_on_miss=imm_freeze_on_miss,
        )
        self.appearance_threshold = appearance_threshold
        self.gallery_size = gallery_size
        self.tracks: list[DeepSortTrack] = []

    # ------------------------------------------------------------------ #
    def update(
        self,
        detections: np.ndarray,
        image: np.ndarray | None = None,
        descriptors: np.ndarray | None = None,
    ) -> list[dict]:
        """输入本帧检测（可带图像以现算外观特征），输出已确认目标。

        Args:
            detections: ``(N, 4)`` 的 xyxy 检测框；无检测传空数组。
            image: ``(H, W, 3)`` 的 RGB 图。给了就按框裁剪现算 HSV 直方图。
            descriptors: ``(N, D)`` 的预计算描述子。批量实验（如合成序列）用它
                可以省掉重复裁剪；与 ``image`` 二选一，同时给则以本参数为准。

        Returns:
            ``[{"id": int, "box": np.ndarray}, ...]``。
        """
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float64).reshape(-1, 4)

        if descriptors is not None:
            descs = np.asarray(descriptors, dtype=np.float64).reshape(len(dets), -1)
        elif image is not None:
            descs = describe_boxes(image, dets)
        else:
            descs = np.zeros((len(dets), 0), dtype=np.float64)
        has_desc = descs.shape[0] == len(dets) and descs.shape[1] > 0

        # 0) 全部轨迹先预测一步（连续缺检时冻结 IMM 模型概率）
        for trk in self.tracks:
            freeze = self.imm_freeze_on_miss and trk.time_since_update > 0
            trk.predict(interact=not freeze)

        matched: list[tuple[int, int]] = []          # (轨迹下标, 检测下标)
        remaining = np.arange(len(dets))
        used_tracks: set[int] = set()                # 已在外观级联里匹配掉的轨迹

        # 1) 外观级联：由近及远逐级匹配
        if has_desc and remaining.size:
            for level in range(1, self.max_age + 1):
                if remaining.size == 0:
                    break
                cand = [
                    i for i, t in enumerate(self.tracks)
                    if t.time_since_update == level
                    and t.hits >= self.min_hits
                    and len(t.gallery) > 0
                ]
                if not cand:
                    continue
                cost = np.ones((len(cand), remaining.size), dtype=np.float64)
                for a, i in enumerate(cand):
                    for b, j in enumerate(remaining):
                        if not np.any(descs[j] > 0.0):
                            continue  # 检测无外观证据 → 代价保持 1.0（拒绝）
                        cost[a, b] = self.tracks[i].gallery.distance(descs[j])
                pairs = self._match_with_cost(cand, remaining, cost)
                for a, b in pairs:
                    matched.append((cand[a], int(remaining[b])))
                used_dets = {int(remaining[b]) for _a, b in pairs}
                used_tracks |= {cand[a] for a, _b in pairs}   # 逐级累积，别覆盖
                remaining = np.array([j for j in remaining if int(j) not in used_dets])

        # 2) IoU 兜底：没走上外观匹配的轨迹（无特征库 / 无描述子）仍按 SORT 走
        matched_track_idx = {i for i, _j in matched}
        free = [i for i in range(len(self.tracks))
                if i not in matched_track_idx and i not in used_tracks]
        if free and remaining.size:
            pairs, _ut, ud = self._associate([self.tracks[i] for i in free], dets[remaining])
            for a, b in pairs:
                matched.append((free[a], int(remaining[b])))
            remaining = remaining[np.asarray(ud, dtype=np.int64)] if ud else np.zeros(0, dtype=np.int64)

        # 3) 更新匹配成功的轨迹（位置 + 外观一起更新）
        for t_idx, d_idx in matched:
            desc = descs[d_idx] if has_desc else None
            self.tracks[t_idx].update(dets[d_idx], desc)

        # 4) 剩下的检测建新轨迹
        for d_idx in remaining.tolist():
            desc = descs[d_idx] if has_desc else None
            self.tracks.append(
                DeepSortTrack(
                    self._next_id, dets[d_idx], descriptor=desc,
                    gallery_size=self.gallery_size, dt=self.dt,
                    motion_model=self.motion_model, **self._filter_kwargs,
                )
            )
            self._next_id += 1

        # 5) 清理超龄轨迹
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 6) 输出本帧被更新且已确认的轨迹
        return [
            {"id": t.id, "box": t.kf.box}
            for t in self.tracks
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]

    # ------------------------------------------------------------------ #
    def _match_with_cost(
        self, cand: list[int], remaining: np.ndarray, cost: np.ndarray
    ) -> list[tuple[int, int]]:
        """按外观代价做一次匈牙利匹配，并对代价做阈值拒绝。

        这里**不做**马氏距离门控：外观匹配的前提就是"位置已经不可信"
        （目标遮挡期间停下，预测框飘出去几十像素），拿位置再去卡一遍等于
        把这个功能关掉。代价阈值 1.0（Bhattacharyya 上界）另行拦掉"完全不像"。
        """
        from algobox.vision.tracking import linear_assignment

        if cost.size == 0:
            return []
        pairs = linear_assignment(cost)
        accepted: list[tuple[int, int]] = []
        for a, b in pairs:
            if cost[a, b] > self.appearance_threshold:
                continue
            accepted.append((int(a), int(b)))
        return accepted
