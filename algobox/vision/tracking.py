"""多目标跟踪的关联环节（纯 NumPy 实现）。

跟踪器每帧做两件事：**预测**每个已知目标的新位置、**关联**本帧检测与已有轨迹。
大部分工程复杂度都在"关联"上——本质是一个**二分图匹配**问题：
左边是已有轨迹，右边是本帧检测，边权是两者框的 IoU。

* IoU 越大说明越可能是同一个目标；
* 每个轨迹、每个检测最多只能配一次（一对一）。

求解最小代价匹配的标准算法是**匈牙利算法**（Kuhn–Munkres），
时间复杂度 O(n³)。SORT / DeepSORT / ByteTrack 都以此为核心，
区别只在于"代价"怎么算（IoU / 外观特征 / 运动预测）。

本模块提供：

* :func:`linear_assignment` —— 匈牙利算法（最小代价分配）
* :class:`IoUTracker` —— 极简 IoU 跟踪器（SORT 去掉卡尔曼预测的版本）
"""

from __future__ import annotations

import numpy as np

from .detection import iou_matrix


def linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """匈牙利算法求解最小代价二分匹配。

    采用带势函数（potentials）的经典 O(n³) 实现，内部保证行数 ≤ 列数
    （不足时转置），因此每一行都能匹配到不同列。

    Args:
        cost_matrix: 形状 ``(N, M)`` 的代价矩阵，值越小表示越该配对。

    Returns:
        形状 ``(K, 2)`` 的数组，每行 ``(row_idx, col_idx)``，共 ``min(N, M)`` 对。
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix 必须是二维")
    if cost.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    n, m = cost.shape
    transposed = False
    if n > m:
        # 转置成"行少列多"，使每行都能找到匹配
        cost = cost.T
        n, m = m, n
        transposed = True

    INF = float("inf")
    # 势函数 u（行）与 v（列），按下标 1..n / 1..m 使用（0 号为哨兵）
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)   # p[j] = 匹配到列 j 的行号
    way = np.zeros(m + 1, dtype=np.int64) # 增广路径的前驱列

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)

        # 从虚拟列 0 出发，不断寻找一条到"未匹配列"的增广路
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                # 折算后的边权（对偶变量修正）
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            # 用 delta 更新两组势函数，保持可行性
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break  # 到达未匹配列，增广路结束

        # 沿增广路回溯，把匹配关系整体移动一格
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j] > 0]
    result = np.array(pairs, dtype=np.int64)
    if transposed and result.size:
        # 转置回来：原来的行列号互换
        result = result[:, ::-1]
    return result


def _match_with_threshold(
    iou_mat: np.ndarray, iou_threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """基于 IoU 矩阵做带阈值的匹配，返回 (匹配对, 未匹配行, 未匹配列)。

    先把 IoU 转成代价 ``1 - IoU`` 交给匈牙利算法，再把 IoU 低于阈值的配对
    剔除（这些虽被算法强行配对，但实际不成立），剩余作为真正的未匹配。
    """
    n_tracks, n_dets = iou_mat.shape
    if n_tracks == 0 or n_dets == 0:
        return [], list(range(n_tracks)), list(range(n_dets))

    cost = 1.0 - iou_mat
    pairs = linear_assignment(cost)

    matched: list[tuple[int, int]] = []
    unmatched_tracks = set(range(n_tracks))
    unmatched_dets = set(range(n_dets))
    for t, d in pairs:
        if iou_mat[t, d] >= iou_threshold:
            matched.append((t, d))
            unmatched_tracks.discard(t)
            unmatched_dets.discard(d)
    return matched, sorted(unmatched_tracks), sorted(unmatched_dets)


class Track:
    """单条轨迹的状态容器。"""

    __slots__ = ("id", "box", "hits", "age", "time_since_update")

    def __init__(self, track_id: int, box: np.ndarray) -> None:
        self.id = track_id
        self.box = box
        self.hits = 1              # 累计命中次数
        self.age = 1               # 存在帧数
        self.time_since_update = 0  # 距上次匹配的帧数


class IoUTracker:
    """极简 IoU 跟踪器：仅用框位置关联，不做卡尔曼预测。

    流程（每帧调用 :meth:`update`）：

    1. 用 IoU 矩阵 + 匈牙利算法，把已有轨迹与本帧检测做一对一匹配；
    2. 匹配上的轨迹更新框，``time_since_update`` 归零；
    3. 未匹配的检测新建轨迹；
    4. 连续 ``max_age`` 帧未匹配的轨迹被删除（目标离开画面）。

    参数 ``min_hits`` 用于过滤"只闪一帧"的误检，避免输出抖动。

    Example:
        >>> tracker = IoUTracker(iou_threshold=0.3)
        >>> dets = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=float)
        >>> out = tracker.update(dets)
        >>> len(out)
        2
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 3, min_hits: int = 1) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self._next_id = 0
        self.frame_count = 0

    def update(self, detections: np.ndarray) -> list[dict]:
        """输入本帧检测框，更新轨迹并返回当前"已确认"的目标列表。

        Args:
            detections: ``(N, 4)`` 的 xyxy 检测框；本帧无检测可传空数组。

        Returns:
            列表，每项 ``{"id": 轨迹号, "box": xyxy 框}``。
        """
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float64).reshape(-1, 4)

        # 所有轨迹先"老化"一帧
        for trk in self.tracks:
            trk.age += 1
            trk.time_since_update += 1

        active = [t for t in self.tracks if t.time_since_update <= self.max_age]

        if len(active) and len(dets):
            track_boxes = np.stack([t.box for t in active])
            iou_mat = iou_matrix(track_boxes, dets)
            matched, unmatched_tracks, unmatched_dets = _match_with_threshold(
                iou_mat, self.iou_threshold
            )
        else:
            matched, unmatched_tracks, unmatched_dets = [], list(range(len(active))), list(range(len(dets)))

        # 1) 匹配成功：更新框与命中计数
        for t_idx, d_idx in matched:
            trk = active[t_idx]
            trk.box = dets[d_idx]
            trk.hits += 1
            trk.time_since_update = 0

        # 2) 未匹配的检测：新建轨迹
        for d_idx in unmatched_dets:
            self.tracks.append(Track(self._next_id, dets[d_idx]))
            self._next_id += 1

        # 3) 清理：超过 max_age 未更新的轨迹移除
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 4) 输出：只返回"已确认"（命中次数够）且本帧刚更新过的目标
        output: list[dict] = []
        for trk in self.tracks:
            if trk.time_since_update == 0 and trk.hits >= self.min_hits:
                output.append({"id": trk.id, "box": trk.box})
        return output

    def reset(self) -> None:
        """清空所有状态，便于处理新视频序列。"""
        self.tracks.clear()
        self._next_id = 0
        self.frame_count = 0
