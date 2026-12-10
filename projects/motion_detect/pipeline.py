"""视频运动目标检测与跟踪（背景建模 + 差分 + IoU 关联）。

智能监控里最基础的一环：摄像头固定不动，画面里背景长期不变，只有行人/车辆在动。
这类场景不需要深度学习，传统方法又快又准，是"轻量边缘部署"的首选。

完整链条：

.. code-block:: text

    视频帧 ──背景建模(时间中位数)──▶ 背景图 B
              │
              ├──帧差 |Iₜ − B| > τ ──▶ 前景二值图
              │        │
              │        └──闭运算补洞 + 连通域 + 面积过滤 ──▶ 本帧检测框
              │
              └──IoU 矩阵 + 匈牙利匹配 ──▶ 轨迹 ID（跨帧关联）

两个关键点：

1. **背景建模**：这里用**前 N 帧的时间中位数**。中位数对"少数帧里出现的
   运动目标"天然免疫——某个像素在前 15 帧里只有 5 帧被目标遮挡，中位数取到的
   仍是背景灰度值。滑动平均做不到这一点，它会留下"鬼影"（目标走过之后的残影）。
2. **差分 + 形态学**：光照整体变化、传感器噪声会让差分图出现大量零星白点。
   闭运算先补上前景内部因目标颜色接近背景而产生的空洞，再用连通域面积过滤
   把零散噪点清掉。
3. **关联**：检测只给出"这一帧有哪些框"，跟踪靠 :class:`~algobox.vision.tracking.IoUTracker`
   用 IoU + 匈牙利做跨帧一对一匹配。目标短暂被遮挡时用 ``max_age`` 容忍丢帧。

已知局限：摄像机一旦移动、或背景发生永久变化（如停下的车），需要重跑建模；
这属于背景建模类方法的固有约束，工程上一般用定期重估或混合高斯模型解决。
"""

from __future__ import annotations

import numpy as np

from algobox.vision.morphology import bounding_boxes, closing, dilate, label_connected_components
from algobox.vision.tracking import IoUTracker


# --------------------------------------------------------------------------- #
# 背景建模
# --------------------------------------------------------------------------- #
def temporal_median_background(frames: list[np.ndarray], n_frames: int = 15) -> np.ndarray:
    """用前 ``n_frames`` 帧的**逐像素时间中位数**作为背景。

    Args:
        frames: 灰度帧序列，每帧形状 ``(h, w)``。
        n_frames: 参与建模的帧数。

    Returns:
        背景图 ``(h, w)``。
    """
    if len(frames) < n_frames:
        raise ValueError(f"帧数不足：需要 {n_frames} 帧，实际 {len(frames)} 帧")
    stack = np.stack([np.asarray(f, dtype=np.float64) for f in frames[:n_frames]], axis=0)
    return np.median(stack, axis=0)


def running_average_background(frames: list[np.ndarray], alpha: float = 0.05) -> np.ndarray:
    """滑动平均背景建模（用于在线更新，可对照"鬼影"现象）。

    .. code-block:: text

        Bₜ = (1 − α)·Bₜ₋₁ + α·Iₜ

    α 越小背景越稳但更新越慢；运动目标经过的位置会被"记住"一段时间，
    形成鬼影——这正是时间中位数要解决的问题。
    """
    if not frames:
        raise ValueError("帧序列为空")
    bg = np.asarray(frames[0], dtype=np.float64).copy()
    for frame in frames[1:]:
        bg = (1.0 - alpha) * bg + alpha * np.asarray(frame, dtype=np.float64)
    return bg


# --------------------------------------------------------------------------- #
# 前景检测
# --------------------------------------------------------------------------- #
def background_subtract(frame: np.ndarray, background: np.ndarray, thresh: float = 20.0) -> np.ndarray:
    """背景差分：与背景差异超过阈值的像素判为前景。"""
    diff = np.abs(np.asarray(frame, dtype=np.float64) - np.asarray(background, dtype=np.float64))
    return diff > thresh


def frame_difference(prev: np.ndarray, cur: np.ndarray, thresh: float = 20.0) -> np.ndarray:
    """对称帧差：相邻两帧之差。简单但有两个固有缺陷（见 demo 对照）：

    * 目标运动缓慢时，相邻帧重叠部分差异小 → **目标内部空洞**；
    * 目标完全停下时，差分为 0 → **目标消失**。
    """
    diff = np.abs(np.asarray(cur, dtype=np.float64) - np.asarray(prev, dtype=np.float64))
    return diff > thresh


def extract_boxes(
    binary: np.ndarray,
    min_area: int = 30,
    max_area: int | None = None,
) -> np.ndarray:
    """二值前景图 → 检测框：闭运算补洞 → 连通域 → 面积过滤。

    Returns:
        ``(N, 4)`` 的 xyxy 框，按 x 坐标排序（输出稳定，便于对照）。
    """
    mask = np.asarray(binary, dtype=bool)
    if not mask.any():
        return np.zeros((0, 4), dtype=np.float64)

    # 闭运算：先膨胀后腐蚀，填掉目标内部空洞而不改变外轮廓尺寸
    mask = closing(mask, size=3)
    # 再膨胀一次，把零散噪点与主体连成一块
    mask = dilate(mask, size=3)

    labels, count = label_connected_components(mask, connectivity=8)
    boxes: list[list[float]] = []
    for (x, y, w, h) in bounding_boxes(labels, count):
        area = int(w * h)
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        boxes.append([float(x), float(y), float(x + w), float(y + h)])

    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(sorted(boxes, key=lambda b: b[0]), dtype=np.float64)


# --------------------------------------------------------------------------- #
# 检测 + 跟踪
# --------------------------------------------------------------------------- #
def track_sequence(
    frames: list[np.ndarray],
    background: np.ndarray | None = None,
    thresh: float = 20.0,
    min_area: int = 30,
    iou_threshold: float = 0.2,
    max_age: int = 5,
    min_hits: int = 2,
) -> list[list[dict]]:
    """对整段序列做"检测 + 跟踪"，返回每帧的已确认目标。

    Args:
        frames: 灰度帧序列。
        background: 背景图；``None`` 时自动用前 15 帧的时间中位数建模。
        thresh: 前景判定阈值。
        min_area: 连通域最小面积。
        iou_threshold: IoU 关联阈值。
        max_age: 允许连续丢失的帧数。
        min_hits: 轨迹被确认所需的最小命中次数（过滤单帧误检）。

    Returns:
        长度等于帧数的列表，每项是该帧的 ``[{"id": 轨迹号, "box": xyxy}]``。
    """
    if background is None:
        n_frames = min(15, len(frames))
        background = temporal_median_background(frames, n_frames=n_frames)

    tracker = IoUTracker(iou_threshold=iou_threshold, max_age=max_age, min_hits=min_hits)
    results: list[list[dict]] = []
    for frame in frames:
        binary = background_subtract(frame, background, thresh=thresh)
        detections = extract_boxes(binary, min_area=min_area)
        results.append(tracker.update(detections))
    return results


def summarize_tracks(results: list[list[dict]]) -> dict:
    """汇总跟踪结果：轨迹数、每条轨迹的存活帧数与首末位置。"""
    stats: dict[int, dict] = {}
    for t, frame_objects in enumerate(results):
        for obj in frame_objects:
            rec = stats.setdefault(int(obj["id"]), {"frames": 0, "first": t, "last": t})
            rec["frames"] += 1
            rec["last"] = t
    return {
        "n_ids": len(stats),
        "tracks": stats,
        "mean_frames_per_track": float(np.mean([r["frames"] for r in stats.values()])) if stats else 0.0,
    }
