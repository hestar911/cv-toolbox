"""目标检测后处理与评估（纯 NumPy 实现）。

覆盖检测流程里最关键的三个环节：

1. **IoU（交并比）**：衡量两个框的重叠程度，是匹配预测与真值的基础量；
2. **NMS（非极大值抑制）**：模型通常会输出大量重叠框，NMS 按分数排序并抑制
   与高分框 IoU 过高的邻居，只留一个代表；
3. **AP / mAP**：把"按分数排序的预测"与真值做匹配，得到 Precision-Recall 曲线
   下的面积，是 COCO / VOC 评测的核心指标。

**坐标约定**：所有框统一用 ``(x1, y1, x2, y2)``，其中 ``x1 < x2``、``y1 < y2``，
即左上角与右下角坐标（不含右下边界）。这与 YOLO 的 ``xywh``、COCO 的 ``xywh``
不同，入口处请先转换。
"""

from __future__ import annotations

import numpy as np


def bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """计算两个框的 IoU（交并比）。

    ``IoU = 交集面积 / 并集面积``，范围 0–1。

    Example:
        >>> bbox_iou(np.array([0,0,2,2]), np.array([1,1,3,3]))
        0.14285714285714285
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    # 交集矩形：左上取大、右下取小
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """批量计算两组框之间的 IoU 矩阵，形状 ``(len(a), len(b))``。

    用广播实现：把坐标分别扩展成 (N,1) 与 (1,M) 后逐元素比较，
    一次算完所有配对，避免 Python 双层循环。
    """
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    ax1, ay1, ax2, ay2 = (a[:, i][:, None] for i in range(4))  # (N,1)
    bx1, by1, bx2, by2 = (b[:, i][None, :] for i in range(4))  # (1,M)

    # 交集宽高（负数截断为 0）
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih

    area_a = np.clip(ax2 - ax1, 0, None) * np.clip(ay2 - ay1, 0, None)
    area_b = np.clip(bx2 - bx1, 0, None) * np.clip(by2 - by1, 0, None)
    union = area_a + area_b - inter
    # 并集为 0 时避免除零，返回 0
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> list[int]:
    """非极大值抑制，返回保留下来的框下标（已按分数降序）。

    Args:
        boxes: 形状 ``(N, 4)`` 的 xyxy 框。
        scores: 形状 ``(N,)`` 的置信度。
        iou_threshold: 与已保留框 IoU 超过该值的候选被抑制。

    Returns:
        保留框的下标列表，从高分到低分排列。
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError("boxes 与 scores 数量必须一致")
    if len(boxes) == 0:
        return []

    order = np.argsort(-scores)  # 分数从高到低
    keep: list[int] = []
    suppressed = np.zeros(len(boxes), dtype=bool)

    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(int(idx))
        # 计算当前框与剩余所有框的 IoU，超阈值的标为抑制
        rest = np.where(~suppressed)[0]
        if rest.size == 0:
            break
        ious = iou_matrix(boxes[idx][None, :], boxes[rest])[0]
        for j, iou in zip(rest, ious):
            if j != idx and iou > iou_threshold:
                suppressed[j] = True
    return keep


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    sigma: float = 0.5,
    score_threshold: float = 1e-3,
) -> tuple[list[int], np.ndarray]:
    """Soft-NMS：不直接删除重叠框，而是按 IoU **衰减**其分数。

    传统 NMS 会把密集场景里本来正确的相邻目标（如拥挤人群）一并删掉；
    Soft-NMS 用高斯函数 ``w = exp(-IoU²/σ)`` 降低重叠框的分数，
    既抑制重复又保留真正独立的目标。

    Returns:
        ``(保留下标, 更新后的分数)``。
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).copy()
    if len(boxes) == 0:
        return [], scores

    keep: list[int] = []
    remaining = list(range(len(boxes)))
    while remaining:
        # 每轮取当前分数最高的框
        bi = max(remaining, key=lambda i: scores[i])
        remaining.remove(bi)
        if scores[bi] < score_threshold:
            continue
        keep.append(int(bi))
        # 用它与其余框的 IoU 衰减对方分数
        for j in remaining:
            iou = bbox_iou(boxes[bi], boxes[j])
            scores[j] *= np.exp(-(iou**2) / sigma)
    return keep, scores


def _match_predictions(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """把预测与真值做一对一匹配（贪心）。

    Returns:
        ``(tp_flags, matched_scores)``：按分数降序排列后，每个预测是否命中
        （命中且未被占用才算 TP）。
    """
    order = np.argsort(-np.asarray(pred_scores))
    gt_used = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(order), dtype=bool)

    for rank, idx in enumerate(order):
        if len(gt_boxes) == 0:
            break  # 没有真值，所有预测都是 FP
        ious = iou_matrix(pred_boxes[idx][None, :], gt_boxes)[0]
        best = int(np.argmax(ious))
        if ious[best] >= iou_threshold and not gt_used[best]:
            # 命中且该真值此前未被匹配 → True Positive
            tp[rank] = True
            gt_used[best] = True
    return tp, np.asarray(pred_scores)[order]


def average_precision(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> tuple[float, np.ndarray, np.ndarray]:
    """单类别平均精度 AP（all-point 插值，COCO 风格）。

    计算过程：

    1. 预测按分数降序，逐个与真值匹配，标出 TP/FP；
    2. 累加得到 Precision 与 Recall 曲线；
    3. 对 PR 曲线做"向右取包络"后积分，即曲线下面积。

    Returns:
        ``(ap, precision, recall)``。
    """
    if len(pred_boxes) == 0:
        return 0.0, np.zeros(0), np.zeros(0)
    if len(gt_boxes) == 0:
        return 0.0, np.zeros(len(pred_boxes)), np.zeros(len(pred_boxes))

    tp, _ = _match_predictions(pred_boxes, pred_scores, gt_boxes, iou_threshold)
    # 累计 TP / FP
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    recall = tp_cum / len(gt_boxes)

    # 单调包络：从后往前扫，保证 precision 不下降
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # 对每一段 recall 增量乘对应 precision 求和
    ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    return ap, precision, recall


def mean_average_precision(
    preds: list[tuple[np.ndarray, np.ndarray]],
    gts: list[np.ndarray],
    iou_threshold: float = 0.5,
) -> float:
    """多类别 mAP：对每类各算 AP 后取平均。

    Args:
        preds: 每类的 ``(boxes, scores)``。
        gts: 每类的真值框。
    """
    if len(preds) != len(gts):
        raise ValueError("preds 与 gts 的类别数必须一致")
    if not preds:
        return 0.0
    aps = [
        average_precision(pb, ps, gb, iou_threshold)[0]
        for (pb, ps), gb in zip(preds, gts)
    ]
    return float(np.mean(aps))


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """把 ``(x, y, w, h)`` 格式转换为 ``(x1, y1, x2, y2)``。

    注意 YOLO 的 xywh 往往是**归一化**的，使用前需先乘以图像宽高。
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1 = b[:, 0]
    y1 = b[:, 1]
    x2 = b[:, 0] + b[:, 2]
    y2 = b[:, 1] + b[:, 3]
    return np.stack([x1, y1, x2, y2], axis=1)


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """把 ``(x1, y1, x2, y2)`` 转换为 ``(x, y, w, h)``。"""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)
