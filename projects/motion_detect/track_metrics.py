"""多目标跟踪的定量指标：MOTA / ID switch / MT / ML / Frag。

为什么不能只数"出了几条轨迹"：两个跟踪器都可能在遮挡后给出 2 条轨迹，但一个是
"目标真的分成了两段"（应该的），另一个是"同一目标 ID 跳了"（不应该的）。只看
轨迹条数分不清。下面这几个指标是 MOT Challenge 的标准口径：

.. code-block:: text

    MOTA = 1 − (FN + FP + IDSW) / GT          ← 越接近 1 越好，可为负

    * FN   漏检数（真值有、输出没有）
    * FP   虚警数（输出有、真值没有）
    * IDSW ID 跳变次数（同一真值目标被换成了另一个轨迹号）

    MT / ML   被正确跟踪帧数占比 ≥80% / ≤20% 的真值轨迹条数
    Frag      每条真值轨迹的"跟踪片段数 − 1"，衡量轨迹被切碎的程度

**为什么 IDSW 单独计数而不并进 FP/FN**：ID 跳变在检测层面全是"正确的框"，
FN 和 FP 都不会增加，但对下游任务（行为分析、轨迹取证）是致命的——同一个人的
轨迹被切成两段，速度、停留时间、路径全都算错。这正是卡尔曼预测要解决的问题，
所以必须单独度量。

匹配口径：逐帧做 IoU 矩阵 + 匈牙利分配，IoU ≥ 0.5 视为同一目标（MOT 标准）。
"""

from __future__ import annotations

import numpy as np

from algobox.vision.detection import iou_matrix
from algobox.vision.tracking import linear_assignment


def _match_frame(
    gt: np.ndarray, pred: np.ndarray, iou_threshold: float
) -> list[tuple[int, int]]:
    """单帧内做真值↔输出的最优一对一匹配，返回 ``[(gt_idx, pred_idx)]``。"""
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
    if len(gt) == 0 or len(pred) == 0:
        return []
    iou = iou_matrix(gt, pred)
    pairs = linear_assignment(1.0 - iou)
    return [(int(g), int(p)) for g, p in pairs if iou[g, p] >= iou_threshold]


def evaluate_tracking(
    gt_boxes: list[np.ndarray],
    gt_ids: list[np.ndarray],
    frames_out: list[list[dict]],
    iou_threshold: float = 0.5,
) -> dict:
    """计算整段序列的跟踪指标。

    Args:
        gt_boxes: 每帧真值框，``(N, 4)`` xyxy。
        gt_ids: 每帧真值的**固定目标编号**，与 ``gt_boxes`` 逐行对应。
        frames_out: 每帧跟踪输出，``[{"id": int, "box": (4,)}, ...]``。
        iou_threshold: 判定"同一个目标"的 IoU 下限。

    Returns:
        字典，含 ``mota / idsw / fp / fn / n_gt / n_gt_tracks / mt / ml / pt /
        frag / n_pred_ids``。
    """
    if not (len(gt_boxes) == len(gt_ids) == len(frames_out)):
        raise ValueError("gt_boxes / gt_ids / frames_out 的帧数必须一致")

    fp = fn = idsw = 0
    n_gt = 0
    # 每条真值轨迹：命中帧数、出现帧数、匹配到的输出 ID 序列
    hits: dict[int, int] = {}
    total: dict[int, int] = {}
    id_history: dict[int, list[int]] = {}

    for gt, ids, outs in zip(gt_boxes, gt_ids, frames_out):
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        pred_boxes = np.asarray([o["box"] for o in outs], dtype=np.float64).reshape(-1, 4)
        pred_ids = [int(o["id"]) for o in outs]

        matched = _match_frame(gt, pred_boxes, iou_threshold)

        n_gt += len(gt)
        for g in ids.tolist():
            total[g] = total.get(g, 0) + 1

        for g_idx, p_idx in matched:
            gid = int(ids[g_idx])
            hits[gid] = hits.get(gid, 0) + 1
            id_history.setdefault(gid, []).append(pred_ids[p_idx])
            # ID 跳变：与该目标上一次匹配到的输出 ID 不同
            hist = id_history[gid]
            if len(hist) >= 2 and hist[-1] != hist[-2]:
                idsw += 1

        fn += len(gt) - len(matched)
        fp += len(pred_boxes) - len(matched)

    # MT / ML / PT / Frag
    mt = ml = pt = frag = 0
    for gid, tot in total.items():
        ratio = hits.get(gid, 0) / tot if tot else 0.0
        if ratio >= 0.8:
            mt += 1
        elif ratio <= 0.2:
            ml += 1
        else:
            pt += 1
        # 片段数：ID 序列中相邻不同的次数，即轨迹被切成几段
        hist = id_history.get(gid, [])
        frag += sum(1 for a, b in zip(hist, hist[1:]) if a != b)

    denom = max(n_gt, 1)
    return {
        "mota": 1.0 - (fn + fp + idsw) / denom,
        "idsw": idsw,
        "fp": fp,
        "fn": fn,
        "n_gt": n_gt,
        "n_gt_tracks": len(total),
        "mt": mt,
        "ml": ml,
        "pt": pt,
        "frag": frag,
        "n_pred_ids": len({i for outs in frames_out for i in (o["id"] for o in outs)}),
    }


def format_tracking_table(rows: list[tuple[str, dict]]) -> str:
    """把多组结果格式化成 markdown 表格。

    Args:
        rows: ``[(方法名, 指标字典), ...]``。

    Returns:
        markdown 表格字符串。
    """
    header = (
        "| 方法 | MOTA(%) | IDSW | Frag | FP | FN | 输出轨迹数 | MT/ML/PT |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for name, r in rows:
        lines.append(
            f"| {name} | {r['mota']*100:.1f} | {r['idsw']} | {r['frag']} | "
            f"{r['fp']} | {r['fn']} | {r['n_pred_ids']} | "
            f"{r['mt']}/{r['ml']}/{r['pt']} |"
        )
    return "\n".join(lines)
