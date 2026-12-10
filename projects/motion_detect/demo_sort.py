"""项目三·演示二：卡尔曼滤波 + SORT，解决"遮挡后 ID 跳变"。

直接运行：``python projects/motion_detect/demo_sort.py``

场景设计（专门用来暴露纯 IoU 关联的短板）：

    t=0 ───────── 匀速右移 ───────── t=11 │ 遮挡 5 帧 │ t=17 ───── 继续运动 ───── t=39
                                           ↑
                              目标被完全挡住，检测器这 5 帧报不出任何框
                              真值里目标**仍在运动**，位置 = 遮挡前位置 + 5×5 像素

遮挡期间目标共移动 25 px，比目标自身边长（20 px）还长，所以"遮挡前的旧框"
与"遮挡后的新位置" **IoU = 0**——纯 IoU 跟踪器必然匹配失败，只能分配新 ID。
SORT 用卡尔曼预测出的位置去接，IoU 依然很高，ID 保持不变。
"""

from __future__ import annotations

import os
import sys

# 以脚本方式运行时把项目根加入模块搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认非 UTF-8，中文输出会抛 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision.detection import bbox_iou
from algobox.vision.morphology import bounding_boxes, label_connected_components
from algobox.vision.tracking import IoUTracker
from projects.motion_detect import (
    SORTTracker,
    evaluate_tracking,
    format_tracking_table,
    make_occlusion_sequence,
)
from projects.motion_detect.kalman import KalmanBoxFilter


def simple_detect(frame: np.ndarray, thr: float = 160.0, min_area: int = 16) -> np.ndarray:
    """最简检测器：亮度阈值 + 连通域，只为给跟踪器提供输入框。

    这里不追求检测质量——本演示考察的是"关联"环节，检测器只要能如实反映
    "遮挡期间看不见目标"就够了。
    """
    mask = frame > thr
    labels, count = label_connected_components(mask, connectivity=8)
    boxes = []
    for (x, y, w, h) in bounding_boxes(labels, count):
        if w * h >= min_area:
            boxes.append([x, y, x + w, y + h])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def run_tracker(tracker, detections: list[np.ndarray]) -> list[list[dict]]:
    """把整段序列喂给跟踪器，收集每帧输出。"""
    return [tracker.update(d) for d in detections]


def main() -> int:
    frames, gt, gt_ids = make_occlusion_sequence()
    detections = [simple_detect(f) for f in frames]

    print("=" * 68)
    print("项目三·演示二 · 卡尔曼滤波 + SORT（遮挡下保持 ID）")
    print("=" * 68)
    print(f"序列 {len(frames)} 帧，图像 {frames[0].shape[1]}×{frames[0].shape[0]}")
    print("遮挡设置：t=12~16 目标完全不可见（真值仍在运动，每帧右移 5 px）")
    print("可见帧检测数：" + "".join("●" if len(d) else "·" for d in detections))
    print("              t=0" + " " * (len(detections) - 6) + f"t={len(detections)-1}")

    # ------------------------------------------------------------------ #
    # 1. 卡尔曼能否在没有任何检测的情况下"猜"出目标在哪
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 68)
    print("① 卡尔曼预测精度：遮挡前只喂 12 帧检测，之后纯外推")
    print("=" * 68)

    # 关键：滤波器必须先在**有检测**的帧上跑一遍，才能从"位置的变化"里估出速度。
    # 只拿一帧初始化然后一直 predict，速度恒为 0，预测框原地不动——这是常见的
    # 误解（也是本次演示第一版写错的地方）。正确用法是"逐帧 predict + update"。
    kf = KalmanBoxFilter(detections[0][0])
    for t in range(1, 12):  # t=1..11，全部有检测
        kf.predict()
        kf.update(detections[t][0])
    learned_v = kf.velocity[0]
    print(f"从 12 帧检测中学到的速度：vx = {learned_v:.2f} px/帧（真值 5.00 px/帧）")

    print(f"\n{'帧':>4} {'真值中心':>14} {'预测中心':>14} {'误差(px)':>9} {'IoU':>7}")
    print("-" * 56)
    errs = []
    for t in range(12, 19):
        kf.predict()  # 注意：没有 update，纯外推
        if len(gt[t]) == 0:
            continue
        true_box = gt[t][0]
        pred_box = kf.box
        tc = np.array([(true_box[0] + true_box[2]) / 2, (true_box[1] + true_box[3]) / 2])
        pc = np.array([(pred_box[0] + pred_box[2]) / 2, (pred_box[1] + pred_box[3]) / 2])
        err = float(np.linalg.norm(tc - pc))
        iou = bbox_iou(pred_box, true_box)
        errs.append(err)
        print(f"{t:>4} ({tc[0]:6.1f},{tc[1]:6.1f}) ({pc[0]:6.1f},{pc[1]:6.1f}) {err:9.2f} {iou:7.3f}")
    print(f"\n纯匀速运动下外推误差保持在 {max(errs):.1f} px 以内（只是速度估计的微小偏差），")
    print(f"遮挡结束后第 1 帧（t=17）预测 IoU = {bbox_iou(kf.box, gt[17][0]):.3f}"
          f" —— 远高于匹配阈值 0.3，所以能接上")

    # ------------------------------------------------------------------ #
    # 2. 两个跟踪器的逐帧 ID 对比
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 68)
    print("② 逐帧 ID 对比：IoU Tracker vs SORT")
    print("=" * 68)

    # 两个跟踪器用完全相同的参数，唯一差别是"有没有卡尔曼预测"
    iou_tracker = IoUTracker(iou_threshold=0.3, max_age=6, min_hits=1)
    sort_tracker = SORTTracker(iou_threshold=0.3, max_age=6, min_hits=1, use_gating=True)

    out_iou = run_tracker(iou_tracker, detections)
    out_sort = run_tracker(sort_tracker, detections)

    def id_sequence(outs: list[list[dict]]) -> str:
        """把每帧输出的主目标 ID 转成一行字符串（无输出记作 -）。"""
        cells = []
        for o in outs:
            cells.append(f"{o[0]['id']}" if o else "-")
        return " ".join(f"{c:>2}" for c in cells)

    print("帧号    " + " ".join(f"{t:>2}" for t in range(len(frames))))
    print("IoU     " + id_sequence(out_iou))
    print("SORT    " + id_sequence(out_sort))
    print("遮挡期  " + " ".join(" ▲" if 12 <= t < 17 else "  " for t in range(len(frames))))

    # ------------------------------------------------------------------ #
    # 3. 标准指标
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 68)
    print("③ MOT 标准指标（IoU ≥ 0.5 视为同一目标）")
    print("=" * 68)

    r_iou = evaluate_tracking(gt, gt_ids, out_iou)
    r_sort = evaluate_tracking(gt, gt_ids, out_sort)
    print(format_tracking_table([("IoU Tracker", r_iou), ("SORT（+卡尔曼）", r_sort)]))

    print(f"\n关键差别：IDSW {r_iou['idsw']} → {r_sort['idsw']}，"
          f"Frag {r_iou['frag']} → {r_sort['frag']}")
    print("  遮挡重新出现后，IoU Tracker 把同一目标当成新目标（新 ID、轨迹断成两段），")
    print("  SORT 靠预测接上，ID 与轨迹都保持连续。")

    # ------------------------------------------------------------------ #
    # 4. max_age 的取舍
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 68)
    print("④ 参数取舍：max_age 设多长才合适？")
    print("=" * 68)
    print("| max_age | SORT IDSW | SORT 轨迹数 | 说明 |")
    print("|---|---|---|---|")
    for max_age in (2, 3, 5, 8, 12):
        trk = SORTTracker(iou_threshold=0.3, max_age=max_age, min_hits=1)
        outs = run_tracker(trk, detections)
        r = evaluate_tracking(gt, gt_ids, outs)
        note = "遮挡 5 帧撑不住，轨迹被删" if max_age < 5 else "能穿过遮挡"
        if max_age >= 12:
            note = "目标离开画面后轨迹还残留（幽灵）"
        print(f"| {max_age} | {r['idsw']} | {r['n_pred_ids']} | {note} |")
    print("\n结论：max_age 要**略大于**预期的最长遮挡帧数。设小了遮挡久了就断，")
    print("      设大了目标真的离开画面后轨迹还会空转，产生幽灵框。")

    # ------------------------------------------------------------------ #
    # 5. 与项目原有 IoUTracker 的关系
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 68)
    print("⑤ 小结")
    print("=" * 68)
    print("· 卡尔曼只做了一件小事：给每条轨迹维护速度，让它在没有检测时也能往前走。")
    print("· 但这件小事直接决定了遮挡场景的 ID 稳定性——这是 MOTA 之外，")
    print("  下游轨迹分析（速度、停留、路径）真正在意的指标。")
    print("· 与 algobox.vision.tracking.IoUTracker 相比，SORT 只多了一步 predict，")
    print("  其余流程（匈牙利匹配、生命周期管理）完全一致，可直接替换。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
