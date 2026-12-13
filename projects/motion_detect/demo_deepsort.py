"""项目三·演示三：DeepSORT 式外观级联，解决"遮挡期间目标减速"导致的 ID 跳变。

直接运行：``python projects/motion_detect/demo_deepsort.py``

与 ``demo_sort`` 的分工：

* ``demo_sort``：目标遮挡期间**仍匀速**。卡尔曼外推准，SORT 已经能保住 ID
  （IDSW 1→0），不需要外观特征。
* 本演示：目标遮挡期间**减速到一半**。旧框落后、卡尔曼超前，两个位置线索同时失效，
  唯一还能用的是"它长什么样"。

场景（``appearance_scene.py``，80 帧、240×400、全参数可复现）：

    t=0 ──── 红 A 右移 4px/帧 ────▶ t=25 ┃ 遮挡条内减速 2px/帧，24 帧 ┃ t=49 ── 恢复 ──▶
                                          ↑
                        检测器在这 24 帧里完全报不出 A（整框落在灰条内）

    橙 B：从 x=380 左移 4px/帧，全程可见。颜色刻意靠近红（距离 0.54），
          用来检验"外观阈值放宽后会不会把 B 的检测拿去续 A 的轨迹"。
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision.tracking import IoUTracker
from projects.motion_detect import (
    DeepSortTracker,
    SORTTracker,
    evaluate_tracking,
    bhattacharyya,
    describe_boxes,
    format_tracking_table,
    make_slowdown_clip,
)
from projects.motion_detect.appearance_scene import SCENE


def _reference_descriptors(clip: dict) -> tuple[np.ndarray, np.ndarray]:
    """红 A、橙 B 在第 0 帧的外观描述子（作为"身份参考"）。"""
    frame, boxes, ids = clip["frames"][0], clip["gt_boxes"][0], clip["gt_ids"][0]
    red = describe_boxes(frame, boxes[[int(np.where(ids == 1)[0][0])]])[0]
    other = describe_boxes(frame, boxes[[int(np.where(ids == 2)[0][0])]])[0]
    return red, other


def _run(tracker, clip: dict, use_image: bool) -> list[list[dict]]:
    """跑完整段序列，返回逐帧输出。"""
    outs: list[list[dict]] = []
    for image, det in zip(clip["frames"], clip["detections"]):
        outs.append(tracker.update(det, image=image) if use_image else tracker.update(det))
    return outs


def main() -> int:
    clip = make_slowdown_clip()
    frames = clip["frames"]
    gt_boxes, gt_ids, dets = clip["gt_boxes"], clip["gt_ids"], clip["detections"]
    hidden = clip["hidden"]

    t0 = int(np.argmax(hidden))
    t1 = int(len(hidden) - 1 - np.argmax(hidden[::-1]))
    n_hidden = int(hidden.sum())
    # A 的真值轨迹在红目标那一行：gt 行序固定为 [橙 B, 红 A]
    before_x = float(gt_boxes[t0 - 1][1, 0])
    after_x = float(gt_boxes[t1 + 1][1, 0])
    real_shift = after_x - before_x
    stale_shift = after_x - float(gt_boxes[t0][1, 0])      # 旧框停在第一次被看见的位置
    kalman_shift = SCENE["fast_speed"] * n_hidden          # 卡尔曼按 4 px/帧外推

    print("=" * 78)
    print("【一】外观特征：HSV(H,S) 直方图 + Bhattacharyya 距离")
    print("=" * 78)
    red_ref, other_ref = _reference_descriptors(clip)
    print(f"  直方图维度 {red_ref.size}（H 12 格 × S 4 格，L1 归一化）；"
          "距离 = 1 − Σ√(p·q)，取值 [0, 1]")
    print(f"  红 A（第 0 帧） vs 自身          : {bhattacharyya(red_ref, red_ref):.3f}")
    print(f"  红 A（第 0 帧） vs 橙 B          : {bhattacharyya(red_ref, other_ref):.3f}")
    self_dist = []
    for t, (image, boxes, ids) in enumerate(zip(frames, gt_boxes, gt_ids)):
        if hidden[t]:
            continue
        self_dist.append(bhattacharyya(describe_boxes(image, boxes[[1]])[0], red_ref))
    self_arr = np.asarray(self_dist)
    print(f"  红 A 全程 vs 自身（含薄雾/噪声）: 中位 {np.median(self_arr):.3f}，"
          f"最大 {self_arr.max():.3f}")
    print("  ↑ 同目标 <0.01、异目标 0.54，两簇之间隔了两个数量级；阈值取 0.25 落在中间，")
    print("    不需要精调。灰色遮挡条没有色相（S≈0），被直方图直接丢弃，")
    print("    所以「部分遮挡」不会污染特征——这也是选 HSV 而不是 RGB 的原因。")

    print("\n" + "=" * 78)
    print(f"【二】场景：{SCENE['frames']} 帧，红 A 在遮挡条内减速走 {n_hidden} 帧")
    print("=" * 78)
    print(f"  零检测区间 t={t0}..{t1}（A 整框落在遮挡条内，共 {n_hidden} 帧）")
    print(f"  A 的真实位移 {real_shift:+.0f} px；"
          f"旧框（IoU 跟踪器）停在最后一次被看见处，落后 {stale_shift:+.0f} px；")
    print(f"  卡尔曼按 {SCENE['fast_speed']:.0f} px/帧 外推，超前 {kalman_shift - real_shift:+.0f} px"
          f"（外推 {kalman_shift:.0f} px，实际只走 {real_shift:.0f} px）")
    print("  目标边长 44 px，两条位置线索与真值的 IoU 都 < 0.3 → 位置彻底失效。")

    print("\n" + "=" * 78)
    print("【三】三种关联策略的客观指标（真值已知，IoU 匹配阈值 0.5）")
    print("=" * 78)
    results: list[tuple[str, dict]] = []
    outs_iou = _run(IoUTracker(iou_threshold=0.3, max_age=30, min_hits=1), clip, use_image=False)
    results.append(("IoU Tracker（无预测）", evaluate_tracking(gt_boxes, gt_ids, outs_iou)))
    outs_sort = _run(SORTTracker(max_age=30, min_hits=1), clip, use_image=False)
    results.append(("SORT（卡尔曼 + IoU）", evaluate_tracking(gt_boxes, gt_ids, outs_sort)))

    t_start = time.perf_counter()
    deep = DeepSortTracker(max_age=30, min_hits=1, appearance_threshold=0.25)
    outs_deep = _run(deep, clip, use_image=True)
    deep_ms = (time.perf_counter() - t_start) / len(frames) * 1000
    results.append(("DeepSORT（外观级联）", evaluate_tracking(gt_boxes, gt_ids, outs_deep)))
    print(format_tracking_table(results))
    print("  ↑ 三者 FN 都是 24：那是遮挡帧本身没检测，与算法无关，任何方法都补不回来。")
    print("    差别全在 IDSW：IoU 与 SORT 各断一次（轨迹数 3），DeepSORT 续上了（轨迹数 2）。")
    print("    注意 IoU Tracker 这次也失败——目标减速而非停下，旧框既不等于真值也不等于")
    print("    卡尔曼外推，这条场景是专门为了排除「不预测反而赢」的巧合才改成减速的。")

    print("\n" + "=" * 78)
    print("【四】两个超参的真实约束")
    print("=" * 78)
    print("  ① max_age 必须大于遮挡长度，否则轨迹先被删除，外观再准也没有对象可续：")
    print(f"  {'max_age':>8} | {'IoU: IDSW/ids':>14} | {'SORT: IDSW/ids':>15} | {'Deep: IDSW/ids':>15}")
    print("  " + "-" * 62)
    for age in (10, 24, 25, 30):
        cells = []
        for kind in ("iou", "sort", "deep"):
            if kind == "iou":
                r = evaluate_tracking(gt_boxes, gt_ids,
                                      _run(IoUTracker(iou_threshold=0.3, max_age=age, min_hits=1),
                                           clip, use_image=False))
            elif kind == "sort":
                r = evaluate_tracking(gt_boxes, gt_ids,
                                      _run(SORTTracker(max_age=age, min_hits=1),
                                           clip, use_image=False))
            else:
                r = evaluate_tracking(gt_boxes, gt_ids,
                                      _run(DeepSortTracker(max_age=age, min_hits=1),
                                           clip, use_image=True))
            cells.append(f"{r['idsw']}/{r['n_pred_ids']}")
        print(f"  {age:>8} | {cells[0]:>14} | {cells[1]:>15} | {cells[2]:>15}")
    print(f"  ↑ 遮挡 {n_hidden} 帧，max_age ≤ 24 时三条轨迹全部在遮挡结束前被删除，")
    print("    外观特征毫无用武之地。原版 DeepSORT 把 max_age 设成 30 就是这个道理：")
    print("    外观匹配的意义之一，是**允许**轨迹等得更久。")

    print("\n  ② 外观阈值扫描（同目标 <0.02、红 vs 橙 0.54，因此可用区间很宽）：")
    # 重现帧（t1+1）与"入库历史"的最近距离：决定阈值下界的就是这个数
    gallery_before = [
        describe_boxes(frames[t], dets[t][[1]])[0]
        for t in range(0, t1) if not hidden[t] and len(dets[t]) == 2
    ]
    reappear = describe_boxes(frames[t1 + 1], dets[t1 + 1][[1]])[0]
    reappear_dist = min(bhattacharyya(reappear, ref) for ref in gallery_before)
    print(f"  {'threshold':>10} | {'IDSW':>6} | {'MOTA':>6}")
    print("  " + "-" * 30)
    for th in (0.01, 0.1, 0.25, 0.5, 1.0):
        r = evaluate_tracking(
            gt_boxes, gt_ids,
            _run(DeepSortTracker(max_age=30, min_hits=1, appearance_threshold=th),
                 clip, use_image=True),
        )
        print(f"  {th:>10.2f} | {r['idsw']:>6} | {r['mota']:>6.3f}")
    print(f"  ↑ 重现帧与特征库的最近距离实测 {reappear_dist:.4f}，所以 0.01 恰好把它挡在门外，")
    print("    ID 又断一次——阈值不是「越严越好」。1.0 则等于关掉门控：本场景侥幸通过，")
    print("    因为级联顺序把 B 的检测先分给了 B 的轨迹（level 1 优先匹配）。")
    print("    正确做法是让阈值落在「同目标漂移上界」与「异目标距离下界」之间，")
    print("    而不是拍一个整数：本场景 0.02~0.5 都能过，取几何中点 0.1 附近最稳。")

    print("\n" + "=" * 78)
    print("【五】代价与局限")
    print("=" * 78)
    print(f"  DeepSORT 平均 {deep_ms:.2f} ms/帧（裁剪 + 直方图 + 级联；纯 NumPy，"
          f"{len(frames)} 帧、每帧 1~2 个目标）")
    print("  级联复杂度 O(level × 轨迹 × 检测) 次直方图比较；本实现为了可读性用了双层")
    print("  循环，轨迹数 < 20 时够用，再多要矩阵化（一次算完所有痕迹的代价矩阵）。")
    print("  局限一：灰色/无彩色目标（S≈0）直方图为空，没有外观证据，只能退回 IoU 兜底。")
    print("          外观特征治的是「有颜色 + 位置不可信」，不是万能药。")
    print("  局限二：手工 HSV 特征不含纹理与语义。真正的 DeepSORT 用 CNN 的 128 维 ReID")
    print("          特征，同色多人、换装、严重形变下差距会很明显。")
    print("  局限三：没有做外观与位置的加权代价（原版用 λ 混合）。位置可信时位置更可靠，")
    print("          二选一在密集场景（轨迹彼此靠得很近）会不如加权稳妥。")
    print("\n结论：外观特征的价值是「把可用线索从 1 条扩成 2 条」，前提是轨迹还活着；")
    print("      它不是 SORT 的替代品，而是位置线索失效时的兜底。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
