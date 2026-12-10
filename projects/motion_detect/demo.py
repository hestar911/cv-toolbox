"""项目三演示：视频运动目标检测与跟踪。

直接运行：``python projects/motion_detect/demo.py``
"""

from __future__ import annotations

import os
import sys

# 以脚本方式运行时，把项目根目录加入模块搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Windows 控制台默认非 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from projects.motion_detect import (
    extract_boxes,
    frame_difference,
    make_background,
    make_sequence,
    running_average_background,
    summarize_tracks,
    temporal_median_background,
    track_sequence,
)


def evaluate_frames(pred_boxes: list[np.ndarray], gt_boxes: list[np.ndarray],
                    dist: float = 12.0) -> tuple[float, float]:
    """逐帧按中心距离匹配，返回 ``(平均 Pd, 平均每帧虚警数)``。"""
    pds, fas = [], []
    for pred, gt in zip(pred_boxes, gt_boxes):
        pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
        if len(gt) == 0:
            pds.append(1.0)
            fas.append(float(len(pred)))
            continue
        pc = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], axis=1) \
            if len(pred) else np.zeros((0, 2))
        gc = np.stack([(gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2], axis=1)
        used = np.zeros(len(pred), dtype=bool)
        tp = 0
        for g in gc:
            if len(pc) == 0:
                break
            d = np.linalg.norm(pc - g, axis=1)
            for p in np.argsort(d):
                if d[p] <= dist and not used[p]:
                    used[p] = True
                    tp += 1
                    break
        pds.append(tp / len(gt))
        fas.append(float(len(pred) - tp))
    return float(np.mean(pds)), float(np.mean(fas))


def boxes_per_frame(frames: list[np.ndarray], background: np.ndarray, thresh: float = 20.0) -> list[np.ndarray]:
    """用指定背景做差分并抽框（不含跟踪）。"""
    from projects.motion_detect import background_subtract

    return [extract_boxes(background_subtract(f, background, thresh)) for f in frames]


def main() -> None:
    print("=" * 64)
    print("项目三 · 视频运动目标检测与跟踪")
    print("=" * 64)

    frames, gt = make_sequence()
    truth_bg = make_background()
    print(f"序列：{len(frames)} 帧，{frames[0].shape[1]}×{frames[0].shape[0]}，"
          f"两个匀速目标（其中一个第 25 帧入场）")

    # ---------- 1. 两种背景建模的精度对比 ----------
    bg_median = temporal_median_background(frames, n_frames=20)
    bg_running = running_average_background(frames[:20], alpha=0.05)
    err_median = float(np.abs(bg_median - truth_bg).mean())
    err_running = float(np.abs(bg_running - truth_bg).mean())
    print("\n背景建模误差（与真值背景的平均绝对差，越小越好）")
    print(f"  时间中位数(20 帧) : {err_median:6.2f} 灰度级")
    print(f"  滑动平均(α=0.05)  : {err_running:6.2f} 灰度级  ← 目标轨迹处留下鬼影")
    print(f"  中位数误差是滑动平均的 {err_median / max(err_running, 1e-9):.2f} 倍")

    # ---------- 2. 三种检测方案对比 ----------
    det_median = boxes_per_frame(frames, bg_median)
    det_running = boxes_per_frame(frames, bg_running)
    det_framediff = []
    for i in range(len(frames)):
        prev = frames[max(i - 1, 0)]
        det_framediff.append(extract_boxes(frame_difference(prev, frames[i], thresh=20.0)))

    print("\n检测性能（中心距离容差 12 像素）")
    print(f"{'方案':<26}{'平均 Pd':>9}{'平均虚警':>10}")
    print("-" * 46)
    for name, dets in (("时间中位数背景 + 差分", det_median),
                       ("滑动平均背景 + 差分", det_running),
                       ("帧差（当前帧 − 上一帧）", det_framediff)):
        pd, fa = evaluate_frames(dets, gt)
        print(f"{name:<26}{pd*100:>8.1f}%{fa:>10.1f}")
    print("  帧差法在目标移动较快时 Pd 尚可，但虚警明显更多；更重要的是它对"
          "**静止目标**完全失效")
    print("  （差分恒为 0），这是原理性缺陷，调阈值解决不了。")

    # ---------- 3. 跟踪结果 ----------
    results = track_sequence(frames, background=bg_median)
    stats = summarize_tracks(results)
    print("\n跟踪结果")
    print(f"  轨迹总数        : {stats['n_ids']}（真值目标数 2）")
    print(f"  平均存活帧数    : {stats['mean_frames_per_track']:.1f}")
    for tid, rec in sorted(stats["tracks"].items()):
        print(f"    ID {tid}: 第 {rec['first']}~{rec['last']} 帧，共 {rec['frames']} 帧")

    print("\n逐帧输出（抽样）")
    print(f"  {'帧':>4} | {'输出框数':>7} | {'轨迹 ID':<14} | {'真值数':>6}")
    print("  " + "-" * 40)
    for t in (0, 2, 10, 20, 26, 32, 40, 55):
        ids = ", ".join(str(o["id"]) for o in results[t]) or "-"
        print(f"  {t:>4} | {len(results[t]):>7} | {ids:<14} | {len(gt[t]):>6}")
    print("  说明：第 0~1 帧为跟踪器预热期（min_hits=2 要求连续命中两次才确认）。")

    # ---------- 4. 说明局限 ----------
    print("\n已知局限")
    print("  · 机位一旦移动，背景失效，需重新建模；")
    print("  · 目标长时间静止（如停下的车）会被背景吸收，随后消失；")
    print("  · IoU 关联无运动预测，目标快速移动或互相交叉时容易换 ID，")
    print("    工程上通常接入卡尔曼滤波（SORT/DeepSORT 的做法）。")


if __name__ == "__main__":
    main()
