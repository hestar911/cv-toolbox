"""IMM 预测步接入 SORT / DeepSORT / HybridReID 的对比演示（纯 NumPy）。

运行：
    python projects/motion_detect/demo_imm_tracking.py

演示两件事：
    1. 单目标"直走 → 左转 → 直走 → 右转 → 直走 + 中段 5 帧遮挡"下，
       相同关联参数时 CV 卡尔曼与 CV+CT± IMM 的 IDSW / MOTA / 预测误差差异；
    2. ``motion_model="imm"`` 是一个**预测步插件**：DeepSORT 与 HybridReID
       不用改关联逻辑，传一个参数即可挂上多模型运动预测。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from projects.motion_detect import (
    DeepSortTracker,
    HybridReIDTracker,
    IMMBoxFilter,
    SORTTracker,
    evaluate_tracking,
)

# 五段运动相位：[起始帧, 结束帧, 角速度 rad/帧]
PHASES = [(0, 20, 0.0), (20, 45, 0.3), (45, 60, 0.0), (60, 85, -0.3), (85, 100, 0.0)]
PHASE_NAMES = [("直走①", 0, 20), ("左转", 20, 45), ("直走②", 45, 60),
               ("右转", 60, 85), ("直走③", 85, 100)]


def make_maneuver_clip(
    seed: int = 0,
    noise: float = 0.5,
    size: float = 20.0,
    occlusion: tuple[int, int] = (30, 35),
    n_frames: int = 100,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """合成多段机动 + 短遮挡序列。

    航向角 ``theta`` 在每段按 ``omega`` 连续累加，位置用**中点法**推进
    ``p += v·[cos(theta+ω/2), sin(theta+ω/2)]``，保证模式切换处速度连续、
    轨迹是分段圆弧 + 直线拼接，而不是位置跳变。

    Returns:
        ``(gt_boxes, gt_ids, detections, frames)``；遮挡帧 ``detections`` 为空。
    """
    rng = np.random.default_rng(seed)
    cx, cy, theta, speed = 60.0, 60.0, 0.0, 6.0
    gt_boxes: list[np.ndarray] = []
    gt_ids: list[np.ndarray] = []
    detections: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    for k in range(n_frames):
        omega = next(w for a, b, w in PHASES if a <= k < b)
        if k:
            cx += speed * np.cos(theta + 0.5 * omega)
            cy += speed * np.sin(theta + 0.5 * omega)
            theta += omega
        box = np.array([cx - size / 2, cy - size / 2,
                        cx + size / 2, cy + size / 2], dtype=np.float64)
        gt_boxes.append(box.reshape(1, 4))
        gt_ids.append(np.array([1], dtype=np.int64))

        frame = np.full((320, 320, 3), 40, dtype=np.uint8)
        x1, y1, x2, y2 = np.clip(box, 0, 320).astype(int)
        frame[y1:y2, x1:x2] = (220, 40, 40)
        frames.append(frame)

        if occlusion[0] <= k < occlusion[1]:
            detections.append(np.zeros((0, 4), dtype=np.float64))
        else:
            detections.append((box + rng.normal(0, noise, 4)).reshape(1, 4))
    return gt_boxes, gt_ids, detections, frames


def _center_rmse(out: list[list[dict]], gt_boxes: list[np.ndarray]) -> float:
    """输出框中心相对真值中心的 RMSE（仅统计有输出的帧）。"""
    errs = []
    for preds, gt in zip(out, gt_boxes):
        if preds:
            errs.append(float(np.linalg.norm(preds[0]["box"][:2] - gt[0, :2])))
    return float(np.sqrt(np.mean(np.square(errs))))


def section_sort_kf_vs_imm() -> None:
    """对比 SORT 的两种预测步，并展示 IMM 的模型概率随相位切换。"""
    print("\n" + "=" * 78)
    print("1. SORT：CV 卡尔曼 vs CV + CT± IMM（直走→左转→直走→右转→直走 + 5 帧遮挡）")
    print("=" * 78)
    gt_boxes, gt_ids, dets, _ = make_maneuver_clip()
    # IoU 门限放松到 0.1，主要由马氏距离门控把关；KF 与 IMM 完全同参
    common = dict(min_hits=1, max_age=20, iou_threshold=0.1, gate_chi2=9.4877)
    results = {}
    for model in ("kf", "imm"):
        tracker = SORTTracker(motion_model=model, imm_omega=0.3, **common)
        out = [tracker.update(d) for d in dets]
        results[model] = (evaluate_tracking(gt_boxes, gt_ids, out), _center_rmse(out, gt_boxes))
        print(f"  {model:<3}  MOTA {results[model][0]['mota']:.3f}  |  "
              f"IDSW {results[model][0]['idsw']:>2}  |  "
              f"轨迹 ID 数 {results[model][0]['n_pred_ids']:>2}  |  "
              f"中心 RMSE {results[model][1]:.2f} px")
    print("  → 同一套关联参数下，CV 在急转/遮挡处反复外推失准并新建 ID；"
          "IMM 按似然切到 CT+ / CT−，把 IDSW 降为 0。")

    # 逐帧记录 IMM 模型概率（[CV, CT+, CT−]）
    tracker = SORTTracker(motion_model="imm", imm_omega=0.3, **common)
    hist: list[tuple[int, np.ndarray]] = []
    for k, d in enumerate(dets):
        out = tracker.update(d)
        if out:
            trk = next(t for t in tracker.tracks if t.id == out[0]["id"])
            hist.append((k, trk.kf.mode_probabilities))
    print("  IMM 平均模型概率 [CV, CT+, CT−]：")
    for name, a, b in PHASE_NAMES:
        p = np.mean([m for k, m in hist if a <= k < b], axis=0)
        print(f"    {name:<4} μ = [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]")
    print("  → 直走段 CV 占优、左转段 CT+ 占优、右转段 CT− 占优，与真值机动一致。")


def section_appearance_trackers() -> None:
    """验证 ``motion_model="imm"`` 可直插 DeepSORT 与 HybridReID。"""
    print("\n" + "=" * 78)
    print("2. 预测步插件：DeepSORT / HybridReID 直接用 motion_model='imm'")
    print("=" * 78)
    gt_boxes, gt_ids, dets, frames = make_maneuver_clip()
    for cls in (DeepSortTracker, HybridReIDTracker):
        for model in ("kf", "imm"):
            kwargs = dict(
                min_hits=1, max_age=20,
                appearance_threshold=0.5, motion_model=model, imm_omega=0.3,
            )
            if cls is DeepSortTracker:
                kwargs["iou_threshold"] = 0.1
            tracker = cls(**kwargs)
            out = [tracker.update(d, image=img) for d, img in zip(dets, frames)]
            m = evaluate_tracking(gt_boxes, gt_ids, out)
            filt = type(tracker.tracks[0].kf).__name__ if tracker.tracks else "-"
            print(f"  {cls.__name__:<17} {model:<3}  MOTA {m['mota']:.3f}  |  "
                  f"IDSW {m['idsw']:>2}  |  FP {m['fp']:>2}  |  "
                  f"滤波器 {filt}")
    print("  → 三个跟踪器共享同一个框滤波器工厂，关联层（级联 / λ 混合代价）零改动。")


def section_gating_and_limit() -> None:
    """门控的"任一模型可解释"语义，以及长遮挡下 IMM 的已知局限。"""
    print("\n" + "=" * 78)
    print("3. 门控语义与已知局限")
    print("=" * 78)
    f = IMMBoxFilter(np.array([10.0, 10.0, 30.0, 30.0]), omega=0.3)
    f.predict()
    f.update(np.array([14.0, 12.0, 34.0, 32.0]))
    f.predict()
    near = np.array([15.0, 12.0, 35.0, 32.0])
    far = np.array([115.0, 112.0, 135.0, 132.0])
    d2 = f.gating_distance(np.stack([near, far]))
    print(f"  马氏距离平方（取三模型最小值）：近框 {d2[0]:.2f}，远框 {d2[1]:.1f}"
          f"（门限 9.4877）")
    print("  → 只要 CV 或某个 CT 模型能解释观测就放行，避免机动瞬间误拒正确检测。")
    print("  标准 IMM 的局限：长时间无观测时模型概率会按转移矩阵扩散到近似均匀，"
          "交互混合把三条圆弧平均成直线，外推精度下降；下一节给出冻结策略的对照。")


def section_long_occlusion_ablation() -> None:
    """长遮挡消融：标准交互 vs 无观测冻结模型概率（imm_freeze_on_miss）。"""
    print("\n" + "=" * 78)
    print("4. 长遮挡消融：无观测时冻结 IMM 模型概率（imm_freeze_on_miss）")
    print("=" * 78)
    gt_boxes, gt_ids, dets, _ = make_maneuver_clip(occlusion=(30, 45))
    common = dict(min_hits=1, max_age=30, iou_threshold=0.1, gate_chi2=9.4877)
    configs = [
        ("CV 卡尔曼", dict(motion_model="kf")),
        ("IMM 标准交互", dict(motion_model="imm", imm_omega=0.3, imm_freeze_on_miss=False)),
        ("IMM 冻结概率", dict(motion_model="imm", imm_omega=0.3, imm_freeze_on_miss=True)),
    ]
    for name, cfg in configs:
        tracker = SORTTracker(**common, **cfg)
        out = [tracker.update(d) for d in dets]
        m = evaluate_tracking(gt_boxes, gt_ids, out)
        print(f"  {name:<12} MOTA {m['mota']:.3f}  |  IDSW {m['idsw']:>2}  |  "
              f"轨迹 ID 数 {m['n_pred_ids']:>2}")
    print("  → 遮挡 15 帧时标准交互的概率仍会扩散；冻结后各模型独立沿圆弧外推、"
          "μ 保持不变，检测回归时仍能接上原轨迹。该开关默认开启，"
          "设 False 可复现标准 IMM。")


def main() -> None:
    print("项目：框级 IMM 预测步接入多目标跟踪（纯 NumPy）")
    section_sort_kf_vs_imm()
    section_appearance_trackers()
    section_gating_and_limit()
    section_long_occlusion_ablation()
    print("\n" + "=" * 78)
    print("结论：运动模型管'预测准不准'，关联模型管'匹配对不对'；"
          "两者解耦后，IMM 可直接替换任意基于框滤波器的预测步，"
          "并通过无观测模式持久化进一步扛住长遮挡。")
    print("=" * 78)


if __name__ == "__main__":
    main()
