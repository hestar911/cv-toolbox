"""cv-toolbox 使用示例：走一遍典型的 CV 流水线。

直接运行：``python examples/demo.py``（需要 numpy）
"""

from __future__ import annotations

import os
import sys

# 直接以 `python examples/demo.py` 运行时，sys.path[0] 是 examples/ 目录，
# 会导致找不到 algobox 包。这里手动把项目根目录插到搜索路径最前面。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Windows 控制台默认编码可能是 cp936 / cp1252，直接 print 中文会抛
# UnicodeEncodeError。这里显式把标准输出重配为 UTF-8，保证在本地 CMD、
# PowerShell 以及 GitHub Actions 的 windows-latest 上都能正常打印。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision import (
    average_precision,
    bounding_boxes,
    canny,
    closing,
    gaussian_blur,
    hough_line_segments,
    iou_matrix,
    label_connected_components,
    linear_assignment,
    mean_average_precision,
    median_filter,
    nms,
    opening,
    psnr,
    ssim,
    IoUTracker,
)


def make_synthetic_scene(size: int = 120) -> np.ndarray:
    """合成一张测试图：深色背景 + 两个亮矩形 + 一条斜线。"""
    img = np.full((size, size), 30.0)
    img[20:40, 20:50] = 220.0     # 亮矩形 1
    img[70:90, 80:110] = 200.0    # 亮矩形 2
    # 画一条近似 45° 的斜线（逐点描边）
    for t in range(20):
        x = 10 + t * 2
        y = 100 - t * 2
        if 0 <= x < size and 0 <= y < size:
            img[y, x] = 255.0
    return img


def demo_denoise(img: np.ndarray) -> np.ndarray:
    """第 1 步：去噪。演示中值滤波与高斯滤波的差异。"""
    print("\n[1] 图像去噪")
    # 人为叠加椒盐噪声（随机的黑白点）
    rs = np.random.RandomState(0)
    noisy = img.copy()
    mask = rs.rand(*img.shape) < 0.02
    noisy[mask] = 255.0
    print(f"    加噪后 PSNR:  {psnr(img, noisy):.2f} dB")
    print(f"    中值滤波后:  {psnr(img, median_filter(noisy, 3)):.2f} dB")
    print(f"    高斯滤波后:  {psnr(img, gaussian_blur(noisy, 5, 1.0)):.2f} dB")
    return median_filter(noisy, 3)


def demo_segmentation(img: np.ndarray) -> None:
    """第 2 步：阈值分割 → 形态学清洗 → 连通域 + 外接框定位。"""
    print("\n[2] 分割与定位")
    binary = img > 128                # 简单阈值
    cleaned = opening(closing(binary, size=5), size=3)  # 闭运算补洞、开运算去噪
    labels, count = label_connected_components(cleaned, connectivity=8)
    boxes = bounding_boxes(labels, count)
    print(f"    二值前景像素: {int(binary.sum())} → 清洗后: {int(cleaned.sum())}")
    print(f"    连通域个数:  {count}")
    for i, (x, y, w, h) in enumerate(boxes, 1):
        print(f"      区域{i}: x={x}, y={y}, w={w}, h={h}")


def demo_edge_hough(img: np.ndarray) -> None:
    """第 3 步：Canny 边缘 → Hough 直线检测。"""
    print("\n[3] 边缘与直线检测")
    edges = canny(img, low_threshold=30, high_threshold=90, sigma=1.2)
    print(f"    Canny 边缘点数: {int(edges.sum())}")
    segments = hough_line_segments(edges, theta_step=1.0, threshold_ratio=0.25)
    print(f"    Hough 检出线段数: {len(segments)}")
    for x1, y1, x2, y2 in segments[:3]:  # 只打印前 3 条
        print(f"      ({x1},{y1}) → ({x2},{y2})")


def demo_detection_nms() -> None:
    """第 4 步：检测框后处理——IoU 与 NMS。"""
    print("\n[4] 检测后处理")
    boxes = np.array(
        [[20, 20, 50, 40], [22, 21, 51, 41], [80, 70, 110, 90]], dtype=float
    )
    scores = np.array([0.92, 0.85, 0.78])
    iou = iou_matrix(boxes, boxes)
    print(f"    框 0 与框 1 的 IoU: {iou[0, 1]:.3f}")
    keep = nms(boxes, scores, iou_threshold=0.5)
    print(f"    NMS 保留框下标: {keep}  (框1与框0重叠被抑制)")


def demo_evaluation() -> None:
    """第 5 步：AP 与 mAP 评测。"""
    print("\n[5] 检测精度评测")
    gt = np.array([[20, 20, 50, 40], [80, 70, 110, 90]], dtype=float)
    pred = np.array([[20, 20, 50, 40], [81, 71, 111, 91]], dtype=float)
    scores = np.array([0.9, 0.8])
    ap, _, _ = average_precision(pred, scores, gt, iou_threshold=0.5)
    print(f"    单类 AP (IoU=0.5): {ap:.3f}")
    print(f"    两类 mAP:          {mean_average_precision([(pred, scores), (pred, scores)], [gt, gt]):.3f}")


def demo_tracking() -> None:
    """第 6 步：多帧跟踪。演示 ID 在目标移动时保持不变。"""
    print("\n[6] 目标跟踪")
    tracker = IoUTracker(iou_threshold=0.3, max_age=2)
    frames = [
        np.array([[10, 10, 50, 50]], dtype=float),
        np.array([[14, 12, 54, 52]], dtype=float),   # 移动但仍重叠
        np.array([[18, 14, 58, 54]], dtype=float),
    ]
    for t, dets in enumerate(frames, 1):
        out = tracker.update(dets)
        ids = [o["id"] for o in out]
        print(f"      第 {t} 帧 → 轨迹 ID: {ids}")


def demo_matching() -> None:
    """附加：匈牙利算法的分配结果。"""
    print("\n[7] 匈牙利匹配（跟踪关联的核心）")
    cost = np.array([[0.2, 0.9], [0.8, 0.3]])  # 代价越小越该配对
    pairs = linear_assignment(cost)
    print("    代价矩阵:")
    for row in cost:
        print(f"      {row}")
    print(f"    最优分配 (行,列): {[tuple(p) for p in pairs.tolist()]}")


def demo_quality(img: np.ndarray) -> None:
    """附加：图像质量指标。"""
    print("\n[8] 图像质量指标（超分/去噪评测常用）")
    blurred = gaussian_blur(img, 5, 2.0)
    print(f"    加模糊后 PSNR: {psnr(img, blurred):.2f} dB")
    print(f"    加模糊后 SSIM: {ssim(img, blurred):.3f}")


if __name__ == "__main__":
    print("=" * 56)
    print("cv-toolbox 视觉流水线演示")
    print("=" * 56)
    scene = make_synthetic_scene()
    print(f"\n合成测试图: {scene.shape}, 灰度范围 [{scene.min():.0f}, {scene.max():.0f}]")

    denoised = demo_denoise(scene)
    demo_segmentation(denoised)
    demo_edge_hough(denoised)
    demo_detection_nms()
    demo_evaluation()
    demo_tracking()
    demo_matching()
    demo_quality(scene)
    print("\n演示结束。")
