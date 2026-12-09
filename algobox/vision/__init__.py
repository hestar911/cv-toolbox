"""计算机视觉算子子包（纯 NumPy 实现，不依赖 OpenCV）。

模块划分与典型 CV 流水线对应：

.. code-block:: text

    原图 ──filters──▶ 去噪/增强 ──edges──▶ 边缘
                          │                  │
                          └──morphology──▶ 二值 & 连通域
                                             │
                          hough ◀────────────┘ 直线检测
                                             │
    检测框 ──detection──▶ NMS / mAP ──tracking──▶ 轨迹
    恢复图 ──metrics──────▶ PSNR / SSIM

各模块职责：

* :mod:`~algobox.vision.filters`     —— 均值/高斯/中值/双边滤波、锐化
* :mod:`~algobox.vision.morphology`  —— 腐蚀/膨胀/开闭、连通域标记、外接框
* :mod:`~algobox.vision.edges`       —— Sobel 梯度、Canny、LoG
* :mod:`~algobox.vision.hough`       —— Hough 直线变换
* :mod:`~algobox.vision.detection`   —— IoU、NMS、Soft-NMS、AP/mAP
* :mod:`~algobox.vision.metrics`     —— MSE/MAE/PSNR/SSIM
* :mod:`~algobox.vision.tracking`    —— 匈牙利匹配、IoU 跟踪器
"""

from __future__ import annotations

from .detection import (
    average_precision,
    bbox_iou,
    iou_matrix,
    mean_average_precision,
    nms,
    soft_nms,
    xywh_to_xyxy,
    xyxy_to_xywh,
)
from .edges import canny, laplacian_of_gaussian, sobel_gradients
from .filters import (
    bilateral_filter,
    box_filter,
    convolve2d,
    gaussian_blur,
    gaussian_kernel,
    median_filter,
    unsharp_mask,
)
from .hough import draw_line_segments, hough_line_segments, hough_lines
from .metrics import evaluate_restoration, mae, mse, psnr, ssim
from .morphology import (
    bounding_boxes,
    closing,
    dilate,
    erode,
    label_connected_components,
    opening,
    region_area,
)
from .tracking import IoUTracker, linear_assignment

__all__ = [
    # filters
    "convolve2d",
    "box_filter",
    "gaussian_kernel",
    "gaussian_blur",
    "median_filter",
    "bilateral_filter",
    "unsharp_mask",
    # morphology
    "erode",
    "dilate",
    "opening",
    "closing",
    "label_connected_components",
    "bounding_boxes",
    "region_area",
    # edges
    "sobel_gradients",
    "canny",
    "laplacian_of_gaussian",
    # hough
    "hough_lines",
    "hough_line_segments",
    "draw_line_segments",
    # detection
    "bbox_iou",
    "iou_matrix",
    "nms",
    "soft_nms",
    "average_precision",
    "mean_average_precision",
    "xywh_to_xyxy",
    "xyxy_to_xywh",
    # metrics
    "mse",
    "mae",
    "psnr",
    "ssim",
    "evaluate_restoration",
    # tracking
    "linear_assignment",
    "IoUTracker",
]
