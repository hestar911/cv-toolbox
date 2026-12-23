"""计算机视觉算子子包（纯 NumPy 实现，不依赖 OpenCV）。

模块划分与典型 CV 流水线对应：

.. code-block:: text

    原图 ──filters──▶ 去噪/增强 ──edges──▶ 边缘
                          │                  │
                          └──morphology──▶ 二值 & 连通域
                                             │
                          hough ◀────────────┘ 直线检测
                                             │
                     corners ──▶ 亚像素角点 ──▶ 标定 / 位姿
    检测框 ──detection──▶ NMS / mAP ──tracking──▶ 轨迹
                                    └─estimation─▶ EKF / UKF / IMM 非线性与机动状态估计
    恢复图 ──metrics──────▶ PSNR / SSIM / MS-SSIM

各模块职责：

* :mod:`~algobox.vision.filters`     —— 均值/高斯/中值/双边滤波、锐化
* :mod:`~algobox.vision.threshold`   —— Otsu、局部均值、Sauvola 阈值
* :mod:`~algobox.vision.morphology`  —— 腐蚀/膨胀/开闭、连通域标记、外接框
* :mod:`~algobox.vision.edges`       —— Sobel 梯度、Canny（含 Otsu 自动阈值）、LoG
* :mod:`~algobox.vision.corners`     —— Harris / Shi-Tomasi、X 角点校验、亚像素精化
* :mod:`~algobox.vision.geometry`    —— 基础/本质矩阵、三角化、PnP、立体矫正、手眼标定
* :mod:`~algobox.vision.minimal_solvers` —— 5 点法本质矩阵、P3P、EPnP、广义相机 gP3P、
  已知旋转轴 2 点 PnP、广义相机 6 点相对位姿（最小配置求解器）
* :mod:`~algobox.vision.sfm`         —— 光束法平差（BA）、多视图三角化、增量式 SfM
* :mod:`~algobox.vision.hough`       —— Hough 直线 / 圆检测
* :mod:`~algobox.vision.matching`    —— NCC 模板匹配、多尺度、峰值提取
* :mod:`~algobox.vision.detection`   —— IoU、NMS、Soft-NMS、AP/mAP
* :mod:`~algobox.vision.metrics`     —— MSE/MAE/PSNR/SSIM/MS-SSIM
* :mod:`~algobox.vision.tracking`    —— 匈牙利匹配、IoU 跟踪器
* :mod:`~algobox.vision.estimation`  —— EKF/UKF 非线性状态估计与 IMM 交互多模型
  （CTRV/CV/CT 运动 + 笛卡尔/极坐标观测）
"""

from __future__ import annotations

from .corners import (
    corner_peaks,
    filter_x_corners,
    harris_response,
    refine_subpixel,
    shi_tomasi_response,
)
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
from .estimation import (
    EKF,
    IMMFilter,
    UKF,
    ct_f,
    ct_jacobian,
    cv_f,
    cv_jacobian,
    make_imm_models,
    cartesian_h,
    cartesian_jacobian,
    ctrv_f,
    ctrv_jacobian,
    polar_h,
    polar_jacobian,
    ukf_weights,
)
from .filters import (
    bilateral_filter,
    box_filter,
    convolve2d,
    gaussian_blur,
    gaussian_kernel,
    median_filter,
    unsharp_mask,
)
from .geometry import (
    compose_pose,
    decompose_essential,
    disparity_to_depth,
    essential_from_fundamental,
    fundamental_8point,
    invert_pose,
    normalize_points,
    pnp_dlt,
    pnp_ransac,
    pnp_refine,
    project_to_so3,
    ransac_fundamental,
    recover_pose,
    rectify_stereo,
    reprojection_error,
    rodrigues,
    rot_to_rvec,
    sampson_distance,
    skew,
    solve_ax_xb,
    transform_points,
    triangulate_dlt,
)
from .hough import draw_line_segments, hough_circles, hough_line_segments, hough_lines
from .matching import find_peaks, match_template, match_template_multiscale, ncc_map
from .minimal_solvers import (
    bearings_from_pixels,
    epnp,
    essential_5point,
    gen_relpose_6pt,
    gp3p,
    gpnp_ransac,
    gpnp_refine,
    normalize_observations,
    p3p,
    pnp_known_axis,
    pnp_known_axis_ransac,
    pnp_known_axis_refine,
    ransac_essential_5point,
)
from .metrics import evaluate_restoration, mae, ms_ssim, mse, psnr, ssim
from .morphology import (
    bounding_boxes,
    closing,
    dilate,
    erode,
    label_connected_components,
    opening,
    region_area,
)
from .sfm import (
    align_similarity,
    bundle_adjust,
    incremental_sfm,
    triangulate_multiview,
)
from .threshold import (
    binary_threshold,
    local_mean_threshold,
    otsu_threshold,
    sauvola_threshold,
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
    # corners
    "harris_response",
    "shi_tomasi_response",
    "corner_peaks",
    "filter_x_corners",
    "refine_subpixel",
    # geometry
    "skew",
    "rodrigues",
    "rot_to_rvec",
    "project_to_so3",
    "transform_points",
    "invert_pose",
    "compose_pose",
    "normalize_points",
    "fundamental_8point",
    "sampson_distance",
    "ransac_fundamental",
    "essential_from_fundamental",
    "decompose_essential",
    "recover_pose",
    "triangulate_dlt",
    "reprojection_error",
    "rectify_stereo",
    "disparity_to_depth",
    "pnp_dlt",
    "pnp_refine",
    "pnp_ransac",
    "solve_ax_xb",
    # minimal solvers
    "normalize_observations",
    "bearings_from_pixels",
    "essential_5point",
    "ransac_essential_5point",
    "p3p",
    "gp3p",
    "gpnp_refine",
    "gpnp_ransac",
    "pnp_known_axis",
    "pnp_known_axis_refine",
    "pnp_known_axis_ransac",
    "gen_relpose_6pt",
    # sfm
    "bundle_adjust",
    "triangulate_multiview",
    "align_similarity",
    "incremental_sfm",
    "epnp",
    # hough
    "hough_lines",
    "hough_line_segments",
    "hough_circles",
    "draw_line_segments",
    # threshold
    "otsu_threshold",
    "binary_threshold",
    "local_mean_threshold",
    "sauvola_threshold",
    # matching
    "ncc_map",
    "match_template",
    "match_template_multiscale",
    "find_peaks",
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
    "ms_ssim",
    "evaluate_restoration",
    # tracking
    "linear_assignment",
    "IoUTracker",
    # estimation
    "EKF",
    "UKF",
    "IMMFilter",
    "make_imm_models",
    "cv_f",
    "cv_jacobian",
    "ct_f",
    "ct_jacobian",
    "ctrv_f",
    "ctrv_jacobian",
    "cartesian_h",
    "cartesian_jacobian",
    "polar_h",
    "polar_jacobian",
    "ukf_weights",
]
