"""相机标定子项目：张正友标定 + 5 参数 Brown–Conrady 畸变矫正（纯 NumPy）。

模块分工：

* :mod:`.calib` —— 单应矩阵（归一化 DLT）、内参线性解、外参分解、LM 精修、
  投影/去畸变（径向 k1,k2,k3 + 切向 p1,p2；牛顿法反解）；
* :mod:`.synthetic` —— 按同一畸变模型渲染合成棋盘格，给实验提供**真值**；
  角点检测与亚像素精化在 ``algobox.vision.corners``。
"""

from __future__ import annotations

from .calib import (
    CalibrationResult,
    calibrate,
    distort_points,
    extrinsics_from_homography,
    homography_dlt,
    project_points,
    reprojection_rms,
    rodrigues,
    rot_to_rvec,
    undistort_image,
    undistort_points,
    zhang_intrinsics,
)
from .synthetic import (
    checkerboard_object_points,
    label_checkerboard,
    make_dataset,
    render_checkerboard,
    sample_poses,
)

__all__ = [
    # calib
    "homography_dlt",
    "zhang_intrinsics",
    "extrinsics_from_homography",
    "rodrigues",
    "rot_to_rvec",
    "project_points",
    "reprojection_rms",
    "calibrate",
    "distort_points",
    "undistort_points",
    "undistort_image",
    "CalibrationResult",
    # synthetic
    "checkerboard_object_points",
    "sample_poses",
    "render_checkerboard",
    "make_dataset",
    "label_checkerboard",
]
