"""项目五：多视图几何与位姿估计。

* :mod:`~projects.pose_estimate.scene` —— 带真值的合成场景（两视图 / 深度层 / 手眼问题）
* :mod:`~projects.pose_estimate.demo`  —— 六节演示，每节都有真值指标与对照方法

运行演示：``python projects/pose_estimate/demo.py``
"""

from __future__ import annotations

from .scene import (
    add_outliers,
    camera_matrix,
    direction_angle_deg,
    make_depth_layers,
    make_handeye_problem,
    make_two_view,
    pose_error,
    project,
    projection_matrix,
    rotation_angle_deg,
    scene_points,
)

__all__ = [
    "camera_matrix",
    "scene_points",
    "project",
    "projection_matrix",
    "make_two_view",
    "add_outliers",
    "pose_error",
    "rotation_angle_deg",
    "direction_angle_deg",
    "make_handeye_problem",
    "make_depth_layers",
]
