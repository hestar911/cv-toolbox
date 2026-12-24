"""视频运动目标检测与跟踪子项目。"""

from __future__ import annotations

from .appearance import AppearanceGallery, bhattacharyya, color_histogram, describe_boxes
from .appearance_scene import make_slowdown_clip
from .deepsort import DeepSortTracker, DeepSortTrack
from .imm_box import IMMBoxFilter, make_box_filter
from .kalman import KalmanBoxFilter
from .pipeline import (
    background_subtract,
    extract_boxes,
    frame_difference,
    running_average_background,
    summarize_tracks,
    temporal_median_background,
    track_sequence,
)
from .reid import (
    HybridReIDTrack,
    HybridReIDTracker,
    ReIDGallery,
    SpatialHistogramReID,
    cosine_distance,
    cosine_distance_matrix,
    fuse_costs,
)
from .sort_tracker import SORTTracker, SortTrack
from .synthetic import make_background, make_occlusion_sequence, make_sequence
from .track_metrics import evaluate_tracking, format_tracking_table

__all__ = [
    "temporal_median_background",
    "running_average_background",
    "background_subtract",
    "frame_difference",
    "extract_boxes",
    "track_sequence",
    "summarize_tracks",
    "make_sequence",
    "make_background",
    # 卡尔曼 + SORT
    "KalmanBoxFilter",
    "IMMBoxFilter",
    "make_box_filter",
    "SORTTracker",
    "SortTrack",
    # 外观特征 + DeepSORT 级联
    "AppearanceGallery",
    "bhattacharyya",
    "color_histogram",
    "describe_boxes",
    "DeepSortTracker",
    "DeepSortTrack",
    "make_slowdown_clip",
    # 128 维 ReID + λ 加权混合代价
    "SpatialHistogramReID",
    "ReIDGallery",
    "cosine_distance",
    "cosine_distance_matrix",
    "fuse_costs",
    "HybridReIDTrack",
    "HybridReIDTracker",
    "make_occlusion_sequence",
    "evaluate_tracking",
    "format_tracking_table",
]
