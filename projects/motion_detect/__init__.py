"""视频运动目标检测与跟踪子项目。"""

from __future__ import annotations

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
    "SORTTracker",
    "SortTrack",
    "make_occlusion_sequence",
    "evaluate_tracking",
    "format_tracking_table",
]
