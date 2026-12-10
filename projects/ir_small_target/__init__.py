"""红外小目标检测子项目。"""

from __future__ import annotations

from .detector import (
    adaptive_threshold,
    detect,
    evaluate_detection,
    global_threshold_baseline,
    gray_opening,
    local_contrast,
    synthesize_scene,
    white_tophat,
)

__all__ = [
    "detect",
    "adaptive_threshold",
    "global_threshold_baseline",
    "evaluate_detection",
    "synthesize_scene",
    "white_tophat",
    "gray_opening",
    "local_contrast",
]
