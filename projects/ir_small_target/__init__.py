"""红外小目标检测子项目。"""

from __future__ import annotations

from .detector import (
    detect,
    evaluate_detection,
    gray_opening,
    local_contrast,
    synthesize_scene,
    white_tophat,
)

__all__ = [
    "detect",
    "evaluate_detection",
    "synthesize_scene",
    "white_tophat",
    "gray_opening",
    "local_contrast",
]
