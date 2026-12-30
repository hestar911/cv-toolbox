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
    white_tophat_multiscale,
    white_tophat,
)
from .patch_contrast import (
    detect_contrast,
    lcm_map,
    mpcm_map,
    rlcm_map,
    scr_gain,
)

__all__ = [
    "detect",
    "adaptive_threshold",
    "global_threshold_baseline",
    "evaluate_detection",
    "synthesize_scene",
    "white_tophat",
    "white_tophat_multiscale",
    "gray_opening",
    "local_contrast",
    "lcm_map",
    "mpcm_map",
    "rlcm_map",
    "detect_contrast",
    "scr_gain",
]
