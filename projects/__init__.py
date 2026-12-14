"""示例项目集合。

每个子目录都是一个**独立可运行**的小项目，共用 :mod:`algobox` 里的底层算子，
但不再依赖其它第三方库（也不用 OpenCV）——目的是把面试常问的完整流水线
从输入到指标走通一遍。每个项目都带真值、带指标断言，不是"跑通就行"。

* :mod:`~projects.ir_small_target`  —— 红外小目标检测（顶帽 + 局部对比度 + 自适应阈值）
* :mod:`~projects.doc_scan`         —— 文档扫描件透视矫正（边缘 + 四点定位 + 单应变换）
* :mod:`~projects.motion_detect`    —— 运动目标检测与跟踪（背景建模 + 差分 + IoU/SORT/DeepSORT）
* :mod:`~projects.camera_calib`     —— 相机标定（角点 + 张正友 + 畸变矫正）
* :mod:`~projects.pose_estimate`    —— 多视图几何与位姿估计（对极约束 / PnP / 立体测距 / 手眼）
* :mod:`~projects.minimal_solver`   —— 最小配置求解器（5 点法本质矩阵 / P3P）

详见 ``projects/README.md``。
"""

from __future__ import annotations

__all__ = [
    "ir_small_target",
    "doc_scan",
    "motion_detect",
    "camera_calib",
    "pose_estimate",
    "minimal_solver",
]
