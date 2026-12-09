"""Hough 直线变换（纯 NumPy 实现）。

原理
----
图像空间里一条直线可以写成：

.. math:: \\rho = x\\cos\\theta + y\\sin\\theta

其中 ``ρ`` 是原点到直线的垂距，``θ`` 是垂线与 x 轴的夹角。
**同一条直线上的所有点，在 (ρ, θ) 参数空间里会交于同一点**——
于是"找直线"就变成了"在参数空间里找票数最高的点"。

流程：

1. 对边缘图里每个边缘点，遍历所有 ``θ``，算出对应 ``ρ`` 并投票；
2. 统计累加器，峰值位置 ``(θ*, ρ*)`` 就是一条检测到的直线；
3. 峰值附近的点会被抑制（非极大值抑制），避免一条线被重复报告。

这是经典的"点—线对偶"，也是车道线检测、文档纠偏、表计读数等任务的
基础算子。
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def hough_lines(
    edges: np.ndarray,
    theta_step: float = 1.0,
    threshold_ratio: float = 0.3,
    nms_radius: int = 5,
) -> list[tuple[float, float, int]]:
    """标准 Hough 直线检测。

    Args:
        edges: 二值边缘图（``canny`` 的输出可直接传入）。
        theta_step: 角度采样步长（度），越小精度越高、累加器越大。
        threshold_ratio: 峰值阈值 = ``threshold_ratio × 最高票数``。
        nms_radius: 峰值抑制半径（参数空间像素），防止同一线重复。

    Returns:
        列表，每项为 ``(theta_deg, rho, votes)``，按票数从高到低排序。
    """
    img = np.asarray(edges) > 0
    if img.ndim != 2:
        raise ValueError("edges 必须是 2D 二值图")

    h, w = img.shape
    # 提取所有边缘点坐标（y 为行、x 为列）
    ys, xs = np.nonzero(img)
    if xs.size == 0:
        return []

    thetas = np.deg2rad(np.arange(0.0, 180.0, theta_step))
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    # ρ 的可能范围：原点到图像对角线的距离
    diag = int(np.ceil(np.hypot(h, w)))
    rho_min, rho_max = -diag, diag
    n_rho = rho_max - rho_min + 1

    # 每个边缘点 × 每个角度 → ρ 值矩阵 (N, T)
    rho_values = np.outer(xs, cos_t) + np.outer(ys, sin_t)
    # 量化到最近的 ρ 整格，并平移到非负下标
    rho_idx = np.rint(rho_values).astype(np.int64) + (-rho_min)

    # 累加器：行是 θ，列是 ρ
    accum = np.zeros((len(thetas), n_rho), dtype=np.int64)
    for t in range(len(thetas)):
        # bincount 一次性统计该角度下所有 ρ 的落点，比逐点循环快得多
        accum[t] = np.bincount(rho_idx[:, t], minlength=n_rho)

    # 找峰值：3x3 意义上的局部最大（半径可调），且票数过阈值
    padded = np.pad(accum, nms_radius, mode="constant", constant_values=-1)
    windows = sliding_window_view(padded, (2 * nms_radius + 1, 2 * nms_radius + 1))
    local_max = windows.max(axis=(-2, -1))

    max_votes = int(accum.max())
    if max_votes == 0:
        return []
    vote_threshold = max(2, int(threshold_ratio * max_votes))

    # 同时是局部最大、票数够高、且未被邻域压制的点，作为直线候选
    peak_mask = (accum == local_max) & (accum >= vote_threshold)
    t_idx, r_idx = np.nonzero(peak_mask)

    lines: list[tuple[float, float, int]] = []
    for t, r in zip(t_idx, r_idx):
        theta_deg = float(np.rad2deg(thetas[t]))
        rho = float(r + rho_min)
        lines.append((theta_deg, rho, int(accum[t, r])))

    # 票数降序，票数相同则按 θ 稳定排序
    lines.sort(key=lambda x: (-x[2], x[0]))
    return lines


def hough_line_segments(
    edges: np.ndarray,
    theta_step: float = 1.0,
    threshold_ratio: float = 0.3,
    nms_radius: int = 5,
) -> list[tuple[int, int, int, int]]:
    """把 Hough 检测到的直线转成图内的**线段端点**，便于绘制或后续裁剪。

    做法：直线 ``ρ = x cosθ + y sinθ`` 与图像矩形边界求交，
    取交点里落在图内的两个，即为线段两端。

    Returns:
        列表，每项为 ``(x1, y1, x2, y2)``。
    """
    img = np.asarray(edges) > 0
    h, w = img.shape
    segments: list[tuple[int, int, int, int]] = []

    for theta_deg, rho, _ in hough_lines(edges, theta_step, threshold_ratio, nms_radius):
        theta = np.deg2rad(theta_deg)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        # 直线参数方程的一个方向向量为 (-sinθ, cosθ)
        # 用参数 t 表示点：(x0 - t sinθ, y0 + t cosθ)，其中 (x0,y0) = ρ(cosθ, sinθ)
        x0, y0 = rho * cos_t, rho * sin_t
        dx, dy = -sin_t, cos_t

        # 与四条边界 x=0, x=w-1, y=0, y=h-1 求交，收集落在图内的交点
        points: list[tuple[float, float]] = []
        if abs(dx) > 1e-9:
            for xb in (0.0, w - 1.0):
                t = (xb - x0) / dx
                y = y0 + t * dy
                if 0 <= y <= h - 1:
                    points.append((xb, y))
        if abs(dy) > 1e-9:
            for yb in (0.0, h - 1.0):
                t = (yb - y0) / dy
                x = x0 + t * dx
                if 0 <= x <= w - 1:
                    points.append((x, yb))

        if len(points) >= 2:
            # 取相距最远的一对交点，保证线段覆盖整条可见部分
            best = None
            best_d = -1.0
            for i in range(len(points)):
                for j in range(i + 1, len(points)):
                    d = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
                    if d > best_d:
                        best_d, best = d, (points[i], points[j])
            if best is not None:
                (x1, y1), (x2, y2) = best
                segments.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
    return segments


def draw_line_segments(
    image: np.ndarray, segments: list[tuple[int, int, int, int]], value: float = 255.0
) -> np.ndarray:
    """在图像副本上画线段（Bresenham 逐点描边），返回新的 float 图像。

    仅用于可视化；真实的渲染管线请交给 matplotlib / OpenCV。
    """
    out = np.array(image, dtype=np.float64, copy=True)
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in segments:
        # Bresenham：从两端点沿主轴逐步推进，副轴按误差累积进位
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        x, y = x1, y1
        while True:
            if 0 <= y < h and 0 <= x < w:
                out[y, x] = value
            if x == x2 and y == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
    return out
