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


# --------------------------------------------------------------------------- #
# Hough 圆检测
# --------------------------------------------------------------------------- #
def hough_circles(
    edges: np.ndarray,
    r_min: int = 5,
    r_max: int | None = None,
    r_step: int = 1,
    theta_step: float = 2.0,
    threshold_ratio: float = 0.5,
    nms_radius: int = 3,
    max_circles: int | None = None,
    gradient: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Hough 圆变换：把"找圆"变成"在 (x, y, r) 三维参数空间里找票数最高的点"。

    原理
    ----
    圆周上的点满足 ``(x−a)² + (y−b)² = r²``，即三维参数空间
    ``(a, b, r)`` 里的一张锥面。**同一个圆上的所有边缘点，锥面交于同一点**
    ``(a*, b*, r*)``——对该点投票最多，即为检测结果。

    实现上有两个关键取舍：

    1. **半径离散化**：``r`` 从 ``r_min`` 到 ``r_max`` 按 ``r_step`` 采样，
       累加器维度是 ``(H, W, len(radii))``。半径范围收得越窄，内存和耗时越省，
       所以工程上必须给 ``r_min`` / ``r_max`` 一个物理上合理的区间。
    2. **梯度方向约束**（传入 ``gradient`` 时启用）：圆心一定在边缘点的
       **梯度方向**上——亮圆的边缘梯度朝外，圆心在 ``−∇I`` 一侧；暗圆相反。
       于是每个点只需沿法线投两票（正负各一次），投票量从
       ``360/theta_step`` 降到 2，同时把"不相关边缘碰巧凑出圆"的虚警压下去。
       这是 OpenCV ``HOUGH_GRADIENT`` 的核心加速点。

    Args:
        edges: 二值边缘图。
        r_min: 最小半径（像素）。
        r_max: 最大半径；``None`` 时取图像短边的一半。
        r_step: 半径采样步长。
        theta_step: 无梯度模式下角度采样步长（度），越小越准越慢。
        threshold_ratio: 峰值阈值 = ``threshold_ratio × 最高票数``。
        nms_radius: 峰值抑制半径，``(a, b)`` 距离与 ``r`` 差都小于它时视为同一圆。
        max_circles: 最多返回几个圆。
        gradient: 可选 ``(gy, gx)`` 梯度场（``sobel_gradients`` 的前两项）。
            提供时走梯度约束投票，速度快一到两个数量级。

    Returns:
        ``[(cx, cy, r, votes), ...]``，按票数降序。
    """
    img = np.asarray(edges) > 0
    if img.ndim != 2:
        raise ValueError("edges 必须是 2D 二值图")
    h, w = img.shape

    if r_max is None:
        r_max = max(r_min + 1, min(h, w) // 2)
    radii = np.arange(int(r_min), int(r_max) + 1, max(int(r_step), 1))
    if radii.size == 0:
        return []

    ys, xs = np.nonzero(img)
    if xs.size == 0:
        return []

    # 累加器：每个半径一层
    acc = np.zeros((h, w, radii.size), dtype=np.float64)

    if gradient is not None:
        gy, gx = np.asarray(gradient[0], dtype=np.float64), np.asarray(gradient[1], dtype=np.float64)
        # 边缘点处的梯度方向（法线）
        phi = np.arctan2(gy[ys, xs], gx[ys, xs])
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        for ri, r in enumerate(radii):
            for sign in (1.0, -1.0):
                # 圆心候选：沿法线正/反方向走 r 个像素
                cx = np.rint(xs + sign * r * cos_p).astype(np.int64)
                cy = np.rint(ys + sign * r * sin_p).astype(np.int64)
                inside = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
                if not inside.any():
                    continue
                flat = cy[inside] * w + cx[inside]
                acc[:, :, ri] += np.bincount(flat, minlength=h * w).reshape(h, w)
    else:
        thetas = np.deg2rad(np.arange(0.0, 360.0, theta_step))
        cos_t, sin_t = np.cos(thetas), np.sin(thetas)
        for ri, r in enumerate(radii):
            for c, s in zip(cos_t, sin_t):
                cx = np.rint(xs - r * c).astype(np.int64)
                cy = np.rint(ys - r * s).astype(np.int64)
                inside = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
                if not inside.any():
                    continue
                flat = cy[inside] * w + cx[inside]
                acc[:, :, ri] += np.bincount(flat, minlength=h * w).reshape(h, w)

    # 峰值提取：按票数降序贪心抑制
    votes_flat = acc.ravel()
    peak = float(votes_flat.max())
    if peak <= 0:
        return []
    thresh = peak * float(threshold_ratio)

    order = np.argsort(votes_flat)[::-1]
    circles: list[tuple[int, int, int, int]] = []
    n_r = radii.size
    for idx in order:
        v = float(votes_flat[idx])
        if v < thresh:
            break
        yi, xi, ri = np.unravel_index(int(idx), acc.shape)
        # 与已保留的圆比较：中心够近且半径够近就抑制
        dup = False
        for (cx0, cy0, r0, _) in circles:
            if (
                abs(int(xi) - cx0) <= nms_radius
                and abs(int(yi) - cy0) <= nms_radius
                and abs(int(radii[ri]) - r0) <= nms_radius
            ):
                dup = True
                break
        if dup:
            continue
        circles.append((int(xi), int(yi), int(radii[ri]), int(v)))
        if max_circles is not None and len(circles) >= max_circles:
            break

    circles.sort(key=lambda c: -c[3])
    return circles
