"""文档扫描件透视矫正（Document Scan / 透视变换）。

手机拍文档的典型问题：纸面与镜头不平行，拍出来是个**梯形**，文字行不水平，
OCR 前必须先把它"掰正"。这一步在扫描类 App（扫描全能王、iOS 备忘录扫描）里
就是核心环节，也是传统 CV 几何变换的经典考题。

完整链条：

.. code-block:: text

    照片 ──梯度/边缘──▶ 纸面轮廓 ──四点定位──▶ 角点(乱序)
                                │
                                ├──order_quad: 统一成 TL/TR/BR/BL 顺序
                                │
                                └──homography: 解 8 元线性方程组 → 3×3 矩阵 H
                                        │
                                        └──warp_perspective: 反向映射 + 双线性插值 ──▶ 正视图

两个关键点：

1. **单应变换（homography）**：平面到平面的投影变换，8 个自由度，正好需要 4 组
   对应点（每组点提供 2 个方程）。它比仿射多出的那 2 个自由度，正是"近大远小"
   的透视效果——仿射变换掰不正梯形，必须用单应。
2. **反向映射**：遍历**目标图**的每个像素，用 ``H⁻¹`` 反算它在原图的位置再采样。
   如果正向映射（遍历原图往目标投），会出现空洞和重叠；反向映射天然保证目标图
   每个像素都被填一次，这是工业实现的标准做法。
"""

from __future__ import annotations

import numpy as np

from algobox.vision.edges import sobel_gradients
from algobox.vision.morphology import (
    bounding_boxes,
    dilate,
    label_connected_components,
    region_area,
)


# --------------------------------------------------------------------------- #
# 基础几何工具
# --------------------------------------------------------------------------- #
def order_quad(points: np.ndarray) -> np.ndarray:
    """把 4 个角点整理成 ``[左上, 右上, 右下, 左下]`` 的固定顺序。

    用两个对角方向的投影排序，无需计算角度（对旋转/透视都稳定）：

    * ``x + y`` 最小 → 左上；最大 → 右下（这两个角在"主对角线"两端）
    * ``x − y`` 最大 → 右上；最小 → 左下（这两个角在"副对角线"两端）

    Args:
        points: ``(4, 2)`` 的角点坐标，顺序任意。

    Returns:
        ``(4, 2)`` 数组，顺序为 TL, TR, BR, BL。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    s = pts[:, 0] + pts[:, 1]  # 主对角线方向：x+y 越小越靠左上
    d = pts[:, 0] - pts[:, 1]  # 副对角线方向：x−y 越大越靠右上
    return np.array(
        [pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]],
        dtype=np.float64,
    )


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """由对应点解单应矩阵 ``H``，使 ``dst ≈ H · src``（齐次坐标下）。

    每个对应点 ``(x, y) → (u, v)`` 贡献两个线性方程::

        [x, y, 1, 0, 0, 0, -u·x, -u·y] · h = u
        [0, 0, 0, x, y, 1, -v·x, -v·y] · h = v

    其中 ``h = [h11, h12, h13, h21, h22, h23, h31, h32]``（令 ``h33 = 1``）。
    4 组点给出 8×8 方程组；多于 4 组时用最小二乘，可抑制角点定位误差。

    Args:
        src: ``(N, 2)`` 源点，``N ≥ 4``。
        dst: ``(N, 2)`` 目标点。

    Returns:
        ``(3, 3)`` 单应矩阵。
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("至少需要 4 组一一对应的点")

    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.asarray(rows, dtype=np.float64)
    b = np.asarray(dst, dtype=np.float64).reshape(-1)  # 按点展开成 u, v, u, v...
    # 最小二乘解（4 组点时即恰定方程，解唯一）
    h, *_ = np.linalg.lstsq(a, b, rcond=None)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def _bilinear_sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray, fill: float) -> np.ndarray:
    """在浮点坐标 ``(xs, ys)`` 处做双线性插值采样，越界位置填 ``fill``。"""
    h, w = image.shape[:2]
    valid = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)

    # 先把坐标夹到合法范围，避免索引越界；越界像素最终会被 mask 覆盖
    xc = np.clip(xs, 0, w - 1)
    yc = np.clip(ys, 0, h - 1)
    x0 = np.floor(xc).astype(np.int64)
    y0 = np.floor(yc).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = xc - x0
    wy = yc - y0

    if image.ndim == 2:
        plane = image.astype(np.float64)
        top = plane[y0, x0] * (1 - wx) + plane[y0, x1] * wx
        bottom = plane[y1, x0] * (1 - wx) + plane[y1, x1] * wx
        out = top * (1 - wy) + bottom * wy
    else:
        out = np.empty(xs.shape + (image.shape[2],), dtype=np.float64)
        for c in range(image.shape[2]):
            plane = image[..., c].astype(np.float64)
            top = plane[y0, x0] * (1 - wx) + plane[y0, x1] * wx
            bottom = plane[y1, x0] * (1 - wx) + plane[y1, x1] * wx
            out[..., c] = top * (1 - wy) + bottom * wy

    return np.where(valid[..., None] if image.ndim == 3 else valid, out, fill)


def warp_perspective(
    image: np.ndarray,
    h_matrix: np.ndarray,
    out_size: tuple[int, int],
    fill: float = 0.0,
) -> np.ndarray:
    """按单应矩阵对图像做透视变换（反向映射 + 双线性插值）。

    Args:
        image: 输入图像（灰度或 HWC 彩色）。
        h_matrix: ``src → dst`` 的 3×3 单应矩阵。
        out_size: 输出尺寸 ``(h, w)``。
        fill: 反向映射落在原图之外时的填充值。

    Returns:
        变换后的图像。
    """
    out_h, out_w = out_size
    inv = np.linalg.inv(np.asarray(h_matrix, dtype=np.float64))

    # 目标图网格 → 齐次坐标 → 反投影回原图
    vv, uu = np.mgrid[0:out_h, 0:out_w]
    ones = np.ones_like(uu, dtype=np.float64)
    grid = np.stack([uu.ravel(), vv.ravel(), ones.ravel()], axis=0)
    mapped = inv @ grid
    # 齐次坐标归一化（除以第三维），得到原图浮点坐标
    xs = (mapped[0] / mapped[2]).reshape(out_h, out_w)
    ys = (mapped[1] / mapped[2]).reshape(out_h, out_w)

    return _bilinear_sample(np.asarray(image), xs, ys, fill)


# --------------------------------------------------------------------------- #
# 文档定位
# --------------------------------------------------------------------------- #
def find_document_corners(image: np.ndarray, percentile: float = 97.0,
                          refine: bool = True) -> np.ndarray | None:
    """在照片中定位纸面的四个角点。

    步骤：

    1. Sobel 梯度取幅值，按高分位数阈值留下强边缘（纸边与文字的轮廓）；
    2. 膨胀一步把断裂的边缘连成闭合轮廓（文字笔画太细，靠这步更容易与纸边连通）；
    3. 取**面积最大的连通域**——假设文档是画面里最大的那块结构；
    4. 在该连通域的像素集合上用 ``x+y`` / ``x−y`` 极值取四个**粗角点**；
    5. 可选精修：对四条边分别做总体最小二乘直线拟合，再用相邻边求交得到
       亚像素角点。极值法受边缘粗细影响，一般有 2~4 像素偏差；拟合求交能把它
       压到 1 像素以内，矫正后的 PSNR 差别很明显。

    Args:
        image: 输入照片（灰度或彩色）。
        percentile: 边缘阈值分位数，越高边缘越稀疏。
        refine: 是否做直线拟合精修。

    Returns:
        ``(4, 2)`` 已排好序的角点，或 ``None``（未找到合适轮廓）。
    """
    img = np.asarray(image, dtype=np.float64)
    _, _, magnitude, _ = sobel_gradients(img)

    thresh = float(np.percentile(magnitude, percentile))
    edges = magnitude > max(thresh, 1e-6)
    if not edges.any():
        return None

    # 膨胀连接断裂边缘；文字与纸边相连后更容易形成单一轮廓
    edges = dilate(edges, size=3)

    labels, count = label_connected_components(edges, connectivity=8)
    if count == 0:
        return None

    areas = [region_area(labels, i) for i in range(1, count + 1)]
    largest = int(np.argmax(areas)) + 1
    ys, xs = np.where(labels == largest)
    if xs.size < 20:  # 轮廓太小，不可信
        return None

    points = np.stack([xs, ys], axis=1).astype(np.float64)
    s = points[:, 0] + points[:, 1]
    d = points[:, 0] - points[:, 1]
    coarse = np.array(
        [
            points[np.argmin(s)],
            points[np.argmax(d)],
            points[np.argmax(s)],
            points[np.argmin(d)],
        ],
        dtype=np.float64,
    )
    coarse = order_quad(coarse)
    if not refine:
        return coarse

    refined = _refine_corners_by_lines(points, coarse)
    return refined if refined is not None else coarse


def _fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """总体最小二乘拟合直线，返回 ``(质心, 单位方向向量)``。

    用 SVD：点集去中心化后，第一右奇异向量就是主方向。
    比 ``y = kx + b`` 的最小二乘更稳——垂直线也不会数值爆炸。
    """
    center = pts.mean(axis=0)
    # SVD 的第一主方向即点云延伸方向
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    direction = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
    return center, direction


def _intersect_lines(line1: tuple[np.ndarray, np.ndarray],
                     line2: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    """求两条直线的交点（参数式联立），平行时返回 ``None``。"""
    c1, d1 = line1
    c2, d2 = line2
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    if abs(np.linalg.det(a)) < 1e-9:  # 两直线平行
        return None
    t = np.linalg.solve(a, c2 - c1)
    return c1 + t[0] * d1


def _refine_corners_by_lines(points: np.ndarray, coarse: np.ndarray,
                             tol: float = 5.0) -> np.ndarray | None:
    """用四条边分别拟合直线、再求相邻边交点，得到亚像素角点。

    Args:
        points: 文档轮廓上的全部像素点 ``(M, 2)``。
        coarse: 极值法得到的粗角点 ``(4, 2)``（TL/TR/BR/BL）。
        tol: 判定"属于某条边"的距离容差（像素）。

    Returns:
        ``(4, 2)`` 精修角点；拟合失败时返回 ``None``。
    """
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(4):
        a = coarse[i]
        b = coarse[(i + 1) % 4]

        ab = b - a
        denom = float(ab @ ab)
        if denom < 1e-9:
            return None
        # 参数 t 把点投影到线段上，0~1 之外的点（属于相邻边）排除
        t = ((points - a) @ ab) / denom
        proj = a[None, :] + t[:, None] * ab[None, :]
        dist = np.linalg.norm(points - proj, axis=1)
        mask = (dist < tol) & (t > 0.15) & (t < 0.85)
        if mask.sum() < 10:  # 边上的点太少，拟合不可靠
            return None
        lines.append(_fit_line(points[mask]))

    corners = []
    for i in range(4):
        # 第 i 个角点 = 第 i-1 条边与第 i 条边的交点
        p = _intersect_lines(lines[(i - 1) % 4], lines[i])
        if p is None:
            return None
        corners.append(p)
    return order_quad(np.asarray(corners, dtype=np.float64))


def estimate_document_size(quad: np.ndarray) -> tuple[int, int]:
    """由四边形估计矫正后的输出尺寸 ``(h, w)``：取两条对边的较长者。"""
    tl, tr, br, bl = order_quad(quad)
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    return int(round(height)), int(round(width))


def rectify_document(
    image: np.ndarray,
    out_size: tuple[int, int] | None = None,
    percentile: float = 97.0,
    refine: bool = True,
    fill: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """文档矫正一站式接口：定位角点 → 估计尺寸 → 单应变换。

    Args:
        image: 输入照片。
        out_size: 输出尺寸 ``(h, w)``；``None`` 时按四边形边长自动估计。
        percentile: 传给 :func:`find_document_corners` 的边缘分位数。
        refine: 是否对角点做直线拟合精修。
        fill: 变换后越界区域的填充值。

    Returns:
        ``(rectified, corners)``；未定位到文档时返回 ``(原图, None)``。
    """
    corners = find_document_corners(image, percentile=percentile, refine=refine)
    if corners is None:
        return np.asarray(image), None

    if out_size is None:
        out_size = estimate_document_size(corners)

    h_img, w_img = out_size
    dst = np.array([[0, 0], [w_img - 1, 0], [w_img - 1, h_img - 1], [0, h_img - 1]], dtype=np.float64)
    h_matrix = homography(corners, dst)
    return warp_perspective(np.asarray(image), h_matrix, out_size, fill=fill), corners
