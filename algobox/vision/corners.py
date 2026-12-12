"""角点检测与亚像素精化（纯 NumPy 实现）：Harris、Shi-Tomasi、cornerSubPix。

为什么角点是"最值钱"的特征
--------------------------
标定、位姿估计、图像拼接都要"同名点"——同一个物理点在多张图里的像素坐标。
候选特征有三种：**边缘**（沿边缘方向滑动不变，有孔径问题，位置只能定到一个方向）、
**平坦区**（往哪滑都不变，根本没定位能力）、**角点**（往任何方向滑都剧烈变化，
位置唯一确定）。所以角点是可重复性最高的定位基元，也是棋盘格标定选它做靶标的原因。

两个经典判据
------------
把图像窗口平移 ``(u, v)`` 后的灰度变化做一阶展开：

.. math::

    E(u,v) \\approx \\begin{bmatrix} u & v \\end{bmatrix}
    M \\begin{bmatrix} u \\\\ v \\end{bmatrix}, \\qquad
    M = \\sum_{w} \\begin{bmatrix} I_x^2 & I_x I_y \\\\ I_x I_y & I_y^2 \\end{bmatrix}

``M`` 的两个特征值 ``λ1, λ2`` 描述"往各方向滑有多陡"：

* **Harris**：用 ``det(M) − k·trace(M)² = λ1λ2 − k(λ1+λ2)²`` 打分。
  一个标量就够，但引入经验常数 ``k``（0.04~0.06），且对小特征值不敏感。
* **Shi-Tomasi**：直接用 ``min(λ1, λ2)`` 打分。少一个超参，角点更稳，
  也是 OpenCV ``goodFeaturesToTrack`` 的默认判据。本仓库两个都实现，可以对比。

亚像素精化
----------
像素级角点的量化误差就有 ±0.5 px，而标定要的是 0.05 px 量级。这里实现
``cornerSubPix`` 的**梯度正交**解法：真正的角点 ``p`` 满足"窗口内每个像素的
梯度都垂直于它到 ``p`` 的连线"（沿边缘走灰度不变），于是最小化

.. math::

    \\sum_{q \\in W} \\big[ \\nabla I(q)^{\\top}(p - q) \\big]^2

对 ``p`` 求导置零，得到一个 2×2 线性方程组：

.. math::

    \\Big(\\sum_q g_q g_q^{\\top}\\Big) p = \\sum_q g_q g_q^{\\top} q,
    \\qquad g_q = \\nabla I(q)

迭代地"以当前估计为中心取窗口 → 解方程 → 移动窗口"，通常 3~5 次收敛到 0.01 px。
注意它**不是**对灰度做二次曲面拟合——角点处灰度是鞍点，二次拟合会退化。
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .edges import SOBEL_X, SOBEL_Y, _to_gray
from .filters import convolve2d

__all__ = [
    "harris_response",
    "shi_tomasi_response",
    "corner_peaks",
    "filter_x_corners",
    "refine_subpixel",
]


# --------------------------------------------------------------------------- #
# 内部工具：积分图求窗口和
# --------------------------------------------------------------------------- #
def _box_sum(image: np.ndarray, radius: int) -> np.ndarray:
    """用积分图求每个像素 ``(2r+1)×(2r+1)`` 窗口内之和（边界反射填充）。

    结构张量的三个分量（``Ix²``、``Iy²``、``IxIy``）都要做同样的窗口求和，
    走积分图能把每次求和压到 O(1)，整幅图 O(HW)。

    四个角缺一不可，只减左上角会把矩形算成 L 形——这个坑在 ``threshold.py``
    里已经踩过一次，两处代码用的是同一个公式。
    """
    r = int(radius)
    if r < 0:
        raise ValueError("radius 不能为负")
    img = np.asarray(image, dtype=np.float64)
    if r == 0:
        return img.copy()
    padded = np.pad(img, r, mode="reflect")
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    h, w = img.shape
    y0 = np.arange(h)
    x0 = np.arange(w)
    y1 = y0 + 2 * r + 1
    x1 = x0 + 2 * r + 1
    return (
        integral[np.ix_(y1, x1)]
        - integral[np.ix_(y0, x1)]
        - integral[np.ix_(y1, x0)]
        + integral[np.ix_(y0, x0)]
    )


def _structure_tensor(image: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """结构张量 ``M`` 的三个分量（窗口求和后的 ``Ix²``、``IxIy``、``Iy²``）。"""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size 必须是 ≥3 的奇数")
    gray = _to_gray(image)
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    r = block_size // 2
    return _box_sum(gx * gx, r), _box_sum(gx * gy, r), _box_sum(gy * gy, r)


# --------------------------------------------------------------------------- #
# 1. 角点响应函数
# --------------------------------------------------------------------------- #
def harris_response(image: np.ndarray, block_size: int = 5, k: float = 0.04) -> np.ndarray:
    """Harris 角点响应 ``det(M) − k·trace(M)²``。

    Args:
        image: 灰度或 RGB 图。
        block_size: 窗口边长（奇数），决定"多大的角"才算角点。
        k: 经验常数，0.04~0.06。取大一点抑制边缘响应，取小响应更灵敏。

    Returns:
        与图像同尺寸的响应图，角点处为大正值，边缘处接近 0 或小负值。
    """
    a, c, b = _structure_tensor(image, block_size)  # a=Ix², c=IxIy, b=Iy²
    det = a * b - c * c
    trace = a + b
    return det - k * trace * trace


def shi_tomasi_response(image: np.ndarray, block_size: int = 5) -> np.ndarray:
    """Shi-Tomasi 角点响应 ``min(λ1, λ2)``。

    ``M`` 是对称半正定矩阵，特征值可以直接用闭式解：

    .. math::

        \\lambda_{1,2} = \\frac{(a+b) \\pm \\sqrt{(a-b)^2 + 4c^2}}{2}

    取较小者即"最平的那个方向有多陡"，比 Harris 少一个 ``k``，实测对棋盘格
    这类对称角点更稳定（同行并列时 Harris 会把两者拉开，选点顺序更抖）。
    """
    a, c, b = _structure_tensor(image, block_size)
    mid = 0.5 * (a + b)
    rad = np.sqrt(np.maximum(0.25 * (a - b) ** 2 + c * c, 0.0))
    return mid - rad


# --------------------------------------------------------------------------- #
# 2. 峰值提取：局部极大 + 排序 + 最小间距抑制
# --------------------------------------------------------------------------- #
def corner_peaks(
    response: np.ndarray,
    threshold_rel: float = 0.05,
    min_distance: int = 3,
    max_corners: int | None = None,
) -> np.ndarray:
    """从响应图里挑角点，返回按强度降序的 ``(x, y)`` 坐标。

    三步：

    1. **阈值**：低于 ``threshold_rel × max(response)`` 的直接丢（相对阈值对
       不同曝光、不同尺度的图都成立，比绝对阈值稳）；
    2. **局部极大**：``(2k+1)²`` 邻域内必须严格是最大，避免一条边缘上出一串点；
    3. **最小间距抑制**：按响应从大到小贪心接受，已接受点周围 ``min_distance``
       范围内的一律丢弃（棋盘格相邻角点距离大，不会被误抑制）。

    Args:
        response: 响应图（Harris 或 Shi-Tomasi）。
        threshold_rel: 相对阈值，相对 ``response.max()``。
        min_distance: 抑制半径（像素）。
        max_corners: 最多返回多少个，``None`` 表示不限。

    Returns:
        ``(N, 2)`` 的 ``float64`` 数组，每行为 ``(x, y)``。
    """
    resp = np.asarray(response, dtype=np.float64)
    if resp.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    peak = float(resp.max())
    if peak <= 0:
        return np.zeros((0, 2), dtype=np.float64)

    d = max(1, int(min_distance))
    # 邻域极大：padding 用 −inf，保证边界点也能参与比较
    padded = np.pad(resp, d, constant_values=-np.inf)
    win = sliding_window_view(padded, (2 * d + 1, 2 * d + 1))
    local_max = resp >= win.max(axis=(2, 3))

    mask = local_max & (resp > threshold_rel * peak)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float64)

    order = np.argsort(resp[ys, xs])[::-1]
    ys, xs = ys[order], xs[order]

    limit = ys.size if max_corners is None else min(int(max_corners), ys.size)
    taken = np.zeros(resp.shape, dtype=bool)
    keep: list[tuple[int, int]] = []
    for y, x in zip(ys, xs):
        if taken[y, x]:
            continue
        keep.append((x, y))
        if len(keep) >= limit:
            break
        # 以该点为中心、边长 2d+1 的方形区域标记为已占用
        y0, y1 = max(0, y - d), min(resp.shape[0], y + d + 1)
        x0, x1 = max(0, x - d), min(resp.shape[1], x + d + 1)
        taken[y0:y1, x0:x1] = True

    return np.asarray(keep, dtype=np.float64)


# --------------------------------------------------------------------------- #
# 3. X 角点校验：用四象限黑白极性排除外边界交点
# --------------------------------------------------------------------------- #
def _sample_bilinear(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """单通道图的双线性采样，越界返回 0。"""
    gray = np.asarray(image, dtype=np.float64)
    h, w = gray.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0

    def at(yy, xx):
        valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        return np.where(valid, gray[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0.0)

    top = at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx
    bottom = at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx
    return top * (1 - fy) + bottom * fy


def filter_x_corners(
    image: np.ndarray,
    points: np.ndarray,
    radius: int = 4,
    contrast: float = 0.1,
    max_diagonal_ratio: float = 0.6,
) -> np.ndarray:
    """按"四象限极性"筛出真正的棋盘格 X 角点。

    为什么光靠响应强度不够：棋盘格**外边界**上有一圈交点，其中"T 型交点"
    （三格同色、一格异色）的 Shi-Tomasi 响应和真正的 X 角点几乎一样大，
    按强度取前 N 个会把它们混进来——一混进来网格就排不满，标号必然失败。

    结构性区别只有一个：**极性**。X 角点周围四个象限是"棋盘"式交错，
    即两条对角线上同色、相邻象限异色；T 型交点是"三同一异"，总有一条对角线
    同色、另一条也接近同色。所以取四个象限中心的灰度 ``m_ne, m_nw, m_sw, m_se``：

    * 相邻差 ``d = |m_ne − m_nw|`` 应当**大**（相邻异色）；
    * 两条对角差 ``|m_ne − m_sw|``、``|m_nw − m_se|`` 应当**小**（对角同色）。

    判据 ``d > contrast`` 且 ``对角差之和 < max_diagonal_ratio · d``。
    这个校验对旋转、透视、缩放都不敏感，因为只比较局部四块区域的相对灰度。

    Args:
        image: 灰度或 RGB 图。
        points: ``(N, 2)`` 的 ``(x, y)``。
        radius: 象限采样点相对角点的偏移（像素），需小于半格宽度。
        contrast: 相邻象限的最小灰度差，单位是图像动态范围的占比。
        max_diagonal_ratio: 对角差之和与相邻差的最大比值。

    Returns:
        ``(N,)`` 的 ``bool`` 掩码，``True`` 表示是 X 角点。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.size == 0:
        return np.zeros(0, dtype=bool)
    gray = _to_gray(image)
    span = float(np.percentile(gray, 99.5) - np.percentile(gray, 0.5))
    if span <= 1e-12:
        return np.zeros(pts.shape[0], dtype=bool)
    gray = gray / span  # 归一到同一量级，contrast 才有可比性

    r = float(radius)
    x, y = pts[:, 0], pts[:, 1]
    m_ne = _sample_bilinear(gray, x + r, y - r)
    m_nw = _sample_bilinear(gray, x - r, y - r)
    m_sw = _sample_bilinear(gray, x - r, y + r)
    m_se = _sample_bilinear(gray, x + r, y + r)

    adjacent = np.abs(m_ne - m_nw) + np.abs(m_nw - m_sw) + np.abs(m_sw - m_se) + np.abs(m_se - m_ne)
    diagonal = np.abs(m_ne - m_sw) + np.abs(m_nw - m_se)
    adjacent = adjacent / 2.0  # 四条相邻边的平均差，抵消单边噪声
    return (adjacent > contrast) & (diagonal < max_diagonal_ratio * adjacent)


# --------------------------------------------------------------------------- #
# 4. 亚像素精化：梯度正交迭代
# --------------------------------------------------------------------------- #
def refine_subpixel(
    image: np.ndarray,
    points: np.ndarray,
    window_radius: int = 3,
    max_iter: int = 20,
    eps: float = 1e-3,
) -> np.ndarray:
    """把像素级角点精化到亚像素（``cornerSubPix`` 的向量化实现）。

    每次迭代对每个点解一个 2×2 线性方程组（见模块文档的推导），全部点
    一次性用 ``einsum`` 批量算完，Python 层只有一层迭代循环。

    Args:
        image: 灰度或 RGB 图。
        points: ``(N, 2)`` 的 ``(x, y)`` 坐标，可为浮点。
        window_radius: 采样窗口半径，窗口边长 ``2r+1``。棋盘格用 3（7×7）。
        max_iter: 最大迭代次数。
        eps: 收敛阈值，单次移动量小于它即停。

    Returns:
        精化后的 ``(N, 2)`` 浮点坐标。

    Note:
        梯度退化处（平坦区或纯边缘）方程组奇异，这类点**保持原值**不动，
        不会发散。判断依据是行列式接近 0。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    if pts.size == 0:
        return pts

    gray = _to_gray(image)
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    h, w = gray.shape

    r = max(1, int(window_radius))
    offs = np.array([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)], dtype=np.int64)

    for _ in range(max(1, int(max_iter))):
        cx = np.rint(pts[:, 0]).astype(np.int64)
        cy = np.rint(pts[:, 1]).astype(np.int64)
        xidx = cx[:, None] + offs[None, :, 1]     # (N, K) 采样点的列号
        yidx = cy[:, None] + offs[None, :, 0]
        valid = (xidx >= 0) & (xidx < w) & (yidx >= 0) & (yidx < h)
        xc = np.clip(xidx, 0, w - 1)
        yc = np.clip(yidx, 0, h - 1)

        # 窗口内的梯度（越界处权重置 0）
        wx = gx[yc, xc] * valid
        wy = gy[yc, xc] * valid

        # 组装 2×2 法方程 A p = b
        a_xx = np.einsum("nk,nk->n", wx, wx)
        a_xy = np.einsum("nk,nk->n", wx, wy)
        a_yy = np.einsum("nk,nk->n", wy, wy)
        # b = Σ g gᵀ q，q 为采样点的像素坐标
        b_x = np.einsum("nk,nk->n", wx, wx * xidx + wy * yidx)
        b_y = np.einsum("nk,nk->n", wy, wx * xidx + wy * yidx)

        det = a_xx * a_yy - a_xy * a_xy
        # 用 det 的相对大小判退化：窗口平均梯度能量量级下，det 远小于 trace² 即不可信
        scale = np.maximum(a_xx + a_yy, 1e-12) ** 2
        ok = np.abs(det) > 1e-6 * scale

        new = pts.copy()
        inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
        new[:, 0] = (a_yy * b_x - a_xy * b_y) * inv_det
        new[:, 1] = (-a_xy * b_x + a_xx * b_y) * inv_det
        new[~ok] = pts[~ok]

        # 单步限幅：初始估计偏差大时防止一步跳到窗口外
        step = np.clip(new - pts, -0.5 * r, 0.5 * r)
        pts = pts + step
        if float(np.abs(step).max()) < eps:
            break

    return pts
