"""边缘检测算子（纯 NumPy 实现）：Sobel 梯度 + Canny。

Sobel 用两个 3×3 卷积核分别估计水平/垂直方向的**一阶导数**，
梯度幅值大的位置就是边缘。但它只是"粗筛"，结果里常有大量噪声点、
边缘也很粗。

Canny 在 Sobel 之上补了四步，把边缘压成**单像素宽**的细线：

1. **高斯平滑**：先降噪，抑制虚假边缘；
2. **计算梯度**：用 Sobel 得到幅值与方向；
3. **非极大值抑制 NMS**：沿梯度方向只保留局部最大的点，把粗边缘削成一条线；
4. **双阈值 + 滞后连接**：高于高阈值的是"强边缘"，介于两阈值之间的是"弱边缘"，
   只有与强边缘连通的弱边缘才被保留——这样既去掉噪声又补上断裂。
"""

from __future__ import annotations

import numpy as np

from .filters import convolve2d, gaussian_blur
from .threshold import otsu_threshold

# Sobel 核：分别检测垂直/水平边缘
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """把输入统一成单通道灰度图。

    3 通道按感知亮度加权（ITU-R BT.601：0.299R + 0.587G + 0.114B），
    而不是简单平均——人眼对绿色最敏感，加权更符合视觉感受。
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        if img.shape[2] == 1:
            return img[..., 0]
        if img.shape[2] >= 3:
            # 假设通道顺序为 RGB
            r, g, b = img[..., 0], img[..., 1], img[..., 2]
            return 0.299 * r + 0.587 * g + 0.114 * b
    raise ValueError("图像形状不合法")


def sobel_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算 Sobel 梯度。

    Returns:
        ``(gx, gy, magnitude, direction)``：

        * ``gx`` / ``gy``：水平、垂直方向的梯度分量；
        * ``magnitude``：梯度幅值 ``sqrt(gx² + gy²)``；
        * ``direction``：梯度方向（弧度，范围 ``[-π, π]``）。
    """
    gray = _to_gray(image)
    gx = convolve2d(gray, SOBEL_X)  # 对 x 方向求导 → 反映垂直边缘
    gy = convolve2d(gray, SOBEL_Y)  # 对 y 方向求导 → 反映水平边缘
    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx)
    return gx, gy, magnitude, direction


def _non_max_suppression(magnitude: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """非极大值抑制：沿梯度方向比较相邻两点，只保留局部极大值。

    做法是按梯度方向角把像素分成 4 组（0° / 45° / 90° / 135°），
    每组对应一种"取哪两个邻居比较"的模式。方向角先对 π 取模，
    因为 180° 与 0° 是同一个方向（梯度是轴向量，没有正负之分）。
    """
    h, w = magnitude.shape
    # 边缘补一圈 0，保证边界像素也能取到邻居
    mag = np.pad(magnitude, 1, mode="edge")
    angle = (np.degrees(direction) % 180.0)  # 归一到 [0, 180)

    # 四个方向的邻居掩码
    m0 = (angle < 22.5) | (angle >= 157.5)              # 0°：比较左右
    m45 = (angle >= 22.5) & (angle < 67.5)              # 45°：比较右上/左下
    m90 = (angle >= 67.5) & (angle < 112.5)             # 90°：比较上下
    m135 = (angle >= 112.5) & (angle < 157.5)           # 135°：比较左上/右下

    # 两侧邻居的幅值
    q = np.zeros_like(magnitude)
    r = np.zeros_like(magnitude)

    # 统一用 padding 后的切片取邻居，[:-2] 等对应"左/上"侧
    left = mag[1:-1, :-2].copy()
    right = mag[1:-1, 2:].copy()
    up = mag[:-2, 1:-1].copy()
    down = mag[2:, 1:-1].copy()
    upleft = mag[:-2, :-2].copy()
    upright = mag[:-2, 2:].copy()
    downleft = mag[2:, :-2].copy()
    downright = mag[2:, 2:].copy()

    q[m0], r[m0] = left[m0], right[m0]
    q[m45], r[m45] = upright[m45], downleft[m45]     # 梯度朝右上，沿该轴比较
    q[m90], r[m90] = up[m90], down[m90]
    q[m135], r[m135] = upleft[m135], downright[m135]

    # 只有严格不小于两侧邻居的点才保留（保留等号可避免细线断开）
    center = magnitude
    keep = (center >= q) & (center >= r)
    return np.where(keep, center, 0.0)


def canny(
    image: np.ndarray,
    low_threshold: float = 20.0,
    high_threshold: float = 60.0,
    sigma: float = 1.0,
    auto_threshold: bool = False,
    low_ratio: float = 0.5,
) -> np.ndarray:
    """Canny 边缘检测完整流程。

    Args:
        image: 输入图像（灰度或 RGB）。
        low_threshold: 弱边缘阈值，低于它直接丢弃（``auto_threshold`` 时被忽略）。
        high_threshold: 强边缘阈值，高于它直接保留（``auto_threshold`` 时被忽略）。
        sigma: 高斯平滑的标准差。
        auto_threshold: 用 **Otsu** 在"非极大值抑制后的梯度幅值"直方图上自动定
            高阈值，低阈值取 ``high × low_ratio``。适合不想按图调参的场景。
        low_ratio: 自动模式下低/高阈值之比，默认 0.5（OpenCV 常见比例 2:1~3:1）。

    Returns:
        与输入同尺寸的 ``bool`` 边缘图。

    Raises:
        ValueError: 阈值大小关系不合理时。

    Note:
        自动阈值的原理与局限：对 NMS 后的幅值图做 Otsu，等价于假设"边缘像素"
        与"非边缘像素"是两个峰。这个假设**在纹理丰富的图上不成立**（幅值分布
        是长尾而不是双峰），Otsu 会把阈值推到偏低处，边缘变密、噪点变多。
        因此自动模式适合"结构简单、对比度高"的图；工业检测这类场景仍建议
        手动标定双阈值（和顶帽的结构元一样，超参对结果的影响远大于算法选择）。
    """
    gray = _to_gray(image)
    # 第 1 步：高斯平滑降噪（核尺寸随 sigma 自适应，保证覆盖 ±3σ）
    ksize = max(3, int(round(sigma * 6)) | 1)
    smooth = gaussian_blur(gray, size=ksize, sigma=sigma)

    # 第 2 步：梯度
    _, _, mag, direction = sobel_gradients(smooth)

    # 第 3 步：非极大值抑制，得到单像素宽的候选边缘
    thin = _non_max_suppression(mag, direction)

    if auto_threshold:
        # 平坦图像的梯度只有浮点残差（~1e-14），Otsu 会把阈值定在这个残差上，
        # 于是"所有像素都 ≥ 阈值"→ 满屏边缘。这类退化要显式挡掉。
        if float(thin.max()) <= 1e-9:
            return np.zeros(thin.shape, dtype=bool)
        # Otsu 的输入被内部拉伸到 0~255，所以这里要拿回原尺度的阈值，
        # 才能和 thin（原尺度幅值）比较
        high_threshold = otsu_threshold(thin, return_original_scale=True)
        low_threshold = high_threshold * low_ratio
        if high_threshold <= 0:
            return np.zeros(thin.shape, dtype=bool)

    if not (0 < low_threshold < high_threshold):
        raise ValueError("阈值需满足 0 < low_threshold < high_threshold")

    # 第 4 步：双阈值。先分出强/弱边缘
    strong = thin >= high_threshold
    weak = (thin >= low_threshold) & (thin < high_threshold)

    # 滞后连接：从所有强边缘出发做 BFS，把连通的弱边缘"吸收"为边缘
    result = strong.copy()
    h, w = result.shape
    # 8 邻域方向
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    stack = list(zip(*np.where(strong)))  # 强边缘作为种子
    while stack:
        y, x = stack.pop()
        for dy, dx in neighbors:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                # 未标记且属于弱边缘 → 提升为边缘并继续扩散
                if weak[ny, nx] and not result[ny, nx]:
                    result[ny, nx] = True
                    stack.append((ny, nx))
    return result


def laplacian_of_gaussian(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """LoG（高斯拉普拉斯）：先高斯平滑再求二阶导，可跨尺度检测斑点。

    一阶梯度（Sobel）对噪声敏感，二阶导数的**过零点**能给出更精确的边缘位置，
    代价是需要在多个尺度上扫描才能匹配不同大小的结构。
    """
    gray = _to_gray(image)
    masked = gaussian_blur(gray, size=size, sigma=sigma)  # 先平滑
    # 离散拉普拉斯核 [[0,1,0],[1,-4,1],[0,1,0]]
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return convolve2d(masked, lap)
