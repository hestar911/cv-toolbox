"""图像滤波算子（纯 NumPy 实现）。

本模块不依赖 OpenCV / SciPy，全部用 NumPy 完成，目的是把滤波的**原理**
写清楚：卷积核怎么构造、边界怎么补、为什么可分离卷积能省一个数量级的计算。

约定：

* 输入图像为 ``float64`` 数组，形状 ``(H, W)`` 或 ``(H, W, C)``；
* 像素值既可以是 0–255，也可以是 0–1，算子对两者都成立；
* 输出统一为 ``float64``，形状与输入一致。

包含：

* :func:`convolve2d` —— 通用二维卷积（含边界反射填充）
* :func:`box_filter` —— 均值滤波
* :func:`gaussian_kernel` / :func:`gaussian_blur` —— 高斯滤波（可分离）
* :func:`median_filter` —— 中值滤波（去椒盐噪声）
* :func:`bilateral_filter` —— 双边滤波（保边去噪）
* :func:`unsharp_mask` —— 非锐化掩模锐化
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _as_float(img: np.ndarray) -> np.ndarray:
    """把输入统一转成 float64，并校验维度。"""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError("图像必须是 2D(H,W) 或 3D(H,W,C)")
    return arr


def _apply_per_channel(img: np.ndarray, fn) -> np.ndarray:
    """对多通道图像逐通道执行 ``fn``，单通道则直接执行。"""
    if img.ndim == 2:
        return fn(img)
    # 3D：沿通道轴切片，分别处理后再堆叠回原形状
    return np.stack([fn(img[..., c]) for c in range(img.shape[2])], axis=-1)


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """通用二维卷积（"相关"形式，不翻转核——图像处理领域惯例）。

    实现方式：先对图像做**反射填充**填补边界，再用向量化的"核元素 × 平移后的图"
    累加，避免 Python 双重循环带来的性能损失。

    Args:
        image: 2D 图像。
        kernel: 2D 卷积核，尺寸应为奇数以便对称填充。

    Returns:
        卷积结果，与输入同形状。
    """
    img = np.asarray(image, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    if img.ndim != 2 or k.ndim != 2:
        raise ValueError("convolve2d 只接受 2D 图像与 2D 卷积核")

    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    # 反射填充：用边缘镜像值补全，比补零更少引入人工边界
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")

    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float64)
    # 对核的每个位置，把整块平移后的图像乘上该系数累加（等价于滑窗乘积求和）
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0.0:  # 跳过零系数可以省不少乘法
                out += k[i, j] * padded[i : i + h, j : j + w]
    return out


def box_filter(image: np.ndarray, size: int) -> np.ndarray:
    """均值滤波：用 ``size × size`` 的均匀核做平滑。

    均值核是**可分离**的（二维均匀核 = 一维均匀核的外积），所以先水平再垂直
    两次一维卷积即可，复杂度从 O(HWk²) 降到 O(HWk)。

    Args:
        image: 输入图像。
        size: 窗口边长，必须为正奇数。
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("窗口尺寸必须为正奇数")

    def _one(img: np.ndarray) -> np.ndarray:
        kernel = np.ones((size, size), dtype=np.float64) / (size * size)
        return convolve2d(img, kernel)

    return _apply_per_channel(_as_float(image), _one)


def gaussian_kernel(size: int, sigma: float | None = None) -> np.ndarray:
    """生成二维高斯核（归一化后权重和为 1）。

    Args:
        size: 核边长，必须为正奇数。
        sigma: 高斯标准差；缺省时按经验 ``sigma = 0.3 * ((size-1)/2 - 1) + 0.8``。

    Returns:
        ``size × size`` 的二维高斯核。
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("核尺寸必须为正奇数")
    if sigma is None:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    if sigma <= 0:
        raise ValueError("sigma 必须为正")

    # 以核中心为原点的坐标网格
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    # 二维高斯公式：exp(-(x²+y²)/(2σ²))
    kernel = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()  # 归一化，保证整体亮度不变


def _separable_convolve(img: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """用一维核做可分离卷积：先沿列方向，再沿行方向。"""
    k = kernel_1d.astype(np.float64)
    r = len(k) // 2
    # 先垂直方向（沿轴 0）卷积
    padded = np.pad(img, ((r, r), (0, 0)), mode="reflect")
    tmp = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(k):
        tmp += w * padded[i : i + img.shape[0], :]
    # 再水平方向（沿轴 1）卷积
    padded = np.pad(tmp, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * padded[:, i : i + img.shape[1]]
    return out


def gaussian_blur(image: np.ndarray, size: int = 5, sigma: float | None = None) -> np.ndarray:
    """高斯模糊（可分离实现，效率显著高于直接二维卷积）。

    二维高斯核可拆成两个一维核的外积，因此只需做"先垂直、后水平"两次一维卷积，
    复杂度从 O(HWk²) 降为 O(HWk)。

    Args:
        image: 输入图像。
        size: 窗口边长，正奇数。
        sigma: 标准差；缺省时按与 :func:`gaussian_kernel` 相同的经验公式推导。
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("核尺寸必须为正奇数")
    if sigma is None:
        # 与 gaussian_kernel 保持一致的自动推导，避免两者行为不一致
        sigma = 0.3 * (size * 0.5 - 1) + 0.8
    if sigma <= 0:
        raise ValueError("sigma 必须为正")

    half = size // 2
    # 一维高斯核：二维核的外积因子
    k1 = np.exp(-((np.arange(size) - half) ** 2) / (2.0 * sigma**2))
    k1 /= k1.sum()
    return _apply_per_channel(_as_float(image), lambda im: _separable_convolve(im, k1))


def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    """中值滤波：取窗口内像素的中位数，对**椒盐噪声**特别有效。

    与均值/高斯滤波不同，中值滤波是非线性的，能保住边缘不被模糊。

    Args:
        image: 输入图像。
        size: 窗口边长，正奇数。
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("窗口尺寸必须为正奇数")

    def _one(img: np.ndarray) -> np.ndarray:
        r = size // 2
        padded = np.pad(img, ((r, r), (r, r)), mode="reflect")
        # sliding_window_view 生成 (H, W, size, size) 的滑窗视图（零拷贝）
        windows = sliding_window_view(padded, (size, size))
        return np.median(windows, axis=(-2, -1))

    return _apply_per_channel(_as_float(image), _one)


def bilateral_filter(
    image: np.ndarray,
    d: int = 5,
    sigma_space: float | None = None,
    sigma_color: float | None = None,
) -> np.ndarray:
    """双边滤波：**同时**考虑空间距离与像素值差异的保边去噪。

    权重 = 空间高斯 × 值域高斯：

    .. math::
        w(i,j) = \\exp\\left(-\\frac{\\|p_i-p_j\\|^2}{2\\sigma_s^2}\\right)
                 \\cdot \\exp\\left(-\\frac{(I_i-I_j)^2}{2\\sigma_r^2}\\right)

    空间项负责平滑，值域项在"颜色差很大"（即边缘）处压低权重，
    于是边缘两侧的像素不会被混在一起——这就是它能保边的原理。

    Args:
        image: 2D 图像（3D 请先转灰度，或由调用方逐通道处理）。
        d: 邻域直径，正奇数。
        sigma_space: 空间标准差，缺省 ``0.3*d``。
        sigma_color: 值域标准差，缺省按图像动态范围估计。
    """
    if d < 1 or d % 2 == 0:
        raise ValueError("邻域直径必须为正奇数")
    img = _as_float(image)
    if img.ndim != 2:
        raise ValueError("bilateral_filter 目前支持单通道图像")

    sigma_space = sigma_space or 0.3 * d
    sigma_color = sigma_color or max(10.0, 0.1 * (img.max() - img.min()))

    r = d // 2
    # 空间权重：与位置偏移有关，整个卷积过程中固定
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    w_space = np.exp(-(xx**2 + yy**2) / (2 * sigma_space**2))

    padded = np.pad(img, ((r, r), (r, r)), mode="reflect")
    windows = sliding_window_view(padded, (d, d))  # (H, W, d, d)
    center = img[..., np.newaxis, np.newaxis]      # 每个位置的中心像素值
    # 值域权重：随中心像素与邻域像素的差值变化，逐像素不同
    w_color = np.exp(-((windows - center) ** 2) / (2 * sigma_color**2))
    w_total = w_space * w_color                     # 总权重

    # 加权平均：分子是加权和，分母是权重和
    num = np.sum(w_total * windows, axis=(-2, -1))
    den = np.sum(w_total, axis=(-2, -1))
    return num / den


def unsharp_mask(image: np.ndarray, sigma: float = 1.0, amount: float = 1.5) -> np.ndarray:
    """非锐化掩模（Unsharp Mask）锐化。

    原理：``锐化 = 原图 + amount × (原图 - 模糊图)``。
    ``原图 - 模糊图`` 保留了高频（边缘、细节），把它加回去就增强了边缘。

    Args:
        image: 输入图像。
        sigma: 高斯模糊的标准差。
        amount: 锐化强度系数。
    """
    img = _as_float(image)
    size = max(3, int(round(sigma * 6)) | 1)  # 让核尺寸随 sigma 增长，并取奇数
    blurred = gaussian_blur(img, size=size, sigma=sigma)
    return img + amount * (img - blurred)
