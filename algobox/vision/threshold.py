"""二值化阈值：Otsu 大津法、局部自适应阈值、Sauvola。

为什么要专门一个模块
--------------------
阈值分割看着只有一行 ``img > t``，难点全在 **t 怎么定**：

* 光照均匀、前景背景各成一个峰 → 全局阈值就够（Otsu）；
* 光照不均（手机拍文档、工业检测背光）→ 全局阈值必然一半过曝一半欠曝，
  必须**逐像素**用邻域统计量定阈值（自适应 / Sauvola）；
* 背景有缓慢漂移的红外图 → 局部阈值会把背景噪声也放大，得先做背景抑制
  （见 ``projects/ir_small_target``）。

三种方法的选择关系：

.. code-block:: text

    直方图是否双峰明显？
        ├── 是 ──▶ otsu_threshold           （一个全局 t）
        └── 否 ──▶ 光照是否均匀？
                    ├── 是 ──▶ 先增强/去噪，再 Otsu
                    └── 否 ──▶ 局部阈值
                                ├── 噪声小 ──▶ local_mean_threshold (mean − C)
                                └── 噪声大 ──▶ sauvola_threshold (按局部标准差自适应)

全部用 NumPy 向量化实现，Otsu 是 O(256) 的直方图扫描，局部阈值用**积分图**
把每个像素的邻域均值/方差压到 O(1)，整体与图像尺寸线性相关。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "otsu_threshold",
    "binary_threshold",
    "local_mean_threshold",
    "sauvola_threshold",
]


# --------------------------------------------------------------------------- #
# 内部工具：积分图求邻域和
# --------------------------------------------------------------------------- #
def _window_sum(image: np.ndarray, size: int) -> np.ndarray:
    """用积分图求每个像素 ``size×size`` 邻域内的像素和（边界 reflect 填充）。

    积分图 ``I`` 的定义是左上角累加和：``I[y, x] = Σ_{i<y, j<x} padded[i, j]``。
    那么任意矩形 ``[y0, y1) × [x0, x1)`` 的和由**四个角**决定：

    .. math::

        S = I[y_1, x_1] - I[y_0, x_1] - I[y_1, x_0] + I[y_0, x_0]

    注意四个角都要减/加，少任何一项都会让结果在图像右侧或下侧系统性偏大
    （这个错误很隐蔽：局部区域看着正常，越靠边越离谱）。

    Args:
        image: 2D 浮点图。
        size: 邻域边长（正奇数）。

    Returns:
        与 ``image`` 同形状的邻域和。
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("size 必须是正奇数")
    pad = size // 2
    padded = np.pad(np.asarray(image, dtype=np.float64), pad, mode="reflect")

    # 积分图首行首列补 0，这样矩形求和的下标可以直接用 y0/y1 而不必减一
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)

    h, w = image.shape
    return (
        integral[size : size + h, size : size + w]
        - integral[0:h, size : size + w]
        - integral[size : size + h, 0:w]
        + integral[0:h, 0:w]
    )


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    """把任意范围的灰度图线性拉伸到 0~255 的 uint8（Otsu 需要离散直方图）。"""
    img = np.asarray(image, dtype=np.float64)
    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-12:
        return np.zeros(img.shape, dtype=np.uint8)
    return np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 1. Otsu：在直方图上找"类间方差最大"的阈值
# --------------------------------------------------------------------------- #
def otsu_threshold(image: np.ndarray, return_original_scale: bool = False) -> float:
    """大津法（Otsu）自动阈值。

    原理
    ----
    把直方图按阈值 ``t`` 切成两类（背景 ``0..t``、前景 ``t+1..255``），
    计算**类间方差**：

    .. math::

        \\sigma_b^2(t) = \\omega_0(t)\\,\\omega_1(t)\\,
                         \\big[\\mu_0(t) - \\mu_1(t)\\big]^2

    其中 ``ω`` 是两类各自的像素占比、``μ`` 是两类各自的均值。
    ``σ_b²`` 最大处，就是"两类分得最开"的阈值。

    实现要点：不用对每个 ``t`` 重新遍历像素，而是先算直方图 ``h``，
    再用**累积和/累积矩**一次性得到所有 ``t`` 的 ``ω`` 与 ``μ``：

    .. math::

        \\omega_0(t) = \\frac{1}{N}\\sum_{i \\le t} h_i, \\qquad
        \\mu_0(t) = \\frac{\\sum_{i \\le t} i\\,h_i}{\\sum_{i \\le t} h_i}

    于是整体是 O(256)，与图像大小无关。

    Args:
        image: 灰度图（任意数值范围，内部会拉伸到 0~255）。
        return_original_scale: 为 True 时把阈值映射回原图的数值范围，
            方便直接用于 ``image > t``。

    Returns:
        阈值。``return_original_scale=False`` 时返回 0~255 尺度的数值。
    """
    img = np.asarray(image, dtype=np.float64)
    gray = _to_uint8_gray(img)

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0

    levels = np.arange(256, dtype=np.float64)
    # 累积权重 ω0(t) 与累积一阶矩 μ0(t)·ω0(t)
    omega = np.cumsum(hist) / total
    mu_cum = np.cumsum(hist * levels) / total

    omega0 = omega[:-1]                      # t = 0..254 时的背景占比
    omega1 = 1.0 - omega0                    # 前景占比
    mu0 = np.divide(mu_cum[:-1], omega0, out=np.zeros_like(omega0), where=omega0 > 0)
    mu_total = mu_cum[-1]
    mu1 = np.divide(mu_total - mu_cum[:-1], omega1, out=np.zeros_like(omega1), where=omega1 > 0)

    between = omega0 * omega1 * (mu0 - mu1) ** 2
    # 两值图像上，任何落在两峰之间的 t 都给出完全相同的类间方差（平台）。
    # 直接 argmax 会取到平台最左端，阈值贴在暗类边缘上——光照稍变就把暗类
    # 也划进前景。取平台中点更稳，对严格双值输入相当于取两峰的中点。
    plateau = np.flatnonzero(between >= between.max() - 1e-12)
    best_t = int(round(float(plateau.mean()))) if plateau.size else int(np.argmax(between))

    if not return_original_scale:
        return float(best_t)

    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-12:
        return lo
    return lo + (best_t / 255.0) * (hi - lo)


def binary_threshold(image: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """按给定阈值二值化；``threshold`` 为 None 时用 Otsu 自动定。"""
    img = np.asarray(image, dtype=np.float64)
    t = otsu_threshold(img, return_original_scale=True) if threshold is None else float(threshold)
    return img > t


# --------------------------------------------------------------------------- #
# 2. 局部均值阈值（mean − C）：最简单也最快的自适应阈值
# --------------------------------------------------------------------------- #
def local_mean_threshold(
    image: np.ndarray,
    size: int = 31,
    c: float = 10.0,
) -> np.ndarray:
    """局部均值自适应二值化：``pixel > 邻域均值 − C`` 判为前景。

    光照缓慢变化时，邻域均值本身就是"当地应该有的亮度"，与像素比较即可
    把缓慢漂移抵消掉。``C`` 是偏置，用来压低背景噪声：``C`` 越大越保守。

    这是 OpenCV ``ADAPTIVE_THRESH_MEAN_C`` 同款算法。

    符号约定要特别小心。OpenCV 的 ``ADAPTIVE_THRESH_MEAN_C`` 用的是
    ``img > mean − C``，那是给**深色文字压浅色纸**、再配 ``THRESH_BINARY_INV``
    的场景设计的；如果照抄成"亮目标"的判据，平坦区域里 ``mean − C`` 恒低于
    均值，**整片背景都会被判成前景**（这是最常见的移植 bug）。

    本函数里的 ``c`` 定义为"需要高出邻域均值多少才判为前景"，即
    ``img > mean + c``，对应 OpenCV 取 ``C = −c``。

    Args:
        image: 灰度图。
        size: 邻域窗口边长（正奇数），应明显大于目标尺寸。
        c: 需高出的灰度值。越大越保守，虚警越少、弱目标越容易漏。

    Returns:
        布尔二值图，前景（亮目标）为 True。

    Note:
        纯均值法在**噪声大**的区域会失效：邻域均值被噪声抬高，起伏也大，
        固定 ``c`` 难以兼顾。这种情况换 :func:`sauvola_threshold`，
        它用局部标准差自适应调整阈值。
    """
    img = np.asarray(image, dtype=np.float64)
    mean = _window_sum(img, size) / float(size * size)
    return img > (mean + c)


# --------------------------------------------------------------------------- #
# 3. 局部标准差：Sauvola 系列
# --------------------------------------------------------------------------- #
def sauvola_threshold(
    image: np.ndarray,
    size: int = 31,
    k: float = 0.2,
    r: float = 128.0,
    dark_foreground: bool = False,
) -> np.ndarray:
    """Sauvola 局部阈值（文档二值化的经典算法），支持亮/暗两种前景。

    原文公式（针对**深色文字**）：

    .. math::

        T(x, y) = \\mu(x, y)\\left[1 + k\\left(\\frac{\\sigma(x, y)}{R} - 1\\right)\\right]

    直觉：局部标准差 ``σ`` 大（有笔画、有纹理）时，``σ/R ≈ 1``，阈值回落到
    ``≈ μ``，只保留明显偏离均值的像素；``σ`` 小（纯纸面）时
    ``T = μ(1−k)`` 明显低于均值，于是"暗前景"判据 ``I < T`` 在平坦区域
    一个像素都不选，空白处不会爆噪点。

    **注意方向**：这个公式是为"深色前景"设计的。直接配 ``I > T`` 去检亮目标，
    平坦区域 ``μ > μ(1−k)`` 恒成立，会把整片背景判成前景。所以亮前景时必须
    把阈值关于均值**镜像**：

    .. math::

        T_{\\text{bright}}(x, y) = 2\\mu - T = \\mu\\left[1 + k\\left(1 - \\frac{\\sigma}{R}\\right)\\right]

    Args:
        image: 灰度图。
        size: 邻域窗口边长（正奇数），一般取笔画/目标宽度的 2~4 倍。
        k: 灵敏度，典型 0.2。
        r: 标准差的归一化常数。**不要盲抄 128**：``R`` 的作用是把局部标准差
            归一化到 0~1，应当设成"前景与背景的典型对比度量级"（约等于
            对比度/2）。8 位文档图对比度接近 255，取 128 合适；但低对比度图
            （如红外、背光不足的照片）若仍取 128，``σ/R`` 会趋近 0，
            阈值退化为 ``μ(1−k)`` 或镜像的 ``μ(1+k)``，直接导致大面积漏检。
        dark_foreground: True 时按原文口径检深色前景（``I < T``，文档扫描）；
            False（默认）时检亮目标（``I > T_bright``）。

    Returns:
        布尔二值图，前景为 True。
    """
    img = np.asarray(image, dtype=np.float64)
    n = float(size * size)
    mean = _window_sum(img, size) / n
    # 方差 = E[x²] − E[x]²，同样用积分图 O(1) 求
    sq_mean = _window_sum(img * img, size) / n
    var = np.clip(sq_mean - mean * mean, 0.0, None)
    std = np.sqrt(var)

    base = mean * (1.0 + k * (std / float(r) - 1.0))  # 原文阈值（暗前景口径）
    if dark_foreground:
        return img < base
    return img > (2.0 * mean - base)
