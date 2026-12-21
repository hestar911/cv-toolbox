"""图像质量评价指标（纯 NumPy 实现）。

超分辨率、去噪、压缩等任务的"恢复效果好不好"，靠客观指标量化。最常用的三个：

* **MSE / MAE**：逐像素误差，直观但与人眼感受相关性一般；
* **PSNR**：由 MSE 取对数得到，单位 dB，越高越好。优点是简单，
  缺点是只看像素差、不关心结构；
* **SSIM**：从**亮度、对比度、结构**三个维度比较局部窗口，
  与主观质量更相关，范围 [-1, 1]，越接近 1 越好。
* **MS-SSIM**：SSIM 的多尺度版本，在 5 个逐级下采样的分辨率上分别比较
  对比度与结构、在最粗尺度比较亮度，再按Wang 2003 的权重相乘。它对
  "观看距离/显示分辨率"变化更鲁棒，是当前与主观评分相关性最好的指标之一。

本模块的 SSIM 采用高斯加权窗口 + 无偏估计，与 Wang 等人 2004 年的原论文一致；
MS-SSIM 采用 Wang 等人 2003 年多尺度论文里的 l/c/s 分解与默认权重。
"""

from __future__ import annotations

import numpy as np

from .filters import gaussian_blur

# Wang 等 (2003) MS-SSIM 原文推荐的 5 级权重：β = γ，α_M 取最后一档。
# 顺序由细到粗，归一化到和为 1 后使用。
_DEFAULT_MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _to_float(img: np.ndarray) -> np.ndarray:
    """转 float64 并校验形状。"""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError("图像必须是 2D 或 3D")
    return arr


def mse(reference: np.ndarray, test: np.ndarray) -> float:
    """均方误差 MSE。"""
    a, b = _to_float(reference), _to_float(test)
    if a.shape != b.shape:
        raise ValueError("两张图尺寸必须相同")
    return float(np.mean((a - b) ** 2))


def mae(reference: np.ndarray, test: np.ndarray) -> float:
    """平均绝对误差 MAE（对离群点比 MSE 更稳健）。"""
    a, b = _to_float(reference), _to_float(test)
    if a.shape != b.shape:
        raise ValueError("两张图尺寸必须相同")
    return float(np.mean(np.abs(a - b)))


def _infer_max_value(img: np.ndarray, max_value: float | None) -> float:
    """推断像素动态范围。

    约定：显式传入优先；否则若数据最大值 ≤ 1，认为已归一化到 [0,1]，否则按 8 位图算 255。
    """
    if max_value is not None:
        return float(max_value)
    return 1.0 if float(np.max(img)) <= 1.0 else 255.0


def psnr(reference: np.ndarray, test: np.ndarray, max_value: float | None = None) -> float:
    """峰值信噪比 PSNR（dB）。

    .. math:: \\mathrm{PSNR} = 10 \\log_{10}\\frac{L^2}{\\mathrm{MSE}}

    Args:
        reference: 参考（原）图。
        test: 待评价图。
        max_value: 像素峰值 ``L``；缺省自动推断（见 :func:`_infer_max_value`）。

    Returns:
        PSNR 值。两图完全相同时 MSE 为 0，返回 ``inf``。
    """
    a, b = _to_float(reference), _to_float(test)
    L = _infer_max_value(a, max_value)
    err = mse(a, b)
    if err == 0:
        return float("inf")  # 完全相同，理论上无限大
    return float(10.0 * np.log10(L**2 / err))


def ssim(
    reference: np.ndarray,
    test: np.ndarray,
    max_value: float | None = None,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """结构相似性 SSIM。

    .. math::
        \\mathrm{SSIM}(x,y) = \\frac{(2\\mu_x\\mu_y + C_1)(2\\sigma_{xy} + C_2)}
        {(\\mu_x^2 + \\mu_y^2 + C_1)(\\sigma_x^2 + \\sigma_y^2 + C_2)}

    其中局部均值、方差、协方差都用 11×11 高斯窗（σ=1.5）统计，
    ``C1=(k1·L)²``、``C2=(k2·L)²`` 是防止分母为 0 的稳定项。

    Args:
        reference: 参考图。
        test: 待评价图。
        max_value: 像素峰值；缺省自动推断。
        win_size: 窗口边长（奇数）。
        sigma: 高斯窗标准差。
        k1 / k2: 稳定常数，通常取 0.01 / 0.03。

    Returns:
        平均 SSIM，越接近 1 越相似。多通道图像按通道分别计算后取平均。
    """
    a, b = _to_float(reference), _to_float(test)
    if a.shape != b.shape:
        raise ValueError("两张图尺寸必须相同")
    L = _infer_max_value(a, max_value)
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2

    def _ssim_channel(x: np.ndarray, y: np.ndarray) -> float:
        # 局部均值 μ
        mu_x = gaussian_blur(x, size=win_size, sigma=sigma)
        mu_y = gaussian_blur(y, size=win_size, sigma=sigma)
        # 局部方差 σ² = E[x²] - μ²；同理协方差 σ_xy = E[xy] - μx·μy
        sigma_x2 = gaussian_blur(x * x, size=win_size, sigma=sigma) - mu_x**2
        sigma_y2 = gaussian_blur(y * y, size=win_size, sigma=sigma) - mu_y**2
        sigma_xy = gaussian_blur(x * y, size=win_size, sigma=sigma) - mu_x * mu_y

        # 逐点 SSIM 图，最后取平均得一个标量
        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1) * (sigma_x2 + sigma_y2 + C2)
        return float(np.mean(num / den))

    if a.ndim == 3 and a.shape[2] > 1:
        # 多通道：逐通道算再平均（更严谨的做法是转换到 YCbCr 只算 Y 通道）
        return float(np.mean([_ssim_channel(a[..., c], b[..., c]) for c in range(a.shape[2])]))
    return _ssim_channel(a, b)


def _downsample_2x(image: np.ndarray) -> np.ndarray:
    """2×2 均值下采样：分辨率减半，作为多尺度的低通近似。

    用 reshape + mean 而不是高斯滤波再抽样：2×2 box 平均本身就是最简单的
    抗混叠低通，Wang 2003 原文用的是二项式 5 抽 1 滤波器，效果接近且这里
    更容易保持纯 NumPy 与可复现。奇数尺寸时丢弃最右/最下一行，保证整除。
    """
    h, w = image.shape[:2]
    h2, w2 = h // 2, w // 2
    cropped = image[: h2 * 2, : w2 * 2]
    if cropped.ndim == 3:
        # (h2, 2, w2, 2, C) → 对两个 2 轴求均值
        return cropped.reshape(h2, 2, w2, 2, cropped.shape[2]).mean(axis=(1, 3))
    return cropped.reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def _upsample_to(image: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """把低分辨率的逐点指标图用最近邻放大到 ``shape`` 后裁齐。

    最近邻（np.repeat）而非双线性：各尺度指标图是"该像素位置的局部相似度"，
    不是连续图像，插值会凭空造出中间值；放大只为在原分辨率上逐点相乘。
    """
    out = image
    while out.shape[0] < shape[0] or out.shape[1] < shape[1]:
        out = np.repeat(np.repeat(out, 2, axis=0), 2, axis=1)
    return out[: shape[0], : shape[1]]


def _lcs_maps(
    x: np.ndarray,
    y: np.ndarray,
    win_size: int,
    sigma: float,
    C1: float,
    C2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算单尺度的亮度 l、对比度 c、结构 s 三张逐点图。

    .. math::

        l = \\frac{2\\mu_x\\mu_y + C_1}{\\mu_x^2 + \\mu_y^2 + C_1}, \\quad
        c = \\frac{2\\sigma_x\\sigma_y + C_2}{\\sigma_x^2 + \\sigma_y^2 + C_2}, \\quad
        s = \\frac{\\sigma_{xy} + C_3}{\\sigma_x\\sigma_y + C_3}, \\; C_3 = C_2/2

    Args:
        x / y: 单通道的参考图与待评价图（当前尺度）。
        win_size: 局部统计的高斯窗边长。
        sigma: 高斯窗标准差。
        C1 / C2: SSIM 稳定常数。

    Returns:
        ``(l, c, s)`` 三张与 ``x`` 同形状的图。c、s 裁到 ``[0,1]``：
        标准实现里局部方差可能算出微小负值，平方根前用 ``max(·,0)`` 兜底；
        结构项理论上可为负（反相纹理），但负值的分数次幂会产生 NaN，
        因此裁到 0——这与 pytorch-msssim 等实现的处理一致。
    """
    C3 = C2 / 2.0
    mu_x = gaussian_blur(x, size=win_size, sigma=sigma)
    mu_y = gaussian_blur(y, size=win_size, sigma=sigma)
    # 方差 = E[z²] − μ²，协方差 = E[xy] − μx·μy（局部统计的关键）
    var_x = gaussian_blur(x * x, size=win_size, sigma=sigma) - mu_x**2
    var_y = gaussian_blur(y * y, size=win_size, sigma=sigma) - mu_y**2
    cov_xy = gaussian_blur(x * y, size=win_size, sigma=sigma) - mu_x * mu_y
    std_x = np.sqrt(np.maximum(var_x, 0.0))
    std_y = np.sqrt(np.maximum(var_y, 0.0))

    lum = (2.0 * mu_x * mu_y + C1) / (mu_x**2 + mu_y**2 + C1)
    con = (2.0 * std_x * std_y + C2) / (var_x + var_y + C2)
    stru = (cov_xy + C3) / (std_x * std_y + C3)
    return lum, np.clip(con, 0.0, 1.0), np.clip(stru, 0.0, 1.0)


def ms_ssim(
    reference: np.ndarray,
    test: np.ndarray,
    max_value: float | None = None,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    weights: tuple[float, ...] | None = None,
    scales: int = 5,
) -> float:
    """多尺度结构相似性 MS-SSIM。

    .. math::

        \\mathrm{MS\\text{-}SSIM}(x,y) =
        [l_M(x,y)]^{\\alpha_M} \\prod_{j=1}^{M}
        [c_j(x,y)]^{\\beta_j} [s_j(x,y)]^{\\gamma_j}

    其中 ``M`` 为尺度数（默认 5），``c_j`` / ``s_j`` 是第 j 级下采样后的
    对比度与结构图，``l_M`` 只在最粗一级计算一次（Wang 2003 的设计：亮度
    在粗尺度上已足够稳健，不需要每级都算）。各尺度图放大回原分辨率后逐点
    相乘，最后取平均。默认权重取自 Wang 2003 原文：

    .. code-block:: text

        β = γ = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        α_M = 最后一档权重（0.1333）

    Args:
        reference: 参考图。
        test: 待评价图（须与参考图同尺寸）。
        max_value: 像素峰值；缺省自动推断。
        win_size: 局部高斯窗边长（奇数）。
        sigma: 高斯窗标准差。
        k1 / k2: SSIM 稳定常数。
        weights: 各尺度权重，长度至少为 ``scales``；缺省用 Wang 2003 默认值。
            （内部会归一化到和为 1，保证恒等图得分恰为 1。）
        scales: 尺度数上限，默认 5。**图像太小时自动减少**：每一级至少要有
            ``win_size`` 像素，避免 3×3 的图进行 5 级下采样后只剩 1 像素、局部
            统计退化；最少保留 1 级（此时退化为单尺度 SSIM 的 l/c/s 版本）。

    Returns:
        MS-SSIM 标量，越接近 1 越相似。多通道图像按通道分别计算后取平均。

    Raises:
        ValueError: 尺寸不一致、权重长度不足、scales 非正、窗口非正奇数。

    Example:
        >>> import numpy as np
        >>> from algobox.vision.metrics import ms_ssim
        >>> img = np.random.default_rng(0).random((128, 128))
        >>> round(ms_ssim(img, img), 6)
        1.0
    """
    a, b = _to_float(reference), _to_float(test)
    if a.shape != b.shape:
        raise ValueError("两张图尺寸必须相同")
    if scales < 1:
        raise ValueError("scales 必须 ≥ 1")
    if win_size < 1 or win_size % 2 == 0:
        raise ValueError("win_size 必须为正奇数")

    w = np.asarray(
        weights if weights is not None else _DEFAULT_MS_SSIM_WEIGHTS,
        dtype=np.float64,
    )
    if w.size < scales:
        raise ValueError(f"weights 长度 {w.size} 小于 scales={scales}")
    w = w[:scales]
    w = w / w.sum()                       # 归一化：恒等图必须得 1

    # 自动降尺度：每级图至少 win_size 像素，否则下采样后局部统计没意义
    min_side = min(a.shape[:2])
    feasible = int(np.floor(np.log2(max(min_side / win_size, 1.0)))) + 1
    n_scales = max(1, min(scales, feasible))

    L = _infer_max_value(a, max_value)
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2
    shape = a.shape[:2]

    def _ms_channel(x: np.ndarray, y: np.ndarray) -> float:
        score = np.ones_like(x)
        xu, yu = x, y
        for j in range(n_scales):
            lum, con, stru = _lcs_maps(xu, yu, win_size, sigma, C1, C2)
            weight = w[j]
            # 最粗尺度乘亮度项；每一级都乘对比度与结构项
            if j == n_scales - 1:
                score = score * _upsample_to(lum**weight, shape)
            score = score * _upsample_to(con**weight, shape)
            score = score * _upsample_to(stru**weight, shape)
            if j < n_scales - 1:
                xu, yu = _downsample_2x(xu), _downsample_2x(yu)
        return float(np.mean(score))

    if a.ndim == 3 and a.shape[2] > 1:
        # 多通道：逐通道算再平均（与 ssim 保持一致；更严谨可转 YCbCr 只算 Y）
        return float(np.mean([_ms_channel(a[..., c], b[..., c])
                              for c in range(a.shape[2])]))
    # 单通道可能以 (H, W, 1) 形式给出，先去掉长度为 1 的尾维；2D 直接送入
    if a.ndim == 3:
        a, b = a[..., 0], b[..., 0]
    return _ms_channel(a, b)


def evaluate_restoration(
    reference: np.ndarray,
    test: np.ndarray,
    max_value: float | None = None,
    include_ms_ssim: bool = False,
) -> dict[str, float]:
    """一次性给出常用恢复类指标，方便批量评测时直接落表。

    Args:
        reference: 参考图。
        test: 待评价图。
        max_value: 像素峰值；缺省自动推断。
        include_ms_ssim: 是否额外算 MS-SSIM。默认关，因为它做 5 级高斯统计，
            单张图耗时约为单尺度 SSIM 的 5~20 倍；批量评测需要时再打开。

    Returns:
        ``{"mse": ..., "mae": ..., "psnr": ..., "ssim": ...}``，
        ``include_ms_ssim=True`` 时额外含 ``"ms_ssim"``。
    """
    out = {
        "mse": mse(reference, test),
        "mae": mae(reference, test),
        "psnr": psnr(reference, test, max_value),
        "ssim": ssim(reference, test, max_value),
    }
    if include_ms_ssim:
        out["ms_ssim"] = ms_ssim(reference, test, max_value)
    return out
