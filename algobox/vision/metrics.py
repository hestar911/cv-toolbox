"""图像质量评价指标（纯 NumPy 实现）。

超分辨率、去噪、压缩等任务的"恢复效果好不好"，靠客观指标量化。最常用的三个：

* **MSE / MAE**：逐像素误差，直观但与人眼感受相关性一般；
* **PSNR**：由 MSE 取对数得到，单位 dB，越高越好。优点是简单，
  缺点是只看像素差、不关心结构；
* **SSIM**：从**亮度、对比度、结构**三个维度比较局部窗口，
  与主观质量更相关，范围 [-1, 1]，越接近 1 越好。

本模块的 SSIM 采用高斯加权窗口 + 无偏估计，与 Wang 等人 2004 年的原论文一致。
"""

from __future__ import annotations

import numpy as np

from .filters import gaussian_blur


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


def evaluate_restoration(
    reference: np.ndarray, test: np.ndarray, max_value: float | None = None
) -> dict[str, float]:
    """一次性给出常用恢复类指标，方便批量评测时直接落表。

    Returns:
        ``{"mse": ..., "mae": ..., "psnr": ..., "ssim": ...}``。
    """
    return {
        "mse": mse(reference, test),
        "mae": mae(reference, test),
        "psnr": psnr(reference, test, max_value),
        "ssim": ssim(reference, test, max_value),
    }
