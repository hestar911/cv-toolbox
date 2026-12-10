"""合成测试数据：一张"纸面"和它的"拍摄照片"。

用合成数据的好处是**有真值**——我们知道纸面原始尺寸、真实角点坐标和投影矩阵，
因此矫正后可以直接算角点误差和 PSNR，而不是靠肉眼看"感觉正了"。
"""

from __future__ import annotations

import numpy as np

from .rectify import homography, warp_perspective


def make_document(height: int = 420, width: int = 320) -> np.ndarray:
    """画一张文档：白纸 + 若干"文字行" + 一个小图块。

    刻意**不画深色纸边**：纸边与桌面之间本来就只有一条亮度跃变，如果额外画一圈
    深色边框，同一位置会出现两条强边缘，直线拟合会落在两条边缘中间，角点系统性
    偏移约 1.5 像素（实测 PSNR 因此掉 8 dB 左右）。

    文字行用不等长的短条模拟，既提供真实纹理，也让边缘检测有足够响应。
    """
    page = np.full((height, width), 235.0)
    rng = np.random.default_rng(0)
    y = 40
    while y < height - 50:
        # 每行文字的左右端与灰度都随机，避免出现周期性结构
        x0 = int(rng.integers(24, 50))
        x1 = int(rng.integers(width - 90, width - 30))
        thickness = int(rng.integers(6, 11))
        gray = float(rng.uniform(30, 90))
        page[y : y + thickness, x0:x1] = gray
        y += thickness + int(rng.integers(10, 20))

    # 右下角放一个实心块，模拟印章/图块
    page[height - 70 : height - 40, width - 90 : width - 40] = 120.0
    return page


def photograph(
    page: np.ndarray,
    canvas: tuple[int, int] = (520, 520),
    quad: np.ndarray | None = None,
    noise: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把纸面"拍"成带透视畸变的照片。

    Args:
        page: 原始纸面图像 ``(h, w)``。
        canvas: 照片画布尺寸 ``(h, w)``。
        quad: 纸面在照片中的四个角点，顺序为 TL/TR/BR/BL；缺省给一组梯形。
        noise: 传感器噪声标准差。

    Returns:
        ``(photo, quad, h_true)``：照片、真实角点、真实单应矩阵。
    """
    h_page, w_page = page.shape
    if quad is None:
        quad = np.array(
            [[110.0, 55.0], [430.0, 80.0], [405.0, 450.0], [85.0, 425.0]], dtype=np.float64
        )
    quad = np.asarray(quad, dtype=np.float64)

    # 纸面四角 → 照片四角：这个 H 就是"拍照"的过程
    src = np.array(
        [[0, 0], [w_page - 1, 0], [w_page - 1, h_page - 1], [0, h_page - 1]], dtype=np.float64
    )
    h_true = homography(src, quad)

    # 照片背景（桌面）为深灰，越界区域填 25
    photo = warp_perspective(page, h_true, canvas, fill=25.0)
    rng = np.random.default_rng(1)
    photo = np.clip(photo + rng.normal(0.0, noise, photo.shape), 0, 255)
    return photo, quad, h_true
