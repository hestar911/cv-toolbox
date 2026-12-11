"""模板匹配：归一化互相关（NCC）、多尺度搜索、峰值提取。

为什么用 NCC 而不是差值
----------------------
最朴素的匹配是「逐像素求差平方和」（SSD）::

    SAD(x, y) = Σ |I(x+u, y+v) − T(u, v)|

它对**整体亮度变化**极其敏感：相机自动曝光变一点，同一块图案的 SSD 就暴涨，
匹配直接失效。

归一化互相关把两幅图各自去均值、除标准差后再做内积：

.. math::

    \\mathrm{NCC}(x, y) =
    \\frac{\\sum_{u,v}\\big[I(x+u, y+v) - \\bar I\\big]\\big[T(u,v) - \\bar T\\big]}
    {\\sqrt{\\sum_{u,v}\\big[I(x+u,y+v) - \\bar I\\big]^2}
     \\sqrt{\\sum_{u,v}\\big[T(u,v) - \\bar T\\big]^2}}

于是 ``I → aI + b``（``a > 0``，即增益与偏置同时变化）时 NCC 完全不变。
取值恒在 ``[-1, 1]``：1 表示完全相同，0 表示不相关，-1 表示反相。

计算上的关键取舍
----------------
分母里的窗口均值 ``Ī`` 与 ``ΣI²`` 用**积分图** O(1) 求得；分子里的
``Σ I·T`` 只能真算卷积。为了不把 ``(H, W, h_t, w_t)`` 这么大的中间数组铺开
（256×256 图配 32×32 模板就是 400 MB），这里**按模板行分块累加**，
峰值内存只与 ``W × w_t`` 成正比。

配套的 :func:`find_peaks` 做非极大值抑制——模板匹配在目标附近往往给出一片
"平台"，不去重就会把同一个目标报成十几个。
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "ncc_map",
    "match_template",
    "match_template_multiscale",
    "find_peaks",
]


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
def _box_sum_valid(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """**valid** 矩形窗口求和，输出尺寸 ``(H−h+1, W−w+1)``。

    注意与"居中窗口"的区别：``threshold._window_sum`` 是每个像素取包围它的
    邻域（输出同尺寸）；模板匹配要的是"以 (y, x) 为左上角的窗口"（输出缩小），
    口径必须和卷积响应图严格一致，否则分子分母错位一整个窗口半径。

    积分图直接建在**未填充**的原图上（首行首列补 0）：

    .. math::

        S(y, x) = I[y+h,\\,x+w] - I[y,\\,x+w] - I[y+h,\\,x] + I[y,\\,x]
    """
    kh, kw = size
    h, w = image.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    integral[1:, 1:] = np.asarray(image, dtype=np.float64).cumsum(axis=0).cumsum(axis=1)

    out_h, out_w = h - kh + 1, w - kw + 1
    return (
        integral[kh : kh + out_h, kw : kw + out_w]
        - integral[0:out_h, kw : kw + out_w]
        - integral[kh : kh + out_h, 0:out_w]
        + integral[0:out_h, 0:out_w]
    )


def _correlate_valid(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """有效区域（valid）相关：``Σ I(x+u, y+v)·T(u,v)``，输出尺寸 ``(H−h+1, W−w+1)``。

    两条实现路径，按模板大小自动切换：

    * **小模板**（``h·w < 1024``，大约 32×32 以下）：按模板行循环累加，
      避免一次性铺开 ``(out_h, out_w, h, w)`` 四维数组；
    * **大模板**：改走 FFT。直接卷积的复杂度是 ``O(N·h·w)``，512² 图配 64² 模板
      要 8 亿次乘加（实测 2.3 s）；频域相关是 ``O(N log N)``，同样条件下约 20 ms。

    FFT 路径的细节：相关等于"与翻转模板做卷积"，因此把模板翻转后补零到
    ``(H+h−1, W+w−1)`` 做循环卷积，取 ``[h−1 : H, w−1 : W]`` 即为有效区域——
    补零尺寸必须够大，否则圆周卷绕会把右侧内容折回左侧。
    """
    th, tw = template.shape
    h, w = image.shape
    out_h, out_w = h - th + 1, w - tw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError("模板尺寸不能大于图像")

    if th * tw >= 1024:
        s = (h + th - 1, w + tw - 1)
        spectrum = np.fft.rfft2(image, s) * np.fft.rfft2(np.flip(template), s)
        full = np.fft.irfft2(spectrum, s)
        return full[th - 1 : h, tw - 1 : w]

    acc = np.zeros((out_h, out_w), dtype=np.float64)
    for k in range(th):
        # 第 k 行参与计算的图像条带，形状 (out_h, w)
        band = image[k : k + out_h, :]
        # 沿列方向滑窗，形状 (out_h, out_w, tw)
        windows = sliding_window_view(band, tw, axis=1)
        # 与模板第 k 行做内积，累加到结果
        acc += np.einsum("ijm,m->ij", windows, template[k], optimize=True)
    return acc


# --------------------------------------------------------------------------- #
# 1. NCC 响应图
# --------------------------------------------------------------------------- #
def ncc_map(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """计算归一化互相关响应图。

    用代数展开避免逐窗口去均值（省一次大数组分配）：

    .. math::

        \\text{num} = \\sum I\\,T - n\\,\\bar I\\,\\bar T, \\qquad
        \\text{den} = \\sqrt{\\sum I^2 - n\\bar I^2}\\;\\sqrt{\\sum T^2 - n\\bar T^2}

    Args:
        image: 2D 灰度图。
        template: 2D 模板，尺寸必须不大于图像。

    Returns:
        ``(H−h+1, W−w+1)`` 的响应图，取值 ``[-1, 1]``。
        方差为 0 的退化窗口（纯色块）响应记 0，避免除零。
    """
    img = np.asarray(image, dtype=np.float64)
    tpl = np.asarray(template, dtype=np.float64)
    if img.ndim != 2 or tpl.ndim != 2:
        raise ValueError("image 与 template 都必须是 2D")
    th, tw = tpl.shape
    n = float(th * tw)

    tpl_c = tpl - tpl.mean()
    tpl_energy = float(np.sqrt((tpl_c * tpl_c).sum()))
    if tpl_energy < 1e-12:  # 模板本身就是纯色，NCC 无意义
        raise ValueError("模板方差为 0（纯色模板），无法计算 NCC")

    # 分子：Σ I·T − n·Ī·T̄
    corr = _correlate_valid(img, tpl_c)  # T 已去均值，故 ΣT = 0，无需再减 n·Ī·T̄
    # 分母：窗口的 ΣI 与 ΣI²
    box_sum = _box_sum_valid(img, (th, tw))
    box_sq = _box_sum_valid(img * img, (th, tw))
    win_mean = box_sum / n
    win_var = np.clip(box_sq / n - win_mean * win_mean, 0.0, None)
    # win_var = (1/n)·Σ(I−Ī)²，所以 Σ(I−Ī)² = n·win_var，开方时别漏掉这个 n
    win_energy = np.sqrt(win_var * n)

    den = win_energy * tpl_energy
    out = np.zeros_like(corr)
    np.divide(corr, den, out=out, where=den > 1e-12)
    return np.clip(out, -1.0, 1.0)


# --------------------------------------------------------------------------- #
# 2. 峰值提取：非极大值抑制
# --------------------------------------------------------------------------- #
def find_peaks(
    score_map: np.ndarray,
    threshold: float = 0.7,
    min_distance: int = 5,
    max_peaks: int | None = None,
) -> list[tuple[int, int, float]]:
    """从响应图里提取局部极大值，并做贪心抑制。

    Args:
        score_map: NCC 响应图。
        threshold: 分数下限。
        min_distance: 抑制半径（像素）：两个峰的中心距离小于它时只保留高分者。
        max_peaks: 最多返回几个。

    Returns:
        ``[(x, y, score), ...]``，按分数从高到低。坐标为模板左上角。
    """
    scores = np.asarray(score_map, dtype=np.float64)
    if scores.size == 0:
        return []

    flat_order = np.argsort(scores.ravel())[::-1]
    h, w = scores.shape
    taken: list[tuple[int, int, float]] = []
    # 用一个"已被抑制"的掩码，避免反复遍历已选点
    suppressed = np.zeros((h, w), dtype=bool)

    for idx in flat_order:
        y, x = divmod(int(idx), w)
        s = float(scores[y, x])
        if s < threshold:
            break  # 已按降序排列，后面的都不会更高
        if suppressed[y, x]:
            continue
        taken.append((x, y, s))
        if max_peaks is not None and len(taken) >= max_peaks:
            break
        # 抑制邻域
        y0, y1 = max(y - min_distance, 0), min(y + min_distance + 1, h)
        x0, x1 = max(x - min_distance, 0), min(x + min_distance + 1, w)
        suppressed[y0:y1, x0:x1] = True

    return taken


# --------------------------------------------------------------------------- #
# 3. 一站式接口
# --------------------------------------------------------------------------- #
def match_template(
    image: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.7,
    min_distance: int = 5,
    max_peaks: int | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """单尺度模板匹配。

    Args:
        image: 待搜索图像（灰度）。
        template: 模板。
        threshold: NCC 分数下限。
        min_distance: 峰值抑制半径。
        max_peaks: 最多返回几个匹配。

    Returns:
        ``[(x1, y1, x2, y2, score), ...]``，按分数降序。
    """
    score = ncc_map(image, template)
    th, tw = np.asarray(template).shape
    peaks = find_peaks(score, threshold=threshold, min_distance=min_distance, max_peaks=max_peaks)
    return [(float(x), float(y), float(x + tw), float(y + th), float(s)) for x, y, s in peaks]


def match_template_multiscale(
    image: np.ndarray,
    template: np.ndarray,
    scales: tuple[float, ...] = (0.75, 1.0, 1.25),
    threshold: float = 0.7,
    min_distance: int = 5,
    max_peaks: int | None = None,
) -> list[tuple[float, float, float, float, float, float]]:
    """多尺度模板匹配：模板缩放后再匹配，最后把坐标映射回原图。

    单尺度匹配只对**尺寸一致**的目标有效——工业检测里相机距离稍有变化，
    目标像素尺寸就会变十几个百分点，NCC 分数随之掉下来。多尺度是把模板
    按比率重采样后各跑一次，取全尺度上的最优。

    Args:
        image: 待搜索图像。
        template: 模板。
        scales: 模板缩放比率集合，1.0 为原尺寸。
        threshold: 分数下限（作用在缩放后的响应图上）。
        min_distance: 抑制半径（原图坐标）。
        max_peaks: 最多返回几个。

    Returns:
        ``[(x1, y1, x2, y2, score, scale), ...]``，坐标已映射回原图，
        按分数降序。
    """
    img = np.asarray(image, dtype=np.float64)
    tpl0 = np.asarray(template, dtype=np.float64)
    h, w = img.shape
    merged: list[tuple[float, float, float, float, float, float]] = []

    for scale in scales:
        th = max(2, int(round(tpl0.shape[0] * scale)))
        tw = max(2, int(round(tpl0.shape[1] * scale)))
        if th > h or tw > w:
            continue
        tpl = _resize_bilinear(tpl0, (th, tw))
        score = ncc_map(img, tpl)
        for x, y, s in find_peaks(score, threshold=threshold, min_distance=min_distance):
            merged.append((float(x), float(y), float(x + tw), float(y + th), float(s), float(scale)))

    # 跨尺度合并：同一位置的多个尺度只保留分数最高的那个
    merged.sort(key=lambda r: -r[4])
    kept: list[tuple[float, float, float, float, float, float]] = []
    for cand in merged:
        cx, cy = (cand[0] + cand[2]) / 2.0, (cand[1] + cand[3]) / 2.0
        if any(
            abs(cx - (k[0] + k[2]) / 2.0) <= min_distance and abs(cy - (k[1] + k[3]) / 2.0) <= min_distance
            for k in kept
        ):
            continue
        kept.append(cand)
        if max_peaks is not None and len(kept) >= max_peaks:
            break
    return kept


def _resize_bilinear(image: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """双线性重采样（模板缩放用，不引入额外依赖）。

    反算采样坐标（``inverse mapping``）而不是把源像素推过去，这样输出每个
    像素都一定有值，不会出现空洞。
    """
    src = np.asarray(image, dtype=np.float64)
    oh, ow = out_shape
    sh, sw = src.shape

    # 目标像素中心映射回源坐标（align_corners=False 的约定）
    ys = (np.arange(oh) + 0.5) * (sh / oh) - 0.5
    xs = (np.arange(ow) + 0.5) * (sw / ow) - 0.5
    ys = np.clip(ys, 0, sh - 1)
    xs = np.clip(xs, 0, sw - 1)

    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    top = src[y0][:, x0] * (1 - wx) + src[y0][:, x1] * wx
    bottom = src[y1][:, x0] * (1 - wx) + src[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy
