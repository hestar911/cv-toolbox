"""经典局部对比度显著图：LCM（Chen 2014）与 MPCM（Wei 2016），纯 NumPy。

与 :mod:`projects.ir_small_target.detector` 的灰度顶帽互补：
    顶帽只利用"目标比结构元小、背景比结构元大"的**尺度差异**；局部对比度
    则利用"目标比周围 8 个方向的局部背景都突出"的**空间邻域差异**，对尺度
    相近但对比明显的弱目标更敏感，且 MPCM 的相对方向配对能主动压掉单向
    亮背景边缘（云边、海天线）带来的虚警。

两个方法的统一窗口结构：把以像素 ``(y,x)`` 为中心的 ``3×3×k`` 大窗切成
9 个互不重叠的 ``k×k`` 子块，中间是目标块 T，周围 8 块是背景块 B₁…B₈：

.. code-block:: text

    B1  B2  B3
    B4  T   B5
    B6  B7  B8

**LCM**（Chen C L P et al., IEEE TGRS 52(1): 574-581, 2014）：
    设 ``L₀ = max(T)`` 为目标块最大灰度，``m_i = mean(B_i)`` 为 8 个背景块
    均值，先算各方向比值 ``c_i = L₀ / m_i``，再取

    ``C = min_i (L₀ · c_i) = L₀² / max_i m_i``  （当 ``L₀ > max_i m_i``，否则 0）

    取 ``min`` 意味着**最暗的那个方向**也要比目标暗，目标才被增强；等价于
    要求中心亮于全部 8 邻域。它只适用于亮目标，且单像素高亮噪声容易触发。

**MPCM**（Wei Y T, You X G, Li H, Pattern Recognition 58: 216-226, 2016）：
    先用 ``3×3`` 均值滤波抑噪，再在多个子块尺度 ``k`` 上计算中心块均值
    ``m_T`` 与 8 邻域块均值 ``m_{B_i}``，差值 ``d_i = m_T − m_{B_i}``，
    把相对方向（NW–SE、N–S、NE–SW、W–E）配成 4 对相乘：

    ``D_i = d_i · d_{i+4}``,  ``PCM_k = max(0, min_{i=1..4} D_i)``,
    ``MPCM = max_k PCM_k``

    相对方向相乘的关键是**抑制单向背景边缘**：若中心落在一条亮云边上，
    一侧 ``d_i > 0`` 而相对侧 ``d_{i+4} < 0``，乘积为负，被截断为 0；
    只有孤立小目标（或暗目标，此时两个差值同为负、乘积仍为正）才在四对
    方向上一致响应。多尺度取最大以覆盖未知的目标尺寸。

全部用积分图 ``_box_mean``（O(1) 窗口均值）与可分离 ``_max_filter`` 实现，
8 个邻域块由中心块均值图平移 ``k`` 像素得到，**不重复计算积分图**。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from projects.ir_small_target.detector import (
    _box_mean,
    _max_filter,
    detect,
)

__all__ = [
    "lcm_map",
    "mpcm_map",
    "detect_contrast",
    "scr_gain",
]


# 8 个邻域块相对中心块的方向 (dy, dx)，按顺时针从左上开始
_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

# 相对方向配对：NW–SE、N–S、NE–SW、W–E（下标对应 _OFFSETS）
_PAIRS: tuple[tuple[int, int], ...] = ((0, 7), (1, 6), (2, 5), (3, 4))


def _shift_blocks(mean_map: np.ndarray, dy: int, dx: int, step: int) -> np.ndarray:
    """把 ``mean_map`` 按方向 ``(dy,dx)`` 平移一个子块步长 ``step``。

    用途：``mean_map`` 是每个像素处 ``k×k`` 块的均值，平移 ``k`` 像素即得到
    相邻不重叠子块的均值图，无需重新积分。边界用 ``edge`` 复制填充，避免
    零填充在图像四周造出虚假暗边、把贴边目标压掉。

    Args:
        mean_map: ``(H, W)`` 的块均值图。
        dy: 纵向方向，``-1`` 上 / ``0`` 同排 / ``1`` 下。
        dx: 横向方向，``-1`` 左 / ``0`` 同列 / ``1`` 右。
        step: 子块边长 ``k``（等于相邻块中心间距）。

    Returns:
        ``(H, W)`` 平移后的邻域块均值图：``out[y,x] = mean_map[y+dy·step, x+dx·step]``。
    """
    h, w = mean_map.shape
    padded = np.pad(mean_map, step, mode="edge")
    y0 = step + dy * step
    x0 = step + dx * step
    return padded[y0 : y0 + h, x0 : x0 + w]


def _neighbor_means(mean_map: np.ndarray, step: int) -> list[np.ndarray]:
    """按 8 个方向取出中心块周围的背景块均值图。"""
    return [_shift_blocks(mean_map, dy, dx, step) for dy, dx in _OFFSETS]


def lcm_map(image: np.ndarray, patch_size: int = 3) -> np.ndarray:
    """Chen 2014 局部对比度显著图 ``C = L₀² / max_i m_i``（亮目标）。

    Args:
        image: 单通道灰度图（任意数值范围，比值对整体增益不变）。
        patch_size: 子块边长 ``k``（奇数，对应 ``3k×3k`` 滑动窗），默认 3，
            适合 2~5 px 的小目标；目标更大时取 5 或 7。

    Returns:
        ``(H, W)`` 非负显著图；背景与单向亮边缘处为 0，目标处远大于 1。
    """
    img = np.asarray(image, dtype=np.float64)
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size 必须是正奇数")
    # L₀：中心 k×k 块的最大灰度（可分离最大值滤波，O(H·W·2k)）
    l0 = _max_filter(img, patch_size)
    # 中心块均值图平移 k 像素，得到 8 个不重叠背景块的均值
    m_t = _box_mean(img, patch_size)
    m_max = np.maximum.reduce(_neighbor_means(m_t, patch_size))
    # 只保留"中心最大灰度 > 最强背景块均值"的位置；分母加 eps 防除零
    denom = np.maximum(m_max, 1e-9)
    return np.where(l0 > m_max, (l0 * l0) / denom, 0.0)


def mpcm_map(
    image: np.ndarray,
    patch_sizes: Sequence[int] = (3, 5, 7, 9),
    smooth_size: int = 3,
) -> np.ndarray:
    """Wei 2016 多尺度块对比度显著图（亮/暗目标均可，压单向背景边缘）。

    Args:
        image: 单通道灰度图。
        patch_sizes: 子块边长序列，默认 ``(3, 5, 7, 9)``（覆盖 3~9 px 目标）。
        smooth_size: 前置均值滤波边长（奇数），默认 3，用于压单像素噪声。
            Wei 2016 原文用 ``3×3``。

    Returns:
        ``(H, W)`` 非负显著图；各尺度 PCM 逐像素取最大值。
    """
    img = np.asarray(image, dtype=np.float64)
    if smooth_size < 1 or smooth_size % 2 == 0:
        raise ValueError("smooth_size 必须是正奇数")
    if not patch_sizes:
        raise ValueError("patch_sizes 不能为空")
    # 抑噪：积分图 O(1) 均值滤波，避免孤立噪点被放大成虚警
    smoothed = _box_mean(img, smooth_size)
    saliency: np.ndarray | None = None
    for k in patch_sizes:
        if k < 1 or k % 2 == 0:
            raise ValueError(f"patch_sizes 元素必须是正奇数，得到 {k}")
        m_t = _box_mean(smoothed, k)
        diffs = [m_t - nb for nb in _neighbor_means(m_t, k)]
        # 相对方向差值相乘：一侧亮一侧暗 → 乘积为负 → 背景边缘被抑制
        products = [diffs[a] * diffs[b] for a, b in _PAIRS]
        pcm_k = np.clip(np.minimum.reduce(products), 0.0, None)
        saliency = pcm_k if saliency is None else np.maximum(saliency, pcm_k)
    return saliency


def detect_contrast(
    image: np.ndarray,
    method: str = "mpcm",
    k: float = 8.0,
    patch_size: int = 3,
    patch_sizes: Sequence[int] = (3, 5, 7, 9),
    min_area: int = 4,
    max_area: int = 655,
    threshold: str = "std",
) -> tuple[np.ndarray, np.ndarray]:
    """局部对比度显著图 + 自适应阈值 + 连通域面积过滤的完整检测器。

    后处理（阈值策略、8 连通域、外接框、面积过滤、得分）完全复用
    :func:`projects.ir_small_target.detector.detect`，因此与顶帽基线公平可比。

    Args:
        image: 单通道灰度图。
        method: ``"lcm"`` 或 ``"mpcm"``。
        k: 阈值系数 ``thresh = mean + k·std``（真实数据用 ``"std"``）。
        patch_size: LCM 的子块边长。
        patch_sizes: MPCM 的多尺度子块边长序列。
        min_area / max_area: 连通域面积上下界（像素）。
        threshold: ``"std"``（真实数据）或 ``"mad"``（合成高斯噪声）。

    Returns:
        ``(boxes, scores)``，与 :func:`detect` 同口径。
    """
    if method == "lcm":
        response = lcm_map(image, patch_size=patch_size)
    elif method == "mpcm":
        response = mpcm_map(image, patch_sizes=patch_sizes)
    else:
        raise ValueError(f"未知局部对比度方法 {method!r}，可选 'lcm' / 'mpcm'")
    return detect(
        image, k=k, min_area=min_area, max_area=max_area,
        threshold=threshold, response=response,
    )


def scr_gain(
    image: np.ndarray,
    response: np.ndarray,
    gt_boxes: np.ndarray,
    guard: int = 3,
) -> float:
    """信杂比增益 SCRG（dB）= ``20·log10(SCR_out / SCR_in)``。

    用来量化"背景抑制 + 目标增强"的效果，与检测阈值无关：
    对真值框中心取目标块均值，在其外扩 ``guard`` 像素的环带取背景均值与
    标准差，分别算输入图与显著图的 ``SCR = (μ_T − μ_B) / σ_B``。

    Args:
        image: 原始灰度图。
        response: 显著图（LCM / MPCM / 顶帽）。
        gt_boxes: ``(M, 4)`` xyxy 真值框；为空返回 0。
        guard: 目标块与背景环带之间的保护带宽度（像素），防止目标能量泄漏。

    Returns:
        SCRG（dB）；单目标时取该目标值，多目标时取各目标 SCRG 的均值。
    """
    img = np.asarray(image, dtype=np.float64)
    resp = np.asarray(response, dtype=np.float64)
    boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return 0.0
    h, w = img.shape
    gains: list[float] = []
    for x1, y1, x2, y2 in boxes:
        cx, cy = int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))
        tw = max(1, int(round(x2 - x1)))
        th = max(1, int(round(y2 - y1)))
        t_slice = (slice(max(0, cy - th // 2), min(h, cy + th // 2 + 1)),
                   slice(max(0, cx - tw // 2), min(w, cx + tw // 2 + 1)))
        # 外环：大矩形减去内保护矩形（用布尔掩码，避免切片越界）
        yy, xx = np.mgrid[0:h, 0:w]
        inner = ((np.abs(xx - cx) <= tw // 2 + guard) &
                 (np.abs(yy - cy) <= th // 2 + guard))
        outer = ((np.abs(xx - cx) <= 3 * tw + guard) &
                 (np.abs(yy - cy) <= 3 * th + guard) & (~inner))
        if not outer.any():
            continue
        scrs = []
        for arr in (img, resp):
            bg = arr[outer]
            std = float(bg.std())
            if std < 1e-9:
                scrs.append(0.0)
            else:
                scrs.append(float((arr[t_slice].mean() - bg.mean()) / std))
        if scrs[0] > 1e-9 and scrs[1] > 1e-9:
            gains.append(float(20.0 * np.log10(scrs[1] / scrs[0])))
    return float(np.mean(gains)) if gains else 0.0
