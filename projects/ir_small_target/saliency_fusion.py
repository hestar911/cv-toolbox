"""多算子显著图归一化加权融合（顶帽 + MPCM + RLCM + LCM，纯 NumPy）。

动机来自三真实数据集的实测互补性（见 ``results/local_contrast_results.md``）：

.. code-block:: text

    数据集        顶帽(size=11,k=8)      MPCM(k=8)          RLCM(k=8)
    NUAA-SIRST    Pd 98.49 / Fa 0.50    95.32 / 0.58       92.30 / 0.63
    IRSTD-1k      Pd 84.85 / Fa 13.21   89.56 / 14.71      92.26 / 5.75
    NUDT-SIRST    Pd 66.67 / Fa 1.83    79.68 / 6.64       86.46 / 2.54

    顶帽在平滑天空/海面背景上定位精度最高（NUAA IoU 53.56），RLCM 在复杂云杂波
    与弱小目标上检出最强（IRSTD-1k / NUDT 的 Pd 与 Fa 双优），二者失误区域并不
    重合。把它们的显著图**先归一化到可比量纲、再线性加权求和**，可以构造一种
    "共识检测器"：

    真实目标在多个算子上同时凸起 → 加权和叠加 → 稳过阈值；
    单算子误报（如顶帽的单像素热噪声、MPCM 的云边残差）只在一路凸起 →
    被 ``mean + k·std`` 的融合阈值压下去。

关键设计是**归一化**：LCM 的绝对量级随背景灰度走，RLCM 多数像素严格为 0、
只留少数尖峰，MPCM 是差值平方量纲，顶帽是灰度差量纲——直接相加等于让量级最大
的算子独占话语权。这里提供四种把各路响应映射到"背景≈0、典型起伏≈1"的归一化：

* ``"std"``：``(S − μ) / σ``，经典 z-score，受少数极亮目标影响较大；
* ``"mad"``：``(S − median) / (1.4826·MAD)``，抗尖峰，但 RLCM 这类稀疏图
  MAD=0，需回退到正响应尺度；
* ``"quantile"``：``(S − median) / (q_{0.995} − median)``，用高分位数做尺度，
  既不被目标尖峰带偏、也不会在稀疏图上退化（默认）；
* ``"minmax"``：``(S − min) / (max − min)``，最简单，但对单像素极值敏感。

裁剪掉负偏离（``clip(·, 0, cap)``）后按权重相加，再由
:func:`projects.ir_small_target.detector.detect` 的统一后处理出框，保证与顶帽、
LCM/MPCM/RLCM 完全公平可比。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from projects.ir_small_target.detector import (
    detect,
    white_tophat,
    white_tophat_multiscale,
)
from projects.ir_small_target.patch_contrast import (
    _DEFAULT_RLCM_SCALES,
    lcm_map,
    mpcm_map,
    rlcm_map,
)

__all__ = [
    "normalize_saliency",
    "build_saliency_maps",
    "fuse_saliency",
    "detect_fused",
]

# 默认融合成员与权重：顶帽（定位准）与 RLCM（复杂背景检出高）为主，MPCM 为辅。
# LCM 单算子虚警极高，默认不纳入，但保留为可选成员供消融对照。
DEFAULT_METHODS: tuple[str, ...] = ("tophat", "mpcm", "rlcm")
DEFAULT_WEIGHTS: dict[str, float] = {"tophat": 1.0, "mpcm": 0.5, "rlcm": 1.0}


def normalize_saliency(
    response: np.ndarray,
    mode: str = "quantile",
    cap: float | None = 20.0,
    eps: float = 1e-9,
) -> np.ndarray:
    """把单路显著图映射到非负、量纲可比的归一化响应。

    所有模式都先减去分布中心（中位数或均值），再除以该图的"典型起伏尺度"，
    最后截断负值为 0（低于背景中心的波动没有目标语义），并按 ``cap`` 限幅
    以防某一个算子的极端尖峰在求和时独大。

    Args:
        response: ``(H, W)`` 单路显著图。
        mode: ``"std"`` / ``"mad"`` / ``"quantile"`` / ``"minmax"``。
        cap: 归一化后的上限；``None`` 表示不限幅。
        eps: 尺度分母下界，防止常数图除零。

    Returns:
        与输入同形状的归一化非负显著图；常数图返回全零。

    Raises:
        ValueError: 未知的 ``mode``。
    """
    s = np.asarray(response, dtype=np.float64)
    if mode == "std":
        center = float(s.mean())
        scale = float(s.std())
    elif mode == "mad":
        center = float(np.median(s))
        mad = float(np.median(np.abs(s - center)))
        scale = 1.4826 * mad
        # 稀疏图（如 RLCM 多数像素为 0）的 MAD 恒为 0，回退到整体 std，
        # 否则分母会触发 eps 下界，把所有响应放大成无意义的巨大数值
        if scale < eps:
            scale = float(s.std())
    elif mode == "quantile":
        center = float(np.median(s))
        # 99.5% 分位数代表"显著但非极端"的起伏，既抗目标尖峰又适用于稀疏图
        scale = float(np.quantile(s, 0.995) - center)
        # 当亮斑占比 <0.5%（极少目标/纯合成尖峰图）时高分位数等于中位数，
        # 回退到整体 std，避免除以 eps 把单像素噪声放大到 1e9 量级
        if scale < eps:
            scale = float(s.std())
    elif mode == "minmax":
        smin, smax = float(s.min()), float(s.max())
        center = smin
        scale = smax - smin
    else:
        raise ValueError(f"未知归一化模式 {mode!r}，可选 'std' / 'mad' / 'quantile' / 'minmax'")

    out = np.clip((s - center) / max(scale, eps), 0.0, None)
    if cap is not None:
        out = np.minimum(out, float(cap))
    return out


def build_saliency_maps(
    image: np.ndarray,
    methods: Sequence[str] = DEFAULT_METHODS,
    tophat_size: int = 11,
    tophat_sizes: Sequence[int] | None = None,
    patch_size: int = 3,
    patch_sizes: Sequence[int] = (3, 5, 7, 9),
    rlcm_scales: Sequence[tuple[int, int, int]] = _DEFAULT_RLCM_SCALES,
) -> dict[str, np.ndarray]:
    """按给定算子列表分别计算原始显著图（不做归一化）。

    把"计算"与"归一化融合"拆开有两个用处：一是可以对同一批图缓存原始响应后
    快速扫描不同的归一化/权重组合；二是方便单独查看各算子的响应对比。

    Args:
        image: 单通道灰度图。
        methods: 算子名序列，可选 ``"tophat"`` / ``"lcm"`` / ``"mpcm"`` / ``"rlcm"``。
        tophat_size: 单尺度顶帽结构元边长。
        tophat_sizes: 给定则改用多尺度顶帽（逐像素取最大）。
        patch_size: LCM 子块边长（奇数）。
        patch_sizes: MPCM 多尺度子块边长序列。
        rlcm_scales: RLCM 多尺度 ``(cell, K₁, K₂)`` 序列。

    Returns:
        ``{方法名: (H, W) 显著图}``，键顺序与 ``methods`` 一致。
    """
    img = np.asarray(image, dtype=np.float64)
    maps: dict[str, np.ndarray] = {}
    for name in methods:
        if name == "tophat":
            maps[name] = (
                white_tophat_multiscale(img, tophat_sizes)
                if tophat_sizes is not None
                else white_tophat(img, tophat_size)
            )
        elif name == "lcm":
            maps[name] = lcm_map(img, patch_size=patch_size)
        elif name == "mpcm":
            maps[name] = mpcm_map(img, patch_sizes=patch_sizes)
        elif name == "rlcm":
            maps[name] = rlcm_map(img, scales=rlcm_scales)
        else:
            raise ValueError(f"未知显著图算子 {name!r}，可选 tophat / lcm / mpcm / rlcm")
    return maps


def fuse_saliency(
    image: np.ndarray | None = None,
    maps: Mapping[str, np.ndarray] | None = None,
    methods: Sequence[str] = DEFAULT_METHODS,
    weights: Mapping[str, float] | Sequence[float] | None = None,
    norm: str = "quantile",
    cap: float | None = 20.0,
    tophat_size: int = 11,
    tophat_sizes: Sequence[int] | None = None,
    patch_size: int = 3,
    patch_sizes: Sequence[int] = (3, 5, 7, 9),
    rlcm_scales: Sequence[tuple[int, int, int]] = _DEFAULT_RLCM_SCALES,
) -> np.ndarray:
    """归一化后按权重融合多路显著图。

    支持两种输入：直接传 ``image``（内部调用 :func:`build_saliency_maps`），
    或传已算好的 ``maps``（避免重复计算，便于参数扫描）。权重既可以按方法名
    给字典，也可以按 ``methods`` 顺序给等长序列；``None`` 时用
    :data:`DEFAULT_WEIGHTS`，未列出的成员补 1.0。

    Args:
        image: 单通道灰度图；与 ``maps`` 至少提供一个。
        maps: 预计算的 ``{方法名: 显著图}``。
        methods: 参与融合的算子名序列。
        weights: 各算子权重（非负数）。
        norm: 归一化模式，见 :func:`normalize_saliency`。
        cap: 单路归一化上限，防极端尖峰主导。
        其余参数: 透传给 :func:`build_saliency_maps`。

    Returns:
        ``(H, W)`` 融合显著图（非负）。

    Raises:
        ValueError: 输入缺失、权重形状不匹配或存在负权重。
    """
    if image is None and maps is None:
        raise ValueError("image 与 maps 不能同时为 None")
    if not methods:
        raise ValueError("methods 不能为空")
    src = maps if maps is not None else build_saliency_maps(
        image,  # type: ignore[arg-type]
        methods=methods,
        tophat_size=tophat_size,
        tophat_sizes=tophat_sizes,
        patch_size=patch_size,
        patch_sizes=patch_sizes,
        rlcm_scales=rlcm_scales,
    )
    missing = [m for m in methods if m not in src]
    if missing:
        raise ValueError(f"maps 缺少算子 {missing}")

    if weights is None:
        w_list = [float(DEFAULT_WEIGHTS.get(m, 1.0)) for m in methods]
    elif isinstance(weights, Mapping):
        w_list = [float(weights.get(m, 1.0)) for m in methods]
    else:
        w_seq = list(weights)
        if len(w_seq) != len(methods):
            raise ValueError(f"权重长度 {len(w_seq)} 与方法数 {len(methods)} 不一致")
        w_list = [float(v) for v in w_seq]
    if any(w < 0.0 for w in w_list):
        raise ValueError("融合权重必须非负")

    fused: np.ndarray | None = None
    shape = np.asarray(src[methods[0]], dtype=np.float64).shape
    for name, w in zip(methods, w_list):
        normed = normalize_saliency(src[name], mode=norm, cap=cap)
        if normed.shape != shape:
            raise ValueError(f"算子 {name!r} 的显著图形状 {normed.shape} 与 {shape} 不一致")
        if w == 0.0:
            continue
        fused = w * normed if fused is None else fused + w * normed
    return np.zeros(shape, dtype=np.float64) if fused is None else fused


def detect_fused(
    image: np.ndarray,
    k: float = 10.0,
    min_area: int = 4,
    max_area: int = 655,
    threshold: str = "std",
    maps: Mapping[str, np.ndarray] | None = None,
    **fusion_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """融合显著图 + 统一自适应阈值 + 连通域面积过滤的完整检测器。

    后处理完全复用 :func:`projects.ir_small_target.detector.detect`，因此与顶帽、
    LCM/MPCM/RLCM 是同口径比较，差异只来自显著图。

    Args:
        image: 单通道灰度图。
        k: 阈值系数 ``thresh = mean + k·std``。三真实数据集统一扫描表明
            ``k=10`` 在 Pd / Fa / F1 / IoU 上最均衡（``k=8`` 偏松、
            ``k=12`` 偏严），故默认值取 10.0。
        min_area / max_area: 连通域面积上下界（像素）。
        threshold: ``"std"`` 或 ``"mad"``。
        maps: 预计算显著图（可选，便于缓存加速）。
        **fusion_kwargs: 透传给 :func:`fuse_saliency`。

    Returns:
        ``(boxes, scores)``，与 :func:`detect` 同口径。
    """
    fused = fuse_saliency(image, maps=maps, **fusion_kwargs)
    return detect(
        image, k=k, min_area=min_area, max_area=max_area,
        threshold=threshold, response=fused,
    )
