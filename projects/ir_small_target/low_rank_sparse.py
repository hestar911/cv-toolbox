"""低秩稀疏红外小目标检测：IPI（Gao 2013）与局部先验加权 IPI，纯 NumPy。

与局部对比度 / 顶帽方法的假设根本不同：
    顶帽与 LCM/MPCM/RLCM 把"小目标"定义为**局部灰度/对比度异常**；
    IPI（Infrared Patch-Image，Gao C et al., IET Image Processing 7(5): 519-530, 2013）
    把整幅图看成"**低秩背景 + 稀疏目标**"的叠加，用矩阵恢复把两者分离。

构造 patch-image：用 ``p×p`` 滑窗（步长 ``stride``）把图像切成 N 个补丁，
每个补丁拉直成 ``p²`` 维列向量，得到 ``D ∈ R^{p²×N}``。平滑/自相似的云层、
天空背景在补丁空间里高度冗余 → ``B`` 近似低秩；小目标只影响少数几个补丁的
少数像素 → ``T`` 稀疏。于是求解经典 RPCA：

.. code-block:: text

    min_{B,T}  ‖B‖_* + λ‖W ⊙ T‖_1   s.t.  D = B + T

其中 ``‖·‖_*`` 为核范数（奇异值之和），``λ = 1/√max(p², N)``，
``W`` 为逐列（逐补丁）权重：``W=1`` 即原始 IPI；若用局部对比度显著图给出
``w_j = 1/(1 + α·z_j)``（目标处对比度高 → 权重小 → 少收缩，云边对比度低 →
权重大 → 多压制），就得到**局部先验加权 IPI**（WIPI / PSTNN 等后续工作的共同思路）。

用不精确增广拉格朗日（IALM，Candès et al. 2011）求解：

.. code-block:: text

    B^{k+1} = SVT_{1/μ}(D − T^k + Y^k/μ)
    T^{k+1} = soft_{λW/μ}(D − B^{k+1} + Y^k/μ)
    Y^{k+1} = Y^k + μ(D − B^{k+1} − T^{k+1}),   μ ← ρμ

``SVT_τ`` 是奇异值软阈值，``soft_τ`` 是逐元素软阈值。为避免 0~255 与 0~1
图像量纲影响 μ 与收敛判据，先在 ``‖D‖_F`` 归一化后求解，再把 ``B,T`` 还原。
最后把稀疏矩阵 ``T`` 折回原图得到显著图（重叠区域取均值或最大值），交给
:func:`projects.ir_small_target.detector.detect` 的统一后处理。

计算复杂度：每轮 SVD 约 ``O(p⁴·N)``（``p² ≪ N`` 时用经济型 SVD），因此
``p`` 与 ``stride`` 是精度/速度的主要旋钮。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from projects.ir_small_target.detector import detect
from projects.ir_small_target.patch_contrast import rlcm_map

__all__ = [
    "patch_image",
    "fold_patches",
    "local_prior_weights",
    "ipi_decompose",
    "ipi_map",
    "detect_ipi",
]


# --------------------------------------------------------------------------- #
# patch-image 构造与折叠
# --------------------------------------------------------------------------- #
def _patch_geometry(shape: tuple[int, int], patch_size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """生成所有补丁左上角坐标 ``(y0, x0)`` 与对应中心坐标 ``(cy, cx)``。"""
    h, w = shape
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size 必须是正奇数")
    if patch_size > min(h, w):
        raise ValueError("patch_size 不能超过图像短边")
    if stride < 1:
        raise ValueError("stride 必须为正整数")
    ys = np.arange(0, h - patch_size + 1, stride)
    xs = np.arange(0, w - patch_size + 1, stride)
    y0, x0 = np.meshgrid(ys, xs, indexing="ij")
    top = np.stack([y0.ravel(), x0.ravel()], axis=1)
    half = patch_size // 2
    return top, top + half


def patch_image(
    image: np.ndarray,
    patch_size: int = 5,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """把灰度图重排成 patch-image 矩阵 ``D ∈ R^{p²×N}``。

    用 ``sliding_window_view`` 取无拷贝视图，再按步长切片并转置为"列 = 补丁"。

    Args:
        image: ``(H, W)`` 单通道灰度图。
        patch_size: 补丁边长 ``p``（奇数）。
        stride: 滑窗步长；``1`` 为原论文全覆盖，``>1`` 用于加速。

    Returns:
        ``(D, centers)``：``D`` 形状 ``(p², N)``；``centers`` 形状 ``(N, 2)``，
        每行是对应补丁中心 ``(cy, cx)``，便于按中心索引局部先验权重。
    """
    img = np.asarray(image, dtype=np.float64)
    top, centers = _patch_geometry(img.shape, patch_size, stride)
    # (H', W', p, p) 的滑窗视图，无内存复制
    windows = np.lib.stride_tricks.sliding_window_view(img, (patch_size, patch_size))
    sampled = windows[top[:, 0], top[:, 1]]  # (N, p, p)
    # 每个补丁拉直成列：转置后 (p², N)
    d = sampled.reshape(len(top), -1).T.copy()
    return d, centers


def fold_patches(
    patches: np.ndarray,
    shape: tuple[int, int],
    patch_size: int,
    stride: int = 1,
    mode: str = "mean",
) -> np.ndarray:
    """把 ``p²×N`` 的补丁矩阵折回 ``(H, W)`` 图像（重叠区域均值或最大值）。

    通过扁平下标 + ``np.bincount`` 全向量化累加，避免 N 次 Python 切片循环；
    ``"max"`` 模式用 ``np.maximum.at`` 逐个补丁像素取最大。

    Args:
        patches: ``(p², N)`` 补丁矩阵（如 IPI 的稀疏分量 ``T``）。
        shape: 目标图像尺寸 ``(H, W)``。
        patch_size: 构造时使用的补丁边长（奇数）。
        stride: 构造时使用的步长。
        mode: ``"mean"``（重叠取均值，忠实反投影）或 ``"max"``（保留峰值，
            对小目标更友好）。

    Returns:
        ``(H, W)`` 折叠后的显著图。
    """
    p = patches.shape[0]
    if p != patch_size * patch_size and p != patch_size ** 2:
        raise ValueError("patches 第一维必须等于 patch_size²")
    top, _ = _patch_geometry(shape, patch_size, stride)
    n = len(top)
    if patches.shape[1] != n:
        raise ValueError(f"补丁数 {patches.shape[1]} 与几何 {n} 不一致")
    h, w = shape
    # (N, p, p) 每个补丁像素在整图中的扁平下标
    yy = top[:, 0][:, None, None] + np.arange(patch_size)[None, :, None]
    xx = top[:, 1][:, None, None] + np.arange(patch_size)[None, None, :]
    flat_idx = (yy * w + xx).ravel()
    vals = patches.T.reshape(n, patch_size, patch_size).ravel()
    if mode == "mean":
        total = np.bincount(flat_idx, weights=vals, minlength=h * w)
        count = np.bincount(flat_idx, minlength=h * w).astype(np.float64)
        out = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        return out.reshape(h, w)
    if mode == "max":
        acc = np.full(h * w, -np.inf, dtype=np.float64)
        np.maximum.at(acc, flat_idx, vals)
        return np.maximum(acc, 0.0).reshape(h, w)
    raise ValueError(f"未知折叠模式 {mode!r}，可选 'mean' / 'max'")


def local_prior_weights(
    image: np.ndarray,
    patch_size: int = 5,
    stride: int = 1,
    strength: float = 5.0,
    prior: str = "contrast",
) -> np.ndarray:
    """按补丁中心计算逐列稀疏惩罚权重 ``w_j``（越小越不收缩该补丁的目标）。

    ``"contrast"``：用 RLCM 局部对比度显著图做先验。真目标处对比度强 →
    ``w_j ≈ 1/(1+strength·cap)`` 很小，稀疏分量得以保留；云层/边缘处对比度弱
    但灰度起伏大 → ``w_j ≈ 1``，被正常收缩掉。最后把权重缩放到均值 1，
    使 ``λ`` 仍保持标准 RPCA 的量级含义。

    Args:
        image: 单通道灰度图。
        patch_size / stride: 补丁几何，用于定位中心。
        strength: 先验强度；``0`` 退化为常数权重 1。
        prior: ``"contrast"``（RLCM 先验）或 ``"none"``（全 1）。

    Returns:
        ``(N,)`` 非负权重向量，与 :func:`patch_image` 的列顺序一致。
    """
    _, centers = _patch_geometry(np.asarray(image).shape, patch_size, stride)
    n = len(centers)
    if prior == "none" or strength == 0.0:
        return np.ones(n, dtype=np.float64)
    if prior != "contrast":
        raise ValueError(f"未知先验类型 {prior!r}，可选 'contrast' / 'none'")

    sal = rlcm_map(image)
    med = float(np.median(sal))
    scale = max(float(np.quantile(sal, 0.995)) - med, 1e-9)
    z = np.clip((sal - med) / scale, 0.0, 10.0)
    # 只取每个补丁中心处的对比度强度
    zc = z[centers[:, 0], centers[:, 1]]
    w = 1.0 / (1.0 + float(strength) * zc)
    return w / max(float(w.mean()), 1e-9)


# --------------------------------------------------------------------------- #
# IALM 求解低秩 + 稀疏分解
# --------------------------------------------------------------------------- #
def _svt(matrix: np.ndarray, tau: float) -> np.ndarray:
    """奇异值软阈值 ``SVT_τ(X) = U·max(s−τ,0)·Vᵀ``（经济型 SVD）。"""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    shrunk = np.maximum(s - tau, 0.0)
    # 只保留非零奇异值对应的分量，省一次大矩阵乘法
    keep = shrunk > 0.0
    if not keep.any():
        return np.zeros_like(matrix)
    return (u[:, keep] * shrunk[keep]) @ vt[keep]


def ipi_decompose(
    d: np.ndarray,
    lam: float | None = None,
    mu: float = 1.25,
    rho: float = 1.5,
    max_iter: int = 30,
    tol: float = 1e-5,
    column_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """用 IALM 求解 ``min ‖B‖_* + λ‖W⊙T‖_1 s.t. D = B + T``。

    先把 ``D`` 除以 Frobenius 范数做无量纲化，使 ``mu``、``tol`` 与图像灰度
    范围无关；收敛后把 ``B,T`` 乘回原尺度。

    Args:
        d: ``(p², N)`` patch-image 矩阵。
        lam: 稀疏惩罚系数；``None`` 时取标准 RPCA 值 ``1/√max(p²,N)``。
        mu: 初始惩罚因子（归一化后默认 1.25）。
        rho: 每轮 ``μ`` 的放大倍数，默认 1.5。
        max_iter: 最大迭代轮数。
        tol: 相对重构误差 ``‖D−B−T‖_F/‖D‖_F`` 收敛阈值。
        column_weights: ``(N,)`` 逐列权重（广播到每列的 p² 行）。

    Returns:
        ``(B, T, info)``：低秩背景、稀疏目标（与 ``d`` 同形状），
        ``info`` 含 ``iterations``、``rel_error``、``lambda``。
    """
    mat = np.asarray(d, dtype=np.float64)
    d1, d2 = mat.shape
    scale = float(np.linalg.norm(mat))
    if scale < 1e-12:
        zeros = np.zeros_like(mat)
        return zeros.copy(), zeros.copy(), {"iterations": 0, "rel_error": 0.0, "lambda": lam or 0.0}
    lam_val = 1.0 / np.sqrt(max(d1, d2)) if lam is None else float(lam)
    w = np.ones(d2, dtype=np.float64) if column_weights is None else np.asarray(column_weights, dtype=np.float64)
    if w.shape != (d2,):
        raise ValueError(f"column_weights 形状应为 ({d2},)，得到 {w.shape}")
    if np.any(w < 0.0):
        raise ValueError("column_weights 必须非负")

    dn = mat / scale
    y = np.zeros_like(dn)
    b = np.zeros_like(dn)
    t = np.zeros_like(dn)
    mu_val = float(mu)
    rel_err = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        b = _svt(dn - t + y / mu_val, 1.0 / mu_val)
        z = dn - b + y / mu_val
        thresh = (lam_val * w)[None, :] / mu_val
        t = np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)
        rel_err = float(np.linalg.norm(dn - b - t) / 1.0)  # dn 的 Frobenius 范数=1
        y += mu_val * (dn - b - t)
        mu_val *= rho
        if rel_err < tol:
            break
    return b * scale, t * scale, {"iterations": it, "rel_error": rel_err, "lambda": lam_val}


# --------------------------------------------------------------------------- #
# 端到端显著图与检测
# --------------------------------------------------------------------------- #
def ipi_map(
    image: np.ndarray,
    patch_size: int = 5,
    stride: int = 2,
    lam: float | None = None,
    max_iter: int = 15,
    tol: float = 1e-4,
    rho: float = 1.5,
    prior: str = "contrast",
    prior_strength: float = 3.0,
    fold_mode: str = "mean",
) -> tuple[np.ndarray, dict]:
    """IPI / 局部先验加权 IPI 显著图。

    Args:
        image: 单通道灰度图。
        patch_size: 补丁边长（奇数，默认 5；大目标可取 7 或 9）。
        stride: 滑窗步长，默认 2（相对 stride=1 提速约 4 倍，精度损失很小）。
        lam: 稀疏惩罚；``None`` 用标准 ``1/√max(p²,N)``。
        max_iter / tol / rho: IALM 迭代控制。
        prior: ``"contrast"``（RLCM 局部对比度加权，默认）/ ``"none"``（原始 IPI）。
        prior_strength: 先验权重强度（仅 ``prior="contrast"`` 生效；
            三数据集 80 张子集扫描表明 3.0 在 Pd/Fa 上比 8.0 更均衡）。
        fold_mode: ``"mean"`` / ``"max"``，见 :func:`fold_patches`。

    Returns:
        ``(saliency, info)``：非负显著图与求解信息字典。
    """
    d, _ = patch_image(image, patch_size=patch_size, stride=stride)
    w = local_prior_weights(
        image, patch_size=patch_size, stride=stride,
        strength=prior_strength, prior=prior,
    )
    _, t, info = ipi_decompose(
        d, lam=lam, max_iter=max_iter, tol=tol, rho=rho, column_weights=w,
    )
    folded = fold_patches(t, np.asarray(image).shape, patch_size, stride, mode=fold_mode)
    # 目标为亮异常，取正部作为显著图；暗目标可将 signed=True 另作处理
    return np.maximum(folded, 0.0), info


def detect_ipi(
    image: np.ndarray,
    k: float = 12.0,
    min_area: int = 4,
    max_area: int = 655,
    threshold: str = "std",
    **ipi_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """IPI 显著图 + 与顶帽完全相同的后处理出框。

    Args:
        image: 单通道灰度图。
        k: 阈值系数 ``mean + k·std``（真实数据用 ``"std"``）。
        min_area / max_area: 连通域面积上下界。
        threshold: ``"std"`` 或 ``"mad"``。
        **ipi_kwargs: 透传给 :func:`ipi_map`。

    Returns:
        ``(boxes, scores)``，与 :func:`detect` 同口径。
    """
    saliency, _ = ipi_map(image, **ipi_kwargs)
    return detect(
        image, k=k, min_area=min_area, max_area=max_area,
        threshold=threshold, response=saliency,
    )
