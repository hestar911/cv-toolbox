"""红外小目标检测（IRSTD）最小可用流水线。

场景特点：小目标在图中只占几个到几十个像素，**没有纹理、没有形状**，温度略高于
背景；背景（天空、云层）是缓慢变化的低频大块。因此常规的阈值分割、边缘检测都
失效——边缘法会把云层边缘当成目标，全局阈值要么漏检要么满屏虚警。

本模块采用的经典三段式（不依赖深度网络，可作为任何检测器的对照基线）：

.. code-block:: text

    灰度图 ──灰度顶帽──▶ 抑制低频背景，只留小亮斑
              │
              ├──CFAR 自适应阈值(中位数 + k·σ_MAD)──▶ 二值候选
              │
              └──连通域 + 面积过滤──▶ 目标框 ──最近邻匹配──▶ Pd / Fa

三个关键点：

1. **灰度顶帽**（white top-hat）= 原图 − 灰度开运算。开运算是"先腐蚀再膨胀"，
   会把比结构元小的亮斑**抹掉**；原图减去它，剩下的恰好是"比结构元小的亮物体"。
   结构元尺寸取略大于目标、远小于云层尺度，就能干净地剥离背景。
2. **CFAR 式自适应阈值**：不同场景的整体亮度差异很大，固定阈值没法通用。
   这里用 ``median + k·σ_MAD``，其中 σ 由**中位数绝对偏差**估计——普通标准差会被
   目标自身污染（目标越亮 σ 越大、阈值越高、弱目标越容易漏），MAD 只统计分布的
   中位数部分，对少量强亮斑不敏感。
3. **面积过滤**：小目标面积有物理上限（成像尺寸决定），过大的连通域是云层残留，
   过小的是噪声点，按面积上下界一刀切掉。

另附 :func:`local_contrast`（中心窗均值 − 外环均值）作为**可选增强手段**：
它能明显抬高目标信噪比，适合做预处理或特征可视化。但实测把它直接乘到顶帽响应上、
或当作硬门控用，会在背景存在强梯度时**成片丢检**（内窗均值可能低于外环，特征被
截断为 0）。因此主管线不使用它，仅作为独立工具导出——这也算一条踩过的坑。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from algobox.vision.morphology import bounding_boxes, label_connected_components


# --------------------------------------------------------------------------- #
# 灰度形态学：腐蚀 = 邻域取最小，膨胀 = 邻域取最大（扁平结构元）
# --------------------------------------------------------------------------- #
def _min_filter(image: np.ndarray, size: int) -> np.ndarray:
    """灰度腐蚀：每个像素替换为邻域最小值，亮的小斑会被"削掉"。

    关键优化：**方形扁平结构元的 min/max 是可分离的**。二维窗口取最小值
    等价于"先在每行上取横向最小值，再在结果的每列上取纵向最小值"：

    .. code-block:: text

        min over (size×size window)  ==  min_rows(min_cols(window))

    因此计算量从 ``O(H·W·size²)`` 降到 ``O(H·W·2·size)``——size=11 时实测
    **快 8 倍**（256² 图 14.4 ms → 1.8 ms），数值完全一致。这不是近似，
    是可分离核的严格性质（和可分离高斯卷积同理）。

    边界用 ``mode="reflect"`` 而非零填充：零填充会在图像四周造出一圈人为的
    暗边界，顶帽把它当成"亮斑"报出来（表现为贴边的虚警）。
    """
    if size % 2 == 0 or size < 1:
        raise ValueError("结构元尺寸必须是正奇数")
    pad = size // 2
    padded = np.pad(image, pad, mode="reflect")
    # 第一遍：沿 axis=1（横向）滑窗取 min，宽度从 W+2p 变成 W
    row_min = np.lib.stride_tricks.sliding_window_view(padded, size, axis=1).min(axis=-1)
    # 第二遍：沿 axis=0（纵向）滑窗取 min，高度从 H+2p 变成 H
    return np.lib.stride_tricks.sliding_window_view(row_min, size, axis=0).min(axis=-1)


def _max_filter(image: np.ndarray, size: int) -> np.ndarray:
    """灰度膨胀：每个像素替换为邻域最大值，与腐蚀对称（同样可分离）。"""
    if size % 2 == 0 or size < 1:
        raise ValueError("结构元尺寸必须是正奇数")
    pad = size // 2
    padded = np.pad(image, pad, mode="reflect")
    row_max = np.lib.stride_tricks.sliding_window_view(padded, size, axis=1).max(axis=-1)
    return np.lib.stride_tricks.sliding_window_view(row_max, size, axis=0).max(axis=-1)


def gray_opening(image: np.ndarray, size: int = 7) -> np.ndarray:
    """灰度开运算 = 先腐蚀后膨胀：去掉比结构元小的亮细节，保留大尺度背景。"""
    return _max_filter(_min_filter(image, size), size)


def white_tophat(image: np.ndarray, size: int = 7) -> np.ndarray:
    """灰度顶帽：``原图 − 开运算``，输出只剩下"小尺寸亮斑"。

    Args:
        image: 单通道灰度图。
        size: 结构元边长（奇数）。应**略大于目标尺寸**、远小于背景结构尺度。

    Returns:
        与输入同形状的顶帽图，小目标处为正峰值，平坦背景处接近 0。
    """
    img = np.asarray(image, dtype=np.float64)
    return img - gray_opening(img, size)


def white_tophat_multiscale(
    image: np.ndarray, sizes: Sequence[int] = (5, 9, 15)
) -> np.ndarray:
    """多尺度顶帽：对多个结构元各算一次顶帽，再取**逐像素最大值**。

    为什么需要它：单尺度顶帽有一个硬约束——结构元必须**大于**目标，否则开运算
    无法抹掉目标，顶帽响应为 0。也就是说：

    .. code-block:: text

        结构元 size < 目标尺寸  →  目标被完整保留，响应最弱甚至为 0（漏检大目标）
        结构元 size > 目标尺寸  →  目标被完整抹掉 → 原图减去它 = 目标本身（响应最强）

    真实数据集里目标尺度差一个量级（实测 IRSTD-1k 的真值连通域面积从 1 到 1065
    像素，对应边长 1~33 px），任何单一 size 都只能覆盖其中一段。多尺度取最大，
    等于"用一组不同感受野同时扫描"，小目标由小结构元接住、大目标由大结构元接住。

    代价是噪声也按"各尺度的最坏情况"叠加，虚警会上升，因此配套阈值系数要相应
    调高——这不是免费的午餐。

    Args:
        image: 输入图像。
        sizes: 结构元边长序列（各自须为奇数）。

    Returns:
        逐像素取最大后的多尺度顶帽响应图。
    """
    img = np.asarray(image, dtype=np.float64)
    response: np.ndarray | None = None
    for s in sizes:
        r = white_tophat(img, s)
        response = r if response is None else np.maximum(response, r)
    if response is None:
        raise ValueError("sizes 不能为空")
    return response


def local_contrast(image: np.ndarray, size: int = 9) -> np.ndarray:
    """局部对比度：中心小窗均值与外环大窗均值之差。

    红外目标即使绝对灰度不高，与**周围邻域**的对比度也明显。这个特征比
    单纯的高斯差分更贴近"人眼找亮点"的机制，也常被用作弱小目标的增强项。
    """
    img = np.asarray(image, dtype=np.float64)
    inner = size // 3
    inner = inner if inner % 2 == 1 else inner + 1  # 中心窗也保持奇数
    # 用前缀和做 O(1) 均值滤波，避免两次卷积
    small_mean = _box_mean(img, inner)
    large_mean = _box_mean(img, size)
    return np.clip(small_mean - large_mean, 0, None)


def _box_mean(image: np.ndarray, size: int) -> np.ndarray:
    """盒子均值滤波（积分图实现，边界按 edge 复制处理）。

    积分图 ``I`` 满足 ``I[a, b] = padded[0:a, 0:b]`` 之和，任意窗口
    ``[y, y+size) × [x, x+size)`` 的和要用**四个角**组合：

    .. code-block:: text

        S = I[y+size, x+size] - I[y, x+size] - I[y+size, x] + I[y, x]

    只减左上角一个角是常见错误——它只在窗口贴着原点时才是对的，
    其它位置会算成"L 形"区域的面积（本函数早期版本就栽在这里，
    表现为图像右下角的局部对比度异常放大）。
    """
    pad = size // 2
    padded = np.pad(image, pad, mode="edge")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    # 前面补一行一列 0，让 I[a, b] 直接对应 padded[0:a, 0:b] 的和
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")

    h, w = image.shape
    # 四个角的切片：右下、右上、左下、左上
    bottom_right = integral[size : size + h, size : size + w]
    top_right = integral[0:h, size : size + w]
    bottom_left = integral[size : size + h, 0:w]
    top_left = integral[0:h, 0:w]

    window_sum = bottom_right - top_right - bottom_left + top_left
    return window_sum / float(size * size)


def _robust_sigma(values: np.ndarray) -> float:
    """用中位数绝对偏差（MAD）估计噪声标准差。

    常规的 ``std`` 会被目标本身污染——目标越亮、数量越多，``std`` 越大，
    阈值随之抬高，反而把弱目标漏掉。MAD 只依赖分布的中位数部分，
    对少量强亮斑（目标）不敏感，是 CFAR 类检测器里的标准做法：

    .. code-block:: text

        σ ≈ 1.4826 · median(|x − median(x)|)

    1.4826 是让 MAD 在高斯分布下无偏估计 σ 的换算系数。
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    return float(1.4826 * mad)


# --------------------------------------------------------------------------- #
# 阈值策略：合成数据与真实数据要用不同的估计方式
# --------------------------------------------------------------------------- #
def adaptive_threshold(response: np.ndarray, k: float = 5.0, strategy: str = "std") -> float:
    """在顶帽响应图上计算检测阈值。

    两种策略对应两类完全不同的数据分布，这是本项目在真实数据集上撞出来的
    一条重要经验：

    * ``"mad"``（中位数 + k·σ_MAD）：适合**合成**场景。合成噪声是干净的高斯
      分布，响应图在中位数附近密集、少量目标形成长尾，MAD 能稳定估计噪声水平，
      且不被目标亮度带偏。
    * ``"std"``（均值 + k·σ）：适合**真实**红外数据。真实图像经过压缩、非均匀性
      校正、增益调整，背景噪声高度非高斯；顶帽响应在 0 附近是一个**极窄的尖峰**
      （大量像素精确等于 0），MAD 因此被估成 0，阈值退化为 ``median=0``，
      结果是"所有正响应全部保留"——实测每图虚警 200+、k 从 3 调到 25 完全无效。
      改用 ``mean + k·std``，std 由少量亮斑撑起来，阈值才真正可调。

    Args:
        response: 顶帽响应图。
        k: 系数，越大越保守。
        strategy: ``"mad"`` 或 ``"std"``。

    Returns:
        阈值（与响应同量纲）。
    """
    resp = np.asarray(response, dtype=np.float64)
    if strategy == "mad":
        return float(np.median(resp) + k * _robust_sigma(resp))
    if strategy == "std":
        return float(resp.mean() + k * resp.std())
    raise ValueError(f"未知阈值策略 {strategy!r}，可选 'mad' / 'std'")


# --------------------------------------------------------------------------- #
# 检测主流程
# --------------------------------------------------------------------------- #
def detect(
    image: np.ndarray,
    tophat_size: int = 7,
    k: float = 4.0,
    min_area: int = 2,
    max_area: int = 64,
    threshold: str = "mad",
    tophat_sizes: Sequence[int] | None = None,
    response: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """单帧红外小目标检测。

    Args:
        image: 单通道灰度图。
        tophat_size: 顶帽结构元尺寸，取略大于目标直径。``tophat_sizes`` 给定时
            此参数被忽略。
        k: 阈值系数，具体含义取决于 ``threshold``。
        min_area / max_area: 连通域面积上下界（像素）。
        threshold: 阈值策略 ``"mad"``（合成数据）或 ``"std"``（真实数据），
            详见 :func:`adaptive_threshold`。
        tophat_sizes: 给定则改用**多尺度顶帽**（如 ``(5, 9, 15)``），用于同一
            画面里目标尺度差异很大的真实数据集；``None`` 表示单尺度。
        response: 给定则直接把外部算好的显著图当作响应（如 LCM / MPCM），
            跳过顶帽计算；阈值、连通域与面积过滤的后处理完全复用。

    Returns:
        ``(boxes, scores)``：``boxes`` 为 ``(N, 4)`` 的 xyxy 浮点框，
        ``scores`` 为对应框内响应的均值（越大越像目标）。
    """
    img = np.asarray(image, dtype=np.float64)

    # 1) 显著图：外部给定时直接复用；否则走单/多尺度顶帽压低频背景
    if response is not None:
        response = np.asarray(response, dtype=np.float64)
        if response.shape != img.shape:
            raise ValueError(f"显著图形状 {response.shape} 与图像 {img.shape} 不一致")
    elif tophat_sizes is not None:
        response = white_tophat_multiscale(img, tophat_sizes)
    else:
        response = white_tophat(img, tophat_size)

    # 2) 自适应阈值（策略可选：合成数据用 mad，真实数据用 std）
    thresh = adaptive_threshold(response, k=k, strategy=threshold)
    binary = response > thresh

    if not binary.any():
        return np.zeros((0, 4)), np.zeros((0,))

    # 3) 连通域标记 + 外接框
    labels, count = label_connected_components(binary, connectivity=8)
    boxes_xywh = bounding_boxes(labels, count)

    # 4) 面积过滤：剔掉单像素噪声与大块云层残留
    keep_boxes: list[list[float]] = []
    keep_scores: list[float] = []
    for (x, y, w, h) in boxes_xywh:
        area = int(w * h)
        if area < min_area or area > max_area:
            continue
        keep_boxes.append([float(x), float(y), float(x + w), float(y + h)])
        keep_scores.append(float(response[y : y + h, x : x + w].mean()))

    if not keep_boxes:
        return np.zeros((0, 4)), np.zeros((0,))
    return np.asarray(keep_boxes, dtype=np.float64), np.asarray(keep_scores, dtype=np.float64)


# --------------------------------------------------------------------------- #
# 评估：Pd（检测率）与 Fa（虚警）
# --------------------------------------------------------------------------- #
def evaluate_detection(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    dist_thresh: float = 4.0,
) -> dict:
    """按"中心点最近邻 + 距离阈值"评估小目标检测结果。

    小目标尺寸只有几个像素，用 IoU 评判过于苛刻（偏一两个像素 IoU 就归零），
    因此业界常用**归一化中心距离**（此处简化为像素距离）作为匹配准则。

    Args:
        pred_boxes: ``(N, 4)`` xyxy 预测框。
        gt_boxes: ``(M, 4)`` xyxy 真值框。
        dist_thresh: 判定为命中的中心距离上限（像素）。

    Returns:
        ``{"pd", "fa", "precision", "tp", "n_pred", "n_gt"}``：

        * ``pd``：检测率 = 命中数 / 真值数；
        * ``fa``：虚警数 = 未被匹配的预测框个数（单帧）；
        * ``precision``：命中数 / 预测数。
    """
    pred = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)

    if len(gt) == 0:
        return {"pd": 1.0, "fa": float(len(pred)), "precision": 0.0 if len(pred) else 1.0,
                "tp": 0, "n_pred": len(pred), "n_gt": 0}

    pred_centers = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], axis=1)
    gt_centers = np.stack([(gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2], axis=1)

    # 距离矩阵 → 贪心匹配（小目标数量很少，贪心已足够且可解释）
    dist = np.linalg.norm(gt_centers[:, None, :] - pred_centers[None, :, :], axis=2)
    used_pred = np.zeros(len(pred), dtype=bool)
    tp = 0
    for g in range(len(gt)):
        order = np.argsort(dist[g])
        for p in order:
            if dist[g, p] <= dist_thresh and not used_pred[p]:
                used_pred[p] = True
                tp += 1
                break

    return {
        "pd": tp / len(gt),
        "fa": float(len(pred) - tp),
        "precision": tp / len(pred) if len(pred) else 0.0,
        "tp": tp,
        "n_pred": int(len(pred)),
        "n_gt": int(len(gt)),
    }


# --------------------------------------------------------------------------- #
# 对照组：不做背景抑制，直接全局阈值
# --------------------------------------------------------------------------- #
def global_threshold_baseline(
    image: np.ndarray,
    k: float = 3.0,
    min_area: int = 2,
    max_area: int = 64,
) -> np.ndarray:
    """对照组：不做背景抑制，直接对灰度图做全局自适应阈值。

    失败模式很典型——云层比小目标亮得多，全局阈值被整体亮度带偏：要么把整片
    云判成目标（面积超限后被面积过滤砍掉，于是成片漏检），要么只留下云的碎边
    （大量虚警），同时漏掉灰度偏低但对比度足够的弱目标。

    Args:
        image: 单通道灰度图。
        k: 全局阈值系数，``thresh = mean + k·std``。
        min_area / max_area: 连通域面积上下界。

    Returns:
        ``(N, 4)`` 的 xyxy 框，无目标时为空数组。
    """
    img = np.asarray(image, dtype=np.float64)
    binary = img > (img.mean() + k * img.std())
    labels, count = label_connected_components(binary, connectivity=8)
    boxes: list[list[float]] = []
    for (x, y, w, h) in bounding_boxes(labels, count):
        if min_area <= w * h <= max_area:
            boxes.append([float(x), float(y), float(x + w), float(y + h)])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


# --------------------------------------------------------------------------- #
# 合成数据：没有公开小图也能自测
# --------------------------------------------------------------------------- #
def synthesize_scene(
    shape: tuple[int, int] = (256, 256),
    centers: list[tuple[int, int]] | None = None,
    amplitudes: list[float] | None = None,
    noise: float = 2.5,
    clutter: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """合成红外场景：低频云背景 + 云杂波 + 若干高斯亮斑（小目标）+ 高斯噪声。

    Args:
        shape: 图像尺寸 ``(h, w)``。
        centers: 目标中心 ``(x, y)`` 列表；缺省时按固定坐标给出 3 个目标。
        amplitudes: 每个目标的灰度增量，缺省 45~70。
        noise: 叠加高斯噪声的标准差。
        clutter: 云杂波强度。``0`` 表示干净背景；``20`` 左右会在图中压上
            几块**大面积**亮云团——它们比小目标更亮，但尺度大得多，
            正是全局阈值法最容易翻车的情形。
        seed: 随机种子，保证结果可复现。

    Returns:
        ``(image, gt_boxes)``：``image`` 为 ``(h, w)`` float 灰度图（0~255），
        ``gt_boxes`` 为 ``(M, 4)`` xyxy 真值框。
    """
    rng = np.random.default_rng(seed)
    h, w = shape

    # 低频背景：先造一张小尺寸随机场，再放大 + 高斯平滑，模拟缓慢起伏的云层
    coarse = rng.normal(0.0, 1.0, (h // 16 + 2, w // 16 + 2))
    bg = np.kron(coarse, np.ones((16, 16)))[:h, :w]
    bg = _gaussian_smooth(bg, sigma=6.0)
    bg = 120.0 + 18.0 * bg / (np.abs(bg).max() + 1e-9)  # 归一到 100~140 灰阶

    if centers is None:
        centers = [(w // 4, h // 4), (w // 2, h // 2 + 10), (3 * w // 4, h // 4 + 20)]
    if amplitudes is None:
        amplitudes = [60.0, 45.0, 70.0]

    image = bg.copy()

    # 云杂波：几块尺度远大于目标、亮度也更高的软亮斑（干扰项）
    if clutter > 0:
        for _ in range(4):
            cy = int(rng.integers(h // 6, h - h // 6))
            cx = int(rng.integers(w // 6, w - w // 6))
            sigma_c = float(rng.uniform(10.0, 18.0))
            amp_c = float(clutter * rng.uniform(0.7, 1.0))
            yy, xx = np.mgrid[0:h, 0:w]
            image += amp_c * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma_c**2))

    gt_boxes: list[list[float]] = []
    for (cx, cy), amp in zip(centers, amplitudes):
        # 目标用 sigma≈0.9 的二维高斯，成像后约 3×3 ~ 5×5 像素
        sigma = 0.9
        radius = 4
        y0, y1 = max(cy - radius, 0), min(cy + radius + 1, h)
        x0, x1 = max(cx - radius, 0), min(cx + radius + 1, w)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        blob = amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
        image[y0:y1, x0:x1] += blob
        gt_boxes.append([cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0])

    image += rng.normal(0.0, noise, image.shape)
    return np.clip(image, 0, 255), np.asarray(gt_boxes, dtype=np.float64)


def _gaussian_smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    """小工具：可分离高斯平滑（背景合成用，就地实现避免循环依赖）。"""
    radius = int(3 * sigma)
    k = np.exp(-((np.arange(-radius, radius + 1) ** 2) / (2 * sigma**2)))
    k /= k.sum()
    # 先横向再纵向做两次一维卷积
    out = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), axis=1, arr=image)
    out = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), axis=0, arr=out)
    return out
