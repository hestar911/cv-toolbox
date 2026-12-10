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

import numpy as np

from algobox.vision.morphology import bounding_boxes, label_connected_components


# --------------------------------------------------------------------------- #
# 灰度形态学：腐蚀 = 邻域取最小，膨胀 = 邻域取最大（扁平结构元）
# --------------------------------------------------------------------------- #
def _min_filter(image: np.ndarray, size: int) -> np.ndarray:
    """灰度腐蚀：每个像素替换为邻域最小值，亮的小斑会被"削掉"。

    用 ``sliding_window_view`` 做无拷贝的滑窗视图，再对最后两维求 min，
    比手写四重循环快一到两个数量级。
    """
    if size % 2 == 0 or size < 1:
        raise ValueError("结构元尺寸必须是正奇数")
    pad = size // 2
    # mode="reflect" 避免边缘出现人为的暗边界（它会被顶帽误当成目标）
    padded = np.pad(image, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return windows.min(axis=(-2, -1))


def _max_filter(image: np.ndarray, size: int) -> np.ndarray:
    """灰度膨胀：每个像素替换为邻域最大值，与腐蚀对称。"""
    if size % 2 == 0 or size < 1:
        raise ValueError("结构元尺寸必须是正奇数")
    pad = size // 2
    padded = np.pad(image, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return windows.max(axis=(-2, -1))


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
# 检测主流程
# --------------------------------------------------------------------------- #
def detect(
    image: np.ndarray,
    tophat_size: int = 7,
    k: float = 4.0,
    min_area: int = 2,
    max_area: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """单帧红外小目标检测。

    Args:
        image: 单通道灰度图。
        tophat_size: 顶帽结构元尺寸，取略大于目标直径。
        k: 阈值系数，``thresh = median + k·σ_MAD``（CFAR 式自适应阈值）。
            k 越大越保守：虚警更少，弱目标更易漏。
        min_area / max_area: 连通域面积上下界（像素）。

    Returns:
        ``(boxes, scores)``：``boxes`` 为 ``(N, 4)`` 的 xyxy 浮点框，
        ``scores`` 为对应框内顶帽响应的均值（越大越像目标）。
    """
    img = np.asarray(image, dtype=np.float64)

    # 1) 顶帽：压掉低频背景，只留小亮斑
    response = white_tophat(img, tophat_size)

    # 2) 自适应阈值：中位数 + k 倍鲁棒噪声标准差
    sigma = _robust_sigma(response)
    thresh = float(np.median(response) + k * sigma)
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
