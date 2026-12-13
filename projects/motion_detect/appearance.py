"""外观特征：HSV 颜色直方图 + Bhattacharyya 距离 + 多帧特征库。

DeepSORT 相对 SORT 的唯一增益来自"目标长什么样"，而不是"目标在哪"。本模块
只负责这一个环节，与跟踪逻辑解耦，便于单独验证。

为什么用 HSV 而不是 RGB：
    RGB 三通道对**光照强度**是耦合的——同一个人走到阴影里，R/G/B 一起变小，
    直方图整体平移，距离被光照而不是身份主导。HSV 把"颜色种类"(H)、
    "鲜艳程度"(S)、"明暗"(V) 拆开，只对 H、S 建模就能拿到相当光照不变的特征。
    这是工程上的常规做法（也是 OpenCV ``calcHist`` 里的默认套路），实现代价
    只是十行向量化转换。

为什么用 Bhattacharyya 而不是欧氏距离：
    直方图是**概率分布**（和为 1），不是向量空间里的点。Bhattacharyya 系数
    ``Σ√(p·q)`` 是两个分布的重叠面积，天然落在 [0,1]，距离 ``1 − 系数`` 也就
    有界；欧氏距离的尺度随 bin 数变化，阈值没法跨数据集复用。
"""

from __future__ import annotations

from collections import deque

import numpy as np

__all__ = [
    "rgb_to_hsv",
    "color_histogram",
    "bhattacharyya",
    "describe_boxes",
    "AppearanceGallery",
]


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB → HSV，全部落在 ``[0, 1]``（H 用 0~1 表示一整圈，不按 0~360 折算）。

    Args:
        rgb: ``(..., 3)`` 的 RGB 数组，取值 ``[0, 1]``。

    Returns:
        同形状的 ``(..., 3)`` 数组，三个通道依次是 H、S、V。
    """
    arr = np.asarray(rgb, dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn

    # 色相：按最大值落在哪个通道分段，再折算到 1/6 的整数倍
    hue = np.zeros_like(mx)
    safe = delta > 1e-12
    # 三种情形分别算，避免 where 嵌套时同时求值导致除零告警
    with np.errstate(divide="ignore", invalid="ignore"):
        red_case = np.where(safe & (mx == r), ((g - b) / delta) % 6.0, 0.0)
        green_case = np.where(safe & (mx == g) & (mx != r), (b - r) / delta + 2.0, 0.0)
        blue_case = np.where(safe & (mx == b) & (mx != r) & (mx != g), (r - g) / delta + 4.0, 0.0)
    hue = (red_case + green_case + blue_case) / 6.0

    # 饱和度：灰度（delta=0）时为 0；亮度：直接取最大通道
    sat = np.where(mx > 1e-12, delta / np.maximum(mx, 1e-12), 0.0)
    return np.stack([hue, sat, mx], axis=-1)


def color_histogram(
    image: np.ndarray,
    box: np.ndarray,
    bins: tuple[int, int] = (12, 4),
    min_saturation: float = 0.15,
    min_value: float = 0.10,
) -> np.ndarray:
    """取框内区域的 HSV 联合直方图（L1 归一化）。

    Args:
        image: ``(H, W, 3)`` 的 RGB 图像，取值 ``[0, 1]``。
        box: ``(4,)`` 的 xyxy 框，允许为浮点（内部四舍五入到像素）。
        bins: ``(H, S)`` 各自的 bin 数。**V 刻意不入直方图**：亮度正是光照的
            载体，把它当特征等于把"被遮挡物挡了一半光"误判成"另一个目标"
            （实测同一红色目标亮度 0.9→0.5 时，三维直方图距离直接变成 1.0）。
        min_saturation: 饱和度低于它的像素**丢弃**。近灰像素的色相是纯噪声
            （delta≈0 时除以 0），留着只会把背景混进特征。
        min_value: 亮度低于它的像素丢弃（纯黑区域同理）。

    Returns:
        长度为 ``bins[0]*bins[1]`` 的一维数组，和为 1；框内没有有效
        像素时返回全零（调用方应把它当作"本帧无外观证据"）。
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image 必须是 (H, W, 3) 的 RGB 图")
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64).reshape(4)
    # 裁剪到图像内，并保证至少 1 像素：框贴边或超出画面时不应崩
    xi1 = int(np.clip(np.floor(x1), 0, w_img - 1))
    yi1 = int(np.clip(np.floor(y1), 0, h_img - 1))
    xi2 = int(np.clip(np.ceil(x2), xi1 + 1, w_img))
    yi2 = int(np.clip(np.ceil(y2), yi1 + 1, h_img))
    patch = img[yi1:yi2, xi1:xi2]
    if patch.size == 0:
        return np.zeros(int(np.prod(bins)), dtype=np.float64)

    hsv = rgb_to_hsv(patch).reshape(-1, 3)
    keep = (hsv[:, 1] >= min_saturation) & (hsv[:, 2] >= min_value)
    if not keep.any():
        return np.zeros(int(np.prod(bins)), dtype=np.float64)
    hsv = hsv[keep]

    # 量化到 bin。H 是**环形**的：色相 0.999 与 0.001 只差一个 bin，硬分箱会把
    # 同一个红色目标劈成首尾两格（实测噪声 σ=0.03 就让自比较距离涨到 0.297）。
    # 因此对 H 做**双线性分摊**：一个像素按到相邻两格中心的距离分权重，
    # 环形边界两侧的权重自然接上，噪声只造成权重轻微抖动。
    nh, ns = bins
    hue = hsv[:, 0] * nh - 0.5          # 以 bin 中心为原点
    lo = np.floor(hue)
    frac = hue - lo                    # 落在两格之间的位置
    lo_idx = (lo.astype(np.int64) % nh)  # 环形回绕：-1 → nh-1
    hi_idx = (lo_idx + 1) % nh
    si = np.clip((hsv[:, 1] * ns).astype(np.int64), 0, ns - 1)

    hist = np.zeros(nh * ns, dtype=np.float64)
    # 逐 bin 累加（ns 很小，ns×2 次 bincount 比 fancy indexing 更快也更清楚）
    for s_idx in range(ns):
        sel = si == s_idx
        if not sel.any():
            continue
        np.add.at(hist, lo_idx[sel] * ns + s_idx, 1.0 - frac[sel])
        np.add.at(hist, hi_idx[sel] * ns + s_idx, frac[sel])
    hist /= max(hist.sum(), 1e-12)
    total = hist.sum()
    return hist / total if total > 0 else hist


def bhattacharyya(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """两个归一化直方图的 Bhattacharyya 距离，``0`` = 完全相同，``1`` = 无重叠。"""
    a = np.asarray(hist_a, dtype=np.float64).ravel()
    b = np.asarray(hist_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"直方图长度不一致：{a.shape} vs {b.shape}")
    overlap = float(np.sum(np.sqrt(np.maximum(a, 0.0) * np.maximum(b, 0.0))))
    return float(np.clip(1.0 - overlap, 0.0, 1.0))


def describe_boxes(image: np.ndarray, boxes: np.ndarray, **kwargs) -> np.ndarray:
    """对一批框批量取外观特征，返回 ``(N, D)``。

    空输入返回 ``(0, D)`` 而不是报错——跟踪器每帧都会调用它，遮挡帧的检测数为 0。
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    bins = kwargs.get("bins", (12, 4))
    dim = int(np.prod(bins))
    if boxes.shape[0] == 0:
        return np.zeros((0, dim), dtype=np.float64)
    return np.stack([color_histogram(image, box, **kwargs) for box in boxes])


class AppearanceGallery:
    """一条轨迹的外观特征库：最近 ``size`` 帧的描述子，按最小距离检索。

    为什么存多帧而不是只存最新一帧：
        检测框会随遮挡、形变、光照抖动，单帧特征很容易被某一帧的坏裁剪带偏。
        DeepSORT 的做法是保留最近 100 帧、取**与库中任意一帧的最小距离**作为
        匹配代价——只要历史上有过一帧像，就认为还是同一个目标。
    """

    __slots__ = ("_buf", "_size")

    def __init__(self, size: int = 8) -> None:
        if size < 1:
            raise ValueError("gallery 至少保留 1 帧")
        self._buf: deque[np.ndarray] = deque(maxlen=size)
        self._size = size

    def __len__(self) -> int:
        return len(self._buf)

    def update(self, descriptor: np.ndarray) -> None:
        """追加一帧描述子；全零描述子（框内无有效像素）不入库。"""
        desc = np.asarray(descriptor, dtype=np.float64).ravel()
        if desc.size == 0 or not np.any(desc > 0.0):
            return
        self._buf.append(desc)

    def distance(self, descriptor: np.ndarray) -> float:
        """当前描述子与库中最近一帧的距离；库为空时返回 1.0（最不相似）。"""
        if not self._buf:
            return 1.0
        desc = np.asarray(descriptor, dtype=np.float64).ravel()
        return min(bhattacharyya(desc, ref) for ref in self._buf)

    def as_array(self) -> np.ndarray:
        """库内容堆成 ``(K, D)``，便于调试与测试。"""
        if not self._buf:
            return np.zeros((0, 0), dtype=np.float64)
        return np.stack(list(self._buf))
