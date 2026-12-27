"""128 维 ReID 外观特征 + 外观/位置 λ 加权混合代价（DeepSORT 原版关联口径）。

与 :mod:`projects.motion_detect.appearance` 的分工：
    ``appearance.py`` 的 HSV 直方图只有 48 维、且**没有空间信息**——两个同色目标
    （红衣 vs 红衣、左右图案不同）的直方图完全相同，外观线索失效。本模块把特征
    扩到 128 维（4×4 空间块 × 每块 H/S 各 4 bin），保留"颜色分布在哪里"，并且
    把"用什么特征"抽象成**可插拔接口**：默认实现是纯 NumPy，但调用方可以注入
    CNN / ONNX 抽出的 128 维向量，不需要改跟踪器一行代码。

为什么仍然坚持零依赖：
    真正的 CNN ReID（OSNet、ResNet-50 等）需要模型权重与推理框架，会引入
    PyTorch / ONNX Runtime 等重依赖，与本项目"全部算法纯 NumPy 可复现"的定位冲突。
    因此这里只做**两件与网络无关、且决定 DeepSORT 成败的事**：
      1. 统一 128 维、L2 归一化的描述子接口（CNN 输出可直接喂进来）；
      2. 原版 DeepSORT 的 λ 混合代价 ``C = λ·d_app + (1−λ)·d_motion``，
         其中外观项用余弦距离、位置项用卡尔曼马氏距离（都归一化到 [0,1]）。
    把 ``extractor`` 换成真 CNN 时，本模块的代价/门控/级联逻辑完全不用动。

λ 的物理意义（这是本模块的核心）：
    λ=1 → 只看外观：遮挡期间卡尔曼外推再离谱也不影响，但密集场景里两个同色
          目标会互相抢检测；
    λ=0 → 只看位置：等价于 SORT 的马氏距离，目标一减速/转向就断轨；
    0<λ<1 → 两条线索按可信度线性融合。实测（见 ``demo_reid.py``）：常数 λ
    在减速遮挡场景 λ=0 最好、相向交叉场景 λ=1 最好，无法一个常数兼顾——
    重现帧的外观被灰色遮挡条污染，此时外观这一票恰好是错的。因此本模块另提供
    :func:`adaptive_lambd`：按"列最小外观代价"判检测是否被污染、按"外观/位置
    相对判别优势"逐对调权，输出 ``λ[i,j]`` 矩阵喂给 :func:`fuse_costs`；
    配合 :class:`ReIDGallery` 的 ``min`` / ``topk`` / ``decay`` 三种检索口径
    抵抗单帧污染特征入库。默认仍保持原版常数 λ 与 min 检索以向后兼容，
    传 ``HybridReIDTracker(adaptive=True, gallery_mode="topk")`` 即启用。
"""

from __future__ import annotations

from collections import deque

import numpy as np

from algobox.vision.tracking import linear_assignment
from projects.motion_detect.appearance import rgb_to_hsv
from projects.motion_detect.sort_tracker import SORTTracker, SortTrack

__all__ = [
    "cosine_distance",
    "cosine_distance_matrix",
    "SpatialHistogramReID",
    "ReIDGallery",
    "fuse_costs",
    "adaptive_lambd",
    "HybridReIDTrack",
    "HybridReIDTracker",
]


# --------------------------------------------------------------------------- #
# 余弦距离：L2 归一化向量的标准 ReID 度量
# --------------------------------------------------------------------------- #
def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """两个描述子的余弦距离 ``1 − ⟨a,b⟩/(‖a‖‖b‖)``，范围 ``[0, 2]``。

    Args:
        a: ``(D,)`` 描述子，允许未归一化（内部会归一化）。
        b: 同形状描述子。

    Returns:
        ``0`` = 完全同向（同一身份），``2`` = 完全反向；零向量与任何向量的
        距离记为 ``2``（"没有外观证据"应被当成最不像，而不是随机的 1）。
    """
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    if va.shape != vb.shape:
        raise ValueError(f"描述子维度不一致：{va.shape} vs {vb.shape}")
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < 1e-12 or nb < 1e-12:
        return 2.0
    return float(1.0 - np.dot(va, vb) / (na * nb))


def cosine_distance_matrix(
    desc_a: np.ndarray, desc_b: np.ndarray
) -> np.ndarray:
    """批量余弦距离，返回 ``(len(desc_a), len(desc_b))``，取值 ``[0, 2]``。

    先整体 L2 归一化再一次矩阵乘，避免双层 Python 循环——这是 ReID 关联里
    唯一与轨迹数/检测数平方相关的地方，矩阵化后 20 个目标也只要一次 GEMM。

    Args:
        desc_a: ``(M, D)``。
        desc_b: ``(N, D)``。

    Returns:
        ``(M, N)`` 距离矩阵；任一侧为零向量时对应元素为 2（无证据 → 拒绝）。
    """
    a = np.asarray(desc_a, dtype=np.float64).reshape(len(desc_a), -1)
    b = np.asarray(desc_b, dtype=np.float64).reshape(len(desc_b), -1)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"描述子维度不一致：{a.shape[1]} vs {b.shape[1]}")
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm = np.divide(a, na, out=np.zeros_like(a), where=na > 1e-12)
    b_norm = np.divide(b, nb, out=np.zeros_like(b), where=nb > 1e-12)
    dist = 1.0 - a_norm @ b_norm.T
    # 零向量参与的内积为 0 → dist=1，但语义上应是"无证据"，强制拉到 2
    bad_a = (na.ravel() <= 1e-12)[:, None]
    bad_b = (nb.ravel() <= 1e-12)[None, :]
    return np.where(bad_a | bad_b, 2.0, dist)


# --------------------------------------------------------------------------- #
# 128 维可插拔特征提取器
# --------------------------------------------------------------------------- #
class SpatialHistogramReID:
    """默认的零依赖 128 维描述子：4×4 空间块 × (H 4 bin + S 4 bin)。

    相比 ``appearance.py`` 的 48 维全局 HSV 直方图，多出来的"空间"一维是关键：
    上半身红、下半身黑的两个目标与上下颠倒的目标，全局颜色直方图一模一样，
    分块后却完全不同。代价是对框内像素位置敏感，因此检测框抖动会有轻微漂移
    （实测同目标跨帧余弦距离 <0.05，异目标 >0.4，间隔足够宽）。

    输出统一 L2 归一化，与 CNN ReID 的约定一致，可直接替换。

    Args:
        grid: ``(gh, gw)`` 空间分块数，默认 ``(4, 4)``。
        bins: ``(nh, ns)`` 每块的色相/饱和度 bin 数，默认 ``(4, 4)``。
            维度 = ``gh*gw*(nh+ns)`` = 4*4*8 = 128。
        min_saturation: 低于此饱和度的像素丢弃（灰色无可靠色相）。
        min_value: 低于此亮度的像素丢弃（近黑区域同理）。
    """

    def __init__(
        self,
        grid: tuple[int, int] = (4, 4),
        bins: tuple[int, int] = (4, 4),
        min_saturation: float = 0.15,
        min_value: float = 0.10,
    ) -> None:
        if grid[0] < 1 or grid[1] < 1 or bins[0] < 1 or bins[1] < 1:
            raise ValueError("grid 与 bins 的各项都必须 ≥ 1")
        self.grid = (int(grid[0]), int(grid[1]))
        self.bins = (int(bins[0]), int(bins[1]))
        self.min_saturation = float(min_saturation)
        self.min_value = float(min_value)
        self.dim = self.grid[0] * self.grid[1] * (self.bins[0] + self.bins[1])

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """对一批框抽特征，返回 ``(N, 128)`` 的 L2 归一化数组。

        空输入返回 ``(0, 128)``（跟踪器每帧都会调用，遮挡帧检测数为 0）。
        """
        img = np.asarray(image, dtype=np.float64)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("image 必须是 (H, W, 3) 的 RGB 图")
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        if boxes.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.stack([self._one(img, box) for box in boxes])

    def _one(self, image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """单框特征：裁剪 → HSV → 分块双线性分箱 → 块内 L1 → 整体 L2。"""
        h_img, w_img = image.shape[:2]
        x1, y1, x2, y2 = np.asarray(box, dtype=np.float64).reshape(4)
        xi1 = int(np.clip(np.floor(x1), 0, w_img - 1))
        yi1 = int(np.clip(np.floor(y1), 0, h_img - 1))
        xi2 = int(np.clip(np.ceil(x2), xi1 + 1, w_img))
        yi2 = int(np.clip(np.ceil(y2), yi1 + 1, h_img))
        patch = image[yi1:yi2, xi1:xi2]
        feat = np.zeros(self.dim, dtype=np.float64)
        if patch.size == 0:
            return feat

        hsv = rgb_to_hsv(patch).reshape(-1, 3)
        keep = (hsv[:, 1] >= self.min_saturation) & (hsv[:, 2] >= self.min_value)
        if not keep.any():
            return feat            # 全零 = 无外观证据，库与门控都会拒绝
        hsv = hsv[keep]

        # 像素 → 空间块：用整除映射到 grid，边界外的裁剪已在上面处理
        h_patch, w_patch = patch.shape[:2]
        yy, xx = np.mgrid[0:h_patch, 0:w_patch]
        yy = yy.ravel()[keep]
        xx = xx.ravel()[keep]
        gh, gw = self.grid
        cell_y = np.minimum(yy * gh // h_patch, gh - 1)
        cell_x = np.minimum(xx * gw // w_patch, gw - 1)
        cell = cell_y * gw + cell_x

        nh, ns = self.bins
        # 色相是环形的：0.99 与 0.01 是同一个红，必须双线性分摊到相邻两 bin，
        # 否则噪声会让同目标的直方图在首尾两格之间跳（appearance.py 同理）。
        hue = hsv[:, 0] * nh - 0.5
        lo = np.floor(hue)
        frac = hue - lo
        lo_idx = lo.astype(np.int64) % nh
        hi_idx = (lo_idx + 1) % nh
        si = np.clip((hsv[:, 1] * ns).astype(np.int64), 0, ns - 1)

        base = cell * (nh + ns)
        # 色相双线性分摊到相邻两 bin（环形回绕已由 lo_idx/hi_idx 处理）
        np.add.at(feat, base + lo_idx, 1.0 - frac)
        np.add.at(feat, base + hi_idx, frac)
        # 饱和度直接分箱，偏移 nh
        np.add.at(feat, base + nh + si, 1.0)

        # 块内 L1 归一化：避免大块（目标占满框）压过小块的贡献
        for c in range(gh * gw):
            sl = slice(c * (nh + ns), (c + 1) * (nh + ns))
            block = feat[sl]
            total = block.sum()
            if total > 1e-12:
                feat[sl] = block / total
        # 整体 L2 归一化：与 CNN ReID 一致，后续直接点积即余弦相似度
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 1e-12 else feat


# --------------------------------------------------------------------------- #
# 多帧特征库：min / top-k / 时间衰减三种检索口径
# --------------------------------------------------------------------------- #
class ReIDGallery:
    """一条轨迹的 128 维特征库（最近 ``size`` 帧），支持三种抗污染检索口径。

    ``min``（默认，原版 DeepSORT）：取与历史任意一帧的最小余弦距离。遮挡、
    形变、光照会让某几帧特征很差，但只要有一帧和当前检测像就足以认定同一身份。
    代价是**一帧污染特征入库后会长期拉低距离**（哪怕它其实对应别的检测）。

    ``topk``：取最小的 ``top_k`` 个距离的均值。要求至少 ``top_k`` 帧里有
    ``top_k`` 帧相似，单帧偶然吻合不再能一票通过，且比全库均值更抗坏帧。

    ``decay``：按帧龄指数衰减加权平均余弦相似度（越近权重越大），再取
    ``1 − 加权相似度``。既不让单帧坏特征主导，也不会被久远的历史拖住。

    Args:
        size: 保留最近多少帧，默认 8。
        mode: ``"min"`` / ``"topk"`` / ``"decay"``，默认 ``"min"``（向后兼容）。
        top_k: ``mode="topk"`` 时取最小的几帧求均值，默认 2。
        decay: ``mode="decay"`` 的帧龄衰减因子 ``(0,1]``，默认 0.6；
            越接近 0 越只看最新帧。
    """

    __slots__ = ("_buf", "_size", "mode", "top_k", "decay")

    def __init__(
        self,
        size: int = 8,
        mode: str = "min",
        top_k: int = 2,
        decay: float = 0.6,
    ) -> None:
        if size < 1:
            raise ValueError("gallery 至少保留 1 帧")
        if mode not in ("min", "topk", "decay"):
            raise ValueError(f"gallery mode 非法：{mode}")
        if top_k < 1:
            raise ValueError("top_k 至少为 1")
        if not 0.0 < float(decay) <= 1.0:
            raise ValueError(f"decay 必须在 (0,1]，得到 {decay}")
        self._buf: deque[np.ndarray] = deque(maxlen=size)
        self._size = size
        self.mode = mode
        self.top_k = int(top_k)
        self.decay = float(decay)

    def __len__(self) -> int:
        return len(self._buf)

    def update(self, descriptor: np.ndarray | None) -> None:
        """追加一帧描述子；全零/None（无外观证据）不入库。"""
        if descriptor is None:
            return
        desc = np.asarray(descriptor, dtype=np.float64).ravel()
        if desc.size == 0 or np.linalg.norm(desc) < 1e-12:
            return
        self._buf.append(desc / np.linalg.norm(desc))

    def distance(self, descriptor: np.ndarray) -> float:
        """当前描述子与库的距离 ``[0,2]``；库为空返回 2（最不相似）。

        三种口径共用同一套 ``1 − cos`` 相似度计算，只在"如何汇总多帧"上分叉：
        ``min`` 取最小距离，``topk`` 取最小 ``top_k`` 个距离的均值，``decay``
        以 ``decay**age`` 为权（age=0 为最新帧）做加权平均相似度后取反。
        """
        if not self._buf:
            return 2.0
        desc = np.asarray(descriptor, dtype=np.float64).ravel()
        norm = np.linalg.norm(desc)
        if norm < 1e-12:
            return 2.0
        desc = desc / norm
        dists = np.array([1.0 - float(np.dot(desc, ref)) for ref in self._buf])
        if self.mode == "min":
            return float(np.min(dists))
        if self.mode == "topk":
            k = min(self.top_k, dists.size)
            return float(np.mean(np.partition(dists, k - 1)[:k]))
        # decay：_buf 按时间从旧到新排列，最新帧 age=0，权重最大
        ages = np.arange(dists.size - 1, -1, -1, dtype=np.float64)
        weights = np.power(self.decay, ages)
        return float(1.0 - np.dot(weights, 1.0 - dists) / np.sum(weights))

    def as_array(self) -> np.ndarray:
        """库内容堆成 ``(K, D)``，便于调试与测试。"""
        if not self._buf:
            return np.zeros((0, 0), dtype=np.float64)
        return np.stack(list(self._buf))


# --------------------------------------------------------------------------- #
# λ 加权混合代价
# --------------------------------------------------------------------------- #
def fuse_costs(
    app_cost: np.ndarray,
    motion_cost: np.ndarray,
    lambd: float | np.ndarray,
) -> np.ndarray:
    """外观/位置混合代价 ``C = λ·d_app + (1−λ)·d_motion``。

    Args:
        app_cost: ``(M, N)``，归一化到 ``[0,1]`` 的外观代价（余弦距离 / 2）。
        motion_cost: 同形状的归一化位置代价（马氏距离平方 / 门限，截断到 1）。
        lambd: 外观权重，``0`` = 纯位置，``1`` = 纯外观；也可以传
            :func:`adaptive_lambd` 返回的逐对 ``(M, N)`` 权重矩阵，此时
            ``C[i,j] = λ[i,j]·app[i,j] + (1−λ[i,j])·motion[i,j]``。

    Returns:
        ``(M, N)`` 混合代价。

    Raises:
        ValueError: 形状不一致或 ``lambd`` 超出 ``[0,1]``。

    为什么两项都要归一化：外观距离天然在 [0,2]、马氏距离平方无上界，直接
    相加等于让 λ 失去"可信度占比"的含义。除 2 / 除门限并截断后，两个量纲
    都落在 [0,1]，λ 才是真正的权重。截断位置项到 1 还有个好处：长时间遮挡
    后马氏距离会爆到几十，但"位置不可信"这件事本身不需要区分"有多不可信"，
    全交给外观项去判。
    """
    a = np.asarray(app_cost, dtype=np.float64)
    m = np.asarray(motion_cost, dtype=np.float64)
    if a.shape != m.shape:
        raise ValueError(f"外观/位置代价形状不一致：{a.shape} vs {m.shape}")
    w = np.asarray(lambd, dtype=np.float64)
    if w.ndim > 0 and w.shape != a.shape:
        raise ValueError(f"逐对 λ 形状 {w.shape} 与代价 {a.shape} 不一致")
    if np.any(w < 0.0) or np.any(w > 1.0):
        raise ValueError(f"λ 必须在 [0,1]，得到 {lambd}")
    return w * a + (1.0 - w) * m


def adaptive_lambd(
    app_cost: np.ndarray,
    motion_cost: np.ndarray,
    lambd: float = 0.7,
    appearance_threshold: float = 0.5,
    adapt_strength: float = 0.6,
    lambd_min: float = 0.0,
    lambd_max: float = 1.0,
) -> np.ndarray:
    """按"证据质量"逐对计算外观权重 ``λ[i,j] ∈ [lambd_min, lambd_max]``。

    常数 λ 的根本问题（见 ``demo_reid.py``）：减速遮挡重现帧里检测框大半是
    灰色遮挡条、外观被污染（余弦距离≈1.0），此时应降 λ 让位置说话；而相向
    交叉时外观全程干净、位置线索互换，此时应升 λ 让外观说话。两件事无法用
    同一个常数兼顾。本函数只用**当前代价矩阵本身**判断两条线索的可信度，
    不引入任何新依赖或场景标记：

    1. **绝对外观质量**（抗污染）：对检测 ``j``，看它在所有候选轨迹中的最小
       外观代价 ``app_min[j]``。若连最像的历史特征都远（``app_min`` 超过
       ``appearance_threshold/2``），说明该检测的外观被遮挡/形变污染，
       外观置信度 ``q_j = clip(1 − app_min / (appearance_threshold/2), 0, 1)``
       趋近 0，把 λ 压向 ``lambd_min``。
    2. **相对判别力**（选谁说话）：对检测 ``j``，比较各候选在外观与位置上的
       优势 ``adv[i,j] = (max_k cost[k,j] − cost[i,j]) / (appearance_threshold/2)``
       （截断到 ``[0,1]``）。外观拉开差距而位置分不开 → 升 λ；位置拉开差距
       而外观分不开 → 降 λ。只有 1 个候选轨迹时优势为 0，退回基准 λ。

    组合：``λ_raw = clip(lambd + adapt_strength·(adv_app − adv_mot), λ_min, λ_max)``，
    再按质量调制 ``λ[i,j] = λ_min + (λ_raw − λ_min)·q_j``。结果逐对传出，
    直接喂给 :func:`fuse_costs`。

    Args:
        app_cost: ``(M, N)`` 外观代价，归一化到 ``[0,1]``（余弦距离 / 2）。
        motion_cost: 同形状位置代价，归一化到 ``[0,1]``。
        lambd: 基准外观权重（证据都干净且无判别优势时的取值）。
        appearance_threshold: 余弦距离接受阈值 ``[0,2]``，默认 0.5；
            对应归一化代价阈值 ``c_thr = appearance_threshold / 2``。
        adapt_strength: 相对判别力的调制强度，默认 0.6；0 表示只做质量调制。
        lambd_min: 外观权重下限，默认 0（外观被污染时完全交给位置）。
        lambd_max: 外观权重上限，默认 1（外观判别力压倒位置时纯外观）。

    Returns:
        ``(M, N)`` 逐对外观权重矩阵，取值 ``[lambd_min, lambd_max]``。

    Raises:
        ValueError: 形状不一致或参数越界。
    """
    a = np.asarray(app_cost, dtype=np.float64)
    m = np.asarray(motion_cost, dtype=np.float64)
    if a.shape != m.shape:
        raise ValueError(f"外观/位置代价形状不一致：{a.shape} vs {m.shape}")
    if not 0.0 <= float(lambd) <= 1.0:
        raise ValueError(f"λ 必须在 [0,1]，得到 {lambd}")
    if not 0.0 < float(appearance_threshold) <= 2.0:
        raise ValueError(f"appearance_threshold 必须在 (0,2]，得到 {appearance_threshold}")
    if not 0.0 <= float(adapt_strength) <= 1.0:
        raise ValueError(f"adapt_strength 必须在 [0,1]，得到 {adapt_strength}")
    if not 0.0 <= float(lambd_min) <= float(lambd_max) <= 1.0:
        raise ValueError("要求 0 <= lambd_min <= lambd_max <= 1")
    c_thr = float(appearance_threshold) / 2.0
    lo, hi = float(lambd_min), float(lambd_max)

    # 绝对质量：每列（检测）对所有轨迹的最小外观代价越大，外观越不可信
    app_min = np.min(a, axis=0, keepdims=True)
    quality = np.clip(1.0 - app_min / c_thr, 0.0, 1.0)

    # 相对判别优势：列内最大代价减去当前代价；单候选时自然为 0
    adv_app = np.clip((np.max(a, axis=0, keepdims=True) - a) / c_thr, 0.0, 1.0)
    adv_mot = np.clip((np.max(m, axis=0, keepdims=True) - m) / c_thr, 0.0, 1.0)
    lam_raw = np.clip(
        float(lambd) + float(adapt_strength) * (adv_app - adv_mot), lo, hi
    )
    return lo + (lam_raw - lo) * quality


class HybridReIDTrack(SortTrack):
    """带 128 维特征库的轨迹，运动部分完全复用 SORT 的卡尔曼。"""

    __slots__ = ("gallery",)

    def __init__(
        self,
        track_id: int,
        box: np.ndarray,
        descriptor: np.ndarray | None = None,
        gallery_size: int = 8,
        dt: float = 1.0,
        motion_model: str = "kf",
        gallery_mode: str = "min",
        gallery_top_k: int = 2,
        gallery_decay: float = 0.6,
        **filter_kwargs,
    ) -> None:
        super().__init__(track_id, box, dt=dt, motion_model=motion_model, **filter_kwargs)
        self.gallery = ReIDGallery(
            size=gallery_size, mode=gallery_mode,
            top_k=gallery_top_k, decay=gallery_decay,
        )
        self.gallery.update(descriptor)

    def update(
        self, box: np.ndarray, descriptor: np.ndarray | None = None
    ) -> None:
        """用检测修正运动状态，并追加外观描述子。"""
        super().update(box)
        self.gallery.update(descriptor)


class HybridReIDTracker(SORTTracker):
    """SORT + 128 维 ReID + λ 加权混合代价（原版 DeepSORT 关联口径）。

    与 :class:`~projects.motion_detect.deepsort.DeepSortTracker` 的区别：
    后者是"外观级联 + IoU 兜底"的**二选一**，本类则在级联匹配里对每一对
    (轨迹, 检测) 都算一个混合代价，位置可信时让位置说话、位置失效时让外观
    说话。密集场景（两个同色目标靠得近）这是二选一做不到的。

    Args:
        lambd: 外观权重，``0`` = 纯位置（退化成 SORT 的马氏距离），
            ``1`` = 纯外观（等价 DeepSORT 级联），``0<λ<1`` 为混合。
        extractor: 可插拔特征提取器，签名 ``(image, boxes) -> (N, D)``。
            默认 :class:`SpatialHistogramReID`；换成 CNN/ONNX 抽特征时，
            只要输出同形状数组即可，其余逻辑不用改。
        appearance_threshold: 余弦距离阈值（``[0,2]``），超过视为异目标。
        max_age: 轨迹无检测保留帧数，必须大于最长遮挡（见 demo_deepsort）。
        gate_chi2: 马氏距离门限（4 自由度卡方 95% = 9.4877）。
        motion_model: 预测步运动模型 ``"kf"`` / ``"imm"``，见 :class:`SORTTracker`。
        imm_omega: IMM 的 CT± 角速度幅值（仅 ``motion_model="imm"`` 生效）。
        imm_switch_prob: IMM 的模型切换概率（仅 ``motion_model="imm"`` 生效）。
        imm_freeze_on_miss: 连续缺检帧是否冻结 IMM 模型概率（见 :class:`SORTTracker`）。
        adaptive: 是否按证据质量逐对计算 λ（见 :func:`adaptive_lambd`）；
            默认 ``False`` 等价原版常数 λ，设 ``True`` 开启抗污染自适应融合。
        adapt_strength: 相对判别力的调制强度（仅 ``adaptive=True`` 生效）。
        lambd_min: 自适应 λ 下限（外观被污染时压到这里）。
        lambd_max: 自适应 λ 上限（外观判别力压倒位置时升到这里）。
        gallery_mode: 特征库检索口径 ``"min"`` / ``"topk"`` / ``"decay"``。
        gallery_top_k: ``gallery_mode="topk"`` 时取最小的几帧求均值。
        gallery_decay: ``gallery_mode="decay"`` 的帧龄衰减因子。
    """

    def __init__(
        self,
        lambd: float = 0.7,
        extractor: SpatialHistogramReID | None = None,
        appearance_threshold: float = 0.5,
        max_age: int = 30,
        min_hits: int = 1,
        gate_chi2: float = 9.4877,
        dt: float = 1.0,
        gallery_size: int = 8,
        motion_model: str = "kf",
        imm_omega: float = 0.6,
        imm_switch_prob: float = 0.05,
        imm_freeze_on_miss: bool = True,
        adaptive: bool = False,
        adapt_strength: float = 0.6,
        lambd_min: float = 0.0,
        lambd_max: float = 1.0,
        gallery_mode: str = "min",
        gallery_top_k: int = 2,
        gallery_decay: float = 0.6,
    ) -> None:
        super().__init__(
            max_age=max_age, min_hits=min_hits, gate_chi2=gate_chi2, dt=dt,
            motion_model=motion_model, imm_omega=imm_omega,
            imm_switch_prob=imm_switch_prob,
            imm_freeze_on_miss=imm_freeze_on_miss,
        )
        if not 0.0 <= float(lambd) <= 1.0:
            raise ValueError(f"λ 必须在 [0,1]，得到 {lambd}")
        self.lambd = float(lambd)
        self.extractor = extractor if extractor is not None else SpatialHistogramReID()
        self.appearance_threshold = float(appearance_threshold)
        self.gallery_size = int(gallery_size)
        self.adaptive = bool(adaptive)
        self.adapt_strength = float(adapt_strength)
        self.lambd_min = float(lambd_min)
        self.lambd_max = float(lambd_max)
        self.gallery_mode = str(gallery_mode)
        self.gallery_top_k = int(gallery_top_k)
        self.gallery_decay = float(gallery_decay)
        self.tracks: list[HybridReIDTrack] = []

    def update(
        self,
        detections: np.ndarray,
        image: np.ndarray | None = None,
        descriptors: np.ndarray | None = None,
    ) -> list[dict]:
        """输入本帧检测（可带图像现算特征，或直接给预计算描述子）。

        Args:
            detections: ``(N, 4)`` xyxy 检测框；无检测传空数组。
            image: ``(H, W, 3)`` RGB 图，给则调用 ``extractor`` 现算特征。
            descriptors: ``(N, D)`` 预计算特征（CNN 接这里），与 ``image``
                二选一，同时给以本参数为准。

        Returns:
            ``[{"id": int, "box": np.ndarray}, ...]``，只含本帧更新且已确认的轨迹。
        """
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float64).reshape(-1, 4)
        if descriptors is not None:
            descs = np.asarray(descriptors, dtype=np.float64).reshape(len(dets), -1)
        elif image is not None:
            descs = np.asarray(self.extractor(image, dets), dtype=np.float64)
            # 空检测时 extractor 返回 (0, D)，reshape(0, -1) 在 NumPy 中会报错，
            # 因此已是合法二维形状时直接保留，避免遮挡帧崩溃。
            if descs.ndim != 2 or descs.shape[0] != len(dets):
                descs = descs.reshape(len(dets), -1) if len(dets) else np.zeros((0, 0))
        else:
            descs = np.zeros((len(dets), 0), dtype=np.float64)
        has_desc = descs.shape[0] == len(dets) and descs.shape[1] > 0

        for trk in self.tracks:
            freeze = self.imm_freeze_on_miss and trk.time_since_update > 0
            trk.predict(interact=not freeze)

        matched: list[tuple[int, int]] = []
        remaining = np.arange(len(dets))
        used_tracks: set[int] = set()

        # 1) 由近及远级联：同一时刻只让"刚丢过"的轨迹优先选检测
        if has_desc and remaining.size:
            for level in range(1, self.max_age + 1):
                if remaining.size == 0:
                    break
                cand = [
                    i for i, t in enumerate(self.tracks)
                    if t.time_since_update == level
                    and t.hits >= self.min_hits
                    and len(t.gallery) > 0
                ]
                if not cand:
                    continue
                cost = self._hybrid_cost(cand, remaining, dets, descs)
                pairs = self._match_with_cost(cand, remaining, cost)
                for a, b in pairs:
                    matched.append((cand[a], int(remaining[b])))
                used_dets = {int(remaining[b]) for _a, b in pairs}
                used_tracks |= {cand[a] for a, _b in pairs}
                remaining = np.array([j for j in remaining if int(j) not in used_dets])

        # 2) 兜底：特征库为空/无描述子的轨迹仍按 SORT 的 IoU + 马氏门控走
        done = {i for i, _j in matched} | used_tracks
        free = [i for i in range(len(self.tracks)) if i not in done]
        if free and remaining.size:
            pairs, _ut, ud = self._associate(
                [self.tracks[i] for i in free], dets[remaining]
            )
            for a, b in pairs:
                matched.append((free[a], int(remaining[b])))
            remaining = remaining[np.asarray(ud, dtype=np.int64)] if ud else np.zeros(0, dtype=np.int64)

        # 3) 更新命中轨迹（位置 + 外观一起进库）
        for t_idx, d_idx in matched:
            self.tracks[t_idx].update(dets[d_idx], descs[d_idx] if has_desc else None)

        # 4) 剩余检测建新轨迹
        for d_idx in remaining.tolist():
            self.tracks.append(
                HybridReIDTrack(
                    self._next_id, dets[d_idx],
                    descriptor=descs[d_idx] if has_desc else None,
                    gallery_size=self.gallery_size, dt=self.dt,
                    motion_model=self.motion_model,
                    gallery_mode=self.gallery_mode,
                    gallery_top_k=self.gallery_top_k,
                    gallery_decay=self.gallery_decay,
                    **self._filter_kwargs,
                )
            )
            self._next_id += 1

        # 5) 清理超龄轨迹 + 输出
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [
            {"id": t.id, "box": t.kf.box}
            for t in self.tracks
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]

    # ------------------------------------------------------------------ #
    def _hybrid_cost(
        self,
        cand: list[int],
        remaining: np.ndarray,
        dets: np.ndarray,
        descs: np.ndarray,
    ) -> np.ndarray:
        """算 ``(len(cand), len(remaining))`` 混合代价矩阵。

        外观项：gallery 最近帧与检测特征的最小余弦距离 / 2 → [0,1]。
        位置项：卡尔马氏距离平方 / 门限 → 截断到 [0,1]（超过门限一律记 1，
        因为"有多不可信"没有意义，遮挡久了位置线索应当彻底让位给外观）。
        两项再按 λ 线性融合，见 :func:`fuse_costs`。
        """
        n_t, n_d = len(cand), len(remaining)
        app = np.ones((n_t, n_d), dtype=np.float64)
        motion = np.ones((n_t, n_d), dtype=np.float64)
        for a, i in enumerate(cand):
            trk = self.tracks[i]
            # 外观：gallery.distance 已做 L2 归一化，返回余弦距离
            for b, j in enumerate(remaining):
                app[a, b] = trk.gallery.distance(descs[j]) / 2.0
            # 位置：一次 gating_distance 批量算完所有检测，避免 N 次矩阵求逆
            d2 = trk.kf.gating_distance(dets[remaining])
            motion[a, :] = np.clip(d2 / self.gate_chi2, 0.0, 1.0)
        if self.adaptive:
            w = adaptive_lambd(
                app, motion, lambd=self.lambd,
                appearance_threshold=self.appearance_threshold,
                adapt_strength=self.adapt_strength,
                lambd_min=self.lambd_min, lambd_max=self.lambd_max,
            )
        else:
            w = self.lambd
        return fuse_costs(app, motion, w)

    def _match_with_cost(
        self,
        cand: list[int],
        remaining: np.ndarray,
        cost: np.ndarray,
    ) -> list[tuple[int, int]]:
        """匈牙利分配 + 阈值拒绝（不做 IoU 门控：遮挡后位置本就不可信）。"""
        from algobox.vision.tracking import linear_assignment

        if cost.size == 0:
            return []
        pairs = linear_assignment(cost)
        accepted: list[tuple[int, int]] = []
        for a, b in pairs:
            if cost[a, b] > self.appearance_threshold / 2.0:
                continue
            accepted.append((int(a), int(b)))
        return accepted
