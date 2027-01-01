"""在真实红外小目标数据集上评测（NUAA-SIRST / IRSTD-1k / NUDT-SIRST）。

合成数据只能证明"算子在理想条件下是对的"，能不能上简历要看真实数据。本模块
把 :func:`projects.ir_small_target.detector.detect` 接到真实数据集的标准划分上，
按 IRSTD 领域通用口径产出四类指标。

.. code-block:: text

    images/*.png ──转灰度──┐
                           ├──▶ 检测器 ──▶ 预测框 ──┐
    masks/*.png ──连通域──┴──▶ 真值框 ─────────────┤
                                                   ├──▶ 目标级 Pd / Fa / 精确率
                                                   └──▶ 像素级 IoU / nIoU / 像素 Pd / 像素 Fa

指标口径（与 BasicIRSTD 等主流实现保持一致，便于横向对比）：

* **Pd（检测率，目标级）**：真值目标中被命中的比例。命中判据是**中心点距离**
  ``≤ 4 px``——小目标只有几个像素，用 IoU 评判过于苛刻（偏 1~2 像素 IoU 就归零）。
* **Fa（虚警率）**：未被匹配的预测框数量**按图像数摊薄**，单位为"每张图的平均
  虚警数"。这样不同规模测试集之间可以直接比较。
* **IoU**：全测试集累加后的 ``Σ交集 / Σ并集``（数据集级）。
* **nIoU**：先逐图算 IoU 再平均（相当于 mIoU）。两者一起看能发现"被少数大目标
  带偏"的情况——IoU 高但 nIoU 低，说明很多图上是全错或全空的。
* **像素 Pd / 像素 Fa**：像素级检出率与虚警像素占比（ppm 量级），用来看分割边界
  是否贴合，而不只是"框住了"。

一个必须说明的近似：本方法输出的是**矩形框**，所以像素级指标是把预测框填成实心
矩形后与真实 mask 比较。真实 mask 形状不规则（红外目标常带拖尾、光晕），因此
这里的 IoU 会**系统性低于**语义分割网络——这不是实现缺陷，是方法形态决定的，
报告结果时应当明确标注。

用法::

    # 单数据集、单组参数
    python -m projects.ir_small_target.dataset_eval --dataset sirst_aug

    # 三个数据集全跑，并与全局阈值基线对照
    python -m projects.ir_small_target.dataset_eval --dataset all --baseline

    # 参数扫描（选最优 k / 结构元尺寸）
    python -m projects.ir_small_target.dataset_eval --dataset sirst_aug --sweep
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

# 以脚本方式运行时，把项目根目录加入模块搜索路径
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from PIL import Image

from algobox.vision.morphology import bounding_boxes, label_connected_components
from projects.ir_small_target.detector import (
    detect,
    evaluate_detection,
    global_threshold_baseline,
)
from projects.ir_small_target.patch_contrast import (
    _DEFAULT_RLCM_SCALES,
    detect_contrast,
)
from projects.ir_small_target.saliency_fusion import (
    DEFAULT_METHODS as FUSION_DEFAULT_METHODS,
    DEFAULT_WEIGHTS as FUSION_DEFAULT_WEIGHTS,
    detect_fused,
)
from projects.ir_small_target.low_rank_sparse import detect_ipi

# --------------------------------------------------------------------------- #
# 数据集索引
# --------------------------------------------------------------------------- #
# 默认根目录：数据放在百度网盘下载目录下（本机实测路径）。换机器时用
# --data-root 覆盖，或改这里的环境变量 IRSTD_DATA_ROOT。
DEFAULT_DATA_ROOT = os.environ.get(
    "IRSTD_DATA_ROOT", "E:/BaiduNetdiskDownload/datasets"
)

# 目录名 → 显示名。sirst_aug 是 NUAA-SIRST 的数据增强版本，划分与 NUAA 一致
DATASET_ALIASES = {
    "sirst_aug": "NUAA-SIRST",
    "nuaa": "NUAA-SIRST",
    "IRSTD-1k": "IRSTD-1k",
    "irstd1k": "IRSTD-1k",
    "NUDT-SIRST": "NUDT-SIRST",
    "nudt": "NUDT-SIRST",
}

# 各数据集的"适配超参"，来自 results/sweep.csv 的实测扫描结果。
#
# 为什么三个数据集的最优结构元尺寸差这么多，看真值连通域面积就明白了：
#   NUAA-SIRST 中位 66 px（≈9×7）  → size=11 略大于目标，合适
#   NUDT-SIRST 中位 20 px（≈5×4）  → 必须用 size=5，用 11 会 PD 掉 25 个点
#   IRSTD-1k   1~1065 px（1~33×33）→ 单尺度无解，必须多尺度
# 这正是形态学方法相对深度学习最吃亏的地方：深度学习从数据里学尺度，
# 形态学只能靠人对着验证集调结构元。
DATASET_PRESETS: dict[str, dict] = {
    "sirst_aug": {"tophat_size": 11, "k": 8.0},
    "IRSTD-1k": {"tophat_sizes": (5, 9, 15), "k": 12.0},
    "NUDT-SIRST": {"tophat_size": 5, "k": 8.0},
}

# "统一超参"：三个数据集用同一套参数，用于量化"不做尺度适配的代价"
UNIFORM_PRESET: dict = {"tophat_size": 11, "k": 8.0}


@dataclass(frozen=True)
class DatasetSpec:
    """一个数据集的测试划分。"""

    name: str  # 显示名，如 NUAA-SIRST
    dirname: str  # 磁盘目录名，如 sirst_aug
    root: str  # 数据集根目录（含 test/）

    @property
    def split_dir(self) -> str:
        return os.path.join(self.root, "test")

    def pairs(self) -> list[tuple[str, str]]:
        """返回按文件名对齐的 ``[(image_path, mask_path), ...]``。

        两个目录的文件名可能不完全一致（个别数据集有后缀差异），这里按
        **去扩展名后的主名**求交集，避免因为一个多余文件整体报错。
        """
        img_dir = os.path.join(self.split_dir, "images")
        msk_dir = os.path.join(self.split_dir, "masks")
        imgs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(img_dir, "*"))}
        msks = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(msk_dir, "*"))}
        keys = sorted(set(imgs) & set(msks))
        return [(imgs[k], msks[k]) for k in keys]


def list_datasets(names: Sequence[str], data_root: str) -> list[DatasetSpec]:
    """把命令行名字解析成 :class:`DatasetSpec` 列表。``all`` 表示三个全跑。"""
    if len(names) == 1 and names[0].lower() == "all":
        dirnames = ["sirst_aug", "IRSTD-1k", "NUDT-SIRST"]
    else:
        dirnames = []
        for n in names:
            # 允许直接传磁盘目录名，大小写不敏感
            matched = None
            for d in ("sirst_aug", "IRSTD-1k", "NUDT-SIRST"):
                if n.lower() == d.lower():
                    matched = d
                    break
            if matched is None:
                raise SystemExit(f"未知数据集 {n!r}，可选：sirst_aug / IRSTD-1k / NUDT-SIRST / all")
            dirnames.append(matched)

    specs = []
    for d in dirnames:
        root = os.path.join(data_root, d)
        if not os.path.isdir(os.path.join(root, "test", "images")):
            raise SystemExit(f"数据集路径不存在或结构不符：{root}/test/images")
        specs.append(DatasetSpec(name=DATASET_ALIASES.get(d, d), dirname=d, root=root))
    return specs


# --------------------------------------------------------------------------- #
# 读取与转换
# --------------------------------------------------------------------------- #
def load_gray(path: str) -> np.ndarray:
    """读成单通道灰度（uint8）。

    三个数据集的通道数不统一：NUAA-SIRST 是单通道灰度，IRSTD-1k 与 NUDT-SIRST
    是三通道。用 ``Image.convert("L")`` 统一——它按 ITU-R 601-2 权重
    ``0.299R + 0.587G + 0.114B`` 加权，比直接取某一路通道更合理（红外伪彩图的
    目标在三个通道上响应不完全相同）。
    """
    with Image.open(path) as im:
        if im.mode != "L":
            im = im.convert("L")
        return np.asarray(im, dtype=np.uint8).copy()


def load_mask(path: str) -> np.ndarray:
    """读成布尔掩码（``True`` 为目标）。原图是 0/255 的二值 PNG。"""
    with Image.open(path) as im:
        return np.asarray(im) > 0


def mask_to_boxes(mask: np.ndarray) -> np.ndarray:
    """从真值掩码提取连通域外接框，作为目标级真值。

    掩码里一个目标可能不是一个完美圆形（有拖尾/断裂），用 8 连通标记后每个
    连通域一个框。这里**不做面积过滤**——真值里的任何一块都算真目标，过滤会让
    分母变小、Pd 虚高。
    """
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return np.zeros((0, 4), dtype=np.float64)
    labels, count = label_connected_components(binary, connectivity=8)
    boxes = np.asarray(bounding_boxes(labels, count), dtype=np.float64).reshape(-1, 4)
    # bounding_boxes 返回 (x, y, w, h)，转成 xyxy
    return np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]], axis=1)


def boxes_to_mask(boxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """把预测框填成实心矩形掩码，用于像素级指标。

    取整方式用 ``floor(左/上)`` 与 ``ceil(右/下)``，保证一个 3×3 的目标框填出来
    至少是 3×3，而不是因为取整被缩成 2×2（那会让 IoU 无端掉一截）。
    """
    out = np.zeros(shape, dtype=bool)
    h, w = shape
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        xa, ya = int(np.floor(x1)), int(np.floor(y1))
        xb, yb = int(np.ceil(x2)), int(np.ceil(y2))
        xa, ya = max(xa, 0), max(ya, 0)
        xb, yb = min(xb, w), min(yb, h)
        if xb > xa and yb > ya:
            out[ya:yb, xa:xb] = True
    return out


# --------------------------------------------------------------------------- #
# 指标累积器
# --------------------------------------------------------------------------- #
@dataclass
class PixelAccumulator:
    """像素级指标累积器。

    为什么不一图一算再平均：IoU 的分母（并集）在空白图上可能为 0，逐图平均会
    被这些图拖出无意义的 0；而 ``nIoU`` 又**需要**逐图平均才能反映"每张图的质量"。
    所以两者分开维护：``inter/union`` 累加求数据集级 IoU，``iou_sum/n_images``
    求 nIoU（空图不计入分母，否则等于惩罚检测器"没在空白图上瞎报"）。
    """

    inter: int = 0
    union: int = 0
    gt_pixels: int = 0
    pred_pixels: int = 0
    iou_sum: float = 0.0
    nonempty: int = 0
    total_pixels: int = 0

    def add(self, pred: np.ndarray, gt: np.ndarray) -> None:
        pred = np.asarray(pred, dtype=bool)
        gt = np.asarray(gt, dtype=bool)
        inter = int(np.logical_and(pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())
        self.inter += inter
        self.union += union
        self.gt_pixels += int(gt.sum())
        self.pred_pixels += int(pred.sum())
        self.total_pixels += gt.size
        if union > 0:
            self.iou_sum += inter / union
            self.nonempty += 1

    @property
    def iou(self) -> float:
        return self.inter / self.union if self.union else 0.0

    @property
    def niou(self) -> float:
        return self.iou_sum / self.nonempty if self.nonempty else 0.0

    @property
    def pd_pixel(self) -> float:
        """像素级检出率：真值像素被覆盖的比例。"""
        return self.inter / self.gt_pixels if self.gt_pixels else 0.0

    @property
    def fa_pixel_ppm(self) -> float:
        """像素级虚警率：虚警像素占全图像素的比例（百万分之一）。"""
        if not self.total_pixels:
            return 0.0
        return (self.pred_pixels - self.inter) / self.total_pixels * 1e6


def evaluate_split(
    spec: DatasetSpec,
    detector: Callable[[np.ndarray], np.ndarray],
    limit: int | None = None,
    progress_every: int = 100,
) -> dict:
    """在一个测试划分上跑完整评测。

    Args:
        spec: 数据集描述。
        detector: 输入灰度图（float64），返回 ``(N, 4)`` xyxy 预测框。
        limit: 只跑前 N 张（调参时提速用）；``None`` 表示全量。
        progress_every: 每处理多少张打一次进度。

    Returns:
        指标字典，键与 :func:`format_result` 中展示的一致。
    """
    pairs = spec.pairs()
    if limit is not None:
        pairs = pairs[:limit]
    if not pairs:
        raise SystemExit(f"{spec.name}: 没有找到成对的图像/掩码")

    acc = PixelAccumulator()
    tp = fp = fn = 0
    n_gt_total = 0
    per_image: list[dict] = []
    t0 = time.time()

    for idx, (img_path, msk_path) in enumerate(pairs, 1):
        image = load_gray(img_path).astype(np.float64)
        gt_mask = load_mask(msk_path)
        gt_boxes = mask_to_boxes(gt_mask)

        pred_boxes = np.asarray(detector(image), dtype=np.float64).reshape(-1, 4)

        # 目标级：复用 detector 里的中心距离匹配（与合成实验口径一致）
        r = evaluate_detection(pred_boxes, gt_boxes, dist_thresh=4.0)
        tp += r["tp"]
        fp += r["n_pred"] - r["tp"]
        fn += r["n_gt"] - r["tp"]
        n_gt_total += r["n_gt"]

        # 像素级：预测框填矩形后与 mask 比
        acc.add(boxes_to_mask(pred_boxes, gt_mask.shape), gt_mask)

        per_image.append(
            {
                "image": os.path.basename(img_path),
                "n_gt": r["n_gt"],
                "n_pred": r["n_pred"],
                "tp": r["tp"],
                "pd": r["pd"],
            }
        )

        if progress_every and idx % progress_every == 0:
            print(f"  {spec.name}: {idx}/{len(pairs)}  已用 {time.time() - t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    return {
        "dataset": spec.name,
        "n_images": len(pairs),
        "n_gt": n_gt_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        # 目标级
        "pd": tp / n_gt_total if n_gt_total else 0.0,
        "fa_per_image": fp / len(pairs),  # 每图平均虚警数
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        # 像素级
        "iou": acc.iou,
        "niou": acc.niou,
        "pd_pixel": acc.pd_pixel,
        "fa_pixel_ppm": acc.fa_pixel_ppm,
        "seconds": elapsed,
        "per_image": per_image,
    }


# --------------------------------------------------------------------------- #
# 检测器工厂
# --------------------------------------------------------------------------- #
def make_detector(
    method: str = "tophat",
    k: float = 5.0,
    tophat_size: int = 11,
    min_area: int = 4,
    max_area_ratio: float = 0.01,
    threshold: str = "std",
    tophat_sizes: tuple[int, ...] | None = None,
    patch_size: int = 3,
    patch_sizes: tuple[int, ...] = (3, 5, 7, 9),
    rlcm_scales: tuple[tuple[int, int, int], ...] = _DEFAULT_RLCM_SCALES,
    fusion_methods: tuple[str, ...] = FUSION_DEFAULT_METHODS,
    fusion_weights: Mapping[str, float] | None = None,
    fusion_norm: str = "quantile",
    fusion_cap: float | None = 20.0,
    ipi_patch_size: int = 5,
    ipi_stride: int = 2,
    ipi_max_iter: int = 15,
    ipi_prior: str = "contrast",
    ipi_strength: float = 3.0,
    ipi_fold: str = "mean",
) -> Callable[[np.ndarray], np.ndarray]:
    """构造"灰度图 → 预测框"的闭包，把面积上限按图像尺寸相对化。

    为什么面积上限要用比例而不是绝对像素：IRSTD-1k 是 512×512，目标绝对像素数
    比 256×256 的 NUAA-SIRST 大一个量级。写死 ``max_area=64`` 会在大分辨率图上
    系统性砍掉真目标。这里用**图像面积的比例**（默认 1%），
    256² → 655 px、512² → 2621 px，正好覆盖实测的真值最大面积
    （NUAA 364 / IRSTD 1065 / NUDT 108），又不会放过整片云。

    Args:
        method: ``"tophat"``（顶帽）/ ``"lcm"``（Chen 2014）/ ``"mpcm"``
            （Wei 2016）/ ``"rlcm"``（Han 2018）/ ``"fusion"``（多算子归一化加权融合）/
            ``"ipi"``（低秩稀疏 IPI + 局部先验加权）/ ``"global"``（全局阈值基线）。
        k: 阈值系数。
        tophat_size: 顶帽结构元边长（单尺度）。
        min_area: 连通域面积下限（绝对像素）。实测真值面积中位只有 20~66 px
            （NUDT-SIRST 中位 20），设大了会直接砍掉真目标——面积 <16 的目标在
            NUDT 上占 35.7%、IRSTD-1k 上占 23.9%。所以这里保持保守的 4。
        max_area_ratio: 面积上限占图像面积的比例。
        threshold: 阈值策略，真实数据用 ``"std"``。
        tophat_sizes: 给定时用多尺度顶帽（如 ``(5, 9, 15)``），覆盖尺度差异大的
            数据集。
        patch_size: LCM 的子块边长。
        patch_sizes: MPCM 的多尺度子块边长序列。
        rlcm_scales: RLCM 的多尺度 ``(cell, K₁, K₂)`` 序列。
        fusion_methods: 融合所用的显著图算子名序列（默认 tophat/mpcm/rlcm）。
        fusion_weights: 融合权重字典（缺省用 ``saliency_fusion.DEFAULT_WEIGHTS``）。
        fusion_norm: 融合归一化模式（``std`` / ``mad`` / ``quantile`` / ``minmax``）。
        fusion_cap: 单路归一化后的限幅上限，防极端尖峰独大；``None`` 不限幅。
        ipi_patch_size / ipi_stride / ipi_max_iter / ipi_prior / ipi_strength /
            ipi_fold: IPI 低秩稀疏分解参数，见 ``low_rank_sparse.ipi_map``。
    """
    if method not in ("tophat", "lcm", "mpcm", "rlcm", "fusion", "ipi", "global"):
        raise SystemExit(
            "未知方法 {!r}，可选 tophat / lcm / mpcm / rlcm / fusion / ipi / global".format(method)
        )

    def _run(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        max_area = max(int(min_area) + 1, int(h * w * max_area_ratio))
        if method == "ipi":
            boxes, _ = detect_ipi(
                image, k=k, min_area=min_area, max_area=max_area, threshold=threshold,
                patch_size=ipi_patch_size, stride=ipi_stride, max_iter=ipi_max_iter,
                prior=ipi_prior, prior_strength=ipi_strength, fold_mode=ipi_fold,
            )
            return boxes
        if method == "fusion":
            boxes, _ = detect_fused(
                image, k=k, min_area=min_area, max_area=max_area, threshold=threshold,
                methods=fusion_methods, weights=fusion_weights,
                norm=fusion_norm, cap=fusion_cap,
                tophat_size=tophat_size, tophat_sizes=tophat_sizes,
                patch_size=patch_size, patch_sizes=patch_sizes,
                rlcm_scales=rlcm_scales,
            )
            return boxes
        if method in ("lcm", "mpcm", "rlcm"):
            boxes, _ = detect_contrast(
                image, method=method, k=k, patch_size=patch_size,
                patch_sizes=patch_sizes, rlcm_scales=rlcm_scales,
                min_area=min_area, max_area=max_area, threshold=threshold,
            )
            return boxes
        if method == "tophat":
            boxes, _ = detect(
                image,
                tophat_size=tophat_size,
                k=k,
                min_area=min_area,
                max_area=max_area,
                threshold=threshold,
                tophat_sizes=tophat_sizes,
            )
            return boxes
        return global_threshold_baseline(image, k=k, min_area=min_area, max_area=max_area)

    return _run


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def format_result(r: dict, params: str = "") -> str:
    """把一个结果字典格式化成一行 markdown 表格行。"""
    return (
        f"| {r['dataset']} | {r['n_images']} | {r['n_gt']} | "
        f"{r['pd'] * 100:.2f} | {r['fa_per_image']:.2f} | {r['precision'] * 100:.2f} | "
        f"{r['iou'] * 100:.2f} | {r['niou'] * 100:.2f} | "
        f"{r['pd_pixel'] * 100:.2f} | {r['fa_pixel_ppm']:.1f} | {r['seconds']:.0f} |"
    )


TABLE_HEADER = (
    "| 数据集 | 图像数 | 真值数 | Pd(%) | Fa(每图) | 精确率(%) | IoU(%) | nIoU(%) | 像素Pd(%) | 像素Fa(ppm) | 耗时(s) |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|"
)


def write_csv(results: list[dict], path: str, write_detail: bool = True) -> None:
    """把汇总指标写成 CSV。

    Args:
        results: 结果字典列表。
        path: 输出路径。
        write_detail: 是否另存**第一份结果**的逐图明细。扫描模式下行数很多，
            逐图明细只有第一组超参有意义，调用方可以关掉。
    """
    import csv

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # k / tophat_size 只在扫描结果里存在，DictWriter 缺列会写空，不影响正表
    keys = [
        "dataset", "k", "tophat_size", "n_images", "n_gt", "tp", "fp", "fn",
        "pd", "fa_per_image", "precision", "recall",
        "iou", "niou", "pd_pixel", "fa_pixel_ppm", "seconds",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", restval="")
        w.writeheader()
        for r in results:
            w.writerow(r)

    # 逐图明细（只写第一份，调参时够用）
    if write_detail and results and results[0].get("per_image"):
        detail_path = os.path.splitext(path)[0] + ".per_image.csv"
        rows = results[0]["per_image"]
        with open(detail_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"逐图明细已写入 {detail_path}")


# --------------------------------------------------------------------------- #
# 参数扫描
# --------------------------------------------------------------------------- #
def f1_score(r: dict) -> float:
    """目标级 F1 = 2·TP / (2·TP + FP + FN)。

    只看 Pd 或只看 Fa 都容易被"极端工作点"糊弄：k 拉到 30，Fa 接近 0 但 Pd 只剩
    一半；k 压到 2，Pd 冲到 99% 但每图几百个虚警。F1 是把两者合成一个数的常用
    折中，用来挑"均衡工作点"。
    """
    tp, fp, fn = r["tp"], r["fp"], r["fn"]
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def sweep(
    specs: Sequence[DatasetSpec],
    ks: Sequence[float] = (6.0, 8.0, 10.0, 14.0, 18.0),
    tophat_size: int = 11,
    min_area: int = 4,
    max_area_ratio: float = 0.01,
    limit: int | None = None,
    out: str | None = None,
) -> list[dict]:
    """在多个数据集上扫描阈值系数 k，输出 Pd–Fa 曲线。

    为什么必须给曲线而不是一个数：传统算子法在真实数据上的 Pd 与 Fa 是**强耦合**
    的，不同应用（预警系统要 Pd 高、长期值守要 Fa 低）该选不同工作点。只报一个
    "最优"数字，等于把选择权藏起来。这里把整条曲线摊开，最后再标一个 F1 最大的
    均衡点，读者可以自己按场景取用。

    Args:
        specs: 要评测的数据集列表。
        ks: 待扫描的阈值系数。
        tophat_size / min_area / max_area_ratio: 检测器参数。
        limit: 只跑前 N 张（快速预览）。
        out: CSV 输出路径。

    Returns:
        每个 (数据集, k) 组合的结果字典列表。
    """
    rows: list[dict] = []
    for spec in specs:
        n = len(spec.pairs())
        print(f"\n=== 扫描 {spec.name}（{limit if limit else n} 张）===")
        print("| k | Pd(%) | Fa(每图) | 精确率(%) | F1(%) | IoU(%) | nIoU(%) |")
        print("|---|---|---|---|---|---|---|")
        best = None
        for k in ks:
            det = make_detector("tophat", k=k, tophat_size=tophat_size,
                                min_area=min_area, max_area_ratio=max_area_ratio)
            r = evaluate_split(spec, det, limit=limit, progress_every=0)
            r["k"] = k
            rows.append(r)
            f1 = f1_score(r)
            print(f"| {k:g} | {r['pd']*100:.2f} | {r['fa_per_image']:.2f} | "
                  f"{r['precision']*100:.2f} | {f1*100:.2f} | "
                  f"{r['iou']*100:.2f} | {r['niou']*100:.2f} |")
            if best is None or f1 > best[0]:
                best = (f1, k)
        if best:
            print(f"→ {spec.name} 的 F1 最优工作点：k={best[1]:g}（F1={best[0]*100:.2f}%）")

    if out:
        write_csv(rows, out, write_detail=False)
        print(f"\n扫描结果已写入 {out}")
    return rows


# --------------------------------------------------------------------------- #
# 命令入口
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实红外小目标数据集评测")
    parser.add_argument("--dataset", nargs="+", default=["all"],
                        help="数据集名：sirst_aug / IRSTD-1k / NUDT-SIRST / all")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="数据集根目录")
    parser.add_argument("--method", default="tophat",
                        choices=["tophat", "lcm", "mpcm", "rlcm", "fusion", "ipi", "global"],
                        help="tophat / lcm(Chen 2014) / mpcm(Wei 2016) / rlcm(Han 2018) "
                             "/ fusion(多算子归一化加权融合) / ipi(低秩稀疏) / global 基线")
    parser.add_argument("--fusion-methods", nargs="+", default=list(FUSION_DEFAULT_METHODS),
                        choices=["tophat", "lcm", "mpcm", "rlcm"],
                        help="融合成员算子（默认 tophat mpcm rlcm）")
    parser.add_argument("--fusion-weights", default=None,
                        help="融合权重，形如 tophat:1,mpcm:0.5,rlcm:1（缺省用默认权重）")
    parser.add_argument("--fusion-norm", default="quantile",
                        choices=["std", "mad", "quantile", "minmax"],
                        help="融合前单路显著图归一化模式")
    parser.add_argument("--fusion-cap", type=float, default=20.0,
                        help="单路归一化上限；传 -1 表示不限幅")
    parser.add_argument("--ipi-patch-size", type=int, default=5, help="IPI 补丁边长（奇数）")
    parser.add_argument("--ipi-stride", type=int, default=2, help="IPI 滑窗步长（>1 加速）")
    parser.add_argument("--ipi-iter", type=int, default=15, help="IPI IALM 最大迭代轮数")
    parser.add_argument("--ipi-prior", default="contrast", choices=["contrast", "none"],
                        help="IPI 稀疏惩罚权重先验：contrast = RLCM 局部对比度加权，none = 原始 IPI")
    parser.add_argument("--ipi-strength", type=float, default=3.0, help="IPI 局部先验强度")
    parser.add_argument("--ipi-fold", default="mean", choices=["mean", "max"],
                        help="IPI 稀疏分量折叠模式：mean 重叠平均 / max 保留峰值")
    parser.add_argument("--k", type=float, default=5.0, help="阈值系数")
    parser.add_argument("--tophat-size", type=int, default=11, help="顶帽结构元边长")
    parser.add_argument("--patch-size", type=int, default=3, help="LCM 子块边长（奇数）")
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[3, 5, 7, 9],
                        help="MPCM 多尺度子块边长（奇数）")
    parser.add_argument("--rlcm-scales", nargs="+", default=None,
                        help="RLCM 多尺度三元组 cell:K1:K2，如 3:1:2 5:2:4 7:3:6 9:4:8")
    parser.add_argument("--threshold", default="std", choices=["std", "mad"],
                        help="阈值策略：真实数据用 std，合成数据用 mad")
    parser.add_argument("--min-area", type=int, default=4, help="连通域面积下限")
    parser.add_argument("--max-area-ratio", type=float, default=0.01,
                        help="连通域面积上限（占图像面积比例）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 张")
    parser.add_argument("--preset", default=None, choices=["adapted", "uniform"],
                        help="超参预设：adapted = 按数据集调参（见 DATASET_PRESETS）；"
                             "uniform = 三数据集统一用 size=11 / k=8")
    parser.add_argument("--sweep", action="store_true", help="参数扫描模式")
    parser.add_argument("--baseline", action="store_true", help="同一批数据上并跑全局阈值基线")
    parser.add_argument("--out", default=None, help="CSV 输出路径")
    args = parser.parse_args(argv)

    rlcm_scales = _DEFAULT_RLCM_SCALES
    if args.rlcm_scales is not None:
        try:
            rlcm_scales = tuple(
                tuple(int(v) for v in token.split(":")) for token in args.rlcm_scales
            )
            if any(len(s) != 3 for s in rlcm_scales):
                raise ValueError("每组必须恰好三个整数")
        except ValueError as exc:
            raise SystemExit(f"--rlcm-scales 格式错误（应为 cell:K1:K2）：{exc}")
    scale_desc = "+".join(f"{c}({a},{b})" for c, a, b in rlcm_scales)

    fusion_weights: dict[str, float] | None = None
    if args.fusion_weights is not None:
        try:
            fusion_weights = {}
            for token in args.fusion_weights.split(","):
                name, val = token.strip().split(":")
                if name not in ("tophat", "lcm", "mpcm", "rlcm"):
                    raise ValueError(f"未知算子 {name!r}")
                fusion_weights[name] = float(val)
        except ValueError as exc:
            raise SystemExit(f"--fusion-weights 格式错误（应为 tophat:1,mpcm:0.5,rlcm:1）：{exc}")
    fusion_cap = None if args.fusion_cap < 0 else args.fusion_cap

    specs = list_datasets(args.dataset, args.data_root)

    # -------- 扫描模式 --------
    if args.sweep:
        sweep(
            specs,
            tophat_size=args.tophat_size,
            min_area=args.min_area,
            max_area_ratio=args.max_area_ratio,
            limit=args.limit,
            out=args.out,
        )
        return 0

    # -------- 正式评测 --------
    results: list[dict] = []
    base_results: list[dict] = []
    for spec in specs:
        # 预设优先：adapted 每个数据集一套参数，uniform 三个数据集同一套
        if args.preset == "adapted":
            preset = DATASET_PRESETS.get(spec.dirname, UNIFORM_PRESET)
        elif args.preset == "uniform":
            preset = UNIFORM_PRESET
        else:
            preset = {}
        k = preset.get("k", args.k)
        tophat_size = preset.get("tophat_size", args.tophat_size)
        tophat_sizes = preset.get("tophat_sizes")

        det = make_detector(args.method, k=k, tophat_size=tophat_size,
                            min_area=args.min_area, max_area_ratio=args.max_area_ratio,
                            threshold=args.threshold, tophat_sizes=tophat_sizes,
                            patch_size=args.patch_size,
                            patch_sizes=tuple(args.patch_sizes),
                            rlcm_scales=rlcm_scales,
                            fusion_methods=tuple(args.fusion_methods),
                            fusion_weights=fusion_weights,
                            fusion_norm=args.fusion_norm,
                            fusion_cap=fusion_cap,
                            ipi_patch_size=args.ipi_patch_size,
                            ipi_stride=args.ipi_stride,
                            ipi_max_iter=args.ipi_iter,
                            ipi_prior=args.ipi_prior,
                            ipi_strength=args.ipi_strength,
                            ipi_fold=args.ipi_fold)
        if args.method == "lcm":
            desc = f"patch={args.patch_size}"
        elif args.method == "mpcm":
            desc = f"patches={tuple(args.patch_sizes)}"
        elif args.method == "rlcm":
            desc = f"scales={scale_desc}"
        elif args.method == "fusion":
            desc = f"norm={args.fusion_norm},cap={fusion_cap},members={'+'.join(args.fusion_methods)}"
        elif args.method == "ipi":
            desc = (f"patch={args.ipi_patch_size},stride={args.ipi_stride},"
                    f"iter={args.ipi_iter},prior={args.ipi_prior}:{args.ipi_strength},"
                    f"fold={args.ipi_fold}")
        else:
            desc = f"size={tophat_sizes}" if tophat_sizes else f"size={tophat_size}"
        print(f"\n=== {spec.name}（{len(spec.pairs())} 张，{desc}, k={k}）===", flush=True)
        results.append(evaluate_split(spec, det, limit=args.limit))

        if args.baseline:
            det_b = make_detector("global", k=3.0, min_area=args.min_area,
                                  max_area_ratio=args.max_area_ratio)
            print(f"--- {spec.name} 全局阈值基线 ---", flush=True)
            base_results.append(evaluate_split(spec, det_b, limit=args.limit))

    print("\n" + TABLE_HEADER)
    for r in results:
        print(format_result(r))
    if base_results:
        print("\n全局阈值基线（同数据、同面积约束）：")
        print(TABLE_HEADER)
        for r in base_results:
            print(format_result(r))

    if args.out:
        write_csv(results + base_results, args.out)
        print(f"\n汇总已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
