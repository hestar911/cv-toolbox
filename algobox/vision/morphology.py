"""形态学算子（纯 NumPy 实现）。

形态学以**集合**的视角处理二值图像：用一个称为"结构元"（structuring element,
SE）的小窗口在图上滑动，根据窗口内前景像素的分布决定中心像素的取值。

四个基本算子：

* **腐蚀 erode**：窗口中只要有背景，中心就变背景 → 前景区域"收缩"。
* **膨胀 dilate**：窗口中只要有前景，中心就变前景 → 前景区域"扩大"。
* **开运算 opening** = 先腐蚀后膨胀：断开细连接、去掉小噪点，整体尺寸基本不变。
* **闭运算 closing** = 先膨胀后腐蚀：填补小孔洞、连接断裂。

工业检测里常见套路：``开运算去噪 → 闭运算补洞 → 连通域标记 → 外接框定位``。

附带 :func:`label_connected_components`（两遍扫描 + 并查集）与
:func:`bounding_boxes`，正好对应"轮廓检测"环节的前半段。
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..structures.union_find import UnionFind


def _as_binary(img: np.ndarray) -> np.ndarray:
    """把输入转成 bool 二值图；非二值输入按 > 0 处理。"""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError("形态学算子只接受 2D 图像")
    return arr > 0


def _default_se(size: int) -> np.ndarray:
    """构造 ``size × size`` 的全 1 方形结构元。"""
    if size < 1 or size % 2 == 0:
        raise ValueError("结构元尺寸必须为正奇数")
    return np.ones((size, size), dtype=bool)


def erode(binary: np.ndarray, se: np.ndarray | None = None, size: int = 3) -> np.ndarray:
    """腐蚀：结构元覆盖窗口内**全部**为前景时，中心才保留为前景。

    在实现上等价于对二值图做"最小值滤波"——窗口里出现 0 结果就是 0。

    Args:
        binary: 输入二值图。
        se: 结构元（bool），缺省用全 1 方形。
        size: 未提供 se 时使用的方形尺寸。
    """
    img = _as_binary(binary)
    se = _default_se(size) if se is None else np.asarray(se, dtype=bool)
    if se.shape[0] % 2 == 0 or se.shape[1] % 2 == 0:
        raise ValueError("结构元尺寸必须为奇数")

    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="constant", constant_values=False)
    windows = sliding_window_view(padded, se.shape)  # (H, W, kh, kw)

    # 只在结构元为 True 的位置参与判定，其余位置视为"不要求"
    # out = 所有 SE 位置都为 True 才 True
    required = windows[:, :, se]          # 选出 SE 覆盖到的像素 -> (H, W, n)
    return required.all(axis=-1)


def dilate(binary: np.ndarray, se: np.ndarray | None = None, size: int = 3) -> np.ndarray:
    """膨胀：结构元覆盖窗口内**存在**前景时，中心变为前景。

    等价于二值图的"最大值滤波"。
    """
    img = _as_binary(binary)
    se = _default_se(size) if se is None else np.asarray(se, dtype=bool)
    if se.shape[0] % 2 == 0 or se.shape[1] % 2 == 0:
        raise ValueError("结构元尺寸必须为奇数")

    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="constant", constant_values=False)
    windows = sliding_window_view(padded, se.shape)
    considered = windows[:, :, se]
    return considered.any(axis=-1)


def opening(binary: np.ndarray, size: int = 3) -> np.ndarray:
    """开运算 = 先腐蚀后膨胀。用于去除细小噪点、断开狭窄连接。"""
    return dilate(erode(binary, size=size), size=size)


def closing(binary: np.ndarray, size: int = 3) -> np.ndarray:
    """闭运算 = 先膨胀后腐蚀。用于填补小孔洞、连接邻近区域。"""
    return erode(dilate(binary, size=size), size=size)


def label_connected_components(
    binary: np.ndarray, connectivity: int = 8
) -> tuple[np.ndarray, int]:
    """连通域标记（两遍扫描 + 并查集），返回标签图与连通域个数。

    第一遍：逐像素扫描，为前景像素分配临时标签；若它与已扫描的邻居同属前景，
    把这些标签用并查集合并（等价地认为它们属于同一集合）。

    第二遍：把临时标签替换为其并查集代表元，并重新压缩成连续的 ``1..k``。

    Args:
        binary: 输入二值图。
        connectivity: 4 或 8，分别表示 4 邻域 / 8 邻域连通。

    Returns:
        ``(labels, count)``：``labels[y, x]`` 为 0 表示背景，``1..count`` 为连通域编号。
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity 只能是 4 或 8")
    img = _as_binary(binary)
    h, w = img.shape

    # 临时标签：0 表示背景/未标记；上限 h*w 足够区分所有像素
    labels = np.zeros((h, w), dtype=np.int64)
    uf = UnionFind(h * w)  # 每个像素一个节点，用它管理"标签等价关系"

    # 需要检查的"已扫描"邻居偏移（相对于当前像素，都在左上方向）
    if connectivity == 8:
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]
    else:
        offsets = [(-1, 0), (0, -1)]

    next_label = 0
    for y in range(h):
        for x in range(w):
            if not img[y, x]:
                continue
            # 收集邻居中已标记的像素的临时标签
            neighbor_labels = []
            for dy, dx in offsets:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] > 0:
                    neighbor_labels.append(int(labels[ny, nx]))

            if not neighbor_labels:
                # 全新连通域：分配新标签
                next_label += 1
                labels[y, x] = next_label
            else:
                # 沿用最小标签，并把所有候选标签合并到同一集合
                smallest = min(neighbor_labels)
                labels[y, x] = smallest
                for lb in neighbor_labels:
                    uf.union(smallest, lb)

    # 第二遍：用 find 结果把标签收敛到唯一代表元，再重新编号成 1..k
    remap: dict[int, int] = {}
    result = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            if labels[y, x] == 0:
                continue
            root = uf.find(int(labels[y, x]))
            if root not in remap:
                remap[root] = len(remap) + 1  # 连续编号
            result[y, x] = remap[root]

    return result, len(remap)


def bounding_boxes(labels: np.ndarray, count: int | None = None) -> list[tuple[int, int, int, int]]:
    """为每个连通域计算外接矩形。

    Returns:
        列表，第 i 项对应标签 ``i+1``，元素为 ``(x, y, w, h)``
        （左上角坐标与宽高），与 OpenCV ``boundingRect`` 的输出顺序一致。
    """
    if count is None:
        count = int(labels.max())
    boxes: list[tuple[int, int, int, int]] = []
    for label in range(1, count + 1):
        ys, xs = np.where(labels == label)
        if ys.size == 0:
            continue  # 该标签不存在（标注可能被压缩过）
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        boxes.append((x0, y0, x1 - x0 + 1, y1 - y0 + 1))
    return boxes


def region_area(labels: np.ndarray, label: int) -> int:
    """统计指定标签连通域的像素面积。"""
    return int(np.count_nonzero(labels == label))
