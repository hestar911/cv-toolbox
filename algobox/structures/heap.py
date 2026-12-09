"""二叉堆（手写实现，不依赖 ``heapq``）。

堆是一棵完全二叉树，用**数组**存储即可：下标 ``i`` 的左右孩子分别是
``2i+1`` 与 ``2i+2``，父节点是 ``(i-1)//2``。这种编码没有空洞，
且"完全二叉树 + 数组"天然保证树高为 ⌊log₂n⌋。

本模块提供：

* :class:`BinaryHeap`：支持最小堆 / 最大堆，O(log n) 的 push / pop，
  O(n) 的批量建堆（Floyd 自底向上调整，比逐个 push 的 O(n log n) 更快）。
* :func:`heap_sort`：借助堆完成原地排序。
* :func:`nlargest` / :func:`nsmallest`：基于大小为 k 的堆求 top-k，
  当 k 远小于 n 时为 O(n log k)，优于全排序的 O(n log n)。
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Optional


class BinaryHeap:
    """二叉堆。

    Args:
        items: 初始元素；提供时会调用 ``heapify`` 以 O(n) 建成堆。
        is_min: ``True`` 建最小堆（堆顶最小），``False`` 建最大堆。
        key: 可选排序键函数，默认为元素本身。

    Example:
        >>> h = BinaryHeap([5, 1, 4, 2, 3])
        >>> h.peek()
        1
        >>> [h.pop() for _ in range(3)]
        [1, 2, 3]
    """

    __slots__ = ("_data", "_is_min", "_key")

    def __init__(
        self,
        items: Optional[Iterable[Any]] = None,
        is_min: bool = True,
        key: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self._data: List[Any] = list(items) if items is not None else []
        self._is_min = is_min
        self._key = key or (lambda x: x)
        if self._data:
            self._heapify()

    # ---------- 内部工具 ----------

    def _better(self, a: Any, b: Any) -> bool:
        """判断元素 a 是否应排在 b 之上（即 a 更接近堆顶）。"""
        ka, kb = self._key(a), self._key(b)
        return ka < kb if self._is_min else ka > kb

    def _sift_up(self, i: int) -> None:
        """把下标 i 的元素向上冒泡到合适位置（用于 push 之后修复堆序）。"""
        data = self._data
        while i > 0:
            parent = (i - 1) // 2
            if self._better(data[i], data[parent]):
                data[i], data[parent] = data[parent], data[i]
                i = parent
            else:
                break  # 已满足堆序，提前结束

    def _sift_down(self, i: int) -> None:
        """把下标 i 的元素向下沉降到合适位置（用于 pop / heapify）。"""
        data, n = self._data, len(self._data)
        while True:
            chosen = i
            left, right = 2 * i + 1, 2 * i + 2
            # 在"自己、左孩子、右孩子"三者中选出最该在堆顶的那个
            if left < n and self._better(data[left], data[chosen]):
                chosen = left
            if right < n and self._better(data[right], data[chosen]):
                chosen = right
            if chosen == i:
                break  # 自己已是最优，无需继续下沉
            data[i], data[chosen] = data[chosen], data[i]
            i = chosen

    def _heapify(self) -> None:
        """O(n) 批量建堆：从最后一个非叶节点倒着往前逐个下沉。

        为什么是 O(n)：越靠近底层的节点下沉距离越短，求和后是线性级。
        """
        for i in range(len(self._data) // 2 - 1, -1, -1):
            self._sift_down(i)

    # ---------- 对外接口 ----------

    def push(self, item: Any) -> None:
        """入堆，O(log n)。"""
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def pop(self) -> Any:
        """弹出并返回堆顶元素，O(log n)。

        做法：把末尾元素换到根，删掉末尾，再让新根下沉。
        """
        if not self._data:
            raise IndexError("空堆不能 pop")
        data = self._data
        top = data[0]
        last = data.pop()
        if data:  # 若还有元素，把原来的末尾元素放到根位置再下沉
            data[0] = last
            self._sift_down(0)
        return top

    def peek(self) -> Any:
        """只读堆顶，不删除，O(1)。"""
        if not self._data:
            raise IndexError("空堆没有堆顶")
        return self._data[0]

    def pushpop(self, item: Any) -> Any:
        """合并的"先 push 再 pop"，O(log n)，只做一次下沉。

        语义上等价于 ``push(item)`` 之后再 ``pop()``，但避免了
        "上浮一次 + 下沉一次"的重复调整，适合维护固定大小的 top-k 堆。
        """
        if self._data and self._better(self._data[0], item):
            # 原堆顶更该留下：顶替掉它，让旧堆顶成为返回值
            top = self._data[0]
            self._data[0] = item
            self._sift_down(0)
            return top
        # 新元素不配进堆，直接作为返回值
        return item

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def __iter__(self):
        """迭代顺序不保证有序（那是堆的内部数组顺序）。"""
        return iter(self._data)

    def __repr__(self) -> str:
        kind = "min" if self._is_min else "max"
        return f"BinaryHeap({kind}, {self._data})"


def heap_sort(items: Iterable[Any], reverse: bool = False) -> List[Any]:
    """堆排序（非原地版本，返回新列表）。

    复杂度：时间 O(n log n)，额外空间 O(n)。
    与快排相比：最坏情况仍是 O(n log n)，但常数更大、且不稳定。

    Args:
        items: 待排序元素。
        reverse: ``True`` 表示降序。
    """
    # 降序 = 用最小堆 + 反复弹最小值会得到升序，所以降序就建最大堆
    heap = BinaryHeap(items, is_min=not reverse)
    return [heap.pop() for _ in range(len(heap))]


def nlargest(k: int, items: Iterable[Any], key: Optional[Callable[[Any], Any]] = None) -> List[Any]:
    """返回最大的 k 个元素（降序）。

    用大小为 k 的**最小堆**维护候选：堆顶是当前 k 个里最小的那个，
    新元素只要大于堆顶就顶替它。复杂度 O(n log k)。

    Args:
        k: 需要的元素个数，超过总长度时自动截断。
        items: 数据源。
        key: 排序键，默认为元素本身。
    """
    if k <= 0:
        return []
    kf = key or (lambda x: x)
    # 用最小值堆存候选大元素；比较用 key
    heap = BinaryHeap(is_min=True, key=kf)
    for x in items:
        if len(heap) < k:
            heap.push(x)
        elif kf(x) > kf(heap.peek()):
            # 比当前候选中最小的还大 → 替换掉它
            heap.pushpop(x)
    # 弹出得到升序，反转成降序输出
    return sorted((heap.pop() for _ in range(len(heap))), key=kf, reverse=True)


def nsmallest(k: int, items: Iterable[Any], key: Optional[Callable[[Any], Any]] = None) -> List[Any]:
    """返回最小的 k 个元素（升序）。思路与 :func:`nlargest` 对称。"""
    if k <= 0:
        return []
    kf = key or (lambda x: x)
    heap = BinaryHeap(is_min=False, key=kf)  # 用最大堆存候选小元素
    for x in items:
        if len(heap) < k:
            heap.push(x)
        elif kf(x) < kf(heap.peek()):
            heap.pushpop(x)
    return sorted((heap.pop() for _ in range(len(heap))), key=kf)
