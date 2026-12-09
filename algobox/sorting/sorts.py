"""经典排序算法集合。

每个函数都遵循同一套约定：

* 输入任意可迭代对象，**返回新列表**，不修改原数据；
* 元素必须支持 ``<`` 比较；
* 标注时间/空间复杂度与是否**稳定**（相等元素保持原相对顺序）。

| 算法 | 平均 | 最坏 | 空间 | 稳定 |
|------|------|------|------|------|
| 插入排序 | O(n²) | O(n²) | O(1) | 是 |
| 归并排序 | O(n log n) | O(n log n) | O(n) | 是 |
| 快速排序（三路） | O(n log n) | O(n²) | O(log n) | 否 |
| 堆排序 | O(n log n) | O(n log n) | O(1) | 否 |
| 计数排序 | O(n + k) | O(n + k) | O(k) | 是 |

工程上一般直接用 ``sorted()``（Timsort，稳定，自适应）；这里实现它们
是为了理解原理与应对面试/教学场景。
"""

from __future__ import annotations

from typing import Any, List


def insertion_sort(items: List[Any]) -> List[Any]:
    """插入排序：把每个元素插入到前面已排好序的部分中。

    几乎有序的数据上接近 O(n)，是 Timsort 处理小段时的底层算法。

    Args:
        items: 待排序列表（不会被修改，内部先复制）。
    """
    arr = list(items)
    # 从第二个元素开始，逐个向左插入到正确位置
    for i in range(1, len(arr)):
        cur = arr[i]
        j = i - 1
        # 把所有比 cur 大的元素向右挪一位，为 cur 腾出位置
        while j >= 0 and arr[j] > cur:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = cur
    return arr


def merge_sort(items: List[Any]) -> List[Any]:
    """归并排序（自顶向下分治），稳定排序。

    思路：递归把数组一分为二，分别排好序后，用双指针线性合并。
    合并时"左边元素 <= 右边元素就取左边"，保证相等元素的相对顺序不变。
    """
    arr = list(items)
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return _merge(left, right)


def _merge(left: List[Any], right: List[Any]) -> List[Any]:
    """合并两个已排序列表，稳定。"""
    out: List[Any] = []
    i = j = 0
    # 双指针同时推进，每次取较小的那个
    while i < len(left) and j < len(right):
        # 用 <= 而不是 <，相等时优先取左边，这是稳定性的关键
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    # 剩余部分直接接上（左右最多一边还有剩）
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def quick_sort(items: List[Any]) -> List[Any]:
    """快速排序（三路划分版，对含大量重复元素的数据更友好）。

    普通的两路划分在"所有元素相等"时会退化成 O(n²)；三路划分把数组切成
    ``< pivot | == pivot | > pivot`` 三段，重复元素一次到位，避免这种退化。

    递归用**显式栈**实现，避免极端数据（如已排好序的大数组）触发
    Python 的递归深度限制。
    """
    arr = list(items)
    if len(arr) <= 1:
        return arr

    # 栈里存待处理的区间 [lo, hi)；用迭代替递归，规避 RecursionError
    stack = [(0, len(arr) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        pivot = arr[lo]  # 取区间首元素作基准（简单起见，不做随机化）
        lt, gt, i = lo, hi, lo  # [lo,lt) < pivot, (gt,hi] > pivot, 中间是 == pivot
        while i <= gt:
            if arr[i] < pivot:
                # 比基准小：换到左段末尾，左段右移一位
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif arr[i] > pivot:
                # 比基准大：换到右段，右段左移；i 不前进（换来的元素还没判断）
                arr[gt], arr[i] = arr[i], arr[gt]
                gt -= 1
            else:
                i += 1  # 等于基准，留在中段
        # 接下来只需处理左右两个不含基准的子区间
        stack.append((lo, lt - 1))
        stack.append((gt + 1, hi))
    return arr


def heap_sort(items: List[Any], reverse: bool = False) -> List[Any]:
    """原地堆排序：先把数组建成大顶堆，再反复把堆顶换到末尾。

    整个过程只用原数组，额外空间 O(1)。
    """
    arr = list(items)
    n = len(arr)

    def sift_down(start: int, end: int) -> None:
        """在 [start, end] 范围内把 start 处的元素下沉，维持大顶堆。"""
        root = start
        while 2 * root + 1 <= end:
            child = 2 * root + 1
            # 选较大的孩子作为交换对象
            if child + 1 <= end and arr[child] < arr[child + 1]:
                child += 1
            if arr[root] < arr[child]:
                arr[root], arr[child] = arr[child], arr[root]
                root = child
            else:
                break

    # 第一步：自底向上建大顶堆
    for start in range(n // 2 - 1, -1, -1):
        sift_down(start, n - 1)

    # 第二步：每次把当前最大值（堆顶）换到未排序区末尾，再修复堆
    for end in range(n - 1, 0, -1):
        arr[0], arr[end] = arr[end], arr[0]
        sift_down(0, end - 1)

    return arr[::-1] if reverse else arr


def counting_sort(items: List[int], max_value: int | None = None) -> List[int]:
    """计数排序：适用于**取值范围较小**的非负整数，线性时间。

    Args:
        items: 非负整数列表。
        max_value: 最大值上界；为 ``None`` 时从数据中自动求。

    Raises:
        ValueError: 出现负数元素时（计数排序要求非负）。
    """
    arr = list(items)
    if not arr:
        return []
    if min(arr) < 0:
        raise ValueError("计数排序只支持非负整数")

    hi = max(arr) if max_value is None else max_value
    # counts[v] 统计值 v 出现的次数
    counts = [0] * (hi + 1)
    for v in arr:
        counts[v] += 1

    # 按值从小到大把元素铺回结果列表
    out: List[int] = []
    for v, c in enumerate(counts):
        if c:
            out.extend([v] * c)
    return out
