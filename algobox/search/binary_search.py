"""二分查找及其变体。

二分的坑几乎全在**边界**上。本模块统一采用"左闭右开"区间 ``[lo, hi)``
的写法：``while lo < hi``，收缩时 ``hi = mid`` 而非 ``mid - 1``。
这种写法不会死循环，也便于推导出 lower_bound / upper_bound。

提供四个函数：

* :func:`binary_search`：判断目标是否存在，返回任一匹配下标或 -1。
* :func:`lower_bound`：第一个 ``>= target`` 的位置（不存在返回 len）。
* :func:`upper_bound`：第一个 ``> target`` 的位置。
* :func:`search_rotated`：在"升序数组旋转后"的数组里查找目标。
"""

from __future__ import annotations

from typing import List, Sequence


def binary_search(nums: Sequence[int], target: int) -> int:
    """标准二分查找。

    Args:
        nums: 升序排列的序列（可含重复，返回任意一个匹配下标）。
        target: 目标值。

    Returns:
        命中则返回下标，否则返回 -1。
    """
    lo, hi = 0, len(nums)
    while lo < hi:              # 区间 [lo, hi) 非空时继续
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1        # 目标在右半区
        else:
            hi = mid            # 目标在左半区（mid 本身要保留在搜索范围内）
    return -1


def lower_bound(nums: Sequence[int], target: int) -> int:
    """返回第一个 ``>= target`` 的下标（即插入 target 后仍有序的最左位置）。

    若所有元素都小于 target，返回 ``len(nums)``。

    Example:
        >>> lower_bound([1, 2, 2, 2, 5], 2)
        1
        >>> lower_bound([1, 2, 2, 2, 5], 3)
        4
    """
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1        # mid 及左侧都严格小于 target，全部排除
        else:
            hi = mid            # mid 可能是答案，保留它
    return lo                   # lo == hi 即为第一个 >= target 的位置


def upper_bound(nums: Sequence[int], target: int) -> int:
    """返回第一个 ``> target`` 的下标。

    与 ``lower_bound`` 只差一个比较符号。两者配合可数出 target 的出现次数：
    ``upper_bound(t) - lower_bound(t)``。

    Example:
        >>> upper_bound([1, 2, 2, 2, 5], 2)
        4
    """
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] <= target:
            lo = mid + 1        # mid 及左侧都 <= target，全部排除
        else:
            hi = mid
    return lo


def count_occurrences(nums: Sequence[int], target: int) -> int:
    """统计有序数组中 target 出现的次数，O(log n)。"""
    return upper_bound(nums, target) - lower_bound(nums, target)


def search_rotated(nums: Sequence[int], target: int) -> int:
    """在旋转排序数组中查找（元素互不相同）。

    所谓旋转数组：把 ``[0,1,2,4,5,6,7]`` 旋转成 ``[4,5,6,7,0,1,2]``。
    关键观察：把区间一分为二后，**至少有一半是有序的**——判断哪半有序，
    若 target 落在有序那半的范围内就在那半找，否则去另一半。

    Returns:
        命中返回下标，否则 -1。
    """
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid

        if nums[lo] <= nums[mid]:
            # 左半 [lo, mid] 有序
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1     # target 在左半区间内
            else:
                lo = mid + 1     # 否则只能去右半找
        else:
            # 右半 [mid, hi] 有序
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1


def find_peak(nums: Sequence[int]) -> int:
    """返回"峰顶"下标：``nums[i]`` 大于左右相邻元素，O(log n)。

    用于山脉数组（先严格递增、再严格递减）。利用相邻比较判断在上坡还是下坡，
    每次可排除一半区间。
    """
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < nums[mid + 1]:
            lo = mid + 1         # 还在上坡，峰顶在右
        else:
            hi = mid             # 已在下坡或到达峰顶，峰顶在左（含 mid）
    return lo
