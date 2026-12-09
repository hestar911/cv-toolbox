"""排序算法模块的单元测试。

核心策略：用随机数据把每个排序结果与内置 ``sorted`` 对比，
并单独验证"稳定性"这一无法靠数值比较发现的属性。
"""

from __future__ import annotations

import random
import unittest

from algobox.sorting import (
    counting_sort,
    heap_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
)


class TestSortingCorrectness(unittest.TestCase):
    def setUp(self) -> None:
        # 固定随机种子，保证测试可复现
        random.seed(42)
        self.datasets = [
            [],
            [1],
            [2, 1],
            [5, 5, 5, 5],
            [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5],
            [random.randint(-100, 100) for _ in range(200)],
            list(range(50, 0, -1)),        # 逆序
            list(range(50)),               # 已排序
        ]

    def test_all_sorts_match_builtin(self) -> None:
        algorithms = [insertion_sort, merge_sort, quick_sort, heap_sort]
        for data in self.datasets:
            expected = sorted(data)
            for algo in algorithms:
                with self.subTest(algo=algo.__name__, data=data[:5]):
                    self.assertEqual(algo(data), expected)

    def test_heap_sort_reverse(self) -> None:
        data = [3, 1, 2]
        self.assertEqual(heap_sort(data, reverse=True), [3, 2, 1])

    def test_input_not_mutated(self) -> None:
        # 所有函数都应返回新列表，不能改动入参
        data = [3, 1, 2]
        snapshot = data[:]
        for algo in (insertion_sort, merge_sort, quick_sort, heap_sort):
            algo(data)
        self.assertEqual(data, snapshot)


class TestSortingStability(unittest.TestCase):
    def test_merge_sort_is_stable(self) -> None:
        # 用元组 (值, 原始序号) 排序，检查相等值是否保持原顺序
        data = [(1, 0), (0, 1), (1, 2), (0, 3), (1, 4)]
        out = merge_sort(data)
        values = [v for v, _ in out]
        self.assertEqual(values, [0, 0, 1, 1, 1])
        # 值 0 的原始下标应为 [1, 3]，值 1 的应为 [0, 2, 4]
        self.assertEqual([i for v, i in out if v == 0], [1, 3])
        self.assertEqual([i for v, i in out if v == 1], [0, 2, 4])

    def test_quick_sort_many_duplicates(self) -> None:
        # 三路划分的意义：大量重复元素时仍应正确处理（且不退化）
        data = [7] * 1000 + [1] * 1000 + [5] * 1000
        out = quick_sort(data)
        self.assertEqual(out, sorted(data))


class TestCountingSort(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(counting_sort([4, 2, 2, 8, 3, 3, 1]), [1, 2, 2, 3, 3, 4, 8])

    def test_empty(self) -> None:
        self.assertEqual(counting_sort([]), [])

    def test_negative_raises(self) -> None:
        with self.assertRaises(ValueError):
            counting_sort([1, -1, 2])

    def test_explicit_max_value(self) -> None:
        self.assertEqual(counting_sort([2, 0, 2], max_value=5), [0, 2, 2])


if __name__ == "__main__":
    unittest.main()
