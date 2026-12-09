"""动态规划模块的单元测试。"""

from __future__ import annotations

import unittest

from algobox.dp import (
    coin_change,
    edit_distance,
    fib,
    fib_memo,
    knapsack_01,
    knapsack_01_items,
    lcs,
    lis_length,
    lis_length_fast,
    max_subarray_sum,
)


class TestFibonacci(unittest.TestCase):
    def test_values(self) -> None:
        expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
        for i, val in enumerate(expected):
            self.assertEqual(fib(i), val)
            self.assertEqual(fib_memo(i), val)

    def test_negative(self) -> None:
        with self.assertRaises(ValueError):
            fib(-1)


class TestLIS(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(lis_length([10, 9, 2, 5, 3, 7, 101, 18]), 4)
        self.assertEqual(lis_length_fast([10, 9, 2, 5, 3, 7, 101, 18]), 4)

    def test_strictly_increasing(self) -> None:
        # 严格递增：重复值不能延长序列
        self.assertEqual(lis_length([1, 2, 2, 3]), 3)
        self.assertEqual(lis_length_fast([1, 2, 2, 3]), 3)

    def test_empty_and_single(self) -> None:
        self.assertEqual(lis_length([]), 0)
        self.assertEqual(lis_length_fast([]), 0)
        self.assertEqual(lis_length([5]), 1)

    def test_both_versions_agree(self) -> None:
        import random
        random.seed(7)
        for _ in range(20):
            data = [random.randint(0, 20) for _ in range(15)]
            self.assertEqual(lis_length(data), lis_length_fast(data))


class TestKnapsack(unittest.TestCase):
    def test_classic_case(self) -> None:
        # 经典教材用例：容量 8
        weights = [2, 3, 4, 5]
        values = [3, 4, 5, 6]
        self.assertEqual(knapsack_01(weights, values, 8), 10)  # 选 3kg+5kg 或 2+3+... 

    def test_items_trace(self) -> None:
        weights = [2, 3, 4, 5]
        values = [3, 4, 5, 6]
        best, chosen = knapsack_01_items(weights, values, 8)
        self.assertEqual(best, 10)
        # 校验所选物品总重不超容量、总价值等于最优值
        self.assertLessEqual(sum(weights[i] for i in chosen), 8)
        self.assertEqual(sum(values[i] for i in chosen), best)

    def test_zero_capacity(self) -> None:
        self.assertEqual(knapsack_01([1, 2], [10, 20], 0), 0)

    def test_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            knapsack_01([1, 2], [1], 3)


class TestStrings(unittest.TestCase):
    def test_lcs(self) -> None:
        self.assertEqual(lcs("ABCBDAB", "BDCABA"), 4)
        self.assertEqual(lcs("abc", "abc"), 3)
        self.assertEqual(lcs("abc", "def"), 0)
        self.assertEqual(lcs("", "abc"), 0)

    def test_edit_distance(self) -> None:
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("same", "same"), 0)
        self.assertEqual(edit_distance("abc", ""), 3)


class TestMisc(unittest.TestCase):
    def test_max_subarray(self) -> None:
        self.assertEqual(max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]), 6)
        self.assertEqual(max_subarray_sum([-5, -2, -9]), -2)  # 全负数取最大单元素
        self.assertEqual(max_subarray_sum([1]), 1)

    def test_max_subarray_empty(self) -> None:
        with self.assertRaises(ValueError):
            max_subarray_sum([])

    def test_coin_change(self) -> None:
        self.assertEqual(coin_change([1, 2, 5], 11), 3)   # 5+5+1
        self.assertEqual(coin_change([2], 3), -1)          # 无法凑出
        self.assertEqual(coin_change([1], 0), 0)
        self.assertEqual(coin_change([2, 5], 11), 4)       # 5+2+2+2


if __name__ == "__main__":
    unittest.main()
