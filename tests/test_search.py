"""二分查找模块的单元测试。"""

from __future__ import annotations

import unittest

from algobox.search import (
    binary_search,
    count_occurrences,
    find_peak,
    lower_bound,
    search_rotated,
    upper_bound,
)


class TestBinarySearch(unittest.TestCase):
    def test_found_and_missing(self) -> None:
        nums = [1, 3, 5, 7, 9]
        self.assertEqual(binary_search(nums, 1), 0)
        self.assertEqual(binary_search(nums, 9), 4)
        self.assertIn(binary_search(nums, 5), (2,))  # 唯一命中位置
        self.assertEqual(binary_search(nums, 4), -1)

    def test_empty(self) -> None:
        self.assertEqual(binary_search([], 1), -1)

    def test_single(self) -> None:
        self.assertEqual(binary_search([7], 7), 0)
        self.assertEqual(binary_search([7], 1), -1)


class TestBounds(unittest.TestCase):
    def test_lower_bound(self) -> None:
        nums = [1, 2, 2, 2, 5]
        self.assertEqual(lower_bound(nums, 2), 1)
        self.assertEqual(lower_bound(nums, 3), 4)
        self.assertEqual(lower_bound(nums, 0), 0)   # 比所有元素都小
        self.assertEqual(lower_bound(nums, 9), 5)   # 比所有元素都大 → len
        self.assertEqual(lower_bound([], 3), 0)

    def test_upper_bound(self) -> None:
        nums = [1, 2, 2, 2, 5]
        self.assertEqual(upper_bound(nums, 2), 4)
        self.assertEqual(upper_bound(nums, 5), 5)
        self.assertEqual(upper_bound(nums, 0), 0)

    def test_count_occurrences(self) -> None:
        nums = [1, 2, 2, 2, 5]
        self.assertEqual(count_occurrences(nums, 2), 3)
        self.assertEqual(count_occurrences(nums, 1), 1)
        self.assertEqual(count_occurrences(nums, 4), 0)


class TestRotatedSearch(unittest.TestCase):
    def test_various_rotations(self) -> None:
        cases = [
            ([4, 5, 6, 7, 0, 1, 2], 0, 4),
            ([4, 5, 6, 7, 0, 1, 2], 3, -1),
            ([4, 5, 6, 7, 0, 1, 2], 7, 3),
            ([1], 0, -1),
            ([3, 1], 1, 1),
            ([5, 1, 3], 5, 0),
        ]
        for nums, target, expected in cases:
            with self.subTest(nums=nums, target=target):
                self.assertEqual(search_rotated(nums, target), expected)


class TestFindPeak(unittest.TestCase):
    def test_peak_positions(self) -> None:
        self.assertEqual(find_peak([1, 3, 5, 4, 2]), 2)
        self.assertEqual(find_peak([0, 10, 5, 2]), 1)
        self.assertEqual(find_peak([1, 2, 3, 4]), 3)  # 单调递增 → 末尾


if __name__ == "__main__":
    unittest.main()
