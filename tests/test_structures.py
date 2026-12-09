"""数据结构模块的单元测试。"""

from __future__ import annotations

import unittest

from algobox.structures import (
    BinaryHeap,
    LRUCache,
    UnionFind,
    count_components,
    heap_sort,
    nlargest,
    nsmallest,
)


class TestUnionFind(unittest.TestCase):
    def test_initial_state(self) -> None:
        uf = UnionFind(5)
        self.assertEqual(len(uf), 5)
        # 每个元素自成一类
        self.assertEqual(uf.find(0), 0)
        self.assertFalse(uf.connected(0, 1))

    def test_union_and_connected(self) -> None:
        uf = UnionFind(6)
        self.assertTrue(uf.union(0, 1))
        self.assertTrue(uf.union(2, 3))
        # 重复合并同一集合应返回 False
        self.assertFalse(uf.union(1, 0))
        self.assertTrue(uf.connected(0, 1))
        self.assertFalse(uf.connected(0, 2))
        self.assertEqual(len(uf), 4)

    def test_groups(self) -> None:
        uf = UnionFind(6)
        uf.union(0, 1)
        uf.union(1, 2)
        uf.union(4, 5)
        groups = uf.groups()
        # 应分成 {0,1,2} / {3} / {4,5} 三组
        self.assertEqual(len(groups), 3)
        sizes = sorted(len(v) for v in groups.values())
        self.assertEqual(sizes, [1, 2, 3])

    def test_long_chain_path_compression(self) -> None:
        # 构造一条长链，验证路径压缩后 find 不会因递归而爆栈
        n = 5000
        uf = UnionFind(n)
        for i in range(n - 1):
            uf.union(i, i + 1)
        self.assertEqual(len(uf), 1)
        # 压缩后所有节点的父节点应直接指向同一个根
        roots = {uf.find(i) for i in range(n)}
        self.assertEqual(len(roots), 1)

    def test_count_components(self) -> None:
        self.assertEqual(count_components(4, [(0, 1), (2, 3)]), 2)
        self.assertEqual(count_components(4, [(0, 1), (1, 2), (2, 3)]), 1)
        self.assertEqual(count_components(3, []), 3)

    def test_invalid_index(self) -> None:
        uf = UnionFind(3)
        with self.assertRaises(IndexError):
            uf.find(10)


class TestLRUCache(unittest.TestCase):
    def test_basic_eviction(self) -> None:
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)   # 访问 a，b 变成最久未用
        cache.put("c", 3)                     # 容量满，淘汰 b
        self.assertEqual(cache.get("b"), -1)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.get("c"), 3)

    def test_update_existing_key(self) -> None:
        cache = LRUCache(2)
        cache.put("x", 1)
        cache.put("x", 2)  # 更新已有键，不应增加条目数
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.get("x"), 2)

    def test_miss_returns_minus_one(self) -> None:
        cache = LRUCache(1)
        self.assertEqual(cache.get("nope"), -1)

    def test_order_iteration(self) -> None:
        cache = LRUCache(3)
        cache.put(1, "a")
        cache.put(2, "b")
        cache.put(3, "c")
        # 最近使用在前的顺序应为 3,2,1
        self.assertEqual(list(cache.keys()), [3, 2, 1])
        cache.get(1)  # 提升 1
        self.assertEqual(list(cache.keys()), [1, 3, 2])

    def test_contains_does_not_refresh(self) -> None:
        cache = LRUCache(2)
        cache.put(1, "a")
        cache.put(2, "b")
        self.assertIn(1, cache)
        # `in` 只查询，不应改变顺序
        self.assertEqual(list(cache.keys()), [2, 1])

    def test_invalid_capacity(self) -> None:
        with self.assertRaises(ValueError):
            LRUCache(0)


class TestBinaryHeap(unittest.TestCase):
    def test_min_heap_pop_order(self) -> None:
        heap = BinaryHeap([5, 1, 4, 2, 3])
        self.assertEqual(heap.peek(), 1)
        out = [heap.pop() for _ in range(5)]
        self.assertEqual(out, [1, 2, 3, 4, 5])

    def test_max_heap(self) -> None:
        heap = BinaryHeap([5, 1, 4, 2, 3], is_min=False)
        out = [heap.pop() for _ in range(5)]
        self.assertEqual(out, [5, 4, 3, 2, 1])

    def test_empty_errors(self) -> None:
        heap = BinaryHeap()
        with self.assertRaises(IndexError):
            heap.pop()
        with self.assertRaises(IndexError):
            heap.peek()

    def test_pushpop(self) -> None:
        heap = BinaryHeap([1, 3, 5])
        # 2 比堆顶 1 大但不该顶替，pushpop 应返回 1 且堆不变
        self.assertEqual(heap.pushpop(2), 1)
        self.assertEqual(heap.peek(), 2)
        # 0 应直接返回，不入堆
        self.assertEqual(heap.pushpop(0), 0)
        self.assertEqual(len(heap), 3)

    def test_heap_sort(self) -> None:
        self.assertEqual(heap_sort([3, 1, 2]), [1, 2, 3])
        self.assertEqual(heap_sort([3, 1, 2], reverse=True), [3, 2, 1])
        self.assertEqual(heap_sort([]), [])


class TestTopK(unittest.TestCase):
    def test_nlargest(self) -> None:
        data = [10, 4, 7, 90, 3, 55]
        self.assertEqual(nlargest(3, data), [90, 55, 10])
        # k 超过长度时返回全部（降序）
        self.assertEqual(nlargest(100, data), sorted(data, reverse=True))

    def test_nsmallest(self) -> None:
        data = [10, 4, 7, 90, 3, 55]
        self.assertEqual(nsmallest(2, data), [3, 4])
        self.assertEqual(nsmallest(0, data), [])

    def test_topk_with_key(self) -> None:
        words = ["apple", "hi", "banana", "ok"]
        top2 = nlargest(2, words, key=len)
        self.assertEqual([len(w) for w in top2], [6, 5])


if __name__ == "__main__":
    unittest.main()
