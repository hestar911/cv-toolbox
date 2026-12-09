"""图算法模块的单元测试。"""

from __future__ import annotations

import unittest

from algobox.graphs import (
    build_undirected,
    detect_cycle,
    dfs_topo_sort,
    dijkstra,
    kahn_topo_sort,
    longest_path_in_dag,
    reconstruct_path,
)


class TestDijkstra(unittest.TestCase):
    def test_simple_graph(self) -> None:
        # 经典四节点带权无向图
        graph = build_undirected([
            (0, 1, 1),
            (0, 2, 4),
            (1, 2, 2),
            (1, 3, 5),
            (2, 3, 1),
        ])
        dist, prev = dijkstra(graph, 0)
        self.assertEqual(dist[0], 0)
        self.assertEqual(dist[1], 1)
        self.assertEqual(dist[2], 3)   # 0→1→2
        self.assertEqual(dist[3], 4)   # 0→1→2→3

        path = reconstruct_path(prev, 0, 3)
        self.assertEqual(path, [0, 1, 2, 3])

    def test_unreachable(self) -> None:
        graph = {0: [(1, 1)], 1: [(0, 1)], 2: []}  # 节点 2 是孤岛
        dist, prev = dijkstra(graph, 0)
        self.assertEqual(dist[2], float("inf"))
        self.assertEqual(reconstruct_path(prev, 0, 2), [])

    def test_directed_shortest(self) -> None:
        # 有向图：0→1 权 10 是"陷阱"，0→2→1 才是最短
        graph = {0: [(1, 10), (2, 1)], 2: [(1, 1)], 1: []}
        dist, _ = dijkstra(graph, 0)
        self.assertEqual(dist[1], 2)

    def test_source_to_self(self) -> None:
        graph = build_undirected([(0, 1, 2)])
        dist, prev = dijkstra(graph, 1)
        self.assertEqual(dist[1], 0)
        self.assertEqual(reconstruct_path(prev, 1, 1), [1])


class TestTopoSort(unittest.TestCase):
    def test_kahn_dag(self) -> None:
        graph = {0: [1, 2], 1: [3], 2: [3], 3: []}
        order = kahn_topo_sort(graph)
        self.assertIsNotNone(order)
        self.assertEqual(len(order), 4)
        # 验证拓扑性质：每条边的起点都排在终点之前
        pos = {n: i for i, n in enumerate(order)}
        for u, succs in graph.items():
            for v in succs:
                self.assertLess(pos[u], pos[v])

    def test_cycle_detection(self) -> None:
        graph = {0: [1], 1: [2], 2: [0]}
        self.assertIsNone(kahn_topo_sort(graph))
        self.assertTrue(detect_cycle(graph))

    def test_no_cycle(self) -> None:
        graph = {0: [1], 1: []}
        self.assertFalse(detect_cycle(graph))

    def test_dfs_matches_kahn_validity(self) -> None:
        graph = {0: [1, 2], 1: [3], 2: [3], 3: [4], 4: []}
        order = dfs_topo_sort(graph)
        self.assertIsNotNone(order)
        pos = {n: i for i, n in enumerate(order)}
        for u, succs in graph.items():
            for v in succs:
                self.assertLess(pos[u], pos[v])

    def test_dfs_cycle(self) -> None:
        self.assertIsNone(dfs_topo_sort({0: [1], 1: [0]}))

    def test_longest_path(self) -> None:
        graph = {0: [1], 1: [2], 2: []}
        # 每条边权 1，最长路径 0→1→2 长度为 2
        dp = longest_path_in_dag(graph)
        self.assertEqual(dp[2], 2.0)
        # 指定权重的关键路径
        weights = {(0, 1): 3.0, (1, 2): 4.0}
        dp2 = longest_path_in_dag(graph, weights)
        self.assertEqual(dp2[2], 7.0)

    def test_longest_path_with_cycle_raises(self) -> None:
        with self.assertRaises(ValueError):
            longest_path_in_dag({0: [1], 1: [0]})


if __name__ == "__main__":
    unittest.main()
