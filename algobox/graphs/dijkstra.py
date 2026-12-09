"""Dijkstra 最短路算法（堆优化版）。

适用前提：**所有边权非负**。存在负权边时请改用 Bellman-Ford / SPFA。

算法思想（贪心 + 松弛）
-----------------------
维护一个"已确定最短路"的集合。每轮从待定顶点中取出距离最小的那个，
用它的出边去**松弛**邻居：若 ``dist[u] + w < dist[v]``，说明绕道 u 更近，
更新 ``dist[v]`` 并把 v 的候选距离入堆。

复杂度
------
朴素实现 O(V²)；二叉堆优化后 O((V + E) log V)。本实现用惰性删除的堆：
每次更新距离都往堆里压一条新记录，弹出时若发现已过期（距离大于当前最优）
就跳过。这样不需要支持 decrease-key，代码更简单，复杂度仍为
O((V + E) log V)。
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

# 邻接表类型：节点 -> [(邻居, 边权), ...]
Graph = Dict[int, List[Tuple[int, float]]]


def dijkstra(graph: Graph, source: int) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    """计算从 source 出发到各点的最短距离与前驱。

    Args:
        graph: 邻接表。``graph[u]`` 是 u 的出边列表 ``[(v, w), ...]``。
               不在 graph 中的节点视为孤立点。
        source: 源点编号。

    Returns:
        ``(dist, prev)``：

        * ``dist[v]``：源点到 v 的最短距离，不可达则为 ``inf``；
        * ``prev[v]``：最短路树上 v 的前驱节点，源点与不可达点为 ``None``。
    """
    # dist 初始化为无穷大，源点为 0
    dist: Dict[int, float] = {node: float("inf") for node in graph}
    prev: Dict[int, Optional[int]] = {node: None for node in graph}
    dist[source] = 0.0

    # 堆中元素为 (当前距离, 节点)；Python 的 heapq 是最小堆，直接可用
    heap: List[Tuple[float, int]] = [(0.0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        # 惰性删除：这条记录已不是 u 的最优距离，跳过
        if d > dist.get(u, float("inf")):
            continue

        # 遍历 u 的所有出边，尝试松弛
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))  # 压入新候选，旧记录留给惰性删除

    return dist, prev


def reconstruct_path(prev: Dict[int, Optional[int]], source: int, target: int) -> List[int]:
    """依据前驱表还原 source → target 的路径。

    Returns:
        节点序列（含首尾）。不可达时返回空列表 ``[]``。
    """
    if target not in prev:
        return []
    path: List[int] = []
    cur: Optional[int] = target
    # 从终点沿前驱回溯到源点
    while cur is not None:
        path.append(cur)
        if cur == source:
            break
        cur = prev.get(cur)
    else:
        return []  # 回溯到 None 仍未遇到源点 → 不可达
    # 回溯得到的是逆序，反转成 source → target
    if path[-1] != source:
        return []
    return path[::-1]


def build_undirected(edges: List[Tuple[int, int, float]]) -> Graph:
    """由边列表构造无向图邻接表（每条边自动补反向边）。

    Args:
        edges: 三元组列表 ``(u, v, w)``。
    """
    graph: Graph = {}
    for u, v, w in edges:
        graph.setdefault(u, []).append((v, w))
        graph.setdefault(v, []).append((u, w))  # 无向边：v → u 同样存在
    return graph


def shortest_distance_matrix(graph: Graph) -> Dict[int, List[float]]:
    """对每个节点各跑一次 Dijkstra，得到全源距离表（稠密图可用）。

    Returns:
        ``{源点: [到各节点距离...]}``，节点按升序排列便于对比。

    复杂度 O(V · (V + E) log V)，仅适合中小规模图；稀疏大图可用
    Johnson 算法替代。
    """
    nodes = sorted(graph)
    result: Dict[int, List[float]] = {}
    for s in nodes:
        dist, _ = dijkstra(graph, s)
        result[s] = [dist.get(t, float("inf")) for t in nodes]
    return result
