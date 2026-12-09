"""拓扑排序（Kahn 算法 + DFS 两种实现）。

拓扑排序把有向无环图（DAG）的顶点排成一个线性序列，使得对每条有向边
``u → v``，u 都排在 v 之前。典型用途：任务依赖调度、课程先修关系、
构建系统（Make / Bazel）的编译顺序。

两种经典做法：

* **Kahn（BFS）**：反复取出入度为 0 的节点。若最后输出的节点数少于总数，
  说明图中有环——这也是**环检测**的常用手段。
* **DFS**：深度优先搜索，节点在"后序"位置入栈，最后反转即得拓扑序。

本模块同时实现两者，便于交叉验证。
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

# 有向图邻接表：节点 -> 后继节点列表
Digraph = Dict[int, List[int]]


def kahn_topo_sort(graph: Digraph) -> Optional[List[int]]:
    """Kahn 算法拓扑排序。

    Args:
        graph: 有向图邻接表。只出现在值列表里的节点（没有出边）也会被纳入。

    Returns:
        拓扑序列表；**若图中存在环则返回 ``None``**。

    Example:
        >>> kahn_topo_sort({0: [1, 2], 1: [3], 2: [3], 3: []})
        [0, 1, 2, 3]
    """
    # 收集全部节点（包括只作为后继出现的节点）
    nodes: Set[int] = set(graph)
    for succs in graph.values():
        nodes.update(succs)

    # 统计每个节点的入度
    indeg: Dict[int, int] = {n: 0 for n in nodes}
    for u, succs in graph.items():
        for v in succs:
            indeg[v] += 1

    # 入度为 0 的节点先入队（它们没有任何前置依赖，可以立即执行）
    queue = deque(n for n in nodes if indeg[n] == 0)
    order: List[int] = []

    while queue:
        u = queue.popleft()
        order.append(u)
        for v in graph.get(u, []):
            indeg[v] -= 1
            # 依赖减到 0 说明 v 的所有前置都已完成，可以排入输出
            if indeg[v] == 0:
                queue.append(v)

    # 输出的节点数不等于总节点数 → 有环，无法拓扑排序
    if len(order) != len(nodes):
        return None
    return order


def dfs_topo_sort(graph: Digraph) -> Optional[List[int]]:
    """DFS 后序法拓扑排序，同时完成环检测。

    核心：DFS 中节点在**所有后代都处理完**之后才加入结果，
    这样反转结果就是"前置在前"的顺序。若 DFS 中遇到仍在递归栈上的节点，
    即存在后向边 → 有环。

    Returns:
        拓扑序；有环时返回 ``None``。
    """
    nodes: Set[int] = set(graph)
    for succs in graph.values():
        nodes.update(succs)

    WHITE, GRAY, BLACK = 0, 1, 2  # 未访问 / 递归栈上 / 已完成
    color: Dict[int, int] = {n: WHITE for n in nodes}
    postorder: List[int] = []
    has_cycle = False

    def visit(u: int) -> None:
        nonlocal has_cycle
        color[u] = GRAY
        for v in graph.get(u, []):
            if color[v] == GRAY:
                # 指向递归栈上的节点 → 后向边 → 成环
                has_cycle = True
                return
            if color[v] == WHITE:
                visit(v)
                if has_cycle:
                    return
        color[u] = BLACK
        postorder.append(u)  # 后序位置入栈

    for n in nodes:
        if color[n] == WHITE:
            visit(n)
            if has_cycle:
                return None

    return postorder[::-1]  # 后序反转即为拓扑序


def detect_cycle(graph: Digraph) -> bool:
    """判断有向图中是否存在环。"""
    return kahn_topo_sort(graph) is None


def longest_path_in_dag(graph: Digraph, weights: Optional[Dict[Tuple[int, int], float]] = None) -> Dict[int, float]:
    """在 DAG 上求从任意起点出发的"最长路径"（按拓扑序做一次 DP）。

    Args:
        graph: DAG 邻接表。
        weights: 边权字典 ``{(u, v): w}``，缺省时每条边权为 1。

    Returns:
        ``{节点: 以该节点结尾的最长路径长度}``。

    这是"关键路径"问题的雏形：拓扑序保证求 v 时它所有前驱都已算完。
    """
    weights = weights or {}
    order = kahn_topo_sort(graph)
    if order is None:
        raise ValueError("图中存在环，最长路径问题无定义")

    # dp[u] = 以 u 为终点的最长路径
    dp: Dict[int, float] = {n: 0.0 for n in order}
    for u in order:
        for v in graph.get(u, []):
            w = weights.get((u, v), 1.0)
            if dp[u] + w > dp[v]:
                dp[v] = dp[u] + w
    return dp
