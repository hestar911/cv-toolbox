"""并查集（Disjoint Set Union, DSU）。

并查集维护若干个互不相交的集合，支持两种基本操作：

* ``find(x)``：查询元素 x 所属集合的代表元。
* ``union(a, b)``：把 a 与 b 所在的两个集合并成一个。

两个关键优化让单次操作的均摊代价降到近 O(1)（严格说是反阿克曼函数 α(n)）：

1. **路径压缩**：``find`` 过程中把沿途节点直接挂到根上，压平树的形状。
2. **按秩合并**：合并时把矮树挂到高树下，避免退化成一条链。

典型应用：Kruskal 最小生成树、连通分量统计、区间图着色中的冲突分组、
网络节点动态连通性判定等。
"""

from __future__ import annotations

from typing import Dict, Iterable, List


class UnionFind:
    """基于数组的并查集实现。

    内部用 ``parent`` 数组记录父子关系，``rank`` 数组记录树的高度上界。
    只有根节点满足 ``parent[x] == x``。

    Args:
        n: 初始元素个数，元素编号为 ``0 .. n-1``。
    """

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("元素个数不能为负数")
        # parent[x] 指向 x 的父节点；初始时每个元素自成一类，父节点就是自己
        self.parent: List[int] = list(range(n))
        # rank[x] 仅在 x 是根时有意义，表示以 x 为根的树高上界
        self.rank: List[int] = [0] * n
        # 当前互不相交集合的数量，初始有 n 个单元素集合
        self.count: int = n

    def find(self, x: int) -> int:
        """返回元素 x 所在集合的根节点（代表元）。

        这里用**迭代**写法而不是递归：递归在极深链上会触发
        ``RecursionError``，迭代版对任意规模都安全。

        路径压缩分两趟：第一趟找到根，第二趟把沿途节点全部指向根。
        """
        self._check(x)
        # 第一趟：沿父指针一路向上找到根
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # 第二趟：把 x 到 root 路径上的每个节点直接挂到 root 下
        while self.parent[x] != root:
            nxt = self.parent[x]  # 先记住原来的父节点，否则改完就丢了
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        """合并 a 与 b 所在的两个集合。

        Returns:
            ``True`` 表示两个元素原本不在同一集合、本次真的发生了合并；
            ``False`` 表示它们本来就连通，无需操作。
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # 按秩合并：让秩小的树挂到秩大的树下面，保持整体较矮
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        # 两棵秩相同的树合并后高度加一；否则大树的秩不变
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.count -= 1  # 集合总数减一
        return True

    def connected(self, a: int, b: int) -> bool:
        """判断 a 与 b 是否属于同一个集合。"""
        return self.find(a) == self.find(b)

    def groups(self) -> Dict[int, List[int]]:
        """把所有元素按所属集合分组返回。

        Returns:
            形如 ``{根节点: [该集合内所有元素]}`` 的字典，元素升序排列。
        """
        out: Dict[int, List[int]] = {}
        for x in range(len(self.parent)):
            out.setdefault(self.find(x), []).append(x)
        return out

    def __len__(self) -> int:
        """返回当前互不相交集合的数量。"""
        return self.count

    def _check(self, x: int) -> None:
        """校验下标合法性，越界时给出明确错误而不是静默算错。"""
        if not 0 <= x < len(self.parent):
            raise IndexError(f"元素下标 {x} 超出范围 [0, {len(self.parent)})")


def count_components(n: int, edges: Iterable[tuple[int, int]]) -> int:
    """统计无向图的连通分量个数。

    Args:
        n: 节点数，编号 ``0 .. n-1``。
        edges: 无向边列表，每条边写作 ``(u, v)``。

    Returns:
        连通分量个数。孤立节点各自算一个分量。

    Example:
        >>> count_components(4, [(0, 1), (2, 3)])
        2
    """
    # 用并查集逐个合并边端点，最后剩下的集合数就是连通分量数
    uf = UnionFind(n)
    for u, v in edges:
        uf.union(u, v)
    return len(uf)
