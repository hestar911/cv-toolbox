"""数据结构子包。

对外暴露并查集、LRU 缓存与二叉堆。
"""

from __future__ import annotations

from .union_find import UnionFind, count_components
from .lru_cache import LRUCache
from .heap import BinaryHeap, heap_sort, nlargest, nsmallest

__all__ = [
    "UnionFind",
    "count_components",
    "LRUCache",
    "BinaryHeap",
    "heap_sort",
    "nlargest",
    "nsmallest",
]
