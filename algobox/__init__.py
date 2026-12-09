"""``algobox`` —— 一个纯标准库实现的算法与数据结构工具箱。

设计原则：

* **零第三方依赖**：克隆下来即可运行，无需 ``pip install``；
* **自带测试**：``python -m unittest`` 一键验证；
* **注释完整**：每个实现都说明思路、复杂度与边界。

子包：

* :mod:`algobox.structures` —— 并查集、LRU 缓存、二叉堆
* :mod:`algobox.sorting`    —— 插入 / 归并 / 快速 / 堆 / 计数排序
* :mod:`algobox.search`     —— 二分查找及其变体
* :mod:`algobox.graphs`     —— Dijkstra 最短路、拓扑排序
* :mod:`algobox.dp`         —— 经典动态规划题解
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
