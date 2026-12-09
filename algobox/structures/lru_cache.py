"""LRU（Least Recently Used，最近最少使用）缓存。

目标：容量固定为 ``capacity``，超出容量时淘汰**最久未被访问**的键，
且 ``get`` 与 ``put`` 都必须是 O(1)。

实现要点：哈希表 + 双向链表

* 哈希表 ``key -> 链表节点`` 提供 O(1) 的定位能力；
* 双向链表按"访问时间"排序：表头是最近使用的，表尾是最久未用的；
* 双向链表可以用 O(1) 摘下任意节点、插到表头，这正是单链表做不到的。

这里用两个哨兵节点（head / tail）夹住真实节点，消除链表操作里
"头尾为空"的特判分支，代码更短也更不容易出错。
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional


class _Node:
    """双向链表节点。``prev`` / ``next`` 都是同类型节点或哨兵。"""

    # __slots__ 去掉每个实例的 __dict__，省内存也略快
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: Optional[Any] = None, value: Optional[Any] = None) -> None:
        self.key = key        # 键（哨兵节点为 None）
        self.value = value    # 值（哨兵节点为 None）
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class LRUCache:
    """固定容量的 LRU 缓存。

    Args:
        capacity: 最大缓存条目数，必须为正整数。

    Example:
        >>> c = LRUCache(2)
        >>> c.put("a", 1); c.put("b", 2)
        >>> c.get("a")          # 访问 a，使其变成最近使用
        1
        >>> c.put("c", 3)       # 容量已满，淘汰最久未用的 b
        >>> c.get("b")
        -1
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("容量必须为正整数")
        self.capacity = capacity
        self._map: Dict[Any, _Node] = {}

        # 两个哨兵：head 侧是"最近使用"，tail 侧是"最久未用"
        self._head = _Node()
        self._tail = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---------- 链表底层操作 ----------

    def _detach(self, node: _Node) -> None:
        """把 node 从链表中摘下（前后节点直接互连，跳过 node）。"""
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node) -> None:
        """把 node 插到 head 之后，成为新的"最近使用"节点。"""
        node.next = self._head.next
        node.prev = self._head
        self._head.next.prev = node
        self._head.next = node

    # ---------- 对外接口 ----------

    def get(self, key: Any) -> Any:
        """读取 key 对应的值，并把该条目提升为最近使用。

        Returns:
            命中时返回值；未命中返回 ``-1``（与常见 OJ 题面约定一致）。
        """
        node = self._map.get(key)
        if node is None:
            return -1
        # 命中：摘下再插回表头，等价于"刷新使用时间"
        self._detach(node)
        self._push_front(node)
        return node.value

    def put(self, key: Any, value: Any) -> None:
        """写入或更新 key。

        * key 已存在：更新值并提升为最近使用；
        * key 不存在：新建节点插到表头，若超容量则先逐出表尾节点。
        """
        node = self._map.get(key)
        if node is not None:
            # 已存在：覆盖值并把节点挪到表头
            node.value = value
            self._detach(node)
            self._push_front(node)
            return

        # 不存在：容量满时，先淘汰 tail.prev（最久未用的真实节点）
        if len(self._map) >= self.capacity:
            victim = self._tail.prev
            self._detach(victim)
            # 注意：这里能从 victim.key 反查，说明节点必须存 key
            del self._map[victim.key]

        new_node = _Node(key, value)
        self._map[key] = new_node
        self._push_front(new_node)

    def __len__(self) -> int:
        """当前缓存条目数。"""
        return len(self._map)

    def __contains__(self, key: Any) -> bool:
        """支持 ``key in cache`` 语法，不改变使用顺序（只查询不刷新）。"""
        return key in self._map

    def keys(self) -> Iterator[Any]:
        """按"最近使用 → 最久未用"的顺序迭代所有键。"""
        cur = self._head.next
        while cur is not self._tail:
            yield cur.key
            cur = cur.next

    def __repr__(self) -> str:
        return f"LRUCache(capacity={self.capacity}, items={list(self.keys())})"
