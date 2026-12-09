"""经典动态规划题解集合。

动态规划的三要素：**状态定义**、**状态转移方程**、**边界条件**。
本模块每道题都给出这三点的说明，并尽量提供"滚动数组"优化版本。

收录：

* 斐波那契（记忆化 / 迭代）
* 最长递增子序列 LIS（O(n²) 与 O(n log n) 两版）
* 0/1 背包
* 最长公共子序列 LCS
* 编辑距离（Levenshtein）
* 最大子数组和（Kadane）
* 零钱兑换（完全背包）
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Tuple


def fib(n: int) -> int:
    """斐波那契数列第 n 项（从 0 开始：0,1,1,2,3,5,...）。

    状态：``f[i]`` 为第 i 项；转移：``f[i] = f[i-1] + f[i-2]``。
    迭代版只用两个变量滚动，空间 O(1)。
    """
    if n < 0:
        raise ValueError("n 必须为非负整数")
    a, b = 0, 1  # 分别代表 f[i-2] 与 f[i-1]
    for _ in range(n):
        a, b = b, a + b  # 整体右移一格
    return a


def fib_memo(n: int) -> int:
    """带记忆化的递归版斐波那契，用于演示"自顶向下"的 DP。

    ``lru_cache`` 自动缓存已算结果，把指数级递归压到线性。
    """
    if n < 0:
        raise ValueError("n 必须为非负整数")

    @lru_cache(maxsize=None)
    def _f(i: int) -> int:
        # 边界：前两项
        if i < 2:
            return i
        return _f(i - 1) + _f(i - 2)

    return _f(n)


def lis_length(nums: Sequence[int]) -> int:
    """最长**严格**递增子序列长度，O(n²)。

    状态：``dp[i]`` = 以 ``nums[i]`` 结尾的 LIS 长度。
    转移：``dp[i] = 1 + max(dp[j] for j < i if nums[j] < nums[i])``。
    """
    n = len(nums)
    if n == 0:
        return 0
    dp = [1] * n
    best = 1
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i]:
                dp[i] = max(dp[i], dp[j] + 1)
        best = max(best, dp[i])
    return best


def lis_length_fast(nums: Sequence[int]) -> int:
    """LIS 长度的 O(n log n) 解法（耐心排序 / 二分维护尾元素）。

    维护数组 ``tails``：``tails[k]`` 表示"长度为 k+1 的递增子序列"能取得的
    **最小结尾值**。遍历每个 x，用二分找到第一个 ``>= x`` 的位置替换它
    （不在末尾就追加）。``tails`` 的长度即为 LIS 长度。

    注意：``tails`` 本身**不是**某个真实的 LIS，只用于计数。
    """
    import bisect  # 延迟导入，保持模块顶部 import 精简

    tails: List[int] = []
    for x in nums:
        pos = bisect.bisect_left(tails, x)  # 第一个 >= x 的位置
        if pos == len(tails):
            tails.append(x)      # x 比所有结尾都大，可以延长
        else:
            tails[pos] = x       # 用更小的结尾替换，为后续留出更多空间
    return len(tails)


def knapsack_01(weights: Sequence[int], values: Sequence[int], capacity: int) -> int:
    """0/1 背包：每件物品最多选一次，求容量内的最大总价值。

    状态：``dp[c]`` = 容量 c 时的最大价值。
    转移：``dp[c] = max(dp[c], dp[c-w] + v)``，**容量维度倒序**遍历，
    保证每件物品只被用一次（正序会变成完全背包）。

    Returns:
        最大总价值。
    """
    if len(weights) != len(values):
        raise ValueError("weights 与 values 长度必须一致")
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        # 倒序：从大到小更新，避免同一物品在同一轮被重复选取
        for c in range(capacity, w - 1, -1):
            dp[c] = max(dp[c], dp[c - w] + v)
    return dp[capacity]


def knapsack_01_items(
    weights: Sequence[int], values: Sequence[int], capacity: int
) -> Tuple[int, List[int]]:
    """0/1 背包，同时返回最优解选中的物品下标列表。

    用二维表记录每个状态的来源，最后从 ``dp[n][capacity]`` 回溯。
    """
    n = len(weights)
    # dp[i][c]：只考虑前 i 件物品、容量 c 时的最大价值
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]  # 不选第 i 件
            if c >= w:
                # 选第 i 件，与不选之间取较优
                dp[i][c] = max(dp[i][c], dp[i - 1][c - w] + v)

    # 回溯：从右下角往左上走，判断每一步是否"选了"当前物品
    chosen: List[int] = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:  # 值发生了变化 → 第 i 件被选中
            chosen.append(i - 1)
            c -= weights[i - 1]
    chosen.reverse()
    return dp[n][capacity], chosen


def lcs(a: str, b: str) -> int:
    """最长公共子序列长度。

    状态：``dp[i][j]`` = ``a[:i]`` 与 ``b[:j]`` 的 LCS 长度。
    转移：末尾字符相同则 ``dp[i-1][j-1] + 1``，否则取 ``max(dp[i-1][j], dp[i][j-1])``。
    滚动数组把空间压到 O(min(len(a), len(b)))。
    """
    # 让较短串作列，减少一维大小
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def edit_distance(a: str, b: str) -> int:
    """编辑距离（Levenshtein）：把 a 变成 b 的最少单字符增删改次数。

    状态：``dp[i][j]`` = ``a[:i]`` → ``b[:j]`` 的最小编辑距离。
    转移：字符相同则继承左上；否则 ``1 + min(删/增/改)``。
    """
    n, m = len(a), len(b)
    # 首行首列：空串到一个串，只能不断插入
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m  # cur[0]：a[:i] → 空串，需删除 i 次
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1]           # 字符相同，零代价
            else:
                cur[j] = 1 + min(
                    prev[j],      # 删除 a[i-1]
                    cur[j - 1],   # 在 a 中插入 b[j-1]
                    prev[j - 1],  # 把 a[i-1] 改成 b[j-1]
                )
        prev = cur
    return prev[m]


def max_subarray_sum(nums: Sequence[int]) -> int:
    """最大子数组和（Kadane 算法），O(n)。

    状态：``cur`` = 以当前位置结尾的最大和。
    转移：``cur = max(x, cur + x)``——若前面的累加和为负，不如从 x 重新开始。
    """
    if not nums:
        raise ValueError("数组不能为空")
    best = cur = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)  # 要么续上前面，要么另起炉灶
        best = max(best, cur)
    return best


def coin_change(coins: Sequence[int], amount: int) -> int:
    """零钱兑换（完全背包）：凑出 amount 所需的最少硬币数。

    状态：``dp[x]`` = 凑出金额 x 的最少硬币数。
    转移：``dp[x] = min(dp[x - c] + 1)``，其中 c 遍历所有硬币。
    正序遍历金额，允许同一硬币重复使用。无法凑出时返回 -1。
    """
    INF = float("inf")
    dp = [0] + [INF] * amount  # dp[0] = 0，其余先设无穷大
    for x in range(1, amount + 1):
        for c in coins:
            if c <= x and dp[x - c] + 1 < dp[x]:
                dp[x] = dp[x - c] + 1
    return -1 if dp[amount] == INF else int(dp[amount])
