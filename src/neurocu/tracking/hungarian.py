"""纯标准库匈牙利算法（Kuhn-Munkres 势函数 / 最短增广路，O(n^3)）。"""

from __future__ import annotations

import math


def _solve_rows_le_cols(cost: list[list[float]]) -> tuple[list[int], list[int]]:
    """求解行数不大于列数的代价矩阵，返回每个行索引对应的列索引。"""
    n_rows = len(cost)
    n_cols = len(cost[0])
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)
    inf = float("inf")

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)

        while True:
            used[j0] = True
            i0 = p[j0]
            row = cost[i0 - 1]
            ui0 = u[i0]
            delta = inf
            j1 = 0

            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j

            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            col_for_row[p[j] - 1] = j - 1
    return list(range(n_rows)), col_for_row


def _normalize_cost_matrix(cost_matrix: list[list[float]]) -> list[list[float]]:
    if not cost_matrix:
        return []
    n_cols = len(cost_matrix[0])
    normalized: list[list[float]] = []
    for r, row in enumerate(cost_matrix):
        if len(row) != n_cols:
            raise ValueError(f"cost_matrix must be rectangular; ragged row at index {r}")
        out_row: list[float] = []
        for c, value in enumerate(row):
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"cost_matrix[{r}][{c}] must be a real number"
                ) from exc
            if not math.isfinite(numeric):
                raise ValueError(
                    f"cost_matrix[{r}][{c}] must be finite, got {value!r}"
                )
            out_row.append(numeric)
        normalized.append(out_row)
    return normalized


def linear_sum_assignment_pure(
    cost_matrix: list[list[float]],
) -> tuple[list[int], list[int]]:
    """求最小总代价的一一匹配，返回按 row_ind 升序排列的 (row_ind, col_ind)。

    - 支持 m×n 非方阵：返回长度均为 min(m, n)。
    - m > n 时内部转置求解，再映射回原始行列索引并按原始行号排序。
    - 支持浮点、负数与并列代价；不允许 NaN/Inf 或参差行。
    - []、[[]] 以及零行/零列矩阵返回 ([], [])。
    """
    if not cost_matrix:
        return [], []
    if len(cost_matrix[0]) == 0:
        # 仍校验后续行，避免隐藏的参差输入被静默接受。
        for row in cost_matrix[1:]:
            if len(row) != 0:
                raise ValueError("cost_matrix must be rectangular")
        return [], []

    cost = _normalize_cost_matrix(cost_matrix)
    n_rows = len(cost)
    n_cols = len(cost[0])
    if n_rows == 0 or n_cols == 0:
        return [], []

    if n_rows <= n_cols:
        return _solve_rows_le_cols(cost)

    transposed = [[cost[r][c] for r in range(n_rows)] for c in range(n_cols)]
    t_rows, t_cols = _solve_rows_le_cols(transposed)
    pairs = sorted((t_cols[k], t_rows[k]) for k in range(len(t_rows)))
    row_ind = [r for r, _ in pairs]
    col_ind = [c for _, c in pairs]
    return row_ind, col_ind
