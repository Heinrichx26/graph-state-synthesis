"""Place graph vertices by minimizing bipartite entanglement across line cuts."""

from functools import lru_cache

import numpy as np
from numba import njit

from .bus_cut_layout import prefix_cost


def adjacency(n, edges):
    rows = [0] * n
    for i, j in edges:
        if i == j:
            raise ValueError("graph must be simple")
        rows[int(i)] |= 1 << int(j)
        rows[int(j)] |= 1 << int(i)
    return tuple(rows)


def rank(rows, subset):
    basis = {}
    left = subset
    while left:
        bit = left & -left
        left ^= bit
        row = rows[bit.bit_length() - 1] & ~subset
        while row:
            key = row.bit_length()
            if key not in basis:
                basis[key] = row
                break
            row ^= basis[key]
    return len(basis)


def profile(rows, order):
    prefix = 0
    ranks = []
    for i in order[:-1]:
        prefix |= 1 << int(i)
        ranks.append(rank(rows, prefix))
    return tuple(ranks)


@njit(cache=True)
def all_cuts(rows):
    n = len(rows)
    full = (1 << n) - 1
    ranks = np.zeros(full + 1, dtype=np.int32)
    size = np.zeros(full + 1, dtype=np.int32)
    basis = np.empty(n, dtype=np.int64)
    for left in range(1, full // 2 + 1):
        basis[:] = 0
        right = full ^ left
        for v in range(n):
            if (left >> v) & 1:
                size[left] += 1
                row = rows[v] & right
                for j in range(n):
                    if row >> j & 1:
                        if not basis[j]:
                            basis[j] = row
                            ranks[left] += 1
                            break
                        row ^= basis[j]
        ranks[right] = ranks[left]
        size[right] = n - size[left]
    size[full] = n
    return ranks, size


@lru_cache(maxsize=40)
def table(rows):
    if len(rows) > 18:
        raise ValueError("use local_orders for large graphs")
    ranks, sizes = all_cuts(np.asarray(rows, dtype=np.int64))
    return ranks, sizes, prefix_cost(ranks.astype(float))


def trace(costs, n, rng, temperature):
    mask = (1 << n) - 1
    order = []
    while mask:
        actions = [i for i in range(n) if mask >> i & 1]
        values = np.array([costs[mask ^ (1 << i)] for i in actions])
        if temperature:
            values += rng.gumbel(size=len(actions)) * temperature
        else:
            tied = values == values.min()
            values = np.where(tied, rng.random(len(actions)), np.inf)
        vertex = actions[values.argmin()]
        order.append(vertex)
        mask ^= 1 << vertex
    return tuple(reversed(order))


def orders(rows, weights, count, rng):
    ranks, sizes, base = table(rows)
    weighted = prefix_cost(ranks * np.r_[0.0, weights, 0.0][sizes])
    for i in range(count):
        costs = base if i % 2 == 0 else weighted
        temp = (0.0, 0.0, 0.18, 0.4)[(i // 2) % 4]
        yield trace(costs, len(rows), rng, temp)


def local_orders(rows, count, rng):
    """A single adjacent transposition changes just one entry of the profile."""
    n = len(rows)
    cached = lru_cache(maxsize=30000)(lambda mask: rank(rows, mask))
    for attempt in range(count):
        # Extend a prefix with low rank, resolving ties by the cut size.
        order = []
        masks = [0]
        remaining = set(range(n))
        while remaining:
            prefix = masks[-1]
            scores = []
            for i in sorted(remaining):
                subset = prefix | (1 << i)
                boundary = (rows[i] & ~subset).bit_count() - (rows[i] & prefix).bit_count()
                scores.append((cached(subset), boundary, rng.random(), i))
            vertex = min(scores)[-1] if order or attempt == 0 else int(rng.integers(n))
            remaining.remove(vertex)
            order.append(vertex)
            masks.append(prefix | (1 << vertex))
        value = sum(map(cached, masks))
        best = value, tuple(order)
        for step in range(80 * n):
            j = int(rng.integers(1, n))
            candidate = masks[j - 1] | (1 << order[j])
            delta = cached(candidate) - cached(masks[j])
            if delta <= 0 or rng.random() < np.exp(-delta / (0.9 * 0.025 ** (step / (80 * n)))):
                value += delta
                masks[j] = candidate
                order[j - 1], order[j] = order[j], order[j - 1]
                if value < best[0]:
                    best = value, tuple(order)
        yield best[1]
