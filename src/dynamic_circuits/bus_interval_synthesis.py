"""Recursive, unitary CZ synthesis on contiguous intervals of a physical line."""
import numpy as np
from numba import njit

from .bus_contact_assignment import Route
from .bus_embedding import cardinality, masks
from .bus_parity import parity


@njit(cache=True)
def partition(order, adjacency):
    # For an interval [lo, hi], the cross matrix at k is a rectangle iff
    # all nonzero left rows restricted to [k+1, hi] are identical.
    n = len(order)
    prefix = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        prefix[i+1] = prefix[i] | (1 << order[i])
    cost = np.zeros((n, n), dtype=np.int64)
    split = np.zeros((n, n), dtype=np.int64)
    height = np.zeros((n, n), dtype=np.int64)
    for length in range(1, n):
        for lo in range(n - length):
            hi = lo + length
            cost[lo, hi] = 1 << 30
            best_value = np.inf
            for k in range(lo, hi):
                right = prefix[hi+1] ^ prefix[k+1]
                columns = 0
                count = 0
                first = -1
                valid = True
                for i in range(lo, k+1):
                    row = adjacency[order[i]] & right
                    if not row:
                        continue
                    if not columns:
                        columns, first = row, i
                    elif row != columns:
                        valid = False
                        break
                    count += 1
                if not valid:
                    continue
                gates = depth = 0
                if columns:
                    last = hi
                    while not (columns & (1 << order[last])):
                        last -= 1
                    # In each parity ladder every gap needs a second CX
                    # to erase the transit wire's original value at the root.
                    a = 2 * (k - first) + 1 - count
                    b = 2 * (last - k - 1) + 1 - cardinality(columns)
                    gates = 1 + 2 * (a + b)
                    depth = 1 + 2 * max(a, b)
                candidate = cost[lo, k] + cost[k+1, hi] + gates
                span = max(height[lo, k], height[k+1, hi]) + depth
                # Parent depth uses max, so a single weighted child state is not exact.
                # Minimize gates exactly and use depth as a tie-breaker.
                value = candidate
                if value < best_value or (value == best_value and span < height[lo, hi]):
                    best_value = value
                    cost[lo, hi], height[lo, hi], split[lo, hi] = candidate, span, k
    return cost[0, n-1], height[0, n-1], split


@njit(cache=True)
def place(adjacency, order, steps, seed, weight):
    np.random.seed(seed)
    gates, depth, _ = partition(order, adjacency)
    energy = best = gates + weight * depth
    winner = order.copy()
    temperature = 7.
    decay = .015 ** (1 / steps)
    for _ in range(steps):
        trial = order.copy()
        a = np.random.randint(len(order))
        b = np.random.randint(len(order))
        if np.random.random() < .5:
            trial[a], trial[b] = order[b], order[a]
        else:
            lo, hi = min(a, b), max(a, b)
            trial[lo:hi+1] = order[lo:hi+1][::-1]
        gates, depth, _ = partition(trial, adjacency)
        value = gates + weight * depth
        if value < energy or np.random.random() < np.exp((energy - value) / temperature):
            energy, order = value, trial
            if value < best:
                best, winner = value, order.copy()
        temperature *= decay
    return winner


def compile_tree(edges, adjacency, order, *, outer_first, weight=0.):
    gates, _, cuts = partition(order, adjacency)
    initial = tuple(map(int, np.argsort(order)))
    mapped = [tuple(sorted((initial[a], initial[b]))) for a, b in edges]

    def visit(lo, hi):
        if lo == hi:
            return ()
        k = int(cuts[lo, hi])
        internal = visit(lo, k) + visit(k+1, hi)
        cross = [(i, j) for i, j in mapped if lo <= i <= k < j <= hi]
        if not cross:
            return internal
        left, right = {i for i, _ in cross}, {j for _, j in cross}
        if len(left) * len(right) != len(cross):
            raise ValueError('cross term is not a rectangle')
        arms = parity(left, k, 1) + parity(right, k + 1, -1)
        join = (*arms, ('cz', k, k + 1), *reversed(arms))
        return join + internal if outer_first else internal + join

    operations = visit(0, len(order) - 1)
    if len(operations) != gates:
        raise ValueError('interval recurrence differs from emitted entanglers')
    return Route(initial, operations)


def proposals(width, edges, seed, starts, steps):
    adjacency = masks(width, edges)
    rng = np.random.default_rng(seed)
    plans = {}
    for i in range(starts):
        order = np.arange(width) if not i else rng.permutation(width)
        best = place(adjacency, order, steps, seed + i, (0., .5, 2.)[i % 3])
        for layout in (best, best[::-1].copy()):
            for first in (False, True):
                weight = (0., .5, 2.)[i % 3]
                plan = compile_tree(edges, adjacency, layout, outer_first=first, weight=weight)
                plans.setdefault(plan.actions, plan)
    return list(plans.values())
