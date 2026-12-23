"""Place a commuting CZ layer via maximum matchings across prefix cuts."""
from dataclasses import dataclass
from math import log

import numpy as np
from numba import njit
from scipy.optimize import linprog

from .bus_coupling import pair
from .bus_embedding import cardinality, masks


@njit(cache=True)
def cut_table(rows):
    # An augmenting path alternates an unmatched left-to-right edge with
    # the current matching. Compute both sides of each cut only once.
    width = len(rows)
    full = (1 << width) - 1
    matching = np.zeros(full + 1, dtype=np.int32)
    volume = np.zeros(full + 1, dtype=np.int32)
    size = np.zeros(full + 1, dtype=np.int32)
    parent = np.empty(width, dtype=np.int32)
    mate = np.empty(width, dtype=np.int32)
    for left in range(1, full // 2 + 1):
        right = full ^ left
        size[left] = cardinality(left)
        size[right] = width - size[left]
        mate[:] = -1
        for start in range(width):
            if not (left & (1 << start)):
                continue
            volume[left] += cardinality(rows[start] & right)
            pending = 1 << start
            unseen = right
            end = -1
            while pending and end < 0:
                bit = pending & -pending
                pending ^= bit
                a = cardinality(bit - 1)
                targets = rows[a] & unseen
                unseen ^= targets
                while targets:
                    bit = targets & -targets
                    targets ^= bit
                    b = cardinality(bit - 1)
                    parent[b] = a
                    if mate[b] < 0:
                        end = b
                        break
                    pending |= 1 << mate[b]
            if end >= 0:
                matching[left] += 1
                while end >= 0:
                    a = parent[end]
                    previous = mate[a]
                    mate[a] = end
                    mate[end] = a
                    end = previous
        matching[right] = matching[left]
        volume[right] = volume[left]
    size[full] = width
    return matching, volume, size


@njit(cache=True)
def prefix_cost(cost):
    best = np.zeros(len(cost))
    for subset in range(1, len(cost)):
        left = subset
        value = np.inf
        while left:
            bit = left & -left
            value = min(value, best[subset ^ bit])
            left ^= bit
        best[subset] = value + cost[subset]
    return best


def traceback(best, width, rng=None, temperature=0.):
    # Draw among near-minimizing predecessors. At zero temperature this
    # reconstructs the exact minimizing permutation for the cut prices.
    subset = (1 << width) - 1
    initial = [0] * width
    chain = []
    for position in reversed(range(width)):
        choices = [q for q in range(width) if subset & (1 << q)]
        values = [best[subset ^ (1 << q)] for q in choices]
        if temperature:
            values = np.asarray(values) - rng.gumbel(size=len(values)) * temperature
        q = choices[int(np.argmin(values))]
        initial[q] = position
        subset ^= 1 << q
        if subset:
            chain.append(subset)
    return tuple(initial), chain[::-1]


@dataclass(frozen=True)
class Certificate:
    prices: tuple
    floor: float
    upper: float
    initial: tuple
    rounds: int


class CutLayout:
    def __init__(self, width, edges):
        if not 2 <= width <= 20:
            raise ValueError('subset layout expects 2 to 20 sites')
        self.width = width
        self.edges = edges
        self.matching, self.volume, size = cut_table(masks(width, edges))
        self.index = size - 1
        self.index[0] = self.index[-1] = 0

    def certify(self, local, remote, max_rounds=32):
        # In a cut matching each first crossing of a token can discharge
        # one obligation. A swap moves two tokens and a stationary CZ pays
        # for one edge. A bypass pays once across its entire physical span.
        local = np.asarray(local, dtype=float)
        if local.shape != (self.width - 1,) or min(local) < 0 or max_rounds < 1:
            raise ValueError('invalid cut price bounds')
        prices = local.copy()
        constraints, costs = [], []
        for (a, b), cost in sorted(remote.items()):
            if not 0 <= a < b < self.width or cost < 0:
                raise ValueError('invalid bypass')
            total = local[a:b].sum()
            if total <= cost:
                continue
            row = np.zeros(self.width)
            row[a:b] = 1.
            constraints.append(row)
            costs.append(cost)
            prices[a:b] *= min(1., cost / max(prices[a:b].sum(), 1e-15))
        upper = np.inf
        floor = -1.
        for step in range(max_rounds):
            for (a, b), cost in remote.items():
                total = prices[a:b].sum()
                if total > cost:
                    prices[a:b] *= cost / total
            best = prefix_cost(self.matching * prices[self.index])
            initial, chain = traceback(best, self.width)
            if best[-1] > floor:
                floor = float(best[-1])
                solution = tuple(map(float, prices)), initial
            if not constraints:
                upper = floor
                break
            if upper <= floor + 1e-9:
                break
            constraints.append(np.r_[-self.matching[chain], 1.])
            costs.append(0.)
            lp = linprog(np.r_[np.zeros(len(local)), -1.], A_ub=constraints, b_ub=costs,
                         bounds=[(0., c) for c in local] + [(0., None)], method='highs-ds')
            if not lp.success:
                raise RuntimeError(lp.message)
            upper = -float(lp.fun)
            prices = np.clip(lp.x[:-1], 0., local)
        return Certificate(solution[0], floor, upper, solution[1], step + 1)

    def placements(self, certificate, seed, count):
        rng = np.random.default_rng(seed)
        prices = np.asarray(certificate.prices)
        weighted = prices / max(prices.mean(), 1e-12)
        cost = self.matching * weighted[self.index]
        volume = self.volume.astype(float)
        # The matching certificate is independent of these routing heuristics.
        profiles = [cost, volume, cost + volume, volume * (1 + weighted[self.index])]
        tables = [prefix_cost(c) for c in profiles]
        found = {}
        for k in range(6 * count):
            temperature = 0. if k < len(tables) else .25 + .125 * ((k // len(tables)) % 5)
            initial, _ = traceback(tables[k % len(tables)], self.width, rng, temperature)
            physical = tuple(sorted(pair(initial[a], initial[b]) for a, b in self.edges))
            found.setdefault(physical, initial)
            if len(found) == count:
                break
        return found


def price_certificate(layout, prices, net):
    local = [min(prices.costs[op][edge][1] / scale for op, scale in [('cz', 1), ('swap', 2), ('fused', 2)])
             for edge in sorted(prices.rotations)]
    remote = {edge: min(-log(choice.fidelity) for variant in (path, path[::-1])
                        for choice in net.catalog[variant]['combined']) for edge, path in net.paths.items()}
    return layout.certify(local, remote)
