"""Minimum-cost CZ service on a fixed exchange sequence, including bypasses."""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from .bus_coupling import pair


@dataclass(frozen=True)
class Route:
    initial: tuple
    actions: tuple

    @property
    def path(self):
        return tuple(min(a, b) for op, a, b in self.actions if op in ('swap', 'fused'))

    def reverse(self):
        order = list(np.argsort(self.initial))
        for a in self.path:
            order[a], order[a + 1] = order[a + 1], order[a]
        return Route(tuple(map(int, np.argsort(order))), self.actions[::-1])


@njit(cache=True)
def offers(path, contact, exchange, fusion):
    # Each token is named by its starting position. A crossing offers a
    # signed incremental price relative to the compulsory bare exchange.
    n = len(contact)
    costs = contact.copy()
    slots = np.zeros((n, n), dtype=np.int32)
    tokens = np.arange(n)
    fixed = 0.
    for t, site in enumerate(path):
        fixed += exchange[site]
        a, b = tokens[site], tokens[site + 1]
        if fusion[site] < costs[a, b]:
            costs[a, b] = costs[b, a] = fusion[site]
            slots[a, b] = slots[b, a] = -t - 1
        tokens[site], tokens[site + 1] = b, a
        for i in (site, site + 1):
            x = tokens[i]
            for j in range(n):
                y = tokens[j]
                if contact[i, j] < costs[x, y]:
                    costs[x, y] = costs[y, x] = contact[i, j]
                    slots[x, y] = slots[y, x] = t + 1
    return fixed, costs, slots


class Contacts:
    def __init__(self, net, edges, *, remote, time_weight, count=False):
        self.width = net.width
        self.edges = edges
        self.neighbors = [[] for _ in range(net.width)]
        for a, b in edges:
            self.neighbors[a].append(b)
            self.neighbors[b].append(a)
        self.contact = np.full((net.width, net.width), np.inf)
        self.exchange = np.empty(net.width - 1)
        self.fusion = np.empty(net.width - 1)
        rates = {'cz': 1, 'fused': 2, 'swap': 3}
        for (kind, a, b), (delay, loss, _) in net.prices.items():
            if kind == 'cx' or (kind == 'link' and not remote):
                continue
            if count:
                cost = net.options[a, b].cx if kind == 'link' else rates[kind]
            else:
                cost = loss + time_weight * net.idle * delay * 2 / net.width
            if kind == 'swap':
                self.exchange[a] = cost
            elif kind == 'fused':
                self.fusion[a] = cost
            else:
                self.contact[a, b] = self.contact[b, a] = cost
        self.fusion -= self.exchange
        self.prices = self.contact, self.exchange, self.fusion

    def assign(self, initial, path, independent=()):
        # Fix the complement. Each remaining token pays only for contacts
        # to the complement, so this restricted quadratic assignment is linear.
        fixed, costs, slots = offers(np.asarray(path, dtype=np.int64), *self.prices)
        if independent:
            if any(v in independent for u in independent for v in self.neighbors[u]):
                raise ValueError('reassignment set contains adjacent vertices')
            available = [initial[u] for u in independent]
            matrix = np.zeros((len(available), len(available)))
            for i, u in enumerate(independent):
                for v in self.neighbors[u]:
                    matrix[i] += costs[initial[v], available]
            try:
                _, indices = linear_sum_assignment(matrix)
            except ValueError:
                return None
            updated = list(initial)
            for u, index in zip(independent, indices, strict=True):
                updated[u] = available[index]
            initial = tuple(updated)
        selected = [[] for _ in range(len(path) + 1)]
        fused = set()
        for u, v in self.edges:
            a, b = pair(initial[u], initial[v])
            if not np.isfinite(costs[a, b]):
                return None
            fixed += costs[a, b]
            t = int(slots[a, b])
            if t < 0:
                fused.add(-t - 1)
            else:
                selected[t].append((a, b))
        position = list(range(self.width))
        tokens = position.copy()
        actions = []
        for t, layers in enumerate(selected):
            local = sorted(pair(position[a], position[b]) for a, b in layers)
            for a, b in local:
                actions.append(('cz' if b == a + 1 else 'link', a, b))
            if t < len(path):
                i = int(path[t])
                actions.append(('fused' if t in fused else 'swap', i, i + 1))
                a, b = tokens[i], tokens[i + 1]
                position[a], position[b] = i + 1, i
                tokens[i], tokens[i + 1] = b, a
        return float(fixed), Route(initial, tuple(actions))
