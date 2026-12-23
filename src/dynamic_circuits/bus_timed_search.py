"""Joint exchange and placement search with device clocks on feasible contact covers."""
import numpy as np
from numba import njit

from .bus_contact_assignment import Contacts, offers
from .bus_contact_clock import CZ, FUSED, SWAP, pack, relocate, score, unpack
from .bus_cut_search import best_assignment, edit, edit_word


@njit(cache=True)
def schedule(initial, path, edges, contact, exchange, fusion):
    # Use a linked list per exchange boundary. A negative offer replaces
    # the exchange at that index by a fused contact and has no time slot.
    _, costs, slots = offers(path, contact, exchange, fusion)
    heads = np.full(len(path) + 1, -1, dtype=np.int64)
    following = np.empty(len(edges), dtype=np.int64)
    crossing = np.zeros(len(path), dtype=np.bool_)
    operations = np.empty((len(path) + len(edges), 3), dtype=np.int64)
    for i in range(len(edges) - 1, -1, -1):
        u, v = edges[i]
        a, b = initial[u], initial[v]
        if not np.isfinite(costs[a, b]):
            return operations[:0]
        t = slots[a, b]
        if t < 0:
            crossing[-t-1] = True
        else:
            following[i] = heads[t]
            heads[t] = i
    tokens = np.arange(len(initial))
    position = tokens.copy()
    end = 0
    for t in range(len(heads)):
        i = heads[t]
        while i >= 0:
            u, v = edges[i]
            a, b = position[initial[u]], position[initial[v]]
            operations[end] = CZ, min(a, b), max(a, b)
            end += 1
            i = following[i]
        if t < len(path):
            site = path[t]
            operations[end] = FUSED if crossing[t] else SWAP, site, site + 1
            end += 1
            x, y = tokens[site], tokens[site+1]
            tokens[site], tokens[site+1] = y, x
            position[x], position[y] = site + 1, site
    return operations[:end]


@njit(cache=True)
def timed_edit(initial, path, edges, target, contact, exchange, fusion, clock, risks,
               deadline, steps, seed, movable):
    np.random.seed(seed)
    operations = schedule(initial, path, edges, contact, exchange, fusion)
    if not len(operations):
        raise ValueError('infeasible contact seed')
    best = score(operations, clock, risks, deadline)
    placement, winner = initial, operations
    unit = np.median(exchange) / 3
    penalty = max(12 * unit, 3 * exchange.max())
    temperature = 1.6 * unit
    decay = .01 ** (1 / steps)
    price = max(clock.idle.sum(), unit / np.median(clock.duration[1, :-1]))
    energy = best[1] + price * best[0]
    for _ in range(steps):
        temperature *= decay
        word = edit_word(path, len(initial))
        layout = initial.copy()
        if movable:
            if np.random.random() < .3:
                a = np.random.randint(len(initial))
                b = np.random.randint(len(initial))
                layout[a], layout[b] = layout[b], layout[a]
            if np.random.random() < .8:
                _, a, b = best_assignment(layout, word, target, contact, exchange, fusion, penalty, True)
                if a >= 0:
                    layout[a], layout[b] = layout[b], layout[a]
        trial = schedule(layout, word, edges, contact, exchange, fusion)
        if not len(trial):
            continue
        key = score(trial, clock, risks, deadline)
        if key < best:
            placement, winner, best = layout, trial, key
        cost = key[1] + price * key[0]
        if cost <= energy or np.random.random() < np.exp((energy - cost) / temperature):
            initial, path, energy = layout, word, cost
    return placement, winner


class TimedSearch:
    def __init__(self, net, edges, clock, risks, deadline):
        self.clock = clock, risks, deadline
        self.engines = [Contacts(net, edges, remote=remote, time_weight=1.) for remote in (False, True)]
        self.edges = np.array(edges, dtype=np.int64)
        self.target = np.zeros((net.width, net.width), dtype=np.int32)
        for a, b in edges:
            self.target[a, b] = self.target[b, a] = 1

    def timed(self, route, engine, steps, seed, movable=True):
        placement, operations = timed_edit(np.array(route.initial, dtype=np.int64),
                                          np.array(route.path, dtype=np.int64), self.edges, self.target,
                                          *engine.prices, *self.clock, steps, seed, movable)
        return unpack(placement, operations)

    def generate(self, starts, count, steps, seed, *, timed, movable=True):
        if not starts or steps < 3:
            raise ValueError('insufficient search budget')
        pool = {}
        for i in range(count):
            source = starts[i % len(starts)]
            if movable and (i // len(starts)) % 2:
                source = source.reverse()
            engine = self.engines[(i + i // len(starts)) % 2]
            remaining = steps // 3 if timed else 0
            route = edit(source, engine, steps - remaining, seed + i, movable)
            if timed:
                route = self.timed(route, engine, remaining, seed + count + i, movable)
            pool[route] = None
            if movable:
                pool[route.reverse()] = None
        return list(pool)

    def rank(self, route):
        return score(pack(route), *self.clock)

    def refine(self, routes):
        pool = dict.fromkeys(routes)
        for route in routes:
            operations, _ = relocate(pack(route), *self.clock, True, 3)
            pool[unpack(route.initial, operations)] = None
        return list(pool)
