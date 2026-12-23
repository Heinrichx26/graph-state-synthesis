"""Jointly edit exchange words and token assignments with calibrated contacts."""
import numpy as np
from numba import njit

from .bus_auxiliary import rank
from .bus_contact_assignment import Contacts, Route, offers
from .bus_coupling import diverse
from .bus_crossing import routes
from .bus_cut_layout import CutLayout, price_certificate


@njit(cache=True)
def best_assignment(initial, path, target, contact, exchange, fusion, penalty, movable):
    # After an edit the entire one-transposition neighborhood can be priced
    # from the same contact table. Only edges incident to a moved vertex change.
    value, costs, _ = offers(path, contact, exchange, fusion)
    n = len(initial)
    for a in range(n):
        for b in range(a + 1, n):
            if not np.isfinite(costs[a, b]):
                costs[a, b] = costs[b, a] = penalty
    for a in range(n):
        for b in range(a + 1, n):
            if target[a, b]:
                value += costs[initial[a], initial[b]]
    if not movable:
        return value, -1, -1
    best = value
    left = right = -1
    for u in range(n):
        for v in range(u + 1, n):
            change = 0.
            for w in range(n):
                if w != u and w != v and target[u, w] != target[v, w]:
                    change += (target[u, w] - target[v, w]) * (
                        costs[initial[v], initial[w]] - costs[initial[u], initial[w]])
            if value + change < best - 1e-12:
                best = value + change
                left, right = u, v
    return best, left, right


@njit(cache=True)
def edit_word(path, width):
    length = len(path)
    kind = np.random.randint(7) if length else 2
    index = np.random.randint(max(1, length))
    if kind < 2:
        return np.concatenate((path[:index], path[index + 1:]))
    if kind < 4 and length < width * (width - 1) // 2:
        slot = np.random.randint(length + 1)
        site = np.random.randint(width - 1)
        return np.concatenate((path[:slot], np.array([site]), path[slot:]))
    result = path.copy()
    if kind == 4:
        other = np.random.randint(length)
        result[index], result[other] = result[other], result[index]
    elif kind == 5:
        result[index] = np.random.randint(width - 1)
    else:
        a, b = sorted((index, np.random.randint(length)))
        result[a:b + 1] = path[a:b + 1][::-1]
    return result


@njit(cache=True)
def improve(initial, path, target, contact, exchange, fusion, steps, seed, movable):
    np.random.seed(seed)
    unit = np.median(exchange) / 3
    penalty = max(12 * unit, 3 * exchange.max())
    args = target, contact, exchange, fusion, penalty
    value, _, _ = best_assignment(initial, path, *args, False)
    best = value
    layout, word = initial, path
    temperature = 2.1 * unit
    decay = .012 ** (1 / steps)
    for step in range(steps):
        trial = edit_word(path, len(initial))
        placement = initial.copy()
        if movable and np.random.random() < .25:
            a = np.random.randint(len(initial))
            b = np.random.randint(len(initial))
            placement[a], placement[b] = placement[b], placement[a]
        cost, u, v = best_assignment(placement, trial, *args, movable)
        if cost < value or np.random.random() < np.exp((value - cost) / temperature):
            if u >= 0:
                placement[u], placement[v] = placement[v], placement[u]
            initial, path, value = placement, trial, cost
            if value < best - 1e-12:
                # Keep the search free to traverse infeasible layouts but
                # restrict the returned incumbent to real contact covers.
                _, costs, _ = offers(path, contact, exchange, fusion)
                valid = True
                for i in range(len(initial)):
                    for j in range(i):
                        if target[i, j] and not np.isfinite(costs[initial[i], initial[j]]):
                            valid = False
                if valid:
                    best, layout, word = value, initial, path
        temperature *= decay
    return layout, word, best


def edit(route, engine, steps, seed, movable=True):
    n = engine.width
    target = np.zeros((n, n), dtype=np.int32)
    for a, b in engine.edges:
        target[a, b] = target[b, a] = 1
    layout, word, cost = improve(np.array(route.initial, dtype=np.int64),
                                 np.array(route.path, dtype=np.int64), target, *engine.prices,
                                 steps, seed, movable)
    result = engine.assign(tuple(map(int, layout)), word)
    if result is None or abs(result[0] - cost) > 1e-8:
        raise ValueError('contact assignment failed after editing')
    if movable:
        group = []
        for u in np.random.default_rng(seed).permutation(n):
            if not any(v in group for v in engine.neighbors[u]):
                group.append(int(u))
        result = engine.assign(result[1].initial, word, group)
    return result[1]


def generate(edges, net, prices, seed, *, count=12, beam=48, steps=2400, parent=()):
    layout = CutLayout(net.width, edges)
    cert = price_certificate(layout, prices, net)
    starts = layout.placements(cert, seed, count)
    original = {}
    for physical, initial in starts.items():
        words, _ = routes(physical, prices, beam, 3, progress=True)
        for actions in words:
            route = Route(initial, actions)
            original[route] = rank(actions, net)
    if not original and not parent:
        raise ValueError('no complete line route')
    line = Contacts(net, edges, remote=False, time_weight=1.)
    bypass = Contacts(net, edges, remote=True, time_weight=1.)
    sets = {'layout': original, 'balanced': {}}
    seeds = diverse(original, count) or list(parent)
    variants = [('line_edit', line, seeds, True), ('fixed_edit', bypass, seeds, False),
                ('bypass_edit', bypass, seeds, True)]
    if parent:
        variants.append(('parent_edit', bypass, parent, True))
    for arm, engine, sources, movable in variants:
        sets[arm] = {}
        for i in range(count):
            start = sources[i % len(sources)]
            if i % 2:
                start = start.reverse()
            candidate = edit(start, engine, steps, seed * 1000 + i, movable)
            for option in (candidate, candidate.reverse()):
                sets[arm][option] = rank(option.actions, net)
                if (arm == 'line_edit' and i % 4 < 2) or (arm == 'bypass_edit' and i % 4 >= 2):
                    sets['balanced'][option] = sets[arm][option]
    return sets, cert
