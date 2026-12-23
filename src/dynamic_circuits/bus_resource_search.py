"""Beam search with remote macro choices and resource-dependent state labels."""
from statistics import median

import numpy as np
from numba import njit

from .bus_auxiliary import connect
from .bus_crossing import adjacency, exchange, execute, packing, state_key
from .bus_macro_routes import shortlist


@njit(cache=True)
def dominates(cost, clock, other_cost, other_clock, idle, resource):
    if resource:
        return cost <= other_cost + 1e-14 and np.all(clock <= other_clock)
    return cost + idle * clock.max() <= other_cost + idle * other_clock.max() + 1e-14


@njit(cache=True)
def explore(initial, durations, risks, idle, typical, beam, links, labels, deadline, resource):
    width = len(initial)
    horizon = width * (width - 1)
    moves_per_state = width - 1 + len(links.ports)
    space = beam * moves_per_state
    states = np.zeros((beam, width), dtype=np.int64)
    states[0] = initial
    clocks = np.zeros((beam, links.wires), dtype=np.int64)
    used = np.zeros(beam, dtype=np.bool_)
    costs = np.zeros(beam)
    words = np.empty((beam, horizon), dtype=np.int32)
    next_states = np.empty((space, width), dtype=np.int64)
    next_clocks = np.empty((space, links.wires), dtype=np.int64)
    next_used = np.empty(space, dtype=np.bool_)
    next_costs = np.empty(space)
    scores = np.empty(space)
    parents = np.empty(space, dtype=np.int64)
    moves = np.empty(space, dtype=np.int32)
    capacity = np.empty((width, width), dtype=np.int8)
    # Only admitted beam states enter the closed set. Each label records
    # every physical resource clock, together with accumulated gate risk.
    closed_clocks = np.zeros((1 + beam * horizon, links.wires), dtype=np.int64)
    closed_costs = np.zeros(1 + beam * horizon)
    closed_next = np.full(1 + beam * horizon, -1, dtype=np.int64)
    closed = {(state_key(initial), False): 0}
    closed_size = 1
    completed = []
    size = 1
    expanded = 0
    best = np.inf
    for depth in range(horizon):
        count = 0
        advance_index = -1
        advance_rank = np.inf
        for parent in range(size):
            rows = states[parent]
            for move in range(moves_per_state):
                remote = move >= width - 1
                if remote:
                    index = move - width + 1
                    a, b = links.ports[index]
                    if not rows[a] & (1 << b):
                        continue
                elif not (rows[move] >> (move + 2) or rows[move + 1] & ((1 << move) - 1)):
                    continue
                child = next_states[count]
                clock = next_clocks[count]
                child[:] = rows
                clock[:] = clocks[parent]
                if remote:
                    loss = costs[parent] + connect(links, index, child, clock)
                else:
                    loss = costs[parent] + exchange(child, clock, move, durations, risks)
                expanded += 1
                if clock.max() > deadline:
                    continue
                has_link = used[parent] or remote
                remaining, dual, distance = packing(child, capacity, False, links.caps)
                if distance == 0:
                    if not has_link:
                        continue
                    for site in range(width - 1):
                        if child[site] & (1 << (site + 1)):
                            loss += risks[0, site]
                            execute(clock, site, durations[0, site])
                    if clock.max() <= deadline:
                        value = loss + idle * clock.max()
                        if value <= best * 1.2:
                            word = words[parent, :depth + 1].copy()
                            word[depth] = move
                            completed.append((value, word))
                            best = min(best, value)
                    continue
                prefix = loss + idle * clock.max()
                if prefix > best:
                    continue
                key = state_key(child), has_link
                prior = closed[key] if key in closed else -1
                previous_prior = -1
                discarded = False
                while prior >= 0:
                    if dominates(closed_costs[prior], closed_clocks[prior], loss, clock, idle, resource):
                        discarded = True
                        break
                    following = closed_next[prior]
                    if dominates(loss, clock, closed_costs[prior], closed_clocks[prior], idle, resource):
                        if previous_prior < 0:
                            closed[key] = following
                        else:
                            closed_next[previous_prior] = following
                        closed_next[prior] = -1
                    else:
                        previous_prior = prior
                    prior = following
                if discarded:
                    continue
                scores[count] = prefix + typical * (remaining + dual + .85 * distance)
                effort = remaining + distance + (0 if has_link else width)
                if effort < advance_rank:
                    advance_rank = effort
                    advance_index = count
                next_costs[count] = loss
                next_used[count] = has_link
                parents[count] = parent
                moves[count] = move
                count += 1
        if count == 0:
            break
        if advance_index >= 0:
            scores[advance_index] = -np.inf
        heads = {(state_key(initial), False): -1}
        selected_next = np.full(beam, -1, dtype=np.int64)
        previous = words.copy()
        size = 0
        for index in np.argsort(scores[:count]):
            key = state_key(next_states[index]), next_used[index]
            prior = heads[key] if key in heads else -1
            siblings = 0
            discarded = False
            previous_prior = -1
            while prior >= 0:
                if dominates(costs[prior], clocks[prior], next_costs[index], next_clocks[index], idle, resource):
                    discarded = True
                    break
                following = selected_next[prior]
                if dominates(next_costs[index], next_clocks[index], costs[prior], clocks[prior], idle, resource):
                    if previous_prior < 0:
                        heads[key] = following
                    else:
                        selected_next[previous_prior] = following
                    selected_next[prior] = -1
                    siblings -= 1
                else:
                    previous_prior = prior
                    siblings += 1
                prior = following
            if discarded or siblings >= labels:
                continue
            states[size] = next_states[index]
            clocks[size] = next_clocks[index]
            used[size] = next_used[index]
            costs[size] = next_costs[index]
            words[size, :depth] = previous[parents[index], :depth]
            words[size, depth] = moves[index]
            selected_next[size] = heads[key] if key in heads else -1
            heads[key] = size
            closed_clocks[closed_size] = clocks[size]
            closed_costs[closed_size] = costs[size]
            closed_next[closed_size] = closed[key] if key in closed else -1
            closed[key] = closed_size
            closed_size += 1
            size += 1
            if size == beam:
                break
    return completed, expanded


def routes(edges, prices, catalog, beam, limit, deadline, *, labels=4, resource=True):
    if beam <= 0 or limit <= 0 or labels <= 0 or deadline <= 0 or not prices.discount:
        raise ValueError('expected positive budgets and Clifford macro costs')
    data = [[prices.costs[kind][site, site + 1] for site in range(prices.width - 1)]
            for kind in ('cz', 'fused', 'swap')]
    durations = np.asarray([[duration for duration, _ in row] for row in data], dtype=np.int64)
    risks = np.asarray([[risk for _, risk in row] for row in data])
    typical = median(risks[0]) + prices.idle * median(durations[0]) * 2 / prices.width
    completed, expanded = explore(adjacency(prices.width, edges), durations, risks, prices.idle,
                                  typical, beam, catalog.links, labels, deadline, resource)
    return shortlist(completed, prices, edges, catalog, limit), expanded
