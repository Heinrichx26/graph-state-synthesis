"""Search occupied-line CZ routes using a dual packing of necessary crossings."""
from statistics import median

import numpy as np
from numba import njit

from .bus_auxiliary import connect, contacts, rank
from .bus_coupling import diverse, schedules


def adjacency(width, edges):
    if not 2 <= width <= 15:
        raise ValueError('the packed adjacency key supports 2 to 15 sites')
    rows = np.zeros(width, dtype=np.int64)
    for a, b in edges:
        if not 0 <= a < b < width or rows[a] & (1 << b):
            raise ValueError('expected distinct upper triangular edges')
        rows[a] |= 1 << b
        rows[b] |= 1 << a
    return rows


@njit(cache=True)
def packing(rows, capacity, reverse=False, caps=None):
    # Each pending CZ costs one CX. Crossing its operands costs at least
    # one extra CX (fused) and every other crossing costs three. For i<k<j
    # the pending pair ij needs ik or kj to cross before its first contact.
    width = len(rows)
    for i in range(width):
        for j in range(i+1, width):
            capacity[i, j] = 1 if rows[i] & (1 << j) else 3
    residual = dual = distance = 0
    for gap in range(1, width):
        for start in range(width-gap):
            i = width-gap-1-start if reverse else start
            j = i+gap
            if not rows[i] & (1 << j):
                continue
            residual += 1
            distance += gap-1
            for k in range(i+1, j):
                amount = min(capacity[i, k], capacity[k, j])
                if caps is not None:
                    amount = min(amount, caps[gap])
                capacity[i, k] -= amount
                capacity[k, j] -= amount
                dual += amount
    return residual, dual, distance


def witness_caps(width, links):
    """Bound the charge for an intervening token when a remote CZ is available.

    For a pair at gap g, at most min(g-1,d-1) original intervening tokens
    can remain between its operands at a remote CZ spanning d sites of
    separation. Each other witness has an actual crossing. The remote
    budget is the macro CX count minus the unit already charged per CZ.
    """
    caps = np.full(width, 3, dtype=np.int64)
    for (a, b), count in links.items():
        if not 0 <= a < b < width or b-a < 2 or count < 1:
            raise ValueError('invalid remote cost')
        for gap in range(2, width):
            caps[gap] = min(caps[gap], (count-1)//min(gap-1, b-a-1))
    return caps


def lower_bound(width, edges, caps=None):
    rows = adjacency(width, edges)
    capacity = np.empty((width, width), dtype=np.int8)
    return max(sum(packing(rows, capacity, reverse, caps)[:2]) for reverse in (False, True))


@njit(cache=True)
def execute(clock, site, duration):
    end = max(clock[site], clock[site+1]) + duration
    clock[site] = clock[site+1] = end


@njit(cache=True)
def exchange(rows, clock, site, durations, risks):
    # Keep a CZ pending while adjacent. When contact ends, a crossing
    # fuses it or a departing neighbor triggers a standalone gate.
    loss = 0.
    for i in (site-1, site+1):
        if 0 <= i < len(rows)-1 and rows[i] & (1 << (i+1)):
            execute(clock, i, durations[0, i])
            loss += risks[0, i]
            rows[i] ^= 1 << (i+1)
            rows[i+1] ^= 1 << i
    kind = 2
    if rows[site] & (1 << (site+1)):
        rows[site] ^= 1 << (site+1)
        rows[site+1] ^= 1 << site
        kind = 1
    execute(clock, site, durations[kind, site])
    rows[site], rows[site+1] = rows[site+1], rows[site]
    for i in range(len(rows)):
        bits = (rows[i] >> site) & 3
        if bits == 1 or bits == 2:
            rows[i] ^= 3 << site
    return loss + risks[kind, site]


@njit(cache=True)
def state_key(rows):
    # Two words store one bit per pair, independent of input token names.
    low = high = 0
    for i in range(len(rows)-1):
        bits = rows[i] >> (i+1)
        if i < 4:
            low = (low << (len(rows)-1-i)) | bits
        else:
            high = (high << (len(rows)-1-i)) | bits
    return low, high


@njit(cache=True)
def explore(initial, durations, risks, idle, typical, beam, use_dual, links=None, progress=False):
    width = len(initial)
    # Budget one reversal, plus at most one remote operation per edge.
    horizon = width*(width-1)//2
    moves_per_state = width-1
    wires = width
    if links is not None:
        moves_per_state += len(links.ports)
        wires = links.wires
        horizon += width*(width-1)//2
    space = beam*moves_per_state
    states = np.zeros((beam, width), dtype=np.int64)
    states[0] = initial
    clocks = np.zeros((beam, wires), dtype=np.int64)
    used = np.zeros(beam, dtype=np.bool_)
    costs = np.zeros(beam)
    words = np.empty((beam, horizon), dtype=np.int8)
    next_states = np.empty((space, width), dtype=np.int64)
    next_clocks = np.empty((space, wires), dtype=np.int64)
    next_used = np.empty(space, dtype=np.bool_)
    next_costs = np.empty(space)
    scores = np.empty(space)
    parents = np.empty(space, dtype=np.int64)
    moves = np.empty(space, dtype=np.int64)
    capacity = np.empty((width, width), dtype=np.int8)
    completed = []
    size = 1
    expanded = 0
    best = np.inf
    closed = {(state_key(initial), False): 0.}
    for depth in range(horizon):
        count = 0
        advance_index = -1
        advance_rank = np.inf
        for p in range(size):
            rows = states[p]
            for site in range(moves_per_state):
                remote = site >= width-1
                if remote and links is not None:
                    index = site-width+1
                    a, b = links.ports[index]
                    if not rows[a] & (1 << b):
                        continue
                elif not (rows[site] >> (site+2) or rows[site+1] & ((1 << site)-1)):
                    continue
                child = next_states[count]
                clock = next_clocks[count]
                child[:] = rows
                clock[:] = clocks[p]
                if remote and links is not None:
                    loss = costs[p] + connect(links, index, child, clock)
                else:
                    loss = costs[p] + exchange(child, clock, site, durations, risks)
                expanded += 1
                has_link = used[p] or remote
                if links is None:
                    remaining, dual, distance = packing(child, capacity)
                else:
                    remaining, dual, distance = packing(child, capacity, False, links.caps)
                if distance == 0:
                    if links is not None and not has_link:
                        continue
                    for i in range(width-1):
                        if child[i] & (1 << (i+1)):
                            loss += risks[0, i]
                            execute(clock, i, durations[0, i])
                    value = loss + idle*clock.max()
                    if value <= best*1.2:
                        word = words[p, :depth+1].copy()
                        word[depth] = site
                        completed.append((value, word))
                        best = min(best, value)
                    continue
                prefix = loss + idle*clock.max()
                if prefix > best:
                    continue
                # The packed integer bound applies to CX count. The weighted
                # ranking below guides the beam and carries no optimality claim.
                future = remaining + (dual if use_dual else 0) + 0.85*distance
                scores[count] = prefix + typical*future
                if progress:
                    # Reserve a slot for a state near completion. A few
                    # expensive couplers can otherwise trap an entire beam.
                    key = (state_key(child), has_link)
                    if key in closed and closed[key] <= prefix:
                        continue
                    effort = remaining + distance + (0 if has_link or links is None else width)
                    if effort < advance_rank:
                        advance_rank = effort
                        advance_index = count
                next_costs[count] = loss
                next_used[count] = has_link
                parents[count] = p
                moves[count] = site
                count += 1
        if count == 0:
            break
        if advance_index >= 0:
            scores[advance_index] = -np.inf
        seen = set()
        previous = words.copy()
        size = 0
        for index in np.argsort(scores[:count]):
            key = (state_key(next_states[index]), next_used[index])
            if key in seen:
                continue
            seen.add(key)
            if progress:
                closed[key] = next_costs[index] + idle*next_clocks[index].max()
            states[size] = next_states[index]
            clocks[size] = next_clocks[index]
            used[size] = next_used[index]
            costs[size] = next_costs[index]
            words[size, :depth] = previous[parents[index], :depth]
            words[size, depth] = moves[index]
            size += 1
            if size == beam:
                break
    return completed, expanded


def routes(edges, prices, beam, limit, *, use_dual=True, count_only=False, links=None, net=None,
           progress=False):
    width = prices.width
    rows = adjacency(width, edges)
    if links is not None and (net is None or count_only):
        raise ValueError('remote search requires calibrated network prices')
    if all(b == a+1 for a, b in edges):
        if links is not None:
            return [], 0
        return [tuple(('cz', a, b) for a, b in edges)], 0
    if beam <= 0 or limit <= 0 or not prices.discount:
        raise ValueError('expected a positive search budget and Clifford prices')
    data = [[prices.costs[kind][i, i+1] for i in range(width-1)] for kind in ('cz','fused','swap')]
    durations = np.array([[d for d, _ in row] for row in data], dtype=np.int64)
    risks = np.array([[r for _, r in row] for row in data])
    idle = prices.idle
    if count_only:
        risks[:] = np.array([1., 2., 3.])[:, None]
        idle = 0.
    typical = median(risks[0]) + idle*median(durations[0])*2/width
    completed, expanded = explore(rows, durations, risks, idle, typical, beam, use_dual, links, progress)
    ranked = {}
    for value, word in sorted(completed, key=lambda x: x[0])[:8*limit]:
        if links is not None:
            for actions in contacts(prices, edges, word, links):
                cost, delay, gates = rank(actions, net)
                ranked[actions] = (value+cost, delay, gates)
            continue
        path = tuple((int(i), int(i)+1) for i in word)
        for actions in schedules(width, path, edges, prices.rotations):
            ranked[actions] = prices.rank(actions)
    return diverse(ranked, limit), expanded
