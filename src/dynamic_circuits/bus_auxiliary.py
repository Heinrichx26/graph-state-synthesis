"""Remote controlled-Z contacts in an occupied-line exchange search."""
from math import log
from typing import NamedTuple

import numpy as np
from numba import njit

from .bus_coupling import pair, schedules
from .bus_routing import LINE
from .run_bus import FEEDBACK


class Links(NamedTuple):
    ports: np.ndarray
    offsets: np.ndarray
    events: np.ndarray
    risks: np.ndarray
    caps: np.ndarray
    wires: int


def trace_events(net, cal, edge, path, choice, *, reverse=None):
    # Encode the real dependencies of each macro. A shared readout epoch
    # synchronizes its cuts. Resets and corrections then proceed in parallel.
    a, b = edge
    backward = edge in net.reverse if reverse is None else reverse
    if backward:
        a, b = b, a
        path = path[::-1]
    indices = (a, *(net.aux[q] for q in path[1:-1]), b)
    h = cal.site(LINE[b]).h.ns
    yield b, b, h, 0
    measured = False
    for op in choice.trace.ops:
        i, j = indices[op.wires[0]], indices[op.wires[-1]]
        if op.name == 'M' and not measured:
            for q in choice.cuts:
                yield indices[q], 0, 0, 1
            measured = True
        lag = 0
        if op.name == 'M':
            lag = 2
        elif op.controls:
            wait = max(cal.site(path[q]).measure.ns for q in op.controls) + FEEDBACK
            yield i, i, wait, 3
        yield i, j, op.end-op.start, lag
    yield b, b, h, 0


def encode(net, cal):
    from .bus_crossing import witness_caps

    ports, events, risks, counts = [], [], [], {}
    offsets = [0]
    for edge, path in net.paths.items():
        choice = net.options[edge]
        ports.append(edge)
        events.extend(trace_events(net, cal, edge, path, choice))
        offsets.append(len(events))
        risks.append(-log(choice.fidelity))
        counts[edge] = choice.cx
    caps = witness_caps(net.width, counts)
    return Links(np.asarray(ports, dtype=np.int64).reshape(-1, 2), np.array(offsets),
                 np.asarray(events, dtype=np.int64).reshape(-1, 4), np.array(risks),
                 caps, net.wires)


@njit(cache=True)
def connect(links, index, rows, clock):
    a, b = links.ports[index]
    rows[a] ^= 1 << b
    rows[b] ^= 1 << a
    epoch = 0
    for k in range(links.offsets[index], links.offsets[index+1]):
        i, j, length, kind = links.events[k]
        if kind == 1:
            epoch = max(epoch, clock[i])
        elif kind == 2:
            clock[i] = epoch + length
        elif kind == 3:
            clock[i] = max(clock[i], epoch + length)
        else:
            clock[i] = clock[j] = max(clock[i], clock[j]) + length
    return links.risks[index]


def contacts(prices, edges, word, links):
    # Identify the logical pairs consumed by the remote contacts. Local
    # gates may be rescheduled between exchanges; link slots are fixed.
    tokens = list(range(prices.width))
    local = set(edges)
    path = []
    remote = {}
    for move in word:
        if move < prices.width-1:
            a = int(move)
            path.append((a, a+1))
            tokens[a], tokens[a+1] = tokens[a+1], tokens[a]
        else:
            a, b = map(int, links.ports[int(move)-prices.width+1])
            local.remove(pair(tokens[a], tokens[b]))
            remote.setdefault(len(path), []).append(('link', a, b))
    if not remote:
        return
    for actions in schedules(prices.width, path, sorted(local), prices.rotations):
        for early in (True, False):
            result = []
            slot = 0
            if early:
                result.extend(remote.get(slot, ()))
            for op in actions:
                if op[0] == 'cz':
                    result.append(op)
                    continue
                if not early:
                    result.extend(remote.get(slot, ()))
                result.append(op)
                slot += 1
                if early:
                    result.extend(remote.get(slot, ()))
            if not early:
                result.extend(remote.get(slot, ()))
            yield tuple(result)


def rank(actions, net):
    ready = [0]*net.wires
    loss = count = 0
    for op in actions:
        kind, a, b = op
        duration, risk, aux = net.prices[op]
        start = max(ready[a], ready[b])
        if aux:
            start = max(start, max(ready[q] for q in aux))
            choice = net.options[a, b]
            count += choice.cx
            for q in aux:
                ready[q] = start + choice.trace.released
        else:
            count += {'cz': 1, 'fused': 2, 'swap': 3}[kind]
        ready[a] = ready[b] = start + duration
        loss += risk
    return loss + net.idle*max(ready), max(ready), count
