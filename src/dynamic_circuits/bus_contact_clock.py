"""Evaluate and move commuting CZ contacts on a scheduled exchange trajectory."""
from math import log1p
from typing import NamedTuple

import numpy as np
from numba import njit

from .bus_contact_assignment import Route
from .bus_routing import LINE


CZ, FUSED, SWAP = range(3)
TYPES = ('cz', 'fused', 'swap')


class Clock(NamedTuple):
    duration: np.ndarray
    loss: np.ndarray
    idle: np.ndarray
    port: np.ndarray
    offsets: np.ndarray
    events: np.ndarray
    wires: int


def model(cal, net, links, physical=LINE):
    width = net.width
    duration = np.zeros((3, width), dtype=np.int64)
    loss = np.zeros((3, width))
    idle = np.empty(width)
    port = np.full((width, width), -1, dtype=np.int64)
    for i, q in enumerate(physical):
        site = cal.site(q)
        idle[i] = .5 / min(site.t2_ns, 2 * site.t1_ns) + .25 / site.t1_ns
        duration[0, i] = site.h.ns
        loss[0, i] = -log1p(-site.h.error)
        if i + 1 < width:
            for k, (a, b) in enumerate(((q, physical[i+1]), (physical[i+1], q)), 1):
                gate = cal.cx(a, b)
                duration[k, i] = gate.ns
                loss[k, i] = -log1p(-gate.error)
    # The low bit encodes the target of a remote controlled-X.
    for j, (a, b) in enumerate(links.ports):
        port[a, b] = 2 * j + int((a, b) in net.reverse)
    return Clock(duration, loss, idle, port, links.offsets, links.events, links.wires)


def pack(route):
    return np.asarray([(CZ if k == 'link' else TYPES.index(k), a, b)
                       for k, a, b in route.actions], dtype=np.int64).reshape(-1, 3)


def unpack(initial, operations):
    actions = tuple(('link' if b > a + 1 else TYPES[k], int(a), int(b)) for k, a, b in operations)
    return Route(tuple(map(int, initial)), actions)


@njit(cache=True)
def bridge(clock, index, ready):
    epoch = 0
    # The first and final Hadamards are handled at the macro boundary.
    for k in range(clock.offsets[index] + 1, clock.offsets[index + 1] - 1):
        i, j, duration, kind = clock.events[k]
        if kind == 1:
            epoch = max(epoch, ready[i])
        elif kind == 2:
            ready[i] = epoch + duration
        elif kind == 3:
            ready[i] = max(ready[i], epoch + duration)
        else:
            ready[i] = ready[j] = max(ready[i], ready[j]) + duration


@njit(cache=True)
def score(operations, clock, risks, deadline):
    # Graph-state preparation starts with H on each wire. Two adjacent Hs
    # on one wire cancel even when disjoint gates intervene in the word.
    width = len(clock.idle)
    pending = np.ones(width, dtype=np.bool_)
    ready = np.zeros(clock.wires, dtype=np.int64)
    loss = 0.
    for op, a, b in operations:
        port = clock.port[a, b]
        target = a if port >= 0 and port % 2 else b
        if op == FUSED:
            pending[a] = not pending[a]
        elif op == CZ:
            pending[target] = not pending[target]
        for q in (a, b):
            if pending[q]:
                ready[q] += clock.duration[0, q]
                loss += clock.loss[0, q]
                pending[q] = False
        if b > a + 1:
            if port < 0 or op != CZ:
                raise ValueError('invalid remote action')
            bridge(clock, port // 2, ready)
            loss += risks[port // 2]
        else:
            start = max(ready[a], ready[b])
            for q in (a, b):
                if ready[q]:
                    loss += clock.idle[q] * (start - ready[q])
            end = start + clock.duration[1, a]
            loss += clock.loss[1, a]
            if op != CZ:
                end += clock.duration[2, a]
                loss += clock.loss[2, a]
            if op == SWAP:
                end += clock.duration[1, a]
                loss += clock.loss[1, a]
            ready[a] = ready[b] = end
        if op != SWAP:
            pending[target] = True
    for q in range(width):
        if pending[q]:
            ready[q] += clock.duration[0, q]
            loss += clock.loss[0, q]
    finish = ready.max()
    for q in range(width):
        loss += clock.idle[q] * (finish - ready[q])
    return max(0, finish - deadline), loss, finish


@njit(cache=True)
def moved_site(site, left, right):
    if site == left:
        return right
    if site == right:
        return left
    return site


@njit(cache=True)
def relocate(operations, clock, risks, deadline, remote, sweeps):
    # Remove one interaction, track its two operands through the exchange
    # word, and test every reachable gap. A crossed bare SWAP can absorb it.
    current = operations.copy()
    best = score(current, clock, risks, deadline)
    for sweep in range(sweeps):
        changed = False
        for index in range(len(current) - 1, -1, -1):
            if index >= len(current) or current[index, 0] != CZ:
                continue
            a, b = current[index, 1], current[index, 2]
            for k in range(index - 1, -1, -1):
                op, left, right = current[k]
                if op != CZ:
                    a = moved_site(a, left, right)
                    b = moved_site(b, left, right)
            trial = current.copy()
            trial[1:index+1] = current[:index]
            for gap in range(len(trial)):
                left, right = min(a, b), max(a, b)
                if right == left + 1 or (remote and clock.port[left, right] >= 0):
                    trial[gap] = CZ, left, right
                    key = score(trial, clock, risks, deadline)
                    if key < best:
                        current, best, changed = trial.copy(), key, True
                if gap + 1 == len(trial):
                    break
                op, u, v = trial[gap + 1]
                if op == SWAP and left == u and right == v:
                    fused = trial[1:].copy()
                    fused[:gap] = trial[:gap]
                    fused[gap, 0] = FUSED
                    key = score(fused, clock, risks, deadline)
                    if key < best:
                        current, best, changed = fused, key, True
                if op != CZ:
                    a = moved_site(a, u, v)
                    b = moved_site(b, u, v)
                trial[gap] = op, u, v
        if not changed:
            break
    return current, best
