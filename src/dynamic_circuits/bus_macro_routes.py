"""Remote macro alternatives, resource transitions, and circuit reconstruction."""
from collections import defaultdict, deque
from dataclasses import dataclass
from math import log

import numpy as np

from .bus_auxiliary import Links, connect, trace_events
from .bus_block_bench import Entry
from .bus_coupling import diverse, pair, schedules
from .bus_crossing import execute, witness_caps
from .bus_parity import emit, equivalent
from .bus_retime import evaluate
from .bus_routing import operations
from .run_bus import FEEDBACK
from .run_bus_applications import tasks


@dataclass(frozen=True)
class MacroLibrary:
    links: Links
    choices: tuple
    reverse: tuple
    counts: tuple


@dataclass(frozen=True)
class MacroRoute:
    actions: tuple
    macros: tuple


def library(net, cal, *, fixed=False):
    """Encode both directions and all retained implementations on each bypass."""
    ports, events, risks, choices, reverse, counts = [], [], [], [], [], []
    offsets = [0]
    minimum_counts = {}
    for edge, path in net.paths.items():
        candidates = [(edge in net.reverse, net.options[edge])] if fixed else [
            (backward, choice) for backward in (False, True)
            for choice in net.catalog[path[::-1] if backward else path]['combined']]
        minimum_counts[edge] = min(choice.cx for _, choice in candidates)
        for backward, choice in candidates:
            ports.append(edge)
            events.extend(trace_events(net, cal, edge, path, choice, reverse=backward))
            offsets.append(len(events))
            risks.append(-log(choice.fidelity))
            choices.append(choice)
            reverse.append(backward)
            counts.append(choice.cx)
    links = Links(np.asarray(ports, dtype=np.int64).reshape(-1, 2), np.asarray(offsets, dtype=np.int64),
                  np.asarray(events, dtype=np.int64).reshape(-1, 4), np.asarray(risks),
                  witness_caps(net.width, minimum_counts), net.wires)
    return MacroLibrary(links, tuple(choices), tuple(reverse), tuple(counts))


def contacts(prices, edges, word, catalog):
    tokens = list(range(prices.width))
    local = set(edges)
    path, selected = [], []
    remote = defaultdict(list)
    for move in word:
        if move < prices.width - 1:
            a = int(move)
            path.append((a, a + 1))
            tokens[a], tokens[a + 1] = tokens[a + 1], tokens[a]
        else:
            index = int(move) - prices.width + 1
            a, b = map(int, catalog.links.ports[index])
            local.remove(pair(tokens[a], tokens[b]))
            if catalog.reverse[index]:
                a, b = b, a
            remote[len(path)].append(('link', a, b))
            selected.append(index)
    if not selected:
        return
    for actions in schedules(prices.width, tuple(path), sorted(local), prices.rotations):
        for early in (True, False):
            result = []
            slot = 0
            if early:
                result.extend(remote[slot])
            for action in actions:
                if action[0] == 'cz':
                    result.append(action)
                    continue
                if not early:
                    result.extend(remote[slot])
                result.append(action)
                slot += 1
                if early:
                    result.extend(remote[slot])
            if not early:
                result.extend(remote[slot])
            yield MacroRoute(tuple(result), tuple(selected))


def rank(route, prices, catalog):
    clock = np.zeros(catalog.links.wires, dtype=np.int64)
    rows = np.zeros(prices.width, dtype=np.int64)
    selected = iter(route.macros)
    risk = count = 0
    for kind, a, b in route.actions:
        if kind == 'link':
            index = next(selected)
            risk += connect(catalog.links, index, rows, clock)
            count += catalog.counts[index]
        else:
            duration, loss = prices.costs[kind][a, b]
            execute(clock, a, duration)
            risk += loss
            count += prices.gates[kind]
    return risk + prices.idle * clock.max(), int(clock.max()), count


def shortlist(completed, prices, edges, catalog, limit):
    ranked = {}
    for _, word in sorted(completed, key=lambda item: item[0])[:8 * limit]:
        for route in contacts(prices, edges, word, catalog):
            ranked[route] = rank(route, prices, catalog)
    return diverse(ranked, limit)


def compile_route(cal, net, placed, block, route, catalog, name, index):
    circuit, final = emit(block, route.actions)
    equivalent(placed, circuit, final)
    jobs = tasks(cal, circuit, net.paths, net.catalog)
    by_edge = defaultdict(deque)
    selected = iter(route.macros)
    for kind, a, b in route.actions:
        if kind == 'link':
            by_edge[pair(a, b)].append(catalog.choices[next(selected)])
    choices = []
    for kind, wires in operations(circuit):
        if kind == 'cx' and abs(wires[1] - wires[0]) > 1:
            if not by_edge[pair(*wires)]:
                raise ValueError('native compilation changed a remote operation')
            choices.append(by_edge[pair(*wires)].popleft())
    if any(by_edge.values()):
        raise ValueError('native compilation removed a remote operation')
    fidelity, duration = evaluate(cal, circuit, jobs, tuple(choices), False, FEEDBACK, scheme='log')[:2]
    return Entry(name, index, circuit, final, jobs, tuple(choices), route.actions, fidelity, duration)
