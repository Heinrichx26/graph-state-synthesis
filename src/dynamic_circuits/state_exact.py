"""Exhaustive minimum number of entangling gates modulo local Cliffords on a path."""

import argparse
from collections import deque
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.state_controls import complement
from dynamic_circuits.state_eliminate import synthesize


def graph_form(columns, n, i):
    # The unchanged n-2 X columns are independent. Try the four choices
    # of Hadamards on the remaining pair, then row-reduce the X block.
    for flip in range(4):
        x, z = map(list, zip(*columns))
        for j in range(2):
            if flip >> j & 1:
                x[i + j], z[i + j] = z[i + j], x[i + j]
        inverse = {}
        for q, col in enumerate(x):
            mask = 1 << q
            while col:
                bit = col & -col
                if bit not in inverse:
                    inverse[bit] = col, mask
                    break
                pivot, mix = inverse[bit]
                col ^= pivot
                mask ^= mix
        if len(inverse) != n:
            continue
        graph = []
        for q, col in enumerate(z):
            mask = 0
            while col:
                pivot, mix = inverse[col & -col]
                col ^= pivot
                mask ^= mix
            graph.append(mask & ~(1 << q))
        return tuple(graph)
    raise ValueError("no graph chart")


def successors(rows):
    n = len(rows)
    columns = [(1 << q, row) for q, row in enumerate(rows)]
    for i in range(n - 1):
        for a, b in product((1, 2, 3), repeat=2):
            # A pi/4 rotation about a two-site Pauli equals one CX up to local Cliffords.
            mask = 0
            for q, letter in ((i, a), (i + 1, b)):
                if letter & 1:
                    mask ^= rows[q]
                if letter & 2:
                    mask ^= 1 << q
            changed = columns.copy()
            for q, letter in ((i, a), (i + 1, b)):
                x, z = columns[q]
                changed[q] = x ^ (mask if letter & 1 else 0), z ^ (mask if letter & 2 else 0)
            yield i, graph_form(changed, n, i)


def orbit(rows):
    queue = [rows]
    seen = {rows}
    for graph in queue:
        for q in range(len(rows)):
            candidate = complement(graph, q)
            if candidate not in seen:
                queue.append(candidate)
                seen.add(candidate)
    return seen


def exact(n):
    empty = (0,) * n
    distances = {empty: 0}
    frontier = deque([empty])
    while frontier:
        graph = frontier.popleft()
        for _, trial in successors(graph):
            if trial not in distances:
                distances.update(dict.fromkeys(orbit(trial), distances[graph] + 1))
                frontier.append(trial)
    if len(distances) != 1 << (n * (n - 1) // 2):
        raise ValueError("incomplete enumeration")
    return distances


def check(n):
    rng = np.random.default_rng(123 + n)
    order = tuple(range(n))
    records = []
    for graph, optimum in exact(n).items():
        plan = synthesize(graph, order, rng)
        cost = sum(plan.uses)
        lower = sum(plan.ranks)
        if not lower <= optimum <= cost <= 2 * lower:
            raise ValueError((graph, lower, optimum, cost))
        records.append(dict(width=n, adjacency=graph, lower=lower, optimum=optimum, cost=cost))
    endpoint = (1 << (n - 1),) + (0,) * (n - 2) + (1,)
    if next(r for r in records if r["adjacency"] == endpoint)["optimum"] != 2 * n - 3:
        raise ValueError("end-to-end pair")
    print(n, len(records), sum(r["cost"] == r["optimum"] for r in records), flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    label = parser.parse_args().label
    records = [r for n in range(2, 5 if label == "smoke" else 7) for r in check(n)]
    write_csv(OUT / ("state_exact_" + label) / "costs.csv", records)
