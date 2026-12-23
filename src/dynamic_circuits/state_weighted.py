"""Independent shortest paths and exhaustive free placements on small graphs."""

import argparse
import ast
import csv
from heapq import heappop, heappush
from itertools import permutations
from pathlib import Path
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_cut_layout import prefix_cost
from dynamic_circuits.bus_graph_bench import platform
from dynamic_circuits.bus_routing import LINE
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.state_eliminate import prepare, synthesize, verify
from dynamic_circuits.state_exact import orbit, successors
from dynamic_circuits.state_layout import adjacency, profile, table, trace
from dynamic_circuits.bus_parity import native


def distances(weights):
    n = len(weights) + 1
    empty = (0,) * n
    distance = {}
    queue = [(0, empty)]
    while queue:
        value, graph = heappop(queue)
        if graph in distance:
            continue
        distance.update(dict.fromkeys(orbit(graph), value))
        for link, trial in successors(graph):
            if trial not in distance:
                heappush(queue, (value + weights[link], trial))
    if len(distance) != 1 << (n * (n - 1) // 2):
        raise ValueError("incomplete minimum costs")
    return distance


def costs(device, n):
    if device == "uniform":
        return (1,) * (n - 1)
    cal = platform(device)
    return tuple(
        round(1e6 * min(cal.cx(a, b).error, cal.cx(b, a).error))
        for a, b in zip(LINE[: n - 1], LINE[1:n], strict=True)
    )


def placed(rows, order):
    return tuple(sum(1 << j for j, v in enumerate(order) if rows[u] >> v & 1) for u in order)


def solve(n, label):
    rng = np.random.default_rng(12860 + n)
    graphs = [adjacency(n, g.edges) for g in nx.graph_atlas_g() if len(g) == n and g.number_of_edges()]
    records = []
    cases = (
        ["uniform", "Kyiv"]
        if label == "smoke"
        else ["uniform", "Kyiv", "Brisbane", "Torino", "Chicago", "Brussels"]
    )
    for device in cases:
        weights = costs(device, n)
        exact = distances(weights)
        if device == "uniform":
            with (OUT / "state_exact_full" / "costs.csv").open(encoding="utf8") as stream:
                for r in csv.DictReader(stream):
                    if int(r["width"]) == n and exact[ast.literal_eval(r["adjacency"])] != int(r["optimum"]):
                        raise ValueError("unit weight disagreement")
        for index, graph in enumerate(graphs):
            ranks, sizes, _ = table(graph)
            dp = prefix_cost(ranks * np.r_[0.0, weights, 0.0][sizes])
            optimum = min(exact[placed(graph, order)] for order in permutations(range(n)))
            values = []
            for i in range(12):
                order = trace(dp, n, rng, 0.0)
                plan = synthesize(graph, order, rng, random_axes=bool(i % 2))
                value = int(np.dot(weights, plan.uses))
                if (
                    np.dot(weights, profile(graph, order)) != dp[-1]
                    or not dp[-1] <= optimum <= value <= 2 * dp[-1]
                ):
                    raise ValueError("invalid placement bound")
                values.append((value, i, plan))
            best12 = min(values)[0]
            # Additional attempts use a separate stream and the computable bound alone.
            more = np.random.default_rng(420000 + 10000 * n + 500 * cases.index(device) + index)
            while min(values)[0] > int(dp[-1]) and len(values) < 128:
                order = trace(dp, n, more, 0.0)
                plan = synthesize(graph, order, more, random_axes=bool(len(values) % 2))
                value = int(np.dot(weights, plan.uses))
                if np.dot(weights, plan.ranks) != dp[-1] or not dp[-1] <= optimum <= value <= 2 * dp[-1]:
                    raise ValueError("invalid continued search")
                values.append((value, len(values), plan))
            best, _, plan = min(values)
            verify(graph, plan.order, native(prepare(graph, plan)))
            records.append(
                dict(
                    width=n,
                    graph=index,
                    adjacency=graph,
                    device=device,
                    weights=weights,
                    bound=int(dp[-1]),
                    optimum=optimum,
                    first=values[0][0],
                    first12=best12,
                    attempts=len(values),
                    best=best,
                    order=plan.order,
                    uses=plan.uses,
                )
            )
        print(n, device, weights, len(graphs), flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    label = parser.parse_args().label
    widths = (4, 6) if label == "smoke" else range(2, 7)
    rows = [r for n in widths for r in solve(n, label)]
    write_csv(OUT / ("state_weighted_" + label) / "costs.csv", rows)
    print(
        len(rows), sum(r["best"] == r["optimum"] for r in rows), max(r["best"] / r["optimum"] for r in rows)
    )
