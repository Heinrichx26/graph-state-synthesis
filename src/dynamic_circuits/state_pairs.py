"""Bell fidelity after measuring a shortest path in the frozen graph state."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import pandas as pd
import stim
from qiskit import qasm2
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_graph_bench import platform
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import LINE, WIDTH
from dynamic_circuits.bus_thermal import propagate, program
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks
from dynamic_circuits.state_eliminate import verify
from dynamic_circuits.state_layout import adjacency


def observables(graph, order, ideal, readout):
    positions = dict(zip(order, LINE, strict=True))
    inverse = stim.Tableau.from_circuit(ideal).inverse()
    targets, masks, factors = [], [], []
    for u, v in combinations(range(WIDTH), 2):
        path = min(nx.all_shortest_paths(graph, u, v))
        targets.append((u, v, len(path) - 1))
        even, odd = path[::2], path[1::2]
        pair = []
        for vertices in (even, odd, path):
            value = stim.PauliString(len(inverse))
            for vertex in vertices:
                generator = stim.PauliString(len(inverse))
                generator[positions[vertex]] = "X"
                for neighbor in graph[vertex]:
                    generator[positions[neighbor]] = "Z"
                value *= generator
            factor = 1.0
            for node, wire in positions.items():
                if node in (u, v):
                    if not value[wire]:
                        raise ValueError("missing endpoint")
                elif value[wire]:
                    if value[wire] != (1 if node in path else 3):
                        raise ValueError("incompatible measurement")
                    factor *= 1 - 2 * readout[wire]
            original = inverse(value)
            if original.sign != 1 or any(original[q] not in (0, 3) for q in range(len(original))):
                raise ValueError("observable outside prepared stabilizer")
            pair.append(sum(1 << i for i, q in enumerate(LINE[::-1]) if original[q]))
            factors.append(factor)
        if pair[0] ^ pair[1] != pair[2] or len(set(pair)) != 3:
            raise ValueError("wrong Bell generators")
        masks.extend(pair)
    return targets, np.array(masks), np.array(factors).reshape(-1, 3)


def work(job):
    device, frame, passes = job
    cal = platform(device)
    readout = {q: cal.site(q).measure.error for q in LINE}
    results = []
    for row in frame.itertuples():
        graph = nx.Graph(ast.literal_eval(row.edges))
        order = ast.literal_eval(row.order)
        circuit = qasm2.loads(row.program, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        verify(adjacency(WIDTH, graph.edges), order, circuit)
        jobs = tasks(cal, circuit, {}, {})
        ideal, events, start, gaps, unital = evaluate(
            cal, circuit, jobs, (), False, FEEDBACK, scheme="log", return_schedule=True
        )
        if abs(unital.mean() - row.twirled) > 1e-10 or start[-1] != row.ns:
            raise ValueError("schedule mismatch")
        targets, masks, factors = observables(graph, order, ideal, readout)
        args = program(cal, ideal, events, start, gaps, False)
        seed = 810000000 + 1000 * row.Index
        np.testing.assert_allclose(propagate(*args, masks, False, seed), unital[masks], atol=1e-10, rtol=0.0)
        samples = np.stack([propagate(*args, masks, True, seed + i) for i in range(passes)])
        values = (1 + (samples.reshape(passes, -1, 3) * factors).sum(axis=2)) / 4
        for i, (u, v, distance) in enumerate(targets):
            results.append(
                dict(
                    device=device,
                    family=row.family,
                    number=row.number,
                    arm=row.arm,
                    u=u,
                    v=v,
                    distance=distance,
                    bell=values[:, i].mean(),
                    se=values[:, i].std(ddof=1) / np.sqrt(passes),
                    seed=seed,
                    passes=passes,
                )
            )
    return results


def run(label):
    data = pd.concat(
        [
            pd.read_csv(OUT / folder / "programs.csv")
            for folder in ["state_drift_full", "state_drift_full_matching"]
        ],
        ignore_index=True,
    )
    smoke = label == "smoke"
    if smoke:
        data = data[data.device.isin(["Kyiv", "Torino"]) & data.number.isin([92840, 93140])]
    jobs = [(name, frame, 8 if smoke else 128) for name, frame in data.groupby("device")]
    with ProcessPoolExecutor(max_workers=min(len(jobs), max(1, (os.cpu_count() or 1) // 5))) as pool:
        results = [r for batch in pool.map(work, jobs) for r in batch]
    frame = pd.DataFrame(results)
    if len(frame) != 105 * len(data) or frame.duplicated(["device", "number", "arm", "u", "v"]).any():
        raise ValueError("invalid workload coverage")
    write_csv(OUT / ("state_pairs_" + label) / "scores.csv", results)
    print(frame.groupby("arm").bell.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    run(parser.parse_args().label)
