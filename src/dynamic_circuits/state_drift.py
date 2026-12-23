"""Select on archived 2024 costs, then reschedule the frozen circuits on 2025 targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import numpy as np
from qiskit import qasm2
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_graph_bench import platform
from dynamic_circuits.bus_history import DIRECTORY
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import LINE, WIDTH
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks
from dynamic_circuits.state_bench import generate
from dynamic_circuits.state_controls import route_orbit
from dynamic_circuits.state_eliminate import verify
from dynamic_circuits.state_layout import adjacency, table
from dynamic_circuits.state_matching import route as matching


DEVICES = ("Brisbane", "Kyiv", "Quebec", "Sherbrooke", "Torino")
FAMILIES = ("tree", "small_world", "attachment", "binomial")
ARMS = ("orbit", "random", "left", "both")


class Archive:
    def __init__(self, device, physical):
        old = Calibration(device, snapshot=DIRECTORY / device)
        self.bus = old.bus(physical)
        self.date = old.date

    def cx(self, a, b):
        return self.bus.cx(LINE.index(a), LINE.index(b))

    def site(self, q):
        return self.bus.sites[LINE.index(q)]


def graphs(label):
    inputs = []
    for i, family in enumerate(FAMILIES):
        for j in range(1 if label == "smoke" else 5):
            seed = (87790 if label == "smoke" else 92840) + i * 100 + j
            if family == "tree":
                graph = nx.random_labeled_tree(WIDTH, seed=seed)
            elif family == "small_world":
                graph = nx.watts_strogatz_graph(WIDTH, 4, 0.3, seed=seed)
            elif family == "attachment":
                graph = nx.barabasi_albert_graph(WIDTH, 2, seed=seed)
            else:
                graph = nx.gnp_random_graph(WIDTH, 0.4, seed=seed)
            if any(nx.is_isomorphic(graph, g) for _, _, g in inputs):
                raise ValueError("duplicated structure")
            inputs.append((family, seed, graph))
    return inputs


def choose(cal, rows, arm, seed, budget):
    start = perf_counter()
    cost = np.array([min(cal.cx(a, b).error, cal.cx(b, a).error) for a, b in zip(LINE, LINE[1:])])
    if arm in ("orbit", "matching"):
        route = route_orbit if arm == "orbit" else matching
        candidates = ((arm, *route(rows, seed + i), None) for i in range(budget))
    else:
        candidates = generate(rows, cost / cost.mean(), seed, budget, arm, cal, 10**12)
    pool = []
    for _, order, qc, _ in candidates:
        verify(rows, order, qc)
        jobs = tasks(cal, qc, {}, {})
        score, ns = evaluate(cal, qc, jobs, (), False, FEEDBACK, scheme="log")[:2]
        pool.append((score, ns, order, qc))
    score, ns, order, qc = max(pool, key=lambda x: (x[0], -x[1]))
    return dict(
        arm=arm,
        training=score,
        training_ns=ns,
        order=order,
        program=qasm2.dumps(qc),
        cx=qc.count_ops()["cx"],
        seconds=perf_counter() - start,
    )


def work(job):
    label, device, resume, arms = job
    panel = label + ("_matching" if arms == ("matching",) else "")
    current = platform(device)
    physical = getattr(current, "chain", LINE)
    old = Archive(device, physical)
    new_date = getattr(current, "hardware", current).date
    if old.date >= new_date:
        raise ValueError("calibration order")
    path = OUT / ("state_drift_" + panel) / (device + ".csv")
    results = []
    if resume and path.exists():
        with path.open(encoding="utf8", newline="") as stream:
            results = list(csv.DictReader(stream))
    budget, repeats = (4, 2) if label == "smoke" else (12, 6)
    for idx, (family, seed, graph) in enumerate(graphs(label)):
        if sum(int(r["number"]) == seed for r in results) == len(arms):
            continue
        rows = adjacency(WIDTH, graph.edges)
        lower = int(table(rows)[2][-1])
        choices = [choose(old, rows, arm, seed * 100, budget) for arm in arms]
        for i, row in enumerate(choices):
            circuit = qasm2.loads(row["program"], custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            verify(rows, row["order"], circuit)
            jobs = tasks(current, circuit, {}, {})
            rand = (
                (730000000 if label == "smoke" else 740000000)
                + 100000 * DEVICES.index(device)
                + 1000 * idx
                + 100 * (4 if row["arm"] == "matching" else i)
            )
            _, ns = evaluate(current, circuit, jobs, (), False, FEEDBACK, scheme="log", check=True)[:2]
            score = validate(current, circuit, jobs, (), "log", repeats, rand, False)
            results.append(
                dict(
                    device=device,
                    family=family,
                    number=seed,
                    physical=physical,
                    design=old.date,
                    test=new_date,
                    budget=budget,
                    edges=tuple(graph.edges),
                    lower=lower,
                    ns=ns,
                    **row,
                    **score,
                )
            )
        write_csv(path, results)
        print(device, family, seed, [round(v["thermal"], 3) for v in results[-len(arms) :]], flush=True)
    return results


def run(label, resume, matching_only):
    arms = ("matching",) if matching_only else ARMS
    panel = label + ("_matching" if matching_only else "")
    names = ("Kyiv", "Torino") if label == "smoke" else DEVICES
    jobs = [(label, device, resume, arms) for device in names]
    workers = min(len(names), max(1, (os.cpu_count() or 1) // 5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(work, jobs) for r in batch]
    keys = {(r["device"], int(r["number"]), r["arm"]) for r in rows}
    if len(keys) != len(rows) or keys != {
        (d, s, a) for d in names for _, s, _ in graphs(label) for a in arms
    }:
        raise ValueError("incomplete cross-date evaluation")
    write_csv(OUT / ("state_drift_" + panel) / "programs.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--matching", action="store_true")
    args = parser.parse_args()
    run(args.label, args.resume, args.matching)
