"""Evaluate a folded parallel decomposition with independent signs and fidelity checks."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from qiskit import qasm2
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_graph_bench import platform
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import WIDTH, verify_permutation
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks
from dynamic_circuits.state_cycles import folded
from dynamic_circuits.state_eliminate import target
from dynamic_circuits.state_layout import adjacency


def evaluate_device(job):
    name, cases, smoke = job
    cal = platform(name)
    records = []
    for case in cases.itertuples():
        rows = adjacency(WIDTH, ast.literal_eval(case.edges))
        trials = []
        for order, qc in folded(rows):
            jobs = tasks(cal, qc, {}, {})
            score, ns = evaluate(cal, qc, jobs, (), False, FEEDBACK, scheme="log", check=True)[:2]
            if ns <= case.deadline_ns:
                trials.append((score, ns, order, qc, jobs))
        if not trials:
            raise ValueError("no feasible circuit")
        score, ns, order, qc, jobs = max(trials, key=lambda t: (t[0], -t[1]))
        overlap = verify_permutation(target(rows, order), qc, list(range(WIDTH)), zero_input=True)
        seed = (750000000 if smoke else 760000000) + 100 * case.Index
        checked = validate(cal, qc, jobs, (), "log", 2 if smoke else 6, seed, False)
        if abs(checked["twirled"] - score) > 1e-10:
            raise ValueError("score drift")
        records.append(
            dict(
                device=name,
                family=case.family,
                number=case.number,
                order=order,
                ns=ns,
                cx=qc.count_ops()["cx"],
                overlap=overlap,
                program=qasm2.dumps(qc),
                **checked,
            )
        )
    return records


def run(label):
    data = pd.read_csv(OUT / "state_full" / "programs.csv")
    cases = data[(data.arm == "both") & (data.family == "graph2")]
    smoke = label == "smoke"
    if smoke:
        cases = cases[cases.device.isin(["Kyiv", "Aachen"]) & cases.number.isin([811, 814])]
    jobs = [(k, v, smoke) for k, v in cases.groupby("device")]
    with ProcessPoolExecutor(max_workers=min(5, len(jobs), max(1, (os.cpu_count() or 1) // 6))) as pool:
        records = [r for batch in pool.map(evaluate_device, jobs) for r in batch]
    if len(records) != len(cases):
        raise ValueError("incomplete cycle evaluation")
    write_csv(OUT / ("state_cycle_" + label) / "programs.csv", records)
    rows = cases.merge(pd.DataFrame(records), on=["device", "family", "number"], validate="one_to_one")
    print(rows.groupby("device")[["thermal_x", "thermal_y", "ns_x", "ns_y", "cx_x", "cx_y"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    run(parser.parse_args().label)
