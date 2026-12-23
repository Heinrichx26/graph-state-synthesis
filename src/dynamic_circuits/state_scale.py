"""Use the archived line scaling inputs for count and calibrated duration comparisons."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_parity import native
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.state_eliminate import prepare, synthesize, verify
from dynamic_circuits.state_layout import adjacency, local_orders
from dynamic_circuits.state_frontier import finalists


def duration(cal, path, qc):
    ready = [0] * len(path)
    for inst in qc.data:
        wires = [qc.find_bit(q).index for q in inst.qubits]
        a = wires[0]
        name = inst.operation.name
        if name == "cx":
            b = wires[1]
            ready[a] = ready[b] = max(ready[a], ready[b]) + cal.cx(path[a], path[b]).ns
        elif name in ("x", "sx"):
            site = cal.site(path[a])
            ready[a] += (site.h if name == "sx" else site.x).ns
        elif name != "rz":
            raise ValueError(name)
    return max(ready)


def run_device(job):
    name, cases, label = job
    cal = Calibration(name)
    output = []
    for case in cases.itertuples():
        output.append(compile_case(cal, case, label))
        write_csv(OUT / ("state_scale_" + label) / (name + ".csv"), output)
        print(name, case.width, case.family, output[-1]["cx"], flush=True)
    return output


def compile_case(cal, case, label):
    path = ast.literal_eval(case.physical)
    bus = cal.bus(path)
    rows = adjacency(case.width, ast.literal_eval(case.edges))
    rng = np.random.default_rng(case.seed + 1587)
    start = perf_counter()
    budget = int(case.trials)
    layouts = list(local_orders(rows, budget, rng))
    trials = []
    if label.startswith(("frontier", "refined")):
        plans = finalists(rows, layouts, rng, bus, case.base_ns, refine=label.startswith("refined"))
    else:
        plans = [synthesize(rows, order, rng, random_axes=bool(i % 2)) for i, order in enumerate(layouts)]
    if len(plans) != budget:
        raise ValueError("unequal search budget")
    for i, plan in enumerate(plans):
        order = plan.order
        qc = native(prepare(rows, plan))
        verify(rows, order, qc)
        ns = duration(cal, path, qc)
        if qc.count_ops()["cx"] != sum(plan.uses):
            raise ValueError("incorrect lowering")
        trials.append((sum(plan.uses), ns, sum(plan.ranks), i))
    feasible = [t for t in trials if t[1] <= case.base_ns]
    cx, ns, bound, index = min(feasible or trials)
    best = plans[index]
    elapsed = perf_counter() - start
    return dict(
        device=cal.name,
        family=case.family,
        width=case.width,
        seed=case.seed,
        reference_cx=case.cx,
        reference_ns=case.ns,
        deadline_ns=case.base_ns,
        reference_s=case.extra_s,
        seconds=elapsed,
        budget=budget,
        feasible=len(feasible),
        trials=trials,
        cx=cx,
        ns=ns,
        order_bound=bound,
        order=best.order,
        uses=best.uses,
    )


def run(label):
    cases = pd.read_csv(OUT / "graph_scale_matched_full" / "programs.csv")
    cases = cases[cases.arm == "joint"]
    if label in ("refined_smoke", "frontier_smoke"):
        cases = cases[(cases.device == "Kyiv") & (cases.width.isin((16, 64)))]
    elif label == "smoke":
        cases = cases[
            (cases.device == "Kyiv")
            & (
                ((cases.width == 16) & (cases.family == "grid"))
                | ((cases.width == 64) & (cases.family == "quartic"))
            )
        ]
    jobs = [(name, group, label) for name, group in cases.groupby("device")]
    with ProcessPoolExecutor(max_workers=min(len(jobs), 4, max(1, (os.cpu_count() or 1) // 6))) as pool:
        rows = [r for batch in pool.map(run_device, jobs) for r in batch]
    if len(rows) != {"smoke": 2, "frontier_smoke": 6, "refined_smoke": 6}.get(label, 75):
        raise ValueError("missing scaling pair")
    write_csv(OUT / ("state_scale_" + label) / "programs.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "label", choices=("smoke", "full", "frontier_smoke", "frontier_full", "refined_smoke", "refined_full")
    )
    run(parser.parse_args().label)
