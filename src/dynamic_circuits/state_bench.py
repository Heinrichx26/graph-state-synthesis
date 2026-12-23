"""Compare state preparation with frozen routed implementations on identical device paths."""

import argparse
import ast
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

import numpy as np
import pandas as pd
from qiskit import qasm2
from qiskit.quantum_info import StabilizerState

from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_cut_bench import source_for
from dynamic_circuits.bus_graph_bench import platform
from dynamic_circuits.bus_parity import native, split
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import LINE, WIDTH, verify_permutation
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks
from dynamic_circuits.state_controls import controls
from dynamic_circuits.state_eliminate import synthesize, prepare, target, verify
from dynamic_circuits.state_layout import adjacency, orders, profile, table

ARMS = ("state_control", "random", "left", "count", "both")


def estimate(plan, cal, deadline):
    ready = [0] * WIDTH
    loss = 0.0
    for name, a, b in reversed(plan.ops):
        if name == "cx":
            gate = cal.cx(LINE[a], LINE[b])
            ready[a] = ready[b] = max(ready[a], ready[b]) + gate.ns
            loss += gate.error
        elif name in ("h", "sx"):
            gate = cal.site(LINE[a]).h
            ready[a] += gate.ns
            loss += gate.error
    duration = max(ready)
    rate = sum(0.5 / cal.site(q).t2_ns + 0.25 / cal.site(q).t1_ns for q in LINE)
    return max(0, duration - deadline), loss + duration * rate, duration


def generate(rows, weights, seed, budget, arm, cal, deadline):
    rng = np.random.default_rng(seed)
    count = budget if arm == "state_control" else 12 * budget
    if arm == "random":
        layouts = [tuple(map(int, rng.permutation(WIDTH))) for _ in range(count)]
    else:
        layouts = list(orders(rows, weights, count, rng))
    if arm == "state_control":
        for name, order, qc in controls(rows, layouts, seed):
            yield name, order, qc, None
        return
    mode = "left" if arm == "left" else "both"
    pool = [
        synthesize(rows, order, rng, mode=mode, random_axes=i % 4 >= 2) for i, order in enumerate(layouts)
    ]
    ranked = sorted(pool, key=lambda plan: estimate(plan, cal, deadline))
    fewest = min(pool, key=lambda plan: (sum(plan.uses), estimate(plan, cal, deadline)))
    selected = [fewest] + [p for p in ranked if p is not fewest][: budget - 1]
    for plan in selected:
        yield mode, plan.order, native(prepare(rows, plan)), plan


def benchmark(cal, case, seed, smoke):
    source = source_for(case.family, case.number)
    rows = adjacency(WIDTH, split(source).edges)
    if not StabilizerState(source).equiv(StabilizerState(target(rows, range(WIDTH)))):
        raise ValueError("incorrect input graph")
    budget, repeats = (6, 2) if smoke else (12, 6)
    physical = getattr(cal, "chain", LINE)
    if tuple(physical) != ast.literal_eval(case.physical):
        raise ValueError("physical path mismatch")
    cost = np.array([min(cal.cx(a, b).error, cal.cx(b, a).error) for a, b in zip(LINE, LINE[1:])])
    weights = cost / cost.mean()
    start = perf_counter()
    lower = int(table(rows)[-1][-1])
    layout_s = perf_counter() - start
    selected = []
    edges = split(source).edges
    for arm in ARMS:
        if arm == "count":
            continue
        start = perf_counter()
        candidates = []
        for name, order, qc, plan in generate(rows, weights, seed, budget, arm, cal, case.deadline_ns):
            verify(rows, order, qc)
            jobs = tasks(cal, qc, {}, {})
            fidelity, ns = evaluate(cal, qc, jobs, (), False, FEEDBACK, scheme="log")[:2]
            cx = qc.count_ops().get("cx", 0)
            if plan and (cx != sum(plan.uses) or cx < lower):
                raise ValueError("count drift")
            candidates.append(
                dict(
                    method=name,
                    order=order,
                    qc=qc,
                    jobs=jobs,
                    twirled=fidelity,
                    ns=ns,
                    cx=cx,
                    gaps=plan.gaps if plan else -1,
                    ranks=profile(rows, order),
                    uses=plan.uses if plan else (),
                )
            )
        elapsed = perf_counter() - start + (0.0 if arm == "random" else layout_s)
        feasible = [c for c in candidates if c["ns"] <= case.deadline_ns]
        for tag in ("both", "count") if arm == "both" else (arm,):
            if tag == "count":
                winner = min(feasible or candidates, key=lambda c: (c["cx"], c["ns"]))
            else:
                winner = max(feasible or candidates, key=lambda c: (c["twirled"], -c["ns"]))
            selected.append(
                dict(
                    arm=tag,
                    **winner,
                    feasible=len(feasible),
                    seconds=elapsed,
                    candidate_cx=[c["cx"] for c in candidates],
                    candidate_ns=[c["ns"] for c in candidates],
                    candidate_scores=[c["twirled"] for c in candidates],
                )
            )
    validated = {}
    for j, row in enumerate(selected):
        qc, jobs = row.pop("qc"), row.pop("jobs")
        program = qasm2.dumps(qc)
        if program not in validated:
            checked = verify_permutation(target(rows, row["order"]), qc, list(range(WIDTH)), zero_input=True)
            thermal = validate(cal, qc, jobs, (), "log", repeats, seed + 100 * (j + 1), False)
            if abs(thermal.pop("twirled") - row["twirled"]) > 1e-10:
                raise ValueError("validation circuit drift")
            validated[program] = dict(overlap=checked, **thermal)
        yield dict(
            device=case.device,
            family=case.family,
            number=case.number,
            panel=case.panel,
            physical=physical,
            topology=case.topology,
            deadline_ns=case.deadline_ns,
            edges=edges,
            lower=lower,
            budget=budget,
            search_seed=seed,
            program=program,
            **row,
            **validated[program],
        )


def device_job(job):
    device, data, label, resume = job
    cal = platform(device)
    path = OUT / ("state_" + label) / (device + ".csv")
    records = []
    if resume and path.exists():
        with path.open(encoding="utf8", newline="") as stream:
            records = list(csv.DictReader(stream))
    done = {(r["family"], int(r["number"])) for r in records}
    if len(records) != len(ARMS) * len(done):
        raise ValueError("incomplete checkpoint")
    for case in data.itertuples():
        if (case.family, case.number) in done:
            continue
        seed = (710000000 if label == "smoke" else 720000000) + 1000 * case.Index
        batch = list(benchmark(cal, case, seed, label == "smoke"))
        records.extend(batch)
        write_csv(path, records)
        best = next(r for r in batch if r["arm"] == "both")
        print(
            device,
            case.family,
            case.number,
            best["lower"],
            best["cx"],
            best["ns"],
            case.deadline_ns,
            round(100 * (best["thermal"] - case.extended_thermal), 2),
            flush=True,
        )
    return records


def run(label, resume):
    if label == "full" and not (OUT / "state_smoke" / "programs.csv").exists():
        raise ValueError("run the smoke panel first")
    src = "graph_study_smoke" if label == "smoke" else "graph_study"
    cases = pd.read_csv(OUT / src / "paired.csv")
    keys = ["device", "family", "number", "panel"]
    physical = pd.concat(
        [pd.read_csv(OUT / ("graph_" + p) / "decisions.csv").assign(panel=p) for p in cases.panel.unique()]
    )
    cases = cases.merge(physical[keys + ["physical"]], on=keys, validate="one_to_one")
    if label == "smoke":
        cases = cases[cases.device.isin(["Aachen", "Kyiv", "Berlin"])]
    jobs = [(name, rows, label, resume) for name, rows in cases.groupby("device")]
    workers = min(8, len(jobs), max(1, (os.cpu_count() or 1) // 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    actual = {(r["device"], r["family"], int(r["number"]), r["arm"]) for r in rows}
    expected = {(c.device, c.family, c.number, arm) for c in cases.itertuples() for arm in ARMS}
    if expected != actual or len(actual) != len(rows):
        raise ValueError("incomplete paired experiment")
    write_csv(OUT / ("state_" + label) / "programs.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.label, args.resume)
