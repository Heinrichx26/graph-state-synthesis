"""Same-path, same-deadline remote CNOT benchmark."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_baselines import baselines
from dynamic_circuits.bus_calibration import DATA, DEVICES, OUT, load, sample
from dynamic_circuits.bus_channel import average_fidelity, verify
from dynamic_circuits.bus_optimizer import Optimizer
from dynamic_circuits.bus_schedule import Library, lower
from dynamic_circuits.bus_solver import TransferOptimizer


FEEDBACK = 700  # ns, arXiv:2308.13065, Appendix D.1. A scenario for other devices.


def experiment(bus, case_id, mode, feedback=FEEDBACK, *, detailed=True):
    lib = Library(bus)
    base = baselines(lib, feedback)
    recycle = mode == 'recycle'
    coherent = base['fast_bridge'].ready
    bell = base['bell'].ready
    deadline = (coherent + bell) // 2 if mode == 'midpoint' else coherent
    t0 = perf_counter()
    solver = TransferOptimizer(lib)
    solution = solver.solve(deadline, feedback, recycle=recycle)
    run_ms = 1000 * (perf_counter() - t0)
    if solution is None:
        raise ValueError('missing feasible endpoint design')
    winner = solution.trace(lib, feedback)
    timings = {'transfer': run_ms}
    traces = dict(base, transfer=winner)
    scores = {'transfer': solution.value}
    if detailed:
        for name, method, kwargs in [
            ('grid', solver.equal_spacing, {}),
            ('center', solver.solve, {'center': True}),
            ('coherent_opt', solver.solve, {'fixed': ()}),
            ('measured_opt', solver.solve, {'fixed': tuple(range(1, lib.n))}),
        ]:
            start = perf_counter()
            sol = method(deadline, feedback, recycle=recycle, **kwargs)
            timings[name] = (perf_counter() - start) * 1000
            if sol:
                if solution.value > sol.value + 1e-9:
                    raise ValueError('violated restricted-family bound')
                scores[name] = sol.value
                traces[name] = sol.trace(lib, feedback)
            else:
                traces[name] = None
        t0 = perf_counter()
        gates = Optimizer(lib, recycle)
        for name, f in [('gate_risk', gates.solve), ('greedy', gates.backward_greedy)]:
            plan = f(deadline, feedback)
            timings[name] = 1000 * (perf_counter() - t0)
            traces[name] = lower(lib, plan, feedback, align=True) if plan else None
            t0 = perf_counter()
    rows = []
    checked = {}
    for name, trace in traces.items():
        if trace is not None and trace not in checked:
            verify(bus, trace)
            checked[trace] = average_fidelity(bus, trace)
        elapsed = (trace.released if recycle else trace.ready) if trace else None
        feasible = elapsed is not None and elapsed <= deadline
        if name not in base and trace is not None and not feasible:
            raise ValueError('optimizer exceeded deadline')
        row = dict(case=case_id, device=bus.device, distance=lib.n, mode=mode,
                   feedback_ns=feedback, deadline_ns=deadline, method=name, feasible=feasible,
                   ready_ns=trace.ready if trace else None, released_ns=trace.released if trace else None,
                   cx=trace.count('CX') if trace else None, measurements=len(trace.cuts) if trace else None,
                   avg_fidelity=checked.get(trace), cost=scores.get(name), compile_ms=timings.get(name),
                   bound=solution.bound if name == 'transfer' else None,
                   nodes=solution.nodes if name == 'transfer' else None,
                   cuts=list(trace.cuts) if trace else None, pivots=list(trace.pivots) if trace else None)
        rows.append(row)
    return rows, traces


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def run(label, regenerate=False):
    if label == 'smoke':
        buses = sample(['Sherbrooke', 'Torino'], [3, 6, 16], 1, 527, label)
    elif label == 'full' and (regenerate or not (DATA / 'full.json').exists()):
        buses = sample(DEVICES, [4, 8, 12, 16, 20, 24], 8, 39821, label)
    else:
        buses = load(label)
    rows, examples = [], []
    for i, bus in enumerate(buses):
        for mode in ('midpoint', 'coherent', 'recycle'):
            batch, traces = experiment(bus, i, mode)
            rows.extend(batch)
            if label == 'smoke' or (mode == 'midpoint' and i % 8 == 0):
                examples.append(dict(case=i, mode=mode, physical=bus.physical,
                                     transfer=asdict(traces['transfer'])))
        if (i + 1) % 48 == 0:
            print(i + 1, bus.device, flush=True)
    write_csv(OUT / label / 'metrics.csv', rows)
    (OUT / label / 'traces.json').write_text(json.dumps(examples, indent=1), encoding='utf8')
    print(label, len(buses), len(rows), Counter(r['method'] for r in rows if r['feasible']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'pilot', 'full'])
    parser.add_argument('--regenerate', action='store_true')
    args = parser.parse_args()
    run(args.label, args.regenerate)
