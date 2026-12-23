"""Compile for every attainable deadline and freeze choices for a later calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_baselines import baselines
from dynamic_circuits.bus_calibration import OUT, load
from dynamic_circuits.bus_channel import average_fidelity, verify
from dynamic_circuits.bus_frontier import FidelityOptimizer
from dynamic_circuits.bus_history import historic
from dynamic_circuits.bus_liao import protocol, protocols
from dynamic_circuits.bus_schedule import Library, lower
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_sensitivity import with_current_times


def curve(bus, deadline, candidates, balanced, suffix_pruning=False, factorized=False):
    # Restrict shortcuts to earlier deadlines. Each retained point is a
    # physical circuit that attains the recorded fidelity at its own time.
    points = []
    if balanced:
        candidates.balanced(deadline, profile=points, suffix_pruning=suffix_pruning,
                            factorized=factorized)
    else:
        candidates.solve(deadline, profile=points, suffix_pruning=suffix_pruning,
                         factorized=factorized)
    top = -1.
    for ns, score, spans, first in sorted(points, key=lambda p:(p[0],-p[1])):
        if score > top + 1e-12:
            trace = lower(candidates.lib, spans, FEEDBACK, first, align=True)
            if trace.ready != ns or abs(average_fidelity(bus, trace) - score) > 1e-9:
                raise ValueError('invalid Pareto point')
            yield ('balanced' if balanced else 'frontier'), trace
            top = score


def envelope(entries):
    best = -1.
    for item in sorted(entries, key=lambda r:(r['ready_ns'], -r['planning'])):
        if item['planning'] > best + 1e-12:
            yield item
            best = item['planning']


def optimize(case, current, prior, date, horizon=None, *, suffix_pruning=False, factorized=False):
    bus = with_current_times(prior, current) if prior else current
    lib = Library(bus)
    fixed = baselines(lib, FEEDBACK)
    maximum = horizon
    if maximum is None:
        maximum = max(fixed['fast_bridge'].ready, fixed['bell'].ready, protocol(lib, (0, lib.n)).ready)
    solver = FidelityOptimizer(lib, maximum, FEEDBACK)
    pool = list(fixed.items()) + [(name, t) for name, _, _, t in protocols(lib)]
    pool.extend(curve(bus, maximum, solver, True, suffix_pruning, factorized))
    pool.extend(curve(bus, maximum, solver, False, suffix_pruning, factorized))
    rows = []
    for source, trace in pool:
        if trace.ready > maximum:
            continue
        verify(current, trace)
        plan = average_fidelity(bus, trace)
        rows.append(dict(case=case, device=bus.device, distance=lib.n, calibration=date,
                         end_ns=maximum, bridge_ns=fixed['fast_bridge'].ready, source=source,
                         ready_ns=trace.ready, planning=plan,
                         actual=average_fidelity(current, trace) if prior else plan,
                         measures=len(trace.cuts), cuts=trace.cuts, pivots=trace.pivots))
    result = []
    for policy, excluded in [('published', ('balanced', 'frontier')), ('balanced', ('frontier',)),
                             ('combined', ())]:
        group = [x for x in rows if x['source'] not in excluded]
        result.extend(dict(r, policy=policy) for r in envelope(group))
    return result


def process(args):
    data, pruned, factorized = args
    return optimize(*data, suffix_pruning=pruned, factorized=factorized)


def run(label, pruned=False, factorized=False):
    if factorized:
        filename = 'factorized_pruned_profiles.csv' if pruned else 'factorized_profiles.csv'
    else:
        filename = 'pruned_profiles.csv' if pruned else 'profiles.csv'
    smoke = label == 'smoke'
    jobs = [(i, b, None, 'current') for i,b in enumerate(load(label))]
    jobs.extend((i, b, old, date) for i,b,old,date in historic(label) if old)
    workers = 1 if smoke else min(5, max(1, (os.cpu_count() or 1)//4))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        arguments = ((job, pruned, factorized) for job in jobs)
        for i, batch in enumerate(pool.map(process, arguments)):
            rows.extend(batch)
            if (i+1) % 48 == 0 or i+1 == len(jobs):
                write_csv(OUT / label / filename, rows)
                print(i+1, len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke','full'])
    parser.add_argument('--pruned', action='store_true')
    parser.add_argument('--factorized', action='store_true')
    args = parser.parse_args()
    run(args.label,args.pruned,args.factorized)
