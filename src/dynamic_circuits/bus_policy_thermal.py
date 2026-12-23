"""Evaluate frozen channel designs with non-unital amplitude damping in every wait."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_baselines import baselines
from dynamic_circuits.bus_calibration import OUT, load
from dynamic_circuits.bus_channel import average_fidelity, verify
from dynamic_circuits.bus_liao import protocols
from dynamic_circuits.bus_retime import Event
from dynamic_circuits.bus_schedule import Library, lower
from dynamic_circuits.bus_thermal import CX, H, program, propagate
from dynamic_circuits.run_bus import FEEDBACK, write_csv


class Channel:
    def __init__(self, bus):
        self.site = bus.sites.__getitem__
        self.cx = bus.cx


def adjoint_program(bus, trace):
    n = bus.length
    events = [Event('start', (), 0)]
    starts, gaps = [0], []
    last = {0: 0, n: 0}
    for op in trace.ops:
        for q in op.wires:
            if q in last and op.name != 'R':
                gaps.append((last[q], len(events), q))
            last[q] = len(events)
        starts.append(op.start)
        events.append(Event(op.name, op.wires, op.end-op.start, tuple((0, q) for q in op.controls), 0))
    for q in (0, n):
        gaps.append((last[q], len(events), q))
    events.append(Event('finish', (0, n), 0))
    starts.append(trace.ready)
    ideal = stim.Circuit()
    ideal.append('CX', [0, n])
    ops, factors, _, _, read = program(Channel(bus), ideal, events, np.array(starts), gaps, False)
    # Bell reference preparation and its inverse, in adjoint traversal order.
    bookend = np.array([(H,n+1,0), (H,n+2,0), (CX,n+1,0), (CX,n+2,n)])
    noiseless = np.ones((4, 2))
    return (np.vstack((bookend, ops, bookend[::-1])), np.vstack((noiseless, factors, noiseless)),
            np.array([0,n,n+1,n+2]), n+3, read)


def simulate(bus, trace, seed, runs):
    args = adjoint_program(bus, trace)
    masks = np.arange(16)
    check = (1 + 4 * propagate(*args, masks, False, seed).mean()) / 5
    if abs(check - average_fidelity(bus, trace)) > 1e-10:
        raise ValueError('independent channel mismatch')
    draws = propagate(*args, np.tile(masks, runs), True, seed).reshape(-1, 16)
    outcomes = (1 + 4 * draws.mean(axis=1)) / 5
    return dict(twirled=check, thermal=outcomes.mean(), se=outcomes.std(ddof=1)/np.sqrt(runs),
                seed=seed, repeats=runs)


def recover(lib, series, row):
    source = row['source']
    cuts = ast.literal_eval(row['cuts'])
    pivots = ast.literal_eval(row['pivots'])
    if source in ('balanced', 'frontier'):
        breaks = (0, *cuts, lib.n)
        spans = tuple(lib.span(a,b,k) for a,b,k in zip(breaks[:-1], breaks[1:], pivots, strict=True))
        traces = [lower(lib, spans, FEEDBACK, first, align=True) for first in (0,1)]
    else:
        traces = [t for name,t in series if name == source and t.cuts == cuts and t.pivots == pivots]
    for trace in traces:
        if trace.ready == int(row['ready_ns']) and abs(average_fidelity(lib.bus, trace)-float(row['actual'])) < 1e-10:
            verify(lib.bus, trace)
            return trace
    raise ValueError('could not reproduce a frozen schedule')


def process(args):
    case, bus, entries, runs, seed_base = args
    lib = Library(bus)
    series = list(baselines(lib, FEEDBACK).items()) + [(name,t) for name,_,_,t in protocols(lib)]
    simulated = {}
    rows = []
    for key in ('bridge_ns','end_ns'):
        eligible = {}
        for r in entries:
            if int(r['ready_ns']) <= int(r[key]):
                eligible[r['calibration'], r['policy']] = r
        for (date,policy), row in eligible.items():
            trace = recover(lib, series, row)
            if trace not in simulated:
                simulated[trace] = simulate(bus, trace, seed_base + case * 100 + len(simulated), runs)
            rows.append(dict(case=case, device=bus.device, distance=bus.length, calibration=date,
                             horizon=key, policy=policy, source=row['source'], ready_ns=trace.ready,
                             **simulated[trace]))
    return rows


def run(label, new_devices=False):
    smoke = label == 'smoke'
    by_case = {}
    prefix = 'new_' if new_devices else ''
    with (OUT / label / (prefix+'profiles.csv')).open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            by_case.setdefault(int(row['case']), []).append(row)
    seed_base = 935000 if new_devices else 331000
    jobs = [(i,b,by_case[i],256 if smoke else 4096,seed_base)
            for i,b in enumerate(load(prefix+label))]
    workers = 1 if smoke else min(4, max(1, (os.cpu_count() or 1)//4))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(process, jobs)):
            rows.extend(batch)
            if (i+1) % 48 == 0 or i+1 == len(jobs):
                print(i+1, len(rows), flush=True)
    write_csv(OUT / label / (prefix+'policy_thermal.csv'), rows)
    print(len({r['seed'] for r in rows}), max(r['se'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke','full'])
    parser.add_argument('--new-devices',action='store_true')
    args = parser.parse_args()
    run(args.label,args.new_devices)
