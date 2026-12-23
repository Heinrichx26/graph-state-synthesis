"""Timing and readout sweeps, plus out-of-time decisions on the same physical sites."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_baselines import bell_chain
from dynamic_circuits.bus_calibration import OUT, load
from dynamic_circuits.bus_channel import average_fidelity, verify
from dynamic_circuits.bus_history import historic
from dynamic_circuits.bus_schedule import Library, lower
from dynamic_circuits.bus_solver import TransferOptimizer
from dynamic_circuits.run_bus import FEEDBACK, write_csv


def direct(lib):
    span = min((lib.span(0, lib.n, k) for k in range(lib.n)), key=lambda s: s.duration)
    return lower(lib, [span], 0)


def predict(planning, actual, feedback):
    lib, current = Library(planning), Library(actual)
    fast = direct(current)
    deadline = fast.ready
    bell = bell_chain(current, feedback)
    plans = dict(fast_bridge=fast)
    if bell.ready <= deadline:
        plans['bell'] = bell
    solver = TransferOptimizer(lib)
    for name, solve in [('transfer', solver.solve), ('grid', solver.equal_spacing)]:
        sol = solve(deadline, feedback)
        if sol is None:
            raise ValueError('missing feasible design')
        spans = [current.span(s.left, s.right, s.pivot) for s in sol.spans]
        plans[name] = lower(current, spans, feedback, sol.first, align=True)
    evaluated = {}
    for trace in set(plans.values()):
        if trace.ready > deadline:
            raise ValueError('timing mismatch')
        verify(actual, trace)
        evaluated[trace] = average_fidelity(actual, trace)
    scores = {name: evaluated[t] for name, t in plans.items()}
    scores.setdefault("bell", None)
    return dict(**scores, deadline_ns=deadline, ready_ns=plans['transfer'].ready,
                fixed=max(scores['fast_bridge'], scores['bell'] or 0.),
                partial=0 < len(plans['transfer'].cuts) < lib.n - 1,
                measured=len(plans['transfer'].cuts), cuts=plans['transfer'].cuts)


def rescale(bus, read, gate, idle):
    def change(g, multiple):
        return replace(g, error=g.error * multiple)
    sites = tuple(replace(s, measure=change(s.measure, read), x=change(s.x, gate), h=change(s.h, gate),
                          t1_ns=s.t1_ns / idle, t2_ns=s.t2_ns / idle) for s in bus.sites)
    return replace(bus, sites=sites, forward=tuple(change(g, gate) for g in bus.forward),
                   backward=tuple(change(g, gate) for g in bus.backward))


def sweep(label):
    rows = []
    for index, bus in enumerate(load(label)):
        if label == 'full' and index % 8 >= 2:
            continue
        scenarios = [(delay, 1., 1., 1.) for delay in (0, 200, FEEDBACK, 1500, 3000)]
        for ratio in (.5, 1.5):
            scenarios.extend([(FEEDBACK, ratio, 1., 1.), (FEEDBACK, 1., ratio, 1.),
                              (FEEDBACK, 1., 1., ratio)])
        for feedback, read, gate, idle in scenarios:
            changed = rescale(bus, read, gate, idle)
            result = predict(changed, changed, feedback)
            rows.append(dict(case=index, device=bus.device, distance=bus.length,
                             feedback_ns=feedback, read_scale=read, gate_scale=gate,
                             idle_scale=idle, **result))
        if (index + 7) % 48 == 0:
            print(bus.device, len(rows), flush=True)
    write_csv(OUT / label / 'sensitivity.csv', rows)
    print(len(rows), sum(r['partial'] for r in rows))


def with_current_times(old, current):
    def timed(g, t):
        return replace(g, ns=t.ns)
    sites = tuple(replace(s, h=timed(s.h, t.h), x=timed(s.x, t.x),
                          measure=timed(s.measure, t.measure), reset_ns=t.reset_ns)
                  for s, t in zip(old.sites, current.sites, strict=True))
    return replace(old, sites=sites,
                   forward=tuple(map(timed, old.forward, current.forward)),
                   backward=tuple(map(timed, old.backward, current.backward)))


def drift(label):
    rows = []
    for i, actual, old, date in historic(label):
        row = dict(case=i, device=actual.device, distance=actual.length, snapshot=date,
                   available=old is not None)
        if old:
            result = predict(with_current_times(old, actual), actual, FEEDBACK)
            row.update(result)
            row['fresh'] = predict(actual, actual, FEEDBACK)['transfer']
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(OUT / label / 'drift.csv', [{k:r.get(k) for k in keys} for r in rows])
    print(len(rows), sum(r['available'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    parser.add_argument('part', choices=['sweep', 'drift'])
    args = parser.parse_args()
    (sweep if args.part == 'sweep' else drift)(args.label)
