"""Route MQT Bench circuits, then allocate implementations under the same circuit deadline."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

from ortools.sat.python import cp_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_baselines import baselines
from dynamic_circuits.bus_channel import average_fidelity, verify
from dynamic_circuits.bus_routing import (ALGORITHMS, LINE, auxiliary_paths, operations,
                                          select, verify_permutation, workload)
from dynamic_circuits.bus_schedule import Library
from dynamic_circuits.bus_solver import TransferOptimizer
from dynamic_circuits.run_bus import FEEDBACK, write_csv


@dataclass(frozen=True)
class Choice:
    duration: int
    fidelity: float
    cx: int
    measures: int
    cuts: tuple
    pivots: tuple
    trace: object


def menu(cal, path):
    bus = cal.bus(path)
    lib = Library(bus)
    base = baselines(lib, FEEDBACK)
    solver = TransferOptimizer(lib)
    lo = base['bell'].released
    hi = base['fast_bridge'].released
    policies = {k: set() for k in ('bell', 'fixed', 'grid', 'transfer')}
    cache = {}

    def add(key, t):
        if t not in cache:
            verify(bus, t)
            cache[t] = Choice(t.released, average_fidelity(bus, t), t.count('CX'),
                              len(t.cuts), t.cuts, t.pivots, t)
        policies[key].add(cache[t])

    add('bell', base['bell'])
    for t in base.values():
        add('fixed', t)
    for i in range(5):
        limit = round(lo + (hi - lo) * i / 4)
        for name, solve in [('transfer', solver.solve), ('grid', solver.equal_spacing)]:
            sol = solve(limit, FEEDBACK, recycle=True)
            if sol:
                add(name, sol.trace(lib, FEEDBACK))
    for name in ('grid', 'transfer'):
        policies[name].update(policies['fixed'])
    return {name: sorted(items, key=lambda c: (c.duration, -c.fidelity, c.cuts, c.pivots, str(c.trace.ops)))
            for name, items in policies.items()}


def tasks(cal, circuit, paths, catalog, *, build_menu=menu):
    result = []
    for name, wires in operations(circuit):
        pair = tuple(LINE[q] for q in wires)
        if name == 'cx' and abs(pair[1] - pair[0]) > 1:
            path = paths[tuple(sorted(wires))]
            if path[0] != pair[0]:
                path = tuple(reversed(path))
            if path not in catalog:
                catalog[path] = build_menu(cal, path)
            result.append((path, catalog[path]))
        else:
            if name == 'cx':
                duration = cal.cx(*pair).ns
            elif name == 'sx':
                duration = cal.site(pair[0]).h.ns
            elif name == 'x':
                duration = cal.site(pair[0]).x.ns
            elif name == 'rz':
                duration = 0
            else:
                duration = round(1e9 * cal.target[name][pair].duration)
            result.append((pair, duration))
    return result


def replay(jobs, choices):
    free = {}
    selected = []
    native = 0
    for wires, options in jobs:
        duration = options
        if isinstance(options, dict):
            choice = choices[len(selected)]
            selected.append(choice)
            duration = choice.duration
        elif len(wires) == 2:
            native += 1
        end = max(free.get(q, 0) for q in wires) + duration
        for q in wires:
            free[q] = end
    return dict(duration_ns=max(free.values()), remote=len(selected),
                cx=native + sum(c.cx for c in selected), measures=sum(c.measures for c in selected),
                remote_infidelity_sum=sum(1 - c.fidelity for c in selected),
                partial=sum(c.measures > 0 and c.cx > len(c.pivots) for c in selected))


def assign(jobs, policy, deadline, *, return_choices=False, cal=None):
    # Auxiliary paths in a routing subset are disjoint. Each invocation
    # reserves the entire path through reset. Keep the order on each wire.
    model = cp_model.CpModel()
    free, variables, terms = {}, [], []
    for i, (wires, options) in enumerate(jobs):
        end = model.new_int_var(0, deadline, f'e{i}')
        duration = options
        if isinstance(options, dict):
            choices = options[policy]
            flags = [model.new_bool_var(f'm{i}_{j}') for j in range(len(choices))]
            model.add_exactly_one(flags)
            duration = sum(c.duration * f for f, c in zip(flags, choices))
            terms.extend(round((1 - c.fidelity) * 1e9) * f for f, c in zip(flags, choices))
            variables.append((flags, choices))
        for previous in {free.get(q, 0) for q in wires}:
            model.add(end >= previous + duration)
        for q in wires:
            free[q] = end
    if cal is not None:
        # Charge idle dephasing on data wires outside each remote channel.
        horizon = model.new_int_var(0, deadline, 'horizon')
        model.add_max_equality(horizon, list(free.values()))
        rates = {q: round(1e9 * (.5 / min(cal.site(q).t2_ns, 2 * cal.site(q).t1_ns)
                                + .25 / cal.site(q).t1_ns)) for q in LINE}
        terms.append(sum(rates.values()) * horizon)
        index = 0
        for wires, options in jobs:
            if isinstance(options, dict):
                flags, choices = variables[index]
                index += 1
                weight = rates[wires[0]] + rates[wires[-1]]
                terms.extend(-weight * c.trace.ready * f for f, c in zip(flags, choices))
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 73
    status = solver.solve(model)
    if status != cp_model.OPTIMAL:
        raise RuntimeError(solver.status_name(status))
    selected = [next(c for f, c in zip(flags, choices) if solver.value(f)) for flags, choices in variables]
    r = replay(jobs, selected)
    if r['duration_ns'] > deadline:
        raise ValueError('resource replay failed')
    return selected if return_choices else r


def run(label):
    smoke = label == 'smoke'
    rows = []
    for name in (['Sherbrooke'] if smoke else ['Sherbrooke', 'Kyiv', 'Quebec']):
        cal = Calibration(name)
        paths = auxiliary_paths(cal.graph)
        catalog = {}
        for algorithm in (['dj'] if smoke else ALGORITHMS):
            qc = workload(algorithm)
            routes, searched = select(qc, paths, 2 if smoke else 8)
            line_jobs = tasks(cal, routes['line'][5], paths, catalog)
            line_time = replay(line_jobs, [])['duration_ns']
            checked = {}
            for router, (depth, cost, seed, edges, repeats, routed, perm) in routes.items():
                if (seed, edges) not in checked:
                    overlap = verify_permutation(qc, routed, perm)
                    jobs = tasks(cal, routed, paths, catalog)
                    bell = [opts['bell'][0] for _, opts in jobs if isinstance(opts, dict)]
                    original = replay(jobs, bell)
                    metrics = {}
                    for budget, deadline in [('bell', original['duration_ns']), ('line', line_time)]:
                        if original['duration_ns'] > deadline:
                            continue
                        metrics[budget, 'bell'] = original
                        for policy in ('fixed', 'grid', 'transfer'):
                            metrics[budget, policy] = assign(jobs, policy, deadline) if bell else original
                    checked[seed, edges] = overlap, metrics
                overlap, metrics = checked[seed, edges]
                for (budget, policy), result in metrics.items():
                    rows.append(dict(device=name, algorithm=algorithm, router=router, budget=budget,
                                     line_ns=line_time, policy=policy, trials=searched, chosen_seed=seed,
                                     edges=str(edges), max_uses=repeats, ref_depth=depth, ref_cost=cost,
                                     overlap=overlap, **result))
            print(name, algorithm, searched, flush=True)
    write_csv(OUT / label / 'applications.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
