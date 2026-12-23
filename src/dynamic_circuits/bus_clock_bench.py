"""Common input routes, equal full-score counts and independent thermal validation."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford

from dynamic_circuits.bus_auxiliary import encode
from dynamic_circuits.bus_auxiliary_bench import DEVICES, METHODS, record, verify
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_contact_assignment import Route
from dynamic_circuits.bus_contact_clock import model
from dynamic_circuits.bus_cut_bench import (Compiler, PANELS, SMOKE_DEVICES, direct_routes,
                                            expanded_routes, platform_for, source_for)
from dynamic_circuits.bus_parity import split
from dynamic_circuits.bus_routing import LINE, WIDTH
from dynamic_circuits.bus_timed_search import TimedSearch
from dynamic_circuits.run_bus import write_csv


NEW = ('Berlin', 'Miami', 'Brisbane', 'Torino', 'Fez', 'Marrakesh')
EXTRA = [('graph4', 921), ('graph6', 922), ('graph8', 923), ('periodic', 924),
         ('wheel', 925), ('star', 926), ('bipartite', 927)]
CONFIRM = [('graph4', 1001), ('graph6', 1002), ('graph8', 1003), ('graph10', 1004),
           ('kneser', 1005), ('tripartite', 1006)]
CASES = {**PANELS, 'external_smoke': [('graph8', 920), ('star', 919)], 'external': EXTRA,
         'confirm_smoke': [('graph10', 999), ('kneser', 998)], 'confirm': CONFIRM}
PLATFORMS = {'smoke': SMOKE_DEVICES, 'full': DEVICES, 'transfer': DEVICES,
             'external_smoke': ('Berlin', 'Torino'), 'external': NEW,
             'confirm_smoke': ('Miami', 'Kyiv'),
             'confirm': ('Chicago', 'Kyiv', 'Boston', 'Phoenix', 'Brisbane', 'Miami', 'Torino')}
ARMS = ('beam_move', 'static', 'static_move', 'timed', 'timed_move')


def prior_inputs(panel, device):
    if panel.startswith(('external', 'confirm')):
        return {}
    with (OUT / ('cut_assignment_' + panel) / (device + '.csv')).open(encoding='utf8') as stream:
        rows = [row for row in csv.DictReader(stream) if row['arm'] in METHODS]
    return {(family, number): {row['arm']: row for row in rows
                               if row['family'] == family and int(row['number']) == number}
            for family, number in CASES[panel]}


def upstream(compiler, prices, number, prior):
    if not prior:
        return direct_routes(compiler.cal, prices, compiler, number)
    inputs = {}
    for name in METHODS:
        row = prior[name]
        route = Route(ast.literal_eval(row['initial']), ast.literal_eval(row['actions']))
        entry = compiler.compile(route)
        if entry.ns != int(row['ns']) or abs(entry.fidelity - float(row['twirled'])) > 1e-10:
            raise ValueError('changed upstream circuit')
        inputs[name] = route
    return inputs


def shortlist(engine, routes, direct):
    # Deduplicate physically identical action words even for graph automorphisms.
    used = {r.actions for r in direct.values()}
    ranked = []
    for route in routes:
        if route.actions not in used:
            used.add(route.actions)
            ranked.append((engine.rank(route), route))
    return sorted(ranked, key=lambda item: item[0])


def pools(compiler, direct, engine, prices, links, number, smoke):
    beam, restarts, steps = (48, 16, 3000) if smoke else (128, 32, 6000)
    start = perf_counter()
    expanded, _ = expanded_routes(compiler, direct, prices, links, beam, 6)
    ranked = shortlist(engine, engine.refine(expanded), direct)
    yield 'beam_move', ranked, perf_counter() - start
    for name in ('static', 'timed'):
        start = perf_counter()
        routes = engine.generate(list(direct.values()), restarts, steps, number * 1000, timed=name == 'timed')
        elapsed = perf_counter() - start
        for move in (False, True):
            start = perf_counter()
            ranked = shortlist(engine, engine.refine(routes) if move else routes, direct)
            yield name + ('_move' if move else ''), ranked, elapsed + perf_counter() - start


def benchmark(cal, net, prices, links, clock, source, number, seed, smoke, prior):
    block = split(source)
    initial = QuantumCircuit(WIDTH)
    initial.h(range(WIDTH))
    if Clifford(block.before) != Clifford(initial) or Clifford(block.after) != Clifford(QuantumCircuit(WIDTH)):
        raise ValueError('expected graph-state preparation')
    compiler = Compiler(cal, net, source)
    start = perf_counter()
    direct = upstream(compiler, prices, number, prior)
    deadline = compiler.compile(direct['native']).ns
    base = compiler.best(direct.values(), deadline)
    shared_s = perf_counter() - start
    engine = TimedSearch(net, block.edges, clock, links.risks, deadline)
    groups = list(pools(compiler, direct, engine, prices, links, number, smoke))
    budget = min(6 if smoke else 12, min(len(ranked) for _, ranked, _ in groups))
    if budget < 1:
        raise ValueError('empty comparison')
    results = {}
    for name, ranked, seconds in groups:
        start = perf_counter()
        # Each arm pays for its own full compilation, including any overlapping trials.
        evaluator = Compiler(cal, net, source)
        batch = ranked[:budget]
        trials = [(int(key[2]), evaluator.compile(r)) for key, r in batch]
        route = evaluator.best([r for _, r in batch], deadline)
        if route is None or evaluator.compile(route).key() <= compiler.compile(base).key():
            route = base
        elapsed = perf_counter() - start
        details = dict(pool=len(ranked), trials=budget, generate_s=seconds, compile_s=elapsed,
                       feasible=sum(entry.ns <= deadline for _, entry in trials),
                       predicted_ns=tuple(pred for pred, _ in trials), actual_ns=tuple(e.ns for _, e in trials),
                       scores=tuple(float(e.fidelity) for _, e in trials),
                       losses=tuple(float(key[1]) for key, _ in batch))
        results[name] = route, details
    # The selection at every arm is immutable before the first validation draw.
    verified = {}
    repeats = 2 if smoke else 6
    for j, (name, (route, details)) in enumerate(results.items()):
        entry = compiler.compile(route)
        if entry.ns > deadline:
            raise ValueError('missed native deadline')
        if route.actions not in verified:
            placed = compiler.blocks[route.initial][0]
            verified[route.actions] = verify(cal, placed, entry, seed + 100 * j, repeats)
        yield dict(arm=name, deadline_ns=deadline, shared_s=shared_s, base_twirled=compiler.compile(base).fidelity,
                   base_ns=compiler.compile(base).ns, retained=route == base, repeats=repeats, initial=route.initial,
                   **details, **record(entry), **verified[route.actions])


def device_job(job):
    name, panel, resume = job
    path = OUT / ('clock_' + panel) / (name + '.csv')
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(r['family'], int(r['number'])) for r in rows}
    if len(rows) != len(done) * len(ARMS):
        raise ValueError('incomplete checkpoint')
    if done == set(CASES[panel]):
        return rows
    prior = prior_inputs(panel, name)
    start = perf_counter()
    cal, net, prices = platform_for(name)
    links = encode(net, cal)
    clock = model(cal, net, links)
    setup = perf_counter() - start
    for k, (family, number) in enumerate(CASES[panel]):
        if (family, number) in done:
            continue
        start = perf_counter()
        seed = 3500000000 + 10000000 * list(CASES).index(panel) + 100000 * PLATFORMS[panel].index(name) + 1000*k
        batch = list(benchmark(cal, net, prices, links, clock, source_for(family, number), number, seed,
                               panel.endswith('smoke'), prior.get((family, number))))
        rows.extend(dict(device=name, physical=getattr(cal, 'chain', LINE), family=family, number=number,
                         setup_s=setup, **row) for row in batch)
        write_csv(path, rows)
        print(name, family, number, batch[0]['trials'], [round(100*r['thermal'], 3) for r in batch],
              round(perf_counter() - start, 2), flush=True)
    return rows


def run(panel, resume):
    cache = Path(os.environ.get('TEMP', '')) / 'tc_mqt23'
    if cache.is_dir():
        sys.path.insert(0, str(cache))
    for family, number in CASES[panel]:
        source_for(family, number)
    jobs = [(device, panel, resume) for device in PLATFORMS[panel]]
    workers = min(len(jobs), 8, max(1, (os.cpu_count() or 1) // 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    expected = {(d, f, n, a) for d in PLATFORMS[panel] for f, n in CASES[panel] for a in ARMS}
    observed = {(r['device'], r['family'], int(r['number']), r['arm']) for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError('incomplete or duplicated programs')
    write_csv(OUT / ('clock_' + panel) / 'programs.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panel', choices=CASES)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.panel, args.resume)
