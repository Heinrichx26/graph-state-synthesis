"""Compare fixed and free layout refinements from one common compiled incumbent."""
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

from dynamic_circuits.bus_auxiliary import encode
from dynamic_circuits.bus_auxiliary_bench import record, verify
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_clock_bench import CASES, PLATFORMS
from dynamic_circuits.bus_contact_assignment import Route
from dynamic_circuits.bus_contact_clock import model
from dynamic_circuits.bus_cut_bench import Compiler, platform_for, source_for
from dynamic_circuits.bus_orientation import orient
from dynamic_circuits.bus_parity import split
from dynamic_circuits.bus_timed_search import TimedSearch
from dynamic_circuits.run_bus import write_csv


SOURCES = ('beam_move', 'static_move', 'timed_move')
ARMS = ('orientation', 'fixed', 'free')


def candidates(engine, start, cal, net, number, steps, restarts, movable):
    trials = []
    has_link = any(k == 'link' for k, _, _ in start.actions)
    for i in range(restarts):
        source = start.reverse() if movable and i % 2 else start
        prices = engine.engines[int(has_link or i >= restarts // 2)]
        route = engine.timed(source, prices, steps, 99000 + number + i, movable)
        trials.append(route)
        if movable:
            trials.append(route.reverse())
    unique = {}
    for route in sorted(engine.refine(trials), key=engine.rank):
        directed, _ = orient(route, cal, net.reverse)
        unique.setdefault(directed.actions, directed)
    return list(unique.values())


def benchmark(cal, net, clock, links, source, number, seed, rows, smoke):
    # Only the layout, macro sequence and deterministic compilation scores
    # are visible here. Direct synthesis remains a separate deployment option.
    incumbent = max(rows, key=lambda x: (float(x['twirled']), -int(x['ns'])))
    deadline = int(incumbent['deadline_ns'])
    route = Route(ast.literal_eval(incumbent['initial']), ast.literal_eval(incumbent['actions']))
    compiler = Compiler(cal, net, source)
    original = compiler.compile(route)
    if original.ns != int(incumbent['ns']) or abs(original.fidelity - float(incumbent['twirled'])) > 1e-10:
        raise ValueError('common input drift')
    start = perf_counter()
    oriented = [orient(route, cal, net.reverse, minimize_time=flag)[0] for flag in (False, True)]
    base = compiler.best([route] + oriented, deadline)
    shared_s = perf_counter() - start
    engine = TimedSearch(net, split(source).edges, clock, links.risks, deadline)
    steps, restarts, limit = (1800, 6, 3) if smoke else (4500, 12, 6)
    groups = {}
    for name in ('fixed', 'free'):
        start = perf_counter()
        pool = candidates(engine, route, cal, net, number, steps, restarts, name == 'free')
        if name == 'fixed' and any(r.initial != route.initial for r in pool):
            raise ValueError('fixed placement changed')
        groups[name] = pool, perf_counter() - start
    # Same cap. Repeated outputs are cached instead of charging artificial
    # work to an arm that has converged to one physical program.
    decisions = {'orientation': (base, oriented, shared_s)}
    for name, (pool, elapsed) in groups.items():
        start = perf_counter()
        options = pool[:limit]
        winner = compiler.best([base] + options, deadline)
        decisions[name] = winner, options, elapsed + perf_counter() - start
    verified = {}
    for j, (name, (winner, options, elapsed)) in enumerate(decisions.items()):
        entry = compiler.compile(winner)
        if entry.ns > deadline:
            raise ValueError('missed deadline')
        repeats = 2 if smoke else 6
        if winner not in verified:
            placed = compiler.blocks[winner.initial][0]
            verified[winner] = verify(cal, placed, entry, seed + 100*j, repeats)
        yield dict(arm=name, common=incumbent['arm'], start_ns=original.ns, start_score=original.fidelity,
                   start_initial=route.initial, start_actions=route.actions, deadline_ns=deadline,
                   repeats=repeats, trials=len(options), cap=2 if name=='orientation' else limit,
                   elapsed_s=elapsed, restarts=restarts, steps=steps, initial=winner.initial,
                   trial_scores=tuple(float(compiler.compile(r).fidelity) for r in options),
                   trial_ns=tuple(compiler.compile(r).ns for r in options), **record(entry), **verified[winner])


def device_job(job):
    name, panel, resume = job
    path = OUT / ('polish_' + panel) / (name + '.csv')
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(r['family'], int(r['number'])) for r in rows}
    if len(rows) != len(done) * len(ARMS):
        raise ValueError('incomplete checkpoint')
    if done == set(CASES[panel]):
        return rows
    with (OUT / ('clock_' + panel) / (name + '.csv')).open(encoding='utf8') as stream:
        inputs = [r for r in csv.DictReader(stream) if r['arm'] in SOURCES]
    cal, net, _ = platform_for(name)
    links = encode(net, cal)
    clock = model(cal, net, links)
    for k, (family, number) in enumerate(CASES[panel]):
        if (family, number) in done:
            continue
        original = [row for row in inputs if row['family']==family and int(row['number'])==number]
        seed = 3800000000 + 10000000 * list(CASES).index(panel) + 100000 * PLATFORMS[panel].index(name) + 1000*k
        batch = list(benchmark(cal, net, clock, links, source_for(family, number), number, seed,
                               original, panel.endswith('smoke')))
        rows.extend(dict(device=name, physical=original[0]['physical'], family=family, number=number, **r) for r in batch)
        write_csv(path, rows)
        print(name, family, number, [round(100*r['thermal'], 3) for r in batch], flush=True)
    return rows


def run(panel, resume):
    jobs = [(device, panel, resume) for device in PLATFORMS[panel]]
    workers = min(len(jobs), 8, max(1, (os.cpu_count() or 1) // 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    expected = {(d, f, n, a) for d in PLATFORMS[panel] for f, n in CASES[panel] for a in ARMS}
    actual = {(r['device'], r['family'], int(r['number']), r['arm']) for r in rows}
    if expected != actual or len(expected) != len(rows):
        raise ValueError('missing or duplicated circuits')
    write_csv(OUT / ('polish_' + panel) / 'programs.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=CASES)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    for panel in args.panels:
        run(panel, args.resume)
