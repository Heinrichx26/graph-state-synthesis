"""Full-output benchmark on fixed MQT Bench layouts, including inactive routes."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_retime import clifford_events, evaluate, optimize
from dynamic_circuits.bus_routing import auxiliary_paths, select, verify_permutation, workload
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import replay, tasks


WORKLOADS = ('dj', 'graphstate', 'bv', 'ghz', 'graphstate_43', 'graphstate_44')


def improve(initial, alternatives, policy, deadline, score):
    # Each step changes a single gate, preserving the complete routed program.
    # Use the full output distribution to retain cancellation of propagated errors.
    best = initial
    value, duration = score(best)
    while True:
        previous = best
        for j, library in enumerate(alternatives):
            options = list(library[policy])
            if policy == 'transfer':
                options.extend(c for c in library['grid'] if c not in options)
            for option in options:
                candidate = best[:j] + (option,) + best[j+1:]
                f, ns = score(candidate)
                if ns <= deadline and (duration > deadline or f > value + 1e-12):
                    best, value, duration = candidate, f, ns
        if best == previous:
            break
    return best


def experiment(cal, qc, name, router, route, count, jobs, deadline, frame, rows):
    _, _, seed, edges, _, circuit, perm = route
    overlap = verify_permutation(qc, circuit, perm)
    alternatives = [options for _, options in jobs if isinstance(options, dict)]
    bell = tuple(opts['bell'][0] for opts in alternatives)
    cache = {}
    start = perf_counter()

    def score(choices):
        if choices not in cache:
            ideal, events = clifford_events(circuit, jobs, choices, frame)
            earliest, _, _ = optimize(cal, ideal, events, frame, FEEDBACK, 'asap', True)
            if earliest[-1] > deadline:
                cache[choices] = 0., int(earliest[-1])
            else:
                value, duration, _, _ = evaluate(cal, circuit, jobs, choices, frame, FEEDBACK)
                cache[choices] = value, duration
        return cache[choices]

    selected = {'bell': bell}
    if router != 'line':
        selected['fixed'] = improve(bell, alternatives, 'fixed', deadline, score)
        selected['grid'] = improve(selected['fixed'], alternatives, 'grid', deadline, score)
        selected['transfer'] = improve(selected['grid'], alternatives, 'transfer', deadline, score)
    search_ms = 1000 * (perf_counter() - start)
    tested = {}
    for policy, choices in selected.items():
        for scheme, ground in [('asap', True), ('alap', True), ('log', True), ('weighted', True),
                               ('weighted', False), ('alap', False)]:
            key = choices, scheme, ground
            if key not in tested:
                f, ns, gain, outcome = evaluate(cal, circuit, jobs, choices, frame, FEEDBACK,
                                                 scheme=scheme, ground=ground, check=True)
                shots = 32768
                sample = outcome.compile_detector_sampler(seed=6781 + len(rows)).sample(shots)
                hits = int((~sample.any(axis=1)).sum())
                if abs(hits / shots - f) > .015:
                    raise ValueError('failed noisy replay')
                tested[key] = f, ns, gain, hits, shots
            f, ns, gain, hits, shots = tested[key]
            indices = []
            for opts, choice in zip(alternatives, choices):
                family = next(k for k in ('fixed', 'grid', 'transfer') if choice in opts[k])
                indices.append((family, opts[family].index(choice)))
            rows.append(dict(device=cal.name, algorithm=name, router=router, seed=seed, edges=edges,
                             trials=count, overlap=overlap, frame=frame, deadline_ns=deadline,
                             policy=policy, schedule=scheme, ground=ground, duration_ns=ns,
                             feasible=ns <= deadline, fidelity=f, shots=shots, successes=hits,
                             remote=len(choices), measurements=sum(c.measures for c in choices),
                             decisions=indices, log_gain=gain, candidates=len(cache), search_ms=search_ms))


def run_device(args):
    device, smoke = args
    rows = []
    cal = Calibration(device)
    paths = auxiliary_paths(cal.graph)
    catalog = {}
    for name in (['dj', 'graphstate_43'] if smoke else WORKLOADS):
        qc = workload(name)
        routes, count = select(qc, paths, 2 if smoke else 8)
        line = tasks(cal, routes['line'][5], paths, catalog)
        deadline = replay(line, [])['duration_ns']
        for router in ('line', 'noise_rtg'):
            route = routes[router]
            jobs = tasks(cal, route[5], paths, catalog)
            for frame in ([False] if router == 'line' else [False, True]):
                experiment(cal, qc, name, router, route, count, jobs, deadline, frame, rows)
        print(device, name, len(rows), flush=True)
    return rows


def run(label):
    import os
    from concurrent.futures import ProcessPoolExecutor
    if label == 'smoke':
        rows = run_device(('Sherbrooke', True))
    else:
        for name in WORKLOADS:
            workload(name)
        devices = ['Sherbrooke', 'Kyiv', 'Quebec']
        workers = min(len(devices), max(1, (os.cpu_count() or 1) // 4))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            groups = pool.map(run_device, [(name, False) for name in devices])
            rows = [row for group in groups for row in group]
    write_csv(OUT / label / 'retiming.csv', rows)
    print(len(rows), max(abs(r['fidelity'] - r['successes'] / r['shots']) for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
