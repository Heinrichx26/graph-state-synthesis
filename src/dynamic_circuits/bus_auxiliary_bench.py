"""Compare routing policies under each upstream compiler's placement and deadline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[variable] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiskit import QuantumCircuit

from dynamic_circuits.bus_auxiliary import encode, rank
from dynamic_circuits.bus_block_bench import scorer
from dynamic_circuits.bus_block_search import Network
from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_contact_scheduler import optimize
from dynamic_circuits.bus_coupling import Prices
from dynamic_circuits.bus_crossing import lower_bound, routes
from dynamic_circuits.bus_holdout import application
from dynamic_circuits.bus_macro_allocation import allocate_macros
from dynamic_circuits.bus_macro_routes import compile_route, library
from dynamic_circuits.bus_new_devices import acquire, calibration
from dynamic_circuits.bus_parity import emit, equivalent, split
from dynamic_circuits.bus_relaxation import Conditional, compare
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_resource_search import routes as resource_routes
from dynamic_circuits.bus_routing import LINE, WIDTH, auxiliary_paths, verify_permutation
from dynamic_circuits.bus_screen_bench import EXTERNAL, MappedDevice
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.bus_weighted import SOURCES, placements
from dynamic_circuits.run_bus import FEEDBACK, write_csv


DEVICES = ('Chicago', 'Kyiv', 'Phoenix', 'Sherbrooke', 'Boston', 'Aachen', 'Quebec',
           'Kingston', 'Brussels', 'Pittsburgh', 'Strasbourg')
METHODS = SOURCES + ('amaro', 'variable')
ARMS = ('reference', 'distance', 'calibrated', 'count', 'remote')
RESOURCE_ARMS = ('resource_fixed', 'macro_scalar', 'resource_joint')


def experiment_arms(label):
    arms = ARMS + (('remote_alloc',) if label.startswith(('portfolio', 'resource')) else ())
    return arms + (RESOURCE_ARMS if label.startswith('resource') else ())


def workloads(smoke):
    for number in ([801] if smoke else range(811, 815)):
        for family in ('graph2', 'graph4'):
            yield family, number


def record(entry):
    remote = [job for job in entry.jobs if isinstance(job[1], dict)]
    links = [(path, menu['combined'].index(choice)) for (path, menu), choice in
             zip(remote, entry.choices, strict=True)]
    auxiliary = {q for path, _ in links for q in path[1:-1]}
    resets = [op.end-op.start for c in entry.choices for op in c.trace.ops if op.name == 'R']
    return dict(trial=entry.seed, actions=entry.actions, final=entry.permutation, links=links,
                ns=entry.ns, twirled=entry.fidelity, bridges=len(links), aux_sites=len(auxiliary),
                reset_work_ns=sum(resets), measurements=sum(c.measures for c in entry.choices),
                cx=entry.circuit.count_ops().get('cx', 0) + sum(c.cx-1 for c in entry.choices))


def verify(cal, placed, entry, seed, repeats):
    overlap = verify_permutation(placed, entry.circuit, entry.permutation)
    fidelity, ns, _, _ = evaluate(cal, entry.circuit, entry.jobs, entry.choices, False, FEEDBACK,
                                  scheme='log', check=True)
    result = validate(cal, entry.circuit, entry.jobs, entry.choices, 'log', repeats, seed, False)
    if ns != entry.ns or abs(result['twirled']-entry.fidelity) > 1e-10 or abs(fidelity-entry.fidelity) > 1e-10:
        raise ValueError('restored program changed')
    return dict(thermal=result['thermal'], se=result['se'], validation_seed=seed,
                max_error=result['max_error'], overlap=overlap)


def program_key(entry):
    return entry.actions, entry.choices


def run_case(cal, source, plan, index, net, prices, links, smoke, *, route_specific=False,
             catalogs=None, refine=False, route_limit=None, resource_labels=4):
    beam, limit, repeats = (40, 3, 2) if smoke else (128, 6, 6)
    if route_limit is None:
        route_limit = 12 if route_specific else limit
    initial = tuple(map(int, plan.initial))
    placed = QuantumCircuit(WIDTH).compose(source, initial)
    block = split(placed)
    score = scorer(net, cal)
    cache = {}

    def compile_word(arm, j, word):
        if word not in cache:
            circuit, final = emit(block, word, reverse_links=net.reverse)
            equivalent(placed, circuit, final)
            cache[word] = score(arm, j, circuit, final, word)
        return cache[word]

    # Retain the given SWAP trajectory. Reoptimize contact times with CZ
    # macro costs, alongside the original ZZ-based contact ordering.
    start = perf_counter()
    path = tuple((a, b) for op, a, b in plan.actions if op != 'cz')
    timed, _ = optimize(prices, block.edges, path)
    controls = tuple(dict.fromkeys((plan.actions, timed)))
    references = [compile_word('reference', j, word) for j, word in enumerate(controls)]
    reference = min(references, key=lambda e: (e.ns, -e.fidelity))
    deadline = reference.ns
    prefix = ((1_000_000_000 if smoke else 2_000_000_000) + 100_000*index
              if route_specific else (60000000 if smoke else 70000000) + 1000*index)
    base = Conditional(cal, reference)
    arms = []
    screens = {}
    arms_to_run = ARMS + (('remote_alloc',) if route_specific else ())
    if catalogs is not None:
        arms_to_run += RESOURCE_ARMS
    for j, arm in enumerate(arms_to_run):
        remote = arm in ('remote', 'remote_alloc', *RESOURCE_ARMS)
        remote_alloc = arm == 'remote_alloc'
        catalog = catalogs['fixed' if arm == 'resource_fixed' else 'all'] if arm in RESOURCE_ARMS else None
        caps = links.caps if remote else None
        if catalog is not None:
            caps = catalog.links.caps
        bound = lower_bound(WIDTH, block.edges, caps)
        expanded = 0
        candidates = references
        if arm != 'reference':
            start = perf_counter()
            if catalog is not None:
                joint = arm != 'macro_scalar'
                words, expanded = resource_routes(block.edges, prices, catalog, beam, route_limit,
                                                   deadline, labels=resource_labels if joint else 1,
                                                   resource=joint)
                candidates = [compile_route(cal, net, placed, block, word, catalog, arm, k)
                              for k, word in enumerate(words)]
            else:
                words, expanded = routes(block.edges, prices, beam, route_limit, use_dual=arm != 'distance',
                                         count_only=arm == 'count', net=net, links=links if remote else None,
                                         progress=True)
                candidates = [compile_word(arm, k, word) for k, word in enumerate(words)]
            if remote_alloc or (refine and arm in ('macro_scalar', 'resource_joint')):
                candidates = [allocate_macros(cal, entry, reference.ns) for entry in candidates]
        duration = perf_counter()-start
        for entry in candidates:
            count = entry.circuit.count_ops().get('cx', 0) + sum(choice.cx - 1 for choice in entry.choices)
            macro_count = rank(entry.actions, net)[2] if catalog is None else count
            if bool(entry.choices) != remote or macro_count < bound:
                raise ValueError('invalid action set or macro count')
        eligible = [e for e in candidates if e.ns <= deadline]
        best = max(eligible, key=lambda e: e.key(), default=None)
        stats = dict(arm=arm, initial=initial, deadline_ns=deadline, repeats=repeats, beam=beam,
                     limit=route_limit if arm != 'reference' else limit, bound=bound, expanded=expanded, compile_s=duration,
                     trials=len(candidates), feasible=len(eligible),
                     fastest_ns=min((e.ns for e in candidates), default=None))
        key = program_key(best) if best else None
        if best and key not in screens:
            seed = prefix + (1000 if route_specific else 100)*j
            begin = perf_counter()
            candidate = base if best is reference else Conditional(cal, best)
            result = compare(base, candidate, seed, smoke)
            screens[key] = dict(**record(best), **result, screen_seed=seed, screen_s=perf_counter()-begin)
        arms.append((stats, best))
    # Freeze all screening decisions before running the independent simulator.
    tested = {}
    empty = dict.fromkeys(screens[program_key(reference)], None)
    empty.update(adopt=False, draws=0)
    for j, (stats, best) in enumerate(arms):
        key = program_key(best) if best else None
        if best and key not in tested:
            validation_seed = prefix + (50_000 + 1000*j if route_specific else 500 + 100*j)
            tested[key] = verify(cal, placed, best, validation_seed, repeats)
        info = screens[key] if best else empty
        validation = tested[key] if best else dict.fromkeys(tested[program_key(reference)], None)
        yield dict(method=plan.parent, **stats, **info, **validation)



def device_job(job):
    name, label, resume = job
    smoke = label.endswith('smoke')
    route_specific = label.startswith(('portfolio', 'resource'))
    path = OUT/label/f'auxiliary_{name}.csv'
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(r['family'], int(r['number'])) for r in rows}
    if len(done) == len(list(workloads(smoke))):
        return rows
    start = perf_counter()
    cal = MappedDevice(calibration(name)) if name in EXTERNAL else Calibration(name)
    net = Network(cal, auxiliary_paths(cal.graph), {})
    net.ports('combined')
    links = encode(net, cal)
    prices = Prices(cal, LINE, [(i, i+1) for i in range(WIDTH-1)], clifford=net)
    catalogs = {'fixed': library(net, cal, fixed=True), 'all': library(net, cal)} if label.startswith('resource') else None
    setup = perf_counter()-start
    print(name, 'remote paths', len(net.paths), 'setup', round(setup, 2), flush=True)
    for k, (family, number) in enumerate(workloads(smoke)):
        if (family, number) in done:
            continue
        source = application(family, number)
        start = perf_counter()
        plans, _, _ = placements(cal, LINE, list(split(source).edges), number, extended=True, controls_only=True)
        generation = perf_counter()-start
        if tuple(plan.parent for plan in plans) != METHODS:
            raise ValueError('incomplete control panel')
        for j, plan in enumerate(plans):
            index = 100*DEVICES.index(name)+len(plans)*k+j
            batch = run_case(cal, source, plan, index, net, prices, links, smoke,
                             route_specific=route_specific, catalogs=catalogs, refine='refined' in label,
                             route_limit=(32 if 'wide' in label else 12) if route_specific else None,
                             resource_labels=8 if 'wide' in label else 4)
            rows.extend(dict(device=name, physical=getattr(cal, 'chain', LINE), family=family, number=number,
                             setup_s=setup, controls_s=generation, paths=len(net.paths), **r) for r in batch)
        write_csv(path, rows)
        print(name, family, number, len(rows), round(perf_counter()-start, 1), flush=True)
    return rows


def run(label, resume):
    smoke = label.endswith('smoke')
    acquire()
    cache = Path(os.environ.get('TEMP', ''))/'tc_mqt23'
    if cache.is_dir():
        sys.path.insert(0, str(cache))
    # Generate missing QASM once, before admitting worker processes.
    for family, number in workloads(smoke):
        application(family, number)
    devices = DEVICES[:2] if smoke else DEVICES
    jobs = [(name, label, resume) for name in devices]
    workers = min(len(jobs), 8, max(1, (os.cpu_count() or 1)//4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    observed = {(r['device'], r['family'], int(r['number']), r['method'], r['arm']) for r in rows}
    arms = experiment_arms(label)
    expected = {(d, f, n, m, a) for d in devices for f, n in workloads(smoke) for m in METHODS for a in arms}
    if observed != expected or len(rows) != len(expected):
        raise ValueError('incomplete or duplicate compiler output')
    write_csv(OUT/label/'auxiliary.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=('smoke', 'full', 'portfolio_smoke', 'portfolio_full',
                                        'resource_smoke', 'resource_full',
                                        'resource_refined_smoke', 'resource_refined_full',
                                        'resource_wide_smoke', 'resource_wide_full'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.label, args.resume)
