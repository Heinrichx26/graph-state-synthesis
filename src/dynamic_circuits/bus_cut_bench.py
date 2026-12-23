"""Free-placement CZ compilation at a common native deadline with held-out validation."""
import argparse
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

import networkx as nx
from qiskit import QuantumCircuit

from dynamic_circuits.bus_auxiliary import encode
from dynamic_circuits.bus_auxiliary_bench import DEVICES, METHODS, record, verify, workloads
from dynamic_circuits.bus_block_bench import scorer
from dynamic_circuits.bus_block_search import Network
from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_contact_assignment import Route
from dynamic_circuits.bus_contact_scheduler import optimize
from dynamic_circuits.bus_coupling import Prices, diverse
from dynamic_circuits.bus_crossing import routes
from dynamic_circuits.bus_cut_search import generate
from dynamic_circuits.bus_holdout import application
from dynamic_circuits.bus_parity import emit, equivalent, split
from dynamic_circuits.bus_relaxation import Conditional, compare
from dynamic_circuits.bus_routing import LINE, WIDTH, auxiliary_paths
from dynamic_circuits.bus_screen_bench import EXTERNAL, MappedDevice, calibration
from dynamic_circuits.bus_weighted import placements
from dynamic_circuits.run_bus import write_csv


SMOKE_DEVICES = ('Chicago', 'Kyiv', 'Pittsburgh', 'Aachen')
PANELS = {
    'smoke': list(workloads(True)) + [('graph6', 801)],
    'full': list(workloads(False)),
    'transfer': [('graph6', 901), ('graph6', 902), ('grid', 903), ('tree', 904),
                 ('petersen_line', 905), ('complete_line', 906)],
}
VARIANTS = ('layout', 'line_edit', 'fixed_edit', 'bypass_edit', 'parent_edit', 'balanced')
ARMS = METHODS + ('upstream', 'search') + VARIANTS + ('joint', 'selected')


def source_for(family, number):
    if family.startswith('graph'):
        return application(family, number)
    graph = {'grid': nx.grid_2d_graph(3, 5), 'tree': nx.balanced_tree(2, 3),
             'kneser': nx.complement(nx.line_graph(nx.complete_graph(6))),
             'tripartite': nx.complete_multipartite_graph(5, 5, 5),
             'periodic': nx.grid_2d_graph(3, 5, periodic=True), 'star': nx.star_graph(WIDTH - 1),
             'wheel': nx.wheel_graph(WIDTH), 'bipartite': nx.complete_bipartite_graph(5, 10),
             'petersen_line': nx.line_graph(nx.petersen_graph()),
             'complete_line': nx.line_graph(nx.complete_graph(6))}[family]
    graph = nx.convert_node_labels_to_integers(graph, ordering='sorted')
    source = QuantumCircuit(WIDTH)
    source.h(range(WIDTH))
    for a, b in sorted(graph.edges()):
        source.cz(a, b)
    return source


def platform_for(name):
    line_only = name in ('Berlin', 'Miami')
    if line_only or name in EXTERNAL:
        cal = MappedDevice(calibration(name, require_reset=not line_only))
    else:
        cal = Calibration(name)
        if name in ('Brisbane', 'Torino', 'Fez', 'Marrakesh'):
            cal = MappedDevice(cal)
    net = Network(cal, {} if line_only else auxiliary_paths(cal.graph), {})
    net.ports('combined')
    prices = Prices(cal, LINE, [(i, i + 1) for i in range(WIDTH - 1)], clifford=net)
    return cal, net, prices


class Compiler:
    def __init__(self, cal, net, source):
        self.cal = cal
        self.net = net
        self.source = source
        self.score = scorer(net, cal)
        self.blocks = {}
        self.compiled = {}

    def compile(self, route):
        if route not in self.compiled:
            if route.initial not in self.blocks:
                placed = QuantumCircuit(WIDTH).compose(self.source, route.initial)
                self.blocks[route.initial] = placed, split(placed)
            placed, block = self.blocks[route.initial]
            circuit, final = emit(block, route.actions, reverse_links=self.net.reverse)
            equivalent(placed, circuit, final)
            entry = self.score('cz', len(self.compiled), circuit, final, route.actions)
            self.compiled[route] = entry
        return self.compiled[route]

    def best(self, options, deadline):
        eligible = [r for r in options if self.compile(r).ns <= deadline]
        return max(eligible, key=lambda r: self.compile(r).key(), default=None)


def direct_routes(cal, prices, compiler, number):
    edges = list(split(compiler.source).edges)
    plans, _, _ = placements(cal, LINE, edges, number, extended=True, controls_only=True)
    direct = {}
    for plan in plans:
        initial = tuple(map(int, plan.initial))
        base = Route(initial, plan.actions)
        compiler.compile(base)
        path = tuple((a, a + 1) for a in base.path)
        actions, _ = optimize(prices, compiler.blocks[initial][1].edges, path)
        options = [base, Route(initial, actions)]
        direct[plan.parent] = min(options, key=lambda r: (compiler.compile(r).ns, -compiler.compile(r).fidelity))
    if tuple(direct) != METHODS:
        raise ValueError('incomplete upstream panel')
    return direct


def expanded_routes(compiler, direct, prices, links, beam, limit):
    # Recompile the same four searches at all eight upstream layouts.
    # Earlier per-layout deadlines cannot truncate this candidate set.
    pool = dict.fromkeys(direct.values())
    expanded = 0
    for route in direct.values():
        block = compiler.blocks[route.initial][1]
        for arm in ('distance', 'calibrated', 'count', 'remote'):
            words, size = routes(block.edges, prices, beam, limit, use_dual=arm != 'distance',
                                 count_only=arm == 'count', net=compiler.net,
                                 links=links if arm == 'remote' else None, progress=True)
            expanded += size
            for actions in words:
                pool[Route(route.initial, actions)] = None
    return list(pool), expanded


def benchmark(cal, net, prices, links, source, number, seed, smoke):
    compiler = Compiler(cal, net, source)
    beam, count, steps, limit, repeats = (48, 12, 3200, 4, 2) if smoke else (128, 24, 6000, 6, 6)
    start = perf_counter()
    direct = direct_routes(cal, prices, compiler, number)
    deadline = compiler.compile(direct['native']).ns
    upstream = compiler.best(direct.values(), deadline)
    reference_s = perf_counter() - start
    start = perf_counter()
    expanded, size = expanded_routes(compiler, direct, prices, links, beam, limit)
    incumbent = compiler.best(expanded, deadline)
    control_s = perf_counter() - start
    start = perf_counter()
    groups, cert = generate(split(source).edges, net, prices, number, count=count, beam=beam,
                            steps=steps, parent=list(direct.values()))
    generation_s = perf_counter() - start
    chosen = dict(direct, upstream=upstream, search=incumbent)
    trials = {name: [r] for name, r in direct.items()}
    trials.update(upstream=list(direct.values()), search=expanded)
    for name in VARIANTS:
        trials[name] = diverse(groups[name], limit)
    # Balanced uses the same restart and compilation caps as each ablation.
    # The larger pool retains each route family and its fastest alternative.
    trials['joint'] = list(dict.fromkeys(trials['line_edit'] + trials['bypass_edit']))
    start = perf_counter()
    for name in (*VARIANTS, 'joint'):
        chosen[name] = compiler.best(trials[name], deadline)
    emission_s = perf_counter() - start
    proposal = chosen['joint'] or incumbent
    start = perf_counter()
    decision = compare(Conditional(cal, compiler.compile(incumbent)),
                       Conditional(cal, compiler.compile(proposal)), seed, smoke)
    chosen['selected'] = proposal if decision['adopt'] else incumbent
    trials['selected'] = list(dict.fromkeys([incumbent, proposal]))
    screen_s = perf_counter() - start
    shared = dict(deadline_ns=deadline, beam=beam, starts=count, edits=steps, limit=limit, repeats=repeats,
                  upstream_s=reference_s, search_s=control_s, expanded=size, generation_s=generation_s,
                  emission_s=emission_s, screen_s=screen_s, screen_seed=seed, **decision,
                  cut_floor=cert.floor, dual_upper=cert.upper, cut_prices=cert.prices, rounds=cert.rounds)
    # All choices have been frozen. A shared physical program is tested once.
    checked = {}
    for j, name in enumerate(ARMS):
        options = trials[name]
        winner = chosen[name]
        feasible = sum(compiler.compile(r).ns <= deadline for r in options)
        if winner is None:
            winner = min(options, key=lambda r: compiler.compile(r).ns)
        entry = compiler.compile(winner)
        if winner not in checked:
            placed = compiler.blocks[winner.initial][0]
            checked[winner] = verify(cal, placed, entry, seed + 1000 + j * 100, repeats)
        if name in ('selected', 'search', 'upstream') and entry.ns > deadline:
            raise ValueError('deployment deadline violation')
        risk = sum(net.prices[op][1] for op in winner.actions)
        if risk + 1e-10 < cert.floor:
            raise ValueError('route below matching certificate')
        yield dict(arm=name, **shared, trials=len(options), feasible=feasible, initial=winner.initial,
                   macro_loss=risk, **record(entry), **checked[winner])


def device_job(job):
    name, panel, resume = job
    path = OUT / ('cut_assignment_' + panel) / (name + '.csv')
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(r['family'], int(r['number'])) for r in rows}
    if len(rows) != len(done) * len(ARMS):
        raise ValueError('incomplete checkpoint')
    if done == set(PANELS[panel]):
        return rows
    start = perf_counter()
    cal, net, prices = platform_for(name)
    links = encode(net, cal)
    setup = perf_counter() - start
    for k, (family, number) in enumerate(PANELS[panel]):
        if (family, number) in done:
            continue
        start = perf_counter()
        seed = 2_800_000_000 + 100_000_000 * list(PANELS).index(panel) + 1_000_000 * DEVICES.index(name) + 10000*k
        batch = benchmark(cal, net, prices, links, source_for(family, number), number, seed, panel == 'smoke')
        rows.extend(dict(device=name, physical=getattr(cal, 'chain', LINE), family=family, number=number,
                         setup_s=setup, paths=len(net.paths), **r) for r in batch)
        write_csv(path, rows)
        print(name, family, number, round(perf_counter()-start, 1), 'seconds', flush=True)
    return rows


def run(panel, resume):
    cache = Path(os.environ.get('TEMP', ''))/'tc_mqt23'
    if cache.is_dir():
        sys.path.insert(0, str(cache))
    for family, number in PANELS[panel]:
        source_for(family, number)
    devices = SMOKE_DEVICES if panel == 'smoke' else DEVICES
    jobs = [(name, panel, resume) for name in devices]
    workers = min(len(jobs), 8, max(1, (os.cpu_count() or 1) // 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    expected = {(d, f, n, a) for d in devices for f, n in PANELS[panel] for a in ARMS}
    observed = {(r['device'], r['family'], int(r['number']), r['arm']) for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError('incomplete or duplicated route panel')
    write_csv(OUT / ('cut_assignment_' + panel) / 'programs.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.panel, args.resume)
