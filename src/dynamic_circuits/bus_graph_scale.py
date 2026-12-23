"""Nearest-neighbor scaling of joint CZ routing on archived layer-fidelity paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout

from dynamic_circuits.bus_auxiliary import encode
from dynamic_circuits.bus_block_search import Network
from dynamic_circuits.bus_calibration import Calibration, DATA, OUT
from dynamic_circuits.bus_contact_assignment import Contacts, Route
from dynamic_circuits.bus_cut_search import edit
from dynamic_circuits.bus_contact_clock import model
from dynamic_circuits.bus_coupling import pair, schedules
from dynamic_circuits.bus_parity import Block, emit, equivalent
from dynamic_circuits.bus_routing import operations
from dynamic_circuits.bus_timed_search import TimedSearch
from dynamic_circuits.run_bus import write_csv


DEVICES = ('Sherbrooke','Brisbane','Kyiv','Quebec','Marrakesh')
WIDTHS = (16, 24, 32, 48, 64)
FAMILIES = ('grid','cubic','quartic')


def inputs(width, family, seed):
    if family == 'grid':
        graph = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, width//4))
    else:
        graph = nx.random_regular_graph(3 if family == 'cubic' else 4, width, seed=seed)
    edges = tuple(sorted(pair(a, b) for a,b in graph.edges))
    source = QuantumCircuit(width)
    source.h(range(width))
    for a,b in edges:
        source.cz(a,b)
    return source, edges


def layouts(source, edges, net, seed, count):
    width = net.width
    prices = {(a,b): net.prices['cz',a,b][:2] for a,b in zip(range(width-1),range(1,width))}
    for i in range(count):
        mapper = SabreLayout(CouplingMap.from_line(width), seed=seed+i, max_iterations=3,
                             layout_trials=8, swap_trials=8)
        routed = PassManager([mapper]).run(source)
        initial = tuple(routed.layout.initial_index_layout())
        path = tuple(pair(*wires) for op, wires in operations(routed) if op == 'swap')
        mapped = sorted(pair(initial[a], initial[b]) for a,b in edges)
        for actions in schedules(width, path, mapped, prices):
            yield Route(initial, actions)


def evaluate(source, cal, physical, route):
    width = len(physical)
    first = QuantumCircuit(width)
    first.h(range(width))
    circuit, final = emit(Block(first, (), QuantumCircuit(width)), route.actions)
    equivalent(QuantumCircuit(width).compose(source, route.initial), circuit, final)
    ready = [0] * width
    for name, wires in operations(circuit):
        if name == 'rz':
            continue
        a = wires[0]
        if name == 'cx':
            b = wires[1]
            if abs(a - b) != 1:
                raise ValueError('off-path interaction')
            duration = cal.cx(physical[a],physical[b]).ns
            ready[a] = ready[b] = max(ready[a], ready[b]) + duration
        elif name in ('sx','x'):
            site = cal.site(physical[a])
            ready[a] += site.h.ns if name == 'sx' else site.x.ns
        else:
            raise ValueError(name)
    return dict(cx=circuit.count_ops()['cx'], ns=max(ready), depth=circuit.depth(),
                initial=route.initial, final=final, actions=route.actions)


def count_candidates(engine, net, starts, count, steps, seed, movable):
    prices = Contacts(net, engine.engines[0].edges, remote=False, time_weight=0., count=True)
    pool = {}
    for i in range(count):
        candidate = edit(starts[i % len(starts)], prices, steps, seed + i, movable)
        for route in ((candidate, candidate.reverse()) if movable else (candidate,)):
            gates = sum({'cz': 1, 'fused': 2, 'swap': 3}[op] for op, _, _ in route.actions)
            late, _, ns = engine.rank(route)
            pool[route] = late, gates, ns
    return sorted(pool, key=pool.get)


def benchmark(cal, physical, family, seed, smoke, rescue=False):
    width = len(physical)
    source, edges = inputs(width, family, seed)
    net = Network(cal, {}, {}, line=physical)
    links = encode(net, cal)
    clock = model(cal, net, links, physical)
    count = 4 if smoke else 8
    steps = 800 if smoke else 3000
    start = perf_counter()
    pool = list(dict.fromkeys(layouts(source, edges, net, seed, count)))
    engine = TimedSearch(net, edges, clock, links.risks, 10**12)
    starts = sorted(pool, key=engine.rank)[:count]
    budget = min(count, len(starts))
    direct = [evaluate(source, cal, physical, route) for route in starts]
    baseline_s = perf_counter() - start
    baseline = min(direct, key=lambda x: (x['cx'], x['ns']))
    engine = TimedSearch(net, edges, clock, links.risks, baseline['ns'])
    batches = {}
    for arm in ('fixed','joint'):
        start = perf_counter()
        routes = engine.generate(starts, count, steps, seed*100, timed=True, movable=arm=='joint')
        if arm == 'fixed' and not all(route.initial in {p.initial for p in starts} for route in routes):
            raise ValueError('changed fixed layout')
        ranked = sorted(routes, key=engine.rank)[:budget]
        trials = [evaluate(source, cal, physical, route) for route in ranked]
        feasible = [r for r in trials if r['ns'] <= baseline['ns']]
        winner = min([baseline] + feasible, key=lambda x: (x['cx'], x['ns']))
        batches[arm] = trials, winner is baseline, perf_counter()-start
    retry = any(retained for _, retained, _ in batches.values())
    supplements = {}
    for arm, (_, retained, _) in batches.items():
        if rescue and (retained or (rescue == 'matched' and retry)):
            start = perf_counter()
            options = count_candidates(engine, net, starts, count, steps, seed*100 + 50, arm=='joint')
            supplements[arm] = options[:budget], perf_counter() - start
    for arm, (trials, _, elapsed) in batches.items():
        options, generation_s = supplements.get(arm, ([], 0.))
        if rescue == 'matched':
            trials = trials[:min(len(batch[0]) for batch in batches.values())]
            if retry:
                options = options[:min(len(pool) for pool, _ in supplements.values())]
        start = perf_counter()
        trials.extend(evaluate(source, cal, physical, route) for route in options)
        feasible = [r for r in trials if r['ns'] <= baseline['ns']]
        winner = min([baseline] + feasible, key=lambda x: (x['cx'], x['ns']))
        elapsed += generation_s + perf_counter() - start
        yield dict(device=cal.name, physical=physical, width=width, family=family, seed=seed, edges=edges,
                   arm=arm, steps=steps, starts=count, baseline_s=baseline_s, extra_s=elapsed,
                   base_cx=baseline['cx'], base_ns=baseline['ns'], base_depth=baseline['depth'],
                   base_trials=budget, trials=len(trials), extra_trials=len(options),
                   feasible=len(feasible), retained=winner is baseline,
                   candidate_cx=tuple(r['cx'] for r in trials), candidate_ns=tuple(r['ns'] for r in trials),
                   **winner)


def device_job(job):
    name, label, work, resume = job
    path = OUT / ('graph_scale_' + label) / (name + '.csv')
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(int(r['width']),r['family']) for r in rows}
    archive = json.loads((DATA / 'chains_full.json').read_text(encoding='utf8'))
    chain, = [tuple(r['physical']) for r in archive if r['size']==65 and r['device']==name and not r['unavailable']]
    cal = Calibration(name)
    if any(not cal.graph.has_edge(a,b) for a,b in zip(chain, chain[1:])):
        raise ValueError('invalid calibration path')
    for width, family in work:
        if (width, family) in done:
            continue
        seed = (15000 if label=='smoke' else 16000) + 10*width + FAMILIES.index(family)
        rescue = 'matched' if label.startswith('matched') else label.startswith('count')
        batch = list(benchmark(cal, chain[:width], family, seed, label=='smoke', rescue))
        rows.extend(batch)
        write_csv(path, rows)
        print(name, width, family, batch[0]['base_cx'], [r['cx'] for r in batch],
              [round(r['extra_s'], 2) for r in batch], flush=True)
    return rows


def run(label, resume):
    smoke = label == 'smoke'
    cases = [(16,'grid'),(32,'cubic'),(64,'quartic')] if smoke else [(w,f) for w in WIDTHS for f in FAMILIES]
    devices = ('Kyiv',) if smoke else DEVICES
    if label == 'count_smoke':
        devices = ('Kyiv','Quebec')
        cases = [(16, 'cubic'), (24, 'cubic'), (32, 'grid')]
    if label == 'matched_smoke':
        devices = ('Brisbane','Sherbrooke')
        cases = [(24,'cubic'),(24,'quartic'),(48,'grid')]
    jobs = [(d, label, cases, resume) for d in devices]
    workers = min(len(jobs), max(1, (os.cpu_count() or 1) // 5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    folder = OUT / ('graph_scale_' + label)
    write_csv(folder / 'programs.csv', rows)
    data = pd.read_csv(folder / 'programs.csv')
    expected = {(d,w,f,a) for d in devices for w,f in cases for a in ('fixed','joint')}
    actual = set(data[['device','width','family','arm']].itertuples(index=False,name=None))
    if actual != expected or len(data)!=len(expected) or (data.ns > data.base_ns).any():
        raise ValueError('incomplete or infeasible scaling panel')
    if label.startswith('matched') and data.groupby(['device','width','family']).trials.nunique().gt(1).any():
        raise ValueError('different numbers of evaluated scaling candidates')
    data['cx_saved_pct'] = 100 * (1 - data.cx/data.base_cx)
    data['time_saved_pct'] = 100 * (1 - data.ns/data.base_ns)
    fields = ['cx_saved_pct','time_saved_pct','extra_s','retained']
    summary = data.groupby(['width','arm'])[fields].mean()
    summary.to_csv(folder / 'summary.csv')
    print(summary.round(3).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke','full','count_smoke','count_full','matched_smoke','matched_full'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.label, args.resume)
