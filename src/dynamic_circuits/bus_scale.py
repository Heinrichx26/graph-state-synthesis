"""IBM layer-fidelity chains. Preserve unavailable paths and include both directions."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_baselines import bell_chain
from dynamic_circuits.bus_calibration import DATA, DEVICES, OUT, Calibration, fake_provider, from_record
from dynamic_circuits.bus_channel import average_fidelity, verify
from dynamic_circuits.bus_schedule import Library
from dynamic_circuits.bus_solver import TransferOptimizer
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_sensitivity import direct


def retrieve(label):
    path = DATA / ('chains_' + label + '.json')
    if path.exists():
        return json.loads(path.read_text(encoding='utf8'))
    smoke = label == 'smoke'
    result = []
    for device in (['Sherbrooke'] if smoke else DEVICES):
        cal = Calibration(device)
        metadata = getattr(fake_provider, 'Fake' + device)().properties().to_dict()
        chains = {v['name']: v['qubits'] for v in metadata['general_qlists']}
        for size in ([33, 100] if smoke else [17, 33, 49, 65, 81, 100]):
            chain = chains['lf_' + str(size)]
            invalid = [(a,b) for a,b in zip(chain, chain[1:]) if not cal.graph.has_edge(a,b)]
            row = dict(device=device, size=size, physical=chain, unavailable=invalid)
            if not invalid:
                row['calibration'] = cal.bus(chain).as_record()
            result.append(row)
    path.write_text(json.dumps(result, indent=1), encoding='utf8')
    return result


def measure(bus, direction):
    lib = Library(bus)
    bell = bell_chain(lib, FEEDBACK)
    fast = direct(lib)
    t0 = perf_counter()
    optimizer = TransferOptimizer(lib)
    planning = perf_counter() - t0
    results = []
    for budget, deadline in [('bell', bell.ready), ('two_rounds', 2 * bell.ready)]:
        t0 = perf_counter()
        sol = optimizer.solve(deadline, FEEDBACK)
        planning += perf_counter() - t0
        t0 = perf_counter()
        grid = optimizer.equal_spacing(deadline, FEEDBACK)
        grid_s = perf_counter() - t0
        if sol.value > grid.value + 1e-8 or sol.value - sol.bound > 1e-8:
            raise ValueError('invalid bound')
        traces = dict(bell=bell, fast_bridge=fast, grid=grid.trace(lib, FEEDBACK),
                      transfer=sol.trace(lib, FEEDBACK))
        for name, trace in traces.items():
            verify(bus, trace)
            results.append(dict(device=bus.device, size=lib.n+1, direction=direction, budget=budget,
                                method=name, feasible=trace.ready<=deadline, deadline=deadline, ready=trace.ready,
                                fidelity=average_fidelity(bus, trace), measures=len(trace.cuts),
                                cx=trace.count('CX'), cumulative_solver_s=planning,
                                grid_s=grid_s, nodes=sol.nodes, gap=sol.value-sol.bound))
    return results


def cases(label):
    for chain in retrieve(label):
        if chain['unavailable']:
            continue
        bus = from_record(chain['calibration'])
        directions = [('forward',bus)]
        if label == 'full':
            backward = type(bus)(bus.device, bus.physical[::-1], bus.sites[::-1],
                                 bus.backward[::-1], bus.forward[::-1])
            directions.append(('backward', backward))
        yield from directions


def process(pair):
    direction, path = pair
    return measure(path, direction)


def run(label):
    rows = []
    workers = min(3, max(1, (os.cpu_count() or 1) // 4)) if label == 'full' else 1
    jobs = list(cases(label))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(process, jobs):
            rows.extend(batch)
            row = batch[-1]
            print(row['device'], row['size'], row['direction'], round(row['cumulative_solver_s'], 3),
                  round(row['grid_s'], 3), flush=True)
            write_csv(OUT / label / 'chains.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
