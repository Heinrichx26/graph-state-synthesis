"""Equal additions to a calibrated beam and to joint contact search, with frozen selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dynamic_circuits.bus_auxiliary_bench import record, verify
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_clock_bench import CASES, PLATFORMS
from dynamic_circuits.bus_cut_bench import Compiler, source_for
from dynamic_circuits.bus_graph_native import controls, intervals
from dynamic_circuits.bus_new_devices import NAMES, calibration
from dynamic_circuits.bus_screen_bench import MappedDevice
from dynamic_circuits.run_bus import write_csv


def platform(device):
    if device in NAMES:
        return MappedDevice(calibration(device, require_reset=device not in ('Berlin', 'Miami')))
    cal = Calibration(device)
    return MappedDevice(cal) if device in ('Brisbane','Torino','Fez','Marrakesh') else cal


def benchmark(cal, source, number, deadline, budget, seed, smoke):
    # These two synthesis families need only nearest-neighbor gates. Any
    # implicit long-range operation fails at the empty physical path map.
    compiler = Compiler(cal, SimpleNamespace(paths={}, options={}, catalog={}, reverse=set()), source)
    trees, tree_s = intervals(compiler, number, 2 if smoke else 4, smoke)
    start = perf_counter()
    native = []
    for task in controls(source, number, budget + len(trees)):
        entry = compiler.score(task.method, task.seed, task.circuit, task.final)
        native.append((task.method, task.seed, task.initial, task.placed, entry))
    native_s = perf_counter() - start
    results = []
    for arm, group, elapsed in [('interval', trees, tree_s), ('qiskit', native, native_s)]:
        feasible = [item for item in group if item[-1].ns <= deadline]
        chosen = max(feasible, key=lambda item: item[-1].key()) if feasible else min(group, key=lambda item: item[-1].ns)
        details = dict(trials=len(group), feasible=len(feasible), elapsed_s=elapsed,
                       trial_scores=tuple(float(x[-1].fidelity) for x in group),
                       trial_ns=tuple(x[-1].ns for x in group), trial_methods=tuple(x[0] for x in group))
        results.append((arm, chosen, details))
    for j, (arm, (method, index, initial, placed, entry), details) in enumerate(results):
        repeats = 2 if smoke else 6
        checked = verify(cal, placed, entry, seed + 100*j, repeats)
        yield dict(arm=arm, method=method, generation_seed=index, initial=initial,
                   deadline_ns=deadline, repeats=repeats, **details, **record(entry), **checked)


def device_job(job):
    device, panel, resume = job
    path = OUT / ('graph_' + panel) / (device + '.csv')
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(r['family'], int(r['number'])) for r in rows}
    if len(rows) != 2 * len(done):
        raise ValueError('partial graph checkpoint')
    with (OUT / ('clock_' + panel) / (device + '.csv')).open(encoding='utf8') as stream:
        inputs = {(r['family'], int(r['number'])): r for r in csv.DictReader(stream) if r['arm'] == 'beam_move'}
    cal = platform(device)
    for k, (family, number) in enumerate(CASES[panel]):
        if (family, number) in done:
            continue
        reference = inputs[family, number]
        seed = 3600000000 + 10000000 * list(CASES).index(panel) + 100000 * PLATFORMS[panel].index(device) + 1000*k
        batch = list(benchmark(cal, source_for(family, number), number, int(reference['deadline_ns']),
                               int(reference['trials']), seed, panel.endswith('smoke')))
        rows.extend(dict(device=device, family=family, number=number, physical=reference['physical'], **r) for r in batch)
        write_csv(path, rows)
        print(device, family, number, [(r['cx'],r['ns'],r['feasible']) for r in batch], flush=True)
    return rows


def run(panel, resume):
    jobs = [(device, panel, resume) for device in PLATFORMS[panel]]
    workers = min(len(jobs), 8, max(1, (os.cpu_count() or 1) // 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job, jobs) for r in batch]
    expected = {(d, f, n, a) for d in PLATFORMS[panel] for f, n in CASES[panel] for a in ('interval','qiskit')}
    actual = {(r['device'], r['family'], int(r['number']), r['arm']) for r in rows}
    if expected != actual or len(expected) != len(rows):
        raise ValueError('missing or duplicated programs')
    write_csv(OUT / ('graph_' + panel) / 'programs.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=CASES)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    for panel in args.panels:
        run(panel, args.resume)
