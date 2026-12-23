"""Hold endpoints and deadlines fixed while admitting every usable shortest route."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import Calibration, DEVICES, OUT, load
from dynamic_circuits.bus_history import DIRECTORY, acquire
from dynamic_circuits.bus_profiles import envelope, optimize
from dynamic_circuits.run_bus import write_csv


def read_profiles(label, prefix=''):
    groups = defaultdict(list)
    with (OUT / label / (prefix+'profiles.csv')).open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            for key in ('case', 'distance', 'end_ns', 'bridge_ns', 'ready_ns', 'measures'):
                row[key] = int(row[key])
            for key in ('planning', 'actual'):
                row[key] = float(row[key])
            groups[row['case']].append(row)
    return groups


def jobs(label):
    groups = read_profiles(label)
    acquire()
    for name in DEVICES:
        selected = [(i, b) for i, b in enumerate(load(label)) if b.device == name]
        if not selected:
            continue
        current = Calibration(name)
        old = Calibration(name, snapshot=DIRECTORY / name) if name in DEVICES[:5] else None
        for i, bus in selected:
            a, b = bus.physical[0], bus.physical[-1]
            paths = sorted(tuple(p) for p in nx.all_shortest_paths(current.graph, a, b))
            paths.remove(bus.physical)
            routes = [current.bus(p) for p in paths]
            for date in sorted({r['calibration'] for r in groups[i]}):
                base = [r for r in groups[i] if r['calibration'] == date]
                if date == 'current':
                    extra = [(route, None) for route in routes]
                else:
                    if old.date != date:
                        raise ValueError('inconsistent historical date')
                    extra = [(route, old.bus(route.physical)) for route in routes
                             if nx.is_path(old.graph, route.physical)]
                yield bus.physical, base, extra, len(paths)+1


def process(job):
    physical, base, extra, total = job
    ref = base[0]
    candidates = [dict(r, physical=physical) for r in base]
    for bus, prior in extra:
        rows = optimize(ref['case'], bus, prior, ref['calibration'], ref['end_ns'])
        candidates.extend(dict(r, physical=bus.physical, bridge_ns=ref['bridge_ns']) for r in rows)
    result = []
    for name in ('published', 'balanced', 'combined'):
        policy = [r for r in candidates if r['policy'] == name]
        result.extend(dict(r, routes=len(extra)+1, total_routes=total, original=r['physical']==physical)
                      for r in envelope(policy))
    return result


def run(label):
    workers = 1 if label == 'smoke' else min(4, max(1, (os.cpu_count() or 1)//4))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(process, jobs(label)), 1):
            rows.extend(batch)
            if i % 48 == 0:
                print(i, len(rows), flush=True)
    write_csv(OUT / label / 'paths.csv', rows)
    print(len(rows), sum(not r['original'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
