"""Value of location-specific calibration data, keeping operation times fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import expm1, log1p
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, load
from dynamic_circuits.bus_paths import read_profiles
from dynamic_circuits.bus_profiles import optimize
from dynamic_circuits.run_bus import write_csv


def uniform_error(gates, scale):
    # Preserve the mean additive Pauli loss, including both CX directions.
    mean = sum(log1p(-scale*g.error) for g in gates) / len(gates)
    return -expm1(mean) / scale


def pool(bus, field):
    sites = bus.sites
    if field in ('cx', 'all'):
        error = uniform_error(bus.forward+bus.backward, 4/3)
        bus = replace(bus, forward=tuple(replace(g, error=error) for g in bus.forward),
                      backward=tuple(replace(g, error=error) for g in bus.backward))
    if field in ('readout', 'all'):
        # Endpoint readout is outside the channel test.
        read = uniform_error([s.measure for s in sites[1:-1]], 2.)
        middle = tuple(replace(s, measure=replace(s.measure, error=read)) for s in sites[1:-1])
        sites = (sites[0], *middle, sites[-1])
    if field in ('idle', 'all'):
        t1 = len(sites) / sum(1/s.t1_ns for s in sites)
        t2 = len(sites) / sum(1/min(s.t2_ns, 2*s.t1_ns) for s in sites)
        sites = tuple(replace(s, t1_ns=t1, t2_ns=t2) for s in sites)
    if field == 'all':
        h = uniform_error([s.h for s in sites], 2.)
        x = uniform_error([s.x for s in sites], 2.)
        sites = tuple(replace(s, h=replace(s.h, error=h), x=replace(s.x, error=x)) for s in sites)
    return replace(bus, sites=sites)


def integrate(curve, start, end, key):
    if curve[0]['ready_ns'] > start or curve[-1]['ready_ns'] > end:
        raise ValueError('changed the feasible time range')
    stops = [p['ready_ns'] for p in curve[1:]] + [end+1]
    area = sum((stop-max(p['ready_ns'],start))*p[key]
               for p,stop in zip(curve,stops,strict=True) if stop > start)
    return area/(end+1-start)


def process(job, *, start=None):
    case, bus, original = job
    if start is None:
        start = original[0]['ready_ns']
    end = original[0]['end_ns']
    reference = integrate(original, start, end, 'actual')
    rows = []
    for field in ('cx', 'readout', 'idle', 'all'):
        trial = optimize(case, bus, pool(bus, field), field, end, suffix_pruning=True)
        new = [r for r in trial if r['policy']=='combined']
        actual = integrate(new, start, end, 'actual')
        if actual > reference + 1e-9:
            raise ValueError('full calibration optimum violated')
        rows.append(dict(case=case, device=bus.device, distance=bus.length, pooled=field,
                         full=reference, actual=actual, loss_pp=100*(reference-actual),
                         planning=integrate(new, start, end, 'planning')))
    return rows


def run(label):
    groups = read_profiles(label)
    jobs = [(i,b,[r for r in groups[i] if r['calibration']=='current' and r['policy']=='combined'])
            for i,b in enumerate(load(label))]
    workers = 1 if label=='smoke' else min(4, max(1, (os.cpu_count() or 1)//5))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, batch in enumerate(executor.map(process, jobs), 1):
            rows.extend(batch)
            if i % 48 == 0 or i == len(jobs):
                print(i, len(rows), flush=True)
                write_csv(OUT/label/'information.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke','full'])
    run(parser.parse_args().label)
