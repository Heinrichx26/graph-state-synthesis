"""Pair consecutive compiler outputs using conditional idle-relaxation paths."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from math import sqrt
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_block_reference import instances
from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_equal_access import PORTFOLIOS, augment
from dynamic_circuits.bus_holdout import application
from dynamic_circuits.bus_screen import probes
from dynamic_circuits.bus_screen_bench import MappedDevice, calibration, reconstruct
from dynamic_circuits.bus_thermal import propagate
from dynamic_circuits.run_bus import write_csv


class Conditional:
    def __init__(self,cal,entry):
        self.args,reference = probes(cal,entry)
        self.masks = np.arange(len(reference))
        self.survival = np.empty(len(reference))
        unital = propagate(*self.args,self.masks,False,0,self.survival)
        np.testing.assert_allclose(unital,reference,atol=1e-9,rtol=0.)
        self.offset = unital.mean()

    def sample(self,seed):
        residual = propagate(*self.args,self.masks,True,seed,self.survival,True)
        return self.offset + residual


def standard_error(paths):
    # Every mask occurs in each pass. Only within-mask variance contributes.
    return sqrt(paths.var(axis=0,ddof=1).sum()/len(paths))/paths.shape[1]


def compare(older,newer,seed,smoke):
    # Test equality of the complete ordered noisy program, including the
    # ideal inverse, idle factors, data wires and measurement dependencies.
    if all(np.array_equal(a,b) for a,b in zip(older.args,newer.args,strict=True)):
        return dict(gap=0.,error=0.,draws=0,adopt=False,identical=True)
    draws = []
    for count in ((2,4) if smoke else (2,8)):
        for i in range(len(draws),count):
            draws.append(newer.sample(seed+2*i)-older.sample(seed+2*i+1))
        samples = np.stack(draws)
        gap,error = samples.mean(),standard_error(samples)
        if abs(gap)>3.5*error+1e-12 or error==0:
            break
    return dict(gap=gap,error=error,draws=len(draws),adopt=gap>3.5*error+1e-12,identical=False)


def resolve(cal,source,rows,catalog,smoke):
    trials = 3 if smoke else 8
    direct = [dict(row,feasible='True') for row in rows if row['method'] not in PORTFOLIOS]
    placed,_,entries,deadline = reconstruct(cal,source,direct,catalog,trials)
    if len(direct)!=len(rows):
        augment(cal,placed,entries,deadline,catalog,5 if smoke else 10)
    for row in rows:
        entry, = (e for e in entries[row['method']] if e.seed==int(row['trial']))
        if entry.ns!=int(row['duration_ns']) or abs(entry.fidelity-float(row['twirled']))>1e-9:
            raise ValueError('incorrect program replay')
        yield Conditional(cal,entry)


def evaluate_pair(cal,source,rows,catalog,smoke):
    start = perf_counter()
    older,newer = resolve(cal,source,rows,catalog,smoke)
    seed = 10000000+int(rows[0]['screen_seed'])
    stats = compare(older,newer,seed,smoke)
    elapsed = perf_counter()-start
    # The test and the original independent simulator both remain sealed
    # during selection. Fresh draws use distinct seeds for both circuits.
    checks = {}
    repeats = 2 if smoke else 4
    for j,(name,design) in enumerate((('old',older),('new',newer))):
        test = np.stack([design.sample(seed+100+10*j+i) for i in range(repeats)])
        checks[name+'_estimate'] = test.mean()
        checks[name+'_se'] = standard_error(test)
        checks[name+'_jump'] = (1.-design.survival).mean()
    return dict(**stats,seed=seed,screen_s=elapsed,repeats=repeats,**checks)


def device_job(job):
    name,label,groups = job
    external = next(iter(groups.values()))[0]['dataset']=='external'
    cal = MappedDevice(calibration(name)) if external else Calibration(name)
    original = {} if external else {n:c for _,n,c in instances(label)}
    catalog = {}
    records = []
    for (algorithm,placement),rows in groups.items():
        if external:
            family,seed = algorithm.rsplit('_',1)
            source = application(family,int(seed))
        else:
            source = original[algorithm]
        trial = evaluate_pair(cal,source,rows,catalog,label=='smoke')
        records.append(dict(device=name,algorithm=algorithm,placement=placement,
                            old=rows[0]['method'],new=rows[1]['method'],**trial))
    print(name,len(records),sum(r['adopt'] for r in records),flush=True)
    return records


def run(label):
    by_case = defaultdict(list)
    for path in ('access_screen','clifford_joins'):
        with (OUT/label/(path+'.csv')).open(encoding='utf8') as stream:
            for r in csv.DictReader(stream):
                if r['selected']=='True':
                    by_case[r['device'],r['algorithm'],r['placement']].append(r)
    groups = defaultdict(dict)
    for (device,algorithm,placement),rows in by_case.items():
        old,new = rows
        if old['method']!=new['method']:
            groups[device][algorithm,placement] = rows
    jobs = [(device,label,data) for device,data in groups.items()]
    workers = min(len(jobs),4,max(1,(os.cpu_count() or 1)//5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job,jobs) for r in batch]
    write_csv(OUT/label/'relaxation.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    run(parser.parse_args().label)
