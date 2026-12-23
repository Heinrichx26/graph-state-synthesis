"""Replay the frozen routes, recovering every terminal one- and two-site moment."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault('RAYON_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from qiskit_ibm_runtime import fake_provider

from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_maxcut import aer, expected_cut, placed_workload
from dynamic_circuits.bus_meeting import verify_phase
from dynamic_circuits.bus_new_devices import DIRECTORY, calibration
from dynamic_circuits.bus_readout import readout_cut
from dynamic_circuits.bus_rotation import Route, emit
from dynamic_circuits.bus_rotation_bench import evaluate
from dynamic_circuits.bus_rotation_thermal import output_moments
from dynamic_circuits.run_bus import write_csv


def site_errors(name,external):
    if external:
        raw = DIRECTORY/('props_'+name.lower()+'.json')
        props = json.loads(raw.read_text(encoding='utf8'))
    else:
        props = getattr(fake_provider,'Fake'+name)().properties().to_dict()
    errors = []
    for row in props['qubits']:
        values = {v['name']:v['value'] for v in row}
        errors.append([values['prob_meas1_prep0'],values['prob_meas0_prep1']])
    return np.asarray(errors)


def simulate_readout(cal,physical,args,rates):
    edges = args[0]
    distribution = aer(cal,physical,*args[:-1],True,probabilities=True)
    # Qiskit probabilities use little-endian indexing. Apply the classical
    # confusion matrix to each tensor axis independently after evolution.
    for q,(p01,p10) in enumerate(rates):
        matrix = np.array([[1-p01,p10],[p01,1-p10]])
        view = distribution.reshape(-1,2,1<<q)
        distribution = (matrix@view).ravel()
    return expected_cut(distribution,edges)


def replay(cal,errors,rows,*,workload=None):
    first = rows[0]
    width,seed = int(first['width']),int(first['seed'])
    physical = ast.literal_eval(first['physical'])
    if workload is None:
        workload = placed_workload(width,seed)
    _,original,native,initial,final,angle,mixer = workload[:7]
    edges = tuple(sorted(tuple(sorted((initial[a],initial[b]))) for a,b in original))
    rates = errors[list(physical)]
    if not ((rates>=0)&(rates<=1)).all():
        raise ValueError('invalid conditional readout rates')
    mean = rates.mean(axis=1)
    bias = rates[:,1]-rates[:,0]
    reported = np.array([cal.site(q).measure.error for q in physical])
    cache = {}
    for row in rows:
        method = row['method']
        if physical!=ast.literal_eval(row['physical']) or initial!=ast.literal_eval(row['initial']):
            raise ValueError('routing input changed')
        actions = ast.literal_eval(row['actions'])
        if method=='native':
            route = Route(method,0,(),native,final)
        else:
            route = emit(method,int(float(row['trial'])),actions,edges,initial,angle,mixer)
        if route.final!=ast.literal_eval(row['final']):
            raise ValueError('output permutation changed')
        verify_phase(route,original,initial,angle,mixer)
        if actions not in cache:
            metrics,args = evaluate(cal,physical,route,original,float(row['ideal']),int(row['deadline_ns']))
            start = perf_counter()
            singles,pairs = output_moments(cal,physical,*args)
            elapsed = perf_counter()-start
            output = args[0]
            cut = readout_cut(output,singles,pairs,mean)
            measured = cut.evaluate(bias)
            exact = None
            if width==6:
                exact = simulate_readout(cal,physical,args,rates)
                if abs(measured-exact)>1e-9:
                    raise ValueError('asymmetric readout disagrees with density matrix')
            cache[actions] = dict(predicted=metrics['predicted'],duration_ns=metrics['duration_ns'],
                                  thermal=.5-.5*np.mean(pairs),edges=output,singles=singles,pairs=pairs,
                                  symmetric=cut.offset,asymmetric=measured,aer=exact,moment_s=elapsed)
        results = cache[actions]
        for key in ('predicted','duration_ns','thermal'):
            if abs(float(row[key])-results[key])>1e-9:
                raise ValueError((cal.name,width,seed,method,key,'replay mismatch'))
        yield dict(device=cal.name,width=width,seed=seed,method=method,mean=mean.tolist(),
                   reported=reported.tolist(),bias=bias.tolist(),**results)


def run_device(job):
    name,external,label,groups,resume = job
    cal = calibration(name) if external else Calibration(name)
    errors = site_errors(name,external)
    path = OUT/label/f'readout_{name}.csv'
    output = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            output = list(csv.DictReader(stream))
    done = {(str(r['width']),str(r['seed'])) for r in output}
    for i,(key,rows) in enumerate(groups.items(),1):
        if key in done:
            continue
        output.extend(replay(cal,errors,rows))
        if i%10==0 or i==len(groups):
            write_csv(path,output)
            print(name,i,len(groups),len(output),flush=True)
    return output


def run(label,resume):
    jobs = []
    for external,names in [(False,('meeting','scale','contacts')),(True,('holdout_routes','holdout_contacts'))]:
        groups = defaultdict(lambda:defaultdict(list))
        for name in names:
            with (OUT/label/(name+'.csv')).open(encoding='utf8') as stream:
                for row in csv.DictReader(stream):
                    if row['thermal']:
                        groups[row['device']][row['width'],row['seed']].append(row)
        jobs.extend((name,external,label,dict(by_case),resume) for name,by_case in groups.items())
    workers = min(4,len(jobs),max(1,(os.cpu_count() or 1)//5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(run_device,jobs) for r in batch]
    write_csv(OUT/label/'readout.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    run(args.label,args.resume)
