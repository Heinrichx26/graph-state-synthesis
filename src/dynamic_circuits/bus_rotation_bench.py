"""Benchmark continuous-angle routing on random cubic Max-Cut instances."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault('RAYON_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from qiskit.quantum_info import Statevector

from dynamic_circuits.bus_block_search import Network
from dynamic_circuits.bus_calibration import Calibration, DEVICES, OUT
from dynamic_circuits.bus_holdout import chain
from dynamic_circuits.bus_maxcut import aer, describe, expected_cut, placed_workload, retime, terms
from dynamic_circuits.bus_meeting import MeetingSearch, ideal_cut, verify_phase
from dynamic_circuits.bus_retime import graph, optimize
from dynamic_circuits.bus_rotation import Route, emit, references
from dynamic_circuits.bus_rotation_thermal import thermal_cut
from dynamic_circuits.bus_routing import verify_permutation
from dynamic_circuits.run_bus import write_csv


def evaluate(cal,physical,route,original,reference,deadline):
    events,angles,factors = describe(cal,physical,route.circuit)
    deps,gaps = graph(events,False,0,True)
    asap = optimize(cal,None,events,False,0,'asap',True)[0]
    if deadline and asap[-1]>deadline:
        return None
    alap = optimize(cal,None,events,False,0,'alap',True)[0]
    edges = [(route.final[a],route.final[b]) for a,b in original]
    ideal,coeff,rates = terms(cal,physical,events,angles,factors,gaps,edges)
    if abs(ideal-reference)>1e-9:
        raise ValueError('ideal expected cut changed')
    options,_,upper = retime(events,gaps,deps,coeff,rates,asap,alap)
    _,times,value = options[-1]
    if upper<value-1e-10:
        raise ValueError('invalid fixed-route upper bound')
    return dict(duration_ns=int(times[-1]),cx=route.circuit.count_ops()['cx'],predicted=float(value),
                schedule_bound=float(upper),terms=len(coeff)),(edges,events,times,gaps,angles,factors)


def validate(cal,physical,source,initial,route,record,args,*,zero_input=False,relaxation=True):
    overlap = None
    if len(initial)<=14:
        overlap = verify_permutation(source,route.circuit,route.final,initial,zero_input=zero_input)
    thermal,peak = thermal_cut(cal,physical,*args) if relaxation else (None,None)
    exact = unital = None
    if len(initial)==6 and relaxation:
        unital,exact = [aer(cal,physical,*args[:-1],mode) for mode in (False,True)]
        np.testing.assert_allclose([record['predicted'],thermal],[unital,exact],atol=1e-9,rtol=0.)
    return dict(thermal=thermal,peak=peak,overlap=overlap,aer=unital,aer_thermal=exact)


def run_case(cal,width,seed,beam,*,lookahead=False,physical=None,reference_trials=None,
             workload=None,cross=False):
    if physical is None:
        physical = chain(cal,width)
    if workload is None:
        workload = placed_workload(width,seed)
    source,original,native,initial,final,angle,mixer = workload[:7]
    edges = tuple(sorted(tuple(sorted((initial[a],initial[b]))) for a,b in original))
    reference = ideal_cut(original,angle,mixer)
    if width<=14:
        state_cut = expected_cut(Statevector.from_instruction(source).probabilities(),original)
        if abs(reference-state_cut)>1e-10:
            raise ValueError('edge neighborhood expectation disagrees with the statevector')
    candidates = {}
    stats = {}
    deadline = None
    totals = {}
    cache = {}

    def score(routes):
        nonlocal deadline
        for route in routes:
            verify_phase(route,original,initial,angle,mixer)
            method = route.method
            counts = totals.setdefault(method,[0,0])
            counts[0] += 1
            key = route.actions
            if key not in cache:
                cache[key] = evaluate(cal,physical,route,original,reference,deadline)
            out = cache[key]
            if out is None:
                continue
            counts[1] += 1
            record,args = out
            if deadline is None:
                deadline = record['duration_ns']
            quality = record['predicted'],-record['duration_ns']
            if method not in candidates or candidates[method][0]<quality:
                candidates[method] = quality,route,record,args

    start = perf_counter()
    score([Route('native',0,(),native,final)])
    trials = reference_trials or (2*beam if lookahead else beam)
    score(references(edges,initial,angle,mixer,seed,trials))
    if cross:
        from dynamic_circuits.bus_cross_router import cross_references
        score(cross_references(edges,initial,angle,mixer,seed,trials))
        stats['router_trials'] = trials
        for name in ('tket','cirq'):
            stats[name+'_feasible'] = totals[name][1]
    stats['reference_s'] = perf_counter()-start
    cache.clear()
    start = perf_counter()
    net = Network(cal,{},{},line=physical,rotations=True)
    plans,expanded = net.search(edges,beam,factor=False)
    score(emit('residual',j,plan.operations,edges,initial,angle,mixer) for j,plan in enumerate(plans))
    if lookahead:
        net = MeetingSearch(cal,physical,deadline)
        plans,count = net.search(edges,beam,factor=False)
        score(emit('meeting',j,plan.operations,edges,initial,angle,mixer) for j,plan in enumerate(plans))
        expanded += count
    stats['search_s'] = perf_counter()-start
    begin = perf_counter()
    rows = []
    for method,(_,route,record,args) in candidates.items():
        simulated = validate(cal,physical,source,initial,route,record,args)
        rows.append(dict(device=cal.name,width=width,seed=seed,physical=physical,initial=initial,
                         method=method,trial=route.index,final=route.final,deadline_ns=deadline,ideal=reference,
                         attempts=totals[method][0],feasible=totals[method][1],expanded=expanded,
                         **record,**simulated,**stats,actions=route.actions))
    def priority(row):
        return row['thermal'],-row['duration_ns']
    search = ('residual','meeting')
    baseline = max((r for r in rows if r['method'] not in search),key=priority)
    chosen = max(rows,key=priority)
    def predicted(row):
        return row['predicted'],-row['duration_ns']
    predicted_base = max((r for r in rows if r['method'] not in search),key=predicted)
    predicted_choice = max(rows,key=predicted)
    for row in rows:
        row.update(reference=row is baseline,selected=row is chosen,residual_feasible=totals['residual'][1],
                   reference_feasible=sum(v[1] for k,v in totals.items() if k not in search),
                   validation_s=perf_counter()-begin)
        if lookahead:
            row.update(meeting_feasible=totals['meeting'][1],predicted_reference=row is predicted_base,
                       predicted_selection=row is predicted_choice)
    return rows


def run_device(job):
    name,label,resume,mode = job
    smoke = label=='smoke'
    cal = Calibration(name)
    path = OUT/label/f'{mode}_{name}.csv'
    rows = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(int(row['width']),int(row['seed'])) for row in rows}
    widths = (24,32) if mode=='scale' else (6,10,14)
    seeds = range(811,816) if mode=='scale' else range(711,731)
    for width in widths:
        for seed in ([707] if smoke else seeds):
            if (width,seed) in done:
                continue
            batch = run_case(cal,width,seed,4 if smoke else 8,lookahead=mode!='rotations')
            rows.extend(batch)
            if smoke or seed%5==0 or mode=='scale':
                write_csv(path,rows)
                print(name,width,seed,len(rows),max(r['peak'] for r in batch),flush=True)
    return rows


def run(label,resume,mode):
    devices = DEVICES[:1] if label=='smoke' else DEVICES
    jobs = [(device,label,resume,mode) for device in devices]
    workers = min(len(jobs),4,max(1,(os.cpu_count() or 1)//5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(run_device,jobs) for row in batch]
    write_csv(OUT/label/(mode+'.csv'),rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--mode',choices=['rotations','meeting','scale'],default='rotations')
    args = parser.parse_args()
    run(args.label,args.resume,args.mode)
