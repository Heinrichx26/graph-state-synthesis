"""Give SABRE the same virtual edges, calibrated channels and full-program scoring."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_block_bench import Entry
from dynamic_circuits.bus_block_reference import instances
from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_holdout import application
from dynamic_circuits.bus_parity import split
from dynamic_circuits.bus_programs import menu
from dynamic_circuits.bus_retime import evaluate, clifford_events, optimize
from dynamic_circuits.bus_routing import auxiliary_paths, route
from dynamic_circuits.bus_screen import screen
from dynamic_circuits.bus_screen_bench import MappedDevice, calibration, reconstruct
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks


PORTFOLIOS = ('virtual','disjoint','commute')


def matching(paths, rng):
    links = list(paths)
    rng.shuffle(links)
    blocked = set()
    for pair in links:
        if blocked.isdisjoint(paths[pair]):
            blocked.update(paths[pair])
            yield pair


def reorder(block, rng, index):
    circuit = block.before.copy()
    order = list(block.edges)
    if index % 2:
        rng.shuffle(order)
    else:
        order.sort(key=lambda edge:(edge[1]-edge[0],edge),reverse=index%4==0)
    for a,b in order:
        circuit.h(b)
        circuit.cx(a,b)
        circuit.h(b)
    circuit.compose(block.after,inplace=True)
    return circuit


@lru_cache(maxsize=1024)
def best_channel(choices, mode):
    if mode=='fast':
        return min(choices,key=lambda c:(c.trace.ready,-c.fidelity))
    if mode=='quality':
        return max(choices,key=lambda c:(c.fidelity,-c.trace.ready))
    return max(choices,key=lambda c:c.fidelity-.00001*c.trace.ready)


def augment(cal,placed,candidates,deadline,catalog,trials):
    # Each of the three route generators gets the same number of final
    # circuit proposals as one beam. Include both overlapping and disjoint
    # bypasses. The physical replay serializes any shared auxiliary wires.
    paths = auxiliary_paths(cal.graph)
    block = split(placed)
    rows = []
    for name in PORTFOLIOS:
        if name=='commute' and not block:
            continue
        rng = np.random.default_rng(781)
        for j in range(trials):
            query = reorder(block,rng,j) if name=='commute' else placed
            links = list(matching(paths,rng)) if name=='disjoint' else list(paths)
            circuit,perm = route(query,links,41+j)
            jobs = tasks(cal,circuit,paths,catalog,build_menu=menu)
            libraries = [options['combined'] for _,options in jobs if isinstance(options,dict)]
            mode = ('fast','quality','tradeoff')[j%3]
            choices = tuple(best_channel(tuple(options),mode) for options in libraries)
            ideal,events = clifford_events(circuit,jobs,choices,False)
            earliest = optimize(cal,ideal,events,False,FEEDBACK,'asap',True)[0]
            duration = int(earliest[-1])
            rows.append((name,len(choices),duration))
            if duration > deadline:
                continue
            f,t,_,_ = evaluate(cal,circuit,jobs,choices,False,FEEDBACK,scheme='log')
            if t!=duration:
                raise ValueError('inconsistent earliest completion')
            entry = Entry(name,41+j,circuit,perm,jobs,choices,(),f,t)
            candidates.setdefault(name,[]).append(entry)
    return len(rows),sum(t<=deadline for _,_,t in rows)


def run_device(job):
    number,device,label,stored,resume = job
    smoke = label=='smoke'
    external = next(iter(stored.values()))[0]['dataset']=='external'
    cal = MappedDevice(calibration(device)) if external else Calibration(device)
    original = {} if external else {name:qc for _,name,qc in instances(label)}
    catalog = {}
    trials,beam,repeats = (3,5,2) if smoke else (8,10,6)
    output = OUT/label/f'access_{device}.csv'
    rows = []
    if resume and output.exists():
        with output.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {(r['algorithm'],r['placement']) for r in rows}
    for i,((name,placement),entries) in enumerate(stored.items()):
        if (name,placement) in done:
            continue
        if external:
            family,seed = name.rsplit('_',1)
            source = application(family,int(seed))
        else:
            source = original[name]
        placed,initial,candidates,deadline = reconstruct(cal,source,entries,catalog,trials)
        start = perf_counter()
        attempts,feasible = augment(cal,placed,candidates,deadline,catalog,beam)
        search = perf_counter()-start
        seed = 6700000 + number*100000 + 1000*i
        batch = screen(cal,placed,initial,candidates,deadline,seed,repeats,extra=PORTFOLIOS)
        meta = entries[0]
        rows.extend(dict(device=device,dataset=meta['dataset'],group=meta['group'],algorithm=name,
                         placement=placement,attempts=attempts,feasible=feasible,extra_s=search,
                         repeats=repeats,**r) for r in batch)
        if i%6==5 or i==len(stored)-1:
            write_csv(output,rows)
            print(device,i+1,len(stored),flush=True)
    return rows


def run(label,resume):
    groups = defaultdict(lambda:defaultdict(list))
    for source in ('replay','external'):
        with (OUT/label/(source+'_screen.csv')).open(encoding='utf8') as stream:
            for r in csv.DictReader(stream):
                groups[r['device']][r['algorithm'],r['placement']].append(r)
    jobs = [(i,dev,label,group,resume) for i,(dev,group) in enumerate(groups.items())]
    workers = min(len(jobs),max(1,(os.cpu_count() or 1)//5),4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(run_device,jobs) for r in batch]
    write_csv(OUT/label/'access_screen.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    run(args.label,args.resume)
