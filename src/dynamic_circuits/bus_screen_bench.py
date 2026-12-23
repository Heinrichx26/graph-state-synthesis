"""Repeat program selection on saved routes and unseen circuits on other devices."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import os
from pathlib import Path
import sys
from time import perf_counter

import networkx as nx
from qiskit import QuantumCircuit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_block_bench import Entry, compile_case
from dynamic_circuits.bus_block_reference import instances, references
from dynamic_circuits.bus_block_search import Network
from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_holdout import application
from dynamic_circuits.bus_new_devices import calibration, acquire
from dynamic_circuits.bus_parity import emit, split
from dynamic_circuits.bus_programs import menu
from dynamic_circuits.bus_routing import LINE, WIDTH, auxiliary_paths
from dynamic_circuits.bus_screen import screen
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.run_bus_applications import tasks


EXTERNAL = ('Chicago','Phoenix','Boston','Kingston','Pittsburgh','Aachen','Brussels','Strasbourg')


class MappedDevice:
    """Map the physical chain bijectively to the simulator's data-wire labels."""
    def __init__(self,hardware):
        self.hardware = hardware
        self.name = hardware.name
        graph = hardware.graph
        starts = [q for q in sorted(graph) if all(graph.has_edge(j,j+1) for j in range(q,q+WIDTH-1))]
        if starts:
            first = LINE[0] if LINE[0] in starts else starts[0]
            self.chain = tuple(range(first,first+WIDTH))
        else:
            self.chain = next(hardware.paths(WIDTH-1,1,88066))
        mapping = dict(zip(self.chain,LINE,strict=True))
        mapping.update(zip(sorted(set(LINE)-set(self.chain)),sorted(set(self.chain)-set(LINE)),strict=True))
        self.physical = {label:q for q,label in mapping.items()}
        self.graph = nx.relabel_nodes(graph,mapping)
        if len(self.graph) != len(graph):
            raise ValueError('wire relabeling collision')

    def wire(self,q):
        return self.physical.get(q,q)

    def site(self,q):
        return self.hardware.site(self.wire(q))

    def cx(self,a,b):
        return self.hardware.cx(self.wire(a),self.wire(b))

    def bus(self,path):
        return replace(self.hardware.bus(tuple(map(self.wire,path))),physical=path)


def reconstruct(cal,source,rows,catalog,trials):
    initial = ast.literal_eval(rows[0]['initial'])
    placed = QuantumCircuit(WIDTH).compose(source,initial)
    block = split(placed)
    paths = auxiliary_paths(cal.graph)
    stock = None
    candidates = {}
    for r in rows:
        name = r['method']
        if r.get('feasible','True')!='True' or name in ('selected','reference'):
            continue
        index = int(r['trial'])
        actions = ast.literal_eval(r['actions'])
        links = ast.literal_eval(r['links'])
        if actions:
            reverse = {(LINE.index(p[-1]),LINE.index(p[0])) for p,_ in links if p[0]>p[-1]}
            qc,final = emit(block,actions,reverse_links=reverse)
        elif name=='native':
            # Recover the exact native seed for the common input placement.
            from dynamic_circuits.bus_block_reference import physical
            _,qc,final,layout = physical(source,r['placement'],trials)
            if initial!=layout:
                raise ValueError('input placement changed')
        else:
            if stock is None:
                stock = {(n,k):(qc,p) for n,k,qc,p in references(placed,trials)}
            qc,final = stock[name,index]
        if final!=ast.literal_eval(r['final']):
            raise ValueError('output permutation changed')
        jobs = tasks(cal,qc,paths,catalog,build_menu=menu)
        actual_paths = [path for path,choices in jobs if isinstance(choices,dict)]
        if actual_paths != [p for p,_ in links]:
            raise ValueError('link order changed')
        choices = tuple(catalog[p]['combined'][k] for p,k in links)
        candidates[name] = [Entry(name,index,qc,final,jobs,choices,actions,float(r['twirled']),int(r['duration_ns']))]
    return placed,initial,candidates,int(rows[0]['deadline_ns'])


def run_device(job):
    number,name,label,external,sources,stored,resume = job
    group = 'external' if external else 'replay'
    output = OUT/label/f'screen_{name}.csv'
    records = []
    if resume and output.exists():
        with output.open(encoding='utf8') as handle:
            records = list(csv.DictReader(handle))
    done = {row['algorithm'] for row in records}
    if len(done)==len(sources):
        return records
    smoke = label=='smoke'
    trials,beam,repeats = (3,5,2) if smoke else (8,10,6)
    start = perf_counter()
    catalog = {}
    if external:
        cal = MappedDevice(calibration(name))
        net = Network(cal,auxiliary_paths(cal.graph),catalog)
    else:
        cal = Calibration(name)
    setup = perf_counter()-start
    for i,(source_group,algorithm,source) in enumerate(sources):
        if algorithm in done:
            continue
        for j,placement in enumerate(('pinned','free')):
            seed = 3020000+number*100000+i*2000+j*900
            if external:
                batch = compile_case(net,cal,placement,source,trials,beam,repeats,seed,screening=screen)
            else:
                old = stored[algorithm,placement]
                case = reconstruct(cal,source,old,catalog,trials)
                batch = screen(cal,*case,seed,repeats)
            records.extend(dict(dataset=group,group=source_group,device=name,chain=cal.chain if external else LINE,
                                algorithm=algorithm,placement=placement,repeats=repeats,setup_s=setup,**r) for r in batch)
        write_csv(output,records)
        print(name,algorithm,len(records),flush=True)
    return records


def run(label,external,resume):
    smoke = label=='smoke'
    if external:
        acquire()
        root = Path(os.environ.get('TEMP',''))/'tc_mqt23'
        if root.exists():
            sys.path.insert(0,str(root))
        seeds = [601] if smoke else [611,612]
        sources = [('external',f'{family}_{i}',application(family,i)) for i in seeds
                   for family in ('bv','graph2','graph4')]
        devices = ['Boston','Chicago'] if smoke else EXTERNAL
    else:
        sources = list(instances(label))
        devices = ['Sherbrooke'] if smoke else ['Sherbrooke','Kyiv','Quebec']
    stored = defaultdict(lambda:defaultdict(list))
    if not external:
        with (OUT/label/'blocks.csv').open(encoding='utf8') as handle:
            for r in csv.DictReader(handle):
                stored[r['device']][r['algorithm'],r['placement']].append(r)
    jobs = [(i+(3 if external else 0),name,label,external,sources,stored[name],resume) for i,name in enumerate(devices)]
    workers = min(len(jobs),max(1,(os.cpu_count() or 1)//6),4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(run_device,jobs) for r in batch]
    write_csv(OUT/label/('external_screen.csv' if external else 'replay_screen.csv'),rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    parser.add_argument('--external',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    run(args.label,args.external,args.resume)
