"""Frozen comparisons of commuting-layer compilers at the native circuit deadline."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault('RAYON_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_block_reference import instances, physical, references
from dynamic_circuits.bus_block_search import Network
from dynamic_circuits.bus_calibration import Calibration, OUT
from dynamic_circuits.bus_parity import cut_ranks, emit, equivalent, split
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import WIDTH, auxiliary_paths, operations, verify_permutation
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks


@dataclass
class Entry:
    name: str
    seed: int
    circuit: object
    permutation: list
    jobs: list
    choices: tuple
    actions: tuple
    fidelity: float
    ns: int

    def key(self):
        return self.fidelity, -self.ns


def scorer(net, cal):
    cache = {}

    def score(name, index, circuit, final, actions=()):
        jobs = tasks(cal,circuit,net.paths,net.catalog)
        choices = tuple(net.options[tuple(sorted(pair))] for gate,pair in operations(circuit)
                        if gate=='cx' and abs(pair[1]-pair[0])>1)
        key = (tuple((op.operation.name,tuple(op.operation.params),wires)
                     for op,(wires,_) in zip(circuit.data,jobs,strict=True)),choices)
        if key not in cache:
            cache[key] = evaluate(cal,circuit,jobs,choices,False,FEEDBACK,scheme='log')[:2]
        return Entry(name,index,circuit,final,jobs,choices,actions,*cache[key])

    return score


def compile_case(net, cal, placement, source, trials, beam, repeats, seed, *, screening=None):
    placed, baseline, perm, initial = physical(source,placement,trials)
    block = split(placed)
    structured = bool(block and block.edges)
    score = scorer(net,cal)
    t0 = perf_counter()
    native = score('native',0,baseline,perm)
    deadline = native.ns
    candidates = {'native':[native]}
    for name,index,circuit,final in references(placed,trials):
        candidates.setdefault(name,[]).append(score(name,index,circuit,final))
    baseline_time = perf_counter() - t0
    references_pool = [e for group in candidates.values() for e in group]
    reference = max((e for e in references_pool if e.ns <= deadline),key=Entry.key)
    stats = {'reference':(len(references_pool),baseline_time)}
    candidates['reference'] = references_pool
    if structured:
        for name,policy,factor in [('occupied',None,True), ('pairwise','combined',False),
                                   ('bell','bell',True), ('balanced','balanced',True),
                                   ('joint','combined',True)]:
            t0 = perf_counter()
            plans, expanded = net.search(block.edges,beam,policy=policy,factor=factor)
            entries = []
            for j,plan in enumerate(plans):
                circuit,final = emit(block,plan.operations,reverse_links=net.reverse)
                entries.append(score(name,j,circuit,final,plan.operations))
            candidates[name] = entries
            stats[name] = (expanded,perf_counter()-t0)
    if screening is not None:
        return screening(cal,placed,initial,candidates,deadline,seed,repeats)
    # Freeze the deployment decision before any thermal propagation.
    combined = [reference] + [e for method in ('occupied','pairwise','joint') for e in candidates.get(method,[])]
    selected = max((e for e in combined if e.ns <= deadline),key=Entry.key)
    candidates['selected'] = [selected]
    checks = {}
    rows = []
    for method, entries in candidates.items():
        feasible = [e for e in entries if e.ns <= deadline]
        entry = max(feasible,key=Entry.key) if feasible else min(entries,key=lambda e:e.ns)
        if id(entry) not in checks:
            equivalent(placed,entry.circuit,entry.permutation)
            f,t,_,_ = evaluate(cal,entry.circuit,entry.jobs,entry.choices,False,FEEDBACK,scheme='log',check=True)
            if abs(f-entry.fidelity)>1e-10 or t != entry.ns:
                raise ValueError('failed to reproduce program')
            checks[id(entry)] = dict(thermal=None,se=None,max_error=None,noise_seed=None,overlap=None)
        if method in ('reference','selected') and checks[id(entry)]['thermal'] is None:
            overlap = verify_permutation(placed,entry.circuit,entry.permutation)
            noise_seed = seed + (0 if method=='reference' else repeats)
            out = validate(cal,entry.circuit,entry.jobs,entry.choices,'log',repeats,noise_seed,False)
            checks[id(entry)] = dict(thermal=out['thermal'],se=out['se'],max_error=out['max_error'],
                                     noise_seed=noise_seed, overlap=overlap)
        expanded, seconds = stats.get(method,(None,None))
        links = len(entry.choices)
        gates = entry.circuit.count_ops().get('cx',0)-links + sum(c.cx for c in entry.choices)
        indices = []
        for (path,menu),choice in zip((j for j in entry.jobs if isinstance(j[1],dict)),entry.choices,strict=True):
            indices.append((path,menu['combined'].index(choice)))
        rows.append(dict(placement=placement,method=method,origin=entry.name,trial=entry.seed,
                         clifford_blocks=entry.circuit.metadata.get('clifford_blocks',False),
                         structured=structured,rank_sum=sum(cut_ranks(block.edges,WIDTH)) if structured else None,
                         deadline_ns=deadline,duration_ns=entry.ns,feasible=bool(feasible),
                         cx=gates,bridges=links,measurements=sum(c.measures for c in entry.choices),
                         parity_cx=sum(op[0]=='cx' for op in entry.actions),fused=sum(op[0]=='fused' for op in entry.actions),
                         twirled=entry.fidelity,**checks[id(entry)],trials=len(entries),expanded=expanded,
                         seconds=seconds,initial=initial,final=entry.permutation,actions=entry.actions,links=indices))
    return rows


def device_run(job):
    idx,device,label,source_list,resume = job
    smoke = label=='smoke'
    cal = Calibration(device)
    start = perf_counter()
    net = Network(cal,auxiliary_paths(cal.graph),{})
    prepared = perf_counter() - start
    trials,beam,repeats = (3,5,2) if smoke else (8,10,5)
    rows = []
    output = OUT/label/f'blocks_{device}.csv'
    if resume and output.exists():
        with output.open(encoding='utf8') as stream:
            rows = list(csv.DictReader(stream))
    done = {r['algorithm'] for r in rows}
    for i,(group,name,source) in enumerate(source_list):
        if name in done:
            continue
        for j,placement in enumerate(('pinned','free')):
            seed = 1880000 + 100000*idx + 100*i + 30*j
            batch = compile_case(net,cal,placement,source,trials,beam,repeats,seed)
            rows.extend(dict(device=device,group=group,algorithm=name,prepare_s=prepared,beam=beam,
                             repeats=repeats,**item) for item in batch)
        print(device,name,len(rows),flush=True)
        write_csv(output,rows)
    return rows


def run(label,resume=False):
    devices = ['Sherbrooke'] if label=='smoke' else ['Sherbrooke','Kyiv','Quebec']
    source_list = list(instances(label))
    jobs = [(i,device,label,source_list,resume) for i,device in enumerate(devices)]
    workers = min(len(jobs),max(1,(os.cpu_count() or 1)//6))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(device_run,jobs) for r in group]
    write_csv(OUT/label/'blocks.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.label,args.resume)
