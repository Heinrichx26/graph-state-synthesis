"""Free-input routing on common device paths, including uncensored literature circuits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import atan, pi, sqrt
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault('RAYON_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np

from dynamic_circuits.bus_annealed_swap import annealed_swap, DIGESTS, load_module
from dynamic_circuits.bus_aoqmap import aoqmap
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_coupling import Prices, pair, schedules
from dynamic_circuits.bus_frame_bench import benchmark, frozen_schedules
from dynamic_circuits.bus_holdout import fidelity_path
from dynamic_circuits.bus_mapping_bench import comparisons
from dynamic_circuits.bus_maxcut import placed_workload
from dynamic_circuits.bus_meeting import ideal_cut, verify_phase
from dynamic_circuits.bus_new_devices import calibration, DIRECTORY
from dynamic_circuits.bus_placement_schedule import read_paths, refine, witnesses
from dynamic_circuits.bus_readout import readout_cut
from dynamic_circuits.bus_readout_bench import simulate_readout, site_errors
from dynamic_circuits.bus_relabel import ExchangeEdits
from dynamic_circuits.bus_rotation import Route, emit
from dynamic_circuits.bus_rotation_bench import evaluate, validate
from dynamic_circuits.bus_rotation_thermal import output_moments
from dynamic_circuits.bus_routing import operations
from dynamic_circuits.bus_screen_bench import EXTERNAL
from dynamic_circuits.bus_tram import candidates as tram_candidates
from dynamic_circuits.run_bus import write_csv


SOURCES = ('native','annealed','aoqmap')


def workloads(smoke):
    usual = pi/8,atan(1/sqrt(2))
    shifted = .32,.51
    if smoke:
        yield 'cubic6',nx.random_regular_graph(3,6,seed=1801),usual,1801
        yield 'quartic12',nx.random_regular_graph(4,12,seed=1802),shifted,1802
        yield 'cubic24',nx.random_regular_graph(3,24,seed=1803),usual,1803
        return
    for width in (6,8,14,24,32):
        seed = 1900+width
        yield 'cubic'+str(width),nx.random_regular_graph(3,width,seed=seed),usual,seed
    yield 'quartic12',nx.random_regular_graph(4,12,seed=1951),shifted,1951
    yield 'quintic10',nx.random_regular_graph(5,10,seed=1952),shifted,1952
    yield 'grid3x8',nx.grid_2d_graph(3,8),shifted,1953


def sabre(width,edges,angles,seed):
    workload = placed_workload(width,seed,include_route=True,graph_edges=edges,angles=angles)
    source,_,native,initial,final,angle,mixer,routed = workload
    path = tuple(pair(*edge) for gate,edge in operations(routed) if gate=='swap')
    return source,angle,mixer,(initial,Route('native',0,(),native,final),path)


def schedule(name,initial,path,prices,original,angle,mixer):
    mapped = sorted(pair(initial[a],initial[b]) for a,b in original)
    choices = schedules(prices.width,path,mapped,prices.rotations)
    actions = min(choices,key=prices.rank)
    return emit(name,0,actions,mapped,initial,angle,mixer),prices.rank(actions)[2]


def run_case(cal,physical,errors,graph,angles,seed,smoke,*,tram=False,retime=None,controls=False,frames=None,
             refinement=None):
    width = len(physical)
    graph = nx.convert_node_labels_to_integers(graph,ordering='sorted')
    edges = sorted(pair(a,b) for a,b in graph.edges)
    links = [(i,i+1) for i in range(width-1)]
    prices = Prices(cal,physical,links)
    rates = errors[list(physical)]
    mean = rates.mean(axis=1)
    bias = rates[:,1]-rates[:,0]
    start = perf_counter()
    source,angle,mixer,native = sabre(width,edges,angles,seed)
    baseline_s = perf_counter()-start
    ideal = ideal_cut(edges,angle,mixer)
    output = []
    saved = {}

    def record(method,parent,index,initial,route,path,compiler_s,*,macro=None,plan=None,
               symbolic=None,zero_input=False):
        start = perf_counter()
        initial = list(initial)
        verify_phase(symbolic or route,edges,initial,angle,mixer)
        # Retain a full score even when a schedule misses the native deadline.
        key = tuple(initial),tuple(route.final),tuple(operations(route.circuit))
        if key in saved and route.circuit==saved[key][0]:
            values = saved[key][1]
        else:
            info,args = evaluate(cal,physical,route,edges,ideal,None)
            # The separate parity synthesis suite compares the unital model
            # at every size and the full relaxation model through 12 sites.
            thermal = frames is None or width<=12
            if thermal:
                singles,pairs = output_moments(cal,physical,*args)
                cut = readout_cut(args[0],singles,pairs,mean)
                measured = cut.evaluate(bias)
            evaluation_s = perf_counter()-start
            validation = validate(cal,physical,source,initial,route,info,args,zero_input=zero_input,
                                  relaxation=thermal)
            if thermal and abs(validation['thermal']-(.5-.5*np.mean(pairs)))>1e-9:
                raise ValueError('inconsistent mean and individual pair moments')
            aer = simulate_readout(cal,physical,args,rates) if width==6 else None
            if aer is not None and abs(aer-measured)>1e-9:
                raise ValueError('asymmetric readout mismatch')
            values = dict(**info,**validation,edges=args[0],singles=singles if thermal else None,
                          pairs=pairs if thermal else None,symmetric=cut.offset if thermal else None,
                          asymmetric=measured if thermal else None,aer_readout=aer,evaluation_s=evaluation_s)
            saved[key] = route.circuit,values
        output.append(dict(method=method,parent=parent,trial=index,initial=initial,final=route.final,
                           path=path,actions=route.actions,macro_cx=macro,compiler_s=compiler_s,
                           deletions=plan.edits if plan else 0,relabels=plan.relabels if plan else 0,**values))

    if retime is not None or controls or frames is not None or refinement is not None:
        if refinement is not None:
            stats = refinement(prices,edges,angle,mixer,record)
        elif frames is not None:
            stats = benchmark(frames,prices,edges,angle,mixer,record)
        elif controls:
            stats = comparisons(prices,edges,angle,mixer,seed,record)
        else:
            stats = refine(*retime,prices,edges,angle,mixer,record)
        for row,info in zip(output,stats,strict=True):
            row.update(info)
        return dict(width=width,seed=seed,physical=physical,logical_edges=edges,angle=angle,mixer=mixer,
                    ideal=ideal,mean=mean.tolist(),bias=bias.tolist()),output
    if tram:
        start = perf_counter()
        choices = []
        for i,initial,actions,escapes in tram_candidates(cal,physical,prices,edges,seed):
            choices.append((prices.rank(actions),i,initial,actions,escapes))
        search_s = perf_counter()-start
        _,index,initial,actions,escapes = min(choices)
        start = perf_counter()
        path = tuple((a,b) for name,a,b in actions if name=='swap')
        mapped = sorted(pair(initial[a],initial[b]) for a,b in edges)
        route = emit('tram',index,actions,mapped,initial,angle,mixer)
        record('tram','tram',index,initial,route,path,search_s+perf_counter()-start)
        start = perf_counter()
        fixed,macro = schedule('fixed',initial,path,prices,edges,angle,mixer)
        record('fixed','tram',index,initial,fixed,path,perf_counter()-start,macro=macro)
        start = perf_counter()
        engine = ExchangeEdits(width,edges,prices.swaps)
        plan = engine.descend(initial,path)
        route,cost = schedule('joint',list(plan.initial),plan.path,prices,edges,angle,mixer)
        if cost!=plan.cx or cost>macro:
            raise ValueError('incorrect TRAM exchange count')
        record('joint','tram',index,plan.initial,route,plan.path,perf_counter()-start,macro=cost,plan=plan)
        return dict(width=width,seed=seed,physical=physical,logical_edges=edges,angle=angle,mixer=mixer,
                    ideal=ideal,mean=mean.tolist(),bias=bias.tolist(),escapes=escapes,
                    trials=len(choices),cyclic_trials=sum(t[-1]>0 for t in choices)),output
    parents = {'native':native}
    record('native','native',0,*native,baseline_s)
    start = perf_counter()
    initial,route,path,score = annealed_swap(width,edges,angle,mixer,seed)
    parents['annealed'] = initial,route,path
    record('annealed','annealed',0,initial,route,path,perf_counter()-start)
    start = perf_counter()
    initial,route,path,orders = aoqmap(width,edges,angle,mixer,seed)
    parents['aoqmap'] = initial,route,path
    record('aoqmap','aoqmap',0,initial,route,path,perf_counter()-start)
    start = perf_counter()
    engine = ExchangeEdits(width,edges,prices.swaps)
    setup_s = perf_counter()-start
    for name,(initial,_,path) in parents.items():
        start = perf_counter()
        fixed,macro = schedule('fixed',initial,path,prices,edges,angle,mixer)
        record('fixed',name,0,initial,fixed,path,perf_counter()-start,macro=macro)
        for kind in ('deletion','joint'):
            start = perf_counter()
            plan = engine.descend(initial,path,allow_relabel=kind=='joint')
            route,cost = schedule(kind,list(plan.initial),plan.path,prices,edges,angle,mixer)
            if cost!=plan.cx or cost>macro:
                raise ValueError('inconsistent exchange and fusion count')
            record(kind,name,0,plan.initial,route,plan.path,perf_counter()-start,macro=cost,plan=plan)
    # Independent extra placements go only to the control. The two search
    # variants above see just the three original trajectories.
    for index in range(2 if smoke else 6):
        start = perf_counter()
        _,_,_,(initial,_,path) = sabre(width,edges,angles,seed+10000+index)
        route,macro = schedule('restart',initial,path,prices,edges,angle,mixer)
        record('restart','sabre',index,initial,route,path,perf_counter()-start,macro=macro)
    return dict(width=width,seed=seed,physical=physical,logical_edges=edges,angle=angle,mixer=mixer,
                ideal=ideal,mean=mean.tolist(),bias=bias.tolist(),deadline_ns=output[0]['duration_ns'],
                aoqmap_orders=orders,annealing_score=score,setup_s=setup_s),output


def device_job(job):
    device,label,resume,mode,oracle = job
    smoke = label=='smoke'
    cal = calibration(device)
    errors = site_errors(device,True)
    props = json.loads((DIRECTORY/('props_'+device.lower()+'.json')).read_text(encoding='utf8'))
    path = OUT/label/f'{mode}_{device}.csv'
    output = []
    if resume and path.exists():
        with path.open(encoding='utf8') as stream:
            output = list(csv.DictReader(stream))
    done = {r['graph'] for r in output}
    frozen = read_paths(label,device) if mode=='scheduled' else None
    compiled = frozen_schedules(label,device) if mode=='retention' else None
    for name,graph,angles,seed in workloads(smoke):
        if name in done:
            continue
        physical = fidelity_path(cal,len(graph),props)
        retime = (frozen[name],oracle.get(name)) if frozen is not None else None
        meta,rows = run_case(cal,physical,errors,graph,angles,seed,smoke,tram=mode=='tram',retime=retime,
                             controls=mode=='mapping',frames=compiled[name] if compiled is not None else None)
        output.extend(dict(device=device,graph=name,**meta,**r) for r in rows)
        write_csv(path,output)
        feasible = [r for r in rows if r['duration_ns']<=meta.get('deadline_ns',float('inf'))]
        metric = 'predicted' if mode=='retention' else 'symmetric'
        print(device,name,len(feasible),max(feasible,key=lambda r:r[metric])['method'],flush=True)
    return output


def run(label,resume,mode):
    if mode=='placement':
        for name in DIGESTS:
            load_module(name)
    devices = ('Boston',) if label=='smoke' else EXTERNAL
    oracle = witnesses(label) if mode=='scheduled' else {}
    jobs = [(name,label,resume,mode,oracle) for name in devices]
    workers = min(len(jobs),4,max(1,(os.cpu_count() or 1)//5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(device_job,jobs) for r in batch]
    write_csv(OUT/label/(mode+'.csv'),rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--mode',choices=['placement','tram','scheduled','mapping','retention'],default='placement')
    args = parser.parse_args()
    run(args.label,args.resume,args.mode)
