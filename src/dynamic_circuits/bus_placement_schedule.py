"""Shared contact scheduling for source trajectories and optimized assignments."""
import ast
from collections import defaultdict
import csv
from time import perf_counter

from .bus_calibration import OUT
from .bus_contact_scheduler import optimize
from .bus_coupling import pair, schedules
from .bus_placement_exact import exact
from .bus_rotation import emit
from .run_bus import write_csv


def witnesses(label):
    records = {}
    results = []
    with (OUT/label/'placement.csv').open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            graph,width = row['graph'],int(row['width'])
            if row['method']!='aoqmap' or width>8 or graph in records:
                continue
            edges = ast.literal_eval(row['logical_edges'])
            path = ast.literal_eval(row['path'])
            initial = ast.literal_eval(row['initial'])
            start = perf_counter()
            info,solutions = exact(width,edges,[(a,a+1) for a in range(width-1)],initial,path)
            elapsed = perf_counter()-start
            results.append(dict(graph=graph,width=width,edges=edges,**info,seconds=elapsed,
                                witnesses=len(solutions),initial=solutions[0][0],path=solutions[0][1]))
            records[graph] = info['cx'],solutions
    write_csv(OUT/label/'placement_exact.csv',results)
    return records


def read_paths(label,device):
    records = defaultdict(list)
    for source in ('placement','tram'):
        with (OUT/label/f'{source}_{device}.csv').open(encoding='utf8') as stream:
            for row in csv.DictReader(stream):
                if row['method'] in ('joint','fixed','restart'):
                    records[row['graph']].append(row)
    return records


def refine(inputs,oracle,prices,edges,angle,mixer,record):
    stats = []
    def solve(name,parent,index,initial,path,expected,selection_s=0.):
        start = perf_counter()
        mapped = sorted(pair(initial[a],initial[b]) for a,b in edges)
        actions,info = optimize(prices,mapped,path)
        cost = prices.rank(actions)[2]
        if cost!=expected:
            raise ValueError('retiming changed primitive count')
        route = emit(name,index,actions,mapped,initial,angle,mixer)
        stats.append(info)
        record(name,parent,index,initial,route,path,perf_counter()-start+selection_s,macro=cost)
    for row in inputs:
        if edges!=ast.literal_eval(row['logical_edges']):
            raise ValueError('retiming different logical circuit')
        solve('scheduled_'+row['method'],row['parent'],int(row['trial']),ast.literal_eval(row['initial']),
              ast.literal_eval(row['path']),int(row['macro_cx']))
    if oracle:
        optimum,solutions = oracle
        start = perf_counter()
        ranks = {}
        for initial,path in solutions:
            mapped = sorted(pair(initial[a],initial[b]) for a,b in edges)
            choices = schedules(prices.width,path,mapped,prices.rotations)
            ranks[initial,path] = min(prices.rank(a) for a in choices)
            if ranks[initial,path][2]!=optimum:
                raise ValueError('optimal assignment replay mismatch')
        elapsed = perf_counter()-start
        for i,(initial,path) in enumerate(sorted(ranks,key=ranks.get)[:2]):
            solve('exact','exact',i,list(initial),path,optimum,elapsed if i==0 else 0.)
    return stats
