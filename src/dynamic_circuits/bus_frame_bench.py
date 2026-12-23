"""Compare parity retention and uniform-input simplification on frozen schedules."""
import ast
from collections import defaultdict
import csv
from dataclasses import dataclass
from time import perf_counter

import networkx as nx
from qiskit import QuantumCircuit

from .bus_calibration import OUT
from .bus_frames import Frame, Retention, replay
from .bus_parity import native
from .bus_rotation import Route


FAMILIES = ('peel','chain','edited_peel','edited_chain','arbitrary','retained','local')


def frozen_schedules(label,device):
    records = defaultdict(list)
    for source in ('scheduled','mapping'):
        with (OUT/label/f'{source}_{device}.csv').open(encoding='utf8') as stream:
            for row in csv.DictReader(stream):
                if row['method']!='exact':
                    records[row['graph']].append(row)
    return records


def simplify(gates,width):
    # A CX whose target is still an independent |+> acts as the identity.
    pristine = set(range(width))
    for gate in gates:
        if len(gate)==2 and gate[1] in pristine:
            continue
        pristine.difference_update(gate)
        yield gate


def circuit(width,gates,angle,mixer):
    result = QuantumCircuit(width)
    result.h(range(width))
    for gate in gates:
        if len(gate)==1:
            result.rz(angle,gate[0])
        else:
            result.cx(*gate)
    result.rx(mixer,range(width))
    return result


@dataclass(frozen=True)
class Candidate:
    parent: str
    initial: tuple
    actions: tuple
    frame: Frame
    gates: tuple
    rank: tuple


def estimate(prices,gates):
    ready = [0]*prices.width
    risk = 0.
    cx = 0
    for gate in gates:
        if len(gate)==2:
            a,b = gate
            duration,loss = prices.rotations[min(a,b),max(a,b)]
            ready[a] = ready[b] = max(ready[a],ready[b])+duration//2
            risk += loss/2
            cx += 1
    delay = max(ready)
    return risk+prices.idle*delay,delay,cx


def search(prices,plans,family):
    width = prices.width
    tree = nx.path_graph(width)
    # A single chain has a root at either end. The optimized models can
    # also orient each half toward an interior root.
    roots = (0,width-1) if family=='chain' else range(width)
    unique = {}
    for parent,initial,actions in plans:
        for root in roots:
            program = Retention(tree,root,actions,uniform=family!='arbitrary')
            if family=='peel':
                frame = program.emit(set())
            elif family=='chain':
                # Keep every row live throughout, including unused rows.
                frame = program.emit(set(range(len(program.weights))))
            elif family=='local':
                # Restrict the live basis to small connected components.
                # A missing tree edge uses the ordinary decoded macro.
                segment = nx.Graph(tree)
                segment.remove_edges_from((v,v+1) for v in range(root%3,width-1,3))
                program = Retention(segment,root,actions,uniform=True)
                frame = program.solve()
            else:
                frame = program.solve()
            gates = frame.gates if family=='arbitrary' else tuple(simplify(frame.gates,width))
            key = initial,gates
            if key not in unique:
                unique[key] = Candidate(parent,initial,actions,frame,gates,estimate(prices,gates))
    return list(unique.values())


def shortlist(candidates,limit):
    selected = []
    for metric in (0,1,2):
        choice = min(candidates,key=lambda c:(c.rank[metric],c.rank))
        if choice not in selected:
            selected.append(choice)
    for choice in sorted(candidates,key=lambda c:c.rank):
        if len(selected)>=limit:
            break
        if choice not in selected:
            selected.append(choice)
    return selected[:limit]


def schedules(inputs,edges):
    plans = {}
    for row in inputs:
        if ast.literal_eval(row['logical_edges'])!=edges:
            raise ValueError('mismatched interaction graph')
        initial = tuple(ast.literal_eval(row['initial']))
        actions = tuple(ast.literal_eval(row['actions']))
        parent = row['method']+'_'+row['parent']+'_'+str(row['trial'])
        plans.setdefault((initial,actions),parent)
    return [(parent,initial,actions) for (initial,actions),parent in plans.items()]


def benchmark(inputs,prices,edges,angle,mixer,record,limit=3):
    stats = []
    width = prices.width
    plans = schedules(inputs,edges)
    references = schedules([r for r in inputs if r['method']!='scheduled_joint'],edges)
    edited = schedules([r for r in inputs if r['method']=='scheduled_joint'],edges)
    for family in FAMILIES:
        start = perf_counter()
        if family.startswith('edited_'):
            inputs_for_method = edited
        elif family in ('peel','chain'):
            inputs_for_method = references
        else:
            inputs_for_method = plans
        options = search(prices,inputs_for_method,family.removeprefix('edited_'))
        selected = shortlist(options,limit)
        search_s = perf_counter()-start
        for i,c in enumerate(selected):
            start = perf_counter()
            frame = c.frame
            tokens = replay(frame,width,c.actions)
            final = [tokens.index(q) for q in c.initial]
            original = frame.initial+frame.gates
            witness = circuit(width,original,angle,mixer)
            compiled = native(circuit(width,c.gates,angle,mixer))
            route = Route(family,i,c.actions,compiled,final)
            symbolic = Route(family,i,c.actions,witness,final)
            path = tuple((a,b) for k,a,b in c.actions if k!='cz')
            record(family,c.parent,i,c.initial,route,path,perf_counter()-start+(search_s if not i else 0.),
                   macro=c.rank[2],symbolic=symbolic,zero_input=family!='arbitrary')
            stats.append(dict(root=frame.root,options=len(options),templates=len(inputs_for_method),
                              savings=frame.savings,retentions=frame.intervals,encoding=frame.initial,
                              dropped=len(frame.gates)-len(c.gates),primitive=c.gates,search_s=search_s))
    return stats
