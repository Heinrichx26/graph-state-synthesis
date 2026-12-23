"""Joint search over residual interactions, occupied paths and clean bypasses."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import nsmallest
from math import log
from statistics import median

from .bus_parity import cut_ranks, moves
from .bus_programs import menu
from .bus_routing import LINE


@dataclass(frozen=True)
class Candidate:
    operations: tuple
    ready: tuple
    loss: float
    estimate: float


@lru_cache(maxsize=32768)
def distance(edges):
    return sum(b-a-1 for a,b in edges)


class Network:
    def __init__(self, cal, paths, catalog, *, line=LINE, rotations=False):
        self.paths = paths
        self.width = len(line)
        self.rotations = rotations
        self.catalog = catalog
        self.prices = {}
        self.reverse = set()
        self.options = {}
        # Prices guide the beam. Use complete compiled circuits for selection.
        delays, risks = [], []
        for i,(a,b) in enumerate(zip(line,line[1:])):
            gates = cal.cx(a,b), cal.cx(b,a)
            direct, reverse = [(g.ns,-log(1-g.error)) for g in gates]
            delays.append(direct[0])
            risks.append(direct[1])
            for name,indices in [('cx',(0,)), ('swap',(0,1,0)), ('fused',(0,1)), ('cz',(0,))]:
                parts = [(direct,reverse)[k] for k in indices]
                if rotations and name in ('fused','cz'):
                    parts = [direct,reverse,direct] if name=='fused' else [direct,direct]
                elif name in ('fused','cz'):
                    for q in ((a,b) if name=='fused' else (b,b)):
                        gate = cal.site(q).h
                        parts.append((gate.ns,-log(1-gate.error)))
                self.prices[name,i,i+1] = (sum(p[0] for p in parts), sum(p[1] for p in parts), ())
            self.prices['cx',i+1,i] = (*reverse,())
        self.gate_ns = median(delays)
        self.risk = median(risks)
        self.idle = sum(.5/min(cal.site(q).t2_ns, 2*cal.site(q).t1_ns) + .25/cal.site(q).t1_ns for q in line)
        used = sorted({q for path in paths.values() for q in path[1:-1]})
        self.wires = self.width + len(used)
        self.aux = {q:self.width+i for i,q in enumerate(used)}
        for (a,b),path in paths.items():
            for physical in (path,path[::-1]):
                if physical not in catalog:
                    catalog[physical] = menu(cal,physical)

    def ports(self, policy):
        self.reverse.clear()
        self.options.clear()
        for (a,b),path in self.paths.items():
            options = []
            for physical in (path,path[::-1]):
                for choice in self.catalog[physical][policy]:
                    cost = -log(choice.fidelity)
                    priority = cost + self.idle * choice.trace.ready / 2
                    options.append((priority,physical,choice,cost))
            _,physical,choice,cost = min(options,key=lambda p:p[:2])
            if physical != path:
                self.reverse.add((a,b))
            self.options[a,b] = choice
            occupied = tuple(self.aux[q] for q in path[1:-1])
            self.prices['link',a,b] = (choice.trace.ready,cost,occupied)

    def extend(self, parent, operations, residual):
        free = list(parent.ready)
        loss = parent.loss
        for op in operations:
            _,a,b = op
            duration,risk,aux = self.prices[op]
            start = max(free[a],free[b])
            if aux:
                start = max(start,max(free[q] for q in aux))
                release = start + self.options[a,b].trace.released
                for q in aux:
                    free[q] = release
            free[a] = free[b] = start + duration
            loss += risk
        hint = loss + self.idle*max(free) + self.risk*distance(residual)
        return Candidate(parent.operations+operations,tuple(free),loss,hint)

    def priority(self, item):
        edges, state = item
        ranks = cut_ranks(edges,self.width)
        remaining = sum(ranks)
        congestion = max(a+b for a,b in zip((0,*ranks),(*ranks,0)))
        depth = max(max(state.ready), min(state.ready[:self.width])+self.gate_ns*congestion)
        return state.loss + self.idle*depth + self.risk*(remaining + .5*distance(edges))

    def search(self, edges, beam, *, policy=None, factor=True):
        if self.rotations and (factor or policy):
            raise ValueError('arbitrary ZZ angles require pairwise rotations on occupied wires')
        links = ()
        if policy:
            self.ports(policy)
            links = tuple(self.paths)
        # A decreasing number of pending edges makes the search acyclic.
        # The final output permutation is free. Reconstruct it during emission.
        buckets = [{} for _ in range(len(edges)+1)]
        buckets[-1][edges] = Candidate((),(0,)*self.wires,0.,0.)
        finished = {}
        expanded = 0
        for count in range(len(edges),0,-1):
            shortlist = nsmallest(4*beam,buckets[count].items(),key=lambda p:p[1].estimate)
            for current,state in nsmallest(beam,shortlist,key=self.priority):
                for residual,operations in moves(current, self.width, links, factor):
                    candidate = self.extend(state, operations, residual)
                    expanded += 1
                    if not residual:
                        finished[candidate.operations] = candidate
                        continue
                    dest = buckets[len(residual)]
                    incumbent = dest.get(residual)
                    if incumbent is None or candidate.estimate < incumbent.estimate:
                        dest[residual] = candidate
            buckets[count].clear()
        return nsmallest(beam,finished.values(),key=lambda p:p.estimate), expanded
