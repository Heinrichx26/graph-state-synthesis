"""Combine truncated and edited trajectories with bounded layout re-embedding."""
from dataclasses import dataclass

from .bus_contact_scheduler import optimize
from .bus_coupling import pair
from .bus_embedding import Reassignment
from .bus_fast_edit import PackedEdits
from .bus_relabel import ExchangeEdits


@dataclass(frozen=True)
class Template:
    parent: str
    initial: tuple
    actions: tuple

    def variants(self):
        n = len(self.initial)
        indices = [self.initial.index(i) for i in range(n)]
        for kind,a,b in self.actions:
            if kind!='cz':
                indices[a],indices[b] = indices[b],indices[a]
        final = tuple(indices.index(i) for i in range(n))
        for tag,initial,actions in [('',self.initial,self.actions),('_back',final,self.actions[::-1])]:
            yield Template(self.parent+tag,initial,actions)
            layout = tuple(n-1-i for i in initial)
            mirrored = tuple((kind,n-1-b,n-1-a) for kind,a,b in actions)
            yield Template(self.parent+tag+'_mirror',layout,mirrored)


def schedule(prices,edges,name,initial,path):
    mapped = sorted(pair(initial[a],initial[b]) for a,b in edges)
    actions,_ = optimize(prices,mapped,path)
    return Template(name,tuple(initial),tuple(actions))


def search(prices,edges,parents,*,fast=False,reassign=True):
    engine = (PackedEdits if fast else ExchangeEdits)(prices.width,edges,prices.swaps)
    templates = {}
    def add(name,plan):
        key = plan.initial,plan.path
        if key not in templates:
            result = schedule(prices,edges,name,*key)
            if prices.rank(result.actions)[2]!=plan.cx:
                raise ValueError('inconsistent embedding objective')
            templates[key] = result

    for name,(initial,path) in parents.items():
        add('joint_'+name,engine.descend(initial,path))
    cap = 2000 if fast and prices.width>10 else 20000
    solver = Reassignment(prices.width,edges,prices.swaps,limit=cap)
    # The factorial embedding search runs only on short paths. Each
    # trajectory has an independent node cap, including unsuccessful ones.
    if reassign and prices.width<=14:
        seeds = list(solver.regular())
        for _,path in templates:
            start = solver.solve(path)
            if start is not None:
                seeds.append(start)
        for i,start in enumerate(seeds):
            add(f'layout{i}',start)
            add(f'repair{i}',solver.shorten(start))
    return list(templates.values()),solver.stats()
