"""Minimum-CX retention of adjacent parities on a rooted routing tree."""
from collections import defaultdict
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from .bus_coupling import pair


@dataclass(frozen=True)
class Frame:
    root: int
    initial: tuple
    gates: tuple
    savings: int
    intervals: int


def closure(weights,requires,forbidden):
    """A finite cut may include a gap only with all its prerequisites."""
    source = len(weights)
    sink = source+1
    infinity = sum(max(0,w) for w in weights)+1
    arcs = [(source,i,w) if w>0 else (i,sink,-w) for i,w in enumerate(weights) if w]
    arcs.extend((i,j,infinity) for i,j in requires)
    arcs.extend((i,sink,infinity) for i in forbidden)
    if infinity==1:
        return set()
    rows,cols,capacities = zip(*arcs,strict=True)
    graph = csr_matrix((capacities,(rows,cols)),shape=(sink+1,sink+1),dtype=np.int32)
    cut = maximum_flow(graph,source,sink)
    residual = graph-cut.flow
    residual.eliminate_zeros()
    chosen = set(map(int,breadth_first_order(residual,source,return_predecessors=False)))-{source}
    if sink in chosen or sum(weights[i] for i in chosen)!=infinity-1-cut.flow_value:
        raise RuntimeError('inconsistent closure objective')
    return chosen


class Retention:
    """Wire v stores x[v] XOR x[parent[v]] while its gap is retained."""
    def __init__(self,tree,root,actions,*,uniform=False):
        self.root = root
        self.parent = dict(nx.bfs_predecessors(tree,root))
        if len(self.parent)+1!=len(tree):
            for component in nx.connected_components(tree):
                if root not in component:
                    self.parent.update(nx.bfs_predecessors(tree,min(component,key=lambda x:abs(x-root))))
        self.children = defaultdict(list)
        sites = {}
        for child,parent in self.parent.items():
            self.children[parent].append(child)
            sites[pair(child,parent)] = child
        self.actions = actions
        self.targets = [sites.get((a,b)) for _,a,b in actions]
        self.uniform = uniform
        # Gap i ends just before event i on its edge. An extra terminal
        # gap per child allows cleanup at the final layer boundary.
        count = len(actions)
        current = {v:count+v for v in self.parent}
        self.after = [None]*count
        weights = [0]*(count+len(tree))
        for i in range(count-1,-1,-1):
            v = self.targets[i]
            if v is not None:
                self.after[i] = current[v]
                current[v] = i
                weights[i] = 2
        for i in current.values():
            if i<count:
                weights[i] = int(uniform)
            else:
                weights[i] = -2+int(uniform)
        self.first = current.copy()
        requires = set()
        forbidden = set()
        for i,(kind,a,b) in enumerate(actions):
            v = self.targets[i]
            if v is None:
                # A non-tree contact uses decoded endpoints and may not
                # invalidate any other live row that depends on them.
                for q in (a,b):
                    if q in current:
                        forbidden.add(current[q])
                    if kind!='cz':
                        forbidden.update(current[c] for c in self.children[q])
                continue
            p = self.parent[v]
            if p in current:
                # Changing the status of v requires x[p] in plain form.
                # When p stays encoded, v must persist on both sides.
                requires.add((current[p],i))
                requires.add((current[p],self.after[i]))
            if kind!='cz':
                # A swap preserves y[v]. XOR it into the parent and each
                # live child. Sibling rows would require nonlocal gates.
                for child in self.children[v]:
                    weights[current[child]] -= 1
                forbidden.update(current[c] for c in self.children[p] if c!=v)
            current[v] = self.after[i]
        self.weights = weights
        self.requires = requires
        self.forbidden = forbidden

    def emit(self,chosen):
        live = {v for v,i in self.first.items() if i in chosen}
        encode = tuple((self.parent[v],v) for v in reversed(self.parent) if v in live)
        gates = [] if self.uniform else list(encode)
        for i,(kind,a,b) in enumerate(self.actions):
            v = self.targets[i]
            if v is None:
                gates.append((a,b))
                if kind!='swap':
                    gates.append((b,))
                if kind!='cz':
                    gates.append((b,a))
                gates.append((a,b))
                continue
            p = self.parent[v]
            if v not in live:
                gates.append((p,v))
            if kind!='swap':
                gates.append((v,))
            if kind!='cz':
                gates.append((v,p))
                gates.extend((v,c) for c in self.children[v] if c in live)
            if self.after[i] not in chosen:
                gates.append((p,v))
                live.discard(v)
            else:
                live.add(v)
        gates.extend((self.parent[v],v) for v in self.parent if v in live)
        base = sum(2 if k=='cz' else 3 for k,_,_ in self.actions)
        saving = sum(self.weights[k] for k in chosen)
        if base-saving!=sum(len(gate)==2 for gate in gates):
            raise ValueError('incorrect retention cost')
        return Frame(self.root,encode if self.uniform else (),tuple(gates),saving,len(chosen))

    def solve(self):
        return self.emit(closure(self.weights,self.requires,self.forbidden))


def replay(frame,width,actions):
    """Compare the complete linear map and the ordered phase supports."""
    state = [1<<q for q in range(width)]
    expected = state.copy()
    interactions = []
    for name,a,b in actions:
        if name!='swap':
            interactions.append(expected[a]^expected[b])
        if name!='cz':
            expected[a],expected[b] = expected[b],expected[a]
    observed = []
    for gate in frame.initial+frame.gates:
        if len(gate)==2:
            a,b = gate
            state[b] ^= state[a]
        else:
            observed.append(state[gate[0]])
    if expected!=state or observed!=interactions:
        raise ValueError('parity synthesis changed the phase or linear map')
    return tuple(v.bit_length()-1 for v in state)
