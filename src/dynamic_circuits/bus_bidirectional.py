"""Shared line primitives for bidirectional CX routers on decomposed ZZ gates."""
from dataclasses import dataclass

import numpy as np
from numba import njit

from .bus_coupling import pair


@dataclass(frozen=True)
class Traversal:
    initial: tuple
    actions: tuple
    depth: int
    exchanges: int


def layers(order,width):
    available = [0]*width
    result = []
    for a,b in order:
        current = max(available[a],available[b])+1
        result.append(current)
        available[a] = available[b] = current
    return np.asarray(result)


@njit(cache=True)
def executable(edges,position):
    # The two CXs of each RZZ are consecutive on both operands. If the
    # first can execute, its local RZ and second CX can execute as well.
    blocked = np.zeros(len(position),dtype=np.bool_)
    accepted = np.zeros(len(edges),dtype=np.bool_)
    for index in range(len(edges)):
        a,b = edges[index]
        if not blocked[a] and not blocked[b] and abs(position[a]-position[b])==1:
            accepted[index] = True
        else:
            blocked[a] = True
            blocked[b] = True
    return accepted


@njit(cache=True)
def gate_counts(edges,proposals):
    scores = np.empty(len(proposals),dtype=np.int64)
    for i in range(len(proposals)):
        scores[i] = 2*executable(edges,proposals[i]).sum()
    return scores


def candidates(position,sites,steps):
    # Positions index logical qubits. Apply a physical permutation by
    # composing the corresponding row with the entire current placement.
    width = len(position)
    sites = set(sites)
    allowed = [i for i in range(width-1) if i in sites or i+1 in sites]
    sequences = [(a,) for a in allowed]
    if steps==2:
        sequences += [(a,b) for a in allowed for b in allowed if a!=b]
    swaps = np.tile(np.arange(width),(len(sequences),1))
    rows = np.arange(len(sequences))
    # Column swaps compose on the right. Build the map from old sites
    # to new sites in reverse order for overlapping physical exchanges.
    for column in reversed(range(steps)):
        active = rows if not column else rows[len(allowed):]
        indices = np.array([sequences[i][column] for i in active],dtype=int)
        swaps[active,indices],swaps[active,indices+1] = swaps[active,indices+1],swaps[active,indices]
    return sequences,swaps[:,position]


def progress(remaining,position,front):
    a,b = min(remaining[front],key=lambda p:abs(position[p[0]]-position[p[1]]))
    i,j = pair(int(position[a]),int(position[b]))
    return i,j-1


def fuse(actions,width):
    # Adaptive SWAP direction cancels the preceding CX when the last
    # interaction is shared. Disjoint intermediate operations commute.
    last = [-1]*width
    result = []
    for kind,a,b in actions:
        if kind=='swap' and last[a]>=0 and last[a]==last[b] and result[last[a]][0]=='cz':
            result[last[a]] = None
            kind = 'fused'
        last[a] = last[b] = len(result)
        result.append((kind,a,b))
    return tuple(r for r in result if r)


def traverse(start,order,choose,reverse,allow_fusion):
    width = len(start)
    remaining = np.asarray(order,dtype=np.int64)
    position = np.array(start,dtype=np.int64)
    occupants = list(np.argsort(position))
    depth = np.ones(width,dtype=int)
    decay = np.ones(width)
    last = np.arange(width)-width
    actions = []
    swaps = 0
    while len(remaining):
        accepted = executable(remaining,position)
        for i,j in remaining[accepted]:
            a,b = pair(int(position[i]),int(position[j]))
            actions.append(('cz',a,b))
            depth[a] = depth[b] = max(depth[a],depth[b])+3
            last[a] = last[b] = len(actions)
        remaining = remaining[~accepted]
        if not len(remaining):
            break
        sequence = choose(remaining,position,depth,decay,last)
        for a in sequence:
            b = a+1
            u,v = occupants[a],occupants[b]
            occupants[a],occupants[b] = v,u
            position[u],position[v] = b,a
            actions.append(('swap',a,b))
            depth[a] = depth[b] = max(depth[a],depth[b])+3
            last[a] = last[b] = len(actions)
            decay[[a,b]] += .001
            swaps += 1
        if swaps>width*len(order):
            raise ValueError('routing failed to progress')
    end = tuple(map(int,position))
    if reverse:
        actions.reverse()
    if allow_fusion:
        actions = fuse(actions,width)
    # Measure physical depth again after adaptive cancellation.
    depth[:] = 1
    for kind,a,b in actions:
        depth[a] = depth[b] = max(depth[a],depth[b])+3+int(kind=='fused')
    return Traversal(end if reverse else tuple(start),tuple(actions),int(depth.max()),swaps),end


def passes(initial,order,choose,count,*,allow_fusion=False):
    for i in range(count):
        reverse = i%2==1
        plan,initial = traverse(initial,order[::-1] if reverse else order,choose,reverse,allow_fusion)
        yield plan
