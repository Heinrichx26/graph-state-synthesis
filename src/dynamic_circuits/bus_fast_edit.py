"""Packed incidence rows for the exchange-and-transposition neighborhood."""
import numpy as np
from numba import njit

from .bus_embedding import cardinality, masks
from .bus_relabel import Placement


@njit(cache=True)
def transpose_row(row,a,b):
    if ((row>>a)^(row>>b))&1:
        return row^((1<<a)|(1<<b))
    return row


@njit(cache=True)
def best_repair(target,seen,crossed,misses,unused,allow_relabel):
    n = len(target)
    missing = 0
    residual = 0
    for i in range(n):
        misses[i] = cardinality(target[i]&~seen[i])
        unused[i] = cardinality(target[i]&~crossed[i])
        missing += misses[i]
        residual += unused[i]
    missing //= 2
    residual //= 2
    best = n*n if missing else residual
    left = right = -1
    if not allow_relabel or best==0:
        return best,left,right
    # Unchanged edges must all be covered. After exchanging i and j,
    # only their two incident lists need a new feasibility and cost test.
    for i in range(n):
        for j in range(i+1,n):
            if misses[i]+misses[j]!=missing or (target[i]&~seen[i])&(1<<j):
                continue
            new_i = target[j]&~(1<<i)
            new_j = target[i]&~(1<<j)
            if (new_i&~seen[i]) or (new_j&~seen[j]):
                continue
            common = ((target[i]&~crossed[i])>>j)&1
            cost = residual-unused[i]-unused[j]+2*common
            cost += cardinality(new_i&~crossed[i])+cardinality(new_j&~crossed[j])
            if cost<best:
                best,left,right = cost,i,j
    return best,left,right


@njit(cache=True)
def best_step(target,links,initial,path,prices,allow_relabel):
    n = len(initial)
    size = len(path)
    tokens = np.argsort(initial)
    contacts = np.zeros((size+1,n),dtype=np.int64)
    suffix = np.zeros_like(contacts)
    crossings = np.zeros_like(contacts)
    labels = np.empty((size,2),dtype=np.int64)
    for t in range(size+1):
        for i,j in links:
            a,b = tokens[i],tokens[j]
            contacts[t,a] |= 1<<b
            contacts[t,b] |= 1<<a
        if t<size:
            u,v = path[t]
            labels[t,0],labels[t,1] = tokens[u],tokens[v]
            tokens[u],tokens[v] = tokens[v],tokens[u]
    for t in range(size-1,-1,-1):
        a,b = labels[t]
        for i in range(n):
            suffix[t,i] = suffix[t+1,i]|contacts[t+1,i]
            crossings[t,i] = crossings[t+1,i]
        crossings[t,a] |= 1<<b
        crossings[t,b] |= 1<<a
    unpaired = 0
    for i in range(n):
        if target[i]&~(contacts[0,i]|suffix[0,i]):
            raise ValueError('missing interaction')
        unpaired += cardinality(target[i]&~crossings[0,i])
    unpaired //= 2
    prefix = np.zeros(n,dtype=np.int64)
    used = np.zeros_like(prefix)
    seen = np.empty_like(prefix)
    crossed = np.empty_like(prefix)
    misses = np.empty_like(prefix)
    unused = np.empty_like(prefix)
    best = (n*n,0.,0.,True)
    index = left = right = -1
    for t in range(size):
        a,b = labels[t]
        for i in range(n):
            prefix[i] |= contacts[t,i]
            src = b if i==a else a if i==b else i
            seen[i] = prefix[i]|transpose_row(suffix[t,src],a,b)
            crossed[i] = used[i]|transpose_row(crossings[t+1,src],a,b)
        used[a] |= 1<<b
        used[b] |= 1<<a
        loss,x,y = best_repair(target,seen,crossed,misses,unused,allow_relabel)
        key = (loss,-prices[t,1],-prices[t,0],x>=0)
        if loss<n*n and key<best:
            best = key
            index,left,right = t,x,y
    return unpaired,index,left,right,best[0]


class PackedEdits:
    def __init__(self,width,edges,prices):
        if not 1<width<=62:
            raise ValueError('unsupported mask width')
        self.target = masks(width,edges)
        self.links = np.asarray(list(prices),dtype=np.int64)
        self.prices = prices

    def descend(self,initial,path,*,allow_relabel=True):
        placement = np.array(initial,dtype=np.int64)
        path = tuple(path)
        moves = np.asarray(path,dtype=np.int64).reshape(-1,2)
        prices = np.asarray([self.prices[p] for p in path],dtype=float).reshape(-1,2)
        edits = relabels = 0
        while True:
            before,index,a,b,after = best_step(self.target,self.links,placement,moves,prices,allow_relabel)
            if index<0 or 2*(after-before)>=3:
                return Placement(tuple(map(int,placement)),path,before,edits,relabels)
            if a>=0:
                placement[a],placement[b] = placement[b],placement[a]
                relabels += 1
            path = path[:index]+path[index+1:]
            moves = np.delete(moves,index,axis=0)
            prices = np.delete(prices,index,axis=0)
            edits += 1
