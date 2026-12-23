"""Reassign an entire interaction graph after a change of exchange trajectory."""
from dataclasses import dataclass

import numpy as np
from numba import njit

from .bus_coupling import pair


@njit(cache=True)
def cardinality(bits):
    total = 0
    while bits:
        bits &= bits-1
        total += 1
    return total


@njit(cache=True)
def embed(demand,reach,cross,limit):
    """Assign physical tokens to logical vertices with forward checking.

    A logical edge on a token pair without contact is forbidden. At each
    level the unused crossed edges bound the best possible future savings.
    The stack keeps alternative domains independent between sibling nodes.
    """
    n = len(demand)
    domains = np.zeros((n+1,n),dtype=np.int64)
    for t in range(n):
        for q in range(n):
            if cardinality(reach[t])>=cardinality(demand[q]):
                domains[0,t] |= 1<<q
    free = np.empty(n+1,dtype=np.int64)
    free[0] = (1<<n)-1
    labels = np.zeros(n,dtype=np.int64)
    best = np.full(n,-1,dtype=np.int64)
    tokens = np.empty(n,dtype=np.int64)
    choices = np.zeros(n,dtype=np.int64)
    future = np.zeros(n+1,dtype=np.int64)
    future[0] = sum([cardinality(mask) for mask in cross])//2
    earned = np.zeros(n+1,dtype=np.int64)
    optimum = -1
    level = 0
    visits = 0
    entering = True
    while level>=0:
        if earned[level]+future[level]<=optimum:
            level -= 1
            entering = False
            continue
        if level==n:
            optimum = earned[level]
            best[:] = labels
            level -= 1
            entering = False
            continue
        if entering:
            count = n+1
            union = 0
            for t in range(n):
                if free[level] & (1<<t):
                    union |= domains[level,t]
                    size = cardinality(domains[level,t])
                    if size<count:
                        count = size
                        tokens[level] = t
            t = tokens[level]
            choices[level] = domains[level,t] if cardinality(union)==n-level else 0
            free[level+1] = free[level] ^ (1<<t)
            future[level+1] = future[level]-cardinality(cross[t]&~free[level])
        if choices[level]==0:
            level -= 1
            entering = False
            continue
        if visits>=limit:
            return best,optimum,visits,False
        visits += 1
        t = tokens[level]
        mask = choices[level] & -choices[level]
        choices[level] ^= mask
        q = cardinality(mask-1)
        labels[t] = q
        gain = 0
        for j in range(n):
            if free[level+1] & (1<<j):
                domain = domains[level,j]&~mask
                if not reach[t] & (1<<j):
                    domain &= ~demand[q]
                domains[level+1,j] = domain
            elif cross[t] & (1<<j) and demand[q] & (1<<labels[j]):
                gain += 1
        earned[level+1] = earned[level]+gain
        level += 1
        entering = True
    return best,optimum,visits,True


def masks(n,edges):
    rows = np.zeros(n,dtype=np.int64)
    for a,b in edges:
        rows[a] |= 1<<b
        rows[b] |= 1<<a
    return rows


@dataclass(frozen=True)
class Mapping:
    initial: tuple
    path: tuple
    cx: int


class Reassignment:
    def __init__(self,n,edges,links,limit=20000):
        if not 1<n<=62:
            raise ValueError('unsupported mask width')
        self.n = n
        self.edges = edges
        self.target = masks(n,edges)
        self.links = tuple(links)
        self.budget = limit
        self.visits = 0
        self.complete = 0
        self.cache = {}

    def solve(self,path):
        if path in self.cache:
            return self.cache[path]
        tokens = list(range(self.n))
        reached = set(self.links)
        crossed = set()
        for a,b in path:
            crossed.add(pair(tokens[a],tokens[b]))
            tokens[a],tokens[b] = tokens[b],tokens[a]
            reached.update(pair(tokens[i],tokens[j]) for i,j in self.links if i in (a,b) or j in (a,b))
        order,gain,count,complete = embed(self.target,masks(self.n,reached),masks(self.n,crossed),self.budget)
        self.visits += count
        self.complete += int(complete)
        result = None
        if gain>=0:
            initial = tuple(map(int,np.argsort(order)))
            result = Mapping(initial,path,3*len(path)+2*(len(self.edges)-gain))
        self.cache[path] = result
        return result

    def shorten(self,start):
        plan = start
        while plan.path:
            candidates = [self.solve(plan.path[:i]+plan.path[i+1:]) for i in range(len(plan.path))]
            better = [p for p in candidates if p is not None and p.cx<plan.cx]
            if not better:
                break
            plan = min(better,key=lambda p:p.cx)
        return plan

    def regular(self):
        if set(self.links)!={(i,i+1) for i in range(self.n-1)}:
            raise ValueError('alternating matchings require a line')
        for offset in (0,1):
            path = ()
            for k in range(self.n-1):
                plan = self.solve(path)
                if plan is not None:
                    yield plan
                    break
                path += tuple((i,i+1) for i in range((k+offset)%2,self.n-1,2))

    def stats(self):
        return dict(templates=len(self.cache),exhausted=self.complete,visits=self.visits)
