"""Line specialization of Molavi et al., PACMPL 2026, doi:10.1145/3776720.

Figures 5 and 8, Algorithms 1, 2 and 4, Sections 5.3-5.4, Appendix B.
The two CX dependencies of each logical ZZ interaction are routed explicitly.
"""
from math import exp

import networkx as nx
import numpy as np
from numba import njit


def prefix_embedding(n,edges):
    # On a line a spanning subgraph embeds iff it is a linear forest.
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for a,b in edges:
        if graph.has_edge(a,b):
            continue
        if graph.degree[a]==2 or graph.degree[b]==2 or nx.has_path(graph,a,b):
            break
        graph.add_edge(a,b)
    order = []
    for nodes in nx.connected_components(graph):
        if len(nodes)==1:
            order.extend(nodes)
        else:
            ends = sorted(q for q in nodes if graph.degree[q]==1)
            order.extend(nx.shortest_path(graph,*ends))
    return np.argsort(order)


@njit(cache=True)
def front(gates,done,blocked,ready):
    blocked[:] = False
    count = 0
    for k in range(len(gates)):
        if done[k]:
            continue
        a,b = gates[k]
        if not (blocked[a] or blocked[b]):
            ready[count] = k
            count += 1
        blocked[a] = blocked[b] = True
    return count


@njit(cache=True)
def route(gates,critical,initial,swap_cost,gate_cost):
    n = len(initial)
    position = initial.copy()
    done = np.zeros(len(gates),dtype=np.bool_)
    blocked = np.zeros(n,dtype=np.bool_)
    ready = np.empty(n,dtype=np.int64)
    path = np.empty(n*len(gates),dtype=np.int64)
    swaps = 0
    cost = 0.
    count = front(gates,done,blocked,ready)
    while count:
        # Independent front gates on a fixed map never block each other.
        for i in range(count):
            k = ready[i]
            a,b = gates[k]
            u,v = position[a],position[b]
            if abs(u-v)==1:
                cost += gate_cost[min(u,v)]
                done[k] = True
        count = front(gates,done,blocked,ready)
        if not count:
            break
        best = -np.inf
        distance_key = (n*n,n)
        move = -1
        rescue = -1
        for left in range(-1,n-1):
            reward = 0.
            distance = 0
            nearest = n
            for i in range(count):
                k = ready[i]
                a,b = gates[k]
                u,v = position[a],position[b]
                if left>=0:
                    if u==left or u==left+1:
                        u = 2*left+1-u
                    if v==left or v==left+1:
                        v = 2*left+1-v
                gap = abs(u-v)
                distance += gap
                nearest = min(nearest,gap)
                if gap==1:
                    reward += critical[k]
            if left>=0 and (distance,nearest)<distance_key:
                rescue = left
                distance_key = (distance,nearest)
            if reward:
                score = reward-(swap_cost[left] if left>=0 else 0.)
                if score>best:
                    best = score
                    move = left
        if best==-np.inf:
            # A line admits a move toward the nearest pair. Break ties in
            # total front distance by the distance of the closest pair.
            move = rescue
        if move>=0:
            if swaps==len(path):
                raise ValueError('nonprogressing transition sequence')
            cost += swap_cost[move]
            path[swaps] = move
            swaps += 1
            for q in range(n):
                if position[q]==move or position[q]==move+1:
                    position[q] = 2*move+1-position[q]
    return cost,path[:swaps].copy()


@njit(cache=True)
def anneal(gates,critical,initial,swap_cost,gate_cost,seed):
    np.random.seed(seed)
    current = initial.copy()
    cost,path = route(gates,critical,current,swap_cost,gate_cost)
    minimum = cost
    best = current.copy()
    temperature = 10.
    while temperature>1e-5:
        a = np.random.randint(len(initial))
        b = np.random.randint(len(initial)-1)
        if b>=a:
            b += 1
        current[a],current[b] = current[b],current[a]
        trial,sequence = route(gates,critical,current,swap_cost,gate_cost)
        if trial<=cost or np.random.random()<exp((cost-trial)/temperature):
            cost = trial
            if trial<minimum:
                best = current.copy()
                minimum = cost
                path = sequence
        else:
            current[a],current[b] = current[b],current[a]
        temperature *= .999
    return best,path,minimum


def placements(prices,edges,seed):
    n = prices.width
    initial = prefix_embedding(n,edges)
    gates = np.repeat(np.asarray(edges,dtype=np.int64),2,axis=0)
    critical = np.zeros(len(gates),dtype=np.int64)
    longest = np.zeros(n,dtype=np.int64)
    for i in reversed(range(len(gates))):
        a,b = gates[i]
        longest[a] = longest[b] = critical[i] = max(longest[a],longest[b])+1
    # The variable-error specification uses the link's negative log
    # success probability for both a transition and a routed instruction.
    costs = np.array([prices.rotations[q,q+1][1]/2 for q in range(n-1)])
    for name,swaps,executions in [('amaro',np.ones(n-1),np.zeros(n-1)),('variable',costs,costs)]:
        order,path,cost = anneal(gates,critical,initial,swaps,executions,seed)
        check,steps = route(gates,critical,order,swaps,executions)
        if abs(check-cost)>1e-12 or not np.array_equal(steps,path):
            raise ValueError('different annealed route')
        yield name,tuple(map(int,order)),tuple((int(q),int(q)+1) for q in path)
