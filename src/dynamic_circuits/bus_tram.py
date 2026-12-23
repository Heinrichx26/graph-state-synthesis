"""Huang et al. (2026), arXiv:2511.16051, Algorithms 3 and 4 on a given region."""
from itertools import combinations
from math import exp

import networkx as nx
import numpy as np

from .bus_coupling import pair


def distances(cal,physical,prices,window,weight):
    # Equation 9 uses additive negative log gate fidelities. The swap
    # penalty includes the three directed primitive gates on this device.
    graph = nx.Graph()
    for (a,b),(_,loss) in prices.swaps.items():
        graph.add_edge(a,b,weight=loss)
    cost = nx.floyd_warshall_numpy(graph,nodelist=list(range(len(physical))))
    risk = np.array([1-exp(-window/cal.site(q).t2_ns) for q in physical])
    return np.asarray(cost)+weight*(risk[:,None]+risk[None,:])


def initial_mapping(order,cost,alpha):
    width = len(cost)
    # The input edge order is a topological order. Later gates have larger
    # weights in the reverse traversal (equations 7 and 8).
    weights = np.exp(alpha*np.arange(len(order))/len(order))
    locations = [-1]*width
    free = set(range(width))
    pairs = list(combinations(range(width),2))
    for a,b in reversed(order):
        u,v = locations[a],locations[b]
        if u>=0 and v>=0:
            continue
        if u<0 and v<0:
            u,v = min(combinations(sorted(free),2),key=lambda p:cost[p])
        elif u<0:
            u = min(sorted(free),key=lambda q:cost[q,v])
        else:
            v = min(sorted(free),key=lambda q:cost[u,q])
        locations[a],locations[b] = u,v
        free.difference_update((u,v))
    for q in range(width):
        if locations[q]<0:
            locations[q] = free.pop()
    # Steepest descent under all transpositions for the global cost (12).
    left,right = np.asarray(order).T
    swaps = np.tile(np.arange(width),(len(pairs)+1,1))
    for i,(a,b) in enumerate(pairs,1):
        swaps[i,a],swaps[i,b] = b,a
    while True:
        options = np.asarray(locations)[swaps]
        scores = np.sum(weights*cost[options[:,left],options[:,right]],axis=1)
        best = scores.argmin()
        if scores[best]>=scores[0]-1e-12:
            return list(map(int,locations))
        locations = options[best]


def dependencies(order):
    previous = {}
    dag = nx.DiGraph()
    for i,edge in enumerate(order):
        dag.add_node(i)
        for q in edge:
            if q in previous:
                dag.add_edge(previous[q],i)
            previous[q] = i
    return dag


def route(order,initial,cost,links,lookahead):
    dag = dependencies(order)
    topology = nx.Graph(list(links))
    position = initial.copy()
    tokens = [initial.index(q) for q in range(len(initial))]
    decay = [1.]*len(tokens)
    actions = []
    visited = set()
    escapes = 0

    def apply(swap):
        a,b = swap
        i,j = tokens[a],tokens[b]
        tokens[a],tokens[b] = j,i
        position[i],position[j] = b,a
        decay[i] += .001
        decay[j] += .001
        actions.append(('swap',a,b))

    while dag:
        front = [g for g in dag if not dag.in_degree(g)]
        ready = []
        for gate in front:
            a,b = order[gate]
            edge = pair(position[a],position[b])
            if edge in links:
                actions.append(('cz',*edge))
                ready.append(gate)
        if ready:
            dag.remove_nodes_from(ready)
            visited.clear()
            continue
        future = sorted({h for g in front for h in dag.successors(g)})
        active = {position[q] for g in front for q in order[g]}
        options = [p for p in links if p[0] in active or p[1] in active]

        def value(swap):
            a,b = swap
            i,j = tokens[a],tokens[b]
            loc = position.copy()
            loc[i],loc[j] = b,a
            def mean(gates):
                return sum(cost[loc[order[g][0]],loc[order[g][1]]] for g in gates)/max(len(gates),1)
            return max(decay[i],decay[j])*(mean(front)+lookahead*mean(future))

        state = tuple(position)
        if state in visited or len(visited)>=2*len(position):
            # Record interventions separately. The paper specifies no exit
            # rule for a repeated mapping before the next executable gate.
            paths = [nx.shortest_path(topology,position[order[g][0]],position[order[g][1]]) for g in front]
            shortest = min(paths,key=len)
            for j in range(len(shortest)-2):
                apply(pair(shortest[j],shortest[j+1]))
            escapes += 1
        else:
            visited.add(state)
            apply(min(options,key=value))
    return tuple(actions),escapes


def candidates(cal,physical,prices,edges,seed):
    rng = np.random.default_rng(seed)
    window = float(np.median([duration for duration,_ in prices.swaps.values()]))
    # The published parameters are adjustable. Cover weak and strong
    # decoherence weights with both the original and shuffled gate order.
    for i,(alpha,weight,lookahead) in enumerate(((1.,.1,.5),(.5,.01,.25),(2.,1.,.75))):
        cost = distances(cal,physical,prices,window,weight)
        for j in range(2):
            order = list(edges)
            if j:
                rng.shuffle(order)
            initial = initial_mapping(order,cost,alpha)
            actions,escapes = route(order,initial,cost,prices.swaps,lookahead)
            yield 2*i+j,initial,actions,escapes
