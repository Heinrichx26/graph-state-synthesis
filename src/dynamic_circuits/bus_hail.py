"""HAIL-2, Xu et al., Advanced Quantum Technologies (2025), arXiv:2502.07536."""
import networkx as nx
import numpy as np

from .bus_bidirectional import candidates, gate_counts, layers, passes, progress


def weights(level):
    # Sum the two CX weights D - layer + 1, including the intervening RZ.
    return 6*(level.max()-level)+4


def initial_mapping(width,edges):
    importance = weights(layers(edges,width))
    forest = nx.Graph()
    forest.add_nodes_from(range(width))
    # The subgraphs embeddable in a path are exactly the linear forests.
    for i in np.argsort(-importance,kind='stable'):
        a,b = edges[i]
        if forest.degree(a)<2 and forest.degree(b)<2 and not nx.has_path(forest,a,b):
            forest.add_edge(a,b)
    order = []
    for nodes in nx.connected_components(forest):
        if len(nodes)>1:
            endpoints = sorted(q for q in nodes if forest.degree(q)==1)
            order.extend(nx.shortest_path(forest,*endpoints))
    offset = (width-len(order))//2
    placement = {q:j+offset for j,q in enumerate(order)}
    links = nx.Graph()
    links.add_nodes_from(range(width))
    links.add_weighted_edges_from((a,b,w) for (a,b),w in zip(edges,importance,strict=True))
    while len(placement)<width:
        free = set(range(width))-set(placement.values())
        options = sorted(i for i in free if i-1 not in free and i>0 or i+1 not in free and i+1<width)
        def score(q,site):
            return sum(links[q][v]['weight']*(width-1-abs(site-placement[v]))
                       for v in links[q] if v in placement)
        _,q,site = max((score(q,x),q,x) for q in links if q not in placement for x in options)
        placement[q] = site
    return tuple(placement[q] for q in range(width))


def choose(remaining,position,depth,decay,last):
    level = layers(remaining,len(position))
    # First three CX layers, excluding the one-qubit phases between them.
    near = position[remaining[level<=2]].ravel()
    sequences,proposals = candidates(position,near,2)
    counts = gate_counts(remaining,proposals)
    if not counts.any():
        return (progress(remaining,position,level==1)[0],)
    rates = counts/np.array([len(seq) for seq in sequences])
    ties = np.flatnonzero(rates==rates.max())
    # The lookahead of 30 two-qubit gates covers 15 complete interactions.
    a,b = remaining[:15].T
    loc = proposals[ties]
    penalty = np.abs(loc[:,a]-loc[:,b])@weights(level)[:15]
    return sequences[ties[penalty.argmin()]]


def hail(width,edges):
    initial = initial_mapping(width,edges)
    # The first forward pass and five backward/forward improvements.
    routes = list(passes(initial,edges,choose,11))
    return min(routes,key=lambda r:(r.exchanges,r.depth)),len(routes)
