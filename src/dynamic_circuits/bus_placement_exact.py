"""Exact macro CX count with free assignment on small coupling graphs."""
from itertools import permutations

from .bus_coupling import pair


def orbit(width,edges):
    # Relabelings that give the same set of initial physical interactions
    # have identical reachability and cost for every trajectory.
    positions = {}
    for initial in permutations(range(width)):
        graph = frozenset(pair(initial[a],initial[b]) for a,b in edges)
        positions.setdefault(graph,initial)
    return positions


def exact(width,edges,links,initial,path):
    # A fused first crossing adds one CX over direct ZZ. Other exchanges
    # add three. Each mask contains all placements at a given excess cost.
    links = tuple(sorted(links))
    placements = orbit(width,edges)
    labels = tuple(placements.values())
    required = {}
    for index,mapped in enumerate(placements):
        for edge in mapped:
            required[edge] = required.get(edge,0) | (1<<index)
    tokens = [initial.index(q) for q in range(width)]
    crossed = set()
    seen = {pair(tokens[a],tokens[b]) for a,b in links}
    for a,b in path:
        crossed.add(pair(tokens[a],tokens[b]))
        tokens[a],tokens[b] = tokens[b],tokens[a]
        seen.update(pair(tokens[i],tokens[j]) for i,j in links)
    if not set(edges)<=seen:
        raise ValueError('invalid upper bound')
    ceiling = 3*len(path)-2*len(crossed.intersection(edges))
    solutions = []
    visited = 0
    incidence = {p:[e for e in links if p[0] in e or p[1] in e] for p in links}

    def visit(tokens,seen,crossed,groups,word):
        nonlocal ceiling,visited
        visited += 1
        unavailable = 0
        for p,mask in required.items():
            if p not in seen:
                unavailable |= mask
        if min(groups)>ceiling or (len(solutions)>=64 and min(groups)==ceiling):
            return
        for cost,group in groups.items():
            match = group & ~unavailable
            if not match or cost>ceiling:
                continue
            if cost<ceiling:
                ceiling = cost
                solutions.clear()
            if len(solutions)<64:
                index = (match & -match).bit_length()-1
                solutions.append((labels[index],word))
        if min(groups)>=ceiling:
            return
        for link in links:
            a,b = link
            edge = pair(tokens[a],tokens[b])
            fusion = 0 if edge in crossed else required.get(edge,0)
            updated = {}
            for cost,group in groups.items():
                for delta,mask in ((1,group&fusion),(3,group&~fusion)):
                    value = cost+delta
                    if value<=ceiling and mask:
                        updated[value] = updated.get(value,0) | mask
            if updated:
                tokens[a],tokens[b] = tokens[b],tokens[a]
                reach = {pair(tokens[i],tokens[j]) for i,j in incidence[link]}
                visit(tokens,seen|reach,crossed|{edge},updated,word+(link,))
                tokens[a],tokens[b] = tokens[b],tokens[a]

    visit(list(range(width)),set(links),set(),{0:(1<<len(placements))-1},())
    if not solutions:
        raise ValueError('failed to reproduce feasible cost')
    return dict(cx=2*len(edges)+ceiling,states=visited,assignments=len(placements)),solutions
