"""Evaluate the mean cut fraction with the non-unital idle relaxation channel."""
from collections import defaultdict
from math import exp, fsum

from .bus_maxcut import adjoint


def idle_channels(cal,physical,events,times,gaps):
    waits = defaultdict(list)
    for u,v,q in gaps:
        length = int(times[v]-times[u])-events[u].length
        if length<0:
            raise ValueError('overlapping operations on a physical wire')
        if length:
            site = cal.site(physical[q])
            p = exp(-length/site.t1_ns)
            t = exp(-length/min(2*site.t1_ns,site.t2_ns))
            waits[v].append((1<<q,p,t))
    return waits


def thermal_cut(cal,physical,edges,events,times,gaps,angles,factors):
    # Propagate the sum of edge observables together. Equal signed Pauli
    # coefficients are aggregated after each gate and each idle interval.
    weights = {(0,(1<<a)|(1<<b)):-.5/len(edges) for a,b in edges}
    waits = idle_channels(cal,physical,events,times,gaps)
    first = {}
    for i,event in enumerate(events):
        for q in event.wires:
            first.setdefault(q,i)
    peak = len(weights)
    for i in range(len(events)-1,0,-1):
        event = events[i]
        if event.name!='finish':
            active = sum(1<<q for q in event.wires)
            retire = sum(1<<q for q in event.wires if first[q]==i)
            current = defaultdict(float)
            for (x,z),value in weights.items():
                if (x|z)&active:
                    for u,v,sign in adjoint(event,angles.get(i),x,z):
                        if not u&retire:
                            current[u,v&~retire] += sign*factors[i]*value
                else:
                    current[x,z] += value
            weights = current
        for bit,p,t in waits[i]:
            current = defaultdict(float)
            for (x,z),value in weights.items():
                if x&bit:
                    current[x,z] += value*t
                elif z&bit:
                    current[x,z] += value*p
                    current[x,z^bit] += value*(1-p)
                else:
                    current[x,z] += value
            weights = current
        peak = max(peak,len(weights))
    if set(weights)-{(0,0)}:
        raise ValueError('uncontracted Pauli support at the input boundary')
    return .5+fsum(weights.values()),peak


def output_moments(cal,physical,edges,events,times,gaps,angles,factors):
    """Share the backward Pauli expansions for all terminal Z and ZZ moments."""
    waits = idle_channels(cal,physical,events,times,gaps)
    last = [0]*len(physical)
    previous = []
    for i,event in enumerate(events):
        previous.append(tuple(last))
        for q in event.wires:
            last[q] = i

    # Store one node per (last operation touching the support, Pauli).
    # Indices 0 and 1 denote the input expectations of X/Y and I/Z.
    nodes = [{} for _ in events]
    tape = []
    values = [0.,1.]

    def lookup(before,x,z):
        active = x|z
        index = 0
        positions = previous[before]
        while active:
            q = active.bit_length()-1
            index = max(index,positions[q])
            active ^= 1<<q
        if not index:
            return int(x==0)
        group = nodes[index]
        key = x,z
        if key not in group:
            group[key] = len(values)
            values.append(0.)
        return group[key]

    end = len(events)-1
    singles = [lookup(end,0,1<<q) for q in range(len(physical))]
    pairs = [lookup(end,0,(1<<a)|(1<<b)) for a,b in edges]
    # An idle channel can move back to the end of the preceding operation
    # on its own wire. All gates between these points have disjoint support.
    after = defaultdict(list)
    for i,channels in waits.items():
        for bit,p,t in channels:
            after[previous[i][bit.bit_length()-1]].append((bit,p,t))
    for i in range(end-1,0,-1):
        event = events[i]
        support = sum(1<<q for q in event.wires)
        retire = sum(1<<q for q in event.wires if not previous[i][q])
        for (x,z),output in nodes[i].items():
            paths = [(z,1.)]
            for bit,p,t in after[i]:
                if x&bit:
                    paths = [(v,w*t) for v,w in paths]
                elif z&bit:
                    paths = [(v,w*p) for v,w in paths]+[(v^bit,w*(1-p)) for v,w in paths]
            for mask,weight in paths:
                if (x|mask)&support:
                    weight *= factors[i]
                for u,v,sign in adjoint(event,angles.get(i),x,mask):
                    if not u&retire:
                        child = lookup(i,u,v&~retire)
                        tape.append((output,child,weight*sign))
        nodes[i].clear()
    for output,child,weight in reversed(tape):
        values[output] += weight*values[child]
    return [values[j] for j in singles],[values[j] for j in pairs]
