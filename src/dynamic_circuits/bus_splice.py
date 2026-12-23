"""Construct feasible exchange trajectories by joining at arbitrary physical cuts."""
from collections import defaultdict
from dataclasses import dataclass
from math import log1p
from statistics import median

from .bus_contacts import State, emit_contacts, exchange, subsequences


@dataclass(frozen=True)
class Tail:
    source: str
    path: tuple
    crossings: int
    delay: tuple
    loss: float


def mask(pairs,width):
    return sum(1<<(a*width+b) for a,b in pairs)


def suffix_index(width,templates,prices):
    # One bit per suffix, indexed in its entrance coordinates. The logical
    # permutation of the generating prefix is immaterial to this index.
    adjacent = {(q,q+1) for q in range(width-1)}
    available = defaultdict(int)
    tails = []
    seen = set()
    for source,path in templates.items():
        delay = [0]*width
        reached = adjacent
        crossed = set()
        loss = 0.
        for i in range(len(path)-1,-1,-1):
            q = path[i]
            ns,risk = prices[q]
            delay[q] = delay[q+1] = max(delay[q:q+2])+ns
            loss += risk
            reached = adjacent | {exchange(pair,q) for pair in reached}
            crossed = {(q,q+1)} | {exchange(pair,q) for pair in crossed}
            # A repeated suffix can have distinct predecessors. Extend its
            # state before deduplicating this one entry in the inverted index.
            if path[i:] in seen:
                continue
            seen.add(path[i:])
            bit = 1<<len(tails)
            for edge in reached:
                available[edge] |= bit
            tails.append(Tail(source,path[i:],mask(crossed,width),tuple(delay),loss))
    return available,tails


def joins(width,edges,templates,prices):
    available,tails = suffix_index(width,templates,prices)
    initial = State(frozenset((a,b) for a,b in edges if b>a+1),frozenset(edges),(),(0,)*width)
    visited = set()
    for source,path in templates.items():
        state = initial
        delay = [0]*width
        loss = 0.
        for step in range(len(path)+1):
            if not state.required:
                yield state.swaps,source,source,len(state.uncrossed),max(delay),loss
                break
            if state.swaps not in visited:
                visited.add(state.swaps)
                matches = (1<<len(tails))-1
                for pair in state.required:
                    matches &= available[pair]
                    if not matches:
                        break
                uncrossed = mask(state.uncrossed,width)
                while matches:
                    bit = matches&-matches
                    matches ^= bit
                    tail = tails[bit.bit_length()-1]
                    pending = (uncrossed & ~tail.crossings).bit_count()
                    duration = max(a+b for a,b in zip(delay,tail.delay,strict=True))
                    yield state.swaps+tail.path,source,tail.source,pending,duration,loss+tail.loss
            if step==len(path):
                raise ValueError('input trajectory cannot realize the phase layer')
            q = path[step]
            state = state.advance(q)
            ns,risk = prices[q]
            delay[q] = delay[q+1] = max(delay[q:q+2])+ns
            loss += risk


def splice(cal,physical,edges,templates,limit):
    # Rank with the exact exchange-only critical path and exact number of
    # remaining two-CX rotations. Complete timing is checked after emission.
    width = len(physical)
    forward = [cal.cx(a,b) for a,b in zip(physical,physical[1:])]
    backward = [cal.cx(b,a) for a,b in zip(physical,physical[1:])]
    risk = [-log1p(-g.error) for g in forward]
    prices = [(2*f.ns+b.ns,2*r-log1p(-b.error)) for f,b,r in zip(forward,backward,risk,strict=True)]
    idle = sum(.5/min(cal.site(q).t2_ns,2*cal.site(q).t1_ns)+.25/cal.site(q).t1_ns for q in physical)
    typical = median(risk)
    original = set(templates.values())
    # A shorter exchange history provides different entrance coordinates
    # for every downstream suffix. Seed the index with one such history.
    templates = templates.copy()
    if 'sabre_fused' in templates:
        short = subsequences(width,edges,templates['sabre_fused'],beam=12)[0]
        templates['short'] = short.swaps
    options = {}
    keep = max(12,limit*3)
    visited = 0
    cutoff = float('inf')
    for path,a,b,pending,duration,loss in joins(width,edges,templates,prices):
        visited += 1
        score = loss+2*pending*typical+idle*duration
        if score<=cutoff and path not in original and path not in options:
            count = 3*len(path)+2*pending
            options[path] = (score,duration,count,a,b)
            if len(options)>=8*keep:
                shortlist = sorted(options,key=options.get)[:keep]
                cutoff = options[shortlist[-1]][0]
                options = {path:options[path] for path in shortlist}
    ranked = sorted(options,key=options.get)
    proposals = {}
    for path in ranked[:keep]:
        _,_,count,left,right = options[path]
        for actions in emit_contacts(width,path,edges,risk):
            ready = [0]*width
            loss = 0.
            for name,q,r in actions:
                ns,price = (2*forward[q].ns,2*risk[q]) if name=='cz' else prices[q]
                ready[q] = ready[r] = max(ready[q],ready[r])+ns
                loss += price
            if count!=sum(2 if name=='cz' else 3 for name,_,_ in actions):
                raise ValueError('crossing count mismatch')
            proposals[actions] = (loss+idle*max(ready),max(ready),count,left,right)
    # Include both a depth and a gate-count extremum, then fill by estimated loss.
    selected = []
    if proposals:
        for order in ((0,1),(1,0),(2,0)):
            best = min(proposals,key=lambda a:tuple(proposals[a][k] for k in order))
            if best not in selected:
                selected.append(best)
        selected.extend(a for a in sorted(proposals,key=proposals.get) if a not in selected)
    return [(a,*proposals[a][3:]) for a in selected[:limit]],visited
