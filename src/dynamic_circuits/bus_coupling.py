"""Indexed exchange joins with exact single-exchange repair on a coupling graph."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
from statistics import median

from .bus_splice import Tail, mask


def pair(a,b):
    return (a,b) if a<b else (b,a)


@lru_cache(maxsize=65536)
def move(edge,swap):
    a,b = edge
    i,j = swap
    if a==i or a==j:
        a ^= i^j
    if b==i or b==j:
        b ^= i^j
    return pair(a,b)


def advance(times,edge,length):
    a,b = edge
    times[a] = times[b] = max(times[a],times[b])+length


class Prices:
    def __init__(self,cal,physical,coupling,*,clifford=None):
        self.width = len(physical)
        self.swaps = {}
        self.rotations = {}
        self.fused = {}
        self.discount = int(clifford is not None)
        for a,b in sorted(coupling):
            if clifford is not None:
                self.swaps[a,b] = clifford.prices['swap',a,b][:2]
                self.rotations[a,b] = clifford.prices['cz',a,b][:2]
                self.fused[a,b] = clifford.prices['fused',a,b][:2]
                continue
            first,second = physical[a],physical[b]
            f,r = cal.cx(first,second),cal.cx(second,first)
            self.swaps[a,b] = (2*f.ns+r.ns,-2*log1p(-f.error)-log1p(-r.error))
            self.fused[a,b] = self.swaps[a,b]
            self.rotations[a,b] = (2*f.ns,-2*log1p(-f.error))
        self.costs = dict(cz=self.rotations,swap=self.swaps,fused=self.fused)
        self.gates = dict(cz=2-self.discount,swap=3,fused=3-self.discount)
        self.idle = sum(.5/min(cal.site(q).t2_ns,2*cal.site(q).t1_ns)+.25/cal.site(q).t1_ns for q in physical)
        self.typical = median(risk for _,risk in self.rotations.values())

    def rank(self,actions):
        ready = [0]*self.width
        risk = count = 0
        for name,a,b in actions:
            ns,loss = self.costs[name][a,b]
            advance(ready,(a,b),ns)
            risk += loss
            count += self.gates[name]
        delay = max(ready)
        return risk+self.idle*delay,delay,count


class Suffixes:
    def __init__(self,width,prices,templates):
        self.tails = []
        self.reach = defaultdict(int)
        self.incident = defaultdict(set)
        for gate in prices:
            for q in gate:
                self.incident[q].add(gate)
        adjacent = set(prices)
        seen = set()
        for name,path in templates.items():
            delay = [0]*width
            risk = 0.
            reached = adjacent
            crossed = set()
            for i in range(len(path),-1,-1):
                if i<len(path):
                    edge = path[i]
                    ns,loss = prices[edge]
                    advance(delay,edge,ns)
                    risk += loss
                    reached = adjacent | {move(p,edge) for p in reached}
                    crossed = {edge} | {move(p,edge) for p in crossed}
                suffix = path[i:]
                if suffix in seen:
                    continue
                seen.add(suffix)
                bit = 1<<len(self.tails)
                for p in reached:
                    self.reach[p] |= bit
                self.tails.append(Tail(name,suffix,mask(crossed,width),tuple(delay),risk))

    def compatible(self,required):
        # Partition tails by their first missed interaction. A single swap
        # fixing a miss must touch it. A repair must also preserve every
        # previously satisfied interaction, including those before the miss.
        active = (1<<len(self.tails))-1
        suspects = defaultdict(int)
        for a,b in required:
            reached = self.reach[a,b]
            missed = active & ~reached
            if missed:
                for swap in self.incident[a] | self.incident[b]:
                    suspects[swap] |= missed & self.reach[move((a,b),swap)]
            active &= reached
            if not active:
                break
        if active:
            yield None,active
        for swap,matching in sorted(suspects.items()):
            for edge in required:
                matching &= self.reach[move(edge,swap)]
                if not matching:
                    break
            if matching:
                yield swap,matching


@dataclass(frozen=True)
class Join:
    path: tuple
    prefix: str
    suffix: str
    repair: tuple | None
    pending: int
    delay: int
    risk: float


def joins(width,edges,templates,prices):
    index = Suffixes(width,prices,templates)
    visited = set()
    for name,path in templates.items():
        needed = set(edges)-prices.keys()
        pending = set(edges)
        delay = [0]*width
        loss = 0.
        for i in range(len(path)+1):
            head = path[:i]
            if not needed:
                yield Join(head,name,'',None,len(pending),max(delay),loss)
                break
            if head not in visited:
                visited.add(head)
                for repair,matches in index.compatible(sorted(needed)):
                    if repair is None:
                        start,ready,risk = head,delay,loss
                        unpaired = mask(pending,width)
                    else:
                        start = (*head,repair)
                        ready = delay.copy()
                        ns,extra = prices[repair]
                        advance(ready,repair,ns)
                        risk = loss+extra
                        unpaired = mask((move(p,repair) for p in pending if p!=repair),width)
                    while matches:
                        bit = matches & -matches
                        matches ^= bit
                        tail = index.tails[bit.bit_length()-1]
                        count = (unpaired & ~tail.crossings).bit_count()
                        finish = max(a+b for a,b in zip(ready,tail.delay,strict=True))
                        yield Join(start+tail.path,name,tail.source,repair,count,finish,risk+tail.loss)
            if i==len(path):
                raise ValueError('input route misses an interaction')
            swap = path[i]
            needed = {move(p,swap) for p in needed}-prices.keys()
            pending = {move(p,swap) for p in pending if p!=swap}
            ns,extra = prices[swap]
            advance(delay,swap,ns)
            loss += extra


def schedules(width,path,edges,rotations):
    # Contact intervals start only at wires just exchanged. Every required
    # pair that crosses is fused at its first crossing with zero extra CX.
    locations = {p:[] for p in edges}
    incident = defaultdict(set)
    tokens = list(range(width))
    for a,b in rotations:
        incident[a].add((a,b))
        incident[b].add((a,b))
        if (a,b) in locations:
            locations[a,b].append((0,(a,b)))
    crossed = {}
    for i,(a,b) in enumerate(path):
        p = pair(tokens[a],tokens[b])
        if p in locations:
            crossed.setdefault(p,i)
        tokens[a],tokens[b] = tokens[b],tokens[a]
        for u,v in sorted(incident[a] | incident[b]):
            p = pair(tokens[u],tokens[v])
            if p in locations:
                locations[p].append((i+1,(u,v)))
    fused = set(crossed.values())
    for early in (True,False):
        layers = defaultdict(list)
        for edge,options in locations.items():
            if edge in crossed:
                continue
            if not options:
                raise ValueError('unrealizable trajectory')
            i,gate = options[0] if early else min(options,key=lambda x:(rotations[x[1]][1],-x[0]))
            layers[i].append(gate)
        operations = []
        for i in range(len(path)+1):
            operations.extend(('cz',a,b) for a,b in sorted(layers[i]))
            if i<len(path):
                operations.append(('fused' if i in fused else 'swap',*path[i]))
        yield tuple(operations)


def diverse(scores,limit):
    if not scores:
        return []
    chosen = []
    for pos in (0,1,2):
        best = min(scores,key=lambda x:(scores[x][pos],scores[x]))
        if best not in chosen:
            chosen.append(best)
    chosen.extend(x for x in sorted(scores,key=scores.get) if x not in chosen)
    return chosen[:limit]


def proposals(edges,templates,prices,limit):
    classes = ('direct','repair')
    options = {kind:{} for kind in classes}
    original = set(templates.values())
    counts = dict.fromkeys(classes,0)
    keep = 4*limit
    for item in joins(prices.width,edges,templates,prices.swaps):
        kind = 'direct' if item.repair is None else 'repair'
        counts[kind] += 1
        if item.path in original or item.path in options[kind]:
            continue
        # A standalone CZ costs one CX, a fused CZ exchange saves one.
        # In both cases the same reduction relative to ZZ is |edges|.
        count = 3*len(item.path)+2*item.pending-prices.discount*len(edges)
        score = item.risk + item.pending*prices.typical + prices.idle*item.delay
        bucket = options[kind]
        bucket[item.path] = (score,item.delay,count,item)
        if len(bucket)>=8*keep:
            good = diverse({k:v[:3] for k,v in bucket.items()},keep)
            options[kind] = {k:bucket[k] for k in good}
    for kind,bucket in options.items():
        ranked = diverse({k:v[:3] for k,v in bucket.items()},keep)
        scores = {}
        origins = {}
        for path in ranked:
            _,_,count,item = bucket[path]
            for actions in schedules(prices.width,path,edges,prices.rotations):
                scores[actions] = prices.rank(actions)
                if scores[actions][2]!=count:
                    raise ValueError('inconsistent crossing count')
                origins[actions] = item
        selected = {a:origins[a] for a in diverse(scores,limit)}
        yield kind,selected,counts[kind]
