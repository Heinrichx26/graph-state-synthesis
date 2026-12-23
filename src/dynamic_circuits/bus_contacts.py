"""Select a subsequence of physical exchanges that realizes all required interactions."""
from dataclasses import dataclass
from heapq import nsmallest

from .bus_block_search import distance
from .bus_routing import operations


def exchange(pair,q):
    a,b = pair
    if a==q and b==q+1:
        return pair
    if a==q or a==q+1:
        a ^= q^(q+1)
    if b==q or b==q+1:
        b ^= q^(q+1)
    return a,b


def template(circuit):
    return tuple(min(pair) for name,pair in operations(circuit) if name=='swap')


def contacts(width,swaps):
    # In coordinates at the entrance to a suffix, a pair can meet now or
    # after its positions have been permuted by the next adjacent exchange.
    adjacent = {(i,i+1) for i in range(width-1)}
    suffix = [adjacent]
    for q in reversed(swaps):
        suffix.append(adjacent | {exchange(pair,q) for pair in suffix[-1]})
    return suffix[::-1]


@dataclass(frozen=True)
class State:
    required: frozenset
    uncrossed: frozenset
    swaps: tuple
    free: tuple

    @property
    def count(self):
        # A ZZ rotation fuses at no extra CX cost on the first crossing.
        return 3*len(self.swaps)+2*len(self.uncrossed)

    def advance(self,q):
        residual = (exchange(pair,q) for pair in self.required)
        needed = frozenset((a,b) for a,b in residual if b>a+1)
        active = frozenset(exchange(pair,q) for pair in self.uncrossed if pair!=(q,q+1))
        free = list(self.free)
        free[q] = free[q+1] = max(free[q:q+2])+1
        return State(needed,active,self.swaps+(q,),tuple(free))

    def rank(self):
        return self.count+distance(self.required),max(self.free),self.count


def subsequences(width,edges,swaps,beam):
    suffix = contacts(width,swaps)
    if not set(edges)<=suffix[0]:
        raise ValueError('the initial exchange template misses an interaction')
    initial = State(frozenset(edges)-suffix[-1],frozenset(edges),(),(0,)*width)
    frontier = [initial]
    for i,q in enumerate(swaps):
        options = {}
        for state in frontier:
            # The keep branch is feasible by induction. The skip branch
            # passes exactly when the full remaining suffix can finish it.
            # Once all pairs have met, each extra exchange costs at least
            # one CX more than a standalone ZZ rotation.
            if state.required<=suffix[i+1]:
                key = state.required,state.uncrossed,state.free
                if key not in options or state.count<options[key].count:
                    options[key] = state
            if state.required:
                nxt = state.advance(q)
                key = nxt.required,nxt.uncrossed,nxt.free
                if key not in options or nxt.count<options[key].count:
                    options[key] = nxt
        frontier = nsmallest(beam,options.values(),key=State.rank) if beam else list(options.values())
    if any(item.required for item in frontier):
        raise ValueError('suffix reachability invariant failed')
    return sorted(frontier,key=State.rank)


def opportunities(width,swaps,edges):
    # A contact persists until at least one token moves. Index the start
    # of each such interval. Overlapping slots at a fixed step are serialized.
    slots = {pair:[] for pair in edges}
    crossings = {}
    tokens = list(range(width))

    def pair(q):
        return tuple(sorted((tokens[q],tokens[q+1])))

    def record(q,step):
        edge = pair(q)
        if edge in slots:
            slots[edge].append((step,q))

    for q in range(width-1):
        record(q,0)
    for i,q in enumerate(swaps):
        edge = pair(q)
        if edge in slots:
            crossings.setdefault(edge,i)
        tokens[q],tokens[q+1] = tokens[q+1],tokens[q]
        if q>0:
            record(q-1,i+1)
        if q+2<width:
            record(q+1,i+1)
    return slots,crossings


def emit_contacts(width,swaps,edges,prices):
    slots,crossings = opportunities(width,swaps,edges)
    fused = set(crossings.values())
    for mode in ('early','cheap'):
        gates = [[] for _ in range(len(swaps)+1)]
        for edge,options in slots.items():
            if edge in crossings:
                continue
            if not options:
                raise ValueError('lost pair on the retained trajectory')
            slot,q = options[0] if mode=='early' else min(options,key=lambda m:(prices[m[1]],-m[0]))
            gates[slot].append(q)
        actions = []
        free = [0]*width
        for i,layer in enumerate(gates):
            # Disjoint gates with the same parity of starting position commute.
            for q in sorted(layer,key=lambda q:(max(free[q:q+2]),q%2,q)):
                actions.append(('cz',q,q+1))
                free[q] = free[q+1] = max(free[q:q+2])+2
            if i<len(swaps):
                q = swaps[i]
                actions.append(('fused' if i in fused else 'swap',q,q+1))
                free[q] = free[q+1] = max(free[q:q+2])+3
        yield tuple(actions)
