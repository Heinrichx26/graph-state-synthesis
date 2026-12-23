"""Look ahead to the earliest physical encounter for each pending interaction."""
from functools import lru_cache
from math import cos, sin

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from .bus_block_search import Network, distance
from .bus_parity import cut_ranks


class MeetingSearch(Network):
    def __init__(self,cal,line,deadline):
        super().__init__(cal,{},{},line=line,rotations=True)
        self.swap = [self.prices['swap',q,q+1][0] for q in range(self.width-1)]
        self.interact = [self.prices['cz',q,q+1][0] for q in range(self.width-1)]
        self.deadline = deadline
        self.load = min(self.interact)

    def earliest(self,edges,ready):
        # Relax all other pending interactions. For each pair independently,
        # propagate two release-time envelopes along its intervening path.
        # An exchange carrying a ZZ rotation has the same length as a SWAP.
        finish = max(ready)
        degree = [0]*self.width
        for a,b in edges:
            degree[a] += 1
            degree[b] += 1
            left = [ready[a]]
            for q in range(a,b-1):
                left.append(max(left[-1],ready[q+1])+self.swap[q])
            right = ready[b]
            meet = max(left[-1],right)+self.interact[b-1]
            for q in range(b-2,a-1,-1):
                right = max(right,ready[q+1])+self.swap[q+1]
                meet = min(meet,max(left[q-a],right)+self.interact[q])
            finish = max(finish,meet)
        # A logical token cannot participate in two gates at once.
        return max(finish,max(t+d*self.load for t,d in zip(ready,degree,strict=True)))

    def priority(self,item):
        edges,state = item
        finish = self.earliest(edges,state.ready)
        work = sum(cut_ranks(edges,self.width)) + distance(edges)
        # The encounter relaxation covers the macro schedule. Transpilation
        # can cancel primitive gates, so no circuit is rejected on this score.
        cost = state.loss + self.risk*work + self.idle*finish
        return max(0,finish-self.deadline),cost


def ideal_cut(edges,angle,mixer):
    """Depth-one expectation from the two neighborhoods of each graph edge."""
    adjacent = {}
    for a,b in edges:
        adjacent.setdefault(a,set()).add(b)
        adjacent.setdefault(b,set()).add(a)
    gamma = -angle
    c = cos(gamma)
    total = 0.
    for a,b in edges:
        left,right = len(adjacent[a])-1,len(adjacent[b])-1
        triangles = len(adjacent[a]&adjacent[b])
        direct = sin(2*mixer)*sin(gamma)*(c**left+c**right)
        shared = sin(mixer)**2*c**(left+right-2*triangles)*(1-cos(2*gamma)**triangles)
        total += .5 + (direct-shared)/4
    return total/len(edges)


@lru_cache(maxsize=256)
def local_gate(gates,angle,mixer):
    local = QuantumCircuit(1)
    for name,params in gates:
        getattr(local,name)(*params,0)
    actual = Operator(local)
    for label,args in [('h',()),('rz',(angle,)),('rx',(mixer,))]:
        target = QuantumCircuit(1)
        getattr(target,label)(*args,0)
        if actual.equiv(Operator(target),atol=1e-10,rtol=0.):
            return label
    raise ValueError(('unexpected local unitary',gates))


def verify_phase(route,edges,initial,angle,mixer,*,coupling=None):
    # The live bit on every physical wire is an XOR of logical inputs.
    # Audit all phase supports and the entire final linear map, including
    # mixers already emitted on logical wires with no remaining interaction.
    width = len(initial)
    basis = [1<<initial.index(q) for q in range(width)]
    pending = {(1<<a)|(1<<b) for a,b in edges}
    local = [[] for _ in range(width)]
    prepared,mixed = set(),set()

    def flush(q):
        if not local[q]:
            return
        op = local_gate(tuple(local[q]),angle,mixer)
        local[q].clear()
        support = basis[q]
        if op=='h':
            if q in prepared:
                raise ValueError('repeated preparation')
            prepared.add(q)
        elif op=='rz':
            pending.remove(support)
        elif op=='rx':
            if support in mixed or support.bit_count()!=1 or any(support&edge for edge in pending):
                raise ValueError('incorrect mixer support or order')
            if sum(bool(support&mask) for mask in basis)!=1:
                raise ValueError('mixer applied to an encoded wire')
            mixed.add(support)

    for inst in route.circuit.data:
        op = inst.operation
        wires = [route.circuit.find_bit(q).index for q in inst.qubits]
        if op.name=='cx':
            a,b = wires
            flush(a)
            flush(b)
            adjacent = abs(a-b)==1 if coupling is None else tuple(sorted((a,b))) in coupling
            if a not in prepared or b not in prepared or not adjacent:
                raise ValueError('invalid nearest-neighbor gate')
            basis[b] ^= basis[a]
        else:
            local[wires[0]].append((op.name,tuple(map(float,op.params))))
    for q in range(width):
        flush(q)
    if pending or len(mixed)!=width or any(basis[loc]!=1<<q for q,loc in enumerate(route.final)):
        raise ValueError('incomplete phase polynomial or output permutation')
