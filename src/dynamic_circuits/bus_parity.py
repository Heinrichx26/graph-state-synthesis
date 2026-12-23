"""Exact transformations for commuting controlled-Z layers on an occupied line."""
from dataclasses import dataclass
from functools import lru_cache

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Clifford, Operator


@dataclass
class Block:
    before: QuantumCircuit
    edges: tuple
    after: QuantumCircuit


def split(circuit):
    """Expose a CZ layer when the intervening one-qubit factors cancel."""
    width = circuit.num_qubits
    first = QuantumCircuit(width)
    tails = [QuantumCircuit(1) for _ in range(width)]
    active = set()
    edges = set()
    identity = Operator(QuantumCircuit(1))
    for inst in circuit.data:
        wires = [circuit.find_bit(q).index for q in inst.qubits]
        if len(wires) == 1:
            tails[wires[0]].append(inst.operation, [0])
            continue
        if inst.operation.name not in ('cx', 'cz'):
            return None
        a, b = wires
        if inst.operation.name == 'cx':
            tails[b].h(0)
        for q in wires:
            if q in active:
                if not Operator(tails[q]).equiv(identity):
                    return None
            else:
                first.compose(tails[q], [q], inplace=True)
                active.add(q)
            tails[q] = QuantumCircuit(1)
        if inst.operation.name == 'cx':
            tails[b].h(0)
        edges.symmetric_difference_update([tuple(sorted(wires))])
    last = QuantumCircuit(width)
    for q, tail in enumerate(tails):
        last.compose(tail, [q], inplace=True)
    return Block(first, tuple(sorted(edges)), last)


def parity(support, root, step):
    """Accumulate a parity even when intervening qubits hold arbitrary data."""
    q = min(support) if step == 1 else max(support)
    if any((root-x)*step < 0 for x in support):
        raise ValueError('parity arm crosses its root')
    operations = []
    while q != root:
        nxt = q + step
        if nxt not in support:
            # Cancel the old value of a transit qubit in the new accumulator.
            operations.append(('cx', nxt, q))
        operations.append(('cx', q, nxt))
        q = nxt
    return tuple(operations)


def rectangles(edges, width):
    """Maximal all-one submatrices of each left/right interaction cut."""
    seen = set()
    for k in range(width-1):
        neighbors = {}
        for i,j in edges:
            if i <= k < j:
                neighbors.setdefault(i, set()).add(j)
        columns = set()
        for row in neighbors.values():
            common = {other.intersection(row) for other in columns}
            columns.update(common)
            columns.add(frozenset(row))
        for right in sorted(columns, key=lambda s: tuple(sorted(s))):
            if not right:
                continue
            left = frozenset(i for i,row in neighbors.items() if right <= row)
            if (left,right) in seen or len(left)*len(right) < 2:
                continue
            seen.add((left,right))
            yield left,right


def factor_moves(edges, width, links):
    for left,right in rectangles(edges, width):
        removed = {(a,b) for a in left for b in right}
        residual = tuple(e for e in edges if e not in removed)
        gap = range(max(left), min(right))
        pairs = [(k,k+1) for k in gap]
        pairs.extend((a,b) for a,b in links if max(left) <= a < b <= min(right))
        for a,b in pairs:
            arms = parity(left,a,1) + parity(right,b,-1)
            gate = 'cz' if b == a+1 else 'link'
            yield residual, (*arms,(gate,a,b),*reversed(arms))


@lru_cache(maxsize=32768)
def cut_ranks(edges, width):
    # Operator Schmidt rank of the CZ layer across cut k is 2**rank_GF2.
    rows = [0]*width
    for a,b in edges:
        rows[a] |= 1 << b
    ranks = []
    for k in range(1,width):
        basis = {}
        for row in rows[:k]:
            v = row >> k
            while v:
                pivot = v.bit_length()
                if pivot not in basis:
                    basis[pivot] = v
                    break
                v ^= basis[pivot]
        ranks.append(len(basis))
    return tuple(ranks)


def approach(edges, width, left, right, a, b, exchange):
    """Move two operands to the ports, consuming every CZ crossed in transit."""
    tokens = list(range(width))
    pending = set(edges)
    operations = []

    def swap(q, w):
        key = tuple(sorted((tokens[q], tokens[w])))
        op = 'swap'
        if key in pending:
            pending.remove(key)
            op = 'fused'
        operations.append((op, min(q,w), max(q,w)))
        tokens[q], tokens[w] = tokens[w], tokens[q]

    for q in range(left, a):
        swap(q, q+1)
    for q in range(right, b, -1):
        swap(q, q-1)
    if exchange:
        swap(a,b)
    else:
        pending.remove((left,right))
        operations.append(('cz' if b == a+1 else 'link',a,b))
    position = [0]*width
    for q,t in enumerate(tokens):
        position[t] = q
    residual = tuple(sorted(tuple(sorted((position[i],position[j]))) for i,j in pending))
    return residual, tuple(operations)


def moves(edges, width, links, factor):
    # Complete at least one interaction per transition. Keep the two boundary
    # contacts and the simultaneous approach from opposite sides.
    for i,j in edges:
        for k in sorted({i, (i+j-1)//2, j-1}):
            for exchange in (False,True):
                yield approach(edges,width,i,j,k,k+1,exchange)
        for a,b in links:
            if i <= a < b <= j:
                yield approach(edges,width,i,j,a,b,False)
    if factor:
        yield from factor_moves(edges,width,links)


def emit(block, operations, *, reverse_links=(), fuse=True):
    circuit = block.before.copy()
    tokens = list(range(circuit.num_qubits))
    for name,a,b in operations:
        if name == 'cx':
            circuit.cx(a,b)
        elif name in ('cz','link'):
            if (a,b) in reverse_links:
                a,b = b,a
            circuit.h(b)
            circuit.cx(a,b)
            circuit.h(b)
        elif name in ('swap','fused'):
            if name == 'fused' and fuse:
                # H_b CX_ba CX_ab H_a = SWAP CZ (rightmost acts first).
                circuit.h(a)
                circuit.cx(a,b)
                circuit.cx(b,a)
                circuit.h(b)
            else:
                if name == 'fused':
                    circuit.cz(a,b)
                circuit.swap(a,b)
            tokens[a],tokens[b] = tokens[b],tokens[a]
        else:
            raise ValueError(name)
    final = [tokens.index(i) for i in range(len(tokens))]
    circuit.compose(block.after, final, inplace=True)
    return native(circuit), final


def native(circuit):
    return transpile(circuit, basis_gates=['rz','sx','x','cx'], optimization_level=1, seed_transpiler=952)


def equivalent(original, routed, final):
    restored = routed.copy()
    positions = list(final)
    for q,loc in enumerate(positions):
        if q != loc:
            restored.swap(q,loc)
            positions[positions.index(q)] = loc
            positions[q] = q
    if Clifford(original) != Clifford(restored):
        raise ValueError('wrong Clifford action after restoring the output layout')
