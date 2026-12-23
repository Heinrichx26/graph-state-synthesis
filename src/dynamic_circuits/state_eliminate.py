"""Nearest-neighbour synthesis from the first prefix with a local stabilizer."""

from dataclasses import dataclass

import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

from .state_layout import profile


@dataclass(frozen=True)
class Plan:
    order: tuple
    ranks: tuple
    ops: tuple
    uses: tuple
    gaps: int


def witnesses(x, z, sites, active):
    # Columns are packed across generators. Insert columns from the far end.
    # Just before the span becomes full the nullity can only be one or two.
    basis = {}
    for j in range(len(sites) - 1, -1, -1):
        extended = basis.copy()
        for vec in (x[sites[j]], z[sites[j]]):
            vec &= active
            while vec:
                bit = 1 << (vec.bit_length() - 1)
                if bit not in extended:
                    extended[bit] = vec
                    break
                vec ^= extended[bit]
        if len(extended) == len(sites):
            break
        basis = extended
    else:
        raise ValueError("dependent stabilizer generators")
    free = active ^ sum(basis)
    products = [0]
    while free:
        bit = free & -free
        free ^= bit
        vec = bit
        for pivot in sorted(basis):
            if (vec & basis[pivot]).bit_count() % 2:
                vec |= pivot
        products.extend([vec ^ item for item in products])
    for vec in products[1:]:
        region = sites[: j + 1]
        labels = tuple(((x[q] & vec).bit_count() % 2) + 2 * ((z[q] & vec).bit_count() % 2) for q in region)
        if not labels[-1]:
            raise ValueError("nonminimal prefix")
        yield region, labels, vec


def synthesize(rows, order, rng, *, mode="both", random_axes=False, explore=False):
    n = len(rows)
    x = [1 << v for v in order]
    z = [rows[v] for v in order]
    sites = list(range(n))
    active = (1 << n) - 1
    ops = []
    uses = [0] * (n - 1)
    gaps = 0

    def gate(name, a, b=-1):
        if name == "cx":
            x[b] ^= x[a]
            z[a] ^= z[b]
            uses[min(a, b)] += 1
        elif name == "h":
            x[a], z[a] = z[a], x[a]
        elif name == "sx":
            x[a] ^= z[a]
        elif name == "s":
            z[a] ^= x[a]
        else:
            raise ValueError(name)
        ops.append((name, a, b))

    while sites:
        options = list(witnesses(x, z, sites, active))
        if mode == "both" and len(sites) > 1:
            options.extend(witnesses(x, z, sites[::-1], active))
        region, labels, product = min(options, key=lambda o: (o[1].count(0), len(o[1]), rng.random()))
        gaps += labels.count(0)
        along_x = random_axes and rng.random() < 0.5
        for q, p in zip(region, labels, strict=True):
            if p == (2 if along_x else 1):
                gate("h", q)
            if p == 3:
                gate("s" if along_x else "sx", q)
            if explore and p and rng.random() < 0.5:
                # Rotations about the aligned factor preserve this product, but
                # change the tableau that controls the remaining sweeps.
                gate("sx" if along_x else "s", q)
            if random_axes and p == 0:
                if rng.random() < 0.5:
                    gate("h", q)
                if rng.random() < 0.5:
                    gate("s", q)
        for j in range(len(region) - 1, 0, -1):
            far, near = region[j], region[j - 1]
            if along_x:
                far, near = near, far
            if labels[j - 1] == 0:
                gate("cx", near, far)
            gate("cx", far, near)
        if along_x:
            gate("h", region[0])
        # The selected product now acts as signed Z on one endpoint only.
        # Restrict all but one contributing generator to the residual interval.
        active ^= product & -product
        sites.remove(region[0])
    ranks = profile(rows, order)
    if any(not r <= u <= 2 * r for r, u in zip(ranks, uses, strict=True)):
        raise ValueError("per-link bound violated")
    if sum(uses) > sum(ranks) + gaps:
        raise ValueError("inconsistent gap count")
    return Plan(order, ranks, tuple(ops), tuple(uses), gaps)


def target(rows, order):
    circuit = QuantumCircuit(len(order))
    circuit.h(range(len(order)))
    for i, v in enumerate(order):
        for j in range(i):
            if rows[v] >> order[j] & 1:
                circuit.cz(i, j)
    return circuit


def prepare(rows, plan):
    # Resolve signs with a separate signed tableau before inverting elimination.
    sim = stim.TableauSimulator()
    for i, v in enumerate(plan.order):
        sim.h(i)
        for j in range(i):
            if rows[v] >> plan.order[j] & 1:
                sim.cz(i, j)
    for name, a, b in plan.ops:
        if name == "cx":
            sim.cx(a, b)
        elif name == "sx":
            sim.sqrt_x(a)
        else:
            getattr(sim, name)(a)
    qc = QuantumCircuit(len(rows))
    for q in range(len(rows)):
        sign = sim.peek_z(q)
        if sign == 0:
            raise ValueError("residual entanglement or wrong local basis")
        if sign < 0:
            qc.x(q)
    for name, a, b in reversed(plan.ops):
        if name == "cx":
            qc.cx(a, b)
        else:
            getattr(qc, {"h": "h", "s": "sdg", "sx": "sxdg"}[name])(a)
    return qc


def verify(rows, order, circuit):
    for inst in circuit.data:
        if len(inst.qubits) > 1:
            a, b = (circuit.find_bit(q).index for q in inst.qubits)
            if inst.operation.name != "cx" or abs(a - b) != 1:
                raise ValueError("illegal native entangler")
    if not StabilizerState(circuit).equiv(StabilizerState(target(rows, order))):
        raise ValueError("graph state mismatch")
