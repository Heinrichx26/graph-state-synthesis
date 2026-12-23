"""Entanglement fidelity via Bell references, ideal inverse and detector parities."""
from math import exp, prod

import stim


def idle(circuit, q, ns, site):
    # Pauli twirl of thermal relaxation. Independent X,Y,Z Bernoulli faults
    # give Pauli transfer eigenvalues exp(-t/T2), exp(-t/T2), exp(-t/T1).
    if ns <= 0:
        return
    rate = 0.5 / site.t1_ns
    dephase = max(0., 1 / site.t2_ns - rate)
    for axis, gamma in [('X', rate), ('Y', rate), ('Z', dephase)]:
        circuit.append(axis + '_ERROR', [q], (1 - exp(-ns * gamma)) / 2)


def channel(bus, trace, *, noise=False, read_scale=1., idle_scale=1., gate_scale=1., cleanup=False):
    n = bus.length
    c = stim.Circuit()
    refs = [n + 1, n + 2]
    c.append('H', refs)
    c.append('CX', [refs[0], 0, refs[1], n])
    c += operation_channel(bus, trace, noise, read_scale, idle_scale, gate_scale)
    return finish_test(c, n, refs, cleanup)


def operation_channel(bus, trace, noise=True, read_scale=1., idle_scale=1., gate_scale=1.):
    n = bus.length
    c = stim.Circuit()
    last = {0: 0, n: 0}
    records = {}
    for op in trace.ops:
        q = op.wires[0]
        site = bus.sites[q]
        for wire in op.wires:
            if noise and wire in last and op.name != 'R':
                idle(c, wire, (op.start - last[wire]) * idle_scale, bus.sites[wire])
            last[wire] = op.end
        if op.name == 'CX':
            c.append('CX', op.wires)
            if noise:
                p = 1.25 * bus.cx(*op.wires).error * gate_scale
                c.append('DEPOLARIZE2', op.wires, min(p, 15 / 16))
        elif op.name == 'H':
            c.append('H', [q])
            if noise:
                c.append('DEPOLARIZE1', [q], min(.75, 1.5 * site.h.error * gate_scale))
        elif op.name == 'M':
            records[q] = len(records)
            p = min(0.5, site.measure.error * read_scale) if noise else 0
            c.append('M', [q], p)
        elif op.name == 'R':
            c.append('R', [q])
        elif op.name in ('X_IF', 'Z_IF'):
            # A product of conditional Paulis is exactly one parity control.
            for wire in op.controls:
                c.append('C' + op.name[0], [stim.target_rec(records[wire] - len(records)), q])
            if noise and op.name == 'X_IF':
                c.append('DEPOLARIZE1', [q], min(.75, 1.5 * site.x.error * gate_scale))
        else:
            raise ValueError(op.name)
    for q in (0, n):
        if noise:
            idle(c, q, (trace.ready - last[q]) * idle_scale, bus.sites[q])
    return c


def finish_test(c, n, refs, cleanup):
    # The inverse, references and readout below belong to the channel test.
    c.append('CX', [0, n])
    c.append('CX', [refs[0], 0, refs[1], n])
    c.append('H', refs)
    output = [0, n, *refs]
    if cleanup:
        output.extend(range(1, n))
    c.append('M', output)
    for i in range(1, len(output) + 1):
        c.append('DETECTOR', [stim.target_rec(-i)])
    return c


def verify(bus, trace):
    c = channel(bus, trace, cleanup=True)
    # Determinism checks all measurement branches. A consistent wrong Pauli
    # also has deterministic detectors, so independently check their values.
    dem = c.detector_error_model()
    if dem.num_errors or any(c.reference_sample()[-(bus.length + 3):]):
        raise ValueError('failed ideal Choi or cleanup test')


def entanglement_fidelity(c):
    """Exact zero-syndrome probability for an independent Pauli error model."""
    factors = []
    for term in c.detector_error_model(flatten_loops=True):
        if term.type != 'error':
            continue
        mask = 0
        for target in term.targets_copy():
            if target.is_relative_detector_id():
                mask ^= 1 << target.val
        factors.append((mask, 1 - 2 * term.args_copy()[0]))
    if c.num_detectors != 4:
        raise ValueError('expected the two-qubit channel test')
    return sum(prod(f for mask, f in factors if (mask & z).bit_count() % 2) for z in range(16)) / 16


def average_fidelity(bus, trace, **kwargs):
    f = entanglement_fidelity(channel(bus, trace, noise=True, **kwargs))
    return (4 * f + 1) / 5
