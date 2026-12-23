"""Independent line synthesis and local-complementation controls for state preparation."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState
from qiskit.synthesis import synth_stabilizer_depth_lnn
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout

from .bus_parity import native
from .state_eliminate import target


def complement(rows, vertex):
    mask = rows[vertex]
    return tuple(row ^ (mask ^ (1 << i)) if mask >> i & 1 else row for i, row in enumerate(rows))


def orbit(rows, seed):
    # Local Clifford corrections for each accepted change are inverted at output.
    rng = np.random.default_rng(seed)
    current = best = sum(r.bit_count() for r in rows)
    winner, path = rows, []
    trail = []
    for step in range(40 * len(rows)):
        v = int(rng.integers(len(rows)))
        trial = complement(rows, v)
        cost = sum(r.bit_count() for r in trial)
        temperature = len(rows) * 0.025 ** (step / (40 * len(rows)))
        if cost <= current or rng.random() < np.exp((current - cost) / temperature):
            trail.append((v, rows[v]))
            rows, current = trial, cost
            if current < best:
                best, winner, path = cost, trial, trail.copy()
    return winner, path


def route_orbit(rows, seed):
    graph, path = orbit(rows, seed)
    n = len(rows)
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    edges = [(a, b) for a in range(n) for b in range(a) if graph[a] >> b & 1]
    np.random.default_rng(seed + 1).shuffle(edges)
    for a, b in edges:
        circuit.cz(a, b)
    for v, mask in reversed(path):
        circuit.sxdg(v)
        for j in range(n):
            if mask >> j & 1:
                circuit.s(j)
    mapper = SabreLayout(
        CouplingMap.from_line(n), seed=seed, max_iterations=3, layout_trials=8, swap_trials=8
    )
    routed = PassManager([mapper]).run(circuit)
    return tuple(map(int, np.argsort(routed.layout.final_index_layout()))), native(routed)


def controls(rows, layouts, seed):
    for i, order in enumerate(layouts):
        if i % 3 == 0:
            state = StabilizerState(target(rows, order))
            yield "linear", order, native(synth_stabilizer_depth_lnn(state))
        else:
            yield "orbit", *route_orbit(rows, seed + i)
