"""Depth greedy graph-state synthesis, Goubault de Brugiere et al., Sec. 5.1.2."""

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout

from .bus_parity import native


def layers(rows, seed):
    n = len(rows)
    rng = np.random.default_rng(seed)
    adjacency = list(rows)
    gates = []
    while any(adjacency):
        unused = set(range(n))
        while unused:
            moves = []
            for a in sorted(unused):
                for b in sorted(unused - {a}):
                    # CX(a,b) toggles neighbors of b in row a. The shared
                    # edge adds a local phase that we resolve explicitly.
                    mask = adjacency[b] & ~(1 << a)
                    gain = adjacency[a].bit_count() - (adjacency[a] ^ mask).bit_count()
                    if gain > 1:
                        moves.append((gain, rng.random(), a, b, mask))
            if not moves:
                break
            _, _, a, b, mask = max(moves)
            gates.append(("cx", a, b))
            if adjacency[b] >> a & 1:
                gates.append(("z", a, None))
            adjacency[a] ^= mask
            for c in range(n):
                if mask >> c & 1:
                    adjacency[c] ^= 1 << a
            unused -= {a, b}
        graph = nx.Graph()
        edges = [(i, j) for i in sorted(unused) for j in sorted(unused) if j < i and adjacency[i] >> j & 1]
        rng.shuffle(edges)
        graph.add_edges_from(edges)
        for a, b in sorted(nx.max_weight_matching(graph, maxcardinality=True)):
            gates.append(("cz", a, b))
            adjacency[a] ^= 1 << b
            adjacency[b] ^= 1 << a
    program = QuantumCircuit(n)
    program.h(range(n))
    for op, a, b in reversed(gates):
        if op == "z":
            program.z(a)
        else:
            getattr(program, op)(a, b)
    return program


def route(rows, seed):
    source = layers(rows, seed)
    mapper = SabreLayout(
        CouplingMap.from_line(len(rows)), seed=seed, max_iterations=3, layout_trials=8, swap_trials=8
    )
    circuit = PassManager([mapper]).run(source)
    return tuple(map(int, np.argsort(circuit.layout.final_index_layout()))), native(circuit)
