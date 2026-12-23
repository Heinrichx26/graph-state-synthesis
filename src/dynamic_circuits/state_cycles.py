"""Parallel five-layer Clifford candidates for degree-two components."""

import networkx as nx
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, StabilizerState

from .bus_parity import native
from .state_eliminate import target, verify
from .state_layout import adjacency


def pattern(size):
    # Fold the cycle so its edges span two sites except at the ends.
    pairs = [(0, 1), (size - 2, size - 1)] + [(i, i + 2) for i in range(size - 2)]
    rows = adjacency(size, pairs)
    initial = target(rows, tuple(range(size)))
    layers = ("ZX", "YZ", "ZX", "ZY", "ZY")
    boundary = (None, None, "XZ", "XZ", "XX") if size % 2 else (None, "YZ", None, "ZX", "XX")
    circuit = QuantumCircuit(size)
    for k, pair in enumerate(layers):
        for i in range(k % 2, size - 1, 2):
            axes = pair if i < size - 3 else boundary[k]
            if axes is None:
                continue
            # Conjugate an XX, XY, ... quarter turn to ZZ, implemented by CZ and two S gates.
            change = QuantumCircuit(2)
            for j, axis in enumerate(axes):
                if axis == "X":
                    change.h(j)
                elif axis == "Y":
                    change.sx(j)
            circuit.compose(change, [i, i + 1], inplace=True)
            circuit.cz(i, i + 1)
            circuit.s([i, i + 1])
            circuit.compose(change.inverse(), [i, i + 1], inplace=True)
    state = StabilizerState(initial.compose(circuit))
    result = QuantumCircuit(size)
    for i in range(size):
        for pauli in "ZXY":
            string = "I" * (size - i - 1) + pauli + "I" * i
            sign = state.expectation_value(Pauli(string)).real
            if abs(sign) > 0.5:
                if sign < 0:
                    result.x(i)
                if pauli in "XY":
                    result.h(i)
                if pauli == "Y":
                    result.s(i)
                break
        else:
            return None
    result.compose(circuit.inverse(), inplace=True)
    return result


def folded(rows):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rows)))
    graph.add_edges_from((a, b) for a, mask in enumerate(rows) for b in range(a) if mask >> b & 1)
    if any(d != 2 for _, d in graph.degree()):
        return
    groups = []
    for nodes in nx.connected_components(graph):
        (cycle,) = nx.cycle_basis(graph.subgraph(nodes))
        n = len(cycle)
        if n < 6:
            if n != 3:
                return
            qc = QuantumCircuit(3)
            qc.h(range(3))
            qc.cz(0, 1)
            qc.cz(1, 2)
            qc.sx(1)
            qc.sdg([0, 2])
        else:
            qc = pattern(n)
        if qc is None:
            return
        order = [cycle[0]] + [cycle[(i + 1) // 2 if i % 2 else -i // 2] for i in range(1, n)]
        groups.append((qc, order))
    for reverse in (False, True):
        circuit = QuantumCircuit(len(rows))
        order = []
        for qc, items in groups:
            circuit.compose(qc, range(len(order), len(order) + len(items)), inplace=True)
            order.extend(items)
        if reverse:
            order.reverse()
            circuit = circuit.reverse_bits()
        program = native(circuit)
        verify(rows, order, program)
        yield tuple(order), program
