"""Routing with teleported gates on the 15-site Eagle line (Babu et al., Sec. 3.1)."""
from collections import Counter
from itertools import combinations

import networkx as nx
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreSwap

from .bus_calibration import DATA

WIDTH = 15
OFFSET = 18
LINE = tuple(range(OFFSET, OFFSET + WIDTH))
ALGORITHMS = ('dj', 'graphstate', 'ae', 'qaoa', 'qft', 'qftentangled')


def workload(name):
    path = DATA / 'mqt' / (name + '.qasm')
    if not path.exists():
        from mqt.bench.benchmarks import ae, bv, dj, ghz, graphstate, qaoa, qft, qftentangled
        key, _, seed = name.partition('_')
        generators = (ae, bv, dj, ghz, graphstate, qaoa, qft, qftentangled)
        generator = {m.__name__.split('.')[-1]: m for m in generators}[key]
        args = {'seed': int(seed or 42)} if key == 'graphstate' else {}
        qc = generator.create_circuit(WIDTH, **args)
        qc.remove_final_measurements()
        if qc.num_parameters:
            qc = qc.assign_parameters([0.2 * (i + 1) for i in range(qc.num_parameters)])
        qc = transpile(qc, basis_gates=['rz', 'sx', 'x', 'cx'], seed_transpiler=42, optimization_level=1)
        path.parent.mkdir(parents=True, exist_ok=True)
        qasm2.dump(qc, path)
    recovered = qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    return QuantumCircuit(WIDTH).compose(recovered)


def auxiliary_paths(graph):
    if any(not graph.has_edge(a, b) for a, b in zip(LINE, LINE[1:])):
        raise ValueError('the physical line is unavailable')
    unused = set(graph) - set(LINE)
    paths = {}
    for a, b in combinations(LINE, 2):
        if b - a < 3:
            continue
        try:
            path = nx.shortest_path(graph.subgraph(unused | {a, b}), a, b)
        except nx.NetworkXNoPath:
            continue
        paths[a - OFFSET, b - OFFSET] = tuple(path)
    return paths


def operations(qc):
    for inst in qc.data:
        yield inst.operation.name, tuple(qc.find_bit(q).index for q in inst.qubits)


def subsets(qc, paths):
    required = [sorted(pair) for name, pair in operations(qc) if name == 'cx' and abs(pair[1] - pair[0]) > 1]
    edges = [e for e in paths if any(abs(e[0] - a) + abs(e[1] - b) <= 2 for a, b in required)]
    for count in range(len(edges) + 1):
        for group in combinations(edges, count):
            occupied = [q for edge in group for q in paths[edge]]
            if len(set(occupied)) == len(occupied):
                yield group


def route(qc, edges, seed):
    cmap = CouplingMap.from_line(WIDTH)
    for a, b in edges:
        cmap.add_edge(a, b)
        cmap.add_edge(b, a)
    passes = PassManager([SabreSwap(cmap, heuristic='decay', seed=seed, trials=1)])
    physical = passes.run(qc)
    perm = passes.property_set['final_layout']
    final = [perm[q] for q in qc.qubits]
    physical = transpile(physical, basis_gates=['rz', 'sx', 'x', 'cx'],
                         seed_transpiler=seed, optimization_level=1)
    return physical, final


def reference_cost(qc, two_error=.01):
    # Equations (1) and (2) with the paper's 3x time, 10x error scenario.
    native = 0
    counts = Counter()
    layer = [0] * WIDTH
    lengths = {}
    for name, wires in operations(qc):
        i = max(layer[q] for q in wires) + 1
        for q in wires:
            layer[q] = i
        weight = .1
        if name == 'cx':
            if abs(wires[1] - wires[0]) > 1:
                counts[tuple(sorted(wires))] += 1
                weight = 3.
            else:
                native += 1
                weight = 1.
        lengths[i] = max(lengths.get(i, 0), weight)
    depth = sum(lengths.values())
    tele = sum(counts.values())
    cost = 1 - (1 - two_error) ** native * (1 - 10 * two_error) ** tele
    return depth, cost, max(counts.values(), default=0)


def candidate_routes(qc, paths, trials=8):
    for edges in subsets(qc, paths):
        for seed in range(41, 41 + trials):
            candidate, perm = route(qc, edges, seed)
            depth, cost, repeats = reference_cost(candidate)
            yield depth, cost, seed, edges, repeats, candidate, perm


def select(qc, paths, trials=8):
    pool = list(candidate_routes(qc, paths, trials))

    def key(entry):
        return entry[:3]

    line = min((r for r in pool if not r[3]), key=key)
    rtg = min(pool, key=key)
    noise = min((r for r in pool if r[0] <= line[0] and r[1] <= line[1]), key=key)
    capped = min((r for r in pool if r[4] <= 2), key=key)
    return {'line': line, 'rtg': rtg, 'noise_rtg': noise, 'rtg_cap2': capped}, len(pool)


def verify_permutation(qc, routed, perm, initial=None, *, zero_input=False):
    """Compare complete logical statevectors including SABRE's output layout."""
    from qiskit_aer import AerSimulator
    import numpy as np
    width = qc.num_qubits
    start = QuantumCircuit(width)
    if not zero_input:
        for q in range(width):
            start.ry(.15 + .17 * q, q)
            start.rz(.31 * q, q)
    original = start.compose(qc)
    placed = QuantumCircuit(width).compose(start, initial) if initial is not None else start
    actual = placed.compose(routed)
    original.save_statevector()
    actual.save_statevector()
    sim = AerSimulator(method='statevector', max_parallel_threads=2)
    results = sim.run([original, actual], shots=1).result()
    expected = np.asarray(results.get_statevector(0))
    state = np.asarray(results.get_statevector(1)).reshape([2] * width)
    axes = [width - 1 - perm[i] for i in reversed(range(width))]
    overlap = abs(np.vdot(expected, state.transpose(axes).ravel())) ** 2
    if abs(1 - overlap) > 1e-8:
        raise ValueError('routed circuit failed the statevector comparison')
    return float(overlap)
