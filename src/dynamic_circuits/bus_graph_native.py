"""Direct graph-state compilation on a line with Qiskit and interval parity blocks."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit
from qiskit.synthesis import synth_cz_depth_line_mr
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout

from .bus_block_reference import level_three
from .bus_interval_synthesis import proposals
from .bus_parity import equivalent, native, split
from .bus_routing import LINE, WIDTH


@dataclass
class Program:
    method: str
    seed: int
    initial: tuple
    placed: QuantumCircuit
    circuit: QuantumCircuit
    final: list


def controls(source, number, count):
    edges = list(split(source).edges)
    for i in range(count):
        seed = 42000 + number * 100 + i
        rng = np.random.default_rng(seed)
        if i % 4 == 0:
            layout = np.arange(WIDTH) if i == 0 else rng.permutation(WIDTH)
            method = 'line_cz'
            matrix = np.zeros((WIDTH, WIDTH), dtype=bool)
            for a, b in edges:
                left, right = sorted((layout[a], layout[b]))
                matrix[left, right] = True
            program = QuantumCircuit(WIDTH)
            program.h(range(WIDTH))
            program.compose(synth_cz_depth_line_mr(matrix), inplace=True)
            circuit = native(program)
            final = list(reversed(range(WIDTH)))
        else:
            order = edges.copy()
            if i >= 4:
                rng.shuffle(order)
            qc = QuantumCircuit(WIDTH)
            qc.h(range(WIDTH))
            for a, b in order:
                qc.cz(a, b)
            mapper = SabreLayout(CouplingMap.from_line(WIDTH), seed=seed, max_iterations=3,
                                 layout_trials=8, swap_trials=8)
            mapped = PassManager([mapper]).run(qc)
            layout = mapped.layout.initial_index_layout()
            if i % 4 == 1:
                method = 'sabre_cz'
                output = mapped.layout.final_index_layout()
                final = [output[layout.index(j)] for j in range(WIDTH)]
                circuit = native(mapped)
            else:
                method = 'level3_cz'
                circuit, final = level_three(QuantumCircuit(WIDTH).compose(qc, layout), seed)
        initial = tuple(map(int, layout))
        placed = QuantumCircuit(WIDTH).compose(source, initial)
        equivalent(placed, circuit, final)
        yield Program(method, seed, initial, placed, circuit, final)


def rank_interval(cal, route):
    loss = 0.
    available = [0] * WIDTH
    for gate, a, b in route.actions:
        cx = cal.cx(LINE[a], LINE[b])
        duration = cx.ns
        loss += cx.error
        if gate == 'cz':
            h = cal.site(LINE[b]).h
            duration += 2 * h.ns
            loss += 2 * h.error
        available[a] = available[b] = max(available[a], available[b]) + duration
    return loss, max(available), len(route.actions)


def intervals(compiler, number, limit, smoke):
    start = perf_counter()
    routes = proposals(WIDTH, split(compiler.source).edges, number, 4 if smoke else 12, 1500 if smoke else 4000)
    ranked = {r: rank_interval(compiler.cal, r) for r in routes}
    chosen = []
    for key in (0, 1, 2):
        route = min(ranked, key=lambda r: (ranked[r][key], ranked[r]))
        if route not in chosen:
            chosen.append(route)
    chosen.extend(r for r in sorted(ranked, key=ranked.get) if r not in chosen)
    entries = []
    for route in chosen[:limit]:
        entry = compiler.compile(route)
        entries.append(('interval', number, route.initial, compiler.blocks[route.initial][0], entry))
    return entries, perf_counter() - start
