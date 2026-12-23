"""Common placements and compiler references for the occupied-line experiments."""
from pathlib import Path
import os
import sys

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Clifford, Operator
from qiskit.synthesis import synth_cz_depth_line_mr
from qiskit.transpiler import CouplingMap, PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import Collect2qBlocks, ConsolidateBlocks, StarPreRouting

from .bus_holdout import application
from .bus_layout import free_layout
from .bus_parity import equivalent, native, split
from .bus_routing import WIDTH, reference_cost, route, workload
from .run_retime import WORKLOADS


def instances(label):
    if label == 'smoke':
        names = ('dj','graphstate_43','bv','ghz')
    else:
        names = WORKLOADS
    for name in names:
        yield 'original', name, workload(name)
    root = Path(os.environ.get('TEMP',''))/'tc_mqt23'
    if root.exists() and str(root) not in sys.path:
        sys.path.insert(0,str(root))
    for seed in ([105] if label == 'smoke' else range(301,306)):
        for family in ('bv','graph2','graph4'):
            yield 'unseen', f'{family}_{seed}', application(family,seed)


def physical(source, placement, trials):
    if placement == 'pinned':
        candidates = [route(source,(),seed) for seed in range(41,41+trials)]
        circuit,final = min(candidates,key=lambda x:reference_cost(x[0])[:2])
        return source,circuit,final,list(range(WIDTH))
    layouts = [free_layout(source,seed) for seed in range(41,41+trials)]
    circuit,initial,final,_ = min(layouts,key=lambda x:reference_cost(x[0])[:2])
    placed = QuantumCircuit(WIDTH).compose(source,initial)
    perm = [final[initial.index(q)] for q in range(WIDTH)]
    return placed,circuit,perm,initial


def level_three(qc, seed):
    options = dict(coupling_map=CouplingMap.from_line(WIDTH),initial_layout=list(range(WIDTH)),
                   basis_gates=['rz','sx','x','cx'],optimization_level=3,seed_transpiler=seed)
    out = transpile(qc,**options)
    angles = [inst.operation.params[0]*2/np.pi for inst in out.data if inst.operation.name == 'rz']
    if all(abs(angle-round(angle)) <= 1e-8 for angle in angles):
        return out, out.layout.final_index_layout()
    # Numerical KAK decomposition can emit non-Clifford rotations. Preserve
    # the routing and synthesize each complete two-wire operator as a Clifford.
    passes = generate_preset_pass_manager(**options)
    passes.optimization = PassManager([Collect2qBlocks(),ConsolidateBlocks(force_consolidate=True)])
    grouped = passes.run(qc)
    result = QuantumCircuit(WIDTH)
    for inst in grouped.data:
        wires = [grouped.find_bit(q).index for q in inst.qubits]
        unitary = Clifford.from_operator(Operator(inst.operation))
        result.compose(unitary.to_circuit(),wires,inplace=True)
    result = native(result)
    final = grouped.layout.final_index_layout()
    equivalent(qc,result,final)
    result.metadata['clifford_blocks'] = True
    return result,final


def references(placed, trials):
    star = PassManager([StarPreRouting()]).run(placed)
    block = split(placed)
    if block and block.edges:
        matrix = np.zeros((WIDTH,WIDTH),dtype=bool)
        for a,b in block.edges:
            matrix[a,b] = True
        reversed_order = list(reversed(range(WIDTH)))
        circuit = block.before.compose(synth_cz_depth_line_mr(matrix)).compose(block.after,reversed_order)
        yield 'line_cz', 0, native(circuit), reversed_order
    for i in range(trials):
        seed = 41+i
        yield 'sabre',seed,*route(placed,(),seed)
        yield 'level3',seed,*level_three(placed,seed)
        if star.count_ops().get('swap'):
            perm = star.layout.final_index_layout()
            remapped, final = level_three(QuantumCircuit(WIDTH).compose(star),seed)
            yield 'star',seed,remapped,[final[q] for q in perm]
        if block and block.edges:
            order = list(block.edges)
            if i == 1:
                order.reverse()
            elif i > 1:
                np.random.default_rng(seed).shuffle(order)
            circuit = block.before.copy()
            for a,b in order:
                circuit.cz(a,b)
            circuit.compose(block.after,inplace=True)
            yield 'reorder',seed,*level_three(circuit,seed)
