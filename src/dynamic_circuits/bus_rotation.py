"""Line routing and permutation-aware synthesis of commuting ZZ rotations."""
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreSwap
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import (
    Commuting2qGateRouter, FindCommutingPauliEvolutions, SwapStrategy,
)

from .bus_parity import native
from .bus_routing import operations


@dataclass
class Route:
    method: str
    index: int
    actions: tuple
    circuit: QuantumCircuit
    final: list


def emit(method,index,actions,edges,initial,angle,mixer,*,coupling=None):
    width = len(initial)
    circuit = QuantumCircuit(width)
    circuit.h(range(width))
    tokens = list(range(width))
    pending = set(edges)
    for name,a,b in actions:
        adjacent = b==a+1 if coupling is None else (a,b) in coupling
        if not adjacent or name not in ('cz','fused','swap'):
            raise ValueError('unexpected action for a ZZ layer')
        if name!='swap':
            pending.remove(tuple(sorted((tokens[a],tokens[b]))))
            circuit.cx(a,b)
            circuit.rz(angle,b)
        if name=='cz':
            circuit.cx(a,b)
        else:
            # RZZ ends with the same CX that starts a SWAP.
            if name=='swap':
                circuit.cx(a,b)
            circuit.cx(b,a)
            circuit.cx(a,b)
            tokens[a],tokens[b] = tokens[b],tokens[a]
    if pending:
        raise ValueError('missing ZZ rotations')
    final = [tokens.index(i) for i in initial]
    circuit.rx(mixer,range(width))
    return Route(method,index,actions,native(circuit),final)


def fuse_crossings(routed,edges):
    # Give both reference routers the same cancellation at a token crossing.
    # Absorb a pending interaction on the first crossing, or a previous one
    # when its operands have not been used since the rotation.
    tokens = list(range(routed.num_qubits))
    pending = set(edges)
    actions = []
    last = [-1]*len(tokens)
    for gate,pair in operations(routed):
        if len(pair)!=2 or gate not in ('swap','rzz','PauliEvolution'):
            raise ValueError(gate)
        a,b = sorted(pair)
        key = tuple(sorted((tokens[a],tokens[b])))
        if gate=='swap':
            name = 'swap'
            if key in pending:
                pending.remove(key)
                name = 'fused'
            elif last[a]>=0 and last[a]==last[b] and actions[last[a]]==('cz',a,b):
                actions[last[a]] = None
                name = 'fused'
            tokens[a],tokens[b] = tokens[b],tokens[a]
        elif key in pending:
            pending.remove(key)
            name = 'cz'
        else:
            continue
        last[a] = last[b] = len(actions)
        actions.append((name,a,b))
    if pending:
        raise ValueError('reference route omitted an interaction')
    while actions and actions[-1][0]=='swap':
        actions.pop()
    return tuple(a for a in actions if a is not None)


def layer_orders(edges,seed,trials):
    rng = np.random.default_rng(seed)
    for i in range(trials):
        order = list(edges)
        if i==1:
            order.sort(key=lambda pair:pair[1]-pair[0],reverse=True)
        elif i:
            rng.shuffle(order)
        yield i,order


def references(edges,initial,angle,mixer,seed,trials):
    width = len(initial)
    args = edges,initial,angle,mixer
    evolution = QuantumCircuit(width)
    cost = SparsePauliOp.from_sparse_list([('ZZ',[a,b],1.) for a,b in edges],num_qubits=width)
    evolution.append(PauliEvolutionGate(cost,time=angle/2),range(width))
    strategy = SwapStrategy.from_line(list(range(width)))
    passes = [FindCommutingPauliEvolutions(),Commuting2qGateRouter(strategy)]
    routed = PassManager(passes).run(evolution)
    yield emit('line_strategy',0,fuse_crossings(routed,edges),*args)
    cmap = CouplingMap.from_line(width)
    for i,order in layer_orders(edges,seed,trials):
        layer = QuantumCircuit(width)
        for a,b in order:
            layer.rzz(angle,a,b)
        passes = [SabreSwap(cmap,heuristic='decay',seed=seed+i,trials=1)]
        routed = PassManager(passes).run(layer)
        yield emit('sabre_fused',i,fuse_crossings(routed,edges),*args)
