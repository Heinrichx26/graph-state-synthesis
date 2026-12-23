"""Route the same placed cost layer using the installed TKET and Cirq passes."""
from math import pi

import networkx as nx
from qiskit import QuantumCircuit

from .bus_rotation import emit, fuse_crossings, layer_orders


def lexiroute(edges,width,angle,coupling=None):
    from pytket import Circuit, OpType
    from pytket.architecture import Architecture
    from pytket.circuit import Node
    from pytket.mapping import LexiRouteRoutingMethod, MappingManager

    layer = Circuit(width)
    for a,b in edges:
        layer.ZZPhase(angle/pi,a,b)
    layer.rename_units({q:Node(q.index[0]) for q in layer.qubits})
    architecture = Architecture([(i,i+1) for i in range(width-1)] if coupling is None else sorted(coupling))
    MappingManager(architecture).route_circuit(layer,[LexiRouteRoutingMethod()])
    for command in layer.get_commands():
        if command.op.type not in (OpType.SWAP,OpType.ZZPhase):
            raise ValueError(command)
        yield command.op.type==OpType.SWAP,tuple(q.index[0] for q in command.qubits)


def route_cqc(edges,width,angle,coupling=None,*,stats=None):
    import cirq

    class GraphRouter(cirq.RouteCQC):
        @classmethod
        def _choose_optimal_swap(cls,mm,ops,timestep,radius,sigma):
            # Cirq 1.6.1 indexes sigma[0] even when no disjoint pair exists.
            # None invokes the library's own shortest-path fallback.
            if not sigma:
                if stats is not None:
                    stats['empty_choices'] += 1
                return None
            return super()._choose_optimal_swap(mm,ops,timestep,radius,sigma)

    wires = cirq.LineQubit.range(width)
    layer = cirq.Circuit(cirq.ZZPowGate(exponent=angle/pi)(wires[a],wires[b]) for a,b in edges)
    mapper = cirq.HardCodedInitialMapper({q:q for q in wires})
    graph = nx.path_graph(wires) if coupling is None else nx.Graph((wires[a],wires[b]) for a,b in sorted(coupling))
    router = cirq.RouteCQC(graph) if coupling is None else GraphRouter(graph)
    routed,initial,_ = router.route_circuit(layer,initial_mapper=mapper)
    if any(k!=v for k,v in initial.items()):
        raise ValueError('Cirq changed the input mapping')
    for gate in routed.all_operations():
        if gate.gate!=cirq.SWAP and not isinstance(gate.gate,cirq.ZZPowGate):
            raise ValueError(gate)
        yield gate.gate==cirq.SWAP,tuple(q.x for q in gate.qubits)


def cross_references(edges,initial,angle,mixer,seed,trials):
    width = len(initial)
    for index,order in layer_orders(edges,seed,trials):
        for name,router in [('tket',lexiroute),('cirq',route_cqc)]:
            routed = checked_route(router,order,width,angle)
            actions = fuse_crossings(routed,edges)
            yield emit(name,index,actions,edges,initial,angle,mixer)


def checked_route(router,edges,width,angle,coupling=None):
    routed = QuantumCircuit(width)
    tokens = list(range(width))
    pending = set(edges)
    for is_swap,(a,b) in router(edges,width,angle,coupling):
        adjacent = abs(a-b)==1 if coupling is None else tuple(sorted((a,b))) in coupling
        if not adjacent:
            raise ValueError('reference instruction violates coupling')
        if is_swap:
            routed.swap(a,b)
            tokens[a],tokens[b] = tokens[b],tokens[a]
        else:
            pending.remove(tuple(sorted((tokens[a],tokens[b]))))
            routed.rzz(angle,a,b)
    if pending:
        raise ValueError('reference compiler missed a rotation')
    return routed
