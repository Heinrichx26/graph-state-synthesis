"""One-layer Max-Cut: propagate each edge observable through a routed non-Clifford circuit."""
import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import Calibration, DEVICES, OUT
from dynamic_circuits.bus_exposure import certificate
from dynamic_circuits.bus_holdout import chain
from dynamic_circuits.bus_retime import Event, graph, linear_schedule, optimize
from dynamic_circuits.run_bus import write_csv


def placed_workload(width, seed, *, include_route=False, graph_edges=None, coupling=None, angles=None):
    if graph_edges is None:
        # Unweighted 3-regular instances as in Fang et al., Sec. 8.2.
        graph_edges = nx.random_regular_graph(3, width, seed=seed).edges()
    edges = sorted(graph_edges)
    beta, gamma = angles if angles is not None else (math.pi/8, math.atan(1/math.sqrt(2)))
    circuit = QuantumCircuit(width)
    circuit.h(range(width))
    for a, b in edges:
        circuit.rzz(-gamma, a, b)
    circuit.rx(2 * beta, range(width))
    topology = CouplingMap.from_line(width) if coupling is None else coupling
    layout = SabreLayout(topology, seed=seed, max_iterations=3,
                         layout_trials=8, swap_trials=8)
    routed = PassManager([layout]).run(circuit)
    initial = routed.layout.initial_index_layout()
    final = routed.layout.final_index_layout()
    native = transpile(routed, basis_gates=['rz', 'sx', 'x', 'cx'], optimization_level=1,
                       seed_transpiler=seed)
    result = circuit, edges, native, initial, final, -gamma, 2*beta
    return (*result,routed) if include_route else result


def workload(width, seed):
    circuit,edges,native,_,final,_,_ = placed_workload(width,seed)
    return circuit, edges, native, [(final[a], final[b]) for a,b in edges]


def describe(cal, physical, native):
    events = [Event('start', (), 0)]
    angles, factors = {}, {}
    for inst in native.data:
        i = len(events)
        op = inst.operation.name.upper()
        wires = tuple(native.find_bit(q).index for q in inst.qubits)
        if op == 'RZ':
            angles[i] = float(inst.operation.params[0])
            ns = 0
            factors[i] = 1.
        else:
            if op == 'CX':
                gate = cal.cx(*(physical[q] for q in wires))
                factors[i] = 1 - 4 * gate.error / 3
            else:
                gate = cal.site(physical[wires[0]]).h if op == 'SX' else cal.site(physical[wires[0]]).x
                factors[i] = 1 - 2 * gate.error
            ns = gate.ns
        events.append(Event(op, wires, ns))
    events.append(Event('finish', tuple(range(len(physical))), 0))
    return events, angles, factors


def adjoint(event, theta, x, z):
    a = 1 << event.wires[0]
    ax, az = bool(x & a), bool(z & a)
    if event.name == 'CX':
        b = 1 << event.wires[1]
        sign = -1 if ax and z & b and (bool(x & b) == az) else 1
        yield x ^ (b if ax else 0), z ^ (a if z & b else 0), sign
    elif event.name == 'SX':
        yield x ^ (a if az else 0), z, -1 if az and ax else 1
    elif event.name == 'X':
        yield x, z, -1 if az else 1
    elif event.name == 'RZ' and ax:
        c, s = math.cos(theta), math.sin(theta)
        if abs(c) > 1e-12:
            yield x, z, c
        if abs(s) > 1e-12:
            yield x, z ^ a, s if az else -s
    else:
        yield x, z, 1.


def terms(cal, physical, events, angles, factors, gaps, edges):
    rates = {}
    for k, (_, v, w) in enumerate(gaps):
        site = cal.site(physical[w])
        rates.setdefault(v, []).append((k, 1 << w, 1/min(site.t2_ns, 2*site.t1_ns), 1/site.t1_ns))
    coeff, ideal, row, col, values = [], [], [], [], []
    for a, b in edges:
        paths = [(0, (1 << a) | (1 << b), -.5 / len(edges), 1., ())]
        for i in range(len(events)-1, 0, -1):
            e = events[i]
            active = sum(1 << q for q in e.wires)
            step = []
            for x, z, weight, damp, waits in paths:
                if not (x | z) & active:
                    step.append((x,z,weight,damp,waits))
                    continue
                damp *= factors.get(i, 1.)
                for u, v, sign in adjoint(e, angles.get(i), x, z):
                    added = tuple((k, tx if u & q else tz) for k, q, tx, tz in rates.get(i, ()) if (u|v)&q)
                    step.append((u,v,weight*sign,damp,waits+added))
            paths = step
        for x, z, weight, damp, waits in paths:
            if x:
                continue
            for k, value in waits:
                row.append(len(coeff))
                col.append(k)
                values.append(value)
            coeff.append(weight*damp)
            ideal.append(weight)
    matrix = csr_matrix((values,(row,col)), shape=(len(coeff),len(gaps)))
    return .5 + sum(ideal), np.array(coeff), matrix


def retime(events, gaps, deps, coeff, rates, asap, alap):
    u, v, _ = np.array(gaps).T
    length = np.array([e.length for e in events])[u]

    def contributions(start):
        return coeff * np.exp(-rates @ (start[v] - start[u] - length))

    def score(start):
        return .5 + contributions(start).sum()

    schedules = {'asap': asap, 'alap': alap}
    uniform, _, _ = linear_schedule(asap, deps, gaps, np.asarray(rates.T @ np.abs(coeff)))
    schedules['absolute'] = uniform
    # Some Pauli branches have negative coefficients. Use a feasible
    # integer line search and retain a candidate only on strict improvement.
    current = max(schedules.values(), key=score)
    for iteration in range(12):
        gradient = rates.T @ contributions(current)
        proposal, _, _ = linear_schedule(asap, deps, gaps, gradient)
        choices = [current + (proposal-current) // k for k in (1,2,4,8,16)]
        best = max(choices, key=score)
        if score(best) <= score(current) + 1e-12:
            break
        current = best
    schedules['observable'] = current
    chosen, value, upper = certificate(events, deps, gaps, coeff, rates, asap, alap, current)
    if abs(score(chosen) - value) > 1e-10:
        raise ValueError('exposure model mismatch')
    schedules['certified'] = chosen
    for times in schedules.values():
        if any(times[v]-times[u]<lag for u,v,lag in deps) or times[-1]!=asap[-1]:
            raise ValueError('invalid Max-Cut schedule')
    return [(name, start, score(start)) for name, start in schedules.items()], iteration+1, upper


def expected_cut(probabilities, edges):
    bitstrings = np.arange(len(probabilities))
    return float(sum(probabilities @ (((bitstrings >> a) ^ (bitstrings >> b)) & 1) for a,b in edges)/len(edges))


def aer(cal, physical, edges, events, start, gaps, angles, thermal, *, probabilities=False):
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import depolarizing_error, thermal_relaxation_error, pauli_error
    circuit = QuantumCircuit(len(physical))
    waits = {}
    for u,v,q in gaps:
        ns = int(start[v]-start[u])-events[u].length
        if ns:
            waits.setdefault(v,[]).append((q,ns))
    for i, event in enumerate(events[1:],1):
        for q, ns in waits.get(i,()):
            site = cal.site(physical[q])
            t1, t2 = site.t1_ns, min(2 * site.t1_ns, site.t2_ns)
            if thermal:
                noise = thermal_relaxation_error(t1, t2, ns)
            else:
                p = (1-math.exp(-ns/t1))/4
                z = (1-2*math.exp(-ns/t2)+math.exp(-ns/t1))/4
                noise = pauli_error([('X',p),('Y',p),('Z',z),('I',1-2*p-z)])
            circuit.append(noise.to_instruction(),[q])
        if event.name=='finish':
            break
        wires = event.wires
        if event.name=='RZ':
            circuit.rz(angles[i],wires[0])
        elif event.name=='CX':
            circuit.cx(*wires)
            p = cal.cx(*(physical[q] for q in wires)).error
            circuit.append(depolarizing_error(4*p/3,2).to_instruction(),wires)
        else:
            getattr(circuit,event.name.lower())(*wires)
            site = cal.site(physical[wires[0]])
            p = site.h.error if event.name=='SX' else site.x.error
            circuit.append(depolarizing_error(2*p,1).to_instruction(),wires)
    circuit.save_probabilities()
    simulator = AerSimulator(method='density_matrix', max_parallel_threads=2)
    result = simulator.run(circuit, shots=1).result()
    distribution = result.data(0)['probabilities']
    return distribution if probabilities else expected_cut(distribution, edges)


def run(label):
    from qiskit.quantum_info import Statevector
    smoke = label=='smoke'
    rows = []
    devices = [Calibration(d) for d in (['Sherbrooke'] if smoke else DEVICES)]
    for width in ([6,14] if smoke else [6,10,14]):
        for seed in ([307] if smoke else range(401,421)):
            source, original, native, edges = workload(width, seed)
            reference = expected_cut(Statevector.from_instruction(source).probabilities(),original)
            for cal in devices:
                physical = chain(cal,width)
                events, angles, factors = describe(cal,physical,native)
                deps, gaps = graph(events,False,0,True)
                asap = optimize(cal,None,events,False,0,'asap',True)[0]
                alap = optimize(cal,None,events,False,0,'alap',True)[0]
                start = perf_counter()
                ideal, coeff, rates = terms(cal,physical,events,angles,factors,gaps,edges)
                if abs(reference-ideal)>1e-9:
                    raise ValueError((reference,ideal))
                options, steps, upper = retime(events,gaps,deps,coeff,rates,asap,alap)
                runtime = (perf_counter()-start)*1000
                evaluated = {}
                for name, times, predicted in options:
                    simulation = thermal = None
                    if width==6 and (smoke or seed < 404):
                        if tuple(times) not in evaluated:
                            evaluated[tuple(times)] = tuple(aer(cal,physical,edges,events,times,gaps,angles,t)
                                                            for t in (False,True))
                        simulation, thermal = evaluated[tuple(times)]
                        if abs(simulation-predicted)>1e-8:
                            raise ValueError((predicted,simulation))
                    rows.append(dict(device=cal.name, width=width, seed=seed, physical=physical,
                                     schedule=name, edges=len(edges), cx=native.count_ops()['cx'], terms=len(coeff),
                                     deadline_ns=asap[-1], ideal=reference, predicted=predicted, aer=simulation,
                                     thermal=thermal, steps=steps, compile_ms=runtime,
                                     upper_bound=upper, optimality_gap=upper-predicted))
            if seed%5==0 or smoke:
                print(width,seed,len(rows),flush=True)
        write_csv(OUT/label/'maxcut.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    run(parser.parse_args().label)
