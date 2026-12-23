"""Compile the weighted one- and two-layer instances from Zenodo 21853607."""
from dataclasses import dataclass
import json
from time import perf_counter

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout

from .bus_annealed_swap import annealed_swap
from .bus_aoqmap import aoqmap
from .bus_calibration import Calibration
from .bus_coupling import pair, Prices
from .bus_frame_bench import simplify
from .bus_frames import Retention, replay
from .bus_hail import hail
from .bus_holdout import chain, fidelity_path
from .bus_maxcut import describe
from .bus_new_devices import calibration, DIRECTORY, NAMES
from .bus_parity import native
from .bus_placement_bench import sabre
from .bus_public_counts import ratios
from .bus_readout_bench import site_errors
from .bus_retime import optimize
from .bus_routing import verify_permutation
from .bus_tango import tango
from .bus_trajectory_search import schedule, search
from .bus_tram import candidates


SOURCES = ('native','annealed','aoqmap','tram','hail','tango')


def device_path(backend,width):
    name = backend.removeprefix('ibm_').capitalize()
    external = name in NAMES
    if external:
        cal = calibration(name)
        props = json.loads((DIRECTORY/('props_'+name.lower()+'.json')).read_text(encoding='utf8'))
        physical = fidelity_path(cal,width,props)
    else:
        cal = Calibration(name)
        physical = chain(cal,width)
    errors = site_errors(name,external)[list(physical)]
    return cal,physical,errors


def placements(cal,physical,edges,seed,*,extended=False,controls_only=False):
    n = len(physical)
    prices = Prices(cal,physical,[(i,i+1) for i in range(n-1)])
    parents = {}
    # Only the support is routed. All edge-specific rotations are emitted
    # after the schedule is fixed, with angles from the published instance.
    _,angle,mixer,(initial,_,path) = sabre(n,edges,(.32,.51),seed)
    parents['native'] = initial,path
    for name,method in [('annealed',annealed_swap),('aoqmap',aoqmap)]:
        initial,_,path,_ = method(n,edges,angle,mixer,seed)
        parents[name] = initial,path
    options = candidates(cal,physical,prices,edges,seed)
    _,initial,actions,_ = min(options,key=lambda row:prices.rank(row[2]))
    parents['tram'] = initial,tuple((a,b) for k,a,b in actions if k!='cz')
    for name,(plan,_) in [('hail',hail(n,edges)),('tango',tango(n,edges,seed))]:
        parents[name] = plan.initial,tuple((a,b) for k,a,b in plan.actions if k!='cz')
    if extended:
        from .bus_amaro import placements as amaro
        for name,initial,path in amaro(prices,edges,seed):
            parents[name] = initial,path
    ref = [schedule(prices,edges,name,*parents[name]) for name in parents]
    if controls_only:
        return ref,[],{'search_s':0.}
    start = perf_counter()
    changed,stats = search(prices,edges,parents)
    return ref,changed,dict(**stats,search_s=perf_counter()-start)


def logical_circuit(case,params):
    n = case['n']
    depth = params['depth']
    angles = params['angles']
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for step in range(depth):
        for a,b,w in case['edges']:
            qc.rzz(-angles[step]*w,a,b)
        qc.rx(2*angles[depth+step],range(n))
    score = Statevector(qc).probabilities()@ratios(case)
    if abs(score-params['ideal_approximation_ratio'])>1e-10:
        raise ValueError('published angle or weight mismatch')
    return qc,float(score)


def encode(program,tree,layer,mode):
    uniform = layer==0
    n = len(tree)
    if mode=='closure':
        frames = [Retention(tree,root,program,uniform=uniform).solve() for root in range(n)]
        frame = max(frames,key=lambda f:f.savings)
    else:
        scheme = Retention(tree,0,program,uniform=uniform)
        chosen = set(range(len(scheme.weights))) if mode=='chain' else set()
        frame = scheme.emit(chosen)
    replay(frame,n,program)
    return tuple(simplify(frame.gates,n)) if uniform else frame.gates


def compile_layers(case,params,plan,mode):
    width = case['n']
    depth = params['depth']
    angles = params['angles']
    weights = {pair(i,j):w for i,j,w in case['edges']}
    state = [plan.initial.index(i) for i in range(width)]
    tree = nx.path_graph(width)
    circuit = QuantumCircuit(width)
    circuit.h(range(width))
    for step in range(depth):
        program = plan.actions[::-1] if step%2 else plan.actions
        phases = []
        pending = weights.copy()
        for kind,a,b in program:
            if kind!='swap':
                phases.append(-angles[step]*pending.pop(pair(state[a],state[b])))
            if kind!='cz':
                state[a],state[b] = state[b],state[a]
        if pending:
            raise ValueError('uncovered edge')
        i = 0
        for gate in encode(program,tree,step,mode):
            if len(gate)==2:
                circuit.cx(*gate)
            else:
                circuit.rz(phases[i],gate[0])
                i += 1
        if i!=len(phases):
            raise ValueError('missing rotation')
        circuit.rx(2*angles[depth+step],range(width))
    return native(circuit),tuple(state.index(i) for i in range(width))


@dataclass
class Implementation:
    info: dict
    args: tuple
    fingerprint: tuple

    @property
    def rank(self):
        return self.info['loss'],self.info['duration_ns'],self.info['cx']


def examine(cal,physical,source,circuit,initial,final,arm,method,mode):
    overlap = verify_permutation(source,circuit,list(final),list(initial),zero_input=True)
    events,angles,factors = describe(cal,physical,circuit)
    start,gaps,_ = optimize(cal,None,events,False,0,'asap',True)
    risk = -sum(np.log(f) for f in factors.values())
    for u,v,q in gaps:
        wait = int(start[v]-start[u])-events[u].length
        site = cal.site(physical[q])
        risk += wait*(.5/min(site.t2_ns,2*site.t1_ns)+.25/site.t1_ns)
    record = dict(arm=arm,method=method,mode=mode,initial=initial,final=final,overlap=overlap,
                  duration_ns=int(start[-1]),cx=circuit.count_ops().get('cx',0),loss=float(risk))
    key = tuple(final),tuple((e.name,e.wires,angles.get(i)) for i,e in enumerate(events))
    return Implementation(record,(events,start,gaps,angles),key)


def compile_all(cal,physical,case,params,controls,changed):
    qc,score = logical_circuit(case,params)
    layout = SabreLayout(CouplingMap.from_line(case['n']),seed=case['generation_seed'],
                         max_iterations=3,layout_trials=8,swap_trials=8)
    routed = PassManager([layout]).run(qc)
    whole = examine(cal,physical,qc,native(routed),tuple(routed.layout.initial_index_layout()),
                    tuple(routed.layout.final_index_layout()),'control','sabre_all','ordinary')
    results = [whole]
    for arm,plans in [('control',controls),('edit',changed)]:
        for template in plans:
            for plan in template.variants():
                for mode in ('decoded','chain','closure'):
                    circuit,final = compile_layers(case,params,plan,mode)
                    results.append(examine(cal,physical,qc,circuit,plan.initial,final,arm,plan.parent,mode))
    return results,score
