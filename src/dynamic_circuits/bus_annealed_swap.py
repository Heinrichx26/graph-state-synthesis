"""SWAP encoding from Montañez-Barrera et al., Phys. Rev. Applied 26, 024012."""
from functools import lru_cache
from hashlib import sha256
import importlib.util
from pathlib import Path
import random

import networkx as nx
import requests

from .bus_parity import native
from .bus_rotation import Route


COMMIT = 'e0f33534503af007f5f1593a5dd17f84d3536489'
ORIGIN = 'https://raw.githubusercontent.com/alejomonbar/QAOA-efficient-circuit-transpilation/'
DIGESTS = {
    'SWAP_utils':'58395be9fe357e7e33aff04565038fe66d49fdf38f01468cdd0361e48a27c130',
    'simulated_annealing':'9424f0dfc773b2fcc7d4877ea3b77b4969149367c678eb6e1ee4cc81c61bce45',
}


@lru_cache(maxsize=2)
def load_module(name):
    target = Path(__file__).parent/'.cache'/COMMIT/(name+'.py')
    if not target.exists() or sha256(target.read_bytes()).hexdigest()!=DIGESTS[name]:
        response = requests.get(ORIGIN+COMMIT+'/'+name+'.py',timeout=25)
        response.raise_for_status()
        if sha256(response.content).hexdigest()!=DIGESTS[name]:
            raise ValueError('author source digest mismatch')
        target.parent.mkdir(parents=True,exist_ok=True)
        temp = target.with_suffix('.tmp')
        temp.write_bytes(response.content)
        temp.replace(target)
    spec = importlib.util.spec_from_file_location(name,target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annealed_swap(width,edges,angle,mixer,seed):
    swap = load_module('SWAP_utils')
    sa = load_module('simulated_annealing')
    graph = nx.Graph()
    graph.add_nodes_from(range(width))
    graph.add_edges_from(edges,weight=1.)
    layers = swap.SWAP_pairs(width)
    callback = dict(iterations=[],cost=[],T=[],depth=[])
    state = random.getstate()
    try:
        random.seed(seed)
        order,cost,_ = sa.simulated_annealing_func(
            graph,dict(enumerate(range(width))),layers,callback,initial_temp=.01,
            cooling_rate=.999,stop_temp=1e-8,max_iter=100000,max_reheat=5)
    finally:
        random.setstate(state)
    mapping = {v:k for k,v in order.items()}
    initial = [mapping[q] for q in range(width)]
    physical = nx.relabel_nodes(graph,mapping)
    depth = max(i for i,layer in enumerate(layers) if any(e in physical.edges for e in layer))
    used = layers[:depth+1]
    if depth==0:
        raise ValueError('the author circuit expects at least two layers')
    expected = -sum(e not in physical.edges for layer in layers[depth:] for e in layer)
    if expected!=cost:
        raise ValueError('annealing score and emitted mapping disagree')
    # The author code emits RZZ(2*gamma) and RX(-2*beta) at unit weight.
    circuit = swap.qaoa_SWAP([angle/2],[-mixer/2],physical,used)
    output = swap.qubit_order(width,depth)
    final = [output.index(q) for q in initial]
    path = tuple((a,a+1) for step in range(1,depth) for a in range(step%2,width-1,2))
    return initial,Route('annealed',0,(),native(circuit),final),path,cost
