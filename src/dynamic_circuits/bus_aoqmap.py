"""Line network and partial-graph placement, Ji et al., Algorithms 1 and 5."""
from itertools import permutations

from numba import njit
import numpy as np

from .bus_coupling import pair
from .bus_rotation import emit


def network(width):
    tokens = list(range(width))
    gates = []
    for step in range(width):
        for a in range(step%2,width-1,2):
            left,right = tokens[a:a+2]
            exchange = 0<step<width-1
            gates.append((a,left,right,int(exchange)))
            if exchange:
                tokens[a],tokens[a+1] = right,left
    if len({pair(i,j) for _,i,j,_ in gates})!=width*(width-1)//2:
        raise ValueError('incomplete odd-even network')
    return np.asarray(gates,dtype=np.int32)


@njit(cache=True)
def trim(order,adjacent,gates,required,keep,front,active):
    # Remove final exchanges in reverse dependency order. A fused exchange
    # at an output becomes just a ZZ. The input sweep commutes ZZ with SWAP.
    active[:] = False
    for k in range(len(gates)-1,-1,-1):
        a,i,j,swap = gates[k]
        required[k] = adjacent[order[i],order[j]]
        keep[k] = swap and (active[a] or active[a+1])
        if keep[k] or required[k]:
            active[a] = active[a+1] = True
    active[:] = False
    cost = 0
    for k in range(len(gates)):
        a = gates[k,0]
        front[k] = keep[k] and not (active[a] or active[a+1])
        if front[k]:
            keep[k] = False
        if keep[k] or required[k]:
            active[a] = active[a+1] = True
            cost += 3 if keep[k] else 2
    return cost


@njit(cache=True)
def optimize(orders,adjacent,gates):
    required = np.empty(len(gates),dtype=np.bool_)
    keep = np.empty_like(required)
    front = np.empty_like(required)
    active = np.empty(orders.shape[1],dtype=np.bool_)
    scores = np.empty(len(orders),dtype=np.int64)
    for k,order in enumerate(orders):
        scores[k] = trim(order,adjacent,gates,required,keep,front,active)
    best = scores.argmin()
    trim(orders[best],adjacent,gates,required,keep,front,active)
    return best,scores[best],required,keep,front


def aoqmap(width,edges,angle,mixer,seed,limit=100000):
    adjacent = np.zeros((width,width),dtype=bool)
    for a,b in edges:
        adjacent[a,b] = adjacent[b,a] = True
    if width<=8:
        orders = np.array(list(permutations(range(width))),dtype=np.int32)
    else:
        rng = np.random.default_rng(seed)
        orders = rng.random((limit,width)).argsort(axis=1).astype(np.int32)
        orders[0] = np.arange(width)
    gates = network(width)
    best,cost,required,keep,front = optimize(orders,adjacent,gates)
    order = orders[best].tolist()
    actions = []
    for k,(wire,_,_,_) in enumerate(gates):
        a = int(wire)
        if front[k]:
            order[a],order[a+1] = order[a+1],order[a]
        if keep[k]:
            actions.append(('fused' if required[k] else 'swap',a,a+1))
        elif required[k]:
            actions.append(('cz',a,a+1))
    initial = [order.index(q) for q in range(width)]
    mapped = tuple(sorted(pair(initial[a],initial[b]) for a,b in edges))
    route = emit('aoqmap',best,tuple(actions),mapped,initial,angle,mixer)
    path = tuple((a,b) for kind,a,b in actions if kind!='cz')
    if sum(2 if kind=='cz' else 3 for kind,_,_ in actions)!=cost:
        raise ValueError('inconsistent CX count')
    return initial,route,path,len(orders)
