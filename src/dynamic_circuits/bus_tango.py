"""TANGO for decomposed RZZ gates, Xu et al. (2026), arXiv:2503.07331."""
import numpy as np

from .bus_bidirectional import candidates, gate_counts, layers, passes, progress


def standardize(values):
    std = values.std()
    if std<1e-12:
        return np.zeros_like(values)
    return (values-values.mean())/std


def initial_mapping(width,order):
    level = layers(order,width)
    weight = .99**(3*level-2)+.99**(3*level)
    links = np.zeros((width,width))
    for (a,b),amount in zip(order,weight,strict=True):
        links[a,b] = links[b,a] = amount
    remaining = np.argsort(-links.sum(axis=1),kind='stable')
    first = remaining[0]
    position = np.full(width,-1,dtype=int)
    position[first] = (width-1)//2
    for q in remaining[1:]:
        free = sorted(set(range(width))-set(position))
        used = position>=0
        distance = np.abs(np.subtract.outer(free,position[used]))
        placed = (1.-distance/(width-1))@links[q,used]
        vacant = np.array([int(v-1 in free)+int(v+1 in free) for v in free])
        count = np.count_nonzero(links[q,~used])
        unplaced = (vacant-count)*links[q,~used].sum()/np.maximum(1,np.maximum(vacant,count))
        score = .5*standardize(placed)+.5*standardize(unplaced)
        position[q] = free[score.argmax()]
    return tuple(map(int,position))


def choose(remaining,position,depth,decay,last):
    level = layers(remaining,len(position))
    front = level==1
    # The paper leaves k and the extended window adjustable. Use 20 CXs,
    # with all currently ready gates included before the extra lookahead.
    window = max(10,int(front.sum()))
    near = np.argsort(level,kind='stable')[:window]
    sequences,proposals = candidates(position,position[remaining[near]].ravel(),1)
    counts = gate_counts(remaining,proposals)
    a,b = remaining.T
    distances = abs(proposals[:,a]-proposals[:,b])
    first = distances[:,front].mean(axis=1)
    extra = np.repeat(np.argsort(level,kind='stable'),2)
    take = np.ones(len(extra),dtype=bool)
    take[:2*int(front.sum()):2] = False
    future = distances[:,extra[take][:20]].mean(axis=1)
    left = np.array([seq[0] for seq in sequences])
    right = left+1
    score = (first+.5*future)*np.maximum(decay[left],decay[right])
    if not counts.any():
        toward = progress(remaining,position,front)
        allowed = np.flatnonzero(np.isin(left,toward))
        return sequences[allowed[score[allowed].argmin()]]
    reward = .5*(last[left]==last[right])
    after = np.maximum(depth.max(),np.maximum(depth[left],depth[right])+3)
    refine = score+after-reward
    best = np.flatnonzero(counts==counts.max())
    return sequences[best[refine[best].argmin()]]


def tango(width,edges,seed):
    rng = np.random.default_rng(seed)
    routes = []
    for run in range(3):
        order = list(edges)
        if run:
            rng.shuffle(order)
        initial = initial_mapping(width,order)
        routes.extend(passes(initial,order,choose,3,allow_fusion=True))
    return min(routes,key=lambda r:(r.depth,r.exchanges)),len(routes)
