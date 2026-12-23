"""Factor the terminal Pauli sum along a segmented remote CX path."""
import math

import numpy as np
from numba import njit


def groups(weights, count):
    # Include the identity with weight one, then remove its contribution
    # once per scenario. Either endpoint bit can be summed at its own end
    # for uniform weights. General weights retain the control Z bit.
    uniform = np.array_equal(weights,np.ones(15))
    left = (0,1,8,9) if uniform else (0,1,2,3,8,9,10,11)
    mass = np.r_[1.,weights]
    rows = []
    for mask in left:
        scale = 4. if uniform else mass[mask]+mass[mask+4]
        ratio = .5 if uniform or scale==0 else mass[mask]/scale
        rows.append((scale,ratio))
    scale, ratio = np.array(rows).T
    return np.tile(scale,count), np.array(left), np.ascontiguousarray(ratio)


@njit(cache=True)
def mixture(a,b,p):
    if p==1.:
        return a
    if p==0.:
        return b
    lower = min(a,b)
    return lower - math.log(p*math.exp(lower-a)+(1-p)*math.exp(lower-b))


@njit(cache=True)
def factor_window(arcs, last, const, slopes, correction, window, masks, ratios):
    count = len(correction)//15
    width = len(masks)
    values = np.zeros((len(arcs),2,count*width))
    adjustment = np.zeros((len(arcs)-last,count*width))
    for i in range(len(arcs)):
        if arcs[i,1]>=window or math.isinf(const[i,0,0]):
            values[i,:,:] = np.inf
            continue
        for side in range(2):
            for c in range(count):
                for j in range(width):
                    pos = width*c+j
                    mask = masks[j]
                    k = 15*c+mask-1
                    a = 0. if mask==0 else const[i,side,k] + window*slopes[i,side,k]
                    if i>=last:
                        b = const[i,side,k+4]+window*slopes[i,side,k+4]
                        value = mixture(a,b,ratios[j])
                        if not side:
                            # A two-span plan with no bit correction has a
                            # different terminal sum, specific to the last arc.
                            x = a + (correction[k] if mask else 0.)
                            y = b + correction[k+4]
                            adjustment[i-last,pos] = mixture(x,y,ratios[j])-value
                    elif arcs[i,0]==0 and width==4:
                        b = const[i,side,k+2]+window*slopes[i,side,k+2]
                        value = mixture(a,b,.5)
                    else:
                        value = a
                    values[i,side,pos] = value
    return values,adjustment
