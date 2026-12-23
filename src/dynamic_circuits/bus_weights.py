"""Linear optimization and feasible incumbents for Pauli loss vectors."""
import math

import numpy as np
from numba import njit


@njit(cache=__name__.startswith('dynamic_circuits.'))
def weighted_path(n, starts, arcs, losses, correction, limits, window, weights, terminal_adjustment=None):
    # Maintain the best prefix for each last duration as a sorted list of
    # strict improvements. Distinguish a single arc for the two-span correction.
    costs = np.empty(len(arcs)*2)
    edges = np.empty(len(costs), dtype=np.int64)
    parents = np.empty_like(edges)
    indices = np.zeros((n+1,4,2), dtype=np.int64)
    count = 0
    terminal, orientation, best = -1, 0, math.inf
    for b in range(1, n+1):
        if b < n and limits[b] < window:
            continue
        for cls in range(4):
            early = cls % 2
            indices[b,cls,0] = count
            incumbent = math.inf
            for edge in range(starts[b], starts[b+1]):
                a, duration = arcs[edge,0], arcs[edge,1]
                if duration >= window:
                    break
                if (a == 0) != (cls >= 2) or math.isinf(losses[edge,early,0]):
                    continue
                own = 0.
                for k in range(len(weights)):
                    own += weights[k] * losses[edge,early,k]
                cost, parent = own, -1
                if a:
                    cost = math.inf
                    for single in range(2):
                        pred = 1-early + 2*single
                        left, right = indices[a,pred,0], indices[a,pred,1]
                        while left < right:
                            mid = (left+right)//2
                            if arcs[edges[mid],1] + duration <= window:
                                left = mid+1
                            else:
                                right = mid
                        if left == indices[a,pred,0]:
                            continue
                        trial = own + costs[left-1]
                        if single and not early and b == n:
                            for k in range(len(weights)):
                                delta = (correction[k] if terminal_adjustment is None else
                                         terminal_adjustment[edge-starts[n], k])
                                trial += weights[k] * delta
                        if trial < cost:
                            cost, parent = trial, left-1
                if cost < incumbent:
                    incumbent = cost
                    edges[count], parents[count], costs[count] = edge, parent, cost
                    if b == n and cost < best:
                        terminal, orientation, best = count, early, cost
                    count += 1
            indices[b,cls,1] = count
    sequence = np.empty(n, dtype=np.int64)
    vector = np.zeros(len(weights))
    size = 0
    while terminal >= 0:
        edge = edges[terminal]
        sequence[size] = edge
        for k in range(len(weights)):
            vector[k] += losses[edge,orientation,k]
        size += 1
        orientation = 1-orientation
        terminal = parents[terminal]
    if size == 2 and orientation == 0:
        if terminal_adjustment is None:
            vector += correction
        else:
            vector += terminal_adjustment[sequence[0]-starts[n]]
    return sequence[:size][::-1], orientation, vector


@njit(cache=__name__.startswith('dynamic_circuits.'))
def improve(n, starts, arcs, losses, correction, limits, window, scale, initial, terminal_adjustment=None):
    # Maximizing the supporting hyperplane at the last feasible solution can
    # only improve a convex objective. The resulting solution seeds pruning.
    weights = initial.copy()
    value = -1.
    selected, first = np.empty(0, dtype=np.int64), 0
    for _ in range(12):
        path, early, vector = weighted_path(n, starts, arcs, losses, correction, limits, window,
                                            weights, terminal_adjustment)
        if len(path) == 0:
            break
        weights = scale * np.exp(-vector)
        score = weights.sum()
        if score <= value + 1e-13:
            break
        value, selected, first = score, path, early
    return value, selected, first


@njit(cache=__name__.startswith('dynamic_circuits.'))
def supported(labels, first, end, vector, factors, low, high, cutoff, polygon):
    # An optimal path minimizes the scalar loss with weights exp(-loss) at
    # that path: the tangent to the convex score is a global lower bound.
    # Interior Pauli masks depend on the control X and target Z bits. Project
    # the necessary supporting inequalities onto their three nonzero groups.
    if end - first < 2:
        return True
    minimum = np.zeros(4)
    maximum = np.zeros(4)
    for k in range(len(factors)):
        group = k if len(factors)==4 else ((k+1) & 1) + (((k+1) & 8) >> 2)
        minimum[group] += factors[k] * low[k]
        maximum[group] += factors[k] * high[k]
    total_lo = max(minimum[1]+minimum[2]+minimum[3], cutoff-maximum[0])
    total_hi = maximum[1]+maximum[2]+maximum[3]
    if total_lo <= 1e-100:
        return True
    polygon[0,0,0], polygon[0,0,1] = 0., 0.
    polygon[0,1,0], polygon[0,1,1] = 1., 0.
    polygon[0,2,0], polygon[0,2,1] = 0., 1.
    count, side = 3, 0
    # Normalize the three group weights to sum to one. Clip to intervals
    # implied by the incumbent and the attainable suffix factors first.
    for i in range(first-6, end):
        if i < first:
            group = (first-i+1)//2
            lo = max(minimum[group], total_lo - (total_hi - maximum[group]))
            xcoef = 1. if group == 1 else (-1. if group == 3 else 0.)
            ycoef = 1. if group == 2 else (-1. if group == 3 else 0.)
            base = 1. if group == 3 else 0.
            if (first-i) % 2:
                intercept = base - lo/total_hi + 1e-12
            else:
                intercept = maximum[group]/total_lo - base + 1e-12
                xcoef, ycoef = -xcoef, -ycoef
        else:
            # An upper bound on each group's weighted mean leaves a superset
            # of the true feasible directions, including endpoint effects.
            if len(factors)==4:
                dx = labels[i,1]-vector[1]
                dz = labels[i,2]-vector[2]
                both = labels[i,3]-vector[3]
                diff = (labels[i,0]-vector[0]) * factors[0]
                offset = diff * (high[0] if diff > 0 else low[0])
            else:
                dx = max(labels[i,0]-vector[0], labels[i,2]-vector[2],
                         labels[i,4]-vector[4], labels[i,6]-vector[6])
                dz = max(labels[i,7]-vector[7], labels[i,9]-vector[9],
                         labels[i,11]-vector[11], labels[i,13]-vector[13])
                both = max(labels[i,8]-vector[8], labels[i,10]-vector[10],
                           labels[i,12]-vector[12], labels[i,14]-vector[14])
                offset = 0.
                for k in (1,3,5):
                    diff = (labels[i,k]-vector[k]) * factors[k]
                    offset += diff * (high[k] if diff > 0 else low[k])
            offset /= total_lo if offset > 0 else total_hi
            intercept = both + offset + 1e-12
            if min(dx, dz, both) + offset >= 0.:
                continue
            xcoef, ycoef = dx-both, dz-both
        if count + 2 > polygon.shape[1]:
            return True
        kept = 0
        px, py = polygon[side,count-1,0], polygon[side,count-1,1]
        prev = intercept + px*xcoef + py*ycoef
        for j in range(count):
            x, y = polygon[side,j,0], polygon[side,j,1]
            val = intercept + x*xcoef + y*ycoef
            if (val < 0.) != (prev < 0.):
                ratio = prev/(prev-val)
                polygon[1-side,kept,0] = px + ratio*(x-px)
                polygon[1-side,kept,1] = py + ratio*(y-py)
                kept += 1
            if val >= 0.:
                polygon[1-side,kept,0] = x
                polygon[1-side,kept,1] = y
                kept += 1
            px, py, prev = x, y, val
        if not kept:
            return False
        side, count = 1-side, kept
    return True
