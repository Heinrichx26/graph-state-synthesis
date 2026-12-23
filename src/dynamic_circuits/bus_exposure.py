"""A posteriori upper envelope for a signed sum of attenuated Pauli terms."""
import numpy as np
from scipy.sparse import coo_matrix

from .bus_retime import linear_schedule


def certificate(events, deps, gaps, coeff, rates, earliest, latest, incumbent):
    # Aggregate incidences before taking intervals, cancelling adjacent waits.
    if not gaps:
        score = .5 + float(np.sum(coeff))
        return incumbent, score, score
    u, v, _ = np.asarray(gaps).T
    idx = np.arange(len(gaps))
    incidence = coo_matrix((np.r_[-np.ones(len(u)), np.ones(len(v))],
                            (np.r_[idx, idx], np.r_[u, v])), shape=(len(u), len(events)))
    linear = (rates @ incidence).tocsr()
    durations = np.asarray([e.length for e in events])[u]
    offset = rates @ durations
    center = (earliest + latest) / 2
    radius = abs(linear) @ ((latest - earliest) / 2)
    midpoint = linear @ center - offset
    low = np.maximum(0., midpoint - radius - 1e-12)
    high = np.maximum(low, midpoint + radius + 1e-12)
    # The chord majorizes a positive exponential term on the interval.
    # The tangent majorizes a negative term at every feasible point.
    diff = high - low
    ratio = np.divide(np.expm1(-diff), diff, out=-np.ones_like(diff), where=diff > 0)
    base = coeff * np.exp(-low)
    best = incumbent
    anchor = linear @ incumbent - offset
    if np.any(anchor < low - 1e-9) or np.any(anchor > high + 1e-9):
        raise ValueError('invalid loss bounds')
    value = .5 + float(coeff @ np.exp(-anchor))
    bound = np.inf
    for _ in range(5):
        tangent = coeff * np.exp(-anchor)
        slope = np.where(coeff > 0, base * ratio, -tangent)
        intercept = np.where(coeff > 0, base - slope * low, tangent * (1 + anchor))
        prices = -(rates.T @ slope)
        factor = max(float(np.max(np.abs(prices))), 1e-16)
        proposal, dual = linear_schedule(earliest, deps, gaps, prices / factor, dual_bound=True)
        if (proposal < earliest).any() or (proposal > latest).any():
            raise ValueError('LP proposal outside the feasible time bounds')
        upper = .5 + float(intercept.sum() + prices @ durations - factor * dual)
        bound = min(bound, upper + 1e-12 * (1 + np.abs(coeff).sum()))
        at = linear @ proposal - offset
        score = .5 + float(coeff @ np.exp(-at))
        if score > value + 1e-13:
            value, best = score, proposal
        if bound < value - 1e-10:
            raise ValueError('upper bound below feasible schedule')
        if np.max(np.abs(anchor - at)) < 1e-12 or bound - value < 1e-10:
            break
        anchor = at
    return best, value, max(bound, value)
