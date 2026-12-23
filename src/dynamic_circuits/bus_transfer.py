"""Decompose the geometric mean of the 16 two-qubit Pauli transfer factors.

Each x,z entry is a four-bit linear form in the endpoint Pauli coordinates.
Noise multiplies every nonidentity Pauli on the corresponding support. The
mean negative log attenuation is additive, even on overlapping noise supports.
"""
from functools import lru_cache
from math import log

from .bus_schedule import Builder


@lru_cache(maxsize=4096)
def active(*forms):
    # Probability of a nontrivial restriction for a uniform two-qubit Pauli.
    return sum(any((z & f).bit_count() % 2 for f in forms) for z in range(16)) / 16


def idle_rate(site, x, z, support=active):
    transverse = support(x)
    longitudinal = support(x, z) - transverse
    return transverse / min(site.t2_ns, 2 * site.t1_ns) + longitudinal / site.t1_ns


def loss(probability):
    # Zero transfer factors correspond to an infinite log cost. A finite
    # floor keeps the optimizer defined on fully depolarizing calibration data.
    return -log(max(1e-15, 1 - probability))


def arc(lib, span, early, ops, support=active):
    """Return intercept, window and feedback coefficients for one span.

    Early spans start at H and late spans end at H+B. For each cut the early
    span pays the idle gap through H+B, and the late span subtracts the time
    from its first operation to H+B. These terms telescope to the true gap.
    """
    a, b, n = span.left, span.right, lib.n
    sites = lib.bus.sites
    direct = a == 0 and b == n
    start = 0 if direct else (lib.h if early else lib.h - span.duration)
    slope = int(not direct and not early)
    x = {a: 1, b: 4 if b == n else int(early)}
    z = {a: 2 if a == 0 else 8 * int(early), b: 8}
    time = {}
    cost = win = wait = 0.
    for q in (a, b):
        site = sites[q]
        if q == 0 or q == n:
            if direct:
                time[q] = span.duration
            else:
                time[q] = 2 * lib.h + lib.read + (lib.action if q == 0 else 0)
                rate = idle_rate(site, x[q], z[q], support)
                win += rate * (1 - slope)
                wait += rate
                if q == n:
                    cost += support(4, 8) * loss(2 * site.x.error)
        elif early:
            time[q] = lib.h
            win += idle_rate(site, x[q], z[q], support)
        else:
            # The left boundary of a late span is read in X, the right in Z.
            cost += support(1 if q == a else 8) * loss(2 * min(.5, site.measure.error))
            if q == a:
                time[q] = lib.h
                cost += support(1) * loss(2 * site.h.error)
                cost += (lib.h - site.h.ns) * idle_rate(site, 0, 1, support)
            else:
                time[q] = 2 * lib.h
    for op in reversed(ops):
        forms = []
        for q in op.wires:
            x.setdefault(q, 0)
            z.setdefault(q, 0)
            forms.extend((x[q], z[q]))
            if q in time:
                cost += (time[q] - start - op.end) * idle_rate(sites[q], x[q], z[q], support)
            time[q] = start + op.start
        if op.name == 'H':
            q = op.wires[0]
            cost += support(*forms) * loss(2 * sites[q].h.error)
            x[q], z[q] = z[q], x[q]
        else:
            u, v = op.wires
            cost += support(*forms) * loss((4 / 3) * lib.bus.forward[u].error)
            x[v] ^= x[u]
            z[u] ^= z[v]
    for q in (a, b):
        rate = idle_rate(sites[q], x[q], z[q], support)
        if q == 0 or q == n:
            cost += time[q] * rate
            win += slope * rate
        elif early:
            if q == a:
                cost += support(1) * loss(2 * sites[q].h.error)
                cost += (time[q] - sites[q].h.ns) * rate
        else:
            cost += (time[q] - lib.h) * rate
    return cost, win, wait


def terms(lib, span, support=active):
    out = Builder(lib)
    out.bridge(span, 0)
    return tuple(arc(lib, span, early, out.ops, support) for early in (False, True))


def missing_x(lib, support=active):
    site = lib.bus.sites[-1]
    return lib.action * idle_rate(site, 4, 8, support) - support(4, 8) * loss(2 * site.x.error)


def channel_cost(lib, spans, first, feedback, window):
    result = 0.
    for i, span in enumerate(spans):
        c, w, t = terms(lib, span)[i % 2 == first]
        result += c + w * window + t * feedback
    if len(spans) == 2 and first == 0:
        result += missing_x(lib)
    return result
