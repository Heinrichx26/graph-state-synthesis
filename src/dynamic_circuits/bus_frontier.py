"""Deadline-constrained channel fidelity from Pauli loss vectors and Pareto labels."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numba import njit

from .bus_factorization import factor_window, groups
from .bus_schedule import Trace, lower
from .bus_transfer import terms, missing_x
from .bus_weights import improve, supported


@lru_cache(maxsize=256)
def support(*forms):
    return np.array([float(any((p & f).bit_count() % 2 for f in forms)) for p in range(1, 16)])


def spectrum(lib, span):
    # Constants independent of the window may be scalar zero.
    return np.array([[np.broadcast_to(v, (15,)) for v in part] for part in terms(lib, span, support)])


def fidelity(loss, bell=False, prep=1.):
    factors = np.exp(-loss)
    if bell:
        # XX, ZZ, YY correspond to endpoint masks 5, 10, 15. Under
        # the inverse CX, ZZ becomes IZ and skips the initial Hadamard.
        return (1 + prep * (factors[4] + factors[14]) + factors[9]) / 4
    return (5 + factors.sum()) / 20


@njit(cache=__name__.startswith('dynamic_circuits.'))
def dominated(buffer, first, end, vector):
    # Labels enter in increasing order of the last span duration. A cheaper
    # stored prefix can accept every continuation available to this label.
    for j in range(first, end):
        for k in range(len(vector)):
            if buffer[j, k] > vector[k]:
                break
        else:
            return True
    return False


@njit(cache=__name__.startswith('dynamic_circuits.'))
def dominated_with_suffix(labels, factors, first, end, candidate, low, high):
    # For any compatible suffix s, compare two complete channel scores as
    # (candidate - saved) dot s. Maximize this difference over a box
    # containing all suffix factors. Earlier labels have shorter last arcs.
    for j in range(first, end):
        advantage = 0.
        slot = j - first
        for k in range(len(candidate)):
            factor = factors[slot, k] if slot < len(factors) else math.exp(-labels[j, k])
            delta = candidate[k] - factor
            advantage += delta * (high[k] if delta > 0. else low[k])
        if advantage <= 0.:
            return True
    return False


@njit(cache=__name__.startswith('dynamic_circuits.'))
def sum_factors(values, scale):
    score = 0.
    for i, val in enumerate(values):
        score += scale[i] * math.exp(-val)
    return score


@njit(cache=__name__.startswith('dynamic_circuits.'))
def suffix_bounds(n, starts, child_start, children, arcs, constants, slopes, correction, limits, window):
    # Each Pauli coordinate may select a different suffix. The resulting
    # sum upper bounds every completion of a prefix ending at this arc.
    dim = len(correction)
    future = np.full((len(arcs), 2, dim), np.inf)
    envelope = np.full((n+1, 2, dim), np.inf)
    # A reverse scan admits more successors as the incoming duration falls.
    for b in range(n, 0, -1):
        if b < n and limits[b] < window:
            continue
        cursor = child_start[b]
        for edge in range(starts[b+1]-1, starts[b]-1, -1):
            a, duration = arcs[edge, 0], arcs[edge, 1]
            if duration >= window:
                continue
            if b == n:
                future[edge, :, :] = 0.
                continue
            while cursor < child_start[b+1]:
                child = children[cursor]
                if arcs[child, 1] + duration > window:
                    break
                cursor += 1
                for early in range(2):
                    for k in range(dim):
                        val = (constants[child, early, k] + window * slopes[child, early, k]
                               + future[child, early, k])
                        envelope[b, early, k] = min(envelope[b, early, k], val)
            for early in range(2):
                for k in range(dim):
                    value = envelope[b, 1-early, k]
                    if a == 0 and early:
                        value += min(0., correction[k])
                    future[edge, early, k] = value
    return future


@njit(cache=__name__.startswith('dynamic_circuits.'))
def relax(n, starts, arcs, constants, slopes, correction, limits, window, capacity,
          scale, future, cutoff, negative_max=None, projection=True, factor_cache=4096,
          terminal_adjustment=None):
    # The first-span classes preserve the special correction of a two-span
    # circuit. Each row of history stores the last arc and the previous row.
    dim = len(correction)
    losses = np.empty((capacity, dim))
    history = np.empty((capacity, 2), dtype=np.int64)
    ranges = np.zeros((n+1, 4, 2), dtype=np.int64)
    count, last, orientation, optimum = 0, -1, 0, -1.
    source = np.zeros(dim)
    # Only the current endpoint and orientation class uses the exponentials.
    # Reuse its scratch space and recompute overflow entries from exact losses.
    cache = min(capacity, factor_cache) if negative_max is not None else 0
    factors = np.empty((cache, dim))
    clip = negative_max is not None and projection and dim in (4, 15)
    polygon = np.empty((2, capacity + 12 if clip else 0, 2))
    candidate = np.empty(dim)
    high, low = np.empty(dim), np.empty(dim)
    vec = np.empty(dim)
    optimistic = np.empty(dim)
    for b in range(1, n+1):
        if b < n and limits[b] < window:
            continue
        for cls in range(4):
            early = cls % 2
            begin = count
            for edge in range(starts[b], starts[b+1]):
                a, duration = arcs[edge, 0], arcs[edge, 1]
                if duration >= window:
                    break
                if (a == 0) != (cls >= 2):
                    continue
                for k in range(dim):
                    source[k] = constants[edge, early, k] + window * slopes[edge, early, k]
                if math.isinf(source[0]) or math.isinf(future[edge, early, 0]):
                    continue
                if negative_max is not None and b != n:
                    for k in range(dim):
                        weight = scale[k]
                        low[k] = weight * math.exp(negative_max[edge, early, k])
                        high[k] = weight * math.exp(-future[edge, early, k])
                for single in range(1 if a == 0 else 2):
                    pred = 1-early + 2*single
                    left = ranges[a, pred, 0] if a else -1
                    right = ranges[a, pred, 1] if a else 0
                    for j in range(left, right):
                        if a and arcs[history[j, 0], 1] + duration > window:
                            break
                        for k in range(dim):
                            vec[k] = source[k] + (losses[j, k] if a else 0.)
                        if b == n:
                            score = 0.
                            for k in range(dim):
                                adjust = 0.
                                if single and not early:
                                    adjust = (correction[k] if terminal_adjustment is None else
                                              terminal_adjustment[edge-starts[n],k])
                                weight = scale[k]
                                score += weight * math.exp(-vec[k] - adjust)
                            if score <= optimum:
                                continue
                            last, orientation, optimum = count, early, score
                        else:
                            for k in range(dim):
                                optimistic[k] = vec[k] + future[edge, early, k]
                            if sum_factors(optimistic, scale) <= cutoff:
                                continue
                            if negative_max is not None:
                                for k in range(dim):
                                    candidate[k] = math.exp(-vec[k])
                                if dominated_with_suffix(losses, factors, begin, count, candidate, low, high):
                                    continue
                                if clip and not supported(losses, begin, count, vec, candidate,
                                                               low, high, cutoff, polygon):
                                    continue
                            elif dominated(losses, begin, count, vec):
                                continue
                        if count == capacity:
                            return -2., np.empty(0, dtype=np.int64), 0, count
                        history[count, 0], history[count, 1] = edge, j
                        for k in range(dim):
                            losses[count, k] = vec[k]
                            if b != n and count - begin < cache:
                                factors[count - begin, k] = candidate[k]
                        count += 1
            ranges[b, cls, 0], ranges[b, cls, 1] = begin, count
    path = np.empty(n, dtype=np.int64)
    size = 0
    while last >= 0:
        path[size] = history[last, 0]
        last = history[last, 1]
        size += 1
    return optimum, path[:size][::-1], (orientation + size) % 2, count


@dataclass(frozen=True)
class Design:
    trace: Trace
    value: float
    upper: float
    nodes: int
    labels: int


class LabelLimit(RuntimeError):
    def __init__(self, window, capacity):
        self.window = int(window)
        super().__init__(f'window {window} exceeded {capacity} labels')


class FidelityOptimizer:
    def __init__(self, lib, deadline, feedback, *, scenarios=None, weights=None):
        self.lib = lib
        self.feedback = feedback
        self.scenarios = (lib,) if scenarios is None else tuple(scenarios)
        if not self.scenarios or any(s.n != lib.n or s.bus.physical != lib.bus.physical
                                     for s in self.scenarios):
            raise ValueError('scenario layouts must match')
        if any((s.t != lib.t or s.h != lib.h or s.read != lib.read or s.action != lib.action or
                s.reset != lib.reset) for s in self.scenarios):
            raise ValueError('scenario timing must match')
        self.scenario_count = len(self.scenarios)
        self.set_weights(np.ones(15) if weights is None else weights)
        self.limit = deadline - lib.overhead(feedback)
        self.direct = []
        self.spans = []
        before = [set() for _ in lib.t]
        after = [set() for _ in lib.t]
        starts = [0]
        for b in range(1, lib.n + 1):
            starts.append(len(self.spans))
            arcs = []
            for a in range(b-1, -1, -1):
                if lib.t[b]-lib.t[a] >= self.limit:
                    break
                if a == 0 and b == lib.n:
                    continue
                for k in range(a, b):
                    span = lib.span(a, b, k)
                    if span.duration < self.limit:
                        arcs.append(span)
                        before[b].add(span.duration)
                        after[a].add(span.duration)
            self.spans.extend(sorted(arcs, key=lambda s:s.duration))
        for k in range(lib.n):
            span = lib.span(0, lib.n, k)
            if span.duration <= deadline:
                losses = np.array([spectrum(s, span)[0, 0] for s in self.scenarios])
                self.direct.append((span, losses[0] if self.scenario_count == 1 else losses))
        self.windows = np.array(sorted({x+y for left,right in zip(before,after) for x in left for y in right
                                        if x+y <= self.limit}), dtype=np.int64)
        self.starts = np.array(starts + [len(self.spans)], dtype=np.int64)
        self.arcs = np.array([(s.left, s.duration) for s in self.spans], dtype=np.int64)
        self.children = np.array(sorted(range(len(self.spans)),
                                        key=lambda i:(self.spans[i].left, self.spans[i].duration)), dtype=np.int64)
        self.child_start = np.searchsorted([self.spans[j].left for j in self.children], np.arange(lib.n+2))
        if self.spans:
            coef = np.concatenate([np.array([spectrum(s, span) for span in self.spans])
                                   for s in self.scenarios], axis=3)
            self.constant = coef[:, :, 0] + feedback * coef[:, :, 2]
            self.feedback_rates = coef[:, :, 2]
            self.slopes = coef[:, :, 1]
            if self.slopes.min() < 0 or self.feedback_rates.min() < 0:
                raise ValueError('negative duration coefficient')
        self.correction = missing_x(lib, support)
        if self.scenario_count > 1:
            self.correction = np.concatenate([missing_x(s, support) for s in self.scenarios])

    def set_weights(self, weights):
        values = np.array(weights, dtype=float)
        if (values.shape != (15,) or not np.isfinite(values).all() or
                values.min() < 0 or values.max() == 0):
            raise ValueError('fifteen finite nonnegative weights with positive sum are required')
        values /= values.max()
        self.weights = values * (15 / values.sum())

    def score(self, loss, bell=False, prep=1.):
        if bell:
            return fidelity(loss, bell, prep)
        values = np.exp(-loss.reshape(self.scenario_count, 15)) @ self.weights
        return float((5 + values.mean()) / 20)

    def solve(self, deadline, *, recycle=False, bell=False, lengths=None, profile=None,
              suffix_pruning=False, max_labels=None, warm_start=False, projection=True,
              feedback_ns=None, factor_cache=4096, factorized=False):
        lib = self.lib
        feedback = self.feedback if feedback_ns is None else feedback_ns
        if feedback < 0:
            raise ValueError('negative feedback latency')
        if profile is not None and recycle:
            raise ValueError('profile indexes endpoint completion')
        if bell and self.scenario_count > 1:
            raise ValueError('Bell objective is not defined for mixed calibrations')
        if bell and factorized:
            raise ValueError('Bell-state search already uses three independent coordinates')
        if bell and not np.array_equal(self.weights,np.ones(15)):
            raise ValueError('custom weights apply to the channel objective')
        limit = deadline - lib.overhead(feedback)
        if limit > self.limit:
            raise ValueError('deadline outside prepared range')
        limits = np.full(lib.n+1, limit, dtype=np.int64)
        if recycle:
            for i, site in enumerate(lib.bus.sites[1:-1], 1):
                limits[i] -= max(0, site.reset_ns - feedback - lib.action)
        best, plan, first = -1., None, 0
        prep = 1 - 2 * lib.bus.sites[0].h.error
        for span, loss in self.direct:
            if span.duration <= deadline:
                score = self.score(loss, bell, prep)
                if profile is not None:
                    profile.append((span.duration, score, (span,), 0))
                if score > best:
                    best, plan = score, (span,)
        end = int(self.windows.searchsorted(limit, side='right'))
        windows = self.windows[:end]
        nodes = peak = 0
        capacity = max(512, len(self.spans)*3)
        if max_labels is not None:
            capacity = min(max_labels, capacity)
        if end:
            dims = [4, 9, 14] if bell else list(range(15*self.scenario_count))
            constant = self.constant
            if feedback != self.feedback:
                constant = constant + (feedback-self.feedback)*self.feedback_rates
            const = np.ascontiguousarray(constant[:, :, dims])
            slope = np.ascontiguousarray(self.slopes[:, :, dims])
            correction = self.correction[dims]
            if lengths is not None:
                excluded = [i for i,s in enumerate(self.spans) if s.right-s.left not in lengths]
                const[excluded] = np.inf
                if suffix_pruning:
                    incoming = [set() for _ in lib.t]
                    outgoing = [set() for _ in lib.t]
                    for span in self.spans:
                        if span.right-span.left in lengths:
                            incoming[span.right].add(span.duration)
                            outgoing[span.left].add(span.duration)
                    windows = sorted({a+b for left,right in zip(incoming,outgoing)
                                      for a in left for b in right if a+b <= limit})
            if suffix_pruning and not factorized:
                negative = np.where(np.isfinite(const), -const, np.inf)
                neg_slope = -slope
                neg_correction = -correction
            scale = np.array([prep, 1., prep]) if bell else np.tile(self.weights,self.scenario_count)
            adjustment = None
            if factorized:
                scale, masks, ratios = groups(self.weights, self.scenario_count)
                full_const, full_slope = const, slope
                slope = np.zeros((len(self.arcs),2,len(scale)))
                neg_slope = slope
        # A fastest feasible realization uses either a direct span or a
        # window equal to the sum of two neighboring span durations.
        for window in windows:
            nodes += 1
            if factorized:
                const, adjustment = factor_window(self.arcs, self.starts[lib.n], full_const,
                                                  full_slope, self.correction, window, masks, ratios)
                correction = adjustment.min(axis=0)
                if suffix_pruning:
                    neg_correction = -adjustment.max(axis=0)
                    negative = np.where(np.isfinite(const), -const, np.inf)
            future = suffix_bounds(lib.n, self.starts, self.child_start, self.children, self.arcs,
                                   const, slope, correction, limits, window)
            negative_max = None
            if suffix_pruning:
                negative_max = suffix_bounds(lib.n, self.starts, self.child_start, self.children, self.arcs,
                                             negative, neg_slope, neg_correction, limits, window)
            # Direct solutions may finish later than the current window.
            # Only earlier feasible plans may prune a latency profile.
            target = best
            if profile is not None:
                horizon = window + lib.overhead(feedback)
                target = max((v for t,v,_,_ in profile if t <= horizon), default=-1.)
            offset = 4 if factorized else 5
            cutoff = (4 * target - 1 if bell else
                      self.scenario_count * (20 * target - offset)) - 1e-12
            seed = -1.
            if suffix_pruning or warm_start:
                cost = const if factorized else const + window * slope
                seed, chain, side = improve(lib.n, self.starts, self.arcs, cost,
                                            correction, limits, window, scale, scale, adjustment)
                cutoff = max(cutoff, seed - 1e-12)
            while True:
                value, path, orientation, size = relax(lib.n, self.starts, self.arcs, const, slope,
                                                        correction, limits, window, capacity, scale,
                                                        future, cutoff, negative_max, projection, factor_cache,
                                                        adjustment)
                if value != -2.:
                    break
                if max_labels is not None and capacity >= max_labels:
                    raise LabelLimit(window, capacity)
                capacity *= 2
                if max_labels is not None:
                    capacity = min(max_labels, capacity)
            if seed > value:
                value, path, orientation = seed, chain, side
            peak = max(peak, size)
            if value < 0:
                continue
            candidate = ((1 + value) / 4 if bell else
                         (offset * self.scenario_count + value) / (20 * self.scenario_count))
            if candidate <= target:
                continue
            spans = tuple(self.spans[i] for i in path)
            needed = lib.duration(spans, feedback) - lib.overhead(feedback)
            loss = sum(constant[j, int(i % 2 == orientation)] +
                       needed * self.slopes[j, int(i % 2 == orientation)] for i,j in enumerate(path))
            if len(path) == 2 and orientation == 0:
                loss += self.correction
            score = self.score(loss, bell, prep)
            if score < candidate - 1e-10:
                raise ValueError('inconsistent loss vector')
            if profile is not None:
                profile.append((needed + lib.overhead(feedback), score, spans, orientation))
            if score > best:
                best, plan, first = score, spans, orientation
        if plan is None:
            return None
        trace = lower(lib, plan, feedback, first, align=True)
        if (trace.released if recycle else trace.ready) > deadline:
            raise ValueError('deadline exceeded')
        return Design(trace, best, best, nodes, peak)

    def balanced(self, deadline, recycle=False, profile=None, *, suffix_pruning=False, max_labels=None,
                 factorized=False):
        # Any permutation of two consecutive lengths, including every grid.
        sizes = {self.lib.n // count for count in range(2, self.lib.n + 1)}
        solutions = [self.solve(deadline, recycle=recycle, lengths=(k, k+1), profile=profile,
                                suffix_pruning=suffix_pruning, max_labels=max_labels, factorized=factorized)
                     for k in sorted(sizes)]
        return max(filter(None, solutions), key=lambda choice:choice.value, default=None)
