"""Deadline-constrained segmentation of a calibrated bus with a single readout round."""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import product
from math import inf

from .bus_schedule import Span


@dataclass(frozen=True)
class Label:
    cost: float
    span: Span
    prefix: 'Label | None'

    def path(self):
        spans, label = [], self
        while label is not None:
            spans.append(label.span)
            label = label.prefix
        return tuple(reversed(spans))


class Envelope:
    """Prefix minima indexed by the service time of the last span."""
    def __init__(self, labels):
        self.times, self.labels = [], []
        for label in sorted(labels, key=lambda x: (x.span.duration, x.cost)):
            if not self.labels or label.cost < self.labels[-1].cost:
                self.times.append(label.span.duration)
                self.labels.append(label)

    def best(self, limit):
        i = bisect_right(self.times, limit)
        return self.labels[i - 1] if i else None


def nondominated(spans):
    best = inf
    for span in sorted(spans, key=lambda s: (s.duration, s.risk)):
        if span.risk < best:
            best = span.risk
            yield span


class Optimizer:
    def __init__(self, lib, recycle=False):
        self.lib = lib
        self.recycle = recycle
        self.options = {}
        for b in range(1, lib.n + 1):
            for a in range(b):
                self.options[a, b] = tuple(nondominated(lib.span(a, b, k) for k in range(a, b)))

    def solve(self, deadline, feedback, *, fixed=None, center=False, uniform_readout=False,
              measure_only=False):
        """Minimize accumulated gate and readout risk for an endpoint deadline.

        Adjacent spans serialize on their shared vertex. Starting even spans at
        zero and each odd span after both neighbors attains the maximum adjacent
        duration sum. Thus the previous span length suffices for extension.
        """
        lib = self.lib
        budget = deadline - lib.overhead(feedback)
        if self.recycle:
            budget -= max(0, lib.reset - feedback - lib.action)
        avg = sum(lib.read_risk[1:-1]) / (lib.n - 1)
        vertices = list(range(lib.n + 1)) if fixed is None else [0, *fixed, lib.n]
        envelopes = {}
        for index, b in enumerate(vertices[1:], 1):
            labels = []
            starts = vertices[:index] if fixed is None else [vertices[index - 1]]
            for a in starts:
                direct = a == 0 and b == lib.n
                if direct and measure_only:
                    continue
                limit = deadline if direct else budget
                choices = self.options[a, b]
                if center:
                    choices = (lib.span(a, b, (a + b - 1) // 2),)
                for span in choices:
                    if span.duration > limit:
                        break
                    parent = None
                    value = span.risk
                    if a:
                        parent = envelopes[a].best(budget - span.duration)
                        if parent is None:
                            break
                        value += parent.cost + (avg if uniform_readout else lib.read_risk[a])
                    labels.append(Label(value, span, parent))
            envelopes[b] = Envelope(labels)
        winner = envelopes[lib.n].best(inf)
        return winner.path() if winner else None

    def balanced(self, deadline, feedback):
        """Optimize all equal-spacing cut counts and all coherent pivots."""
        n = self.lib.n
        plans = []
        for count in range(1, n + 1):
            for shift in {0, count // 2, count - 1}:
                cuts = tuple((i * n + shift) // count for i in range(1, count))
                plan = self.solve(deadline, feedback, fixed=cuts)
                if plan:
                    plans.append(plan)
        return min(plans, key=self.lib.score, default=None)

    def backward_greedy(self, deadline, feedback):
        """Remove one measurement at a time, reoptimizing every pivot."""
        cuts = tuple(range(1, self.lib.n))
        current = self.solve(deadline, feedback, fixed=cuts)
        while current:
            neighbors = [self.solve(deadline, feedback, fixed=cuts[:i] + cuts[i + 1:])
                         for i in range(len(cuts))]
            new = min(filter(None, neighbors), key=self.lib.score, default=None)
            if new is None or self.lib.score(new) >= self.lib.score(current):
                break
            cuts = tuple(s.left for s in new[1:])
            current = new
        return current


def enumerate_spans(lib):
    """Exhaust all cuts and pivots independently of envelope pruning."""
    for mask in range(1 << (lib.n - 1)):
        points = [0] + [i for i in range(1, lib.n) if mask & (1 << (i - 1))] + [lib.n]
        choices = [[lib.span(a, b, k) for k in range(a, b)] for a, b in zip(points, points[1:])]
        yield from product(*choices)
