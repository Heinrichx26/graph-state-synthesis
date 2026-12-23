"""Global bound on the window-dependent Pauli loss over coherent and measured spans."""
from dataclasses import dataclass
from heapq import heappush, heappop
from math import inf

from .bus_optimizer import Label, Envelope
from .bus_schedule import lower
from .bus_transfer import terms, missing_x


@dataclass(frozen=True)
class Solution:
    spans: tuple
    first: int
    value: float
    bound: float
    nodes: int

    def trace(self, lib, feedback):
        return lower(lib, self.spans, feedback, self.first, align=True)


class TransferOptimizer:
    def __init__(self, lib):
        self.lib = lib
        self.arcs = {}
        self.coefficients = {}
        self.direct = []
        self.window = -1
        for k in range(lib.n):
            s = lib.span(0, lib.n, k)
            self.direct.append((s, terms(lib, s)[0][0]))

    def prepare(self, window):
        if window <= self.window:
            return
        for b in range(1, self.lib.n + 1):
            for a in range(b):
                if a == 0 and b == self.lib.n:
                    continue
                options = self.arcs.setdefault((a, b), [])
                for k in range(a, b):
                    span = self.lib.span(a, b, k)
                    if self.window < span.duration <= window:
                        self.coefficients[span] = terms(self.lib, span)
                        options.append((span, self.coefficients[span]))
                options.sort(key=lambda item: item[0].duration)
        self.window = window

    def relax(self, lo, hi, feedback, fixed, center, reset_limits):
        # Use hi for feasibility and lo for loss. Every span slope is
        # nonnegative, hence this relaxes every feasible window in [lo,hi].
        n = self.lib.n
        vertices = range(n + 1) if fixed is None else (0, *fixed, n)
        dp = {}
        winner, last_early = None, None
        for idx in range(1, len(vertices)):
            b = vertices[idx]
            if b < n and reset_limits[b] < lo:
                dp[b] = [[Envelope([]) for _ in range(2)] for _ in range(2)]
                continue
            starts = vertices[:idx] if fixed is None else (vertices[idx - 1],)
            labels = [[], []]
            single = [[], []]
            for a in starts:
                if a == 0 and b == n:
                    continue
                for span, coef in self.arcs.get((a, b), ()):
                    if span.duration >= hi:
                        break
                    if center and span.pivot != (a + b - 1) // 2:
                        continue
                    for early in (0, 1):
                        c, w, f = coef[early]
                        cost = c + w * lo + f * feedback
                        if a == 0:
                            single[early].append(Label(cost, span, None))
                            continue
                        for standalone in (0, 1):
                            prefix = dp[a][standalone][1 - early].best(hi - span.duration)
                            if prefix is None:
                                continue
                            value = prefix.cost + cost
                            if b == n and standalone and not early:
                                value += missing_x(self.lib)
                            if b != n:
                                labels[early].append(Label(value, span, prefix))
                            elif winner is None or value < winner.cost:
                                winner, last_early = Label(value, span, prefix), early
            dp[b] = [[Envelope(group) for group in block] for block in (labels, single)]
        if winner is None:
            return None
        spans = winner.path()
        first = len(spans) % 2 if last_early == 0 else (len(spans) - 1) % 2
        return spans, first, winner.cost

    def solve(self, deadline, feedback, *, fixed=None, center=False, max_nodes=None, recycle=False):
        if fixed is not None and tuple(sorted(set(fixed))) != tuple(fixed):
            raise ValueError('cut positions must be strictly increasing')
        lib = self.lib
        best, plan, first = inf, (), 0
        if not fixed:
            for span, score in self.direct:
                if center and span.pivot != (lib.n - 1) // 2:
                    continue
                if span.duration <= deadline and score < best:
                    best, plan = score, (span,)
        limit = deadline - lib.overhead(feedback)
        reset_limits = [limit] * (lib.n + 1)
        if recycle:
            for q in range(1, lib.n):
                reset_limits[q] -= max(0, lib.bus.sites[q].reset_ns - feedback - lib.action)
            limit = max(reset_limits[1:-1], default=0)
        nodes = 0
        queue = []
        if limit > 0 and (fixed is None or fixed):
            self.prepare(limit)
            queue.append((-inf, 0, limit))
        while queue and (max_nodes is None or nodes < max_nodes):
            lower_bound, lo, hi = heappop(queue)
            if lower_bound >= best - 1e-12:
                continue
            nodes += 1
            result = self.relax(lo, hi, feedback, fixed, center, reset_limits)
            if result is None:
                continue
            spans, orientation, bound = result
            if bound >= best - 1e-12:
                continue
            needed = lib.duration(spans, feedback) - lib.overhead(feedback)
            slope = sum(self.coefficients[span][i % 2 == orientation][1]
                        for i, span in enumerate(spans))
            score = bound + (needed - lo) * slope
            latest = min(reset_limits[span.left] for span in spans[1:])
            if needed <= latest and score < best:
                best, plan, first = score, spans, orientation
            if needed <= lo or bound >= best - 1e-12:
                continue
            mid = min(needed - 1, latest, (lo + hi) // 2)
            heappush(queue, (bound, lo, mid))
            heappush(queue, (bound, mid + 1, hi))
        if not plan:
            return None
        bound = min(best, queue[0][0]) if queue else best
        return Solution(plan, first, best, bound, nodes)

    def equal_spacing(self, deadline, feedback, recycle=False):
        """All segment counts and distinct offsets, each with optimized pivots and timing."""
        n = self.lib.n
        best = self.solve(deadline, feedback, fixed=(), recycle=recycle)
        available = deadline - self.lib.overhead(feedback)
        if available <= 0:
            return best
        self.prepare(available)
        for count in range(2, n + 1):
            grids = {tuple((n * i + offset) // count for i in range(1, count))
                     for offset in range(count)}
            for cuts in sorted(grids):
                pairs = list(zip((0, *cuts), (*cuts, n)))
                fastest = [self.arcs[p][0][0].duration if self.arcs[p] else inf for p in pairs]
                limit = available
                if recycle:
                    reset = max(self.lib.bus.sites[q].reset_ns for q in cuts)
                    limit -= max(0, reset - feedback - self.lib.action)
                if any(a + b > limit for a, b in zip(fastest, fastest[1:])):
                    continue
                sol = self.solve(deadline, feedback, fixed=cuts, recycle=recycle)
                if sol is not None and (best is None or sol.value < best.value):
                    best = sol
        return best
