"""Clean-bus remote CX circuits. Times are integer nanoseconds at macro boundaries."""
from dataclasses import dataclass
from math import log1p

from .bus_calibration import Bus


@dataclass(frozen=True)
class Span:
    left: int
    right: int
    pivot: int
    duration: int
    risk: float


@dataclass(frozen=True)
class Op:
    name: str
    wires: tuple[int, ...]
    start: int
    end: int
    controls: tuple[int, ...] = ()


@dataclass(frozen=True)
class Trace:
    ops: tuple[Op, ...]
    ready: int
    released: int
    cuts: tuple[int, ...]
    pivots: tuple[int, ...]

    def count(self, name):
        return sum(op.name == name for op in self.ops)


def risk(gate):
    return -log1p(-gate.error)


class Library:
    """Independent left (Z) and right (X) arms surrounding a pivot CX."""
    def __init__(self, bus: Bus):
        self.bus = bus
        self.n = bus.length
        self.h = max(q.h.ns for q in bus.sites)
        self.read = max(q.measure.ns for q in bus.sites[1:-1])
        self.action = bus.sites[-1].x.ns
        self.reset = max(q.reset_ns for q in bus.sites[1:-1])
        self.read_risk = [risk(q.measure) + risk(q.h) for q in bus.sites]
        self.t = [0]
        self.cost = [0.]
        self.hcost = [0.]
        for i, gate in enumerate(bus.forward):
            self.t.append(self.t[-1] + gate.ns)
            self.cost.append(self.cost[-1] + risk(gate))
            self.hcost.append(self.hcost[-1] + 2 * risk(bus.sites[i].h))

    def span(self, a, b, k):
        if not 0 <= a <= k < b <= self.n:
            raise ValueError('pivot outside span')
        left = self.t[k] - self.t[a]
        right = self.t[b] - self.t[k + 1] + (self.h if b > k + 1 else 0)
        duration = 2 * max(left, right) + self.bus.forward[k].ns
        error = (2 * (self.cost[b] - self.cost[a]) - risk(self.bus.forward[k])
                 + self.hcost[b] - self.hcost[k + 1])
        return Span(a, b, k, duration, error)

    def overhead(self, feedback):
        # A common two-basis-change reservation and one bulk readout epoch.
        return 2 * self.h + self.read + feedback + self.action

    def duration(self, spans, feedback):
        if len(spans) == 1:
            return spans[0].duration
        return self.overhead(feedback) + max(x.duration + y.duration for x, y in zip(spans, spans[1:]))

    def score(self, spans):
        return sum(s.risk for s in spans) + sum(self.read_risk[s.left] for s in spans[1:])


class Builder:
    def __init__(self, lib):
        self.lib = lib
        self.ops = []

    def cx(self, a, b, t):
        end = t + self.lib.bus.cx(a, b).ns
        self.ops.append(Op('CX', (a, b), t, end))
        return end

    def h_group(self, wires, t):
        for q in wires:
            self.ops.append(Op('H', (q,), t, t + self.lib.bus.sites[q].h.ns))
        return t + self.lib.h

    def bridge(self, s, start):
        a, b, k = s.left, s.right, s.pivot
        left = right = start
        for i in range(a, k):
            left = self.cx(i, i + 1, left)
        if k + 1 < b:
            right = self.h_group(range(k + 1, b), right)
        for i in range(b - 1, k, -1):
            right = self.cx(i, i + 1, right)
        mid = self.cx(k, k + 1, max(left, right))
        left = right = mid
        for i in range(k - 1, a - 1, -1):
            left = self.cx(i, i + 1, left)
        for i in range(k + 1, b):
            right = self.cx(i, i + 1, right)
        if k + 1 < b:
            right = self.h_group(range(k + 1, b), right)
        assert max(left, right) == start + s.duration

    def finish(self, ready, released, cuts=(), pivots=()):
        times = [0] * (self.lib.n + 1)
        measured = {}
        ordered = tuple(sorted(self.ops, key=lambda op: (op.start, op.end)))
        for op in ordered:
            if any(times[q] > op.start for q in op.wires):
                raise ValueError('qubit conflict')
            if any(measured[q] > op.start for q in op.controls):
                raise ValueError('out-of-order control')
            if op.name == 'M':
                measured[op.wires[0]] = op.end
            for q in op.wires:
                times[q] = op.end
        if max(times) > released or max(times[0], times[-1]) > ready:
            raise ValueError('invalid completion time')
        return Trace(ordered, ready, released, cuts, pivots)


def lower(lib, spans, feedback, first=None, *, align=False, window=None):
    """Schedule a path of atomic clean bridges by alternating conflicts."""
    if feedback < 0 or spans[0].left or spans[-1].right != lib.n:
        raise ValueError('invalid schedule')
    if any(s.right != t.left for s, t in zip(spans, spans[1:])):
        raise ValueError('disconnected spans')
    out = Builder(lib)
    pivots = tuple(s.pivot for s in spans)
    if len(spans) == 1:
        out.bridge(spans[0], 0)
        return out.finish(spans[0].duration, spans[0].duration, pivots=pivots)
    cuts = tuple(s.left for s in spans[1:])
    # This choice gives IBM's Bell-pair construction when every site is measured.
    early = (len(spans) % 2) if first is None else first
    z_read = tuple(q for i, q in enumerate(cuts, 1) if i % 2 == early)
    x_read = tuple(q for q in cuts if q not in z_read)
    needed = lib.duration(spans, feedback) - lib.overhead(feedback)
    if window is None:
        window = needed
    if window < needed:
        raise ValueError('infeasible window')
    out.h_group(z_read, 0)
    for i, span in enumerate(spans):
        start = lib.h
        if i % 2 != early:
            if align:
                start += window - span.duration
            else:
                start += max(spans[j].duration for j in (i - 1, i + 1) if 0 <= j < len(spans))
        out.bridge(span, start)
    ready = window + lib.overhead(feedback)
    m_end = ready - lib.action - feedback
    m_start = m_end - lib.read
    out.h_group(x_read, m_start - lib.h)
    released = ready
    for q in cuts:
        site = lib.bus.sites[q]
        out.ops.append(Op('M', (q,), m_start, m_start + site.measure.ns))
        out.ops.append(Op('R', (q,), m_end, m_end + site.reset_ns))
        released = max(released, m_end + site.reset_ns)
    if x_read:
        out.ops.append(Op('Z_IF', (0,), m_end + feedback, m_end + feedback, x_read))
    if z_read:
        out.ops.append(Op('X_IF', (lib.n,), m_end + feedback, ready, z_read))
    return out.finish(ready, released, cuts, pivots)
