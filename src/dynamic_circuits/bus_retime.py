"""Schedule a fixed Clifford program by minimizing its mean log stabilizer loss."""
from dataclasses import dataclass
from math import pi

import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import stim

from .bus_application_channel import apply_native, stabilizer_transfer, walsh
from .bus_channel import idle
from .bus_routing import LINE


@dataclass(frozen=True)
class Event:
    name: str
    wires: tuple
    length: int
    controls: tuple = ()
    group: int = -1


def clifford_events(circuit, jobs, choices, frame):
    """A symbolic Pauli correction in a frame can pass through the Clifford suffix."""
    ideal = stim.Circuit()
    events = [Event('start', (), 0)]
    selected = iter(choices)
    for group, (inst, (wires, duration)) in enumerate(zip(circuit.data, jobs, strict=True)):
        data = (wires[0], wires[-1]) if len(wires) > 1 else wires
        apply_native(ideal, inst, data)
        if isinstance(duration, dict):
            trace = next(selected).trace
            for op in trace.ops:
                controls = tuple((group, wires[q]) for q in op.controls)
                ns = 0 if frame and controls else op.end - op.start
                events.append(Event(op.name, tuple(wires[q] for q in op.wires), ns, controls, group))
        else:
            name = inst.operation.name.upper()
            if name == 'RZ':
                for _ in range(round(inst.operation.params[0] * 2 / pi) % 4):
                    events.append(Event('S', data, 0))
            else:
                events.append(Event(name, data, duration))
    events.append(Event('finish', LINE, 0))
    return ideal, events


def rate(site, x, z, moments):
    if moments is not None:
        transverse = .5 * (1 - moments[x])
        longitudinal = .25 * (1 + moments[x] - moments[z] - moments[x ^ z])
        return transverse / min(site.t2_ns, 2 * site.t1_ns) + longitudinal / site.t1_ns
    # A nonzero mask is active on half the stabilizer group. Two distinct
    # nonzero masks have rank two, with both zero on exactly one quarter.
    if not x:
        return .5 / site.t1_ns if z else 0.
    return .5 / min(site.t2_ns, 2 * site.t1_ns) + (.25 / site.t1_ns if z and z != x else 0.)


def idle_weights(cal, ideal, events, moments):
    padded = ideal.copy()
    padded.append('I', LINE)
    boundary = padded.to_tableau()
    x, z = {}, {}
    for j, source in enumerate(reversed(LINE)):
        pauli = boundary.z_output(source)
        for q in LINE:
            x[q] = x.get(q, 0) | (int(pauli[q] in (1, 2)) << j)
            z[q] = z.get(q, 0) | (int(pauli[q] in (2, 3)) << j)
    masks = {}
    weights = {}
    for i in range(len(events) - 1, 0, -1):
        event = events[i]
        q = event.wires[0]
        for w in event.wires:
            x.setdefault(w, 0)
            z.setdefault(w, 0)
        if event.name == 'CX':
            b = event.wires[1]
            x[b] ^= x[q]
            z[q] ^= z[b]
        elif event.name == 'S':
            z[q] ^= x[q]
        elif event.name == 'SX':
            x[q] ^= z[q]
        elif event.name == 'H':
            x[q], z[q] = z[q], x[q]
        elif event.controls:
            for key in event.controls:
                masks[key] = masks.get(key, 0) ^ (x[q] if event.name == 'Z_IF' else z[q])
        elif event.name == 'R':
            x[q] = z[q] = 0
        elif event.name == 'M':
            x[q], z[q] = 0, masks.get((event.group, q), 0)
        elif event.name not in ('finish', 'X'):
            raise ValueError(event.name)
        for w in event.wires:
            weights[i, w] = rate(cal.site(w), x[w], z[w], moments)
    if any(x.values()):
        raise ValueError('input support is inconsistent with the computational basis')
    return weights


def polarized_weights(cal, events, weights):
    # For a separable Z eigenstate the infinitesimal survival loss under
    # amplitude damping is zero for |0> and 1/T1 for |1>.
    sim = stim.TableauSimulator()
    for i, event in enumerate(events[1:], 1):
        for q in event.wires:
            sign = sim.peek_z(q)
            if sign:
                weights[i, q] = (1-sign) / (2*cal.site(q).t1_ns)
        if event.name == 'finish':
            break
        if event.name not in ('S', 'CX', 'H', 'X', 'SX'):
            raise ValueError('polarized model needs a unitary Clifford prefix')
        name = 'SQRT_X' if event.name == 'SX' else event.name
        sim.do(stim.CircuitInstruction(name, event.wires))


def graph(events, frame, feedback, ground):
    # Order real operations by wire. Measurements in each macro start together.
    data = events[-1].wires
    last = {q: 0 for q in data}
    initialized = set() if ground else set(data)
    deps, gaps, first, reads = [], [], {}, {}
    end = len(events) - 1
    for i in range(1, end + 1):
        op = events[i]
        for w in op.wires:
            if w in last:
                j = last[w]
                deps.append((j, i, events[j].length))
                if op.name != 'R' and w in initialized:
                    gaps.append((j, i, w))
            if op.name == 'R':
                initialized.discard(w)
            elif op.name not in ('S', 'RZ'):
                initialized.add(w)
            last[w] = i
        if op.name == 'M':
            reads[op.group, op.wires[0]] = i
            j = first.setdefault(op.group, i)
            if j != i:
                deps.extend([(j, i, 0), (i, j, 0)])
        if op.controls and not frame:
            for key in op.controls:
                j = reads[key]
                deps.append((j, i, events[j].length + feedback))
    for w, i in last.items():
        if w not in data:
            deps.append((i, end, events[i].length))
    return deps, gaps


def optimize(cal, ideal, events, frame, feedback, scheme, ground, moments=None):
    deps, gaps = graph(events, frame, feedback, ground)
    # Relax equal start constraints in the same pass as wire precedences.
    start = np.zeros(len(events), dtype=np.int64)
    for _ in range(len(events)):
        changed = False
        for u, v, lag in deps:
            if start[u] + lag > start[v]:
                start[v] = start[u] + lag
                changed = True
        if not changed:
            break
    else:
        raise ValueError('positive cycle in timing graph')
    if scheme == 'asap':
        return start, gaps, 0.
    if scheme == 'alap':
        late = np.full_like(start, start[-1])
        for _ in range(len(events)):
            changed = False
            for u, v, lag in reversed(deps):
                if late[v] - lag < late[u]:
                    late[u] = late[v] - lag
                    changed = True
            if not changed:
                break
        late[0] = 0
        if (late < start).any() or any(late[v] < late[u] + lag for u, v, lag in deps):
            raise ValueError('invalid ALAP schedule')
        return late, gaps, 0.
    if scheme not in ('log', 'weighted', 'polarized'):
        raise ValueError(scheme)
    weights = idle_weights(cal, ideal, events, moments)
    if scheme == 'polarized':
        polarized_weights(cal, events, weights)
    return linear_schedule(start, deps, gaps, [weights[v, w] for _, v, w in gaps])


def linear_schedule(start, deps, gaps, prices, *, dual_bound=False):
    cost = np.zeros(len(start))
    for (u, v, w), price in zip(gaps, prices, strict=True):
        cost[v] += price
        cost[u] -= price
    # The transposed incidence matrix is totally unimodular. With integer
    # delays, a basic optimal schedule uses integer nanoseconds.
    u, v, lag = np.array(deps, dtype=int).T
    rows = np.arange(len(deps))
    mat = coo_matrix((np.r_[np.ones(len(deps)), -np.ones(len(deps))],
                      (np.r_[rows, rows], np.r_[u, v])), shape=(len(deps), len(start)))
    bounds = [(0, 0)] + [(0, int(start[-1]))] * (len(start) - 1)
    result = linprog(cost * 1e6, A_ub=mat, b_ub=-lag, bounds=bounds, method='highs-ds')
    if not result.success:
        raise RuntimeError(result.message)
    best = np.rint(result.x).astype(np.int64)
    if (best[v] - best[u] < lag).any() or best[-1] != start[-1]:
        raise ValueError('invalid retiming')
    if dual_bound:
        # For Ax <= b, any lambda >= 0 gives a lower bound on min c.x by
        # minimizing (c + A.T lambda).x - b.lambda over the box. Recompute
        # the reduced costs to charge the actual dual feasibility residual.
        multiplier = np.maximum(0., -result.ineqlin.marginals / 1e6)
        residual = cost + mat.T @ multiplier
        horizon = int(start[-1])
        floor = float(lag @ multiplier + horizon * np.minimum(residual[1:], 0.).sum())
        mass = np.abs(prices).sum() + multiplier.sum()
        safety = 32 * np.finfo(float).eps * (len(gaps) + len(deps)) * horizon * mass
        return best, floor - safety
    return best, gaps, float(cost @ (start - best))


def render(cal, ideal, events, start, gaps, frame, noise=True):
    circuit = stim.Circuit()
    records, waits = {}, {}
    for u, v, w in gaps:
        duration = int(start[v] - start[u]) - events[u].length
        if duration < 0:
            raise ValueError('wire overlap')
        if duration and noise:
            waits.setdefault(v, []).append((w, duration))
    for i, event in enumerate(events[1:], 1):
        for wire, duration in waits.get(i, ()):
            idle(circuit, wire, duration, cal.site(wire))
        if event.name == 'finish':
            break
        q = event.wires[0]
        site = cal.site(q)
        if event.name == 'M':
            records[event.group, q] = len(records)
            circuit.append('M', [q], min(.5, site.measure.error) if noise else 0.)
        elif event.controls:
            for key in event.controls:
                circuit.append('C' + event.name[0], [stim.target_rec(records[key] - len(records)), q])
            if noise and event.name == 'X_IF' and not frame:
                circuit.append('DEPOLARIZE1', [q], min(.75, 1.5 * site.x.error))
        else:
            circuit.append('SQRT_X' if event.name == 'SX' else event.name, event.wires)
            if noise and event.name == 'CX':
                p = cal.cx(*event.wires).error
                circuit.append('DEPOLARIZE2', event.wires, min(15 / 16, 1.25 * p))
            elif noise and event.name in ('H', 'SX', 'X'):
                gate = site.x if event.name == 'X' else site.h
                circuit.append('DEPOLARIZE1', [q], min(.75, 1.5 * gate.error))
    circuit += ideal.inverse()
    circuit.append('M', LINE)
    for k in range(1, len(LINE) + 1):
        circuit.append('DETECTOR', [stim.target_rec(-k)])
    return circuit.with_inlined_feedback() if frame else circuit


def log_loss(circuit):
    return -.5 * sum(math.log1p(-2 * term.args_copy()[0]) for term in circuit.detector_error_model()
                     if term.type == 'error')


def evaluate(cal, circuit, jobs, choices, frame, feedback, *, scheme='weighted', ground=True, check=False, return_schedule=False):
    ideal, events = clifford_events(circuit, jobs, choices, frame)
    start, gaps, gain = optimize(cal, ideal, events, frame, feedback, scheme, ground)
    noisy = render(cal, ideal, events, start, gaps, frame)
    transfers = stabilizer_transfer(noisy)
    if check:
        noiseless = render(cal, ideal, events, start, gaps, frame, noise=False)
        if noiseless.detector_error_model().num_errors or any(noiseless.reference_detector_and_observable_signs()[0]):
            raise ValueError('invalid noiseless output')
        if scheme in ('weighted', 'log'):
            earliest = optimize(cal, ideal, events, frame, feedback, 'asap', ground)[0]
            before = render(cal, ideal, events, earliest, gaps, frame)
            if abs(log_loss(before) - log_loss(noisy) - gain) > 1e-8:
                raise ValueError('wrong propagated idle weights')
    # Maximizing a tangent lower bound to mean exp(-loss) improves fidelity.
    # Each Walsh moment prices one propagated mask in the next linear program.
    if scheme == 'weighted':
        for _ in range(8):
            moments = transfers / transfers.sum()
            walsh(moments)
            candidate, _, _ = optimize(cal, ideal, events, frame, feedback, scheme, ground, moments)
            if np.array_equal(start, candidate):
                break
            proposed = render(cal, ideal, events, candidate, gaps, frame)
            updated = stabilizer_transfer(proposed)
            if updated.mean() < transfers.mean() - 1e-9:
                raise ValueError('nonmonotone linearization')
            if updated.mean() <= transfers.mean() + 1e-12:
                break
            noisy, transfers, start = proposed, updated, candidate
    if return_schedule:
        return ideal, events, start, gaps, transfers
    return float(transfers.mean()), int(start[-1]), gain, noisy
