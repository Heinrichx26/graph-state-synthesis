"""Entangle-disentangle protocols from Liao et al., PRX Quantum 6, 020331 (2025)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, load
from dynamic_circuits.bus_channel import average_fidelity, channel, verify
from dynamic_circuits.bus_scale import cases
from dynamic_circuits.bus_schedule import Builder, Library, Op
from dynamic_circuits.run_bus import FEEDBACK, write_csv


def protocol(lib, boundaries, *, unitary=False, flags=False, mirror=False):
    # Boundaries are the two data sites and the fusion ancillas in Fig. 7.
    # Each open interval is a GHZ block. The first and last sites of the
    # entire ancilla register are the two halves of the residual Bell pair.
    n = lib.n
    if boundaries[0] or boundaries[-1] != n or min(b-a for a,b in zip(boundaries, boundaries[1:])) < 3:
        raise ValueError('each block needs at least two sites')
    if unitary and len(boundaries) != 2:
        raise ValueError('Fig. 6 uses one block')
    out = Builder(lib)
    times = [0] * (n + 1)

    def cx(a, b):
        times[a] = times[b] = out.cx(a, b, max(times[a], times[b]))

    def hadamard(q):
        times[q] = out.h_group([q], times[q])

    blocks = []
    for a,b in zip(boundaries, boundaries[1:]):
        left, right = a+1, b-1
        root = (left + right + int(mirror)) // 2
        if not unitary and n > 3:
            root = max(2, min(n-2, root))
        hadamard(root)
        sides = [range(root+1, right+1), range(root-1, left-1, -1)]
        sides.sort(key=len, reverse=True)
        for side in sides:
            for q in side:
                cx(q-side.step, q)
        blocks.append((left, root, right))
    links = boundaries[1:-1]
    # Defer the decoded X frame through uncomputation. Every within-block
    # pair of X corrections cancels on the target of a disentangling CX.
    for q in links:
        cx(q-1, q)
        cx(q+1, q)
    roots = []
    for left, root, right in blocks:
        if unitary and n > 3:
            # Fig. 6, the residual endpoints drive the inward CXs.
            for q in range(root, 1, -1):
                cx(q-1, q)
            for q in range(root+1, n-1):
                cx(q+1, q)
        elif n > 3:
            # Fig. 2(a), remove the wings from their extremities inwards.
            for q in range(max(2, left), root):
                cx(q+1, q)
            for q in range(min(n-2, right), root, -1):
                cx(q-1, q)
            roots.append(root)
            hadamard(root)
    cx(0, 1)
    cx(n-1, n)
    hadamard(n-1)
    flip = (1, *links)
    phase = (*roots, n-1)
    cuts = tuple(range(1, n)) if flags else tuple(sorted(flip + phase))
    start = max(times)
    end = start + lib.read
    ready = end + FEEDBACK + lib.action
    released = ready
    for q in cuts:
        site = lib.bus.sites[q]
        out.ops.append(Op('M', (q,), start, start + site.measure.ns))
        out.ops.append(Op('R', (q,), end, end + site.reset_ns))
        released = max(released, end + site.reset_ns)
    out.ops.append(Op('Z_IF', (0,), end + FEEDBACK, end + FEEDBACK, phase))
    out.ops.append(Op('X_IF', (n,), end + FEEDBACK, ready, flip))
    return out.finish(ready, released, cuts=cuts, pivots=tuple(roots))


def detected(bus, trace, shots, seed):
    # The Choi inverse adds four final measurements. Only disentangled
    # qubits are flags. The parity records drive the real-time corrections.
    controls = {q for op in trace.ops for q in op.controls}
    flags = [i for i, q in enumerate(trace.cuts) if q not in controls]
    c = channel(bus, trace, noise=True)
    samples = c.compile_sampler(seed=seed).sample(shots)
    alive = ~samples[:, flags].any(axis=1)
    accepted = int(alive.sum())
    valid = int((alive & ~samples[:, -4:].any(axis=1)).sum())
    return dict(shots=shots, flags=len(flags), accepted=accepted, successes=valid,
                acceptance=accepted / shots, conditional=(1 + 4 * valid / accepted) / 5 if accepted else None)


def protocols(lib):
    n = lib.n
    for unitary, name in [(False, 'root'), (True, 'unitary')]:
        for mirror in (False, True):
            yield name, (0,n), mirror, protocol(lib, (0,n), unitary=unitary, mirror=mirror)
    for count in range(2, n // 3 + 1):
        # Sweep balanced block counts and three roundings of the breakpoints.
        groups = {tuple((i*n+off)//count for i in range(count+1)) for off in (0, count//2, count-1)}
        for points in sorted(groups):
            for mirror in (False, True):
                yield 'fusion', points, mirror, protocol(lib, points, mirror=mirror)


def process(args):
    job, kind, case, direction, bus, smoke = args
    lib = Library(bus)
    rows = []
    seen = set()
    for name, points, mirror, trace in protocols(lib):
        if trace in seen:
            continue
        seen.add(trace)
        verify(bus, trace)
        if name == 'root' and lib.n >= 4 and trace.count('CX') != 2 * (lib.n - 1) - 2:
            raise ValueError('Table I CX count mismatch')
        record = dict(dataset=kind, case=case, device=bus.device, size=lib.n+1, direction=direction,
                      protocol=name, groups=len(points)-1, boundaries=points, mirror=mirror,
                      ready_ns=trace.ready, released_ns=trace.released, cx=trace.count('CX'),
                      measured=len(trace.cuts), fidelity=average_fidelity(bus, trace))
        result = {}
        if name in ('root', 'unitary') and not mirror:
            flagged = protocol(lib, points, flags=True, unitary=name == 'unitary')
            verify(bus, flagged)
            result = detected(bus, flagged, 4096 if smoke else 32768, 45123 + job*10 + len(rows))
        rows.append(dict(**record, **{key:result.get(key) for key in
                                     ('shots','flags','accepted','successes','acceptance','conditional')}))
    return rows


def run(label):
    smoke = label == 'smoke'
    jobs = [('paths', i, 'forward', b) for i, b in enumerate(load(label))]
    jobs += [('chains', i, direction, b) for i, (direction, b) in enumerate(cases(label))
             if not smoke or b.length == 32]
    workers = min(4, max(1, (os.cpu_count() or 1)//4)) if not smoke else 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = pool.map(process, [(i, *job, smoke) for i,job in enumerate(jobs)])
        rows = [row for group in groups for row in group]
    write_csv(OUT / label / 'liao.csv', rows)
    print(len(jobs), len(rows), sum(r['shots'] or 0 for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
