"""Independent Heisenberg simulation of non-unital idle relaxation on frozen schedules."""
import argparse
import ast
import csv
from math import exp, sqrt
from pathlib import Path
import sys

from numba import njit
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_retime import evaluate, render
from dynamic_circuits.bus_routing import LINE, auxiliary_paths, route, workload
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks


NAMES = ('WAIT', 'CX', 'S', 'S_DAG', 'SX', 'SQRT_X_DAG', 'X', 'H', 'M', 'R', 'X_IF', 'Z_IF', 'NOISE')
WAIT, CX, S, SDG, SX, SXDG, X, H, M, R, X_IF, Z_IF, NOISE = range(len(NAMES))


def program(cal, ideal, events, start, gaps, frame):
    operations, factors, keys, waits = [], [], {}, {}

    def append(name, a, b=0, attenuation=1., transverse=1.):
        operations.append((NAMES.index(name), a, b))
        factors.append((attenuation, transverse))

    for u, v, w in gaps:
        delta = int(start[v] - start[u]) - events[u].length
        if delta > 0:
            waits.setdefault(v, []).append((w, delta))
    for i, e in enumerate(events[1:], 1):
        for w, ns in waits.get(i, ()):
            site = cal.site(w)
            append('WAIT', w, 0, exp(-ns / site.t1_ns), exp(-ns / min(site.t2_ns, 2 * site.t1_ns)))
        if e.name == 'finish':
            break
        q = e.wires[0]
        if e.name == 'M':
            keys[e.group, q] = len(keys)
            append('M', q, keys[e.group, q], 1 - 2 * cal.site(q).measure.error)
        elif e.controls:
            if frame:
                continue
            for key in e.controls:
                append(e.name, q, keys[key])
            if e.name == 'X_IF' and e.length:
                append('NOISE', q, attenuation=1 - 2 * cal.site(q).x.error)
        elif e.name == 'CX':
            append('CX', *e.wires, attenuation=max(0., 1 - 4 * cal.cx(*e.wires).error / 3))
        else:
            append(e.name, q)
            if e.name in ('SX', 'H', 'X'):
                gate = cal.site(q).x if e.name == 'X' else cal.site(q).h
                append('NOISE', q, attenuation=1 - 2 * gate.error)
    for instruction in ideal.inverse():
        qubits = [q.value for q in instruction.targets_copy()]
        if instruction.name == 'CX':
            for a, b in zip(qubits[::2], qubits[1::2]):
                append('CX', a, b)
        else:
            for q in qubits:
                append(instruction.name, q)
    size = max(max(e.wires, default=0) for e in events) + 1
    # Thermal relaxation is not covariant under X. In frame mode the
    # hardware executes no physical correction. Readout signs enter only
    # the terminal Pauli observables, including downstream measurement masks.
    read_masks = np.zeros(len(keys), dtype=np.int64)
    if frame and keys:
        detectors = render(cal, ideal, events, start, gaps, True, noise=False)
        for j, op in enumerate(t for t in detectors if t.name == 'DETECTOR'):
            for target in op.targets_copy():
                index = detectors.num_measurements + target.value
                if index < len(keys):
                    read_masks[index] ^= 1 << j
    return (np.array(operations[::-1], dtype=np.int64), np.array(factors[::-1]),
            np.array(LINE[::-1], dtype=np.int64), size, read_masks)


@njit(cache=True)
def propagate(ops, factors, data, size, read_masks, masks, thermal, seed, survival=None, force_jump=False):
    # In the adjoint channel, Z maps to p Z + (1-p) I. Sample only this
    # branching, keeping all transverse, gate and readout factors analytic.
    np.random.seed(seed)
    values = np.empty(len(masks))
    x = np.empty(size, dtype=np.int8)
    z = np.empty(size, dtype=np.int8)
    bits = np.empty(len(read_masks), dtype=np.int8)
    for j in range(len(masks)):
        live = 1.
        jumped = False
        threshold = 0.
        if force_jump and survival is not None:
            # Invert the survival probability on the no-jump trajectory
            # conditional on a first Z -> I branch. Later draws are ordinary.
            if survival[j]==1.:
                values[j] = 0.
                continue
            threshold = survival[j] + (1.-survival[j])*np.random.random()
        x[:] = 0
        z[:] = 0
        for key in range(len(read_masks)):
            bits[key] = 0
            word = masks[j] & read_masks[key]
            while word:
                bits[key] ^= 1
                word &= word - 1
        for k in range(len(data)):
            z[data[k]] = (masks[j] >> k) & 1
        weight = 1.
        for i in range(len(ops)):
            tag, a, b = ops[i, 0], ops[i, 1], ops[i, 2]
            p = factors[i, 0]
            if tag == WAIT:
                if x[a]:
                    weight *= factors[i, 1]
                elif z[a]:
                    if not thermal:
                        weight *= p
                        live *= p
                    elif force_jump and not jumped:
                        live *= p
                        if live<=threshold:
                            z[a] = 0
                            jumped = True
                    elif np.random.random() > p:
                        z[a] = 0
            elif tag == NOISE:
                if x[a] or z[a]:
                    weight *= p
            elif tag == CX:
                if x[a] or x[b] or z[a] or z[b]:
                    weight *= p
                if x[a] and z[b] and x[b] == z[a]:
                    weight = -weight
                x[b] ^= x[a]
                z[a] ^= z[b]
            elif tag == S or tag == SDG:
                if x[a] and z[a] == (tag == SDG):
                    weight = -weight
                z[a] ^= x[a]
            elif tag == SX or tag == SXDG:
                if z[a] and x[a] == (tag == SX):
                    weight = -weight
                x[a] ^= z[a]
            elif tag == H:
                if x[a] and z[a]:
                    weight = -weight
                x[a], z[a] = z[a], x[a]
            elif tag == X:
                if z[a]:
                    weight = -weight
            elif tag == X_IF:
                bits[b] ^= z[a]
            elif tag == Z_IF:
                bits[b] ^= x[a]
            elif tag == M:
                if bits[b]:
                    weight *= p
                z[a] = bits[b]
            elif tag == R:
                if x[a]:
                    weight = 0.
                    break
                z[a] = 0
        if survival is not None:
            if force_jump:
                if not jumped:
                    raise ValueError('missing conditional relaxation event')
                weight *= 1.-survival[j]
            else:
                survival[j] = live
        values[j] = 0. if x.any() else weight
    return values


def validate(cal, circuit, jobs, choices, scheme, repeats, seed, frame):
    ideal, events, start, gaps, expected = evaluate(cal, circuit, jobs, choices, frame, FEEDBACK,
                                                     scheme=scheme, return_schedule=True)
    args = program(cal, ideal, events, start, gaps, frame)
    masks = np.arange(len(expected))
    check = propagate(*args, masks, False, seed)
    error = float(np.max(np.abs(check - expected)))
    if error > 1e-8:
        raise ValueError(f'independent Pauli propagation mismatch: {error}')
    results = np.array([propagate(*args, masks, True, seed + r) for r in range(repeats)])
    se = sqrt(results.var(axis=0, ddof=1).sum() / repeats) / len(expected)
    return dict(twirled=float(expected.mean()), thermal=float(results.mean()), se=se,
                probes=len(expected), repeats=repeats, max_error=error, seed=seed)


def run(label):
    rows = []
    with (OUT / label / 'retiming.csv').open(encoding='utf8') as f:
        inputs = [r for r in csv.DictReader(f) if r['ground']=='True' and r['feasible']=='True'
                  and (r['policy'], r['schedule']) in [('bell','alap'), ('bell','weighted'),
                                                      ('grid','weighted'), ('transfer','weighted')]]
    for name in sorted({r['device'] for r in inputs}):
        cal = Calibration(name)
        paths = auxiliary_paths(cal.graph)
        catalog, cache = {}, {}
        for row in inputs:
            if row['device'] != name:
                continue
            frame = row['frame'] == 'True'
            key = row['algorithm'], row['decisions'], row['schedule'], frame, row['router']
            if key not in cache:
                circuit, _ = route(workload(key[0]), ast.literal_eval(row['edges']), int(row['seed']))
                jobs = tasks(cal, circuit, paths, catalog)
                options = [opts for _, opts in jobs if isinstance(opts, dict)]
                choices = [opts[k][i] for opts, (k, i) in zip(options, ast.literal_eval(key[1]), strict=True)]
                cache[key] = validate(cal, circuit, jobs, choices, key[2], 2 if label=='smoke' else 6,
                                      775 + 10 * len(rows), frame)
            result = cache[key]
            if abs(float(row['fidelity']) - result['twirled']) > 1e-9:
                raise ValueError('frozen schedule changed')
            rows.append(dict(device=name, algorithm=key[0], policy=row['policy'], schedule=key[2],
                             frame=frame, router=row['router'], **result))
        print(name, len(cache), flush=True)
    write_csv(OUT / label / 'thermal_state.csv', rows)
    print(len(rows), max(r['max_error'] for r in rows), max(r['se'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
