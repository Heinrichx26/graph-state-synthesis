"""End-to-end noisy output tests for the two Clifford MQT Bench workloads."""
import argparse
import ast
import csv
from math import pi
from pathlib import Path
import sys

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_channel import idle, operation_channel
from dynamic_circuits.bus_routing import LINE, auxiliary_paths, route, workload
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.run_bus_applications import assign, tasks


def apply_native(c, inst, wires):
    name = inst.operation.name
    if name == 'rz':
        angle = inst.operation.params[0] * 2 / pi
        if abs(angle - round(angle)) > 1e-8:
            raise ValueError('non-Clifford RZ')
        for _ in range(round(angle) % 4):
            c.append('S', wires)
    else:
        c.append({'cx': 'CX', 'x': 'X', 'sx': 'SQRT_X'}[name], wires)


def append_remote(c, path, subcircuit):
    for inst in subcircuit:
        targets = [path[t.value] if t.is_qubit_target else t for t in inst.targets_copy()]
        c.append(inst.name, targets, inst.gate_args_copy())


def state_test(cal, circuit, jobs, selected, *, noise):
    ideal = stim.Circuit()
    c = stim.Circuit()
    free, last = {}, {q: 0 for q in LINE}
    selected = iter(selected)
    for inst, (wires, duration) in zip(circuit.data, jobs, strict=True):
        start = max(free.get(q, 0) for q in wires)
        data = (wires[0], wires[-1]) if len(wires) > 1 else wires
        apply_native(ideal, inst, data)
        if noise:
            for q in data:
                idle(c, q, start - last[q], cal.site(q))
        if isinstance(duration, dict):
            choice = next(selected)
            trace = choice.trace
            bus = cal.bus(wires)
            append_remote(c, wires, operation_channel(bus, trace, noise))
            duration = trace.released
            ready = trace.ready
        else:
            apply_native(c, inst, wires)
            ready = duration
            if noise and inst.operation.name == 'cx':
                c.append('DEPOLARIZE2', wires, min(15 / 16, 1.25 * cal.cx(*wires).error))
            elif noise and inst.operation.name != 'rz':
                p = cal.target[inst.operation.name][wires].error
                c.append('DEPOLARIZE1', wires, min(.75, 1.5 * p))
        for q in wires:
            free[q] = start + duration
        for q in data:
            last[q] = start + ready
    end = max(free.values())
    if noise:
        for q in LINE:
            idle(c, q, end - last[q], cal.site(q))
    c += ideal.inverse()
    c.append('M', LINE)
    for i in range(1, len(LINE) + 1):
        c.append('DETECTOR', [stim.target_rec(-i)])
    return c, end


def stabilizer_transfer(c):
    # Inverse Walsh transform at zero on the complete detector distribution.
    d = c.num_detectors
    log_factors = np.zeros(1 << d)
    for item in c.detector_error_model():
        if item.type == 'error':
            mask = 0
            for t in item.targets_copy():
                if t.is_relative_detector_id():
                    mask ^= 1 << t.val
            log_factors[mask] += np.log1p(-2 * item.args_copy()[0])
    total = log_factors.sum()
    walsh(log_factors)
    return np.exp((total - log_factors) / 2)


def walsh(values):
    for j in range(len(values).bit_length() - 1):
        pairs = values.reshape(-1, 2, 1 << j)
        a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = a + b, a - b


def state_fidelity(c):
    return stabilizer_transfer(c).mean()


def run(label):
    with (OUT / label / 'applications.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    out = []
    for device in sorted({r['device'] for r in rows}):
        cal = Calibration(device)
        paths = auxiliary_paths(cal.graph)
        catalog = {}
        for row in rows:
            name = row['algorithm']
            if (row['device'] != device or name not in ('dj', 'graphstate') or row['policy'] != 'bell'
                    or row['budget'] != 'line' or row['router'] not in ('line', 'noise_rtg')):
                continue
            circuit, _ = route(workload(name), ast.literal_eval(row['edges']), int(row['chosen_seed']))
            jobs = tasks(cal, circuit, paths, catalog)
            bell = [opts['bell'][0] for _, opts in jobs if isinstance(opts, dict)]
            for policy in ('bell', 'fixed', 'grid', 'transfer'):
                for model in ('local', 'idle'):
                    choices = bell
                    if policy != 'bell' and bell:
                        choices = assign(jobs, policy, int(row['line_ns']), return_choices=True,
                                         cal=cal if model == 'idle' else None)
                    ideal, end = state_test(cal, circuit, jobs, choices, noise=False)
                    if ideal.detector_error_model().num_errors or any(ideal.reference_sample()[-len(LINE):]):
                        raise ValueError('end-to-end ideal check failed')
                    noisy, _ = state_test(cal, circuit, jobs, choices, noise=True)
                    fidelity = state_fidelity(noisy)
                    shots = 32768
                    mc = noisy.compile_detector_sampler(seed=117 + len(out)).sample(shots).any(axis=1)
                    hits = int((~mc).sum())
                    if abs(hits / shots - fidelity) > .015:
                        raise ValueError('state channel verification failed')
                    out.append(dict(device=device, algorithm=name, router=row['router'],
                                    policy=policy, objective=model, duration_ns=end, deadline_ns=row['line_ns'],
                                    remote=len(choices), measures=sum(t.measures for t in choices),
                                    fidelity=fidelity, shots=shots, successes=hits))
    write_csv(OUT / label / 'state.csv', out)
    print(len(out), max(abs(r['fidelity'] - r['successes'] / r['shots']) for r in out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
