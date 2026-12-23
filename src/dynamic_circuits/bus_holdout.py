"""Route additional MQT Bench instances before seeing calibration or scheduling scores."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import DATA, DEVICES, OUT, Calibration, fake_provider
from dynamic_circuits.bus_layout import free_layout
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import LINE, WIDTH, operations, workload
from dynamic_circuits.bus_thermal import program, propagate, validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv


@lru_cache(maxsize=64)
def chain(cal, width):
    props = getattr(fake_provider, 'Fake' + cal.name)().properties().to_dict()
    return fidelity_path(cal,width,props)


def fidelity_path(cal,width,props):
    paths = {len(v['qubits']): v['qubits'] for v in props['general_qlists'] if v['name'].startswith('lf_')}
    for size in sorted(k for k in paths if k >= width):
        for j in range(size - width + 1):
            candidate = paths[size][j:j+width]
            if all(cal.graph.has_edge(a,b) for a,b in zip(candidate, candidate[1:])):
                return tuple(candidate)
    raise ValueError('no usable layer-fidelity chain')


class Layout:
    def __init__(self, cal):
        self.device = cal.name
        self.path = chain(cal, WIDTH)
        self.physical = dict(zip(LINE, self.path))
        self.calibration = cal

    def site(self, q):
        return self.calibration.site(self.physical[q])

    def cx(self, a, b):
        return self.calibration.cx(self.physical[a], self.physical[b])

    def jobs(self, circuit):
        for gate, indices in operations(circuit):
            wires = tuple(LINE[j] for j in indices)
            if gate == 'cx':
                ns = self.cx(*wires).ns
            elif gate == 'rz':
                ns = 0
            elif gate == 'sx':
                ns = self.site(wires[0]).h.ns
            elif gate == 'x':
                ns = self.site(wires[0]).x.ns
            else:
                raise ValueError(gate)
            yield wires, ns


def application(family, seed):
    if family in ('ghz', 'dj'):
        return workload(family)
    name = f'{family}_{seed}'
    path = DATA / 'mqt' / (name + '.qasm')
    if not path.exists():
        from mqt.bench.benchmarks import bv, graphstate
        if family == 'bv':
            bits = ''.join(map(str, np.random.default_rng(seed).integers(2, size=WIDTH-1)))
            circuit = bv.create_circuit(WIDTH, hidden_string=bits)
        else:
            circuit = graphstate.create_circuit(WIDTH, degree=int(family.removeprefix('graph')), seed=seed)
        circuit.remove_final_measurements()
        circuit = transpile(circuit, basis_gates=['rz','sx','x','cx'], optimization_level=1,
                            seed_transpiler=seed)
        qasm2.dump(circuit, path)
    return QuantumCircuit(WIDTH).compose(qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS))


def predict(layout, circuit, jobs, scheme, seed):
    ideal, events, start, gaps, _ = evaluate(layout, circuit, jobs, (), False, FEEDBACK, scheme=scheme,
                                              return_schedule=True)
    args = program(layout, ideal, events, start, gaps, False)
    # Independently sampled observables for schedule selection. Validation
    # uses the complete basis and fresh noise trajectories.
    masks = np.random.default_rng(seed).choice(1 << WIDTH, 4096, replace=False)
    values = propagate(*args, masks, True, seed + 1)
    return values, start


def run(label):
    rows = []
    smoke = label == 'smoke'
    devices = [Layout(Calibration(d)) for d in (['Brisbane'] if smoke else DEVICES)]
    workload_seeds = [105] if smoke else range(201,206)
    for family in ('bv','dj','ghz','graph2','graph4'):
        for seed in workload_seeds:
            original = application(family, seed)
            circuit, initial, final, overlap = free_layout(original, seed)
            for layout in devices:
                jobs = list(layout.jobs(circuit))
                evaluations = {}
                chosen, top = 'alap', -1.
                for scheme in ('alap', 'asap', 'log', 'weighted', 'polarized'):
                    probes, start = predict(layout, circuit, jobs, scheme, 812360 + seed)
                    prediction = float(probes.mean())
                    if prediction > top + 1e-10:
                        chosen, top = scheme, prediction
                    f, ns, gain, _ = evaluate(layout, circuit, jobs, (), False, FEEDBACK, scheme=scheme, check=True)
                    key = tuple(start)
                    if key not in evaluations:
                        evaluations[key] = validate(layout, circuit, jobs, (), scheme, 2 if smoke else 3,
                                                    26660 + len(rows) * 10, False)
                    result = evaluations[key]
                    if abs(result['twirled'] - f) > 1e-9:
                        raise ValueError('schedule mismatch')
                    rows.append(dict(device=layout.device, physical=layout.path, family=family, instance=seed,
                                     initial=initial, final=final, overlap=overlap, schedule=scheme,
                                     duration_ns=ns, cx=circuit.count_ops().get('cx',0), log_gain=gain,
                                     prediction=prediction, **result))
                for row in rows[-5:]:
                    row['selected'] = row['schedule'] == chosen
            print(family, seed, len(rows), flush=True)
        write_csv(OUT / label / 'holdout.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
