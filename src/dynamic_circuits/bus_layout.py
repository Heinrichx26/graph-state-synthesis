"""Test the pinned-layout assumption with bidirectional SABRE layout search."""
import argparse
from pathlib import Path
import sys

from qiskit import transpile
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import WIDTH, verify_permutation, workload
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import tasks
from dynamic_circuits.run_retime import WORKLOADS


def free_layout(qc, seed):
    layout = SabreLayout(CouplingMap.from_line(WIDTH), seed=seed, max_iterations=3,
                         layout_trials=8, swap_trials=8)
    routed = PassManager([layout]).run(qc)
    initial = routed.layout.initial_index_layout()
    final = routed.layout.final_index_layout()
    circuit = transpile(routed, basis_gates=['rz', 'sx', 'x', 'cx'], optimization_level=1,
                        seed_transpiler=seed)
    overlap = verify_permutation(qc, circuit, final, initial)
    return circuit, initial, final, overlap


def run(label):
    rows = []
    smoke = label == 'smoke'
    devices = [Calibration(d) for d in (['Sherbrooke'] if smoke else ['Sherbrooke', 'Kyiv', 'Quebec'])]
    for name in (['dj','graphstate_43'] if smoke else WORKLOADS):
        qc = workload(name)
        layouts = [free_layout(qc, seed) for seed in range(41, 43 if smoke else 49)]
        for cal in devices:
            pool = []
            for seed, (circuit, initial, final, overlap) in enumerate(layouts, 41):
                jobs = tasks(cal, circuit, {}, {})
                predicted, duration, _, _ = evaluate(cal, circuit, jobs, (), False, FEEDBACK)
                pool.append((predicted, -duration, seed, jobs))
            predicted, neg_duration, seed, jobs = max(pool)
            circuit, initial, final, overlap = layouts[seed - 41]
            for scheme in ('alap', 'weighted'):
                result = validate(cal, circuit, jobs, (), scheme, 2 if smoke else 6, 7710+len(rows)*10, False)
                rows.append(dict(algorithm=name, device=cal.name, schedule=scheme, input_layout=initial,
                                 output_layout=final, layout_seed=seed, trials=len(pool), overlap=overlap,
                                 cx=circuit.count_ops().get('cx',0), duration_ns=-neg_duration, **result))
        print(name, len(rows), flush=True)
    write_csv(OUT / label / 'free_layout.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)
