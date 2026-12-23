"""Fresh widths and graph seeds, with the same placement and routing search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import Calibration, DATA, OUT
from dynamic_circuits.bus_graph_scale import benchmark
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.state_scale import compile_case


def work(job):
    name, width, label = job
    smoke = label == "smoke"
    archive = json.loads((DATA / "chains_full.json").read_text(encoding="utf8"))
    (chain,) = [
        tuple(r["physical"])
        for r in archive
        if r["size"] == 65 and r["device"] == name and not r["unavailable"]
    ]
    path = chain[:width]
    cal = Calibration(name)
    results = []
    for i, family in enumerate(("cubic", "quartic")):
        for j in range(1 if smoke else 5):
            seed = (62000 if smoke else 67000) + 10 * width + 5 * i + j
            group = list(benchmark(cal, path, family, seed, smoke, rescue="matched"))
            (joint,) = [r for r in group if r["arm"] == "joint"]
            case = SimpleNamespace(
                **{
                    **joint,
                    "device": name,
                    "seed": seed,
                    "width": width,
                    "family": family,
                    "physical": str(path),
                    "edges": str(joint["edges"]),
                }
            )
            compiled = compile_case(cal, case, "refined")
            shared = dict(device=name, width=width, family=family, seed=seed, physical=path)
            if not compiled["feasible"]:
                raise ValueError("no on-time circuit")
            results.append(({**shared, **joint}, compiled))
            print(
                name,
                width,
                family,
                seed,
                joint["cx"],
                compiled["cx"],
                joint["ns"],
                compiled["ns"],
                flush=True,
            )
    return results


def run(label):
    devices = ("Brisbane",) if label == "smoke" else ("Brisbane", "Quebec", "Marrakesh")
    jobs = [(device, width, label) for device in devices for width in (20, 40)]
    with ProcessPoolExecutor(max_workers=min(len(jobs), max(1, (os.cpu_count() or 1) // 5))) as pool:
        pairs = [p for batch in pool.map(work, jobs) for p in batch]
    if len(pairs) != (4 if label == "smoke" else 60):
        raise ValueError("missing transfer cases")
    folder = OUT / ("state_transfer_" + label)
    write_csv(folder / "reference.csv", [r[0] for r in pairs])
    write_csv(folder / "programs.csv", [r[1] for r in pairs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    run(parser.parse_args().label)
