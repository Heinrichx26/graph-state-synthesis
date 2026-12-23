"""Apply identical objectives to archived feasible circuits for both compilers."""

import argparse
import ast
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "results" / "dynamic_circuits" / "bus"
KEY = ["width", "family", "device", "seed"]


def choose(trials, deadline, rule):
    feasible = [t for t in trials if t[1] <= deadline]
    if rule == "count":
        return min(feasible)
    return min(feasible, key=lambda x: (x[0] * x[1], x[1], x[0]))


def summarize(panel, label):
    folder = DATA / (
        "state_transfer_" + label if panel == "transfer" else "state_scale_" + panel + "_" + label
    )
    control = (
        folder / "reference.csv"
        if panel == "transfer"
        else DATA / "graph_scale_matched_full" / "programs.csv"
    )
    reference = pd.read_csv(control).query('arm == "joint"').set_index(KEY, verify_integrity=True)
    rows = pd.read_csv(folder / "programs.csv").set_index(KEY, verify_integrity=True)
    if label == "full" and not reference.index.sort_values().equals(rows.index.sort_values()):
        raise ValueError("incomplete panel")
    records = []
    for key, row in rows.iterrows():
        r = reference.loc[key]
        baseline = [(r.base_cx, r.base_ns)] + list(
            zip(ast.literal_eval(r.candidate_cx), ast.literal_eval(r.candidate_ns), strict=True)
        )
        proposed = ast.literal_eval(row.trials)
        if r.trials != len(proposed) or len(baseline) != r.trials + 1 or row.deadline_ns != r.base_ns:
            raise ValueError("evaluation mismatch")
        for rule in ("count", "product"):
            cx, ns, bound, index = choose(proposed, r.base_ns, rule)
            ref, duration = choose(baseline, r.base_ns, rule)
            if rule == "count" and (cx, ns, ref, duration) != (row.cx, row.ns, r.cx, r.ns):
                raise ValueError("count replay")
            if not bound <= cx <= 2 * bound:
                raise ValueError("certificate mismatch")
            records.append(
                dict(
                    zip(KEY, key),
                    rule=rule,
                    cx=cx,
                    ns=ns,
                    bound=bound,
                    candidate=index,
                    reference_cx=ref,
                    reference_ns=duration,
                    budget=r.trials,
                    seconds=row.seconds,
                    reference_s=r.extra_s,
                    gate=100 * (1 - cx / ref),
                    time=100 * (1 - ns / duration),
                )
            )
    output = pd.DataFrame(records)
    output.to_csv(folder / "paired.csv", index=False)
    for rule, subset in output.groupby("rule"):
        print(
            panel,
            rule,
            len(subset),
            subset[["gate", "time"]].mean().round(4).to_list(),
            int((subset.gate > 0).sum()),
            int((subset.time > 0).sum()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    args = parser.parse_args()
    for experiment in ("frontier", "refined", "transfer"):
        summarize(experiment, args.label)
