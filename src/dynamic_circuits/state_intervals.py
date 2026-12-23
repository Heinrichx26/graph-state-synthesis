"""Bound the cost of clearing intervals that factor from the final state."""

import argparse
import ast
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.state_layout import profile


def interval_bound(rows, weights):
    """Cuts have the same crossing edges exactly when the intervening interval is pure."""
    crossing = set()
    classes = {}
    ranks = profile(rows, range(len(rows)))
    total = 0
    for site, (rank, price) in enumerate(zip(ranks, weights, strict=True)):
        total += rank * price
        for other in range(len(rows)):
            if rows[site] >> other & 1:
                crossing.symmetric_difference_update([tuple(sorted((site, other)))])
        if crossing:
            classes.setdefault(frozenset(crossing), []).append(price)
    return total + sum(sum(group) - max(group) for group in classes.values())


def audit(label):
    limit = 4 if label == "smoke" else 6
    records = []
    with (OUT / "state_exact_full" / "costs.csv").open(encoding="utf8") as stream:
        for entry in csv.DictReader(stream):
            width = int(entry["width"])
            if width > limit:
                continue
            graph = ast.literal_eval(entry["adjacency"])
            bound = interval_bound(graph, [1] * (width - 1))
            if not int(entry["lower"]) <= bound <= int(entry["optimum"]):
                raise ValueError("inconsistent interval bound")
            records.append(dict(**entry, strengthened=bound))
    write_csv(OUT / ("state_intervals_" + label) / "costs.csv", records)
    print(
        len(records),
        sum(r["strengthened"] > int(r["lower"]) for r in records),
        sum(r["strengthened"] == int(r["optimum"]) for r in records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    audit(parser.parse_args().label)
