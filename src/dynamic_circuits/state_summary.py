"""Summarize paired results and check exact certificates from the published tables."""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.state_results import effects, pairs, read
from dynamic_circuits.summarize_cut import crossed_interval


def main():
    fixed = read("state_intervals_full", "costs.csv")
    if len(fixed) != 33866 or not fixed.optimum.between(fixed.strengthened, fixed.cost).all():
        raise ValueError("incomplete fixed order check")
    for key in ("lower", "strengthened", "cost"):
        print(key, int((fixed[key] == fixed.optimum).sum()))
    weighted = read("state_weighted_full", "costs.csv")
    if len(weighted) != 1212 or not weighted.optimum.between(weighted.bound, weighted.best).all():
        raise ValueError("incomplete weighted check")
    for key in ("first", "first12", "best"):
        print(key, int((weighted[key] == weighted.optimum).sum()))
    print("Maximum trials", weighted.attempts.max())
    frame = read("state_full")
    direct = pairs(frame[frame.arm == "both"])
    print(frame.groupby("arm")[["thermal", "cx", "ns"]].mean())
    for arm in ("left", "random", "count", "state_control"):
        control = pairs(frame[(frame.arm == arm) & (frame.feasible > 0)])
        print(arm, effects(direct.loc[control.index], control))
    bell = read("state_pairs_full", "scores.csv")
    cells = bell.groupby(["device", "number", "arm"])
    if len(bell) != 52500 or not cells.size().eq(105).all():
        raise ValueError("incomplete Bell evaluation")
    means = cells.bell.mean().unstack()
    print(100 * means.mean())
    print(100 * (bell.bell > 0.5).groupby(bell.arm).mean())
    labels = pd.Series(means.index.get_level_values("number"), index=means.index)
    ci = crossed_interval(100 * (means.both - means.left), labels)
    print("Two ends versus one", int((means.both > means.left).sum()), ci["crossed_bootstrap_95"])
    print(pd.read_csv(OUT / "state_study_full" / "summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
