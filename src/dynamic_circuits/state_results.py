"""Audit immutable circuit records, choose via planning scores, and join independent evaluations."""

import argparse
import ast
from pathlib import Path
import sys

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.state_layout import adjacency, profile, table
from dynamic_circuits.summarize_cut import crossed_interval

KEY = ["device", "family", "number"]
METRICS = ["thermal", "cx", "ns"]


def read(folder, file="programs.csv"):
    return pd.read_csv(OUT / folder / file, float_precision="round_trip")


def pairs(frame):
    return frame.set_index(KEY, verify_integrity=True).sort_index()


def load_controls(panels):
    groups = []
    for panel in panels:
        folder = "polish_" + panel
        group = pairs(read(folder, "deployment.csv"))
        group["prediction"] = group.twirled
        if group.screened.any():
            scores = read(folder, "screen.csv")
            screen = pairs(scores[scores.chosen])
            if not screen.index.equals(group[group.screened].index) or not screen.arm.equals(
                group.loc[screen.index, "arm"]
            ):
                raise ValueError("bridge screen mismatch")
            group.loc[screen.index, "prediction"] = screen.estimate
        groups.append(group)
    return pd.concat(groups, verify_integrity=True).sort_index()


def select(programs, reference, cycles):
    # All selection fields are available at compilation. No validation scores enter.
    scores = pd.DataFrame({"route": reference.prediction, "sweep": programs.twirled})
    if cycles is not None:
        scores["cycle"] = cycles.twirled
    if scores[["route", "sweep"]].isna().any().any():
        raise ValueError("incomplete control")
    decisions = scores.idxmax(axis=1)
    return scores.assign(selected=decisions)


def audit(frame):
    if (frame.max_error > 1e-10).any() or (frame.overlap - 1).abs().max() > 1e-8:
        raise ValueError("invalid ideal state or channel")
    for r in frame.itertuples():
        rows = adjacency(15, ast.literal_eval(r.edges))
        order = ast.literal_eval(r.order)
        ranks, uses = ast.literal_eval(r.ranks), ast.literal_eval(r.uses)
        if sorted(order) != list(range(15)) or profile(rows, order) != ranks or table(rows)[2][-1] != r.lower:
            raise ValueError("cut certificate mismatch")
        if sum(uses) != r.cx or any(not k <= v <= 2 * k for k, v in zip(ranks, uses, strict=True)):
            raise ValueError("entangling bound mismatch")
        trial = list(
            zip(
                ast.literal_eval(r.candidate_scores),
                ast.literal_eval(r.candidate_ns),
                ast.literal_eval(r.candidate_cx),
                strict=True,
            )
        )
        ok = [t for t in trial if t[1] <= r.deadline_ns]
        if len(trial) != r.budget or len(ok) != r.feasible or not ok:
            raise ValueError("trial count or deadline")
        if max(ok, key=lambda t: (t[0], -t[1])) != (r.twirled, r.ns, r.cx):
            raise ValueError("selection mismatch")


def effects(current, control):
    if not current.index.equals(control.index):
        raise ValueError("unpaired evaluation")
    diff = 100 * (current.thermal - control.thermal)
    return dict(
        n=len(current),
        base=100 * control.thermal.mean(),
        selected=100 * current.thermal.mean(),
        gain=diff.mean(),
        wins=(diff > 1e-8).sum(),
        ties=(diff.abs() <= 1e-8).sum(),
        losses=(diff < -1e-8).sum(),
        cx_saved=100 * (1 - current.cx / control.cx).mean(),
        time_saved=100 * (1 - current.ns / control.ns).mean(),
    )


def main(label):
    smoke = label == "smoke"
    folder = OUT / ("state_study_" + label)
    folder.mkdir(exist_ok=True)
    frame = read("state_" + label)
    direct = pairs(frame[frame.arm == "both"])
    audit(direct)
    if len(direct) != (10 if smoke else 238):
        raise ValueError("panel size mismatch")
    reference = load_controls(direct.panel.unique()).loc[direct.index]
    if not direct.physical.equals(reference.physical) or not direct.deadline_ns.equals(reference.deadline_ns):
        raise ValueError("unmatched hardware")
    cycles = None if smoke else pairs(read("state_cycle_full"))
    if cycles is not None:
        if not cycles.index.equals(direct.xs("graph2", level="family", drop_level=False).index):
            raise ValueError("incomplete degree-two subpanel")
        if (cycles.ns > direct.loc[cycles.index, "deadline_ns"]).any() or (
            cycles.overlap - 1
        ).abs().max() > 1e-8:
            raise ValueError("cycle compilation error")
    choice = select(direct[["twirled"]], reference[["prediction"]], None if smoke else cycles[["twirled"]])
    choice.to_csv(folder / "selection.csv")
    deployed = reference[METRICS].copy()
    for key, data in [("sweep", direct), ("cycle", cycles)]:
        if data is not None:
            use = choice.index[choice.selected == key]
            deployed.loc[use] = data.loc[use, METRICS]
    if (deployed.ns > direct.deadline_ns).any():
        raise ValueError("deadline missed")
    output = direct[["panel", "topology", "deadline_ns", "lower", "seconds"]].join(choice)
    for arm, data in [("base", reference), ("direct", direct), ("deployed", deployed)]:
        output = output.join(data[METRICS].add_prefix(arm + "_"))
    output.to_csv(folder / "paired.csv")
    results = []
    for panel in ["all", *direct.panel.unique()]:
        idx = direct.index if panel == "all" else direct.index[direct.panel == panel]
        for key, data in [("sweep", direct), ("deployed", deployed)]:
            result = effects(data.loc[idx], reference.loc[idx])
            if panel != "all":
                diff = 100 * (data.loc[idx].thermal - reference.loc[idx].thermal)
                ci = crossed_interval(diff, direct.loc[idx].topology)
                result["equal"] = ci["equal_topology_mean_pp"]
                result["low"], result["high"] = ci["crossed_bootstrap_95"]
            results.append(dict(panel=panel, method=key, **result))
    print(choice.selected.value_counts().to_dict())
    print(pd.DataFrame(results).round(3).to_string(index=False))
    pd.DataFrame(results).to_csv(folder / "summary.csv", index=False)
    if smoke:
        return
    arms = read("cut_assignment_full")
    sources = pd.concat([arms, read("cut_assignment_transfer")])
    results = []
    for source in [
        "native",
        "annealed",
        "aoqmap",
        "tram",
        "hail",
        "tango",
        "amaro",
        "variable",
        "upstream",
        "search",
        "selected",
    ]:
        control = pairs(sources[sources.arm == source])
        if len(control) != 154 or not control.deadline_ns.equals(direct.loc[control.index].deadline_ns):
            raise ValueError("inconsistent baseline")
        good = control[control.feasible > 0]
        raw = effects(direct.loc[control.index], control)
        results.append(
            dict(
                method=source,
                feasible=len(good),
                eligible=effects(direct.loc[good.index], good)["gain"],
                **raw,
            )
        )
    pd.DataFrame(results).to_csv(folder / "routing.csv", index=False)
    drift = pd.concat([read("state_drift_full"), read("state_drift_full_matching")])
    if drift.seed.nunique() != 500 or drift.max_error.max() > 1e-10:
        raise ValueError("invalid cross-date data")
    newer = pairs(drift[drift.arm == "both"])
    old = [nx.Graph(ast.literal_eval(e)) for e in direct.edges.unique()]
    unique = []
    for edges in newer.edges.unique():
        graph = nx.Graph(ast.literal_eval(edges))
        if any(nx.is_isomorphic(graph, other) for other in old + unique):
            raise ValueError("graph overlap")
        unique.append(graph)
    if len(unique) != 20:
        raise ValueError("unexpected graph count")
    report = []
    for arm in ["orbit", "matching", "random", "left"]:
        other = pairs(drift[drift.arm == arm])
        if not newer[["physical", "edges", "design", "test", "budget"]].equals(
            other[["physical", "edges", "design", "test", "budget"]]
        ):
            raise ValueError("drift comparison mismatch")
        info = crossed_interval(100 * (newer.thermal - other.thermal), newer.edges)
        report.append(
            dict(
                method=arm,
                low=info["crossed_bootstrap_95"][0],
                high=info["crossed_bootstrap_95"][1],
                **effects(newer, other),
            )
        )
    pd.DataFrame(report).to_csv(folder / "drift.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("smoke", "full"))
    main(parser.parse_args().label)
