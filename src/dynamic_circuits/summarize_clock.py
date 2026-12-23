"""Replay clock comparisons, including discarded trials and topology clustering."""
import argparse
import ast
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_clock_bench import ARMS, CASES, PLATFORMS
from dynamic_circuits.summarize_auxiliary import effects
from dynamic_circuits.summarize_cut import KEYS, crossed_interval, replay_actions, topology_labels


def validate_trials(rows):
    predictions, actual, deadlines = [], [], []
    for row in rows.itertuples():
        estimate, ns, scores, losses = [np.array(ast.literal_eval(field)) for field in
                                         (row.predicted_ns, row.actual_ns, row.scores, row.losses)]
        if not all(len(x) == row.trials and np.isfinite(x).all() for x in (estimate, ns, scores, losses)):
            raise ValueError('invalid trial list')
        valid = ns <= row.deadline_ns
        if valid.sum() != row.feasible or row.trials > row.pool:
            raise ValueError('inconsistent feasible count')
        best = max([(row.base_twirled, -row.base_ns)] + list(zip(scores[valid], -ns[valid])))
        if abs(best[0] - row.twirled) > 1e-10 or best[1] != -row.ns:
            raise ValueError('candidate selection mismatch')
        predictions.extend(estimate)
        actual.extend(ns)
        deadlines.extend([row.deadline_ns] * row.trials)
    estimate = np.array(predictions)
    ns = np.array(actual)
    on_time = ns <= deadlines
    early = estimate <= deadlines
    return dict(trials=len(ns), exact=int((estimate == ns).sum()),
                mean_absolute_error_ns=float(np.abs(estimate - ns).mean()),
                false_feasible=int((early & ~on_time).sum()), false_late=int((~early & on_time).sum()))


def compare(left, right, labels):
    gain = 100 * (left.thermal - right.thermal)
    det = left.validation_seed == right.validation_seed
    se = 100 * np.hypot(left.se, right.se).where(~det, 0.)
    return dict(**effects(gain), **crossed_interval(gain, labels),
                below_minus_3se=int((gain < -3 * se - 1e-8).sum()), above_3se=int((gain > 3 * se + 1e-8).sum()),
                slower=int((left.ns > right.ns).sum()), more_cx=int((left.cx > right.cx).sum()),
                time_saved_pct=float((100 * (1 - left.ns / right.ns)).mean()),
                cx_saved_pct=float((100 * (1 - left.cx / right.cx)).mean()),
                by_family=gain.groupby(level='family').mean().to_dict())


def audit(panel):
    folder = OUT / ('clock_' + panel)
    data = pd.read_csv(folder / 'programs.csv', float_precision='round_trip')
    expected = {(d, f, n, a) for d in PLATFORMS[panel] for f, n in CASES[panel] for a in ARMS}
    if set(data[KEYS + ['arm']].itertuples(index=False, name=None)) != expected or len(data) != len(expected):
        raise ValueError('invalid comparison panel')
    if data.isna().any().any() or not np.isfinite(data.select_dtypes('number')).all().all():
        raise ValueError('missing results')
    common = ['trials', 'deadline_ns', 'physical', 'base_twirled', 'base_ns', 'repeats']
    sizes = data.groupby(KEYS)
    limit = 6 if panel.endswith('smoke') else 12
    if sizes[common].nunique().gt(1).any().any() or not sizes.trials.first().equals(sizes.pool.min().clip(upper=limit)):
        raise ValueError('unequal full-score counts')
    if (data.ns > data.deadline_ns).any() or (data.base_ns > data.deadline_ns).any():
        raise ValueError('deadline violation')
    if (data.overlap - 1).abs().max() > 1e-8 or data.max_error.max() > 1e-8:
        raise ValueError('invalid physical program')
    if data[data.device.isin(['Berlin', 'Miami'])].bridges.any():
        raise ValueError('missing auxiliary reset calibration')
    if data.groupby('validation_seed')[KEYS + ['actions','links','thermal','se']].nunique().gt(1).any().any():
        raise ValueError('ambiguous validation seed')
    if np.any(np.diff(np.sort(data.validation_seed.unique())) < data.repeats.max()):
        raise ValueError('overlapping validation draws')
    replay_actions(data, panel, CASES)
    rows = {name: group.set_index(KEYS).sort_index() for name, group in data.groupby('arm')}
    labels = topology_labels(panel, CASES)
    paired = rows['beam_move'][['trials','deadline_ns']].copy()
    paired['topology'] = [labels[f, n] for _, f, n in paired.index]
    report = dict(cases=len(paired), devices=len(PLATFORMS[panel]), topologies=paired.topology.nunique(),
                  distinct_validations=int(data.validation_seed.nunique()), violations=0,
                  max_score_error=data.max_error.max(), max_overlap_error=(data.overlap-1).abs().max(),
                  budget_histogram=paired.trials.value_counts().to_dict(), arms={}, effects={})
    for name, group in rows.items():
        report['arms'][name] = dict(thermal=group.thermal.mean(), ns=group.ns.mean(), cx=group.cx.mean(),
                                   compiled_s=(group.generate_s + group.compile_s).mean(),
                                   retained=int(group.retained.sum()), remote=int((group.bridges > 0).sum()),
                                   measured=int((group.measurements > 0).sum()), timing=validate_trials(group))
        paired[name + '_thermal'] = group.thermal
        paired[name + '_ns'] = group.ns
        paired[name + '_cx'] = group.cx
    pairs = [('static', 'beam_move'), ('static_move', 'beam_move'), ('timed_move', 'beam_move'),
             ('timed', 'static'), ('timed_move', 'static_move'), ('static_move', 'static'), ('timed_move', 'timed')]
    if panel in ('full','transfer'):
        previous = pd.read_csv(OUT / ('cut_assignment_' + panel) / 'programs.csv')
        for name in ('search', 'selected'):
            rows[name] = previous[previous.arm == name].set_index(KEYS).sort_index()
            if not rows[name].deadline_ns.equals(paired.deadline_ns):
                raise ValueError('changed reference deadline')
            pairs.extend((arm, name) for arm in ('static_move', 'timed_move'))
    for a, b in pairs:
        label = a + '_vs_' + b
        gain = 100 * (rows[a].thermal - rows[b].thermal)
        paired[label + '_pp'] = gain
        report['effects'][label] = compare(rows[a], rows[b], paired.topology)
    paired.to_csv(folder / 'decisions.csv')
    (folder / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(panel, len(paired), report['budget_histogram'])
    for name, result in report['effects'].items():
        print(name, round(result['mean_pp'], 3), result['wins'], result['ties'], result['losses'],
              np.round(result['crossed_bootstrap_95'], 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=CASES)
    for panel in parser.parse_args().panels:
        audit(panel)
