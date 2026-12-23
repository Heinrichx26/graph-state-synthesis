"""Audit matched counts and circuit selection without using validation outcomes."""
import argparse
import ast
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_clock_bench import CASES, PLATFORMS
from dynamic_circuits.summarize_clock import compare
from dynamic_circuits.summarize_cut import KEYS, topology_labels


def select(inputs, methods):
    chosen = inputs[methods[0]].copy()
    for name in methods[1:]:
        addition = inputs[name]
        better = (addition.twirled > chosen.twirled) | ((addition.twirled == chosen.twirled) & (addition.ns < chosen.ns))
        mask = (addition.feasible > 0) & better
        chosen.loc[mask, :] = addition.loc[mask, :]
    if (chosen.ns > chosen.deadline_ns).any():
        raise ValueError('missed circuit deadline')
    return chosen


def audit(panel):
    folder = OUT / ('graph_' + panel)
    fresh = pd.read_csv(folder / 'programs.csv', float_precision='round_trip')
    old = pd.read_csv(OUT / ('clock_' + panel) / 'programs.csv', float_precision='round_trip')
    expected = {(d, f, n, a) for d in PLATFORMS[panel] for f, n in CASES[panel] for a in ('qiskit','interval')}
    if set(fresh[KEYS+['arm']].itertuples(index=False, name=None)) != expected or len(fresh) != len(expected):
        raise ValueError('incomplete graph panel')
    for r in fresh.itertuples():
        ns, scores, methods = map(ast.literal_eval, (r.trial_ns, r.trial_scores, r.trial_methods))
        if any(len(x) != r.trials for x in (ns, scores, methods)):
            raise ValueError('missing trial')
        eligible = [(s, -t) for s,t in zip(scores, ns) if t <= r.deadline_ns]
        if len(eligible) != r.feasible or (eligible and max(eligible) != (r.twirled, -r.ns)):
            raise ValueError('incorrect graph circuit selection')
        if not eligible and min(ns) != r.ns:
            raise ValueError('missing fastest excluded circuit')
    if fresh.isna().any().any() or not np.isfinite(fresh.select_dtypes('number')).all().all():
        raise ValueError('missing graph validation')
    all_rows = pd.concat([old, fresh], join='inner')
    if all_rows.groupby(KEYS)[['deadline_ns','physical','repeats']].nunique().gt(1).any().any():
        raise ValueError('different physical conditions')
    if (all_rows.overlap-1).abs().max() > 1e-8 or all_rows.max_error.max() > 1e-8:
        raise ValueError('circuit verification failed')
    if fresh.validation_seed.duplicated().any() or np.any(np.diff(np.sort(all_rows.validation_seed.unique())) < all_rows.repeats.max()):
        raise ValueError('validation draws overlap')
    arms = {name: rows.set_index(KEYS).sort_index() for name, rows in all_rows.groupby('arm')}
    for name in ('beam_move', 'static_move', 'timed_move'):
        # A retained upstream route is feasible even when all additions exceed the deadline.
        arms[name]['feasible'] = 1
    base = arms['beam_move']
    budget = base.trials + arms['qiskit'].trials
    if not budget.equals(arms['static_move'].trials + arms['timed_move'].trials + arms['interval'].trials):
        raise ValueError('full-score counts differ')
    ref = select(arms, ['beam_move', 'qiskit'])
    joint = select(arms, ['static_move', 'timed_move'])
    final = select(arms, ['static_move', 'timed_move', 'interval'])
    names = topology_labels(panel, CASES)
    paired = base[['physical','deadline_ns']].copy()
    paired['budget'] = budget
    paired['topology'] = [names[f,n] for _,f,n in paired.index]
    for name, rows in [('reference',ref), ('joint',joint), ('selected',final)]:
        for field in ('arm','ns','cx','twirled','thermal','se','validation_seed','bridges','measurements'):
            paired[name + '_' + field] = rows[field]
    paired['gain_pp'] = 100 * (final.thermal - ref.thermal)
    paired['time_saved_pct'] = 100 * (1 - final.ns/ref.ns)
    paired['cx_saved_pct'] = 100 * (1 - final.cx/ref.cx)
    report = dict(cases=len(paired), topologies=paired.topology.nunique(), devices=len(PLATFORMS[panel]),
                  max_score_error=all_rows.max_error.max(), max_overlap_error=(all_rows.overlap-1).abs().max(),
                  deadline_violations=0, budget_histogram=budget.value_counts().to_dict(),
                  selected=final.arm.value_counts().to_dict(), reference=ref.arm.value_counts().to_dict(),
                  reference_thermal=ref.thermal.mean(), selected_thermal=final.thermal.mean(),
                  remote=int((final.bridges>0).sum()), measured=int((final.measurements>0).sum()),
                  both_feasible={a:int((arms[a].feasible>0).sum()) for a in ('interval','qiskit')},
                  paired=compare(final,ref,paired.topology), without_interval=compare(joint,ref,paired.topology),
                  vs_static=compare(final,arms['static_move'],paired.topology),
                  vs_timed=compare(final,arms['timed_move'],paired.topology))
    if panel == 'external':
        keep = ~paired.index.get_level_values('family').isin(['star','bipartite'])
        report['without_star_and_bipartite'] = compare(final[keep], ref[keep], paired.topology[keep])
    if panel in ('full', 'transfer'):
        previous = pd.read_csv(OUT / ('cut_assignment_' + panel) / 'programs.csv')
        for arm in ('search', 'selected'):
            past = previous[previous.arm==arm].set_index(KEYS).sort_index()
            report['vs_prior_' + arm] = compare(final, past, paired.topology)
            paired['vs_prior_' + arm + '_pp'] = 100 * (final.thermal - past.thermal)
        keep = paired.index.get_level_values('device') != 'Chicago'
        report['without_chicago'] = compare(final[keep], ref[keep], paired.topology[keep])
        paired['previous_adopt'] = past.adopt
    paired.to_csv(folder / 'decisions.csv')
    (folder / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    result = report['paired']
    print(panel, report['selected'], report['reference'], report['budget_histogram'])
    print(result['mean_pp'], result['wins'], result['ties'], result['losses'], result['crossed_bootstrap_95'])
    print(paired[paired.gain_pp < -1e-8][['gain_pp','reference_arm','selected_arm']].to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=CASES)
    for panel in parser.parse_args().panels:
        audit(panel)
