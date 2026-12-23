"""Check the common start, thermal validation and optional additional search."""
import argparse
import ast
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_graph_polish import ARMS, CASES, PLATFORMS, SOURCES
from dynamic_circuits.summarize_clock import compare
from dynamic_circuits.summarize_cut import KEYS, replay_actions, topology_labels
from dynamic_circuits.summarize_graph import select


def audit(panel):
    folder = OUT / ('polish_' + panel)
    data = pd.read_csv(folder / 'programs.csv', float_precision='round_trip')
    clock = pd.read_csv(OUT / ('clock_' + panel) / 'programs.csv', float_precision='round_trip')
    direct = pd.read_csv(OUT / ('graph_' + panel) / 'programs.csv', float_precision='round_trip')
    expected = {(d, f, n, a) for d in PLATFORMS[panel] for f, n in CASES[panel] for a in ARMS}
    if len(data) != len(expected) or set(data[KEYS+['arm']].itertuples(index=False, name=None)) != expected:
        raise ValueError('incomplete polish panel')
    if data.isna().any().any() or not np.isfinite(data.select_dtypes('number')).all().all():
        raise ValueError('nonfinite result')
    if (data.overlap-1).abs().max() > 1e-8 or data.max_error.max() > 1e-8 or (data.ns > data.deadline_ns).any():
        raise ValueError('invalid program')
    if (data.trials > data.cap).any() or (data.trials <= 0).any():
        raise ValueError('invalid trial count')
    replay_actions(data, panel, CASES)
    data['feasible'] = 1
    combined = pd.concat([clock, direct, data], join='inner')
    columns = ['physical','deadline_ns','repeats']
    if combined.groupby(KEYS)[columns].nunique().gt(1).any().any():
        raise ValueError('physical conditions differ')
    if combined.groupby('validation_seed')[KEYS + ['actions','links','thermal','se']].nunique().gt(1).any().any():
        raise ValueError('inconsistent validation')
    if np.any(np.diff(np.sort(combined.validation_seed.unique())) < combined.repeats.max()):
        raise ValueError('validation collision')
    arms = {name: rows.set_index(KEYS).sort_index() for name, rows in combined.groupby('arm')}
    # A saved clock winner is feasible even when it retained an upstream circuit.
    for name in SOURCES:
        arms[name]['feasible'] = 1
    common = select(arms, SOURCES)
    for name, rows in data.groupby('arm'):
        rows = rows.set_index(KEYS).sort_index()
        for old, new in [('initial','start_initial'), ('actions','start_actions'), ('twirled','start_score'),
                         ('ns','start_ns'), ('arm','common')]:
            if not common[old].equals(rows[new]):
                raise ValueError('starting program changed')
        if name == 'fixed' and not common.initial.equals(rows.initial):
            raise ValueError('fixed layout drift')
        base = common if name == 'orientation' else arms['orientation']
        for key, r in rows.iterrows():
            times, values = ast.literal_eval(r.trial_ns), ast.literal_eval(r.trial_scores)
            if len(times) != r.trials or len(values) != r.trials:
                raise ValueError('missing candidates')
            options = [(s, -t) for s, t in zip(values, times) if t <= r.deadline_ns]
            if max(options + [(base.at[key,'twirled'], -base.at[key,'ns'])]) != (r.twirled, -r.ns):
                raise ValueError('polish decision mismatch')
    baseline = select(arms, ['beam_move','qiskit'])
    previous = select(arms, ['static_move','timed_move','interval'])
    final = select(arms, ['static_move','timed_move','interval','beam_move','qiskit', *ARMS])
    labels = topology_labels(panel, CASES)
    paired = final[['physical','deadline_ns','arm','initial','actions','final','links','cx','ns','twirled',
                    'thermal','se','validation_seed','bridges','measurements']].copy()
    paired['topology'] = [labels[f,n] for _,f,n in paired.index]
    for tag, arm in [('reference',baseline), ('previous',previous), ('common',common), *[(a,arms[a]) for a in ARMS]]:
        paired[tag + '_thermal'] = arm.thermal
        paired[tag + '_ns'] = arm.ns
        paired[tag + '_gain_pp'] = 100 * (final.thermal - arm.thermal)
    paired['time_saved_pct'] = 100*(1 - final.ns/baseline.ns)
    paired['cx_saved_pct'] = 100*(1 - final.cx/baseline.cx)
    paired['extra_s'] = data.groupby(KEYS).elapsed_s.sum()
    paired['extra_trials'] = data.groupby(KEYS).trials.sum()
    paired.to_csv(folder / 'decisions.csv')
    summary = dict(cases=len(final), arms=final.arm.value_counts().to_dict(),
                   thermal=float(final.thermal.mean()), previous=float(previous.thermal.mean()),
                   reference=float(baseline.thermal.mean()), extra_s=float(paired.extra_s.mean()),
                   extra_trials=float(paired.extra_trials.mean()), max_score_error=float(combined.max_error.max()),
                   max_overlap_error=float((combined.overlap-1).abs().max()), deadline_violations=0,
                   remote=int((final.bridges>0).sum()), measured=int((final.measurements>0).sum()))
    for tag, left, right in [('vs_reference',final,baseline),('vs_previous',final,previous),
                             ('orientation',arms['orientation'],common),('free_vs_fixed',arms['free'],arms['fixed']),
                             ('free_vs_orientation',arms['free'],arms['orientation'])]:
        summary[tag] = compare(left, right, paired.topology)
    if panel == 'external':
        keep = ~paired.index.get_level_values('family').isin(['star','bipartite'])
        summary['without_star_and_bipartite'] = compare(final[keep],baseline[keep],paired.topology[keep])
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    print(panel, summary['arms'], summary['extra_s'], summary['extra_trials'])
    for key in ('vs_reference','vs_previous','orientation','free_vs_fixed'):
        r = summary[key]
        print(key, round(r['mean_pp'], 4), r['wins'], r['ties'], r['losses'], np.round(r['crossed_bootstrap_95'],3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=CASES)
    for panel in parser.parse_args().panels:
        audit(panel)
