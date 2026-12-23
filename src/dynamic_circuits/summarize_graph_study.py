"""Consolidate the independently validated graph-state and scaling comparisons."""
import argparse
import ast
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_clock_bench import CASES, METHODS, PLATFORMS
from dynamic_circuits.bus_cut_bench import source_for
from dynamic_circuits.bus_parity import split
from dynamic_circuits.summarize_cut import KEYS, crossed_interval


def load(folder, file):
    return pd.read_csv(folder / file, float_precision='round_trip')


def control_costs(panel):
    clock = load(OUT / ('clock_' + panel), 'programs.csv')
    direct = load(OUT / ('graph_' + panel), 'programs.csv')
    clock['seconds'] = clock.generate_s + clock.compile_s
    direct['seconds'] = direct.elapsed_s
    table = pd.concat([clock, direct], join='inner').pivot(index=KEYS, columns='arm', values='seconds')
    return table.beam_move + table.qiskit, table.static_move + table.timed_move + table.interval


def graph_rows(panel):
    earlier = load(OUT / ('graph_' + panel), 'decisions.csv').set_index(KEYS).sort_index()
    final = load(OUT / ('polish_' + panel), 'deployment.csv').set_index(KEYS).sort_index()
    expected = {(device, f, n) for f,n in CASES[panel] for device in PLATFORMS[panel]}
    if set(earlier.index) != expected or not earlier.index.equals(final.index) or not final.index.is_unique:
        raise ValueError('incomplete paired comparison')
    if not earlier.reference_thermal.equals(final.reference_thermal) or not earlier.selected_thermal.equals(final.previous_thermal):
        raise ValueError('reference or first-stage mismatch')
    if not earlier.deadline_ns.equals(final.deadline_ns) or not earlier.physical.equals(final.physical):
        raise ValueError('different device conditions')
    if (earlier[['reference_ns','selected_ns']].gt(final.deadline_ns,axis=0)).any().any() or (final.ns > final.deadline_ns).any():
        raise ValueError('deadline violation')
    paired = earlier[['topology','deadline_ns','budget','reference_arm','reference_thermal','reference_ns','reference_cx']].copy()
    paired.insert(0,'panel',panel)
    paired['reference_compile_s'],paired['matched_compile_s'] = control_costs(panel)
    for tag, rows, prefix in [('matched',earlier,'selected_'),('extended',final,'')]:
        for field in ('arm','thermal','ns','cx','bridges','measurements'):
            paired[tag+'_'+field] = rows[prefix+field]
        paired[tag+'_gain_pp'] = 100 * (paired[tag+'_thermal'] - paired.reference_thermal)
        paired[tag+'_time_saved_pct'] = 100 * (1 - paired[tag+'_ns'] / paired.reference_ns)
        paired[tag+'_cx_saved_pct'] = 100 * (1 - paired[tag+'_cx'] / paired.reference_cx)
    paired['extended_extra_trials'] = final.extra_trials
    paired['extended_extra_s'] = final.extra_s + final.screen_s
    if not np.isfinite(paired.select_dtypes('number')).all().all():
        raise ValueError('missing experiment metrics')
    return paired


def summarize(rows, tag):
    delta = rows[tag+'_gain_pp']
    info = crossed_interval(delta, rows.topology)
    return dict(cases=len(rows), reference_pct=float(100*rows.reference_thermal.mean()),
                selected_pct=float(100*rows[tag+'_thermal'].mean()), mean_pp=float(delta.mean()),
                median_pp=float(delta.median()), wins=int((delta>1e-8).sum()), losses=int((delta<-1e-8).sum()),
                slower=int((rows[tag+'_ns']>rows.reference_ns).sum()), more_cx=int((rows[tag+'_cx']>rows.reference_cx).sum()),
                time_saved_pct=float(rows[tag+'_time_saved_pct'].mean()), cx_saved_pct=float(rows[tag+'_cx_saved_pct'].mean()),
                remote=int((rows[tag+'_bridges']>0).sum()), measured=int((rows[tag+'_measurements']>0).sum()), **info)


def upstream_comparison(paired):
    # Retain each method's feasibility rate. Compare against the calibrated
    # selection across upstream routes on the entire paired sample as well.
    sources = pd.concat([load(OUT / ('cut_assignment_' + name), 'programs.csv')
                         for name in ('full', 'transfer')])
    selected = paired[paired.panel.isin(['full', 'transfer'])]
    report = []
    for name in (*METHODS, 'upstream', 'search', 'selected'):
        arm = sources[sources.arm == name].set_index(KEYS).sort_index()
        if not arm.deadline_ns.equals(selected.deadline_ns.sort_index()):
            raise ValueError('mismatched upstream comparison')
        gain = 100 * (selected.matched_thermal - arm.thermal)
        feasible = gain[arm.feasible > 0]
        report.append(dict(arm=name, cases=len(gain), feasible=len(feasible),
                           eligible_gain_pp=feasible.mean(), eligible_wins=int((feasible>1e-8).sum()),
                           eligible_losses=int((feasible<-1e-8).sum()),
                           unrestricted_gain_pp=gain.mean(), unrestricted_min_pp=gain.min()))
    return pd.DataFrame(report)


def scaling():
    frame = load(OUT / 'graph_scale_matched_full','programs.csv')
    groups = frame.groupby(['device','width','family'])
    if len(frame)!=150 or len(groups)!=75 or groups.arm.nunique().ne(2).any():
        raise ValueError('incomplete scaling pairs')
    if groups[['trials','physical','base_ns','base_cx','edges','seed']].nunique().gt(1).any().any():
        raise ValueError('unequal scaling conditions')
    for row in frame.itertuples():
        cx, ns = ast.literal_eval(row.candidate_cx), ast.literal_eval(row.candidate_ns)
        valid = [(g,t) for g,t in zip(cx,ns,strict=True) if t <= row.base_ns]
        if len(valid)!=row.feasible or len(cx)!=row.trials or (row.cx,row.ns)!=min(valid+[(row.base_cx,row.base_ns)]):
            raise ValueError('invalid scaling candidate')
    keys = ['device','width','family']
    fixed = frame[frame.arm=='fixed'].set_index(keys).sort_index()
    joint = frame[frame.arm=='joint'].set_index(keys).sort_index()
    return dict(cases=len(joint), widths=sorted(map(int,frame.width.unique())),
                retained=int(joint.retained.sum()), deadline_violations=int((joint.ns>joint.base_ns).sum()),
                mean_added_s=float(joint.extra_s.mean()),
                cx_saved_pct=float((100*(1-joint.cx/joint.base_cx)).mean()),
                time_saved_pct=float((100*(1-joint.ns/joint.base_ns)).mean()),
                vs_fixed_cx_saved_pct=float((100*(1-joint.cx/fixed.cx)).mean()),
                vs_fixed_time_saved_pct=float((100*(1-joint.ns/fixed.ns)).mean()),
                fewer_cx_than_fixed=int((joint.cx<fixed.cx).sum()), faster_than_fixed=int((joint.ns<fixed.ns).sum()))


def run(smoke):
    panels = ('smoke','external_smoke','confirm_smoke') if smoke else ('full','transfer','external','confirm')
    folder = OUT / ('graph_study_smoke' if smoke else 'graph_study')
    folder.mkdir(exist_ok=True)
    summary, frames, graphs = {}, [], {}
    for panel in panels:
        rows = graph_rows(panel)
        frames.append(rows)
        for family, number in CASES[panel]:
            graph = nx.Graph(split(source_for(family,number)).edges)
            if not any(nx.is_isomorphic(graph, other) for other in graphs.values()):
                graphs[family,number] = graph
        details = dict(devices=len(PLATFORMS[panel]), topologies=rows.topology.nunique(),
                       reference_compile_s=rows.reference_compile_s.mean(), matched_compile_s=rows.matched_compile_s.mean(),
                       additional_search_s=rows.extended_extra_s.mean(), deadline_violations=0,
                       score_counts=rows.budget.value_counts().to_dict())
        for tag in ('matched','extended'):
            details[tag] = summarize(rows, tag)
            excluded = rows.index.get_level_values('family').isin(['star','bipartite','tripartite'])
            if excluded.any():
                details[tag+'_ordinary'] = summarize(rows[~excluded],tag)
            if panel == 'confirm':
                # Kneser was used to check the pipeline before the confirmation run.
                fresh = ~rows.index.get_level_values('family').isin(['kneser','tripartite'])
                details[tag+'_new_mqt'] = summarize(rows[fresh],tag)
        summary[panel] = details
    all_rows = pd.concat(frames)
    overall = dict(cases=len(all_rows), devices=all_rows.index.get_level_values('device').nunique(),
                   topologies=len(graphs), deadline_violations=0)
    for tag in ('matched','extended'):
        gain = all_rows[tag+'_gain_pp']
        overall[tag] = dict(wins=int((gain>1e-8).sum()),losses=int((gain<-1e-8).sum()),
                            min_pp=float(gain.min()), remote=int((all_rows[tag+'_bridges']>0).sum()),
                            measured=int((all_rows[tag+'_measurements']>0).sum()))
    summary['overall'] = overall
    if not smoke:
        summary['scaling'] = scaling()
        upstream_comparison(all_rows).to_csv(folder / 'upstream.csv', index=False)
    all_rows.to_csv(folder / 'paired.csv')
    path = folder / 'summary.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(path)
    print(overall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke','full'])
    run(parser.parse_args().label == 'smoke')
