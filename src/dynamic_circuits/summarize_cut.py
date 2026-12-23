"""Audit frozen CZ routes and summarize independent validation at the native clock."""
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
from dynamic_circuits.bus_cut_bench import ARMS, DEVICES, METHODS, PANELS, SMOKE_DEVICES, VARIANTS, source_for
from dynamic_circuits.bus_parity import split
from dynamic_circuits.bus_routing import LINE, WIDTH
from dynamic_circuits.summarize_auxiliary import effects


KEYS = ['device', 'family', 'number']


def audit(data, panel):
    devices = SMOKE_DEVICES if panel == 'smoke' else DEVICES
    expected = {(d, f, n, a) for d in devices for f, n in PANELS[panel] for a in ARMS}
    actual = set(data[KEYS + ['arm']].itertuples(index=False, name=None))
    if actual != expected or len(data) != len(expected):
        raise ValueError('incomplete or duplicated cases')
    params = ['beam', 'starts', 'edits', 'limit', 'repeats']
    settings = [48, 12, 3200, 4, 2] if panel == 'smoke' else [128, 24, 6000, 6, 6]
    if not data[params].eq(settings).all().all():
        raise ValueError('experiment budgets changed')
    shared = ['physical', 'deadline_ns', 'gap', 'error', 'draws', 'adopt', 'screen_seed', 'cut_floor', 'cut_prices']
    if data.groupby(KEYS)[shared].nunique().ne(1).any().any():
        raise ValueError('inconsistent program conditions')
    if data.isna().any().any() or not np.isfinite(data.select_dtypes('number').to_numpy()).all():
        raise ValueError('nonfinite experiment data')
    if not data.feasible.gt(0).equals(data.ns.le(data.deadline_ns)) or (data.feasible > data.trials).any():
        raise ValueError('incorrect use of deadline')
    if (data[data.arm.isin(VARIANTS)].trials > data.limit.iloc[0]).any():
        raise ValueError('per-arm cap exceeded')
    if (data[data.arm == 'joint'].trials > 2 * data.limit.iloc[0]).any():
        raise ValueError('combined cap exceeded')
    if (data.macro_loss + 1e-10 < data.cut_floor).any() or (data.dual_upper + 1e-8 < data.cut_floor).any():
        raise ValueError('invalid additive bound')
    if (data.overlap - 1).abs().max() > 1e-8 or data.max_error.max() > 1e-8:
        raise ValueError('physical or logical validation failed')
    if not data.adopt.equals(data.gap > 3.5 * data.error + 1e-12):
        raise ValueError('screen decision changed')
    tested = data.groupby('validation_seed')[KEYS + ['initial', 'actions', 'links', 'final', 'thermal', 'se']]
    if tested.nunique().gt(1).any().any() or data.groupby('screen_seed')[KEYS].nunique().gt(1).any().any():
        raise ValueError('random draws shared by distinct programs')
    used = set()
    for key, width in [('screen_seed', 'draws'), ('validation_seed', 'repeats')]:
        for start, count in data[[key, width]].drop_duplicates().itertuples(index=False, name=None):
            batch = set(range(start, start + count * (2 if width == 'draws' else 1)))
            if used & batch:
                raise ValueError('overlapping random trajectories')
            used.update(batch)
    arms = {name: rows.set_index(KEYS).sort_index() for name, rows in data.groupby('arm')}
    native = arms['native']
    if not native.ns.equals(native.deadline_ns):
        raise ValueError('clock differs from native time')
    for name in ['upstream', 'search', 'selected']:
        if (arms[name].feasible == 0).any():
            raise ValueError('deployment deadline violation')
    choices = arms['joint'].validation_seed.where(native.adopt, arms['search'].validation_seed)
    if not choices.equals(arms['selected'].validation_seed):
        raise ValueError('validated a different program')
    for name, options in [('upstream', METHODS), ('joint', ['line_edit', 'bypass_edit'])]:
        best = pd.concat([arms[k].twirled.where(arms[k].feasible > 0) for k in options], axis=1).max(axis=1)
        np.testing.assert_allclose(arms[name].twirled.where(arms[name].feasible > 0), best, equal_nan=True)
    if (arms['search'].twirled + 1e-12 < arms['upstream'].twirled).any():
        raise ValueError('missing direct candidates')
    return arms


def topology_labels(panel, panels=PANELS):
    topologies = {}
    labels = {}
    for f, n in panels[panel]:
        graph = nx.Graph(split(source_for(f, n)).edges)
        key = next((name for name, g in topologies.items() if nx.is_isomorphic(g, graph)), f'{f}_{n}')
        topologies[key] = graph
        labels[f, n] = key
    return labels


def replay_actions(data, panel, panels=PANELS):
    graphs = {(f, n): set(split(source_for(f, n)).edges) for f, n in panels[panel]}
    for row in data.drop_duplicates('validation_seed').itertuples():
        initial = ast.literal_eval(row.initial)
        tokens = [initial.index(i) for i in range(WIDTH)]
        remaining = graphs[row.family, row.number].copy()
        links = ast.literal_eval(row.links)
        paths = sorted(tuple(sorted((LINE.index(p[0]), LINE.index(p[-1])))) for p, _ in links)
        services = []
        for op, i, j in ast.literal_eval(row.actions):
            if op not in ('cz', 'fused', 'swap', 'link') or (op != 'link' and abs(j-i) != 1):
                raise ValueError('illegal contact')
            if op == 'link':
                services.append((i, j))
            if op != 'swap':
                remaining.remove(tuple(sorted((tokens[i], tokens[j]))))
            if op in ('fused', 'swap'):
                tokens[i], tokens[j] = tokens[j], tokens[i]
        # The emitter indexes its output map by input site, not logical name.
        final = [tokens.index(initial.index(site)) for site in range(WIDTH)]
        if remaining or sorted(services) != paths or final != ast.literal_eval(row.final):
            raise ValueError('invalid logical interaction or decoding map')


def crossed_interval(values, topology):
    # Within each device, give identical graph structures one combined vote.
    means = values.groupby([values.index.get_level_values('device'), topology]).mean().unstack()
    if means.isna().any().any():
        raise ValueError('missing device/topology cell')
    rng = np.random.default_rng(763061)
    array = means.to_numpy()
    rows, cols = array.shape
    d = rng.integers(rows, size=(20000, rows, 1))
    g = rng.integers(cols, size=(20000, 1, cols))
    return dict(equal_topology_mean_pp=float(array.mean()),
                crossed_bootstrap_95=np.quantile(array[d, g].mean(axis=(1, 2)), [.025, .975]).tolist(),
                device_means=means.mean(axis=1).to_dict(), topology_means=means.mean().to_dict())


def summarize(panel):
    folder = OUT / ('cut_assignment_' + panel)
    data = pd.read_csv(folder/'programs.csv')
    arms = audit(data, panel)
    replay_actions(data, panel)
    labels = topology_labels(panel)
    ref, chosen = arms['search'], arms['selected']
    paired = chosen[['deadline_ns', 'ns', 'cx', 'thermal', 'se', 'bridges', 'measurements', 'adopt']].copy()
    paired['topology'] = [labels[f, n] for _, f, n in paired.index]
    paired['gain_pp'] = 100 * (chosen.thermal - ref.thermal)
    paired['gain_se_pp'] = 100 * np.hypot(chosen.se, ref.se).where(chosen.adopt, 0.)
    paired['time_saved_pct'] = 100 * (1 - chosen.ns / ref.ns)
    paired['cx_saved_pct'] = 100 * (1 - chosen.cx / ref.cx)
    report = dict(cases=len(chosen), rows=len(data), topologies=paired.topology.nunique(),
                  validated=data.validation_seed.nunique(), max_overlap_error=float((data.overlap-1).abs().max()),
                  max_score_error=float(data.max_error.max()), deadline_violations=0,
                  adopted=int(chosen.adopt.sum()), remote=int((chosen.bridges > 0).sum()),
                  measured=int((chosen.measurements > 0).sum()),
                  time_saved_pct=paired.time_saved_pct.mean(), cx_saved_pct=paired.cx_saved_pct.mean(),
                  slower=int((chosen.ns > ref.ns).sum()), more_cx=int((chosen.cx > ref.cx).sum()),
                  max_dual_gap=float((chosen.dual_upper-chosen.cut_floor).max()),
                  average_seconds=chosen[['upstream_s','search_s','generation_s','emission_s','screen_s']].mean().to_dict(),
                  search_gain=effects(paired.gain_pp), crossed=crossed_interval(paired.gain_pp, paired.topology),
                  without_chicago=effects(paired.gain_pp.drop('Chicago',level='device')))
    report['by_arm'] = {}
    for name, rows in arms.items():
        valid = rows.feasible > 0
        delta = 100 * (chosen.thermal - rows.thermal)
        paired[name + '_pp'] = delta
        paired[name + '_feasible'] = valid
        report['by_arm'][name] = dict(feasible=int(valid.sum()), mean_thermal=float(rows.thermal.mean()),
                                      raw=effects(delta), feasible_only=effects(delta[valid]) if valid.any() else None)
    # This is an upper envelope using held-out values, not a deployment rule.
    envelope = pd.concat([arms[m].thermal for m in METHODS], axis=1).max(axis=1)
    paired['envelope_pp'] = 100 * (chosen.thermal - envelope)
    report['unrestricted_upstream_envelope'] = effects(paired.envelope_pp)
    for name, first, second in [('relocation','bypass_edit','fixed_edit'), ('cut_initialization','bypass_edit','parent_edit'),
                                ('bypass_access','bypass_edit','line_edit'), ('limited_vs_expanded','balanced','search'),
                                ('ungated','joint','search')]:
        a, b = arms[first], arms[second]
        common = (a.feasible > 0) & (b.feasible > 0)
        delta = 100 * (a.thermal - b.thermal)
        paired[name + '_delta_pp'] = delta.where(common)
        report[name] = dict(both_feasible=int(common.sum()), shared=effects(delta[common]) if common.any() else None,
                            native_fallback=effects(100 * (a.thermal.where(a.feasible > 0, arms['native'].thermal) -
                                                          b.thermal.where(b.feasible > 0, arms['native'].thermal))))
    report['trial_counts'] = {name: dict(low=int(rows.trials.min()), high=int(rows.trials.max()),
                                         mean=float(rows.trials.mean())) for name, rows in arms.items()}
    report['by_family'] = paired.groupby('family')[['gain_pp','time_saved_pct','cx_saved_pct','adopt']].mean().to_dict('index')
    paired.to_csv(folder / 'decisions.csv')
    output = folder / 'summary.json'
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(output)
    print(panel, report['cases'], report['topologies'], report['search_gain'])
    print(report['crossed'])
    print('independent deployments', report['adopted'], 'remote', report['remote'], 'measured', report['measured'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panel', choices=PANELS)
    summarize(parser.parse_args().panel)
