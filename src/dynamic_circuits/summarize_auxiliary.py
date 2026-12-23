"""Audit complete paired route panels and replay decisions from screening data."""
import argparse
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_auxiliary_bench import ARMS, DEVICES, METHODS, RESOURCE_ARMS, workloads
from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_holdout import application
from dynamic_circuits.bus_parity import split
from dynamic_circuits.summarize_advanced import describe_points


KEYS = ['device', 'family', 'number', 'method']
POLICIES = {
    'line': ('calibrated', 'count'),
    'joint': ('calibrated', 'remote'),
    'line_three': ('calibrated', 'count', 'distance'),
    'joint_three': ('calibrated', 'count', 'remote'),
    'all': ARMS[1:],
    'remote_alloc': ('calibrated', 'count', 'remote_alloc'),
    'all_portfolio': ARMS[1:] + ('remote_alloc',),
    'resource_fixed': ('calibrated', 'count', 'resource_fixed'),
    'macro_scalar': ('calibrated', 'count', 'macro_scalar'),
    'resource_joint': ('calibrated', 'count', 'resource_joint'),
    'allocation_all': ('distance', 'calibrated', 'count', 'remote_alloc'),
    'resource_all': ('distance', 'calibrated', 'count', 'resource_joint'),
}


def clusters(values):
    # Resample whole devices. Keep the graph, placement and method panel intact.
    rng = np.random.default_rng(352015)
    panel = values.groupby(level='device').agg(['sum', 'size']).to_numpy()
    indices = rng.integers(len(panel), size=(20000, len(panel)))
    total = panel[indices].sum(axis=1)
    return np.quantile(total[:, 0]/total[:, 1], [.025, .975]).tolist()


def effects(delta):
    by_device = delta.groupby(level='device').mean()
    return dict(**describe_points(delta), device_bootstrap_95=clusters(delta),
                devices_positive=int((by_device > 1e-8).sum()),
                devices_negative=int((by_device < -1e-8).sum()))


def topologies(smoke):
    classes = {}
    labels = {}
    for family, number in workloads(smoke):
        graph = nx.Graph(list(split(application(family, number)).edges))
        label = next((k for k, v in classes.items() if nx.is_isomorphic(graph, v)), f'{family}_{number}')
        labels[family, number] = label
        classes[label] = graph
    return labels


def audit(data, smoke, *, route_limit=12):
    devices = DEVICES[:2] if smoke else DEVICES
    arms = ARMS + (('remote_alloc',) if 'remote_alloc' in set(data.arm) else ())
    if 'resource_joint' in set(data.arm):
        arms += RESOURCE_ARMS
    expected = {(d, f, n, m, a) for d in devices for f, n in workloads(smoke) for m in METHODS for a in arms}
    actual = set(data[KEYS+['arm']].itertuples(index=False, name=None))
    if actual != expected or len(expected) != len(data):
        raise ValueError('incomplete panel or duplicate methods')
    fixed = ['physical', 'initial', 'deadline_ns', 'repeats', 'beam', 'paths']
    if data[fixed].isna().any().any() or data.groupby(KEYS)[fixed].nunique().ne(1).any().any():
        raise ValueError('mismatched input conditions')
    base_limit = 3 if smoke else 6
    expected_limits = data.arm.map(lambda arm: route_limit if 'remote_alloc' in arms and arm != 'reference'
                                   else base_limit)
    if not data.limit.eq(expected_limits).all():
        raise ValueError('incorrect per-arm route budget')
    valid = data.feasible > 0
    tests = data[valid]
    fields = ['thermal', 'se', 'max_error', 'ns', 'cx', 'gap', 'error', 'screen_seed', 'validation_seed',
              'twirled', 'overlap', 'draws', 'bridges', 'measurements', 'aux_sites', 'reset_work_ns']
    if not np.isfinite(tests[fields].to_numpy()).all() or data.loc[~valid, fields[:3]].notna().any().any():
        raise ValueError('validation missing or assigned to an infeasible route')
    if (data.feasible > data.trials).any() or (data.trials[data.arm != 'reference'] > data.limit[data.arm != 'reference']).any():
        raise ValueError('trial counts inconsistent')
    if not valid.equals(data.fastest_ns.le(data.deadline_ns)) or tests.ns.gt(tests.deadline_ns).any():
        raise ValueError('inconsistent deadlines')
    ref = data[data.arm == 'reference']
    remote_arm = tests.arm.isin(('remote', 'remote_alloc', *RESOURCE_ARMS))
    if not ref.ns.eq(ref.deadline_ns).all() or not tests.bridges.gt(0).equals(remote_arm):
        raise ValueError('incorrect reference or remote arm')
    if data.adopt.dtype != bool or not data.adopt.equals(data.gap > 3.5*data.error + 1e-12):
        raise ValueError('incorrect screening decisions')
    if tests.max_error.max() > 1e-8 or (tests.overlap-1).abs().max() > 1e-8:
        raise ValueError('failed verification')
    if not data.repeats.eq(2 if smoke else 6).all():
        raise ValueError('incorrect number of independent passes')
    screen, validation = set(), set()
    for row in tests.itertuples():
        screen.update(range(int(row.screen_seed), int(row.screen_seed+2*row.draws)))
        validation.update(range(int(row.validation_seed), int(row.validation_seed+row.repeats)))
    program_fields = KEYS + ['actions', 'links']
    if screen & validation or tests.groupby('validation_seed')[program_fields].nunique().gt(1).any().any():
        raise ValueError('overlapping random draws')
    if tests.groupby('screen_seed')[program_fields].nunique().gt(1).any().any():
        raise ValueError('screening seed assigned to different programs')
    return dict(cases=len(ref), rows=len(data), validated=len(tests), independent_programs=int(tests.validation_seed.nunique()),
                max_state_error=float((tests.overlap-1).abs().max()), max_score_error=float(tests.max_error.max()),
                repeats=int(ref.repeats.iloc[0]), deadline_violations=0)


def decide(data, options, threshold=3.5, cap=False):
    # Restrict the selector to data available during compilation.
    inputs = data[KEYS+['arm', 'gap', 'error', 'cx', 'ns']].copy()
    inputs['lower'] = inputs.gap - threshold*inputs.error
    inputs = inputs.set_index(KEYS)
    ref = inputs[inputs.arm == 'reference']
    chosen = ref.arm.copy()
    best = pd.Series(1e-12, index=ref.index)
    for arm in options:
        trial = inputs[inputs.arm == arm].reindex(ref.index)
        keep = trial.lower > best
        if cap:
            keep &= trial.cx <= ref.cx
        chosen.loc[keep] = arm
        best.loc[keep] = trial.lower[keep]
    return chosen


def select(data, chosen):
    keys = chosen.rename('arm').reset_index()
    return keys.merge(data, on=KEYS+['arm'], validate='one_to_one').set_index(KEYS)


def metrics(base, selected):
    gain = 100*(selected.thermal-base.thermal)
    changed = selected.arm != 'reference'
    return dict(**effects(gain), changed=int(changed.sum()),
                time_saved_pct=float(100*(1-selected.ns/base.ns).mean()),
                cx_saved_pct=float(100*(1-selected.cx/base.cx).mean()),
                cx_increased=int((selected.cx > base.cx).sum()),
                bridges=int(selected.bridges.sum()), measurements=int(selected.measurements.sum()),
                uses_remote=int((selected.bridges > 0).sum()), measured=int((selected.measurements > 0).sum()),
                mean_aux_when_used=float(selected.aux_sites[selected.bridges > 0].mean()) if selected.bridges.any() else 0.,
                reset_work_ns=int(selected.reset_work_ns.sum()))


def previous(folder):
    data = pd.read_csv(folder/'crossing.csv')
    keys = ['device', 'algorithm', 'placement']
    old = pd.read_csv(folder/'clifford_comparison.csv').set_index(keys)
    for arm, rows in data.groupby('arm'):
        matched = rows.set_index(keys).reindex(old.index)
        for x, y in [('prior_thermal', 'protected_result'), ('prior_ns', 'protected_ns'),
                     ('prior_cx', 'protected_cx'), ('deadline_ns', 'deadline_ns')]:
            np.testing.assert_allclose(matched[x], old[y], atol=1e-10, rtol=0.)
    data['gain'] = 100*(data.thermal-data.prior_thermal).where(data.adopt, 0.)
    panel = data.pivot(index=keys, columns='arm', values='gain')
    if panel.isna().any().any():
        raise ValueError('missing previous comparison')
    return {name: effects(panel.calibrated-panel[name]) for name in ('distance', 'count')} | {
        'calibrated': effects(panel.calibrated), 'prior_cases': len(old)}


def compare_policies(data, smoke):
    base = select(data, decide(data, ()))
    available = set(data.arm)
    policies = {name: select(data, decide(data, arms)) for name, arms in POLICIES.items()
                if set(arms) <= available}
    policies['capped'] = select(data, decide(data, POLICIES['joint_three'], cap=True))
    chosen = policies['joint_three']
    paired = base[['thermal', 'ns', 'cx']].add_prefix('base_')
    topology = topologies(smoke)
    paired['topology'] = [topology[f, n] for _, f, n, _ in paired.index]
    for name, selected in policies.items():
        paired[name+'_choice'] = selected.arm
        paired[name+'_pp'] = 100*(selected.thermal-base.thermal)
    paired['increment_pp'] = paired.joint_three_pp-paired.line_three_pp
    paired['marginal_pp'] = paired.all_pp-paired.line_three_pp
    paired['time_saved_pct'] = 100*(1-chosen.ns/base.ns)
    paired['cx_saved_pct'] = 100*(1-chosen.cx/base.cx)
    paired['remote'] = chosen.bridges > 0
    paired['measured'] = chosen.measurements > 0
    paired['joint_se_pp'] = 100*np.hypot(chosen.se, base.se).where(chosen.arm != 'reference', 0.)
    paired['aux_sites'] = chosen.aux_sites
    paired['measurements'] = chosen.measurements
    paired['bridges'] = chosen.bridges
    paired['reset_work_ns'] = chosen.reset_work_ns
    paired['gain_pp'] = paired.joint_three_pp
    summary = {name: metrics(base, selected) for name, selected in policies.items()}
    summary['two_search_difference'] = effects(paired.joint_pp-paired.line_pp)
    summary['three_search_difference'] = effects(paired.increment_pp)
    summary['added_remote'] = effects(paired.marginal_pp)
    if 'remote_alloc' in policies:
        paired['allocation_increment_pp'] = paired.remote_alloc_pp - paired.joint_three_pp
        paired['portfolio_increment_pp'] = paired.all_portfolio_pp - paired.line_three_pp
        summary['allocation_difference'] = effects(paired.allocation_increment_pp)
        summary['portfolio_difference'] = effects(paired.portfolio_increment_pp)
    if 'resource_joint' in policies:
        differences = {'resource_vs_line': ('resource_all', 'line_three'),
                       'resource_vs_fixed': ('resource_all', 'all'),
                       'resource_vs_allocation': ('resource_all', 'allocation_all'),
                       'resource_vs_scalar': ('resource_joint', 'macro_scalar'),
                       'macro_vs_fixed_resource': ('resource_joint', 'resource_fixed')}
        for name, (new, old) in differences.items():
            paired[name + '_pp'] = paired[new + '_pp'] - paired[old + '_pp']
            summary[name] = effects(paired[name + '_pp'])
    return paired, summary


def summary(label):
    folder = OUT/label
    data = pd.read_csv(folder/'auxiliary.csv')
    smoke = label.endswith('smoke')
    route_specific = 'remote_alloc' in set(data.arm)
    result = audit(data, smoke, route_limit=32 if 'wide' in label else 12)
    panel, policies = compare_policies(data, smoke)
    result['policy'] = policies
    result['previous'] = previous(folder) if label in ('smoke', 'full') else None
    result['unique_topologies'] = int(panel.topology.nunique())
    columns = ['gain_pp', 'line_three_pp', 'increment_pp', 'marginal_pp', 'capped_pp',
               'time_saved_pct', 'cx_saved_pct', 'remote', 'measured']
    if route_specific:
        columns.extend(('allocation_increment_pp', 'portfolio_increment_pp'))
    if 'resource_joint' in set(data.arm):
        columns.extend(name + '_pp' for name in ('resource_vs_line', 'resource_vs_fixed',
                                                'resource_vs_allocation', 'resource_vs_scalar',
                                                'macro_vs_fixed_resource'))
    for name in ['device', 'family', 'method', 'topology']:
        result['by_'+name] = panel.groupby(name)[columns].mean().to_dict('index')
    result['equal_topology'] = panel.groupby('topology')[columns].mean().mean().to_dict()
    rest = panel[~panel.index.get_level_values('device').isin(['Chicago', 'Phoenix'])]
    result['long_paths'] = {key: effects(rest[key]) for key in columns[:5]}
    ref = select(data, decide(data, ()))
    result['threshold'] = {}
    for cutoff in (0., 2., 3.5, 5., 8.):
        chosen = select(data, decide(data, POLICIES['joint_three'], cutoff))
        result['threshold'][str(cutoff)] = metrics(ref, chosen)
    result['arms'] = {}
    arms = ARMS[1:] + (('remote_alloc',) if route_specific else ())
    if 'resource_joint' in set(data.arm):
        arms += RESOURCE_ARMS
    for arm in arms:
        rows = data[data.arm == arm].set_index(KEYS)
        raw = 100*(rows.thermal-ref.thermal).dropna()
        result['arms'][arm] = dict(trials=int(rows.trials.sum()), feasible=int(rows.feasible.sum()),
                                   no_route=int((rows.trials == 0).sum()), no_feasible=int(rows.ns.isna().sum()),
                                   raw=describe_points(raw) if len(raw) else None,
                                   compile_s=float(rows.compile_s.mean()), expansions=float(rows.expanded.mean()),
                                   screened=metrics(ref, select(data, decide(data, (arm,)))))
    result['mean_setup_s'] = float(data.groupby('device').setup_s.first().mean())
    result['mean_control_panel_s'] = float(data.groupby(KEYS[:3]).controls_s.first().mean())
    result['strongest_control'] = effects(panel.loc[ref.groupby(level=KEYS[:3]).twirled.idxmax(), 'gain_pp'])
    panel.to_csv(folder/'auxiliary_decisions.csv')
    output = folder/'auxiliary_summary.json'
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(output)
    print(result['cases'], 'cases,', result['unique_topologies'], 'topologies')
    names = ('joint_three', 'line_three', 'three_search_difference', 'capped')
    if route_specific:
        names += ('remote_alloc', 'allocation_difference', 'portfolio_difference')
    if 'resource_joint' in set(data.arm):
        names += ('resource_all', 'resource_vs_line', 'resource_vs_fixed', 'resource_vs_allocation',
                  'resource_vs_scalar', 'macro_vs_fixed_resource')
    for name in names:
        print(name, result['policy'][name])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=('smoke', 'full', 'portfolio_smoke', 'portfolio_full',
                                        'resource_smoke', 'resource_full',
                                        'resource_refined_smoke', 'resource_refined_full',
                                        'resource_wide_smoke', 'resource_wide_full'))
    summary(parser.parse_args().label)
