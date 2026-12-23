"""Audit the exact solver, context search, and time-compaction experiments."""
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import OUT


def describe(delta):
    values = 100 * np.asarray(delta, dtype=float)
    return dict(n=int(len(values)), mean_pp=float(values.mean()), median_pp=float(np.median(values)),
                min_pp=float(values.min()), max_pp=float(values.max()),
                wins=int((values > 1e-10).sum()), ties=int((np.abs(values) <= 1e-10).sum()),
                losses=int((values < -1e-10).sum()))


def describe_points(points):
    values = np.asarray(points, dtype=float)
    return dict(n=int(len(values)), mean_pp=float(values.mean()), median_pp=float(np.median(values)),
                min_pp=float(values.min()), max_pp=float(values.max()),
                wins=int((values > 1e-8).sum()), ties=int((np.abs(values) <= 1e-8).sum()),
                losses=int((values < -1e-8).sum()))


def integrated(data):
    rows = []
    keys = ['year', 'case', 'policy', 'stage']
    for key, group in data.groupby(keys):
        group = group.sort_values('ready_ns')
        start = int(group.start_ns.iloc[0])
        end = int(group.end_ns.iloc[0])
        points = np.maximum(group.ready_ns.to_numpy(), start)
        widths = np.diff(np.r_[points, end + 1])
        rows.append(dict(zip(keys, key), fidelity=float(np.average(group.actual, weights=widths)),
                            planning=float(np.average(group.planning, weights=widths)),
                            duration=float(np.average(group.ready_ns, weights=widths))))
    return pd.DataFrame(rows)


def compaction(folder):
    result = {}
    for name in ('current', 'history', 'new'):
        path = folder / f'compact_{name}.csv'
        if not path.exists():
            continue
        integrated_data = integrated(pd.read_csv(path))
        result[name] = {}
        for policy in ('published', 'balanced', 'combined'):
            table = integrated_data[integrated_data.policy == policy].pivot(
                index=['year', 'case'], columns='stage', values='fidelity')
            result[name][policy] = dict(compact=describe(table.compact - table.original),
                                        fixed=describe(table.fixed - table.original),
                                        selective=describe(table.selective - table.original))
        thermal_path = folder / f'compact_thermal_{name}.csv'
        if thermal_path.exists():
            thermal = pd.read_csv(thermal_path)
            means = thermal.groupby(['policy', 'stage']).thermal.mean()
            result[name]['thermal'] = dict(
                mean={f'{policy}/{stage}': float(value) for (policy, stage), value in means.items()},
                max_abs_twirled=float(np.abs(thermal.thermal - thermal.twirled).max()),
                max_se=float(thermal.se.max()))
    return result


def context(folder):
    data = pd.read_csv(folder / 'context_programs.csv')
    result = {}
    table = data.pivot_table(index=['device', 'algorithm', 'frame'], columns='policy',
                             values='thermal', aggfunc='first')
    for baseline in ('line', 'published', 'balanced', 'weighted_balanced'):
        result['combined_vs_' + baseline] = describe(table.combined - table[baseline])
    for frame, group in data.groupby('frame'):
        table = group.pivot_table(index=['device', 'algorithm'], columns='policy',
                                  values='thermal', aggfunc='first')
        result['frame_' + str(frame)] = dict(
            combined_vs_balanced=describe(table.combined - table.balanced),
            combined_vs_published=describe(table.combined - table.published),
            combined_vs_line=describe(table.combined - table.line))
    result['deadline_violations'] = int((data.duration_ns > data.deadline_ns).sum())
    result['max_fast_error'] = float(data.fast_error.max())
    result['max_score_error'] = float(data.max_error.max())
    return result


def factor(folder):
    data = pd.read_csv(folder / 'factor_chains.csv')
    grouped = data.groupby('size').agg(
        cases=('size', 'size'), median_speedup=('speedup', 'median'),
        minimum_speedup=('speedup', 'min'), mean_storage_reduction=('storage_pct', 'mean'),
        maximum_error=('max_error', 'max')).reset_index()
    return dict(cases=int(len(data)), median_speedup=float(data.speedup.median()),
                minimum_speedup=float(data.speedup.min()),
                mean_storage_reduction_pct=float(data.storage_pct.mean()),
                maximum_error=float(data.max_error.max()), by_size=grouped.to_dict('records'))


def checks(folder):
    result = {}
    for name, fields in [('frontier_check', ['error', 'pruned_error']),
                         ('context_check', ['max_error']), ('cleanup_check', ['max_error'])]:
        path = folder / f'{name}.csv'
        if path.exists():
            data = pd.read_csv(path)
            result[name] = {field: float(data[field].max()) for field in fields if field in data}
    return result


def profile_equivalence(folder):
    reference = pd.read_csv(folder / 'profiles.csv')
    grouped = pd.read_csv(folder / 'factorized_pruned_profiles.csv')
    keys = ['case', 'calibration', 'policy', 'ready_ns']
    reference = reference.set_index(keys).sort_index()
    grouped = grouped.set_index(keys).sort_index()
    if not reference.index.equals(grouped.index):
        raise ValueError('factorized profile index changed')
    values = (reference[['planning', 'actual']] - grouped[['planning', 'actual']]).abs()
    return dict(rows=int(len(reference)), planning_error=float(values.planning.max()),
                actual_error=float(values.actual.max()), cuts_changed=int((reference.cuts != grouped.cuts).sum()),
                pivots_changed=int((reference.pivots != grouped.pivots).sum()))


def route_ablation(folder):
    result = {}
    for name in ('context_programs', 'context_routes4', 'context_compact_routes2'):
        path = folder / f'{name}.csv'
        if not path.exists():
            continue
        data = pd.read_csv(path)
        table = data.pivot_table(index=['device', 'algorithm', 'frame'], columns='policy',
                                 values='thermal', aggfunc='first')
        result[name] = dict(rows=int(len(data)), max_fast_error=float(data.fast_error.max()),
                            max_score_error=float(data.max_error.max()),
                            deadline_violations=int((data.duration_ns > data.deadline_ns).sum()),
                            combined_vs_balanced=describe(table.combined - table.balanced),
                            compact_vs_combined=(describe(table.combined_compact - table.combined)
                                                 if 'combined_compact' in table else None))
    return result


def crossing(folder):
    path = folder / 'crossing.csv'
    if not path.exists():
        return None
    data = pd.read_csv(path)
    keys = ['device', 'algorithm', 'placement']
    if not set(keys + ['arm']).issubset(data.columns):
        raise ValueError('crossing output is missing matched-case keys')
    mapped_adopt = data['adopt'].map({'True': True, 'False': False})
    data['adopt'] = mapped_adopt.where(mapped_adopt.notna(), data['adopt']).astype(bool)
    expected = pd.read_csv(folder / 'clifford_comparison.csv')[keys]
    expected = pd.MultiIndex.from_frame(expected.drop_duplicates()).sort_values()
    observed = pd.MultiIndex.from_frame(data[keys + ['arm']])
    cases = pd.MultiIndex.from_frame(data[keys]).drop_duplicates().sort_values()
    if not observed.is_unique or not cases.equals(expected):
        raise ValueError('crossing output has duplicate or unknown cases')
    if len(observed) != 3 * len(expected) or set(data.arm) != {'distance', 'count', 'calibrated'}:
        raise ValueError('incomplete matched crossing experiment')
    for arm, group in data.groupby('arm'):
        current = pd.MultiIndex.from_frame(group[keys]).sort_values()
        if len(group) != len(expected) or not current.equals(expected):
            raise ValueError(f'incomplete {arm} crossing arm')
    if data.groupby(keys).arm.nunique().ne(3).any():
        raise ValueError('a crossing case is missing an ablation arm')
    # The incumbent and deadline are frozen across all three arms.
    for field in ('prior_thermal', 'prior_ns', 'prior_cx', 'deadline_ns'):
        table = data.pivot(index=keys, columns='arm', values=field)
        if table.isna().any().any() or not (table.nunique(axis=1) <= 1).all():
            raise ValueError(f'{field} changed between crossing arms')
    repeats = {}
    for source in ('clifford_joins', 'access_screen'):
        source_path = folder / f'{source}.csv'
        if not source_path.exists():
            continue
        selected = pd.read_csv(source_path)
        selected = selected[selected.selected.astype(str).str.lower().eq('true')]
        for row in selected[keys + ['repeats']].itertuples(index=False):
            repeats[row[:3]] = int(row[3])
    if set(repeats) != set(expected):
        raise ValueError('missing independent validation repeat counts')
    data['repeats'] = [repeats[tuple(row)] for row in data[keys].itertuples(index=False, name=None)]
    if (data.ns.dropna() > data.loc[data.ns.notna(), 'deadline_ns']).any():
        raise ValueError('crossing route missed its incumbent deadline')
    if float(data.max_error.max()) > 1.e-8 or float(np.abs(data.overlap-1.).max()) > 1.e-8:
        raise ValueError('failed circuit equivalence check')
    data['raw_pp'] = 100 * (data.thermal - data.prior_thermal)
    data['accepted_pp'] = data.raw_pp.where(data.adopt, 0.)
    data['time_saved_pct'] = 100 * (1 - data.ns / data.prior_ns)
    data['cx_saved_pct'] = 100 * (1 - data.cx / data.prior_cx)
    result = dict(rows=int(len(data)), cases=int(len(data)//3),
                  all_routes_verified=True, deadline_violations=0,
                  by_method={}, by_family={}, by_group={}, by_device={},
                  exact_crossing_bound=pd.read_csv(folder/'crossing_check.csv').to_dict('records'))
    for arm, group in data.groupby('arm'):
        accepted = group[group.adopt]
        result['by_method'][arm] = dict(
            candidates=int(group.ns.notna().sum()), accepted=int(group.adopt.sum()),
            rejected=int((~group.adopt).sum()), raw=describe_points(group.raw_pp.dropna()),
            accepted_programs=describe_points(accepted.raw_pp),
            deployed_gain=describe_points(group.accepted_pp),
            mean_search_seconds=float(group.compile_s.mean()),
            accepted_time_saved_pct=describe_points(100 * (1-accepted.ns/accepted.prior_ns)),
            accepted_cx_saved_pct=describe_points(100 * (1-accepted.cx/accepted.prior_cx)))
    for field, key in [('by_family', 'family'), ('by_group', 'group'), ('by_device', 'device')]:
        data['family'] = data.algorithm.str.split('_').str[0]
        table = data.groupby([key, 'arm']).accepted_pp.agg(['mean', 'median', 'sum']).reset_index()
        result[field] = {name: {arm: dict(mean_pp=float(row['mean']), median_pp=float(row['median']),
                                                   total_pp=float(row['sum']))
                                for arm, row in group.set_index('arm').iterrows()}
                         for name, group in table.groupby(key)}
    cal = data[data.arm == 'calibrated']
    accepted = cal[cal.adopt]
    result['calibrated'] = dict(
        raw_mean_pp=float(cal.raw_pp.mean()), deployed_mean_pp=float(cal.accepted_pp.mean()),
        paired_screen_mean_pp=float(cal.gap.mean()*100), paired_screen_se_pp=float(cal.error.mean()*100),
        accepted_vs_previous_gain_pp=float(accepted.raw_pp.mean()),
        accepted_validation_min_pp=float(accepted.raw_pp.min()),
        accepted_validation_max_pp=float(accepted.raw_pp.max()),
        accepted_z_min=float((accepted.gap/accepted.error).min()),
        unchanged_cases=int((~cal.adopt).sum()),
        cases_with_no_feasible_candidate=int(cal.ns.isna().sum()),
        validation_repeats=int(cal.repeats.mode().iloc[0]),
        validation_repeats_min=int(cal.repeats.min()),
        validation_repeats_max=int(cal.repeats.max()))
    return result


def run(label):
    folder = OUT / label
    report = dict(scope='Fixed-layout remote CNOT programs and exact clean-bus profiles',
                  compaction=compaction(folder), context=context(folder),
                  factor=factor(folder), profile_equivalence=profile_equivalence(folder),
                  route_ablation=route_ablation(folder), crossing=crossing(folder), checks=checks(folder))
    target = folder / 'advanced_summary.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False,
                                  default=lambda value: value.item()) + '\n', encoding='utf8')
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke', 'full'])
    run(parser.parse_args().label)

