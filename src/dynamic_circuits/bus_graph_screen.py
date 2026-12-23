"""Rescore distinct bridge implementations with fresh nonunital relaxation draws."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dynamic_circuits.bus_calibration import OUT
from dynamic_circuits.bus_contact_assignment import Route
from dynamic_circuits.bus_cut_bench import Compiler, platform_for, source_for
from dynamic_circuits.bus_graph_polish import ARMS, CASES, PLATFORMS
from dynamic_circuits.bus_relaxation import Conditional, standard_error
from dynamic_circuits.run_bus import write_csv
from dynamic_circuits.summarize_clock import compare
from dynamic_circuits.summarize_cut import KEYS


def device_job(job):
    panel, device, data = job
    cal, net, _ = platform_for(device)
    records = []
    for (family, number), rows in data.groupby(['family', 'number']):
        start = perf_counter()
        compiler = Compiler(cal, net, source_for(family, number))
        index = 100 * PLATFORMS[panel].index(device) + CASES[panel].index((family, number))
        seed = 3900000000 + 10000000 * list(CASES).index(panel) + 1000 * index
        draws = 3 if panel.endswith('smoke') else 12
        estimates = []
        for j, row in enumerate(rows.drop_duplicates('actions').itertuples()):
            route = Route(ast.literal_eval(row.initial), ast.literal_eval(row.actions))
            entry = compiler.compile(route)
            if entry.ns != row.ns or abs(entry.fidelity - row.twirled) > 1e-10 or entry.ns > row.deadline_ns:
                raise ValueError('bridge program drift')
            design = Conditional(cal, entry)
            paths = np.stack([design.sample(seed + 100*j + i) for i in range(draws)])
            estimates.append(dict(device=device, family=family, number=number, arm=row.arm,
                                  seed=seed + 100*j, draws=draws, estimate=float(paths.mean()),
                                  se=standard_error(paths), ns=entry.ns))
        winner = max(estimates, key=lambda x: (x['estimate'], -x['ns']))
        elapsed = perf_counter() - start
        records.extend(dict(**r, chosen=r is winner, elapsed_s=elapsed) for r in estimates)
    return records


def run(panel):
    folder = OUT / ('polish_' + panel)
    paired = pd.read_csv(folder / 'decisions.csv', float_precision='round_trip').set_index(KEYS).sort_index()
    clock_dir = OUT / ('clock_' + panel)
    clock = pd.read_csv(clock_dir / 'programs.csv', float_precision='round_trip')
    inputs = pd.concat([clock[clock.arm.isin(['beam_move', 'static_move','timed_move'])],
                        pd.read_csv(folder / 'programs.csv', float_precision='round_trip')], join='inner')
    chosen = paired.copy()
    chosen['screen_s'] = 0.
    chosen['screened'] = False
    # Only the cheap winner's resource type triggers extra simulation.
    eligible = paired[paired.bridges > 0].index
    if len(eligible):
        fields = KEYS + ['arm','initial','actions','ns','twirled','deadline_ns']
        test = inputs[inputs.set_index(KEYS).index.isin(eligible)][fields]
        jobs = [(panel, device, rows) for device, rows in test.groupby('device')]
        with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            estimates = [r for batch in pool.map(device_job, jobs) for r in batch]
        write_csv(folder / 'screen.csv', estimates)
        scores = pd.DataFrame(estimates)
        winners = scores[scores.chosen].set_index(KEYS).sort_index()
        if not winners.index.equals(eligible) or np.any(np.diff(np.sort(scores.seed)) < scores.draws.max()):
            raise ValueError('incomplete bridge screen')
        selected = winners.reset_index()[KEYS + ['arm']].merge(inputs, on=KEYS + ['arm'], validate='1:1').set_index(KEYS)
        fields = ['arm','initial','actions','final','links','cx','ns','twirled','thermal','se',
                  'validation_seed','bridges','measurements']
        chosen.loc[eligible, fields] = selected.loc[eligible, fields]
        chosen.loc[eligible, 'screen_s'] = winners.elapsed_s
        chosen.loc[eligible, 'screened'] = True
    prior = pd.read_csv(OUT / ('graph_' + panel) / 'decisions.csv', float_precision='round_trip').set_index(KEYS).sort_index()
    def arm(tag):
        return prior[[tag+'_'+k for k in ('thermal','se','ns','cx','validation_seed')]].rename(columns=lambda x: x.removeprefix(tag+'_'))
    reference, earlier = arm('reference'), arm('selected')
    for tag in ('reference','previous','common', *ARMS):
        chosen[tag+'_gain_pp'] = 100 * (chosen.thermal - chosen[tag+'_thermal'])
    chosen['time_saved_pct'] = 100 * (1 - chosen.ns / reference.ns)
    chosen['cx_saved_pct'] = 100 * (1 - chosen.cx / reference.cx)
    if (chosen.ns > chosen.deadline_ns).any() or chosen.isna().any().any():
        raise ValueError('invalid screened program')
    result = dict(cases=len(chosen), screened=int(chosen.screened.sum()),
                  changed=int((chosen.arm != paired.arm).sum()), arms=chosen.arm.value_counts().to_dict(),
                  mean_thermal=chosen.thermal.mean(), reference_thermal=reference.thermal.mean(),
                  mean_search_s=chosen.extra_s.mean(), mean_screen_s=chosen.screen_s.mean(),
                  remote=int((chosen.bridges>0).sum()), measured=int((chosen.measurements>0).sum()),
                  deadline_violations=0, vs_reference=compare(chosen,reference,chosen.topology),
                  vs_previous=compare(chosen,earlier,chosen.topology), vs_unscreened=compare(chosen,paired,chosen.topology))
    chosen.to_csv(folder / 'deployment.csv')
    (folder / 'deployment.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    print(panel, result['screened'], result['changed'], result['mean_thermal'], result['vs_reference']['mean_pp'],
          result['vs_previous']['losses'], result['vs_unscreened']['losses'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=CASES)
    for panel in parser.parse_args().panels:
        run(panel)
