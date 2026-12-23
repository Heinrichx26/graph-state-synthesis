"""Replay the gate portfolios inside complete fixed-layout MQT Bench circuits."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_baselines import baselines
from dynamic_circuits.bus_calibration import OUT, Calibration
from dynamic_circuits.bus_channel import average_fidelity
from dynamic_circuits.bus_liao import protocols
from dynamic_circuits.bus_policy_thermal import recover
from dynamic_circuits.bus_profiles import optimize
from dynamic_circuits.bus_retime import evaluate
from dynamic_circuits.bus_routing import auxiliary_paths, route, verify_permutation, workload
from dynamic_circuits.bus_schedule import Library
from dynamic_circuits.bus_thermal import validate
from dynamic_circuits.run_bus import FEEDBACK, write_csv
from dynamic_circuits.run_bus_applications import Choice, tasks
from dynamic_circuits.run_retime import improve


POLICIES = ('published', 'balanced', 'combined')


def menu(cal, physical):
    bus = cal.bus(physical)
    lib = Library(bus)
    fixed = baselines(lib, FEEDBACK)
    series = list(fixed.items()) + [(name,t) for name,_,_,t in protocols(lib)]
    points = optimize(0, bus, None, 'current', suffix_pruning=True)
    catalog = {}
    pool = [fixed['bell']]
    for policy in ('bell', *POLICIES):
        for row in points:
            if row['policy'] == policy:
                trace = recover(lib, series, dict(row,cuts=str(row['cuts']),pivots=str(row['pivots'])))
                if trace not in pool:
                    pool.append(trace)
        # A locally dominated implementation may benefit a complete program.
        # Keep the same earlier options in each expanded menu.
        catalog[policy] = [Choice(t.released, average_fidelity(bus,t), t.count('CX'), len(t.cuts),
                                 t.cuts, t.pivots, t) for t in pool]
    return catalog


def run_device(args):
    device, inputs, smoke = args
    cal = Calibration(device)
    paths = auxiliary_paths(cal.graph)
    catalog, output = {}, []
    for index,row in inputs:
        name = row['algorithm']
        original = workload(name)
        circuit, perm = route(original, ast.literal_eval(row['edges']), int(row['seed']))
        verify_permutation(original, circuit, perm)
        frame = row['frame']=='True'
        jobs = tasks(cal, circuit, paths, catalog, build_menu=menu)
        menus = [opts for _,opts in jobs if isinstance(opts,dict)]
        choices = tuple(opts['bell'][0] for opts in menus)
        scores, validation = {}, {}

        def score(plan):
            if plan not in scores:
                f, ns, _, _ = evaluate(cal, circuit, jobs, plan, frame, FEEDBACK, scheme='asap')
                scores[plan] = f,ns
            return scores[plan]

        baseline, duration = score(choices)
        if duration != int(row['duration_ns']) or abs(baseline-float(row['fidelity']))>1e-9:
            raise ValueError('failed reconstruction of the original route')
        line = int(row['deadline_ns'])
        deadline = max(duration, line)
        for policy in ('bell', *POLICIES):
            if policy != 'bell':
                choices = improve(choices, menus, policy, deadline, score)
            f, ns = score(choices)
            if ns>deadline:
                raise ValueError('missed program deadline')
            if choices not in validation:
                evaluate(cal, circuit, jobs, choices, frame, FEEDBACK, scheme='asap',check=True)
                validation[choices] = validate(cal,circuit,jobs,choices,'asap',2 if smoke else 8,
                                               812000+index*100+10*len(validation),frame)
            stats = validation[choices]
            if abs(stats['twirled']-f)>1e-9:
                raise ValueError('inconsistent channel prediction')
            indices = [opts[policy].index(c) for opts,c in zip(menus,choices,strict=True)]
            output.append(dict(device=device,algorithm=name,frame=frame,policy=policy,remote=len(choices),
                               line_ns=line,deadline_ns=deadline,duration_ns=ns,meets_line=ns<=line,
                               candidates=len(scores),indices=indices,**stats))
        print(device, name, frame, len(scores), flush=True)
    return output


def run(label):
    groups = {}
    with (OUT/label/'retiming.csv').open(encoding='utf8') as handle:
        for index,row in enumerate(csv.DictReader(handle)):
            if (row['router'],row['ground'],row['schedule'],row['policy'])==('noise_rtg','True','asap','bell'):
                groups.setdefault(row['device'], []).append((index,row))
    workers = min(len(groups),max(1,(os.cpu_count() or 1)//5))
    jobs = [(device,rows,label=='smoke') for device,rows in groups.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(run_device,jobs) for r in group]
    write_csv(OUT/label/'programs.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['smoke','full'])
    run(parser.parse_args().label)
