"""Estimate the nonunital correction with independent calibration-model probes."""
from math import sqrt
from time import perf_counter

import numpy as np

from .bus_parity import equivalent
from .bus_retime import evaluate
from .bus_routing import WIDTH, verify_permutation
from .bus_thermal import program, propagate, validate
from .run_bus import FEEDBACK


ADVANCED = ('occupied','pairwise','joint')
BASELINES = ('native','sabre','level3','line_cz','star','reorder')


def probes(cal, entry):
    ideal,events,start,gaps,transfer = evaluate(cal,entry.circuit,entry.jobs,entry.choices,
                                                  False,FEEDBACK,scheme='log',return_schedule=True)
    if abs(transfer.mean()-entry.fidelity)>1e-9 or int(start[-1])!=entry.ns:
        raise ValueError('frozen program mismatch')
    return program(cal,ideal,events,start,gaps,False),transfer


def residual_sample(design, masks, seed):
    args,transfer = design
    # The Pauli-twirled observable is a control variate with known mean.
    observed = propagate(*args,masks,True,seed)
    return transfer.mean() + observed - transfer[masks]


def compare(proposal, baseline, masks, seed):
    delta = residual_sample(proposal,masks,seed+41)
    delta -= residual_sample(baseline,masks,seed+42)
    return float(delta.mean()), float(delta.std(ddof=1)/sqrt(len(masks)))


def screen(cal,placed,initial,candidates,deadline,seed,repeats,*,extra=(),additional=()):
    start = perf_counter()
    finalists = []
    for family in (*BASELINES,*ADVANCED,'bell','balanced',*extra,*additional):
        eligible = [c for c in candidates.get(family,()) if c.ns<=deadline]
        if eligible:
            finalists.append(max(eligible,key=lambda e:e.key()))
    designs, predictions = {}, {}
    rng = np.random.default_rng(seed)
    first = rng.choice(1<<WIDTH,4096,replace=False)
    for j,entry in enumerate(finalists):
        equivalent(placed,entry.circuit,entry.permutation)
        design = probes(cal,entry)
        designs[entry.name] = design
        predictions[entry.name] = float(residual_sample(design,first,seed+10+j).mean())

    def best(families):
        eligible = (c for c in finalists if c.name in families)
        return max(eligible,key=lambda e:(predictions[e.name],-e.ns),default=None)

    baseline = best(BASELINES + extra)
    challenger = best(ADVANCED)
    selected = baseline
    gap,uncertainty = 0.,0.
    if challenger is not None:
        # The comparison uses fresh masks and independent relaxation draws.
        second = rng.choice(1<<WIDTH,16384,replace=False)
        gap,uncertainty = compare(designs[challenger.name],designs[baseline.name],second,seed)
        if gap > 3*uncertainty + 1e-12:
            selected = challenger
    incumbent = selected
    proposal = best(additional)
    extra_gap,extra_error = 0.,0.
    if proposal is not None:
        third = rng.choice(1<<WIDTH,16384,replace=False)
        extra_gap,extra_error = compare(designs[proposal.name],designs[incumbent.name],third,seed+700)
        if extra_gap>3*extra_error+1e-12:
            selected = proposal
    elapsed = perf_counter()-start
    # Keep independent validation of the challenger even after a fallback.
    rows = []
    for j,entry in enumerate(finalists):
        stats = dict(thermal=None,se=None,noise_seed=None,overlap=None,max_error=None)
        if entry is baseline or entry is challenger or entry is proposal:
            overlap = verify_permutation(placed,entry.circuit,entry.permutation)
            noise_seed = seed + 100 + 20*j
            tested = validate(cal,entry.circuit,entry.jobs,entry.choices,'log',repeats,noise_seed,False)
            stats = dict(thermal=tested['thermal'],se=tested['se'],noise_seed=noise_seed,
                         overlap=overlap,max_error=tested['max_error'])
        links = [(path,menu['combined'].index(choice)) for (path,menu),choice in
                 zip((job for job in entry.jobs if isinstance(job[1],dict)),entry.choices,strict=True)]
        cx = entry.circuit.count_ops().get('cx',0) + sum(c.cx-1 for c in entry.choices)
        rows.append(dict(method=entry.name,trial=entry.seed,reference=entry is baseline,
                         challenger=entry is challenger,selected=entry is selected,initial=initial,
                         final=entry.permutation,deadline_ns=deadline,duration_ns=entry.ns,cx=cx,
                         bridges=len(links),measurements=sum(c.measures for c in entry.choices),
                         parity_cx=sum(op[0]=='cx' for op in entry.actions),twirled=entry.fidelity,
                         predicted=predictions[entry.name],screen_gap=gap,screen_se=uncertainty,
                         screen_seed=seed,screen_s=elapsed,**stats,links=links,actions=entry.actions))
        if additional:
            rows[-1].update(incumbent=entry is incumbent,proposal=entry is proposal,
                            extra_gap=extra_gap,extra_se=extra_error)
    return rows
