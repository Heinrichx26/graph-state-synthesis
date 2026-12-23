"""Allocate remote gate implementations on a complete compiled circuit."""
from dataclasses import replace

from .bus_retime import evaluate
from .run_bus import FEEDBACK


def allocate_macros(cal, entry, deadline):
    """Improve a fixed route using the complete circuit's fidelity and duration."""
    alternatives = [options['combined'] for _, options in entry.jobs if isinstance(options, dict)]
    if len(alternatives) != len(entry.choices):
        raise ValueError('remote operation and macro counts differ')
    cache = {entry.choices: (entry.fidelity, entry.ns)}

    def score(choices):
        if choices not in cache:
            cache[choices] = evaluate(cal, entry.circuit, entry.jobs, choices, False, FEEDBACK,
                                      scheme='log')[:2]
        return cache[choices]

    best = entry.choices
    fidelity, duration = score(best)
    while True:
        previous = best
        for index, menu in enumerate(alternatives):
            for choice in menu:
                candidate = best[:index] + (choice,) + best[index + 1:]
                candidate_fidelity, candidate_duration = score(candidate)
                if duration > deadline:
                    accept = (candidate_duration, -candidate_fidelity) < (duration, -fidelity)
                else:
                    accept = (candidate_duration <= deadline and
                              candidate_fidelity > fidelity + 1e-12)
                if accept:
                    best = candidate
                    fidelity, duration = candidate_fidelity, candidate_duration
        if best == previous:
            break
    return replace(entry, choices=best, fidelity=fidelity, ns=duration)
