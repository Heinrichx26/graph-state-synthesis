"""Screen different stabilizer bases before lowering the Pareto candidates."""

from .state_eliminate import synthesize
from .state_layout import rank


def duration_estimate(plan, bus):
    ready = [0] * len(plan.order)
    for gate, a, b in reversed(plan.ops):
        if gate == "cx":
            end = max(ready[a], ready[b]) + bus.cx(a, b).ns
            ready[a] = ready[b] = end
        elif gate in ("h", "sx"):
            ready[a] += bus.sites[a].h.ns
    return max(ready)


def shuffle_ties(rows, order, rng):
    """Change the layout while preserving the entire per-link rank profile."""
    layout = list(order)
    prefix = [0]
    for v in layout:
        prefix.append(prefix[-1] | (1 << v))
    for pos in rng.permutation(len(order) - 1):
        i = int(pos)
        changed = prefix[i] | (1 << layout[i + 1])
        if rank(rows, changed) == rank(rows, prefix[i + 1]):
            prefix[i + 1] = changed
            layout[i], layout[i + 1] = layout[i + 1], layout[i]
    return tuple(layout)


def finalists(rows, layouts, rng, bus, deadline, *, refine=False):
    """Use the original orders, varying local axes and tie breaking on each."""
    plans = []
    for j in range(10):
        for i, order in enumerate(layouts):
            plan = synthesize(rows, order, rng, random_axes=bool((i + j) % 2), explore=j >= 5)
            time = duration_estimate(plan, bus)
            plans.append((max(0, time - deadline), sum(plan.uses), time, plan))
    if refine:
        # Walk on equal-rank orders. Each round expands the distinct layouts with
        # the shortest predicted time or smallest gate-time product.
        for step in range(10):
            ranked = sorted(plans, key=lambda x: (x[0], x[2] * (x[1] if step % 2 else 1)))
            orders = list(dict.fromkeys(t[3].order for t in ranked))[: len(layouts)]
            for i, order in enumerate(orders):
                order = shuffle_ties(rows, order, rng)
                plan = synthesize(rows, order, rng, random_axes=bool(i % 2), explore=step % 3 == 2)
                time = duration_estimate(plan, bus)
                plans.append((max(0, time - deadline), sum(plan.uses), time, plan))
    # Preserve the extremes as well as solutions between them.
    count = sorted(plans, key=lambda x: x[:3])
    latency = sorted(plans, key=lambda x: (x[0], x[2], x[1]))
    balanced = sorted(plans, key=lambda x: (x[0], x[1] * x[2], x[2]))
    selected = {}
    for group in zip(count, latency, balanced, strict=True):
        for _, _, _, plan in group:
            selected[plan.order, plan.ops] = plan
            if len(selected) == len(layouts):
                return list(selected.values())
    return list(selected.values())
