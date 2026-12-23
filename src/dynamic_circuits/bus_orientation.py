"""Optimize controlled-X directions across a whole routed graph-state circuit."""
from math import log1p

from .bus_contact_assignment import Route
from .bus_routing import LINE


def transitions(op, cal, reverse_links, physical):
    kind, a, b = op
    if kind == 'link':
        # The shared link implementation fixes the direction of the remote CX.
        mask = 1 << (a if (a, b) in reverse_links else b)
        yield op, mask, mask, 0., 0
        return
    if kind not in ('cz', 'swap', 'fused') or abs(a-b) != 1:
        raise ValueError('expected a routed exchange or contact')
    for u, v in ((a,b), (b,a)):
        gate = cal.cx(physical[u], physical[v])
        reverse = cal.cx(physical[v], physical[u])
        pre = post = 0
        if kind == 'cz':
            pre = post = 1 << v
            gates = (gate,)
        elif kind == 'fused':
            pre, post = 1 << u, 1 << v
            gates = (gate, reverse)
        else:
            gates = (gate, reverse, gate)
        loss = sum(-log1p(-g.error) for g in gates)
        duration = sum(g.ns for g in gates)
        yield (kind, u, v), pre, post, loss, duration


def orient(route, cal, reverse_links, physical=LINE, *, minimize_time=False):
    # For the additive gate objective the uncancelled H mask contains all
    # prefix information that a suffix can use. Identities on untouched
    # wires preserve their bits. Equal masks admit exact dominance.
    width = len(physical)
    full = (1 << width) - 1
    h = [cal.site(q).h for q in physical]
    loss = [-log1p(-gate.error) for gate in h]
    duration = [gate.ns for gate in h]
    prices = {0: (0., 0)}

    def price(mask):
        if mask not in prices:
            bit = mask & -mask
            q = bit.bit_length() - 1
            risk, ns = price(mask ^ bit)
            prices[mask] = risk + loss[q], ns + duration[q]
        return prices[mask]

    def key(cost):
        return cost[::-1] if minimize_time else cost

    layer = {full: (0., 0)}
    trace = []
    for operation in route.actions:
        _, a, b = operation
        touched = (1 << a) | (1 << b)
        following, parents = {}, {}
        for action, before, after, risk, ns in transitions(operation, cal, reverse_links, physical):
            for mask, (old, elapsed) in layer.items():
                extra, delay = price((mask & touched) ^ before)
                cost = old + extra + risk, elapsed + delay + ns
                child = (mask & ~touched) | after
                if child not in following or key(cost) < key(following[child]):
                    following[child] = cost
                    parents[child] = mask, action
        layer = following
        trace.append(parents)
    totals = {mask: (risk + price(mask)[0], ns + price(mask)[1]) for mask, (risk, ns) in layer.items()}
    state = min(layer, key=lambda m: key(totals[m]))
    optimum = totals[state]
    actions = []
    for parents in reversed(trace):
        state, action = parents[state]
        actions.append(action)
    return Route(route.initial, tuple(reversed(actions))), optimum
