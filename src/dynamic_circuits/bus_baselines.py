"""Clean-ancilla implementations for the same fixed-endpoint CNOT channel."""
from .bus_schedule import Builder, lower


def bell_chain(lib, feedback):
    # IBM long-range-entanglement tutorial and Bäumer et al., Fig. 1a.
    return lower(lib, tuple(lib.span(i, i + 1, i) for i in range(lib.n)), feedback)


def ladder(lib):
    # Bäumer et al., Appendix B, circuit Ia: forward fan-out, reverse cleanup.
    return lower(lib, (lib.span(0, lib.n, lib.n - 1),), 0)


def move_return(lib, k):
    """Two-CX move onto |0>, meet on edge k, then reverse both moves (Ic)."""
    out = Builder(lib)
    left = [(i, i + 1) for i in range(k)]
    right = [(i, i - 1) for i in range(lib.n, k + 1, -1)]

    def moves(pairs, t):
        for a, b in pairs:
            t = out.cx(a, b, t)
            t = out.cx(b, a, t)
        return t

    mid = out.cx(k, k + 1, max(moves(left, 0), moves(right, 0)))
    end = max(moves([(b, a) for a, b in reversed(side)], mid) for side in (left, right))
    return out.finish(end, end, pivots=(k,))


def baselines(lib, feedback):
    fastest_bridge = min((lib.span(0, lib.n, k) for k in range(lib.n)), key=lambda s: s.duration)
    moves = [move_return(lib, k) for k in range(lib.n)]
    return {'bell': bell_chain(lib, feedback), 'ladder': ladder(lib),
            'move': moves[(lib.n - 1) // 2], 'fast_move': min(moves, key=lambda t: t.ready),
            'fast_bridge': lower(lib, (fastest_bridge,), feedback)}
