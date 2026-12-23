"""Directed CX macros and historical calibrations for simple physical paths."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import random

import networkx as nx
import qiskit
from qiskit import QuantumCircuit, transpile
import qiskit_ibm_runtime
from qiskit_ibm_runtime import fake_provider

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'dynamic_circuits' / 'bus'
OUT = ROOT / 'results' / 'dynamic_circuits' / 'bus'
DEVICES = ('Sherbrooke', 'Brisbane', 'Kyiv', 'Quebec', 'Torino', 'Fez', 'Marrakesh')


@dataclass(frozen=True)
class Gate:
    ns: int
    error: float


@dataclass(frozen=True)
class Site:
    h: Gate
    x: Gate
    measure: Gate
    reset_ns: int | None
    t1_ns: int
    t2_ns: int


@dataclass(frozen=True)
class Bus:
    device: str
    physical: tuple[int, ...]
    sites: tuple[Site, ...]
    forward: tuple[Gate, ...]
    backward: tuple[Gate, ...]

    @property
    def length(self):
        return len(self.forward)

    def cx(self, a, b):
        if abs(a - b) != 1:
            raise ValueError('nonadjacent wires')
        return self.forward[a] if b > a else self.backward[b]

    def as_record(self):
        return asdict(self)


def from_record(r):
    sites = tuple(Site(**{k: Gate(**v) if isinstance(v, dict) else v for k, v in s.items()})
                  for s in r['sites'])
    return Bus(r['device'], tuple(r['physical']), sites,
               tuple(Gate(**g) for g in r['forward']), tuple(Gate(**g) for g in r['backward']))


class Calibration:
    def __init__(self, name, *, snapshot=None, provider=None, require_reset=True):
        self.name = name
        self.require_reset = require_reset
        if provider is None:
            provider = getattr(fake_provider, 'Fake' + name)
        if snapshot is not None:
            provider = type('Snapshot' + name, (provider,), {'dirname': str(snapshot)})
        backend = provider()
        self.target = backend.target
        self.rep_delay_s = getattr(backend.configuration(), 'default_rep_delay', None)
        self.date = backend.properties().last_update_date.isoformat()
        self.graph = nx.Graph()
        native = next(op for op in ('ecr', 'cx', 'cz') if op in self.target.operation_names)
        self.native = native
        for a, b in sorted(self.target[native]):
            prop = self.target[native][(a, b)]
            if prop and prop.duration and prop.error is not None and 0 <= prop.error < 1:
                self.graph.add_edge(a, b)
        for q in list(self.graph):
            try:
                self.site(q)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.graph.remove_node(q)
        self.metadata = dict(backend=backend.name, timestamp=self.date, native=native,
                             qiskit=qiskit.__version__, runtime=qiskit_ibm_runtime.__version__,
                             usable_sites=len(self.graph), total_sites=backend.num_qubits)

    @lru_cache(maxsize=512)
    def site(self, q):
        def gate(name):
            p = self.target[name][(q,)]
            if not p.duration or not 0 <= p.error < 1:
                raise ValueError(name)
            return Gate(round(1e9 * p.duration), p.error)

        prop = self.target.qubit_properties[q]
        if min(prop.t1, prop.t2) <= 0:
            raise ValueError('invalid coherence')
        reset = self.target['reset'].get((q,)) if 'reset' in self.target.operation_names else None
        reset_ns = round(1e9 * reset.duration) if reset and reset.duration is not None else None
        if self.require_reset and reset_ns is None:
            raise ValueError('missing reset duration')
        return Site(gate('sx'), gate('x'), gate('measure'), reset_ns,
                    round(1e9 * prop.t1), round(1e9 * prop.t2))

    @lru_cache(maxsize=1024)
    def cx(self, a, b):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        native = transpile(qc, target=self.target, initial_layout=[a, b],
                           optimization_level=1, seed_transpiler=45)
        errors = []
        for op in native.data:
            ids = tuple(native.find_bit(q).index for q in op.qubits)
            if not set(ids) <= {a, b}:
                raise ValueError('layout changed')
            errors.append(self.target[op.operation.name][ids].error)
        if native.count_ops().get(self.native, 0) != 1:
            raise ValueError('unexpected entangling decomposition')
        return Gate(round(1e9 * native.estimate_duration(self.target, 's')),
                    1 - math.prod(1 - e for e in errors))

    def bus(self, physical):
        edges = list(zip(physical, physical[1:]))
        if len(set(physical)) != len(physical) or not all(self.graph.has_edge(*e) for e in edges):
            raise ValueError('expected a simple physical path')
        return Bus(self.name, tuple(physical), tuple(self.site(i) for i in physical),
                   tuple(self.cx(a, b) for a, b in edges), tuple(self.cx(b, a) for a, b in edges))

    def paths(self, length, count, seed):
        # Sample endpoint pairs without using their error or timing data.
        paths = [tuple(path) for a, row in nx.all_pairs_shortest_path(self.graph, cutoff=length)
                 for b, path in row.items() if len(path) == length + 1 and a < b]
        rng = random.Random(seed)
        rng.shuffle(paths)
        for path in paths[:count]:
            yield path if rng.randrange(2) else tuple(reversed(path))


def sample(devices, lengths, count, seed, label):
    records, metadata = [], []
    for name in devices:
        cal = Calibration(name)
        metadata.append(cal.metadata)
        for length in lengths:
            for path in cal.paths(length, count, seed + length):
                bus = cal.bus(path)
                records.append(bus.as_record())
    if not records:
        raise ValueError('no physical paths')
    DATA.mkdir(exist_ok=True, parents=True)
    path = DATA / (label + '.json')
    path.write_text(json.dumps(dict(seed=seed, lengths=lengths, requested=count,
                                    calibration=metadata, paths=records), indent=1), encoding='utf8')
    return [from_record(r) for r in records]


def load(label):
    return [from_record(r) for r in json.loads((DATA / (label + '.json')).read_text(encoding='utf8'))['paths']]
