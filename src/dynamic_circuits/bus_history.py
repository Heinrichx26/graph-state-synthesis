"""Read the 2024 backend configurations and properties from the public IBM wheel."""
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import Calibration, DATA, DEVICES, load


VERSION = '0.34.0'
DIRECTORY = DATA / ('runtime-' + VERSION)


def acquire():
    manifest = DIRECTORY / 'origin.json'
    if manifest.exists() and all((DIRECTORY / name / f'defs_{name.lower()}.json').exists() for name in DEVICES[:5]):
        return
    response = requests.get(f'https://pypi.org/pypi/qiskit-ibm-runtime/{VERSION}/json', timeout=30)
    response.raise_for_status()
    entry = next(r for r in response.json()['urls'] if r['filename'].endswith('any.whl'))
    wheel = requests.get(entry['url'], timeout=40)
    wheel.raise_for_status()
    if hashlib.sha256(wheel.content).hexdigest() != entry['digests']['sha256']:
        raise ValueError('download checksum mismatch')
    with ZipFile(io.BytesIO(wheel.content)) as archive:
        for name in DEVICES[:5]:
            directory = DIRECTORY / name
            directory.mkdir(exist_ok=True, parents=True)
            for kind in ['conf', 'props', 'defs']:
                file = f'{kind}_{name.lower()}.json'
                key = 'qiskit_ibm_runtime/fake_provider/backends/' + name.lower() + '/' + file
                (directory / file).write_bytes(archive.read(key))
    manifest.write_text(json.dumps(dict(url=entry['url'], sha256=entry['digests']['sha256']), indent=2),
                        encoding='utf8')


def historic(label):
    acquire()
    devices = {}
    for i, actual in enumerate(load(label)):
        if actual.device not in DEVICES[:5]:
            continue
        if actual.device not in devices:
            old = Calibration(actual.device, snapshot=DIRECTORY / actual.device)
            if not old.date.startswith('2024-'):
                raise ValueError(old.date)
            devices[actual.device] = old
        cal = devices[actual.device]
        path = actual.physical
        if all(cal.graph.has_edge(a, b) for a, b in zip(path, path[1:])):
            yield i, actual, cal.bus(path), cal.date
        else:
            yield i, actual, None, cal.date


if __name__ == '__main__':
    for i, bus, old, date in historic('smoke'):
        print(i, bus.device, date, old.forward[0] if old else 'no path')
