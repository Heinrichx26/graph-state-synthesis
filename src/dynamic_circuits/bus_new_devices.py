"""Test unchanged search and spatial ablations on 2026 snapshots from IBM Runtime."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import requests
from qiskit_ibm_runtime.fake_provider.fake_backend import FakeBackendV2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import DATA, OUT, Calibration, from_record
from dynamic_circuits.bus_information import process as information
from dynamic_circuits.bus_profiles import optimize
from dynamic_circuits.run_bus import write_csv


VERSION = '0.53.0'
DIRECTORY = DATA / ('runtime-'+VERSION)
NAMES = ('Aachen','Berlin','Boston','Brussels','Chicago','Kingston','Miami','Phoenix',
         'Pittsburgh','Strasbourg')


def acquire():
    manifest = DIRECTORY/'origin.json'
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf8'))
        if all((DIRECTORY/name).exists() and hashlib.sha256((DIRECTORY/name).read_bytes()).hexdigest()==digest
               for name, digest in meta['files'].items()):
            return
    info = requests.get(f'https://pypi.org/pypi/qiskit-ibm-runtime/{VERSION}/json', timeout=24)
    info.raise_for_status()
    entry = next(f for f in info.json()['urls'] if f['filename'].endswith('any.whl'))
    wheel = requests.get(entry['url'], timeout=35)
    wheel.raise_for_status()
    digest = hashlib.sha256(wheel.content).hexdigest()
    if digest!=entry['digests']['sha256']:
        raise ValueError('wheel checksum mismatch')
    files = {}
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with ZipFile(io.BytesIO(wheel.content)) as z:
        for name in NAMES:
            slug = name.lower()
            for field in ('conf','props'):
                filename = f'{field}_{slug}.json'
                raw = z.read(f'qiskit_ibm_runtime/fake_provider/backends/{slug}/{filename}')
                files[filename] = hashlib.sha256(raw).hexdigest()
                (DIRECTORY/filename).write_bytes(raw)
    manifest.write_text(json.dumps(dict(url=entry['url'],sha256=digest,files=files),indent=2),encoding='utf8')


def calibration(name, *, require_reset=True):
    slug = name.lower()
    attrs = dict(dirname=str(DIRECTORY), backend_name='fake_'+slug, conf_filename=f'conf_{slug}.json',
                 props_filename=f'props_{slug}.json', defs_filename=None)
    cal = Calibration(name, provider=type('Archive'+name, (FakeBackendV2,), attrs), require_reset=require_reset)
    if not cal.date.startswith('2026-'):
        raise ValueError((name, cal.date, len(cal.graph)))
    cal.metadata['if_else'] = 'if_else' in cal.target.operation_names
    cal.metadata['reset_durations'] = sum(bool(p and p.duration) for p in cal.target['reset'].values())
    return cal


def sample(label):
    acquire()
    path = DATA/('new_'+label+'.json')
    if path.exists():
        return [from_record(r) for r in json.loads(path.read_text(encoding='utf8'))['paths']]
    smoke = label=='smoke'
    count = 1 if smoke else 8
    lengths = [4,16] if smoke else [4,8,12,16,20,24]
    metadata, paths = [], []
    for name in NAMES:
        cal = calibration(name)
        if not cal.metadata['if_else'] or not cal.metadata['reset_durations']:
            metadata.append(dict(**cal.metadata, counts={}))
            print(name, 'missing feedback or reset data', flush=True)
            continue
        if not cal.graph:
            raise ValueError('no usable calibration graph')
        coverage = {}
        for length in lengths:
            selected = list(cal.paths(length, count, 39821+length))
            coverage[length] = len(selected)
            paths.extend(cal.bus(p) for p in selected)
        metadata.append(dict(**cal.metadata,counts=coverage))
        print(name,cal.date,coverage,flush=True)
    path.write_text(json.dumps(dict(wheel=VERSION, calibration=metadata, seed=39821,
                                    paths=[p.as_record() for p in paths]),indent=1), encoding='utf8')
    return paths


def process(job):
    index,bus = job
    curve = optimize(index,bus,None,'current',suffix_pruning=True)
    reference = [r for r in curve if r['policy']=='combined']
    return curve, information((index,bus,reference))


def run(label):
    paths = sample(label)
    workers = min(2 if label=='smoke' else 5, max(1,(os.cpu_count() or 1)//5))
    rows, losses = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(curve,info) in enumerate(pool.map(process,enumerate(paths)),1):
            rows.extend(curve)
            losses.extend(info)
            if i%48==0 or i==len(paths):
                write_csv(OUT/label/'new_profiles.csv', rows)
                write_csv(OUT/label/'new_information.csv', losses)
                print(i,len(rows),len(losses), flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['smoke','full'])
    run(parser.parse_args().label)
