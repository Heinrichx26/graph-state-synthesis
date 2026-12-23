"""Recompute the published selectors from Vishwakarma's archived IBM counts.

Zenodo 21853607 (CC BY 4.0), associated paper doi:10.1088/2058-9565/aeb8eb.
The two experimental arms are the original authors' selectors.
"""
import argparse
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dynamic_circuits.bus_calibration import DATA, OUT
from dynamic_circuits.run_bus import write_csv


DEVICES = ('ibm_fez','ibm_marrakesh','ibm_kingston')
HASH = '5ac36f34bc8ecb81ceca4169531838a2f29c3661c13f6b85cda9bcb4f9f36c89'
KEY = ['backend','instance_id','depth']


class Inputs:
    def __init__(self):
        source = DATA/'zenodo-21853607.zip'
        if hashlib.sha256(source.read_bytes()).hexdigest()!=HASH:
            raise ValueError('changed input release')
        with ZipFile(source) as archive:
            prefix = archive.namelist()[0].split('/')[0]+'/'
            self.files = {k[len(prefix):]:archive.read(k) for k in archive.namelist()
                          if k.startswith(prefix) and k[len(prefix):].startswith(('derived_inputs/ibm_',
                              'raw_counts/core__','raw_counts/temporal__','published_data/'))}

    def instance(self,name):
        return json.loads(self.files['derived_inputs/ibm_instances/'+name+'.json'])

    def angles(self,name,depth):
        return json.loads(self.files[f'derived_inputs/ibm_angles/{name}__p{depth}.json'])

    def csv(self,name):
        return csv.DictReader(StringIO(self.files[name+'.csv'].decode('utf8')))


def cut_scale(case):
    # For signed weights use the attainable span. The shift by the
    # minimum is common to all circuits and is applied when reporting.
    return case['optimum']-case.get('minimum',0.)


def ratios(case,layout=None):
    n = case['n']
    wires = range(n) if layout is None else layout
    states = np.arange(1<<n)
    cut = sum(w*(((states>>wires[u])^(states>>wires[v]))&1) for u,v,w in case['edges'])
    if cut.max()!=case['optimum']:
        raise ValueError('unexpected optimum')
    if layout is None and np.flatnonzero(cut==cut.max()).tolist()!=sorted(case['optimum_states']):
        raise ValueError('unexpected optimal assignments')
    return cut/cut_scale(case)


def reconstruct(inputs,device,label):
    sizes = (6,) if label=='smoke' else (6,8,10)
    files = [('core',f'core__{device}__n{n}') for n in sizes]+[('repeat','temporal__'+device)]
    values = {}
    for phase,file in files:
        for row in inputs.csv('raw_counts/'+file+'__counts'):
            counts = json.loads(row['counts_json'])
            if row['backend']!=device or sum(counts.values())!=int(row['shots']) or int(row['shots'])!=4096:
                raise ValueError('changed shot count or device')
            for alias in json.loads(row['aliases_json']):
                name,depth = alias['instance_id'],alias['depth']
                case = inputs.instance(name)
                if case['n'] not in sizes:
                    continue
                scores = ratios(case)
                mean = sum(v*scores[int(k,2)] for k,v in counts.items())/int(row['shots'])
                key = (device,name,depth)
                field = {'topology_only':'topology','calibration_scored':'calibration'}[alias['selector']]
                record = values.setdefault(key,dict(zip(KEY,key,strict=True)))
                if phase+'_'+field in record:
                    raise ValueError('duplicate selector')
                if phase=='core':
                    record[field+'_hash'] = row['isa_circuit_hash']
                elif row['isa_circuit_hash']!=record[field+'_hash']:
                    raise ValueError('repeat circuit mismatch')
                record[phase+'_'+field] = mean
    return list(values.values())


def audit(inputs,label):
    devices = DEVICES[:1] if label=='smoke' else DEVICES
    rows = [r for device in devices for r in reconstruct(inputs,device,label)]
    table = pd.DataFrame(rows).set_index(KEY).sort_index()
    published = pd.DataFrame(inputs.csv('published_data/core_hardware_and_execution_associated_emulation'))
    repeats = pd.DataFrame(inputs.csv('published_data/temporal_exact_circuit_repeat'))
    for df in (published,repeats):
        df['depth'] = df.depth.astype(int)
        df.set_index(KEY,inplace=True,verify_integrity=True)
    repeated = table.dropna()
    if (len(table),len(repeated))!=((6,2) if label=='smoke' else (54,18)):
        raise ValueError('missing published comparison')
    errors = []
    for field in ('topology','calibration'):
        errors.extend(abs(table['core_'+field]-published.loc[table.index,'hardware_'+field].astype(float)))
        errors.extend(abs(repeated['repeat_'+field]-repeats.loc[repeated.index,'repeat_'+field+'_quality'].astype(float)))
    table['delta'] = table.core_calibration-table.core_topology
    table['repeat_delta'] = table.repeat_calibration-table.repeat_topology
    errors.extend(abs(table.delta-published.loc[table.index,'hardware_delta'].astype(float)))
    errors.extend(abs(table.loc[repeated.index,'repeat_delta']-repeats.loc[repeated.index,'repeat_effect'].astype(float)))
    if not np.isfinite(errors).all() or max(errors)>1e-12:
        raise ValueError('count reconstruction mismatch')
    for field in ('delta_two_qubit_count','delta_duration_s','aer_execution_associated_delta'):
        table[field] = published.loc[table.index,field].astype(float)
    table['resolved'] = published.loc[table.index,'hardware_effect_resolved'].eq('True')
    return table.reset_index(),max(errors)


def summary(table):
    fewer_worse = table.delta_two_qubit_count*table.delta>0
    opposite = table.delta*table.aer_execution_associated_delta<0
    flip = table.delta*table.repeat_delta<0
    return dict(source='A. Vishwakarma, Zenodo 21853607 (CC BY 4.0)',sha256=HASH,comparisons=len(table),
                repeats=int(table.repeat_delta.notna().sum()),different_counts=int(table.delta_two_qubit_count.ne(0).sum()),
                fewer_but_worse=int(fewer_worse.sum()),fewer_but_resolved_worse=int((fewer_worse&table.resolved).sum()),
                opposite_sign=int(opposite.sum()),resolved=int(table.resolved.sum()),
                resolved_opposite=int((opposite&table.resolved).sum()),repeat_sign_change=int(flip.sum()))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('label',choices=['smoke','full'])
    tag = cli.parse_args().label
    data,max_error = audit(Inputs(),tag)
    print(summary(data),max_error)
    write_csv(OUT/tag/'public_counts.csv',data.to_dict('records'))
