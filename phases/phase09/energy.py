"""Recalculate electrical energy under different unused processing capacity costs."""
import base64
import csv
import json

import numpy as np

from phases.paths import PHASE09
from phases.phase09.radio import CAP,DBM,electrical


def load(trace,key,dtype):
    return np.frombuffer(base64.b64decode(trace[key]),dtype=dtype)


def breakdown(d,trace):
    n=d['n']
    cells=load(d,'cell','u1').reshape(n,-1)
    r=load(trace,'records','<i2').reshape(n,24,6)
    mask=np.arange(24)<load(trace,'lengths','u1')[:,None]
    serving=np.take_along_axis(cells,r[:,:,0],axis=1)
    count=np.stack([((serving==c)&mask).sum(1) for c in range(3)],1)
    act=load(trace,'actions','u1').reshape(n,3)
    if (count>CAP[act]).any():
        raise ValueError('Site exceeded its stream budget')
    active=count>0
    spare=(CAP[act]-count)*active
    radio=10**((DBM[act]-30)/10)*active
    base=electrical(act,count)
    np.testing.assert_allclose((base+.65*spare).sum(1),load(trace,'power','<f4'),rtol=1e-6)
    return dict(mode=trace['mode'],tx_j=radio.sum()*.001,
                site_and_chains_j=np.where(active,7+64*.14,3).sum()*.001,
                pa_j=radio.sum()*.001/.32,stream_processing_j=count.sum()*.0018,
                spare_capacity_j=spare.sum()*.00065,
                total_j=(base+.65*spare).sum()*.001,
                no_spare_cost_j=base.sum()*.001)


if __name__=='__main__':
    with open(PHASE09 / 'data/phase9_data.json',encoding='ascii') as f:
        data=json.load(f)
    rows=[breakdown(data,t) for t in data['modes']]
    with open(PHASE09 / 'results/phase9_energy.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
