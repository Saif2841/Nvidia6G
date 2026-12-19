"""Closed-loop PPO scheduling, MAPPO power and coordinated rank-one MIMO."""
import argparse
import base64
import csv
import json

import numpy as np
import torch

from phases.paths import PHASE04, PHASE05, PHASE06
from phases.phase03.junction_live import binary, policy_tables
from phases.phase03.junction_render import project
from phases.phase04.radio import NOISE, SITES, dbm, equivalent
from phases.phase05.simulation import bins
from phases.phase05.mappo import CHECKPOINT, DBM, INPUT, messages, mlp
from phases.phase06.radio import AZ, BOOK, CHANNEL, SHAPE, TX, steering

MODES = ('joint', 'local', 'single')
SITES_IDX = np.arange(3)
DATA = PHASE06 / 'data/phase6_data.json'
# One active isotropic port, same total data power and two RX ports.
SINGLE = np.eye(TX, dtype=np.complex64)[0]


def combine(desired):
    """Unit-norm maximal-ratio weights per frequency, including a no-path fallback."""
    norm = np.sqrt(np.sum(np.abs(desired)**2, axis=-1, keepdims=True))
    out = np.zeros_like(desired)
    out[...,0] = 1
    return np.divide(desired,norm,out=out,where=norm>0)


def utility(rate):
    # Diminishing returns, with no benefit above the single-layer MCS range.
    return np.log(.15 + np.minimum(rate,5.5))


def scores(g):
    """Score all joint beams. g[receiver, site, band, rx port, beam] in sqrt(W)."""
    # Each receiver's combiner depends only on its own site's candidate.
    n = g.shape[-1]
    total = np.zeros((n,n,n),dtype=np.float64)
    for i in range(3):
        own = g[i,i].transpose(2,0,1)
        w = combine(own).conj()
        wanted = np.sum(np.abs(own)**2,axis=-1)
        j,k = (i+1)%3,(i+2)%3
        def leakage(site):
            return np.abs(np.einsum('afr,frb->abf',w,g[i,site]))**2
        denom = NOISE + leakage(j)[:,:,None,:] + leakage(k)[:,None,:,:]
        rate = np.log2(1+wanted[:,None,None,:]/denom).mean(-1)
        # Local axis order is [i,j,k]. Put each term in global [A,B,C] order.
        total += utility(rate).transpose(np.argsort([i,j,k]))
    return total


def choose(h, watts, mode):
    """Inputs are the three selected receivers' current channels and data powers."""
    if mode == 'single':
        return np.full(3,-1), np.tile(SINGLE,(3,1)), 0., 0
    g = np.einsum('ucfra,ba->ucfrb',h,BOOK)*np.sqrt(watts)[None,:,None,None,None]
    local = (np.abs(g[SITES_IDX,SITES_IDX])**2).sum((1,2)).argmax(-1)
    if mode == 'local':
        return local,BOOK[local],0.,0
    if mode != 'joint':
        raise ValueError(mode)
    score = scores(g)
    joint = np.array(np.unravel_index(score.argmax(),score.shape))
    return joint,BOOK[joint],score[tuple(joint)]-score[tuple(local)],np.count_nonzero(joint!=local)


def receive(h, cells, weights, watts):
    """Recompute all useful and interfering links with the chosen precoders."""
    field = np.einsum('ucfra,ca->ucfr',h,weights)*np.sqrt(watts)[None,:,None,None]
    u = np.arange(len(cells))
    w = combine(field[u,cells])
    power = np.abs(np.einsum('ufr,ucfr->ucf',w.conj(),field))**2
    inter = power[u,(cells+1)%3]+power[u,(cells+2)%3]
    return equivalent(power[u,cells],inter),power.mean(-1)


def unpack(data,key,dtype='f'):
    return np.frombuffer(base64.b64decode(data[key]),dtype=dtype)


@torch.inference_mode()
def evaluate(mode,channels,cells,pilot,power,draw,model,actor,tables,re):
    n,users = cells.shape
    mcs,error,payload = tables
    avg = np.ones(users)
    age,fb,delivered = np.zeros((3,users))
    margin = np.zeros(users,np.float32)
    # The UI reads sample-level measurements and exact logged decisions.
    signal = np.empty((n,users),dtype='f')
    rx = np.empty((n,users,3),dtype='f')
    records = np.empty((n,3,5),dtype=np.uint8)
    scheduled = np.empty((n,3))
    failures = changes = 0
    improvement = joules = 0.
    with open(PHASE06 / f'results/phase6_{mode}.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['slot','cell','user','tx_dbm','azimuth_deg','sinr_db','mcs','ack','bits'])
        for t,serving in enumerate(cells):
            load = np.bincount(serving,minlength=3)
            obs = np.column_stack((pilot[t].astype(float)/15,np.log(avg+.001),fb,age/load[serving]))
            logits = model.score(model.encoder(torch.from_numpy(obs))).flatten().numpy()
            a = np.where(serving[None,:]==SITES_IDX[:,None],logits,-np.inf).argmax(axis=1)
            inputs = [torch.from_numpy(x.astype(float)[None]) for x in
                      (pilot[t,a],avg[a],margin[a],power[t,a])]
            act = actor(messages(*inputs)).argmax(-1).numpy()[0]
            tx = np.take(DBM,act)
            watts = 10**((tx-30)/10)
            joules += .001*watts.sum()
            h = channels[t]
            beam,precoder,gain,changed = choose(h[a],watts,mode)
            changes += changed
            improvement += gain
            signal[t],rx[t] = receive(h,serving,precoder,watts)
            db = signal[t,a].astype(float)
            scheduled[t] = db
            idx = mcs[bins(db-margin[a])]
            prob = error[bins(db),idx]
            if not np.isfinite(prob).all():
                raise ArithmeticError('Invalid MCS row')
            ack = (draw[t,a]>=prob).astype(int)
            bits = ack*payload[idx]
            failures += 3-ack.sum()
            margin[a] = np.clip(margin[a]+np.where(ack,-.05,.45),-8,8)
            avg *= .95
            avg[a] += .05*bits/re
            delivered[a] += bits
            fb[a] = ack*2-1
            age += 1
            age[a] = 0
            records[t] = np.column_stack((a,tx,beam+1,idx,ack))
            for c in SITES_IDX:
                writer.writerow((t,c+1,a[c]+1,int(tx[c]),AZ[beam[c]] if beam[c]>=0 else '',
                                 round(db[c],5),idx[c],ack[c],bits[c]))
            if t%5000==0:
                print(mode,t,n,flush=True)
    rate = delivered/(1000*n)
    inter = np.where(cells[...,None]!=SITES_IDX,rx,0.).sum(-1)
    stats = dict(policy=mode,mbps=rate.sum(),tbler=failures/(n*3),scheduled_sinr_db=scheduled.mean(),
                 interference_dbm=dbm(inter.mean()),rf_energy_j=joules,p05_mbps=np.percentile(rate,5),
                 jain=rate.sum()**2/(users*(rate@rate)),different_from_local=changes,
                 mean_utility_lift=improvement/n)
    print(stats,flush=True)
    # Quantize only display measurements, after generating all feedback.
    def pack(x):
        return binary(np.rint(100*x).astype('<i2'))
    return stats, dict(record=binary(records),signal=pack(signal),rx=pack(dbm(rx)))


def run():
    model,_,*tables = policy_tables()
    actor = mlp(INPUT,len(DBM))
    saved = torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    assert tuple(saved['dbm'])==DBM
    actor.load_state_dict(saved['actor'])
    actor.double().eval()
    model.double().eval()
    tables = [x.numpy() for x in tables]
    channels = np.load(CHANNEL,mmap_mode='r')
    assert channels.shape==SHAPE
    # Same omnidirectional pilot, initial associations and random draws as phase 5.
    d = json.loads((PHASE05 / 'data/phase5_data.json').read_text(encoding='ascii'))
    n = d['n']
    cells = unpack(d,'cell','u1').reshape(n,-1).astype(int)
    pilot = unpack(d,'reuse').reshape(n,-1)
    power = unpack(d,'power').reshape(n,-1,3)
    draw = unpack(d,'draw').reshape(n,-1)
    assert n==len(channels) and all((cells==i).any(1).all() for i in range(3))
    out = {key:d[key] for key in ('n','start','end','cell','tx','noise','block')}
    out.update(modes=[],payload=tables[-1].tolist(),az=AZ.tolist())
    # Project equal-length horizontal directions using the same camera as the city.
    angle = np.deg2rad(np.arange(0,360,3))
    sample = np.stack([np.cos(angle),np.sin(angle),np.zeros_like(angle)],axis=1)
    out['vectors'] = [(np.array(project(SITES[0]+30*v))-project(SITES[0])).tolist() for v in sample]
    out['pattern'] = (np.abs(steering(np.rad2deg(angle))@BOOK.T)**2/TX).T.round(5).tolist()
    results = []
    for mode in MODES:
        metrics,data = evaluate(mode,channels,cells,pilot,power,draw,model,actor,tables,d['re'])
        results.append(metrics)
        out['modes'].append(data)
    with open(PHASE06 / 'results/phase6_metrics.csv','w',newline='') as f:
        log = csv.DictWriter(f,fieldnames=list(results[0]))
        log.writeheader()
        log.writerows(results)
    DATA.write_text(json.dumps(out,separators=(',',':'),allow_nan=False),encoding='ascii')


def bundle():
    html = (PHASE06 / 'web/phase6_template.html').read_text(encoding='utf-8-sig')
    js = (PHASE06 / 'web/phase6_engine.js').read_text(encoding='utf-8-sig')
    html = html.replace('__ENGINE__',js).replace('__DATA__',DATA.read_text(encoding='ascii'))
    html = html.replace('__CITY__',base64.b64encode((PHASE04 / 'web/phase4_city.png').read_bytes()).decode())
    (PHASE06 / 'demo/phase6.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',action='store_true')
    if parser.parse_args().bundle:
        bundle()
    else:
        run()
