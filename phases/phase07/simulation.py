"""Phase 7: simultaneous spatial streams with an identical per-site RF budget."""
import argparse
import base64
import csv
import json

import numpy as np

from phases.paths import PHASE04, PHASE05, PHASE06, PHASE07
from phases.phase03.junction_live import binary
from phases.phase03.junction_render import project
from phases.phase04.radio import SITES, NOISE, dbm, equivalent
from phases.phase06.radio import CHANNEL, SHAPE, TX, steering

DATA = PHASE07 / 'data/phase7_data.json'
MODES = ('mu', 'mrt', 'su')
ANGLES = np.arange(0,360,10)
CUT = steering(ANGLES).T
BS = np.arange(3)


def normalize(x):
    """Unit vectors on the last axis. Keep a valid port for a missing channel."""
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    result = np.zeros_like(x)
    result[...,0] = 1
    return np.divide(x,norm,out=result,where=norm>0)


def receivers(own):
    """Dominant left singular vector of each two-port serving channel."""
    # Closed form for a 2x2 Hermitian matrix, including diagonal matrices.
    q = own @ own.conj().swapaxes(-1,-2)
    diff = (q[...,0,0]-q[...,1,1]).real
    b = q[...,0,1]
    mag = np.hypot(diff,2*np.abs(b))
    x = np.where(diff>=0,mag+diff,2*b)
    y = np.where(diff>=0,2*b.conj(),mag-diff)
    return normalize(np.stack([x,y],axis=-1))


def schedule(logits,cells,own,layers):
    """Preserve PPO's first choice. Discount candidates parallel to that user."""
    scores = np.where(cells[None,:]==BS[:,None],logits,-np.inf)
    first = scores.argmax(1)
    if layers==1:
        return first[:,None]
    if layers!=2 or np.bincount(cells,minlength=3).min()<2:
        raise ValueError('Need two distinct users per site')
    unit = normalize(own)
    alignment = np.abs(np.sum(unit*unit[first[cells]].conj(),axis=-1))**2
    separation = np.clip(1-alignment.mean(-1),0,1)
    scores[BS,first] = -np.inf
    # Use ranks to avoid coupling the correlation penalty to the logit scale.
    ranks = np.argsort(np.argsort(-scores,axis=1,kind='stable'),axis=1)
    priority = np.where(np.isfinite(scores),separation[None,:]-.12*ranks,-np.inf)
    return np.column_stack((first,priority.argmax(1)))


def precoders(h,watts,mode):
    """h[site, frequency, scheduled receiver, TX antenna], site-major streams."""
    sites,bands,k,ports = h.shape
    layers = k//sites
    if k!=sites*layers or not 1<=layers<=ports or mode not in MODES:
        raise ValueError('Invalid stream layout')
    targets = np.eye(k).reshape(sites,layers,k).transpose(0,2,1)[:,None]
    adj = h.conj().swapaxes(-1,-2)
    if mode=='mrt':
        w = adj @ targets
    else:
        # Local data only. Other sites' scheduled receivers are leakage constraints.
        alpha = NOISE*layers/watts
        gram = h @ adj + alpha[:,None,None,None]*np.eye(k)
        w = adj @ np.linalg.solve(gram,targets)
    unit = normalize(w.swapaxes(-1,-2))
    return unit*np.sqrt(watts[:,None,None,None]/layers)


def powers(h,w):
    """Power per scheduled receiver and frequency. Independent streams add in watts."""
    sites,bands,k,_ = h.shape
    owner = np.repeat(np.arange(sites),w.shape[2])
    field = h @ w.swapaxes(-1,-2)
    p = np.abs(field.transpose(2,1,0,3).reshape(k,bands,k))**2
    same = owner[:,None]==owner[None,:]
    desired = p.diagonal(axis1=0,axis2=2).T
    intra = np.einsum('ufk,uk->uf',p,same & ~np.eye(k,dtype=bool))
    inter = np.einsum('ufk,uk->uf',p,~same)
    return desired,intra,inter


def radio_step(channel,cells,logits,watts,mode):
    direct = channel[np.arange(len(cells)),cells].astype(np.complex128)
    rx = receivers(direct)
    own = np.einsum('ufr,ufra->ufa',rx.conj(),direct)
    selected = schedule(logits,cells,own,1 if mode=='su' else 2).ravel()
    h = np.einsum('ufr,usfra->sfua',rx[selected].conj(),channel[selected])
    weights = precoders(h,watts,mode)
    desired,intra,inter = powers(h,weights)
    sinr = equivalent(desired,intra+inter)
    # Actual digital precoders, averaged in linear power over the twelve bands.
    pattern = np.mean(np.abs(weights @ CUT)**2,axis=1)
    pattern /= np.maximum(pattern.max(-1,keepdims=True),1e-30)
    return selected,sinr,np.stack([desired,intra,inter]).mean(-1).T,pattern


def evaluate(mode,channels,cells,pilot,draw,budget,model,tables,re):
    import torch
    from phases.phase05.simulation import bins
    mcs,error,payload = tables
    n,users = cells.shape
    layers = 1 if mode=='su' else 2
    k = 3*layers
    avg = np.ones(users)
    age,fb,delivered = np.zeros((3,users))
    margin = np.zeros(users,np.float32)
    records = np.empty((n,k,3),np.uint8)
    levels = np.empty((n,k,4))
    patterns = np.empty((n,3,layers,len(ANGLES)),np.uint8)
    slot_bits = np.empty((n,k),int)
    watts = 10**((budget.astype(float)-30)/10)
    with open(PHASE07 / f'results/phase7_{mode}.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['slot','cell','stream','user','site_dbm','stream_mw','sinr_db',
                         'desired_dbm','intra_dbm','inter_dbm','mcs','ack','bits'])
        for t,serving in enumerate(cells):
            load = np.bincount(serving,minlength=3)
            obs = np.column_stack((pilot[t].astype(float)/15,np.log(avg+.001),fb,age/load[serving]))
            logits = model.score(model.encoder(torch.from_numpy(obs))).flatten().numpy()
            a,db,rx,pattern = radio_step(channels[t],serving,logits,watts[t],mode)
            idx = mcs[bins(db-margin[a])]
            prob = error[bins(db),idx]
            if not np.isfinite(prob).all() or not np.isfinite(db).all():
                raise ArithmeticError(f'Invalid link at {t}')
            ack = (draw[t,a]>=prob).astype(int)
            bits = ack*payload[idx]
            margin[a] = np.clip(margin[a]+np.where(ack,-.05,.45),-8,8)
            avg *= .95
            avg[a] += .05*bits/re
            delivered[a] += bits
            fb[a] = ack*2-1
            age += 1
            age[a] = 0
            levels[t] = np.column_stack((db,dbm(rx)))
            records[t] = np.column_stack((a,idx,ack))
            patterns[t] = np.rint(pattern*255)
            slot_bits[t] = bits
            for j,u in enumerate(a):
                site,stream = divmod(j,layers)
                writer.writerow((t,site+1,stream+1,u+1,budget[t,site],
                                 round(watts[t,site]*1000/layers,7),
                                 *np.round(levels[t,j],5),idx[j],ack[j],bits[j]))
            if t%5000==0:
                print(mode,t,n,flush=True)
    rate = delivered/(1000*n)
    stats = dict(mode=mode,users_per_cell=layers,transmissions=k*n,
                 mbps=rate.sum(),tbler=1-records[:,:,2].mean(),
                 mean_sinr_db=levels[:,:,0].mean(),rf_energy_j=watts.sum()*.001,
                 p05_mbps=np.percentile(rate,5),jain=rate.sum()**2/(users*(rate@rate)),
                 all_streams_ok=slot_bits.astype(bool).all(axis=1).mean(),
                 mean_users_delivered=(slot_bits>0).sum(axis=1).mean())
    print(stats,flush=True)
    return stats,dict(name=mode,layers=layers,records=binary(records),
                      levels=binary(np.rint(levels*100).astype('<i2')),patterns=binary(patterns))


def run():
    import torch
    from phases.phase03.junction_live import policy_tables
    from phases.phase06.simulation import unpack
    model,_,*tables = policy_tables()
    model.double().eval()
    tables = [x.numpy() for x in tables]
    channels = np.load(CHANNEL,mmap_mode='r')
    if channels.shape!=SHAPE:
        raise ValueError('Regenerate phase 6 MIMO channels')
    d = json.loads((PHASE05 / 'data/phase5_data.json').read_text(encoding='ascii'))
    n = d['n']
    cells = unpack(d,'cell','u1').reshape(n,-1).astype(int)
    pilot = unpack(d,'reuse').reshape(n,-1)
    draw = unpack(d,'draw').reshape(n,-1)
    # Freeze MAPPO's site budgets across modes, including every slot transition.
    tx = np.loadtxt(PHASE06 / 'results/phase6_joint.csv',delimiter=',',skiprows=1,usecols=(0,1,3))
    np.testing.assert_array_equal(tx[:,0],np.repeat(np.arange(n),3))
    np.testing.assert_array_equal(tx[:,1],np.tile(BS+1,n))
    assert np.isin(tx[:,2],[0,5,10]).all() and n==len(channels)
    budget = tx[:,2].astype('u1').reshape(n,3)
    out = {key:d[key] for key in ('n','start','end','cell','tx','noise')}
    out.update(modes=[],payload=tables[-1].tolist(),budget=binary(budget))
    vectors = np.stack([np.cos(np.deg2rad(ANGLES)),np.sin(np.deg2rad(ANGLES)),
                        np.zeros_like(ANGLES)],axis=1)
    out['vectors'] = [(np.array(project(SITES[0]+30*v))-project(SITES[0])).tolist() for v in vectors]
    results = []
    with torch.inference_mode():
        for mode in MODES:
            metrics,trace = evaluate(mode,channels,cells,pilot,draw,budget,model,tables,d['re'])
            results.append(metrics)
            out['modes'].append(trace)
    with open(PHASE07 / 'results/phase7_metrics.csv','w',newline='') as f:
        log = csv.DictWriter(f,fieldnames=list(results[0]))
        log.writeheader()
        log.writerows(results)
    DATA.write_text(json.dumps(out,separators=(',',':'),allow_nan=False),encoding='ascii')


def bundle():
    html = (PHASE07 / 'web/phase7_template.html').read_text(encoding='utf-8-sig')
    js = (PHASE07 / 'web/phase7_engine.js').read_text(encoding='utf-8-sig')
    html = html.replace('__ENGINE__',js).replace('__DATA__',DATA.read_text(encoding='ascii'))
    html = html.replace('__CITY__',base64.b64encode((PHASE04 / 'web/phase4_city.png').read_bytes()).decode())
    (PHASE07 / 'demo/phase7.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',action='store_true')
    if parser.parse_args().bundle:
        bundle()
    else:
        run()
