"""Phase 8: 100 pedestrians, 3 x 64 TX antennas, up to 24 concurrent layers."""
import argparse
import base64
import csv
import json

import numpy as np

from phases.paths import PHASE04, PHASE08
from phases.phase03.junction_live import binary
from phases.phase03.junction_render import project
from phases.phase04.radio import associate, dbm, equivalent, POWER
from phases.phase07.simulation import normalize, receivers, precoders, powers
from phases.phase08.radio import CHANNEL, SHAPE, SITES, SLOTS, HOLD, USERS, ARRAY, TX, BANDS, walk

DATA = PHASE08 / 'data/phase8_data.json'
MODES = ('massive','mrt','pair')
BS = np.arange(3)
ROWS = np.arange(USERS)
AZ = np.deg2rad(np.arange(0,360,10))
DIR = np.stack((np.cos(AZ),np.sin(AZ),np.zeros_like(AZ)),axis=1)
TILT = np.deg2rad(18)
CUT = np.exp(2j*np.pi*ARRAY.T@(DIR*np.cos(TILT)-[0,0,np.sin(TILT)]).T)


def pilots(cache):
    # Noncoherent reference power per port, independent of data beams.
    ref = np.empty((len(cache),USERS,3,len(BANDS)),dtype='f')
    for i in range(0,len(cache),8):
        ref[i:i+8] = (np.abs(cache[i:i+8])**2).mean((-1,-2))*POWER
    link = ref.mean(-1)
    cells = associate(np.repeat(link,HOLD,axis=0)).astype(int)
    loads = np.stack([(cells==i).sum(1) for i in BS],axis=1)
    if loads.min()<8:
        raise ValueError('Not enough distinct users to fill the spatial streams')
    index = np.arange(len(cells))[:,None]//HOLD
    pilot = equivalent(ref[index,ROWS,cells],ref[index,ROWS,(cells+1)%3]+ref[index,ROWS,(cells+2)%3])
    print('Cell loads',loads.min(0),loads.max(0),'handovers',np.count_nonzero(np.diff(cells,axis=0)),flush=True)
    return cells,pilot,link


def snapshot(h,cells):
    direct = h[ROWS,cells].astype('complex128')
    rx = receivers(direct)
    projected = np.einsum('ufr,usfra->sfua',rx.conj(),h)
    unit = normalize(projected[cells,:,ROWS]).astype('complex64')
    # Squared channel alignment averaged over subbands, within each site.
    corr = np.zeros((USERS,USERS))
    for c in BS:
        ids = np.flatnonzero(cells==c)
        u = unit[ids].transpose(1,0,2)
        corr[np.ix_(ids,ids)] = (abs(u@u.conj().swapaxes(1,2))**2).mean(0)
    return np.ascontiguousarray(projected),corr


def group(logits,cells,corr,layers):
    """Pick the PPO leader then greedily trade off rank against stream leakage."""
    mask = cells[None,:]==BS[:,None]
    if layers<1 or np.any(mask.sum(1)<layers):
        raise ValueError('Insufficient users for requested layers')
    score = np.where(mask,logits,-np.inf)
    order = np.argsort(-score,axis=1,kind='stable')
    priority = np.where(mask,-.035*np.argsort(order,axis=1),-np.inf)
    users = np.empty((3,layers),dtype=int)
    for j in range(layers):
        pick = priority.argmax(1)
        users[:,j] = pick
        priority[BS,pick] = -np.inf
        priority -= corr[pick]
    return users


def transmit(projected,users,watts,mode):
    h = projected[:,:,users.ravel(),:]
    w = precoders(h,watts,'mrt' if mode=='mrt' else 'mu')
    useful,intra,inter = powers(h,w)
    # Each element's share of the total radiated power, unrolled ring by ring.
    share = (np.abs(w)**2).sum(2).mean(1)/watts[:,None]
    pattern = (np.abs(w@CUT)**2).mean(1)
    pattern /= np.maximum(pattern.max(-1,keepdims=True),1e-30)
    db = equivalent(useful,intra+inter)
    return db,np.stack([useful,intra,inter]).mean(-1).T,share,pattern


def evaluate(mode,channels,cells,pilot,links,draw,budget,model,actor,tables,re):
    import torch
    from phases.phase05.simulation import bins
    from phases.phase05.mappo import DBM, messages
    n = len(cells)
    l = 2 if mode=='pair' else 8
    k = 3*l
    mcs,error,payload = tables
    avg = np.ones(USERS)
    age,fb,delivered = np.zeros((3,USERS))
    margin = np.zeros(USERS,dtype='f')
    records = np.empty((n,k,3),'u1')
    levels = np.empty((n,k,4))
    panels = np.empty((n,3,TX),'u1')
    shapes = np.empty((n,k,len(AZ)//2),'u1')
    with open(PHASE08 / f'results/phase8_{mode}.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['slot','cell','stream','user','site_dbm','stream_mw','sinr_db',
                         'desired_dbm','intra_dbm','inter_dbm','mcs','ack','bits'])
        for t,serving in enumerate(cells):
            if t%HOLD==0 or not np.array_equal(serving,cells[t-1]):
                h,corr = snapshot(channels[t//HOLD],serving)
                load = np.bincount(serving)
            obs = np.column_stack((pilot[t].astype(float)/15,np.log(avg+.001),fb,age/load[serving]))
            logits = model.score(model.encoder(torch.from_numpy(obs))).flatten().numpy()
            users = group(logits,serving,corr,l)
            a = users.ravel()
            if mode=='massive':
                # Existing actor was trained with one UE per site. Use its PPO leader.
                first = users[:,0]
                args = [torch.from_numpy(x.astype(float)[None]) for x in
                        (pilot[t,first],avg[first],margin[first],links[t//HOLD,first])]
                act = actor(messages(*args)).argmax(-1).numpy()[0]
                budget[t] = np.take(DBM,act)
            watts = 10**((budget[t].astype(float)-30)/10)
            db,rx,share,pattern = transmit(h,users,watts,mode)
            idx = mcs[bins(db-margin[a])]
            prob = error[bins(db),idx]
            if not np.isfinite(prob).all() or not np.isfinite(db).all():
                raise ArithmeticError(f'Invalid response at {t}')
            ack = (draw[t,a]>=prob).astype(int)
            bits = ack*payload[idx]
            margin[a] = np.clip(margin[a]+np.where(ack,-.05,.45),-8,8)
            avg *= .95
            avg[a] += .05*bits/re
            age += 1
            age[a] = 0
            fb[a] = ack*2-1
            delivered[a] += bits
            records[t] = np.column_stack((a,idx,ack))
            levels[t] = np.column_stack((db,dbm(rx)))
            panels[t] = np.rint(255*share/share.max(1,keepdims=True))
            q = np.rint(15*pattern.reshape(k,-1)).astype('u1')
            shapes[t] = q[:,::2]*16+q[:,1::2]
            display = levels[t].round(5).tolist()
            mw = (watts*1000/l).round(8)
            for j,u in enumerate(a):
                c,s = divmod(j,l)
                writer.writerow((t,c+1,s+1,u+1,budget[t,c],mw[c],*display[j],idx[j],ack[j],bits[j]))
            if t%2000==0:
                print(mode,t,n,flush=True)
    rate = delivered/(1000*n)
    successes = records[:,:,2].sum(1)
    stats = dict(mode=mode,users_per_cell=l,transmissions=k*n,mbps=rate.sum(),
                 tbler=1-successes.mean()/k,mean_sinr_db=levels[:,:,0].mean(),
                 rf_energy_j=(10**((budget.astype(float)-30)/10)).sum()*.001,
                 p05_mbps=np.percentile(rate,5),jain=rate.sum()**2/(USERS*(rate@rate)),
                 all_streams_ok=(successes==k).mean(),mean_users_delivered=successes.mean(),
                 users_served=np.count_nonzero(delivered))
    print(stats,flush=True)
    return stats,dict(name=mode,layers=l,records=binary(records),panels=binary(panels),
                      levels=binary(np.rint(levels*100).astype('<i2')),patterns=binary(shapes))


def run():
    import torch
    from phases.phase03.junction_live import policy_tables
    from phases.phase02.downlink import DATA_RE
    from phases.phase05.mappo import mlp, INPUT, DBM, CHECKPOINT
    model,_,*tables = policy_tables()
    model.double().eval()
    tables = [x.numpy() for x in tables]
    saved = torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    assert tuple(saved['dbm'])==DBM
    actor = mlp(INPUT,len(DBM))
    actor.load_state_dict(saved['actor'])
    actor.double().eval()
    channels = np.load(CHANNEL,mmap_mode='r')
    if channels.shape!=SHAPE:
        raise ValueError('Regenerate the phase 8 cache')
    cells,pilot,links = pilots(channels)
    draw = np.random.default_rng(8000).random(cells.shape,dtype='f')
    budget = np.empty((SLOTS,3),'u1')
    p,v = walk()
    out = dict(n=SLOTS,start=list(map(project,p)),end=list(map(project,p+v*SLOTS*.001)),
               tx=list(map(project,SITES)),cell=binary(cells.astype('u1')),
               payload=tables[-1].tolist(),modes=[])
    out['vectors'] = [(np.array(project(SITES[0]+30*x))-project(SITES[0])).tolist() for x in DIR]
    results = []
    with torch.inference_mode():
        for mode in MODES:
            row,data = evaluate(mode,channels,cells,pilot,links,draw,budget,model,actor,tables,DATA_RE)
            out['modes'].append(data)
            results.append(row)
    out['budget'] = binary(budget)
    with open(PHASE08 / 'results/phase8_metrics.csv','w',newline='') as f:
        log = csv.DictWriter(f,fieldnames=list(results[0]))
        log.writeheader()
        log.writerows(results)
    DATA.write_text(json.dumps(out,separators=(',',':'),allow_nan=False),encoding='ascii')


def bundle():
    html = (PHASE08 / 'web/phase8_template.html').read_text(encoding='utf-8-sig')
    js = (PHASE08 / 'web/phase8_engine.js').read_text(encoding='utf-8-sig')
    html = html.replace('__ENGINE__',js).replace('__DATA__',DATA.read_text(encoding='ascii'))
    html = html.replace('__CITY__',base64.b64encode((PHASE04 / 'web/phase4_city.png').read_bytes()).decode())
    (PHASE08 / 'demo/phase8.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',action='store_true')
    if parser.parse_args().bundle:
        bundle()
    else:
        run()
