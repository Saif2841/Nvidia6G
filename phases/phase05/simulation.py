"""Paired 120-tone evaluation, matched-power control and offline viewer export."""
import argparse
import csv
import json

import numpy as np
import torch
from phases.paths import PHASE04, PHASE05
from phases.phase02.downlink import DATA_RE
from phases.phase03.junction_live import binary, policy_tables
from phases.phase04.radio import CACHE, NOISE, SITES, dbm, equivalent
from phases.phase05.radio import EVAL
from phases.phase05.mappo import DBM, CHECKPOINT, INPUT, mlp, messages

DATA = PHASE05 / 'data/phase5_data.json'


def bins(x):
    return np.clip(np.floor((x.astype(float)+15)*10+.5),0,500).astype(int)


def effective(tones,serving,scale):
    """Apply the joint data powers on each tone, retaining all 30 users."""
    rx=tones*scale[None,:,None]
    u=np.arange(len(serving))
    return equivalent(rx[u,serving],rx[u,(serving+1)%3]+rx[u,(serving+2)%3])


def measurements(tones,cells):
    # One common full-power pilot per link in the simulation. It is used for
    # association and user selection, independently of data power choices.
    pilot=np.empty(cells.shape,dtype='f')
    for t in range(0,len(cells),256):
        p=tones[t:t+256]
        batch=np.arange(len(p))[:,None]
        u=np.arange(cells.shape[1])
        c=cells[t:t+256]
        pilot[t:t+len(p)]=equivalent(p[batch,u,c],p[batch,u,(c+1)%3]+p[batch,u,(c+2)%3])
    return pilot


@torch.inference_mode()
def evaluate(name,level,actor,tones,cells,mean_power,pilot,draw,tables):
    model,_,mcs,error,payload=tables
    model.double()
    mcs,error,payload=mcs.numpy(),error.numpy(),payload.numpy()
    n,users=cells.shape
    avg=np.ones(users)
    age,fb,delivered=np.zeros((3,users))
    margin=np.zeros(users,np.float32)
    levels=np.array(DBM)
    ratios=(10**((levels-10)/10)).astype('f')
    output=np.empty_like(pilot)
    actions=np.zeros((n,3),np.uint8)
    sent=np.zeros((n,3),np.int32)
    failed=0
    tx=np.empty((n,3))
    c=np.arange(3)
    with open(PHASE05 / f'results/phase5_{name}.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['slot','cell','user','tx_dbm','pilot_db','data_db','mcs','ack','bits'])
        for t,serving in enumerate(cells):
            load=np.bincount(serving,minlength=3)
            obs=np.column_stack((pilot[t].astype(float)/15,np.log(avg+.001),fb,age/load[serving]))
            scores=model.score(model.encoder(torch.from_numpy(obs))).flatten().numpy()
            a=np.where(serving[None,:]==c[:,None],scores,-np.inf).argmax(axis=1)
            if level is None:
                def tensor(x):
                    return torch.from_numpy(x.astype(float)[None])
                local=messages(tensor(pilot[t,a]),tensor(avg[a]),tensor(margin[a]),tensor(mean_power[t,a]))
                act=actor(local).argmax(-1).numpy()[0]
                actions[t]=act
                tx[t]=levels[act]
                scale=ratios[act]
            else:
                tx[t]=level
                scale=np.full(3,10**((level-10)/10),dtype='f')
            output[t]=pilot[t] if level==10 else effective(tones[t],serving,scale)
            db=output[t,a].astype(float)
            idx=mcs[bins(db-margin[a])]
            prob=error[bins(db),idx]
            if not np.isfinite(prob).all():
                raise RuntimeError('Invalid MCS row')
            ack=(draw[t,a]>=prob).astype(int)
            bits=ack*payload[idx]
            sent[t]=bits
            failed+=3-ack.sum()
            margin[a]=np.clip(margin[a]+np.where(ack,-.05,.45),-8,8)
            avg*=.95
            avg[a]+=.05*bits/DATA_RE
            delivered[a]+=bits
            fb[a]=ack*2-1
            age+=1
            age[a]=0
            for i in c:
                writer.writerow((t,i+1,a[i]+1,round(tx[t,i],6),round(float(pilot[t,a[i]]),5),
                                 round(db[i],5),idx[i],ack[i],bits[i]))
    # Average the two interfering signals in linear power across the same
    # population for all policies, independently of the scheduling decisions.
    watts=10**((tx-30)/10)
    inter=np.where(cells[...,None]!=c,mean_power*(watts[:,None,:]/.01),0.).sum(-1)
    rate=delivered/(1000*n)
    stats=dict(policy=name,mbps=rate.sum(),tbler=failed/(3*n),mean_interference_dbm=dbm(inter.mean()),
               mean_total_mw=watts.sum(1).mean()*1000,rf_energy_j=watts.sum()*.001,
               p05_mbps=np.percentile(rate,5),jain=rate.sum()**2/(users*(rate@rate)),
               mean_data_sinr_db=output.mean(),never_served_bits=int((delivered==0).sum()))
    print(name,{k:round(float(v),5) for k,v in stats.items() if k!='policy'},flush=True)
    return stats,output,actions,sent


def run():
    tables=policy_tables()
    saved=torch.load(CHECKPOINT,weights_only=True,map_location='cpu')
    assert tuple(saved['dbm'])==DBM
    actor=mlp(INPUT,len(DBM))
    actor.load_state_dict(saved['actor'])
    actor.double().eval()
    print('Selected validation update',saved['update'],flush=True)
    tones=np.load(EVAL,mmap_mode='r')
    with np.load(CACHE) as f:
        cells=f['cells']
        assert np.array_equal(SITES,f['sites'])
        phase4=np.take_along_axis(f['reuse'],cells[...,None],axis=-1)[...,0]
    power=tones.mean(-1)
    pilot=measurements(tones,cells)
    print('Pilot difference versus original phase 4 (mean abs dB)',abs(pilot-phase4).mean(),flush=True)
    draw=np.random.default_rng(4000).random(cells.shape,dtype='f')
    def trial(name,level):
        return evaluate(name,level,actor,tones,cells,power,pilot,draw,tables)
    controlled,signal,act,sent=trial('mappo',None)
    fixed,_,_,fixed_sent=trial('fixed',10)
    matched_dbm=10*np.log10(controlled['mean_total_mw']/3.)
    matched,_,_,_=trial('matched',matched_dbm)
    low,_,_,_=trial('low',0)
    with open(PHASE05 / 'results/phase5_metrics.csv','w',newline='') as f:
        log=csv.DictWriter(f,fieldnames=list(controlled))
        log.writeheader()
        log.writerows([controlled,fixed,matched,low])
    print('Power-level counts by site',np.array([(act==i).sum(0) for i in range(3)]))
    print('One-second goodput wins over fixed',
          int((sent.reshape(20,-1).sum(1)>fixed_sent.reshape(20,-1).sum(1)).sum()))
    # Reuse the phase 4 geometry, rays, user associations and radio curves.
    d=json.loads((PHASE04 / 'data/phase4_data.json').read_text(encoding='ascii'))
    assert d['n']==len(cells) and d['cell']==binary(cells) and d['draw']==binary(draw)
    del d['isolated']
    d.update(power=binary(power.astype('<f4')),noiseW=NOISE,
             reuse=binary(pilot.astype('<f4')),controlled=binary(signal.astype('<f4')),
             actionCheck=binary(act),levels=DBM,weights={k:v.flatten().tolist() for k,v in
                    tables[0].state_dict().items() if not k.startswith('value')},
             powerActor={k:v.flatten().tolist() for k,v in actor.state_dict().items()})
    DATA.write_text(json.dumps(d,separators=(',',':'),allow_nan=False),encoding='ascii')


def bundle():
    html=(PHASE05 / 'web/phase5_template.html').read_text(encoding='utf-8-sig')
    js=(PHASE05 / 'web/phase5_engine.js').read_text(encoding='utf-8-sig')
    html=html.replace('__ENGINE__',js).replace('__DATA__',DATA.read_text(encoding='ascii'))
    html=html.replace('__CITY__',binary(np.fromfile(PHASE04 / 'web/phase4_city.png',dtype=np.uint8)))
    (PHASE05 / 'demo/phase5.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',action='store_true')
    if parser.parse_args().bundle:
        bundle()
    else:
        run()
