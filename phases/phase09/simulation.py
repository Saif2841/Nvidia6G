"""Dynamic packet traffic, deadlines, online action selection and radio replay."""
import argparse
import base64
import csv
import json
import numpy as np

from phases.paths import PHASE04, PHASE09
from phases.phase03.junction_live import binary
from phases.phase03.junction_render import project
from phases.phase08.radio import CHANNEL,SITES,USERS,HOLD,SLOTS,walk
from phases.phase09.radio import TRACE,CAP,DBM,QUALITY,BS,electrical,estimate,link
from phases.phase09.mappo import (CHECKPOINT,INPUT,NAMES,SIZE,LIMIT,observations,reserve)

MODES=('adaptive','fixed','ideal')
KIND=np.arange(USERS)%3
DATES=LIMIT[KIND]
BITS=SIZE[KIND]
DATA = PHASE09 / 'data/phase9_data.json'
STAGES=('Light','Video surge','Congestion','Recovery','Web burst','Evening peak','Light')
STARTS=np.array([0,3000,6000,9000,12000,14500,18000])
STAGE=np.searchsorted(STARTS,np.arange(SLOTS),side='right')-1
CSI=np.array([0,1,2,1,2,1,0])[STAGE]


def traffic(seed=904):
    """At most one new packet per user per millisecond. Video and web arrive in bursts."""
    rng=np.random.default_rng(seed)
    a=np.zeros((SLOTS,USERS),bool)
    for u,kind in enumerate(KIND):
        t=int(rng.integers(10))
        while t<SLOTS-DATES[u]:
            s=STAGE[t]
            if kind==0:
                burst=1
                gap=int(rng.integers(8,13)) if s not in (0,3,6) else int(rng.integers(16,24))
            elif kind==1:
                burst=[2,8,12,3,4,10,2][s]+int(rng.integers(-1,2))
                gap=33
            else:
                burst=[4,6,13,3,16,12,4][s]
                gap=burst+int(rng.exponential([170,100,40,130,25,46,160][s]))
            a[t:min(t+burst,SLOTS-DATES[u]+1),u]=True
            t+=max(1,gap)
    return a


class Queues:
    """FIFO queues. A transmitted block carries at most one packet fragment."""
    def __init__(self,arrivals):
        self.arrivals=arrivals
        self.times=[np.r_[np.flatnonzero(column),len(arrivals)] for column in arrivals.T]
        self.index=np.zeros(USERS,int)
        self.count=np.zeros(USERS,int)
        self.left=BITS.copy()
        self.born=np.array([x[0] for x in self.times])

    def begin(self,t):
        self.count+=self.arrivals[t]
        self.age=np.where(self.count,t-self.born+1,0)
        return self.age

    def finish(self,users,bits):
        self.left[users]-=bits
        success=self.left<=0
        drop=(self.age>=DATES)&~success
        remove=np.flatnonzero(success|drop)
        self.left[remove]=BITS[remove]
        self.count[remove]-=1
        self.index[remove]+=1
        for u in remove:
            self.born[u]=self.times[u][self.index[u]]
        return success,drop


def observe(q,cells,quality,loss):
    active=q.count>0
    urgency=q.age/DATES
    queued=np.where(active,(q.count-1)*BITS+q.left,0)
    mask=cells[None,:]==BS[:,None]
    return observations(mask@active.astype(int),mask@queued,(mask*urgency).max(1),
                        mask@(urgency>=.65).astype(int),mask@(active&(KIND==1)).astype(int),
                        np.full(3,quality),loss)


def schedule(q,cells,cap,pilot,avg,feedback,model):
    import torch
    # Frozen PPO priority as a tie breaker behind delay and class urgency.
    obs=np.column_stack((pilot/15,np.log(avg+.001),feedback,q.age/np.bincount(cells)[cells]))
    logits=model.score(model.encoder(torch.from_numpy(obs))).flatten().numpy()
    rank=np.argsort(np.argsort(logits))/USERS
    priority=q.age/DATES+.10*(KIND==0)+.08*rank
    groups=[]
    for c in BS:
        eligible=np.flatnonzero((cells==c)&(q.count>0))
        groups.append(eligible[np.argsort(-priority[eligible])[:cap[c]]])
    return np.concatenate(groups),np.repeat(BS,list(map(len,groups)))


def evaluate(mode,cache,cells,pilot,arrivals,draw,model,actor,tables,re):
    import torch
    from phases.phase05.simulation import bins
    q=Queues(arrivals)
    mcs,error,payload=tables
    avg=np.ones(USERS)
    feedback,margin=np.zeros((2,USERS))
    loss=np.zeros(3)
    actions=np.zeros((SLOTS,3),'u1')
    # Stream columns are user, ACK, MCS, estimated SINR, realized SINR, completed bits.
    records=np.zeros((SLOTS,24,6),'<i2')
    lengths=np.zeros(SLOTS,'u1')
    panel=np.zeros((SLOTS,3,64),'u1')
    state=np.zeros((SLOTS,USERS,2),'u1')
    outcome=np.zeros((SLOTS,3,2),'<u2')
    hist=np.zeros((SLOTS,3,101),'u1')
    watts=np.zeros((SLOTS,3))
    rf=np.zeros(SLOTS)
    failures=0
    for t,serving in enumerate(cells):
        quality=int(QUALITY[CSI[t]]) if mode!='ideal' else -40
        if t%HOLD==0 or not np.array_equal(serving,cells[t-1]):
            ch=estimate(cache[t//HOLD],serving,None if mode=='ideal' else quality,70000+t//HOLD)
        age=q.begin(t)
        state[t,:,0]=q.count
        state[t,:,1]=age
        if mode=='fixed':
            a=np.full(3,2)
        else:
            obs=observe(q,serving,quality,loss)
            a=actor(torch.from_numpy(obs)).argmax(-1).numpy()
        actions[t]=a
        users,sites=schedule(q,serving,CAP[a],pilot[t],avg,feedback,model)
        k=len(users)
        lengths[t]=k
        pred,db,power=link(*ch,users,sites,a)
        counts=np.bincount(sites,minlength=3)
        panel[t]=np.rint(255*power/np.maximum(power.max(1,keepdims=True),1e-25))
        watts[t]=electrical(a,counts)+reserve(a,counts)
        rf[t]=power.sum()
        idx=mcs[bins(pred-margin[users])]
        prob=error[bins(db),idx]
        if not np.isfinite(prob).all() or not np.isfinite(pred).all():
            raise ArithmeticError(t)
        ack=draw[t,users]>=prob
        failures+=int((~ack).sum())
        loss=.9*loss+.1*np.bincount(sites,weights=(~ack).astype(float),minlength=3)/np.maximum(counts,1)
        margin[users]=np.clip(margin[users]+np.where(ack,-.05,.45),-8,8)
        feedback[users]=np.where(ack,1,-1)
        sent=np.minimum(payload[idx].astype(int)*ack,q.left[users])
        avg*=.95
        avg[users]+=.05*sent/re
        success,drop=q.finish(users,sent)
        outcome[t,:,0]=np.bincount(KIND[success],minlength=3)
        outcome[t,:,1]=np.bincount(KIND[drop],minlength=3)
        np.add.at(hist[t],(KIND[success],age[success]),1)
        records[t,:k]=np.column_stack((users,ack,idx,np.rint(pred*100),np.rint(db*100),
                                      success[users]*BITS[users]))
        if t%2500==0:
            print(mode,t,'queued',q.count.sum(),'profiles',a,flush=True)
    assert not q.count.any()
    np.testing.assert_array_equal(q.index,arrivals.sum(0))
    count=outcome.sum(0)
    good=outcome[:,:,0]@SIZE
    energy=watts.sum()*.001
    def stats(name,tot,latency,bits):
        ok,late=map(int,tot)
        return dict(mode=mode,service=name,arrived=ok+late,on_time=ok,expired=late,
                    qos_pct=100*ok/(ok+late),p95_ms=int(np.searchsorted(latency.cumsum(),.95*ok)) if ok else '',
                    mean_ms=latency@np.arange(101)/ok if ok else '',mbps=bits/20e6)
    rows=[stats('Network',count.sum(0),hist.sum((0,1)),good.sum())]
    rows[0].update(energy_j=energy,rf_j=rf.sum()*.001,mbit_per_j=good.sum()/1e6/energy,
                   bler=failures/lengths.sum(),attempts=int(lengths.sum()),
                   eco=int((actions==0).sum()),balanced=int((actions==1).sum()),boost=int((actions==2).sum()))
    for i,name in enumerate(NAMES):
        rows.append(stats(name,count[i],hist[:,i].sum(0),count[i,0]*SIZE[i]))
    print(rows[0],flush=True)
    with open(PHASE09 / f'results/phase9_{mode}.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['slot','stage','nmse_db','A','B','C','streams','backlog','delivered_bits',
                    'gaming_ok','gaming_drop','video_ok','video_drop','web_ok','web_drop','electrical_w','rf_w'])
        for t in range(SLOTS):
            w.writerow([t,STAGES[STAGE[t]],QUALITY[CSI[t]] if mode!='ideal' else 'perfect',
                        *actions[t],lengths[t],state[t,:,0].sum(),good[t],*outcome[t].ravel(),watts[t].sum(),rf[t]])
    # The browser reconstructs completion ages from pre-service queue state.
    return rows,dict(mode=mode,actions=binary(actions),records=binary(records),lengths=binary(lengths),
                     panel=binary(panel),state=binary(state),outcome=binary(outcome),
                     power=binary(watts.sum(1).astype('<f4')))


def run():
    import torch
    from phases.phase05.mappo import mlp
    from phases.phase03.junction_live import policy_tables
    from phases.phase02.downlink import DATA_RE
    model,_,*tables=policy_tables()
    model.double().eval()
    tables=[x.numpy() for x in tables]
    saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    actor=mlp(INPUT,3)
    actor.load_state_dict(saved['actor'])
    actor.eval()
    with np.load(TRACE) as d:
        cells=d['cells'].astype(int)
        pilot=d['pilot']
    cache=np.load(CHANNEL,mmap_mode='r')
    arrivals=traffic()
    draw=np.random.default_rng(905).random(cells.shape,dtype='f')
    p,v=walk()
    data=dict(n=SLOTS,start=list(map(project,p)),end=list(map(project,p+v*SLOTS*.001)),
              tx=list(map(project,SITES)),cell=binary(cells.astype('u1')),stages=STAGES,
              starts=STARTS.tolist(),quality=QUALITY[CSI[STARTS]].tolist(),limits=LIMIT.tolist(),
              services=NAMES,sizes=SIZE.tolist(),modes=[])
    metrics=[]
    with torch.inference_mode():
        for mode in MODES:
            rows,result=evaluate(mode,cache,cells,pilot,arrivals,draw,model,actor,tables,DATA_RE)
            metrics+=rows
            data['modes'].append(result)
            with open(PHASE09 / 'results/phase9_metrics.csv','w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=metrics[0].keys())
                writer.writeheader()
                writer.writerows(metrics)
    DATA.write_text(json.dumps(data,separators=(',',':'),allow_nan=False),encoding='ascii')


def bundle():
    html=(PHASE09 / 'web/phase9_template.html').read_text(encoding='utf-8-sig')
    js=(PHASE09 / 'web/phase9_engine.js').read_text(encoding='utf-8-sig')
    html=html.replace('__ENGINE__',js).replace('__DATA__',DATA.read_text(encoding='ascii'))
    html=html.replace('__CITY__',base64.b64encode((PHASE04 / 'web/phase4_city.png').read_bytes()).decode())
    (PHASE09 / 'demo/phase9.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',action='store_true')
    if parser.parse_args().bundle:
        bundle()
    else:
        run()
