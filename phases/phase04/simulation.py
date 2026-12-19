"""Export the three-site walk. Use the same actor and NR curves as Junction Live."""
import argparse
import csv
import json
import numpy as np

from phases.paths import PHASE04
from phases.phase03.junction_live import binary, policy_tables
from phases.phase03.junction_render import project
from phases.phase04.radio import CACHE, SITES, dbm
from phases.phase03.junction import xml

OUTPUT = PHASE04 / 'data/phase4_data.json'
FIELDS = ['scenario','slots','transmissions','delivered_bits','throughput_mbps',
          'tbler','mean_sinr_db','p05_user_mbps','jain','handovers']


def reference(model, name, cells, signal, draw, mcs, error, payload, re):
    import torch
    model.double()  # match the browser's float64 actor when scores almost tie
    n,users=signal.shape
    avg=np.ones(users)
    age,feedback,margin,delivered=np.zeros((4,users))
    # The handover transfers the user's PF and feedback state to the new cell.
    margin=margin.astype('f')
    failed=0
    ids=np.arange(3)
    def grid(db):
        return np.clip(np.floor((db.astype(float)+15)*10+.5),0,500).astype(int)
    with torch.inference_mode(), open(PHASE04 / f'results/phase4_{name}.csv','w',newline='') as f:
        rows=csv.writer(f)
        rows.writerow(['slot','cell','user','mcs','ack','bits'])
        for t,serving in enumerate(cells):
            load=np.bincount(serving,minlength=3)
            obs=np.column_stack((signal[t].astype(float)/15,np.log(avg+.001),
                                 feedback,age/load[serving]))
            hidden=model.encoder(torch.from_numpy(obs))
            scores=model.score(hidden).flatten().numpy()
            a=np.where(serving[None,:]==ids[:,None],scores,-np.inf).argmax(axis=1)
            db=signal[t,a].astype(float)
            index=mcs[grid(db-margin[a])]
            prob=error[grid(db),index]
            if not np.isfinite(prob).all():
                raise ValueError('Missing NR curve')
            ack=(draw[t,a]>=prob).astype(int)
            bits=ack*payload[index]
            margin[a]=np.clip(margin[a]+np.where(ack,-.05,.45),-8,8)
            avg*=.95
            avg[a]+=.05*bits/re
            age+=1
            age[a]=0
            feedback[a]=2*ack-1
            delivered[a]+=bits
            failed+=3-ack.sum()
            for c in ids:
                rows.writerow((t,c+1,a[c]+1,index[c],ack[c],bits[c]))
    rate=delivered/(1000*n)
    return [name,n,n*3,int(delivered.sum()),rate.sum(),failed/(3*n),
            float(signal.mean()),np.percentile(rate,5),rate.sum()**2/(users*(rate@rate)),
            int(np.count_nonzero(np.diff(cells,axis=0)))]


def export():
    from phases.phase02.downlink import DATA_RE
    model,weights,mcs,error,payload=policy_tables()
    with np.load(CACHE) as f:
        assert str(f['geometry'])==xml() and np.array_equal(SITES,f['sites'])
        cells=f['cells']
        n,users=cells.shape
        power=f['powers']
        draw=np.random.default_rng(4000).random((n,users),dtype=np.float32)
        start=f['origin']
        end=start+f['velocity']*n*float(f['slot'])
        data=dict(n=n,start=list(map(project,start)), end=list(map(project,end)),
                  tx=list(map(project,SITES)),block=int(f['block']),rays=json.loads(str(f['rays'])),
                  cell=binary(cells), power=binary(np.rint(dbm(power)*100).astype('<i2')),
                  noise=float(dbm(f['noise'])),draw=binary(draw.astype('<f4')),
                  weights=weights,mcs=mcs.tolist(),error=binary(error.numpy().astype('<f4')),
                  payload=payload.tolist(),re=DATA_RE)
        with open(PHASE04 / 'results/phase4_metrics.csv','w',newline='') as file:
            writer=csv.writer(file)
            writer.writerow(FIELDS)
            for name in ('reuse','isolated'):
                signal=np.take_along_axis(f[name],cells[...,None],axis=-1)[...,0]
                data[name]=binary(signal.astype('<f4'))
                result=reference(model,name,cells,signal,draw,mcs.numpy(),error.numpy(),
                                 payload.numpy(),DATA_RE)
                print(result,flush=True)
                writer.writerow(result)
        OUTPUT.write_text(json.dumps(data,allow_nan=False,separators=(',',':')),encoding='ascii')


def bundle():
    html=(PHASE04 / 'web/phase4_template.html').read_text(encoding='utf-8-sig')
    js=(PHASE04 / 'web/phase4_engine.js').read_text(encoding='utf-8-sig')
    html=(html.replace('__ENGINE__',js).replace('__DATA__',OUTPUT.read_text(encoding='ascii'))
          .replace('__CITY__',binary(np.fromfile(PHASE04 / 'web/phase4_city.png',dtype=np.uint8))))
    (PHASE04 / 'demo/phase4.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    if args.render:
        from phases.phase03.junction_render import render
        render(SITES,PHASE04 / 'web/phase4_city.png')
    elif args.export:
        export()
    else:
        bundle()
