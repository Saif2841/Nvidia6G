"""Export live PPO weights, Sionna lookup curves and the recorded walk."""
import base64
import json
from pathlib import Path
import numpy as np

from junction import TX, xml
from junction_render import project
from junction_walk import DEST

DATA = Path('junction_stream.json')
REFERENCE = Path('junction_reference.csv')


def binary(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


def policy_tables():
    import torch
    from sionna.sys import InnerLoopLinkAdaptation
    from sionna.phy.utils import db_to_lin
    from downlink import DATA_RE, TABLE, PDSCH, TARGET, radio
    from scheduler import Policy
    torch.set_num_threads(1)
    model = Policy()
    model.load_state_dict(torch.load('policy_phase3.pt', weights_only=True, map_location='cpu'))
    model.eval()
    weights = {k:v.flatten().tolist() for k,v in model.state_dict().items()
               if not k.startswith('value')}
    # All 501 SNR bins of the identical downlink at a fixed data allocation.
    phy, payload = radio()
    snr = db_to_lin(torch.arange(-150,351,dtype=torch.float32)/10)
    re = torch.full(snr.shape, DATA_RE, dtype=torch.int32)
    illa = InnerLoopLinkAdaptation(phy,bler_target=TARGET,device='cpu')
    mcs = illa(sinr_eff=snr,num_allocated_re=re,mcs_category=PDSCH,
               mcs_table_index=TABLE,return_lowest_available_mcs=False)
    _,_,_,error,_ = phy(torch.arange(29,dtype=torch.int32).expand(len(snr),29),
                         sinr_eff=snr[:,None].expand(-1,29),
                         num_allocated_re=re[:,None].expand(-1,29),
                         mcs_category=PDSCH,mcs_table_index=TABLE)
    if not torch.isfinite(error[:,mcs.unique().long()]).all():
        raise ValueError('Missing MCS error data')
    return model, weights, mcs, error, payload


def export():
    import torch
    from scheduler import Cell
    from downlink import DATA_RE
    model,weights,mcs,error,payload = policy_tables()
    with np.load(DEST) as track:
        assert str(track['geometry']) == xml() and float(track['slot_s']) == .001
        db = track['sinr']
        env = Cell(db)
        obs,_ = env.reset(seed=10000)
        start = track['origin']
        end = start+track['velocity']*len(db)*.001
        data = dict(n=len(db), tx=project(TX), start=list(map(project,start)),
                    end=list(map(project,end)), block=int(track['block']),
                    rays=json.loads(str(track['rays'])), los=track['los'].tolist(),
                    counts=track['counts'].tolist(), sinr=binary(db.astype('<f4')),
                    draw=binary(env.draw.astype('<f8')), weights=weights, mcs=mcs.tolist(),
                    error=binary(error.numpy().astype('<f4')), payload=payload.tolist(),
                    re=DATA_RE)
    DATA.write_text(json.dumps(data,separators=(',',':'),allow_nan=False),encoding='ascii')
    print('Exported',len(db),'slots. Verifying Python reference.',flush=True)
    with torch.no_grad(), REFERENCE.open('w',encoding='ascii') as f:
        f.write('slot,user,mcs,ack,bits\n')
        for t in range(len(db)):
            user=model(torch.from_numpy(obs))[0].probs.argmax().item()
            obs,_,_,_,info=env.step(user)
            f.write(f"{t},{user+1},{info['mcs']},{info['ack']},{info['delivered_bits']}\n")
            if t%5000==0:
                print('Reference slot',t,flush=True)
        print('Metrics',env.metrics())


def bundle():
    template = Path('junction_live_template.html').read_text(encoding='utf-8-sig')
    html = (template.replace('__ENGINE__',Path('junction_engine.js').read_text(encoding='utf-8-sig'))
            .replace('__DATA__',DATA.read_text(encoding='ascii'))
            .replace('__CITY__',binary(np.fromfile('junction_city.png',dtype=np.uint8))))
    Path('junction_live.html').write_text(html,encoding='utf-8')


if __name__ == '__main__':
    import sys
    if '--export' in sys.argv:
        export()
    else:
        bundle()
