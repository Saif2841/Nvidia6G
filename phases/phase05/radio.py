"""Separate randomized training routes and full-tone evaluation on the phase 4 walk."""
import numpy as np
from phases.paths import PHASE05
from phases.phase03 import rt_channels as rc
from phases.phase04.radio import SITES, USERS, SLOTS, CACHE, associate, channel_power, walk
from phases.phase03.junction import xml

TRAIN = PHASE05 / 'data/phase5_train.npz'
EVAL = PHASE05 / 'data/phase5_tones.npy'
LENGTH, EPISODES = 128, 96


def random_walk(seed):
    rng=np.random.default_rng(seed)
    start,speed=walk()
    # Each group stays on the pavement. Generate new starts and directions.
    start[:18,0]=np.tile(np.linspace(-81,81,9),2)+rng.uniform(-6,6,18)
    start[18:,1]=np.sign(start[18:,1])*rng.uniform(9,40,12)
    speed=np.abs(speed)*rng.uniform(.65,1.35,(USERS,1))*rng.choice([-1,1],(USERS,1))
    return start,speed


def trace():
    import mitsuba as mi
    import sionna.rt as rt
    scene=rt.load_scene_from_string(xml(),merge_shapes=False)
    scene.frequency=rc.CARRIER
    scene.bandwidth=rc.TONES*rc.SPACING
    scene.tx_array=scene.rx_array=rt.PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    for c,site in enumerate(SITES):
        scene.add(rt.Transmitter(name=f'bs{c}',position=site.tolist(),power_dbm=rc.TX_DBM))
    for i,point in enumerate(walk()[0]):
        scene.add(rt.Receiver(name=f'u{i}',position=point.tolist()))
    solver=rt.PathSolver()
    def run(origin,speed,length,seed):
        for t in range(0,length,rc.BLOCK):
            rc.place(scene,origin+speed*(t*rc.SLOT_S),speed)
            paths=solver(scene,max_depth=3,samples_per_src=50000,max_num_paths_per_src=150000,
                         los=True,specular_reflection=True,diffraction=True,refraction=False,
                         diffuse_reflection=False,seed=seed)
            yield channel_power(paths,min(rc.BLOCK,length-t))
    print('Tracing',mi.variant(),flush=True)
    if not TRAIN.exists():
        series=[]
        assignments=[]
        seeds=[]
        for seed in range(5100,5500):
            # Twelve groups of ten tones reduce training memory and computation.
            p=np.concatenate(list(run(*random_walk(seed),LENGTH,seed)))
            cells=associate(p.mean(-1))
            if not all((cells==c).any(1).all() for c in range(3)):
                continue
            series.append(p.reshape(LENGTH,USERS,3,12,10).mean(-1))
            assignments.append(cells)
            seeds.append(seed)
            if len(series)%8==0:
                print('Training routes',len(series),'/',EPISODES,flush=True)
            if len(series)==EPISODES:
                break
        assert len(series)==EPISODES
        np.savez(TRAIN,power=series,cells=assignments,seeds=seeds)
    if not EVAL.exists():
        # Phase 4 saved only mean powers and effective SINR. Reconstruct the
        # full response to allow independent power changes on each of the links.
        tmp=EVAL.with_suffix('.partial.npy')
        table=np.lib.format.open_memmap(tmp,mode='w+',dtype='f',shape=(SLOTS,USERS,3,rc.TONES))
        start=0
        for block in run(*walk(),SLOTS,42):
            table[start:start+len(block)]=block
            if start%2048==0:
                print('Evaluation',start,'/',SLOTS,flush=True)
            start+=len(block)
        table.flush()
        with np.load(CACHE) as f:
            assert str(f['geometry'])==xml()
            ref=f['powers']
            err=np.abs(table.mean(-1)-ref)
            print('Mean power relative L1 difference',err.sum()/ref.sum(),flush=True)
        del table
        tmp.rename(EVAL)


if __name__=='__main__':
    trace()
