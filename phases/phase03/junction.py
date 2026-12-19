"""Junction: a second, independent urban scenario for the scheduling experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
from phases.paths import PHASE03
from phases.phase03 import rt_channels as rc

TX = (0., -10.6, 14.)
CACHE = PHASE03 / 'data/junction.npz'
# Building centres and sizes in metres. Shared by Mitsuba and the radio solver.
def buildings():
    rng = np.random.default_rng(431)
    for row, y in enumerate([24., -25., 52., -53.]):
        for col, x in enumerate([-111,-86,-61,-16,12,61,85,110]):
            width = [22,23,21,23,25,20,23,22][col]
            depth = rng.integers(16, 21)
            floors = int(rng.integers(3, 7 if y > 0 else 5))
            mat = ['brick','concrete','glass','concrete'][(row+col)%4]
            yield x, y, width, int(depth), floors, mat


def xml():
    parts = ['<scene version="3.0.0">']
    for material in ['brick', 'concrete', 'glass']:
        parts.append(f'<bsdf type="itu-radio-material" id="{material}">'
                     f'<string name="type" value="{material}"/>'
                     '<float name="thickness" value="0.20"/></bsdf>')
    def cube(name,x,y,z,w,d,h,mat):
        parts.append(f'<shape type="cube" id="mesh-{name}"><transform name="to_world">'
                     f'<scale x="{w/2}" y="{d/2}" z="{h/2}"/>'
                     f'<translate x="{x}" y="{y}" z="{z}"/></transform>'
                     f'<ref name="bsdf" id="{mat}"/></shape>')
    cube('ground',0,0,-.5,400,400,1,'concrete')
    for i, (x,y,w,d,n,mat) in enumerate(buildings()):
        cube(f'building{i}',x,y,n*1.6,w,d,n*3.2,mat)
    return '\n'.join(parts+['</scene>'])


def routes(seed):
    rng = np.random.default_rng(seed)
    pos = np.array([[-81,10],[-57,-10],[-23,10],[20,-10],[55,10],[79,-10],
                    [-47,30],[-31,-30],[31,30],[47,-31]],float)
    speed = np.zeros((10,3))
    for i in range(10):
        axis = int(i>=6)
        pos[i,axis] += rng.uniform(-3,3)
        speed[i,axis] = rng.choice([-1,1])*rng.uniform(.9,1.6)
    return np.column_stack((pos, np.full(10,1.5))), speed


def strongest(paths, valid, interactions):
    vertices = paths.vertices.numpy()[:,:,0]
    real, imag = paths.a
    power = (real.numpy()**2 + imag.numpy()**2)[:,0,0,0]
    selected = []
    for i, mask in enumerate(valid):
        if not mask.any():
            selected.append([])
            continue
        k = np.argmax(np.where(mask, power[i], -1.))
        selected.append(vertices[interactions[:,i,k]!=0,i,k].tolist())
    return selected


def build(cache, episodes=8, tests=5, slots=256):
    import sionna.rt as rt
    import mitsuba as mi
    if cache.exists() or cache.suffix != '.npz':
        raise ValueError('Choose a new .npz path')
    geometry = xml()
    scene = rt.load_scene_from_string(geometry, merge_shapes=False)
    scene.frequency = rc.CARRIER
    scene.bandwidth = rc.TONES * rc.SPACING
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1,num_cols=1,
                                                      pattern='iso',polarization='V')
    scene.add(rt.Transmitter(name='tx', position=TX, power_dbm=rc.TX_DBM))
    for i, p in enumerate(routes(0)[0]):
        scene.add(rt.Receiver(name=f'u{i}', position=p.tolist()))
    solver = rt.PathSolver()
    freqs = mi.Float((np.arange(rc.TONES,dtype=np.float32)-rc.TONES//2)*rc.SPACING)
    print('Junction',mi.variant(),len(scene.objects),'objects',flush=True)
    data = dict(metadata=json.dumps(dict(scene='junction', version=rt.__version__,
        tx_m=TX, tx_dbm=rc.TX_DBM, interference_dbm=rc.INTERFERENCE_DBM,
        noise_figure_db=rc.NF_DB, temperature_K=rc.TEMPERATURE, carrier_hz=rc.CARRIER,
        spacing_hz=rc.SPACING, tones=rc.TONES, slot_s=rc.SLOT_S, geometry_interval_slots=rc.BLOCK,
        max_depth=3, samples_per_src=50000, solver_seed=42)), geometry=geometry)
    def capture(paths, valid, interactions):
        data['strongest_vertices'] = json.dumps(strongest(paths,valid,interactions))
    for split, seeds in [('train',np.arange(episodes)+2000),('test',np.arange(tests)+3000)]:
        rows = []
        for i, seed in enumerate(seeds):
            cb = capture if split=='test' and i==0 else None
            rows.append(rc.trace(scene,solver,freqs,int(seed),slots,route_fn=routes,on_first=cb))
            print(split, i, 'LOS', rows[-1][-1][0].astype(int), 'dB',
                  rows[-1][0].mean(0).round(1),flush=True)
        data[split+'_seed'] = seeds
        for suffix, values in zip(('', '_xyz', '_velocity', '_paths', '_los'), zip(*rows)):
            data[split+suffix] = np.stack(values)
    with cache.open('xb') as f:
        np.savez_compressed(f, **data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    args = parser.parse_args()
    build(args.cache)
