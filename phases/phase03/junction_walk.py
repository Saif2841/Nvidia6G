"""Trace a continuous 20 s walk in the existing Junction radio geometry."""
import json

import numpy as np

from phases.paths import PHASE03
from phases.phase03 import rt_channels as rc
from phases.phase03.junction import TX, xml, strongest, buildings
from phases.phase03.junction_render import project

LENGTH = 20000
DEST = PHASE03 / 'data/junction_walk.npz'
# Metres. Routes cross side roads and turn building occlusion on or off.
START = np.array([[-86,10],[-49,-10],[-36,10],[10,-10],[48,10],[85,-10],
                  [-47,36],[-31,-9],[31,35],[47,-39]], float)
END = np.array([[-59,10],[-78,-10],[-10,10],[36,-10],[75,10],[57,-10],
                [-47,7],[-31,-36],[31,6],[47,-10]], float)


def walk():
    origin = np.column_stack((START, np.full(10,1.5)))
    velocity = np.column_stack(((END-START)/(LENGTH*rc.SLOT_S),np.zeros(10)))
    for x,y,w,d,_,_ in buildings():
        low = np.minimum(START, END)
        high = np.maximum(START, END)
        if np.any(((low < [x+w/2,y+d/2]) & (high > [x-w/2,y-d/2])).all(axis=1)):
            raise ValueError('Route intersects a building')
    return origin, velocity


def generate():
    import sionna.rt as rt
    import mitsuba as mi
    if DEST.exists():
        raise FileExistsError(DEST)
    origin, velocity = walk()
    scene = rt.load_scene_from_string(xml(), merge_shapes=False)
    scene.frequency = rc.CARRIER
    scene.bandwidth = rc.TONES * rc.SPACING
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1,num_cols=1,
                                                      pattern='iso',polarization='V')
    scene.add(rt.Transmitter(name='tx',position=TX,power_dbm=rc.TX_DBM))
    for i,pos in enumerate(origin):
        scene.add(rt.Receiver(name=f'u{i}',position=pos.tolist()))
    solver = rt.PathSolver()
    freqs = mi.Float((np.arange(rc.TONES,dtype=np.float32)-rc.TONES//2)*rc.SPACING)
    samples, rays, los, counts = [], [], [], []
    def capture(paths, valid, interactions):
        rays.append([[project(v) for v in corners]
                     for corners in strongest(paths, valid, interactions)])
    for start in range(0,LENGTH,rc.BLOCK):
        point = origin + velocity*(start*rc.SLOT_S)
        out = rc.trace(scene,solver,freqs,0,min(rc.BLOCK,LENGTH-start),
                       route_fn=lambda _: (point,velocity),on_first=capture)
        samples.append(out[0])
        counts.append(out[3][0])
        los.append(out[4][0])
        if start % 2048 == 0:
            print(mi.variant(), start, '/', LENGTH,flush=True)
    sinr = np.concatenate(samples)
    print('Shape',sinr.shape,'visibility transitions',np.diff(los,axis=0).sum(0),
          'min paths',np.min(counts),'SINR range',sinr.min(),sinr.max())
    with DEST.open('xb') as f:
        np.savez_compressed(f, sinr=sinr, origin=origin, velocity=velocity,
                            los=los, counts=counts, rays=json.dumps(rays), geometry=xml(),
                            block=rc.BLOCK, slot_s=rc.SLOT_S)


if __name__ == '__main__':
    generate()
