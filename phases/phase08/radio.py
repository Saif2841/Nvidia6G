"""Massive MIMO radio cache for 100 pedestrians on the Junction walk."""
import numpy as np
from phases.paths import PHASE08
from phases.phase03 import rt_channels as rc
from phases.phase03.junction import xml, buildings
from phases.phase04.radio import SLOTS, SITES, FREQ

USERS, TX, RX = 100, 64, 2
HOLD, GEOMETRY = 10, 100  # 1 ms slots per response and per Sionna path solve
CHANNEL = PHASE08 / 'data/phase8_mimo.npy'
BANDS = FREQ.reshape(12,10).mean(1)
SHAPE = (SLOTS//HOLD,USERS,3,len(BANDS),RX,TX)
# Four stacked rings with half-wavelength chord length and vertical spacing.
phi = np.tile(np.arange(16)*2*np.pi/16,4)
radius = 1/(4*np.sin(np.pi/16))
ARRAY = np.stack((radius*np.cos(phi),radius*np.sin(phi),np.repeat([-.75,-.25,.25,.75],16)))


def walk():
    xy,velocity = [],[]
    for sign in (1,-1):
        for i,x in enumerate(np.linspace(-84,59,26)):
            xy.append([sign*x,sign*(8.8+1.4*(i%2))])
            velocity.append([sign*(1.14+.025*(i%5)),0])
    for x in (-47,-31,31,47):
        for sign in (1,-1):
            for j,y in enumerate([14,20,26,32,38,44]):
                xy.append([x+(.55 if j%2 else -.55),sign*y])
                velocity.append([0,-sign*(.98+.04*(j%3))])
    xyz = np.column_stack((xy,np.full(USERS,1.5)))
    v = np.column_stack((velocity,np.zeros(USERS)))
    end = xyz+v*(SLOTS*rc.SLOT_S)
    for x,y,w,d,_,_ in buildings():
        if (((np.minimum(xyz,end)[:,:2]<[x+w/2,y+d/2]) &
             (np.maximum(xyz,end)[:,:2]>[x-w/2,y-d/2])).all(1)).any():
            raise ValueError('Path intersects building')
    return xyz,v


def response(paths,check=False):
    steps = GEOMETRY//HOLD
    hz = 1/(rc.SLOT_S*HOLD)
    a,delays = paths.cir(sampling_frequency=hz,num_time_steps=steps,
                         normalize_delays=False,out_type='numpy')
    phase = np.exp((-2j*np.pi)*delays[...,None]*BANDS)
    # Multiply all ports and Doppler samples for each user-site link together.
    coeff = a.transpose(0,2,5,1,3,4).reshape(USERS,3,steps*RX*TX,-1)
    h = (coeff@phase).reshape(USERS,3,steps,RX,TX,len(BANDS)).transpose(2,0,1,5,3,4)
    if check:
        import mitsuba as mi
        ref = paths.cfr(mi.Float(BANDS),sampling_frequency=hz,num_time_steps=2,
                        normalize_delays=False,normalize=False,out_type='numpy')
        np.testing.assert_allclose(h[:2],ref.transpose(4,0,2,5,1,3),rtol=.002,atol=1e-8)
        print('Sionna CFR verified',h.shape,flush=True)
    return h


def trace():
    import sionna.rt as rt
    import mitsuba as mi
    if CHANNEL.exists():
        raise FileExistsError(CHANNEL)
    start,speed = walk()
    scene = rt.load_scene_from_string(xml(),merge_shapes=False)
    scene.frequency,scene.bandwidth = rc.CARRIER,rc.TONES*rc.SPACING
    scene.tx_array = rt.PlanarArray(num_rows=4,num_cols=16,pattern='iso',polarization='V')
    scene.tx_array.normalized_positions = mi.Point3f(*ARRAY.tolist())
    scene.rx_array = rt.PlanarArray(num_rows=1,num_cols=RX,horizontal_spacing=.5,
                                    pattern='iso',polarization='V')
    for c,site in enumerate(SITES):
        scene.add(rt.Transmitter(name=f'bs{c}',position=site.tolist(),power_dbm=rc.TX_DBM))
    for u,point in enumerate(start):
        scene.add(rt.Receiver(name=f'u{u}',position=point.tolist()))
    solver = rt.PathSolver()
    tmp = CHANNEL.with_suffix('.partial.npy')
    table = np.lib.format.open_memmap(tmp,mode='w+',dtype='complex64',shape=SHAPE)
    for t in range(0,SLOTS,GEOMETRY):
        rc.place(scene,start+speed*t*rc.SLOT_S,speed)
        paths=solver(scene,max_depth=3,samples_per_src=50000,max_num_paths_per_src=150000,
                     los=True,specular_reflection=True,diffraction=True,refraction=False,
                     diffuse_reflection=False,synthetic_array=True,seed=42)
        h = response(paths,check=t==0)
        if not np.isfinite(h).all():
            raise ArithmeticError('Invalid channel')
        table[t//HOLD:(t+GEOMETRY)//HOLD] = h
        del paths,h
        if t%1000==0:
            print(mi.variant(),t,SLOTS,flush=True)
    table.flush()
    del table
    tmp.rename(CHANNEL)


if __name__=='__main__':
    trace()
