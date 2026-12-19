"""Sionna RT synthetic arrays for the phase 4 Junction walk."""
import numpy as np

from phases.paths import PHASE06
from phases.phase03.junction import xml
from phases.phase03 import rt_channels as rc
from phases.phase04.radio import SITES, USERS, SLOTS, CACHE, FREQ, walk

CHANNEL = PHASE06 / 'data/phase6_mimo.npy'
TX, RX = 8, 2
# Circular array in the horizontal plane. Adjacent elements are lambda/2 apart.
phi = np.arange(TX) * 2*np.pi / TX
ARRAY = np.stack([np.cos(phi), np.sin(phi), np.zeros(TX)]) / (4*np.sin(np.pi/TX))
AZ = np.arange(0,360,30)
TILT = np.deg2rad(18)
# Midpoint quadrature over twelve groups of ten subcarriers.
BANDS = FREQ.reshape(12,10).mean(1)
SHAPE = (SLOTS, USERS, len(SITES), len(BANDS), RX, TX)


def steering(azimuth, tilt=TILT):
    a = np.deg2rad(azimuth)
    direction = np.stack([np.cos(a)*np.cos(tilt),np.sin(a)*np.cos(tilt),
                          -np.ones_like(a)*np.sin(tilt)],axis=-1)
    return np.exp(2j*np.pi*(direction @ ARRAY))


# Sionna applies positive spatial phase at departure. Conjugate for transmission.
BOOK = (steering(AZ).conj()/np.sqrt(TX)).astype('complex64')


def response(paths, length, check=False):
    a, delay = paths.cir(sampling_frequency=1/rc.SLOT_S, num_time_steps=length,
                         normalize_delays=False, out_type='numpy')
    # Apply delays coherently before any beam projection or power measurement.
    phase = np.exp((-2j*np.pi)*delay[...,None]*BANDS)
    h = np.einsum('urcapl,ucpf->lucfra',a,phase,optimize=False)
    if check:
        import mitsuba as mi
        exact = paths.cfr(mi.Float(BANDS), num_time_steps=2,
                          sampling_frequency=1/rc.SLOT_S,normalize_delays=False,
                          normalize=False,out_type='numpy')
        np.testing.assert_allclose(h[:2],exact.transpose(4,0,2,5,1,3),atol=1e-8,rtol=.002)
        print('Verified Sionna CFR',h.shape,h.dtype,flush=True)
    return h


def trace():
    import sionna.rt as rt
    import mitsuba as mi
    if CHANNEL.exists():
        raise FileExistsError(CHANNEL)
    origin,speed=walk()
    with np.load(CACHE) as f:
        assert str(f['geometry'])==xml()
        for key,value in [('origin',origin),('velocity',speed),('sites',SITES)]:
            np.testing.assert_allclose(f[key],value)
    scene=rt.load_scene_from_string(xml(),merge_shapes=False)
    scene.frequency=rc.CARRIER
    scene.bandwidth=rc.TONES*rc.SPACING
    scene.tx_array=rt.PlanarArray(num_rows=1,num_cols=TX,pattern='iso',polarization='V')
    scene.tx_array.normalized_positions=mi.Point3f(*ARRAY.tolist())
    scene.rx_array=rt.PlanarArray(num_rows=1,num_cols=RX,horizontal_spacing=.5,
                                  pattern='iso',polarization='V')
    for c,site in enumerate(SITES):
        scene.add(rt.Transmitter(name=f'bs{c}',position=site.tolist(),power_dbm=rc.TX_DBM))
    for i,point in enumerate(origin):
        scene.add(rt.Receiver(name=f'u{i}',position=point.tolist()))
    solver=rt.PathSolver()
    tmp=CHANNEL.with_suffix('.partial.npy')
    table=np.lib.format.open_memmap(tmp,mode='w+',dtype='complex64',shape=SHAPE)
    for t in range(0,SLOTS,rc.BLOCK):
        rc.place(scene,origin+speed*(t*rc.SLOT_S),speed)
        paths=solver(scene,max_depth=3,samples_per_src=50000,max_num_paths_per_src=150000,
                     los=True,specular_reflection=True,diffraction=True,refraction=False,
                     diffuse_reflection=False,synthetic_array=True,seed=42)
        block=response(paths,min(rc.BLOCK,SLOTS-t),check=t==0)
        if not np.isfinite(block).all():
            raise ArithmeticError(f'Invalid channel at {t}')
        table[t:t+len(block)]=block
        if t%2048==0:
            print(mi.variant(),t,SLOTS,flush=True)
    table.flush()
    del table
    tmp.rename(CHANNEL)


if __name__=='__main__':
    trace()
