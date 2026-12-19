"""Three-cell downlink in the Junction scene. All powers below are in W."""
import json
import numpy as np
from phases.paths import PHASE04
from phases.phase03.junction import buildings, xml
from phases.phase03.junction_render import project
from phases.phase03 import rt_channels as rc

SITES = np.array([[-62.,10.6,14.], [0.,-10.6,14.], [62.,10.6,14.]])
SLOTS = 20000
USERS = 30
NOISE = 1.380649e-23*rc.TEMPERATURE*rc.TONES*rc.SPACING*10**(rc.NF_DB/10)
POWER = 10**((rc.TX_DBM-30)/10)
CACHE = PHASE04 / 'data/phase4_radio.npz'
FREQ = (np.arange(rc.TONES,dtype=np.float32)-rc.TONES//2)*rc.SPACING


def walk():
    # Equal spacing on each pavement. The cross streets have opposing pedestrian flows.
    xy, v = [], []
    for sign in (1,-1):
        for x in np.linspace(-86,60,9):
            xy.append([x*sign,9.6*sign])
            v.append([1.30*sign,0])
    for x, sign in [(-47,1),(-31,-1),(31,1),(47,-1)]:
        for y in (18,28,38):
            xy.append([x,y*sign])
            v.append([0,-1.12*sign])
    start=np.column_stack((xy,np.full(USERS,1.5)))
    speed=np.column_stack((v,np.zeros(USERS)))
    end=start+speed*SLOTS*rc.SLOT_S
    for x,y,w,d,_,_ in buildings():
        if np.any(((np.minimum(start,end)[:,:2]<[x+w/2,y+d/2]) &
                   (np.maximum(start,end)[:,:2]>[x-w/2,y-d/2])).all(axis=1)):
            raise ValueError('Route intersects building')
    return start,speed


def dbm(w):
    return 10*np.log10(np.maximum(w,1e-20)*1000)


def equivalent(signal, interference):
    per_tone = signal / (NOISE + interference)
    return 10*np.log10(np.maximum(np.expm1(np.log1p(per_tone).mean(-1)),1e-12))


def associate(power, initial=None):
    """Use a causal 500 ms power filter and 3 dB margin held for 192 ms."""
    alpha = 1-np.exp(-rc.SLOT_S/.5)
    filtered = power[0].copy() if initial is None else initial.copy()
    row = np.arange(power.shape[1])
    serving = filtered.argmax(1)
    pending = serving.copy()
    duration = np.zeros(len(row),np.int32)
    cells = np.empty(power.shape[:2], np.uint8)
    for t,now in enumerate(power):
        filtered += alpha*(now-filtered)
        best = filtered.argmax(1)
        better = (best!=serving) & (filtered[row,best]>filtered[row,serving]*10**.3)
        duration = np.where(better, np.where(best==pending,duration+1,1),0)
        pending = best
        switch = duration>=192
        serving[switch] = best[switch]
        cells[t] = serving
    return cells


def channel_power(paths, steps, check=False):
    # Form H(f,t) from complex Sionna CIRs. Avoid a large path x tone GPU allocation.
    a,tau = paths.cir(sampling_frequency=1/rc.SLOT_S, num_time_steps=steps,
                      normalize_delays=False,out_type='numpy')
    coeff = a[:,0,:,0,:,:]
    phase = np.exp((-2j*np.pi)*tau[...,None]*FREQ)
    h = np.einsum('ucpt,ucpf->tucf',coeff,phase,optimize=False)
    if check:
        import mitsuba as mi
        ref=paths.cfr(mi.Float(FREQ),num_time_steps=2,sampling_frequency=1/rc.SLOT_S,
                      normalize_delays=False,normalize=False,out_type='numpy')
        np.testing.assert_allclose(h[:2],ref[:,0,:,0].transpose(2,0,1,3),rtol=.002,atol=1e-8)
        print('CIR matches Sionna CFR',h.shape,flush=True)
    # Per-tone SINR uses full-band-equivalent powers for equal spectral densities.
    return np.square(np.abs(h))*POWER


def strongest(paths):
    valid=paths.valid.numpy()
    codes=paths.interactions.numpy()
    vertices=paths.vertices.numpy()
    re,im=paths.a
    strength=(re.numpy()**2+im.numpy()**2)[:,0,:,0]
    ids=np.argmax(np.where(valid,strength,-1),axis=-1)
    lines=[]
    for u,cell in np.ndindex(ids.shape):
        m=ids[u,cell]
        if not valid[u,cell,m]:
            lines.append(None)
        else:
            mask=codes[:,u,cell,m]!=0
            lines.append([project(v) for v in vertices[mask,u,cell,m]])
    return lines


def generate():
    import mitsuba as mi
    import sionna.rt as rt
    if CACHE.exists():
        raise FileExistsError(CACHE)
    origin,velocity=walk()
    scene=rt.load_scene_from_string(xml(),merge_shapes=False)
    scene.frequency=rc.CARRIER
    scene.bandwidth=rc.TONES*rc.SPACING
    scene.tx_array=scene.rx_array=rt.PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    for c,site in enumerate(SITES):
        scene.add(rt.Transmitter(name=f'bs{c}',position=site.tolist(),power_dbm=rc.TX_DBM))
    for i,point in enumerate(origin):
        scene.add(rt.Receiver(name=f'u{i}',position=point.tolist()))
    solver=rt.PathSolver()
    powers=np.empty((SLOTS,USERS,3),np.float32)
    reuse=np.empty_like(powers)
    isolated=np.empty_like(powers)
    rays=[]
    for start in range(0,SLOTS,rc.BLOCK):
        rc.place(scene,origin+velocity*(start*rc.SLOT_S),velocity)
        paths=solver(scene,max_depth=3,samples_per_src=50000,max_num_paths_per_src=150000,
                     los=True,specular_reflection=True,diffraction=True,refraction=False,
                     diffuse_reflection=False,seed=42)
        stop=min(SLOTS,start+rc.BLOCK)
        p=channel_power(paths,stop-start,check=start==0)
        rays.append(strongest(paths))
        powers[start:stop]=p.mean(-1)
        for c in range(3):
            useful=p[:,:,c]
            other=p[:,:,(c+1)%3]+p[:,:,(c+2)%3]
            reuse[start:stop,:,c]=equivalent(useful,other)
            isolated[start:stop,:,c]=equivalent(useful,0.)
        if start%2048==0:
            print(mi.variant(),start,SLOTS,flush=True)
    assert np.isfinite(reuse).all() and np.isfinite(powers).all()
    cells=associate(powers)
    loads=np.stack([(cells==i).sum(1) for i in range(3)],axis=1)
    if loads.min()==0:
        raise ValueError('Empty cell incompatible with all-sites-active assumption')
    print('Assignments',loads.min(0),loads.max(0),'handovers',np.count_nonzero(np.diff(cells,axis=0)))
    with CACHE.open('xb') as f:
        np.savez_compressed(f,sites=SITES,origin=origin,velocity=velocity,
                            powers=powers,cells=cells,reuse=reuse,isolated=isolated,
                            rays=json.dumps(rays),geometry=xml(),block=rc.BLOCK,slot=rc.SLOT_S,
                            noise=NOISE, tx_watts=POWER,frequency=rc.CARRIER,tones=rc.TONES)


if __name__=='__main__':
    generate()
