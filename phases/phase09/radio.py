"""Estimated-CSI digital beamforming and link calibration for Phase 9."""
import numpy as np
from phases.paths import PHASE09
from phases.phase04.radio import NOISE,equivalent
from phases.phase07.simulation import normalize,receivers
from phases.phase08.simulation import pilots, CHANNEL, SHAPE, ROWS, USERS, HOLD

TRACE = PHASE09 / 'data/phase9_reference.npz'
CALIB = PHASE09 / 'data/phase9_calibration.npz'
CAP = np.array([2,5,8])
DBM = np.array([0,5,10])
QUALITY = np.array([-24,-18,-12])
BS = np.arange(3)


def electrical(actions,streams):
    """Illustrative site draw in W including 64 enabled RF chains when active."""
    return np.where(streams>0, 7+64*.14+1.8*streams+10**((DBM[actions]-30)/10)/.32,3.)


def estimate(raw,cells,nmse,seed):
    # Local receive combining is ideal. Imperfect feedback is on effective TX CSI.
    rx = receivers(raw[ROWS,cells])
    real = np.einsum('ufr,usfra->sfua',rx.conj(),raw)
    if nmse is None:
        return real,real,np.zeros(real.shape[:3])
    var = (abs(real)**2).mean(-1)*10**(nmse/10)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(real.shape+(2,),dtype='f').view('complex64')[...,0]
    return real,real+noise*np.sqrt(var[...,None]*.5),var


def link(real,estimate,var,users,sites,actions):
    """RZF planned with estimated CSI. True channels are used only at reception."""
    loads = np.bincount(sites,minlength=3)
    tx = 10**((DBM[actions]-30)/10)*(loads>0)
    k = len(users)
    if not k:
        return np.zeros(0),np.zeros(0),np.zeros((3,64))
    est = estimate[:,:,users,:].astype('complex128')
    truth = real[:,:,users,:]
    err = var[:,:,users]
    adj = est.conj().swapaxes(-1,-2)
    gram = est @ adj
    alpha = NOISE*np.maximum(loads,1)/np.maximum(tx,1e-9)
    gram += (alpha[:,None,None,None]+err.sum(2)[:,:,None,None])*np.eye(k)
    # Solve for local streams only. Pad unused columns, never radiate them.
    width = loads.max()
    targets = np.zeros((3,1,k,width))
    stream = np.arange(k)-np.repeat(np.cumsum(loads)-loads,loads)
    targets[sites,0,np.arange(k),stream] = 1
    w = normalize((adj@np.linalg.solve(gram,targets)).swapaxes(-1,-2))
    w *= (np.arange(width)<loads[:,None])[:,None,:,None]
    per = tx/np.maximum(loads,1)
    w *= np.sqrt(per)[:,None,None,None]
    panel = (abs(w)**2).sum(2).mean(1)
    def response(h):
        p = abs(h@w.swapaxes(-1,-2))**2
        wanted = p[sites,:,np.arange(k),stream].copy()
        p[sites,:,np.arange(k),stream] = 0
        return wanted,p.sum((0,3)).T
    want,leak = response(est)
    # Expected residual power from each unintended stream, based on error variance.
    residual = np.einsum('sfk,s->kf',err,tx)-err[sites,:,np.arange(k)]*per[sites,None]
    reported = equivalent(want,leak+np.maximum(residual,0))
    actual = equivalent(*response(truth))
    return reported,actual,panel


def calibrate():
    from phases.phase03.junction_live import policy_tables
    from phases.phase05.simulation import bins
    cache = np.load(CHANNEL,mmap_mode='r')
    assert cache.shape==SHAPE
    if not TRACE.exists():
        cells,pilot,_=pilots(cache)
        np.savez(TRACE,cells=cells.astype('u1'),pilot=pilot)
    with np.load(TRACE) as d:
        cells=d['cells'].astype(int)
    _,_,mcs,err,payload = policy_tables()
    mcs,err,payload=[v.numpy() for v in (mcs,err,payload)]
    rng=np.random.default_rng(903)
    rates=np.zeros((len(QUALITY),len(CAP),80,3))
    for j,i in enumerate(np.arange(0,2000,25)):
        cell=cells[i*HOLD]
        groups=np.array([rng.choice(np.flatnonzero(cell==c),8,replace=False) for c in BS])
        for q,level in enumerate(QUALITY):
            state=estimate(cache[i],cell,level,19000+i)
            for a,cap in enumerate(CAP):
                pred,db,_=link(*state,groups[:,:cap].ravel(),np.repeat(BS,cap),np.full(3,a))
                idx=mcs[bins(pred)]
                bits=payload[idx]*(1-err[bins(db),idx])
                rates[q,a,j]=bits.reshape(3,cap).mean(1)
        if j%20==0:
            print('Calibration snapshot',j,flush=True)
    if not np.isfinite(rates).all():
        raise ArithmeticError('Invalid link table')
    print('Expected bits per stream',rates.mean((2,3)),flush=True)
    np.savez(CALIB,rates=rates)


if __name__=='__main__':
    calibrate()
