"""Shared MAPPO actor with centralized training in a calibrated packet simulator."""
import csv
import numpy as np
import torch
from torch.distributions import Categorical

from phases.paths import PHASE09
from phases.phase05.mappo import mlp,update
from phases.phase09.radio import CAP,QUALITY,CALIB,electrical

CHECKPOINT = PHASE09 / 'models/phase9_mappo.pt'
NAMES=('Gaming','Video','Web')
SIZE=np.array([1200,6000,4000])
LIMIT=np.array([8,40,100])
INPUT=9


def observations(count,queued,urgency,critical,video,quality,loss):
    """Same normalization in training and full radio evaluation. Last axis = site."""
    return np.stack((count/8,queued/48000,urgency,critical/4,video/8,(quality+24)/12,
                     loss,np.roll(count,1,-1)/8,np.roll(count,-1,-1)/8),axis=-1).clip(0,4).astype('f')


@torch.no_grad()
def rollout(actor,critic,rate,seed,batch,validate=False):
    rng=np.random.default_rng(seed)
    n=batch*3
    length=96
    kind=np.arange(33)%3
    limit=LIMIT[kind]
    size=SIZE[kind]
    # Training has independent traffic bursts on each site and shared CSI regimes.
    prob=rng.uniform(.012,.26,(3,n,1))
    arrival=rng.random((length,n,len(kind)))<np.repeat(prob,32,0)
    count=arrival.cumsum(0)
    times=np.sort(np.where(arrival,np.arange(length)[:,None,None],length),axis=0)
    times=np.concatenate((times,np.full_like(times[:1],length)))
    quality=np.repeat(rng.integers(3,size=(3,batch,1)),32,0).repeat(3,2).reshape(length,n)
    done=np.zeros_like(count[0])
    remain=np.broadcast_to(size,done.shape).astype(float).copy()
    loss=np.zeros(n)
    rows=np.arange(n)[:,None]
    col=np.arange(len(kind))
    steps=[]
    for t in range(length):
        active=count[t]>done
        age=np.where(active,t-times[done,rows,col]+1,0)
        urg=age/limit
        q=quality[t]
        queued=(np.maximum(count[t]-done-1,0)*size+remain*active).sum(1)
        inputs=(active.sum(1),queued,urg.max(1),(urg>=.65).sum(1),
                active[:,kind==1].sum(1),QUALITY[q],loss)
        obs=torch.from_numpy(observations(*(x.reshape(batch,3) for x in inputs)))
        logits=actor(obs)
        dist=Categorical(logits=logits)
        action=logits.argmax(-1) if validate else dist.sample()
        a=action.numpy().ravel()
        ids=np.argsort(-(urg+.08*active+.08*(kind==0)*active),axis=1)[:,:8]
        serve=active[rows,ids] & (np.arange(8)<CAP[a,None])
        streams=serve.sum(1)
        # Sample measured service rates and model the occasional failed transport.
        rate_index=rng.integers(rate.shape[-1],size=(n,8))
        service=rate[q[:,None],a[:,None],rate_index]
        served=service*serve*(rng.random(service.shape)>.08)
        remain[rows,ids]-=served
        complete=remain<=0
        expired=(age>=limit)&~complete
        finished=complete|expired
        done+=finished
        remain=np.where(finished,size,remain)
        loss=.9*loss+.1*np.divide((serve&(served==0)).sum(1),np.maximum(streams,1))
        watts=electrical(a,streams)
        # Charge for provisioned baseband capacity even if a site has spare slots.
        watts+=reserve(a,streams)
        reward=(complete*(size/6000+.3)).sum(1)-4*expired.sum(1)
        reward-=.29*(active&~finished).sum(1)+.32*(urg**2).sum(1)+.165*watts
        team=torch.tensor(reward.reshape(batch,3).mean(1),dtype=torch.float32)
        steps.append((obs,action,dist.log_prob(action),critic(obs.flatten(1)).squeeze(-1),team,
                      torch.tensor([complete.sum(),expired.sum(),watts.sum()])))
    return [torch.stack(x) for x in zip(*steps)]


def reserve(actions,streams):
    return .65*(CAP[actions]-streams)*(streams>0)


def train(updates=80):
    torch.manual_seed(901)
    torch.set_num_threads(1)
    actor,critic=mlp(INPUT,3),mlp(INPUT*3,1)
    opt=torch.optim.Adam([{'params':actor.parameters(),'lr':.001},
                          {'params':critic.parameters(),'lr':.002}],eps=1e-5)
    with np.load(CALIB) as d:
        rates=d['rates']
    train_rates=rates[:,:,:64].reshape(3,3,-1)
    valid_rates=rates[:,:,64:].reshape(3,3,-1)
    best=-np.inf
    with open(PHASE09 / 'results/phase9_learning.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['update','validation_reward','eco','balanced','boost'])
        for step in range(updates+1):
            if step:
                batch=rollout(actor,critic,train_rates,10000+step,24)
                update(actor,critic,opt,batch,.025-.022*step/updates)
            if step%5==0:
                val=rollout(actor,critic,valid_rates,21000,32,True)
                score=val[4].mean().item()
                hist=np.bincount(val[1].numpy().ravel(),minlength=3)
                writer.writerow([step,score,*hist])
                print(step,round(score,3),hist,flush=True)
                if step and score>best:
                    best=score
                    torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),
                                    step=step,seed=901,score=score),CHECKPOINT)


if __name__=='__main__':
    train()
