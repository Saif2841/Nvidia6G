"""MAPPO power control over a frozen proportional-utility PPO user scheduler."""
import csv
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from phases.paths import PHASE05
from phases.phase03.junction_live import policy_tables
from phases.phase02.downlink import DATA_RE
from phases.phase04.radio import NOISE
from phases.phase05.radio import TRAIN

DBM = (0., 5., 10.)
SCALE = torch.tensor([10**((x-10)/10) for x in DBM])
INPUT = 9
CHECKPOINT = PHASE05 / 'models/phase5_mappo.pt'


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 48),nn.Tanh(),nn.Linear(48,32),
                         nn.Tanh(),nn.Linear(32,outputs))


def ratio(p, cells):
    """Per-tone signal and interference at the receivers. Shapes B x U x 3 x F."""
    b=torch.arange(len(p))[:,None]
    u=torch.arange(p.size(1))
    return p[b,u,cells], p[b,u,(cells+1)%3]+p[b,u,(cells+2)%3]


def sinr(p,cells):
    sig,inter=ratio(p,cells)
    return 10*torch.log10(torch.expm1(torch.log1p(sig/(inter+NOISE)).mean(-1)).clamp_min(1e-12))


def messages(ref,avg,margin,links):
    # links[b,r,s] is full-power received power at scheduled receiver r from site s.
    # Reports shared with each neighbor: pilot SINR and fractional interference.
    diag=torch.eye(3,dtype=torch.bool)
    other=links.masked_fill(diag,0.)
    share=other/(other.sum(-1,keepdim=True)+NOISE)
    values=[ref.clamp(-30,30)/10,torch.log(avg+.001)/4,margin/4]
    i=torch.arange(3)
    for j in ((i+1)%3,(i+2)%3):
        values.extend((ref[:,j].clamp(-30,30)/10, share[:,j,i],share[:,i,j]))
    return torch.stack(values,-1)


class TrainingBatch:
    def __init__(self,power,cells,tables):
        self.p=power
        self.c=cells.long()
        self.b=torch.arange(len(power))[:,None]
        self.ids=torch.arange(3)
        self.scheduler,_,self.mcs,self.err,self.payload=tables
        self.scheduler.requires_grad_(False)
        self.ref=sinr(power.flatten(0,1),self.c.flatten(0,1)).reshape(self.c.shape)
        self.mask=self.c.unsqueeze(2)==self.ids[:,None]
        self.load=self.mask.sum(-1).gather(2,self.c)
        assert self.mask.any(-1).all()

    def reset(self,rows):
        self.rows=rows
        self.r=torch.arange(len(rows))[:,None]
        self.avg=torch.ones(len(rows),self.c.size(-1))
        self.age,self.fb,self.margin=[torch.zeros_like(self.avg) for _ in range(3)]

    def schedule(self,t):
        ref=self.ref[self.rows,t]
        s=torch.stack((ref/15,torch.log(self.avg+.001),self.fb,
                       self.age/self.load[self.rows,t]),-1)
        logits=self.scheduler.score(self.scheduler.encoder(s)).squeeze(-1)
        a=logits[:,None,:].masked_fill(~self.mask[self.rows,t],-torch.inf).argmax(-1)
        self.a=a
        self.links=self.p[self.rows[:,None],t,a]
        self.base_inter=ratio(self.links,self.ids.expand(len(a),3))[1].mean(-1)
        return messages(ref[self.r,a],self.avg[self.r,a],self.margin[self.r,a],
                        self.links.mean(-1))

    def advance(self,action,draw):
        r,a=self.r,self.a
        scale=SCALE[action]
        received=self.links*scale[:,None,:,None]
        serving=self.ids.expand(len(a),3)
        db=sinr(received,serving)
        def grid(x):
            return ((x+15)*10+.5).long().clamp(0,500)
        mcs=self.mcs[grid(db-self.margin[r,a])].long()
        fail=(draw[r,a]<self.err[grid(db),mcs]).float()
        bits=(1-fail)*self.payload[mcs]
        self.margin[r,a]=(self.margin[r,a]+.5*fail-.05).clamp(-8,8)
        self.age+=1
        self.age[r,a]=0
        self.fb[r,a]=1-2*fail
        self.avg*=.95
        added=.05*bits/DATA_RE
        fairness=torch.log1p(added/(self.avg[r,a]+.001))
        self.avg[r,a]+=added
        inter=ratio(received,serving)[1].mean(-1)
        exposure=inter/(self.base_inter+NOISE)
        # One shared reward for all agents. Fairness uses log goodput increments.
        utility=bits/2000+.9*fairness-1.1*fail-.16*scale-.22*exposure
        return utility.mean(-1),torch.stack((bits.sum(-1),fail.mean(-1),scale.mean(-1)),-1)


@torch.no_grad()
def rollout(env,actor,critic,rows,validation=False):
    env.reset(rows)
    n=len(rows)
    gen=torch.Generator().manual_seed(987) if validation else None
    steps=[]
    for t in range(env.c.shape[1]):
        obs=env.schedule(t)
        state=obs.flatten(1)
        logits=actor(obs)
        dist=Categorical(logits=logits)
        act=logits.argmax(-1) if validation else dist.sample()
        reward,stats=env.advance(act,torch.rand(n,env.c.shape[-1],generator=gen))
        steps.append((obs,act,dist.log_prob(act),critic(state).squeeze(-1),reward,stats))
    return [torch.stack(x) for x in zip(*steps)]


def update(actor,critic,opt,batch,entropy):
    obs,act,old,v,reward,_=batch
    adv=torch.empty_like(v)
    gae=next_v=0
    for t in reversed(range(len(v))):
        gae=reward[t]+.90*next_v-v[t]+.90*.8*gae
        adv[t]=gae
        next_v=v[t]
    target=(adv+v).flatten()
    adv=(adv.flatten()-adv.mean())/(adv.std()+1e-8)
    obs,act,old=(x.flatten(0,1) for x in (obs,act,old))
    for epoch in range(4):
        for i in torch.randperm(len(obs)).split(512):
            dist=Categorical(logits=actor(obs[i]))
            ratio=(dist.log_prob(act[i])-old[i]).exp()
            a=adv[i,None]
            policy=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
            value=critic(obs[i].flatten(1)).squeeze(-1)
            loss=policy+.25*(value-target[i]).square().mean()-entropy*dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()),.7)
            opt.step()


def train(updates=90):
    torch.set_num_threads(1)
    tables=policy_tables()
    torch.manual_seed(715)
    with np.load(TRAIN) as data:
        env=TrainingBatch(torch.from_numpy(data['power']),torch.from_numpy(data['cells']),tables)
        seeds=data['seeds'].tolist()
    assert len(seeds)==96
    actor,critic=mlp(INPUT,len(DBM)),mlp(3*INPUT,1)
    opt=torch.optim.Adam([{'params':actor.parameters(),'lr':.001},
                          {'params':critic.parameters(),'lr':.002}],eps=1e-5)
    best=-np.inf
    with open(PHASE05 / 'results/phase5_learning.csv','w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['update','validation_reward','mbps','tbler','power_ratio'])
        for step in range(updates+1):
            if step:
                batch=rollout(env,actor,critic,torch.randperm(80)[:32])
                update(actor,critic,opt,batch,.022-.018*step/updates)
            if step%5==0:
                val=rollout(env,actor,critic,torch.arange(80,96),True)
                score=val[4].mean().item()
                stats=val[-1].mean((0,1))
                row=[step,score,stats[0].item()/1000,*stats[1:].tolist()]
                print('Validation',np.round(row,4),flush=True)
                log.writerow(row)
                f.flush()
                if score>best and step:
                    best=score
                    torch.save({'actor':actor.state_dict(),'critic':critic.state_dict(),
                                'dbm':DBM,'update':step,'validation_reward':score,
                                'train_seeds':seeds[:80],'validation_seeds':seeds[80:]},CHECKPOINT)
    print('Best validation reward',best)


if __name__=='__main__':
    train()
