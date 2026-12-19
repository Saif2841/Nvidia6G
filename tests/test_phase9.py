import csv
import unittest
import numpy as np
import torch

from phases.paths import PHASE09
from phases.phase09.radio import estimate,link,electrical,CAP,DBM
from phases.phase09.mappo import INPUT,CHECKPOINT,observations,reserve
from phases.phase05.mappo import mlp
from phases.phase09.simulation import Queues,traffic,DATES,BITS,KIND,USERS,SLOTS,MODES


class NativeNetwork(unittest.TestCase):
    def test_deadlines_fragmentation_and_retry(self):
        arrivals=np.zeros((10,USERS),bool)
        arrivals[:2,0]=True
        q=Queues(arrivals)
        for t in range(9):
            q.begin(t)
            ok,drop=q.finish(np.array([0]),np.array([800 if t==0 else 1200 if t==8 else 0]))
            self.assertEqual(bool(drop[0]),t==7)
            self.assertEqual(bool(ok[0]),t==8)
            if t==7:
                self.assertEqual(q.left[0],BITS[0])
                self.assertEqual(q.born[0],1)
        self.assertFalse(q.count.any())

    def test_service_mix_and_drain(self):
        a=traffic()
        np.testing.assert_array_equal(a,traffic())
        self.assertTrue(a.any(0).all())
        t,u=np.nonzero(a)
        self.assertTrue((t+DATES[u]<=SLOTS).all())
        self.assertGreater(a[6000:9000].sum(),2*a[:3000].sum())

    def test_energy_and_masking(self):
        actions=np.arange(3)
        np.testing.assert_allclose(electrical(actions,np.zeros(3)),3.)
        self.assertTrue((np.diff(electrical(actions,CAP))>0).all())
        np.testing.assert_allclose(reserve(actions,CAP),0.)
        r=link(None,None,None,np.array([],int),np.array([],int),actions)
        self.assertFalse(r[2].any())

    def test_estimator_and_rzf(self):
        rng=np.random.default_rng(71)
        def draw():
            return rng.normal(size=(100,3,3,2,64)).astype('f')
        h=(draw()+1j*draw())*1e-5
        cells=np.arange(100)%3
        perfect=estimate(h,cells,None,1)
        noisy=estimate(h,cells,-12,1)
        self.assertAlmostEqual(10*np.log10(np.mean(abs(noisy[1]-noisy[0])**2)/np.mean(abs(noisy[0])**2)),-12,delta=.1)
        sites=np.repeat(np.arange(3),[3,0,6])
        users=np.array([0,3,6,2,5,8,11,14,17])
        actions=np.array([1,0,2])
        for model in (perfect,noisy):
            pred,actual,power=link(*model,users,sites,actions)
            np.testing.assert_allclose(power.sum(1),10**((DBM[actions]-30)/10)*[1,0,1])
            if model is perfect:
                np.testing.assert_allclose(pred,actual)
            else:
                self.assertGreater(np.abs(pred-actual).mean(),.01)
                # Changing the hidden truth cannot alter the planned link or transmit weights.
                estimate2,actual2,power2=link(model[0]*0,model[1],model[2],users,sites,actions)
                np.testing.assert_allclose(estimate2,pred)
                np.testing.assert_allclose(power2,power)
                self.assertTrue((actual2<actual).all())

    @unittest.skipUnless(CHECKPOINT.exists(),'Train MAPPO first')
    def test_ctde(self):
        ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
        actor,critic=mlp(INPUT,3),mlp(INPUT*3,1)
        actor.load_state_dict(ck['actor'])
        critic.load_state_dict(ck['critic'])
        self.assertGreater(ck['step'],0)
        z=np.zeros(3)
        light=observations(z+1,z+1200,z+.05,z,z,z-24,z)
        heavy=observations(z+24,z+120000,z+.99,z+10,z+8,z-12,z+.2)
        x=torch.from_numpy(np.stack([light,heavy]))
        self.assertEqual(critic(x.flatten(1)).shape,(2,1))
        decisions=actor(x).argmax(-1)
        self.assertTrue((decisions[0]<decisions[1]).all())

    @unittest.skipUnless((PHASE09 / 'data/phase9_data.json').exists(),'Evaluate phase 9 first')
    def test_end_to_end_accounting(self):
        a=traffic()
        with open(PHASE09 / 'results/phase9_metrics.csv',newline='') as f:
            rows=list(csv.DictReader(f))
        for mode in MODES:
            rows_m=[r for r in rows if r['mode']==mode]
            self.assertEqual(len(rows_m),4)
            for i,r in enumerate(rows_m[1:]):
                n=int(a[:,KIND==i].sum())
                self.assertEqual(n,int(r['on_time'])+int(r['expired']))
                self.assertLessEqual(int(r['p95_ms']),DATES[i])
            stats=rows_m[0]
            data=np.loadtxt(PHASE09 / f'results/phase9_{mode}.csv',delimiter=',',skiprows=1,usecols=range(3,17))
            self.assertEqual(len(data),SLOTS)
            self.assertAlmostEqual(data[:,-2].sum()/1000,float(stats['energy_j']))
            self.assertAlmostEqual(data[:,-1].sum()/1000,float(stats['rf_j']))
            self.assertAlmostEqual(data[:,5].sum()/1e6/float(stats['energy_j']),float(stats['mbit_per_j']))
            self.assertTrue((data[:,3]<=CAP[data[:,:3].astype(int)].sum(1)).all())
            if mode=='fixed':
                self.assertTrue((data[:,:3]==2).all())
            else:
                self.assertEqual(set(data[:,:3].ravel()),{0,1,2})
