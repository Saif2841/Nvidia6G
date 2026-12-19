import csv
import unittest

import numpy as np

from phases.paths import PHASE05, PHASE06, PHASE07
from phases.phase07.simulation import (MODES, CHANNEL, receivers, schedule, precoders,
                    powers, radio_step)


class MultiUser(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(70)
        def sample():
            return rng.normal(size=(3,12,6,8))
        self.h = (sample()+1j*sample())*1e-5
        self.watts = np.array([.001,.003,.010])

    def test_receive_combiner(self):
        h = self.h[:,:,:2].copy()
        h[0,0] = 0
        h[1,0,0] = 0
        v = receivers(h)
        np.testing.assert_allclose(np.linalg.norm(v,axis=-1),1)
        gain = np.linalg.norm(np.einsum('sfr,sfra->sfa',v.conj(),h),axis=-1)
        np.testing.assert_allclose(gain,np.linalg.svd(h,compute_uv=False)[...,0],atol=1e-15)

    def test_separation_and_distinct_partners(self):
        # Second-highest score duplicates the primary's spatial direction.
        h = np.tile(np.eye(8)[[0,0,1]][:,None,:],(3,12,1))
        cells = np.repeat(np.arange(3),3)
        logits = np.tile([3,2,1],3)
        result = schedule(logits,cells,h,2)
        np.testing.assert_array_equal(result,[[0,2],[3,5],[6,8]])
        np.testing.assert_array_equal(schedule(logits,cells,h,1),result[:,:1])
        with self.assertRaises(ValueError):
            schedule(logits[:7],cells[:7],h[:7],2)

    def test_exact_site_budget_and_direct_leakage_sum(self):
        for mode in MODES:
            l = 1 if mode=='su' else 2
            h = self.h[:,:,:3*l]
            w = precoders(h,self.watts,mode)
            actual = (abs(w)**2).sum(-1)
            np.testing.assert_allclose(actual,np.broadcast_to(self.watts[:,None,None]/l,actual.shape))
            result = np.stack(powers(h,w))
            reference = np.zeros_like(result)
            for i in range(3*l):
                for j in range(3*l):
                    site,stream = divmod(j,l)
                    group = 0 if i==j else 1 if i//l==site else 2
                    for band in range(h.shape[1]):
                        reference[group,i,band] += abs(h[site,band,i] @ w[site,band,stream])**2
            np.testing.assert_allclose(reference,result,atol=1e-28,rtol=1e-9)

    def test_leakage_suppression_and_singular_cases(self):
        def leakage(mode):
            w = precoders(self.h,self.watts,mode)
            _,intra,inter = powers(self.h,w)
            return (intra+inter).sum()
        self.assertLess(leakage('mu'),leakage('mrt'))
        for h in (self.h*0,np.ones_like(self.h)*1e-5):
            weights = precoders(h,self.watts,'mu')
            self.assertTrue(np.isfinite(weights).all())
            self.assertTrue(np.isfinite(np.stack(powers(h,weights))).all())

    @unittest.skipUnless(CHANNEL.exists(),'Regenerate phase 6 channels before testing')
    def test_first_slot_real_channels(self):
        import json
        from phases.phase06.simulation import unpack
        from phases.phase03.junction_live import policy_tables
        import torch
        d = json.loads((PHASE05 / 'data/phase5_data.json').read_text(encoding='ascii'))
        h = np.load(CHANNEL,mmap_mode='r')[0]
        serving = unpack(d,'cell','u1')[:30].astype(int)
        pilot = unpack(d,'reuse')[:30]
        obs = np.column_stack((pilot.astype(float)/15,np.full(30,np.log(1.001)),np.zeros((30,2))))
        model = policy_tables()[0].double()
        with torch.inference_mode():
            logits = model.score(model.encoder(torch.from_numpy(obs))).flatten().numpy()
        tx = 10**((np.array([0,0,5])-30)/10)
        for mode,db in [('mu',48.43114),('mrt',6.98816)]:
            a,sinr,_,pattern = radio_step(h,serving,logits,tx,mode)
            np.testing.assert_array_equal(a+1,[23,18,19,16,10,9])
            self.assertAlmostEqual(sinr[-1],db,delta=.01)
            np.testing.assert_allclose(pattern.max(-1),1)

    @unittest.skipUnless((PHASE07 / 'results/phase7_metrics.csv').exists(),'Run phase 7 first')
    def test_metrics_and_all_paired_slots(self):
        with open(PHASE07 / 'results/phase7_metrics.csv',newline='') as f:
            stats = {r['mode']:r for r in csv.DictReader(f)}
        budget = np.loadtxt(PHASE06 / 'results/phase6_joint.csv',delimiter=',',skiprows=1,usecols=3).reshape(-1,3)
        for mode in MODES:
            layers = 1 if mode=='su' else 2
            row = stats[mode]
            data = np.loadtxt(PHASE07 / f'results/phase7_{mode}.csv',delimiter=',',skiprows=1)
            slots = data.reshape(20000,3,layers,13)
            np.testing.assert_array_equal(slots[:,:,:,4],np.repeat(budget[:,:,None],layers,axis=2))
            np.testing.assert_allclose(slots[:,:,:,5].sum(2),10**(budget/10),atol=1e-6)
            users = np.sort(slots[:,:,:,3].reshape(20000,-1),axis=1)
            self.assertTrue(np.all(np.diff(users,axis=1)>0))
            self.assertAlmostEqual(data[:,-1].sum()/20e6,float(row['mbps']))
            self.assertAlmostEqual(1-data[:,-2].mean(),float(row['tbler']))
            self.assertAlmostEqual(data[:,5].sum()/1e6,float(row['rf_energy_j']),places=7)
            self.assertAlmostEqual(slots[:,:,:,-2].all((1,2)).mean(),float(row['all_streams_ok']))
