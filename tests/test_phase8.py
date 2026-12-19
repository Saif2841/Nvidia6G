import csv
import unittest
import numpy as np

from phases.paths import PHASE08
from phases.phase08.simulation import (ARRAY, CHANNEL, MODES, SLOTS, USERS, BS, SHAPE, group, pilots,
                    snapshot, transmit, walk)
from phases.phase07.simulation import precoders, powers
from phases.phase03.junction_render import project, WIDTH, HEIGHT


class MassiveMIMO(unittest.TestCase):
    def test_array_and_routes(self):
        self.assertEqual(ARRAY.shape,(3,64))
        rings = ARRAY.reshape(3,4,16)
        np.testing.assert_allclose(np.linalg.norm(rings-np.roll(rings,1,axis=2),axis=0),.5)
        np.testing.assert_allclose(np.diff(rings[2],axis=0),.5)
        start,v = walk()
        self.assertEqual(start.shape,(100,3))
        self.assertTrue((np.linalg.norm(v,axis=1)>0).all())
        for t in (0,5,10,15,20):
            p = start+t*v
            self.assertEqual(len(np.unique(p,axis=0)),100)
            frame = np.array(list(map(project,p)))
            self.assertTrue(((frame>0)&(frame<[WIDTH,HEIGHT])).all())

    def test_group_membership_and_spatial_diversity(self):
        cells = np.arange(USERS)%3
        logits = -np.arange(USERS)
        corr = np.eye(USERS)
        corr[np.arange(3),np.arange(3)+3] = 1
        chosen = group(logits,cells,corr,8)
        np.testing.assert_array_equal(chosen[:,0],BS)
        np.testing.assert_array_equal(chosen[:,1],BS+6)
        self.assertEqual(np.unique(chosen).size,24)
        for c in BS:
            self.assertTrue(np.all(cells[chosen[c]]==c))
        with self.assertRaises(ValueError):
            group(logits,cells,corr,34)

    def test_all_interferers_and_site_budgets(self):
        rng = np.random.default_rng(81)
        def block():
            return rng.normal(size=(3,12,24,64))
        h = (block()+1j*block())*1e-5
        watts = np.array([1.,10**.5,10.])*.001
        for mode in ['mu','mrt']:
            w = precoders(h,watts,mode)
            self.assertEqual(w.shape,(3,12,8,64))
            norms = (np.abs(w)**2).sum(-1)
            np.testing.assert_allclose(norms,np.broadcast_to(watts[:,None,None]/8,norms.shape))
            actual = np.stack(powers(h,w))
            expected = np.zeros_like(actual)
            for u in range(24):
                for j in range(24):
                    c,s = divmod(j,8)
                    group_id = 0 if j==u else 1 if c==u//8 else 2
                    expected[group_id,u] += np.abs(np.sum(h[c,:,u]*w[c,:,s],axis=1))**2
            np.testing.assert_allclose(expected,actual,atol=1e-28,rtol=1e-7)

    @unittest.skipUnless(CHANNEL.exists(),'Generate phase 8 channels first')
    def test_rt_projection(self):
        cache = np.load(CHANNEL,mmap_mode='r')
        self.assertEqual(cache.shape,SHAPE)
        cells,pilot,_ = pilots(cache[:1])
        h,corr = snapshot(cache[0],cells[0])
        self.assertEqual(h.shape,(3,12,100,64))
        self.assertTrue(np.isfinite(pilot).all())
        np.testing.assert_allclose(corr,corr.T,atol=1e-6)
        users = group(pilot[0],cells[0],corr,8)
        db,power,shares,beams = transmit(h,users,np.full(3,.01),'massive')
        self.assertEqual(db.shape,(24,))
        self.assertTrue(np.isfinite(db).all() and (power>=0).all())
        np.testing.assert_allclose(shares.sum(1),1)
        np.testing.assert_allclose(beams.max(-1),1)

    @unittest.skipUnless((PHASE08 / 'results/phase8_metrics.csv').exists(),'Run the paired evaluation first')
    def test_matched_modes(self):
        with open(PHASE08 / 'results/phase8_metrics.csv',newline='') as f:
            metrics = {r['mode']:r for r in csv.DictReader(f)}
        budget = None
        for mode in MODES:
            layers = 2 if mode=='pair' else 8
            data = np.loadtxt(PHASE08 / f'results/phase8_{mode}.csv',delimiter=',',skiprows=1)
            slots = data.reshape(SLOTS,3,layers,13)
            self.assertEqual(data.shape,(SLOTS*3*layers,13))
            if budget is None:
                budget = slots[:,:,0,4].copy()
            np.testing.assert_array_equal(slots[:,:,:,4],np.repeat(budget[:,:,None],layers,axis=2))
            np.testing.assert_allclose(slots[:,:,:,5].sum(2),10**(budget/10),atol=1e-7)
            users = np.sort(slots[:,:,:,3].reshape(SLOTS,-1),axis=1)
            self.assertTrue(np.all(np.diff(users,axis=1)>0))
            self.assertEqual(len(np.unique(data[data[:,-1]>0,3])),100)
            row = metrics[mode]
            self.assertAlmostEqual(data[:,-1].sum()/20e6,float(row['mbps']))
            self.assertAlmostEqual(1-data[:,-2].mean(),float(row['tbler']))
            self.assertAlmostEqual(data[:,5].sum()/1e6,float(row['rf_energy_j']),places=7)
            self.assertAlmostEqual(slots[:,:,:,-2].all((1,2)).mean(),float(row['all_streams_ok']))
