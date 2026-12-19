import csv
import itertools
import unittest

import numpy as np

from phases.paths import PHASE06
from phases.phase04.radio import NOISE
from phases.phase06.simulation import MODES, choose, combine, receive, scores, utility
from phases.phase06.radio import ARRAY, AZ, BOOK, CHANNEL, SHAPE, TX, steering


class Beamforming(unittest.TestCase):
    def test_array_and_codebook(self):
        np.testing.assert_allclose(np.linalg.norm(ARRAY-np.roll(ARRAY,1,axis=1),axis=0),.5)
        np.testing.assert_allclose((abs(BOOK)**2).sum(1),1,atol=1e-6)
        power = abs(steering(AZ)@BOOK.T)**2
        np.testing.assert_array_equal(power.argmax(1),np.arange(len(AZ)))
        np.testing.assert_allclose(power.max(1),TX,rtol=1e-6)

    def test_mrc_and_null(self):
        # Desired spatial vector [1,1], interfering vector [1,-1].
        h = np.zeros((1,3,2,2,TX),complex)
        h[0,0,:,:,0] = [1,1]
        h[0,1,:,:,0] = [1,-1]
        watts = np.full(3,NOISE)
        _,w,_,_ = choose(None,watts,'single')
        sinr,p = receive(h,np.array([0]),w,watts)
        self.assertAlmostEqual(sinr[0],10*np.log10(2))
        self.assertLess(p[0,1],NOISE*1e-10)
        _,p = receive(h*0,np.array([0]),w,watts)
        self.assertTrue((p==0).all())
        np.testing.assert_allclose(np.linalg.norm(combine(h[...,0]),axis=-1),1)

    def test_joint_search_matches_direct_combinations(self):
        rng = np.random.default_rng(18)
        def sample():
            return rng.normal(size=(3,3,4,2,TX))
        h = (sample()+1j*sample())*2e-6
        watts = np.array([.001,.003,.01])
        book = BOOK[[1,4,9]]
        g = np.einsum('ucfra,ba->ucfrb',h,book)*np.sqrt(watts)[None,:,None,None,None]
        values = scores(g)
        for idx in itertools.product(range(3),repeat=3):
            db,_ = receive(h,np.arange(3),book[list(idx)],watts)
            direct = utility(np.log2(1+10**(db/10))).sum()
            self.assertAlmostEqual(values[idx],direct,places=7)
        joint,w,gain,changes = choose(h,watts,'joint')
        local,_,_,_ = choose(h,watts,'local')
        self.assertGreaterEqual(gain,0.)
        self.assertEqual(changes,(joint!=local).sum())
        np.testing.assert_array_equal(w,BOOK[joint])

    @unittest.skipUnless(CHANNEL.exists(),'Generate the phase 6 RT cache first')
    def test_user30_counterfactual(self):
        channels = np.load(CHANNEL,mmap_mode='r')
        self.assertEqual(channels.shape,SHAPE)
        h = channels[8371][[0,29,7]]
        watts = 10**((np.array([5,5,0])-30)/10)
        for mode,angles,expected in [('local',[180,60,120],3.73),('joint',[210,60,150],15.01)]:
            idx,w,_,_ = choose(h,watts,mode)
            np.testing.assert_array_equal(AZ[idx],angles)
            db,_ = receive(h,np.arange(3),w,watts)
            self.assertAlmostEqual(db[1],expected,delta=.01)

    @unittest.skipUnless((PHASE06 / 'results/phase6_metrics.csv').exists(),'Evaluate phase 6 first')
    def test_reported_results(self):
        with open(PHASE06 / 'results/phase6_metrics.csv',newline='') as f:
            metrics = {row['policy']:row for row in csv.DictReader(f)}
        self.assertEqual(set(metrics),set(MODES))
        for mode,row in metrics.items():
            data = np.genfromtxt(PHASE06 / f'results/phase6_{mode}.csv',delimiter=',',skip_header=1)
            self.assertEqual(data.shape,(60000,9))
            np.testing.assert_array_equal(data[:,0],np.repeat(np.arange(20000),3))
            self.assertAlmostEqual(data[:,-1].sum()/20e6,float(row['mbps']))
            self.assertAlmostEqual(1-data[:,-2].mean(),float(row['tbler']))
            self.assertAlmostEqual(data[:,5].mean(),float(row['scheduled_sinr_db']),places=6)
            self.assertAlmostEqual((10**((data[:,3]-30)/10)).sum()/1000,float(row['rf_energy_j']))
            if mode=='single':
                self.assertTrue(np.isnan(data[:,4]).all())
            else:
                self.assertTrue(np.isin(data[:,4],AZ).all())
