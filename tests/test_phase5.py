import csv
import unittest

import numpy as np
import torch

from phases.paths import PHASE05
from phases.phase05.simulation import effective
from phases.phase05.mappo import CHECKPOINT, DBM, INPUT, SCALE, TRAIN, messages, mlp, sinr
from phases.phase05.radio import EVAL
from phases.phase04.radio import NOISE, CACHE


class TestCooperation(unittest.TestCase):
    def test_power_units_and_interference(self):
        np.testing.assert_allclose(SCALE.numpy()*10,[1,np.sqrt(10),10],rtol=1e-6)
        p=np.full((3,3,120),NOISE)
        serving=np.arange(3)
        nominal=effective(p,serving,np.ones(3))
        reduced=effective(p,serving,np.array([.1,1.,1.]))
        self.assertAlmostEqual(reduced[0]-nominal[0],-10.)
        self.assertTrue((reduced[1:]>nominal[1:]).all())

    def test_messages_use_neighbor_exposure(self):
        ref=torch.tensor([[1.,3.,5.]])
        rx=torch.full((1,3,3),NOISE,dtype=torch.float64)
        rx[0,1,0]=4*NOISE
        local=messages(ref,torch.ones_like(ref),torch.zeros_like(ref),rx)
        self.assertEqual(tuple(local.shape),(1,3,INPUT))
        self.assertAlmostEqual(local[0,0,4].item(),4/6)
        self.assertAlmostEqual(local[0,0,5].item(),1/3)
        # Actor sharing is equivariant to a cyclic relabeling of the three sites.
        rotated=messages(ref.roll(1,1),torch.ones_like(ref),torch.zeros_like(ref),
                         rx.roll((1,1),(1,2)))
        torch.testing.assert_close(rotated,local.roll(1,1))

    @unittest.skipUnless(CHECKPOINT.exists() and TRAIN.exists(),'Train the model first')
    def test_ctde_and_splits(self):
        ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
        train,valid=set(ck['train_seeds']),set(ck['validation_seeds'])
        self.assertEqual((len(train),len(valid)),(80,16))
        self.assertFalse(train & valid)
        with np.load(TRAIN) as f:
            self.assertEqual(set(f['seeds']),train|valid)
        actor,critic=mlp(INPUT,len(DBM)),mlp(3*INPUT,1)
        actor.load_state_dict(ck['actor'])
        critic.load_state_dict(ck['critic'])
        x=torch.zeros(2,3,INPUT)
        self.assertEqual(tuple(actor(x).shape),(2,3,3))
        self.assertEqual(tuple(critic(x.flatten(1)).shape),(2,1))

    @unittest.skipUnless(EVAL.exists(),'Trace the test walk first')
    def test_training_and_evaluation_mapping(self):
        p=np.load(EVAL,mmap_mode='r')[::2000].copy()
        with np.load(CACHE) as f:
            cell=f['cells'][::2000].astype(int)
        scales=np.array([.1,np.sqrt(.1),1.],np.float32)
        expected=np.stack([effective(row,c,scales) for row,c in zip(p,cell)])
        actual=sinr(torch.from_numpy(p*scales[None,None,:,None]),torch.from_numpy(cell))
        np.testing.assert_allclose(expected,actual.numpy(),atol=2e-5)

    @unittest.skipUnless((PHASE05 / 'results/phase5_metrics.csv').exists(),'Run the paired evaluation first')
    def test_energy_and_reported_metrics(self):
        with open(PHASE05 / 'results/phase5_metrics.csv',newline='') as f:
            summary={r['policy']:r for r in csv.DictReader(f)}
        self.assertAlmostEqual(float(summary['matched']['rf_energy_j']),
                               float(summary['mappo']['rf_energy_j']))
        for key,row in summary.items():
            records=np.loadtxt(PHASE05 / f'results/phase5_{key}.csv',delimiter=',',skiprows=1)
            self.assertEqual(records.shape,(60000,9))
            power=10**((records[:,3]-30)/10)
            self.assertAlmostEqual(power.sum()*.001,float(row['rf_energy_j']),places=6)
            self.assertAlmostEqual(records[:,-1].sum()/20e6,float(row['mbps']))
            self.assertAlmostEqual(1-records[:,-2].mean(),float(row['tbler']))
            if key=='mappo':
                for cell in (1,2,3):
                    self.assertEqual(set(records[records[:,1]==cell,3]),set(DBM))
