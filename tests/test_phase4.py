import unittest
import numpy as np
from phases.phase04.radio import CACHE, NOISE, associate, equivalent, walk, SITES, SLOTS
from phases.phase03.junction import xml


class TestPhase4(unittest.TestCase):
    def test_channel_model(self):
        signal=np.full((2,120),1e-9)
        other=np.full_like(signal,2e-9)
        expected=10*np.log10(1e-9/(NOISE+2e-9))
        np.testing.assert_allclose(equivalent(signal,other),expected)
        np.testing.assert_allclose(equivalent(signal,0),10*np.log10(1e-9/NOISE))
        other[1] *= 2
        self.assertLess(*equivalent(signal,other)[::-1])

    def test_tone_mapping(self):
        # Mean capacity must be taken after using each tone's own denominator.
        actual=equivalent(np.array([NOISE,3*NOISE]),np.array([0.,2*NOISE]))
        self.assertAlmostEqual(actual,0.)

    def test_handover_timer(self):
        p=np.tile([1.,0.,0.],(400,1,1))
        p[1:,0,1]=10000.
        a=associate(p).ravel()
        np.testing.assert_array_equal(a[:192],0)
        np.testing.assert_array_equal(a[192:],1)
        p[1:,0,1]=1.5
        np.testing.assert_array_equal(associate(p),0)

    def test_routes(self):
        x,v=walk()
        self.assertEqual(x.shape,(30,3))
        self.assertTrue((np.linalg.norm(v,axis=1)>0).all())

    @unittest.skipUnless(CACHE.exists(),'Generate phase4_radio.npz first')
    def test_recording(self):
        with np.load(CACHE) as f:
            self.assertEqual(str(f['geometry']),xml())
            np.testing.assert_allclose(f['sites'],SITES)
            p=f['powers']
            self.assertEqual(p.shape,(SLOTS,30,3))
            c=f['cells']
            np.testing.assert_array_equal(associate(p),c)
            self.assertTrue(np.any(np.diff(c,axis=0)))
            self.assertTrue(all((c==b).any(axis=1).all() for b in range(3)))
            signal=np.take_along_axis(p,c[...,None],axis=2)[...,0]
            self.assertTrue(np.all(signal>0))
            interference=np.where(np.arange(3)==c[...,None],0,p).sum(axis=2)
            self.assertTrue(np.all(interference.std(axis=0)>0))
            shared,isolated=f['reuse'],f['isolated']
            self.assertTrue(np.isfinite(shared).all())
            self.assertTrue((shared<=isolated+1e-4).all())
