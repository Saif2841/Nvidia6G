import unittest

import numpy as np

from phases.phase03.junction import CACHE, buildings, routes
from phases.phase03.junction_view import snapshot
from phases.phase03.junction_render import WIDTH, HEIGHT


class TestJunction(unittest.TestCase):
    def test_pedestrian_clearance(self):
        self.assertEqual(len(list(buildings())),32)
        for seed in [*range(2000,2008), *range(3000,3005)]:
            xyz, speed = routes(seed)
            for pos in (xyz, xyz+.256*speed):
                for x,y,w,d,_,_ in buildings():
                    self.assertFalse(((abs(pos[:,0]-x)<w/2) & (abs(pos[:,1]-y)<d/2)).any())

    @unittest.skipUnless(CACHE.exists(), 'Generate the junction cache first')
    def test_snapshot(self):
        view = snapshot()
        self.assertEqual(len(view['users']),10)
        with np.load(CACHE) as data:
            for split in ['train','test']:
                self.assertTrue(np.isfinite(data[split]).all())
                self.assertEqual(data[split].shape[1:],(256,10))
            for i,u in enumerate(view['users']):
                self.assertEqual(u['sinr'], data['test'][0,0,i])
                self.assertGreater(u['count'],0)
                self.assertEqual(u['path'][0],view['tx'])
                self.assertEqual(u['path'][-1],[u['x'],u['y']])
                self.assertTrue(50<u['x']<WIDTH-50 and 190<u['y']<HEIGHT-150)
                if not u['los']:
                    self.assertGreater(len(u['path']),2)
