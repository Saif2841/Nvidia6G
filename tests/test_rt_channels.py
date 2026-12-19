import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from phases.phase03.rt_channels import BLOCK, DEFAULT_CACHE, NF_DB, SPACING, TEMPERATURE, TONES, USERS
from phases.phase03.rt_channels import effective_db, generate, routes


class TestRT(unittest.TestCase):
    def test_flat_gain_and_power(self):
        h = np.full((2, 3, TONES), 1e-4j)
        noise_dbm = 10 * np.log10(1.380649e-23 * TEMPERATURE * TONES * SPACING) + 30 + NF_DB
        actual = effective_db(h, tx_dbm=10, interference_dbm=-np.inf)
        np.testing.assert_allclose(actual, 10 - 80 - noise_dbm)
        np.testing.assert_allclose(effective_db(h, 13) - effective_db(h, 10), 3)

    def test_frequency_selectivity_and_outage(self):
        h = np.ones(TONES, dtype=complex) * 1e-4
        flat = effective_db(h)
        h[:TONES//2] = 0
        h[TONES//2:] *= np.sqrt(2)
        self.assertLess(effective_db(h), flat)
        self.assertEqual(effective_db(np.zeros_like(h)), -120)
        with self.assertRaises(ValueError):
            effective_db(np.full_like(h, np.nan))

    def test_locations_and_speed(self):
        for seed in (0, 31, 1032, 1036):
            pos, velocity = routes(seed)
            np.testing.assert_array_equal(pos, routes(seed)[0])
            speeds = np.linalg.norm(velocity, axis=-1)
            self.assertTrue(np.all((speeds >= .8) & (speeds <= 1.8)))
            for x, y, z in np.concatenate([pos, pos + velocity * .512]):
                self.assertEqual(z, 1.5)
                self.assertTrue(abs(y) <= 6 or -26 <= x <= -19 or 21 <= x <= 28)

    def validate(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(json.loads(str(data['metadata']))['tones'], TONES)
            self.assertFalse(set(data['train_seed']) & set(data['test_seed']))
            for split in ['train', 'test']:
                traces = data[split]
                n, slots, users = traces.shape
                self.assertEqual(users, USERS)
                self.assertTrue(np.isfinite(traces).all())
                self.assertTrue((np.ptp(traces, axis=1) > 0).all())
                self.assertEqual(data[split+'_paths'].shape, (n, (slots+BLOCK-1)//BLOCK, users))
                self.assertTrue((data[split+'_paths'] > 0).all())
                self.assertTrue(data[split+'_los'].any())
                self.assertFalse(data[split+'_los'].all())
                for i, seed in enumerate(data[split+'_seed']):
                    pos, vel = routes(int(seed))
                    np.testing.assert_array_equal(data[split+'_xyz'][i], pos)
                    np.testing.assert_array_equal(data[split+'_velocity'][i], vel)

    @unittest.skipUnless(DEFAULT_CACHE.exists(), 'Generate the street cache first')
    def test_cache(self):
        self.validate(DEFAULT_CACHE)

    @unittest.skipUnless(os.environ.get('TEST_SIONNA_RT') == '1', 'Opt-in RT hardware test')
    def test_solver(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.npz'
            generate(path, episodes=1, tests=1, slots=65)
            self.validate(path)
            with self.assertRaises(ValueError):
                generate(path)
