import unittest

import numpy as np
import torch

from phases.phase02.downlink import DATA_RE, Downlink
from phases.phase01.scheduler import Cell


class TestDownlink(unittest.TestCase):
    def test_estimate_selects_mcs_actual_sinr_sets_error(self):
        # Same reported SINR, true channels at opposite extremes.
        link = Downlink(1)
        report = np.array([[10.]])
        link.reset(report, np.array([[-12.]]))
        poor = link.transmit(0, 0, .5)
        link.reset(report, np.array([[25.]]))
        good = link.transmit(0, 0, .5)
        self.assertEqual(poor['mcs'], good['mcs'])
        self.assertGreater(poor['tbler'], good['tbler'])
        self.assertEqual(poor['delivered_bits'], 0)
        self.assertGreater(good['delivered_bits'], 0)
        link.reset(np.array([[0.]]), np.array([[25.]]))
        conservative = link.transmit(0, 0, .5)
        self.assertLess(conservative['mcs'], good['mcs'])
        self.assertLess(conservative['tb_bits'], good['tb_bits'])

    def test_feedback_applied_once_then_reset(self):
        link = Downlink(2)
        trace = np.array([[-12., 20.]] * 3)
        link.reset(trace, trace)
        self.assertEqual(link.transmit(0, 0, .5)['ack'], 0)
        self.assertEqual(link.transmit(1, 1, .5)['ack'], 1)
        torch.testing.assert_close(link.olla.offset, torch.tensor([.45, 0.]))
        link.transmit(2, 1, .5)
        torch.testing.assert_close(link.olla.offset, torch.tensor([.45, -.05]))
        link.reset(trace, trace)
        torch.testing.assert_close(link.olla.offset, torch.zeros(2))
        self.assertEqual(link.harq.tolist(), [-1, -1])

    def test_known_transport_block_and_cell_accounting(self):
        env = Cell(np.array([[20., -12.], [20., -12.]]))
        env.reset(seed=0)
        env.draw.fill(.5)
        _, _, _, _, first = env.step(0)
        # PDSCH table 1, MCS 28, 1440 RE. TBS excludes CRC bits.
        self.assertEqual((first['mcs'], first['delivered_bits']), (28, 7936))
        _, _, done, _, second = env.step(1)
        self.assertTrue(done)
        self.assertEqual(second['delivered_bits'], 0)
        np.testing.assert_allclose(env.total, [7936 / DATA_RE, 0.])
        self.assertEqual(env.metrics()[-1], .5)
        np.testing.assert_array_equal(env.feedback, [1, -1])

    def test_common_draw_controls_decoding(self):
        link = Downlink(1)
        db = np.array([[10.]])
        link.reset(db, db)
        result = link.transmit(0, 0, 0.)
        self.assertTrue(0 < result['tbler'] < 1)
        self.assertEqual(result['ack'], 0)
        link.reset(db, db)
        replay = link.transmit(0, 0, result['tbler'])
        self.assertEqual(replay['tbler'], result['tbler'])
        self.assertEqual(replay['ack'], 1)

    def test_independent_environments(self):
        a, b = Cell(np.full((4, 2), 5.)), Cell(np.full((4, 2), 5.))
        a.reset(seed=4)
        b.reset(seed=4)
        results = [a.step(i)[-1] for i in (1, 0, 1, 1)]
        self.assertEqual(results, [b.step(i)[-1] for i in (1, 0, 1, 1)])
