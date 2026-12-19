import unittest
import torch
import numpy as np
from gymnasium.utils.env_checker import check_env
from phases.phase01.scheduler import Cell, Policy, channel, evaluate


class Tests(unittest.TestCase):
    def test_env(self):
        check_env(Cell(channel(0, 50, 4)), skip_render_check=True)

    def test_order(self):
        policy = Policy()
        for n in (3, 10):
            order = torch.randperm(n)
            x = torch.randn(n, 4)
            dist, v = policy(x)
            other, w = policy(x[order])
            torch.testing.assert_close(dist.probs[order], other.probs)
            torch.testing.assert_close(v, w)

    def test_pf_replay(self):
        args = (None, channel(4, 100, 5), 17, 2, 'PF')
        np.testing.assert_array_equal(evaluate(*args), evaluate(*args))

    def test_metrics(self):
        env = Cell(channel(1, 10, 2))
        env.reset(seed=1)
        env.total[:] = [0, 10]
        env.t = 10
        env.errors = 2
        np.testing.assert_allclose(env.metrics(), [1, .05, .5, .2])
