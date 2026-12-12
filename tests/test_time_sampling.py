import unittest

import torch

from b1_uniattn.model.uniattn import sample_flow_time


class TimeSamplingTests(unittest.TestCase):
    def test_paired_times_and_random_stream(self):
        for sampling in ('uniform', 'pi0_low_t'):
            with self.subTest(sampling=sampling), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                u = torch.rand(4096, 1, 1)
                next_draw = torch.rand(1)
                torch.manual_seed(42)
                t = sample_flow_time(len(u), 'cpu', sampling)
                torch.testing.assert_close(torch.rand(1), next_draw, rtol=0, atol=0)
                if sampling == 'uniform':
                    torch.testing.assert_close(t, u, rtol=0, atol=0)
                else:
                    self.assertTrue(((t >= 0) & (t <= 0.999)).all())
                    # Applying the target CDF must recover the input quantiles.
                    torch.testing.assert_close(1 - (1 - t / 0.999).pow(1.5), u)
