import unittest
from budget import estimate


class BudgetTests(unittest.TestCase):
    def test_default_estimate(self):
        x = estimate()
        self.assertAlmostEqual(x['active_expert_bytes_per_forward']/1e9, 1.904365234375)
        self.assertAlmostEqual(x['disk_budget_bytes_per_accepted_token'], 75e6)
        self.assertAlmostEqual(x['target_ms_per_accepted_token'], 25)
        self.assertTrue(0.96 < x['minimum_disk_avoidance_fraction'] < 0.97)

    def test_edges(self):
        self.assertEqual(estimate(disk_gbs=0)['minimum_disk_avoidance_fraction'], 1)
        self.assertEqual(estimate(disk_gbs=1000)['minimum_disk_avoidance_fraction'], 0)
        self.assertEqual(estimate(cache_gib=0)['optimistic_uniform_cache_fraction'], 0)

    def test_invalid(self):
        for kwargs in [{'experts': 0}, {'top_k': 129}, {'tps': 0}, {'bits': -1}, {'disk_gbs': float('nan')}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                estimate(**kwargs)
