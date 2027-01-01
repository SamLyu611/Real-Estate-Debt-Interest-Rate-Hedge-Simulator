"""Small seeded checks that need no saved notebook state or output files."""
from dataclasses import replace
import unittest

import numpy as np

from simulator import DealParams, run_model, simulate_exit_cap_rates


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.p = DealParams(n_sims=64, years=2)

    def test_identical_paths_without_swap(self):
        _, info, summary, a, b = run_model(replace(self.p, hedge_ratio=0))
        np.testing.assert_allclose(a, b, equal_nan=True)
        self.assertEqual(summary['unhedged'], summary['hedged'])
        self.assertAlmostEqual(info['debt_service_vol_reduction'], 0)

    def test_volatility_scales_with_hedge(self):
        for ratio in (0.35, 0.7, 1.0):
            with self.subTest(ratio=ratio):
                _, info, *_ = run_model(replace(self.p, hedge_ratio=ratio))
                self.assertAlmostEqual(info['debt_service_vol_reduction'], ratio)

    def test_same_paths_with_higher_swap_rate(self):
        _, _, _, a, b = run_model(self.p)
        _, _, _, c, d = run_model(replace(self.p, swap_fixed_rate_annual=.05))
        np.testing.assert_array_equal(a, c)
        self.assertLess(np.nanmedian(d), np.nanmedian(b))

    def test_quarterly_annualisation_and_covenant(self):
        # Flat 6% yield at par, with quarterly distributions and no exit gain.
        p = replace(self.p, payments_per_year=4, sigma=0, r0=.035, theta=.035,
                    noi_growth_annual=0, noi_vol_annual=0, exit_cap_vol_abs=0,
                    swap_fixed_rate_annual=.035, n_sims=4)
        _, _, summary, a, b = run_model(p)
        np.testing.assert_allclose(a, (1 + .06 / 4)**4 - 1)
        np.testing.assert_allclose(a, b)
        self.assertEqual(summary["unhedged"]["breach_prob_any"], 0)
        self.assertEqual(run_model(replace(p, dscr_covenant=2))[2]["unhedged"]["breach_prob_any"], 1)

    def test_exit_bounds(self):
        caps = simulate_exit_cap_rates(.06, np.array([0., .1]), np.random.default_rng(1),
                                       .5, 1, .03, .12)
        np.testing.assert_allclose(caps, [.03, .12])

    def test_invalid_parameters(self):
        for change in (dict(hedge_ratio=1.2), dict(n_sims=0), dict(interest_only=False),
                       dict(loan_amount=10), dict(exit_cap_rho_to_terminal_rate=-2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run_model(replace(self.p, **change))


if __name__ == "__main__":
    unittest.main()
