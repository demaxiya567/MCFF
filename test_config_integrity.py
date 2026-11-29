"""
test_config_integrity.py
Configuration and protocol constants validation
"""
import unittest


class TestPhysicalConstants(unittest.TestCase):
    """Protocol constants exposed by the framework must stay within their
    documented operating ranges."""

    def test_temperature_grid(self):
        """Canonical curve-resampling grid covers the SCR operating window"""
        from evaluator import Evaluator
        grid = Evaluator.CANONICAL_T_GRID
        self.assertGreaterEqual(grid.min(), 100)
        self.assertLessEqual(grid.max(), 700)
        self.assertEqual(len(grid), 21)

    def test_temperature_grid_shared_across_modules(self):
        """Learner and evaluator resample curves on the same canonical grid"""
        import numpy as np
        from evaluator import Evaluator
        from few_shot_learner import CANONICAL_T_GRID
        np.testing.assert_array_equal(CANONICAL_T_GRID, Evaluator.CANONICAL_T_GRID)

    def test_frechet_threshold(self):
        """Fréchet success threshold must be positive"""
        from few_shot_learner import SUCCESS_FRECHET_DISTANCE_THRESHOLD
        self.assertGreater(SUCCESS_FRECHET_DISTANCE_THRESHOLD, 0)

    def test_cra_beta_range(self):
        """CRA beta must be in (0, 1)"""
        from few_shot_learner import DEFAULT_CRA_BETA
        self.assertGreater(DEFAULT_CRA_BETA, 0)
        self.assertLess(DEFAULT_CRA_BETA, 1)


if __name__ == "__main__":
    unittest.main()
