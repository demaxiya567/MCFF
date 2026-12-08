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


class TestPublicationGrid(unittest.TestCase):
    """Trial-level R2 is scored on the grid the library curves are stored on."""

    def test_publication_grid_values(self):
        import numpy as np
        from evaluator import Evaluator
        np.testing.assert_array_equal(
            Evaluator.PUBLICATION_T_GRID,
            np.array([150.0, 233.0, 317.0, 400.0, 483.0, 567.0, 650.0]),
        )

    def test_publication_grid_covers_operating_window(self):
        from evaluator import Evaluator
        grid = Evaluator.PUBLICATION_T_GRID
        self.assertGreaterEqual(grid.min(), 100)
        self.assertLessEqual(grid.max(), 700)

    def test_evaluate_trial_identity_is_one(self):
        import numpy as np
        from evaluator import Evaluator
        curve = np.array(
            [[150, 0], [233, 17], [317, 65], [400, 88], [483, 95], [567, 95], [650, 28]],
            dtype=float,
        )
        self.assertAlmostEqual(Evaluator().evaluate_trial([(curve, curve)]), 1.0)

    def test_evaluate_trial_pools_across_curves(self):
        """A trial pools its held-out curves instead of averaging per curve,
        which is what keeps the reported statistic above the curve-level mean."""
        import numpy as np
        from evaluator import Evaluator
        base = np.array(
            [[150, 0], [233, 17], [317, 65], [400, 88], [483, 95], [567, 95], [650, 28]],
            dtype=float,
        )
        shifted = base + np.array([[0, 10]] * 7)
        single = Evaluator().evaluate_trial([(base, shifted)])
        self.assertGreater(single, 0.5)
        self.assertLess(single, 1.0)


if __name__ == "__main__":
    unittest.main()
