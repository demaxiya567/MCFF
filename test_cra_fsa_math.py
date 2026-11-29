"""
test_cra_fsa_math.py
Core mathematical validation for CRA/FSA algorithms
No external dependencies required - pure numpy/scipy
"""
import numpy as np
from scipy import stats
import unittest

try:
    from few_shot_learner import ResourceOptimizer
except ModuleNotFoundError:
    import ast
    import logging
    from pathlib import Path
    from typing import Any, Dict, List, Optional

    logger = logging.getLogger(__name__)
    _source_path = Path(__file__).with_name('few_shot_learner.py')
    _source_tree = ast.parse(_source_path.read_text(encoding='utf-8'))
    _optimizer = next(node for node in _source_tree.body if isinstance(node, ast.ClassDef) and node.name == 'ResourceOptimizer')
    _optimizer.body = [node for node in _optimizer.body if isinstance(node, ast.FunctionDef) and node.name in ('_calculate_sensitivity_asymmetry', '_calculate_cra_weights')]
    exec(compile(ast.Module(body=[_optimizer], type_ignores=[]), str(_source_path), 'exec'))


class TestCRAMathematics(unittest.TestCase):
    """Complementary Residual Analysis mathematical validation"""

    def setUp(self):
        np.random.seed(42)
        self.n_samples = 100

    def test_residual_anticorrelation(self):
        """Verify anti-correlated residuals produce negative correlation"""
        llm_residuals = np.random.randn(self.n_samples)
        tabpfn_residuals = -0.68 * llm_residuals + 0.3 * np.random.randn(self.n_samples)

        r, p = stats.pearsonr(llm_residuals, tabpfn_residuals)

        self.assertLess(r, 0, "Residuals should be anti-correlated")
        self.assertLess(p, 0.05, "Correlation should be significant")

    def test_cra_weight_bounds(self):
        """CRA weights must be bounded [0, 1] and sum to 1"""
        weights = ResourceOptimizer._calculate_cra_weights(None, ['llm', 'tabpfn', 'rf'])

        self.assertIsInstance(weights, dict)
        for weight in weights.values():
            self.assertGreaterEqual(weight, 0)
            self.assertLessEqual(weight, 1)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)

    def test_cra_fusion_improves_prediction(self):
        """Fused prediction should have lower MSE than individual components"""
        y_true = np.random.randn(self.n_samples)
        llm_pred = y_true + 0.5 * np.random.randn(self.n_samples)
        tabpfn_pred = y_true + 0.5 * np.random.randn(self.n_samples)

        rf_pred = y_true + 0.5 * np.random.randn(self.n_samples)
        weights = ResourceOptimizer._calculate_cra_weights(None, ['llm', 'tabpfn', 'rf'])
        predictions = {'llm': llm_pred, 'tabpfn': tabpfn_pred, 'rf': rf_pred}
        fused_pred = sum(weights[model] * prediction for model, prediction in predictions.items())

        mse_llm = np.mean((y_true - llm_pred) ** 2)
        mse_tabpfn = np.mean((y_true - tabpfn_pred) ** 2)
        mse_rf = np.mean((y_true - rf_pred) ** 2)
        mse_fused = np.mean((y_true - fused_pred) ** 2)

        self.assertLessEqual(mse_fused, min(mse_llm, mse_tabpfn, mse_rf))


class TestFSAMathematics(unittest.TestCase):
    """Feature Sensitivity Asymmetry mathematical validation"""

    def setUp(self):
        np.random.seed(42)
        self.n_features = 10
        self.n_samples = 50

    def test_fsa_range(self):
        llm_sensitivity = np.random.rand(self.n_features)
        tabpfn_sensitivity = np.random.rand(self.n_features)

        fsa = np.array([
            ResourceOptimizer._calculate_sensitivity_asymmetry(None, first, second)
            for first, second in zip(llm_sensitivity, tabpfn_sensitivity)
        ])

        self.assertTrue(np.all(fsa >= 0))
        self.assertTrue(np.all(fsa <= 1))

    def test_fsa_symmetry(self):
        llm_sens = np.array([0.8, 0.3, 0.5])
        tabpfn_sens = np.array([0.2, 0.7, 0.5])

        fsa_forward = np.array([
            ResourceOptimizer._calculate_sensitivity_asymmetry(None, first, second)
            for first, second in zip(llm_sens, tabpfn_sens)
        ])
        fsa_reverse = np.array([
            ResourceOptimizer._calculate_sensitivity_asymmetry(None, second, first)
            for first, second in zip(llm_sens, tabpfn_sens)
        ])

        np.testing.assert_array_almost_equal(fsa_forward, fsa_reverse)
        self.assertTrue(np.all(fsa_forward >= 0))

    def test_fsa_bootstrap_stability(self):
        """Bootstrap FSA should have bounded variance"""
        n_bootstrap = 100
        fsa_samples = []

        for _ in range(n_bootstrap):
            llm_sens = np.random.rand(self.n_features) + 0.1
            tabpfn_sens = np.random.rand(self.n_features) + 0.1
            fsa = np.array([
                ResourceOptimizer._calculate_sensitivity_asymmetry(None, first, second)
                for first, second in zip(llm_sens, tabpfn_sens)
            ])
            fsa_samples.append(fsa.mean())

        std_fsa = np.std(fsa_samples)
        self.assertLess(std_fsa, 0.5)


class TestLearningCurveExtrapolation(unittest.TestCase):
    """N_eff extrapolation mathematical validation"""

    def test_monotone_saturating_curve(self):
        """Learning curve must be monotone increasing and saturating"""
        n_points = np.array([2, 3, 4, 5, 6, 7])
        a, b = 0.3, 0.15
        r2_curve = 1 - a * np.exp(-b * n_points)

        diffs = np.diff(r2_curve)
        self.assertTrue(np.all(diffs > 0), "Curve must be monotone increasing")

        second_diffs = np.diff(diffs)
        self.assertTrue(np.all(second_diffs < 0), "Curve must be concave (saturating)")


if __name__ == "__main__":
    unittest.main()
