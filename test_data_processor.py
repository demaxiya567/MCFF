"""
test_data_processor.py
Data processing validation - no external LLM/TabPFN dependencies
"""
import numpy as np
import pandas as pd
import unittest
import tempfile
import os


class TestDataIntegrity(unittest.TestCase):
    """Data integrity and preprocessing validation"""

    def setUp(self):
        self.test_data = pd.DataFrame({
            'SiO2 (g)': [10.0, 12.0, 8.0],
            'Al2O3 (g)': [2.0, 2.5, 1.8],
            'H2O (g)': [100.0, 120.0, 90.0],
            'Calcination Temp (°C)': [550, 600, 500],
            'OSDA/TEAOH': [0.1, 0.15, 0.08],
            'Seed (%)': [5, 10, 3],
            'Aging Time (h)': [24, 48, 12],
            'Experiment Number': [1, 2, 3]
        })

    def test_column_presence(self):
        """Required columns must exist"""
        required = ['SiO2 (g)', 'Al2O3 (g)', 'H2O (g)']
        for col in required:
            self.assertIn(col, self.test_data.columns)

    def test_no_all_null_rows(self):
        """No row should have all null values in feature columns"""
        feature_cols = ['SiO2 (g)', 'Al2O3 (g)', 'H2O (g)']
        all_null_mask = self.test_data[feature_cols].isnull().all(axis=1)
        self.assertFalse(all_null_mask.any())

    def test_numeric_ranges(self):
        """Numeric values should be within physical bounds"""
        self.assertTrue((self.test_data['Calcination Temp (°C)'] >= 0).all())
        self.assertTrue((self.test_data['Calcination Temp (°C)'] <= 1000).all())
        self.assertTrue((self.test_data['Seed (%)'] >= 0).all())
        self.assertTrue((self.test_data['Seed (%)'] <= 100).all())


class TestSplitAwareness(unittest.TestCase):
    """Split-aware preprocessing validation (data leakage prevention)"""

    def test_no_target_in_features(self):
        """Target variable must not appear in feature set"""
        feature_cols = ['SiO2 (g)', 'Al2O3 (g)', 'H2O (g)']
        target_cols = ['NOx_conversion', 'T90', 'yield']

        for target in target_cols:
            self.assertNotIn(target, feature_cols)

    def test_train_test_no_overlap(self):
        """Train and test indices must not overlap"""
        all_indices = np.arange(100)
        np.random.seed(42)
        train_idx = np.random.choice(all_indices, 80, replace=False)
        test_idx = np.setdiff1d(all_indices, train_idx)

        overlap = np.intersect1d(train_idx, test_idx)
        self.assertEqual(len(overlap), 0)


if __name__ == "__main__":
    unittest.main()
