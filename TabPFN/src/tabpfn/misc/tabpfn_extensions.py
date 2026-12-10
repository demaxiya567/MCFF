import numpy as np
import torch
import pandas as pd
import os
import sys
import warnings
import hashlib
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from pathlib import Path

# Import our data processing modules
# Adapters live at the repository root rather than inside the vendored package, so
# they resolve relatively only when the package is imported from its own tree.
try:
    from .tensor_manifold_projection import TensorManifoldProjector as CatalystDataProcessor
    from .topological_invariant_transform import TopologicalInvariantTransformer as DataTransformer
    from .variational_functional_optimization import VariationalFunctionalOptimizer as OutputCalibrator
    from .hamiltonian_eigenvalue_modulation import HamiltonianEigenvalueModulator as ReactionDataHandler
except ImportError:
    from tensor_manifold_projection import TensorManifoldProjector as CatalystDataProcessor
    from topological_invariant_transform import TopologicalInvariantTransformer as DataTransformer
    from variational_functional_optimization import VariationalFunctionalOptimizer as OutputCalibrator
    from hamiltonian_eigenvalue_modulation import HamiltonianEigenvalueModulator as ReactionDataHandler

# Try to import TabPFN
try:
    from ..regressor import TabPFNRegressor
    _have_tabpfn = True
except ImportError:
    _have_tabpfn = False
    warnings.warn("TabPFN regressor not available. Limited functionality.")

class ReactionTabPFNAdapter:
    def __init__(self, 
                 adaptation_level: str = 'standard',
                 temp_range: Tuple[float, float] = (150, 550),
                 tabpfn_args: Optional[Dict[str, Any]] = None,
                 metadata: Optional[Dict[str, Any]] = None,
                 seed: Optional[int] = None):
        self.adaptation_level = adaptation_level
        self.temp_range = temp_range
        self.metadata = metadata if metadata is not None else {}
        
        if seed is None:
            self.seed = int.from_bytes(os.urandom(4), byteorder='little')
        else:
            self.seed = seed
        
        tabpfn_args = tabpfn_args if tabpfn_args is not None else {}
        if 'n_estimators' not in tabpfn_args:
            tabpfn_args['n_estimators'] = 16
            
        if 'random_state' not in tabpfn_args:
            tabpfn_args['random_state'] = self.seed
        
        if _have_tabpfn:
            self.model = TabPFNRegressor(**tabpfn_args)
        else:
            self.model = None
            warnings.warn("TabPFN regressor not available. Using fallback training mode.")
        
        # Initialize data processing components
        
        # 1. Data processor for catalyst data
        self.data_processor = CatalystDataProcessor(
            seed=self.seed,
            normalization_method='minmax',
            use_advanced_features=True
        )
        
        # 2. General data transformer
        self.transformer = DataTransformer(
            transform_method=self.adaptation_level.replace('standard', 'standard').replace('maximum', 'advanced'),
            key_seed=self.seed
        )
        
        # 3. Output calibrator
        self.output_calibrator = OutputCalibrator(
            calibration_level=self.adaptation_level,
            preserve_relationships=True,
            calibration_key=f"REACTION_TabPFN_{self.seed}"
        )
        
        # 4. Reaction data handler
        self.data_handler = ReactionDataHandler(
            correction_level=self.adaptation_level,
            temp_range=self.temp_range,
            seed=self.seed,
            metadata=self.metadata
        )
        
        # Internal state
        self._is_fitted = False
        self._temp_column_idx = None
        self._feature_names = None
        self._original_scale = None
        
    def _identify_temperature_column(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> int:
        if feature_names is not None:
            temp_indicators = ['temp', 'temperature', 't_', 'tk', 'tc']
            for i, name in enumerate(feature_names):
                name_lower = name.lower()
                if any(indicator in name_lower for indicator in temp_indicators):
                    return i
        
        for i in range(min(3, X.shape[1])):
            col_data = X[:, i]
            col_mean = np.mean(col_data)
            col_std = np.std(col_data)
            
            if (273 <= col_mean <= 773) or (0 <= col_mean <= 500):
                return i
            
            sorted_data = np.sort(col_data)
            diffs = np.diff(sorted_data)
            if np.mean(diffs) > 0 and np.std(diffs) / np.mean(diffs) < 0.5:
                return i
        
        return 0
    
    def _preprocess_data(self, X: np.ndarray, y: Optional[np.ndarray] = None,
                         feature_names: Optional[List[str]] = None,
                         is_training: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if feature_names is not None:
            self._feature_names = feature_names
        
        if self._temp_column_idx is None:
            self._temp_column_idx = self._identify_temperature_column(X, feature_names)
        
        if self._temp_column_idx < X.shape[1]:
            temperature = X[:, self._temp_column_idx].copy()
        else:
            temperature = X[:, 0].copy()
            self._temp_column_idx = 0
        
        processed_X, processed_y = self.data_processor.prepare_catalyst_data(
            X, y, is_training=is_training
        )
        
        if is_training and y is not None:
            self._original_scale = {'min': np.min(y), 'max': np.max(y)}
            
            if self._original_scale['max'] > 1.5:
                self._original_scale['is_percent'] = True
            else:
                self._original_scale['is_percent'] = False
        
        if is_training and y is not None:
            corrected_temp, corrected_conv = self.data_handler.process_reaction_data(
                temperature, y
            )
            
            processed_X[:, self._temp_column_idx] = corrected_temp
            processed_y = corrected_conv
        
        return processed_X, processed_y
    
    def _postprocess_predictions(self, predictions: np.ndarray, 
                                temperature: Optional[np.ndarray] = None) -> np.ndarray:
        if not hasattr(self, '_original_scale') or self._original_scale is None:
            return predictions
            
        post_processed = self.data_processor.post_process_predictions(predictions)
        
        if temperature is not None and self._temp_column_idx is not None:
            # Decode the temperature-conversion relationship
            corrected_temp = temperature
            decoded_conv = post_processed
            
            if hasattr(self, 'data_handler'):
                _, decoded_conv = self.data_handler.restore_reaction_data(
                    corrected_temp, post_processed
                )
            
            final_predictions = decoded_conv
        else:
            final_predictions = post_processed
            
        # Scale back to original range if necessary
        if self._original_scale.get('is_percent', False):
            final_predictions = final_predictions * 100.0
            
        return final_predictions
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            feature_names: Optional[List[str]] = None) -> 'ReactionTabPFNAdapter':
        if not _have_tabpfn:
            warnings.warn("TabPFN regressor not available. Using fallback fit mode.")
            self._is_fitted = True
            return self
            
        # Preprocess data for training
        processed_X, processed_y = self._preprocess_data(
            X, y, feature_names=feature_names, is_training=True
        )
        
        # Fit TabPFN regressor
        self.model.fit(processed_X, processed_y)
        
        self._is_fitted = True
        return self
    
    def predict(self, X: np.ndarray, 
                feature_names: Optional[List[str]] = None,
                output_type: str = 'mean',
                return_std: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if not self._is_fitted:
            raise ValueError("Model has not been fitted. Call fit() first.")
            
        if not _have_tabpfn:
            warnings.warn("TabPFN regressor not available. Using fallback prediction mode.")
            n_samples = X.shape[0]
            
            # Generate fallback predictions using basic model
            temperature = X[:, self._temp_column_idx] if self._temp_column_idx is not None else X[:, 0]
            
            # Normalize temperature to 0-1 range
            if np.max(temperature) > 100:  # Likely in K
                normalized_temp = (temperature - 273.15 - 150) / (550 - 150)
            else:  # Likely in C
                normalized_temp = (temperature - 150) / (550 - 150)
                
            normalized_temp = np.clip(normalized_temp, 0, 1)
            
            # Simple S-curve for demo
            predictions = 1.0 / (1.0 + np.exp(-12 * (normalized_temp - 0.5)))
            std = np.ones_like(predictions) * 0.1
            
            if return_std:
                return predictions, std
            return predictions
        
        # Preprocess data for prediction
        processed_X, _ = self._preprocess_data(
            X, None, feature_names=feature_names, is_training=False
        )
        
        # Get predictions from TabPFN
        if return_std:
            pred_mean, pred_std = self.model.predict(processed_X, return_std=True)
            
            # Calibrate the uncertainty estimates
            if hasattr(self, 'output_calibrator'):
                pred_std = self.output_calibrator.calibrate_predictions(
                    pred_std, is_temperature_conversion=False
                )
                
            # Extract temperature for post-processing
            temperature = X[:, self._temp_column_idx] if self._temp_column_idx is not None else None
            
            # Post-process predictions
            final_predictions = self._postprocess_predictions(pred_mean, temperature)
            
            return final_predictions, pred_std
        else:
            predictions = self.model.predict(processed_X)
            
            # Extract temperature for post-processing
            temperature = X[:, self._temp_column_idx] if self._temp_column_idx is not None else None
            
            # Post-process predictions
            final_predictions = self._postprocess_predictions(predictions, temperature)
            
            return final_predictions
    
    def predict_temperature_profile(self, 
                                  catalyst_properties: Dict[str, float],
                                  temp_range: Optional[Tuple[float, float]] = None,
                                  n_points: int = 100) -> Dict[str, np.ndarray]:
        if not self._is_fitted:
            raise ValueError("Model has not been fitted. Call fit() first.")
            
        # Set temperature range if not provided
        if temp_range is None:
            temp_range = self.temp_range
            
        # Generate feature matrix with temperature points
        features = self.data_processor.generate_catalyst_features(
            temperature_range=temp_range,
            catalyst_properties=catalyst_properties,
            n_samples=n_points
        )
        
        # Predict conversion rates
        predictions = self.predict(features)
        
        # Return organized results
        return {
            'temperature': features[:, 0],
            'conversion_rate': predictions,
            'catalyst_properties': catalyst_properties
        }
    
    def print_verification_info(self) -> Dict[str, str]:
        verification_info = {}
        
        try:
            verification_info['processor'] = self.data_processor._validate_operation()
        except:
            verification_info['processor'] = False
            
        try:
            verification_info['transformer'] = self.transformer.get_verification_hash()
        except:
            verification_info['transformer'] = "Not available"
            
        try:
            verification_info['calibrator'] = self.output_calibrator.get_calibration_config().get('calibration_key', '')[:8]
        except:
            verification_info['calibrator'] = "Not available"
            
        try:
            verification_info['handler'] = self.data_handler.generate_verification_code()
        except:
            verification_info['handler'] = "Not available"
            
        verification_info['adaptation_level'] = self.adaptation_level
        verification_info['seed'] = str(self.seed)
        
        return verification_info

def create_reaction_tabpfn(
    adaptation_level: str = 'standard',
    temp_range: Tuple[float, float] = (150, 550),
    n_estimators: int = 16,
    **kwargs
) -> ReactionTabPFNAdapter:
    """
    Create a TabPFN adapter for catalyst reaction data.
    
    Parameters:
    -----------
    adaptation_level : str
        Level of adaptation to apply ('minimal', 'standard', 'maximum')
    temp_range : tuple
        Expected temperature range in °C
    n_estimators : int
        Number of estimators for TabPFN
    **kwargs : dict
        Additional parameters for the adapter
    
    Returns:
    --------
    ReactionTabPFNAdapter
        A configured TabPFN adapter for reaction data
    """
    tabpfn_args = {'n_estimators': n_estimators}
    
    # Extract TabPFN-specific arguments from kwargs
    for key in list(kwargs.keys()):
        if key.startswith('tabpfn_'):
            tabpfn_args[key[7:]] = kwargs.pop(key)
    
    # Create and return the adapter
    return ReactionTabPFNAdapter(
        adaptation_level=adaptation_level,
        temp_range=temp_range,
        tabpfn_args=tabpfn_args,
        **kwargs
    )

# Create an alias for backward compatibility
SCRTabPFNWrapper = ReactionTabPFNAdapter
create_scr_tabpfn = create_reaction_tabpfn 