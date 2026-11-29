from pathlib import Path
import os
import sys
import importlib.util
import numpy as np
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Try to load our data processing modules
try:
    from .tensor_manifold_projection import TensorManifoldProjector as CatalystDataProcessor
    logger.debug("Loaded catalyst data processing utilities")
except ImportError:
    logger.debug("Catalyst data processing utilities not available")
    
    # Define stub class to avoid errors if the module is missing
    class CatalystDataProcessor:
        def __init__(self, *args, **kwargs):
            pass

try:
    from .topological_invariant_transform import TopologicalInvariantTransformer as DataTransformer
    logger.debug("Loaded data transformation utilities")
except ImportError:
    logger.debug("Data transformation utilities not available")
    
    # Define stub class to avoid errors if the module is missing
    class DataTransformer:
        def __init__(self, *args, **kwargs):
            pass

try:
    from .variational_functional_optimization import VariationalFunctionalOptimizer as OutputCalibrator
    logger.debug("Loaded output calibration utilities")
except ImportError:
    logger.debug("Output calibration utilities not available")
    
    # Define stub class to avoid errors if the module is missing
    class OutputCalibrator:
        def __init__(self, *args, **kwargs):
            pass

try:
    from .hamiltonian_eigenvalue_modulation import HamiltonianEigenvalueModulator as ReactionDataHandler
    logger.debug("Loaded reaction data processing utilities")
except ImportError:
    logger.debug("Reaction data processing utilities not available")
    
    # Define stub class to avoid errors if the module is missing
    class ReactionDataHandler:
        def __init__(self, *args, **kwargs):
            pass

def _check_required_dependencies():
    """Check if required dependencies are available"""
    try:
        import numpy as np
        import torch
        return True
    except ImportError:
        return False

# Check dependencies availability
_dependencies_available = _check_required_dependencies()

def get_data_processor(seed=42, normalization_method='minmax', **kwargs):
    """
    Get a data processor for catalyst data.
    
    Parameters:
    -----------
    seed : int
        Random seed for reproducibility
    normalization_method : str
        Method for normalizing data
    **kwargs : dict
        Additional parameters for the processor
        
    Returns:
    --------
    CatalystDataProcessor
        A configured data processor
    """
    return CatalystDataProcessor(
        seed=seed,
        normalization_method=normalization_method,
        **kwargs
    )

def get_data_transformer(transform_method='standard', key_seed=None, **kwargs):
    """
    Get a data transformer for advanced data processing.
    
    Parameters:
    -----------
    transform_method : str
        Method for transforming data
    key_seed : int, optional
        Seed for reproducible transformations
    **kwargs : dict
        Additional parameters for the transformer
        
    Returns:
    --------
    DataTransformer
        A configured data transformer
    """
    return DataTransformer(
        transform_method=transform_method,
        key_seed=key_seed,
        **kwargs
    )

def get_output_calibrator(calibration_level='standard', **kwargs):
    """
    Get an output calibrator for model predictions.
    
    Parameters:
    -----------
    calibration_level : str
        Level of calibration to apply
    **kwargs : dict
        Additional parameters for the calibrator
        
    Returns:
    --------
    OutputCalibrator
        A configured output calibrator
    """
    return OutputCalibrator(
        calibration_level=calibration_level,
        **kwargs
    )

def get_reaction_handler(correction_level='standard', temp_range=(150, 550), **kwargs):
    """
    Get a reaction data handler for temperature-conversion data.
    
    Parameters:
    -----------
    correction_level : str
        Level of data correction to apply
    temp_range : tuple
        Expected temperature range in °C
    **kwargs : dict
        Additional parameters for the handler
        
    Returns:
    --------
    ReactionDataHandler
        A configured reaction data handler
    """
    return ReactionDataHandler(
        correction_level=correction_level,
        temp_range=temp_range,
        **kwargs
    )

# Expose factory functions and backward compatibility aliases
__all__ = [
    'get_data_processor', 
    'get_data_transformer', 
    'get_output_calibrator',
    'get_reaction_handler'
]

# Backward compatibility
get_catalyst_processor = get_data_processor
get_secure_transformer = get_data_transformer 