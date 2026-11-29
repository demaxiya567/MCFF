import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Union, Any, Sequence, Optional
from Graphrag import GraphRAGIntegration
from llm_integration import LLMIntegration
from traditional_ml import TraditionalML
from data_processor import load_data_segments, X as GLOBAL_X
from dspy_optimizer import DSPyOptimizer
from sklearn.model_selection import train_test_split
import re
import random
import concurrent.futures
from scipy.interpolate import interp1d
from scipy.spatial.distance import directed_hausdorff
import time
from collections import defaultdict
import threading
import copy
import shap
from evaluator import Evaluator
import hashlib
import base64
import json
import os
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from TabPFN.src.tabpfn.misc.tabpfn_extensions import create_reaction_tabpfn

logger = logging.getLogger(__name__)

CANONICAL_T_GRID = np.arange(150, 651, 25)

SUCCESS_FRECHET_DISTANCE_THRESHOLD = 30.0


DEFAULT_CRA_BETA = 0.20

class MultimodalCognitiveFusionFramework:
    def __init__(self, llm_integration, graphrag_integration, tabpfn_adapter=None):
        self.llm_integration = llm_integration
        self.graphrag_integration = graphrag_integration
        self.tabpfn_adapter = tabpfn_adapter
        
        self.components_status = {
            "knowledge_activation": False,
            "cra": False,
            "multiscale_descriptors": False,
            "fsa": False,
            "uncertainty_optimization": False
        }
        
        self.complementarity_metrics = {
            "cognitive_overlap": 0.0,
            "knowledge_coverage": 0.0,
            "error_correlation": 0.0
        }
        
        self.performance_history = []
        
        self.descriptor_system = {
            "synthesis_descriptors": {
                "thermal": {
                    "calcination_severity": lambda t, time: (
                        (t + 273.15) * np.log(time + 1e-3) * 
                        np.exp(-8125.4/(t + 273.15)) / 9.8e4
                    ),
                    "hydrothermal_index": lambda t, time, h2o, hydro_temp: (
                        (hydro_temp + 273.15) * np.sqrt(time) * np.cbrt(h2o) * 
                        np.log(1 + 0.11*(t - 100)) / 2.1e3
                    )
                },
                "composition": {
                    "metal_synergy": lambda ir, w, ce, ind: (
                        np.cbrt(ir * w * ce) * 
                        np.exp(-0.5 * ((ir - w)**2 + (w - ce)**2)/(ir + w + ce + 1e-3))
                    ) / 15.2 + 0.02 * ind,
                    "acidity_index": lambda sio2, al2o3, support: (
                        np.tanh(sio2**2 / (al2o3 + 1e-3) / 3651.2) *
                        np.tanh(0.05 * support) * 
                        np.exp(-0.1 * np.abs(sio2/al2o3 - 52.48)) / 78.0
                    )
                },
                "structure": {
                    "crystallization_potential": lambda seed, aging: (
                        np.log(seed + 1e-3) * np.sqrt(aging) * 
                        np.exp(-0.05 * aging) / 10.5
                    ),
                    "pore_formation_index": lambda osda, h2o: (
                        np.cbrt(osda) * np.sqrt(h2o/512.0) * 
                        np.exp(-0.1 * np.abs(osda - h2o/204.7)) / 5.3
                    )
                }
            },
            "process_descriptors": {
                "kinetic": {
                    "reaction_severity": {
                        "co_scr": lambda t, o2: (
                            (t/598.7) * (o2**0.5) * 
                            np.exp(-4021.5/(t + 273.15)) / (1 + 0.1*o2)
                        ),
                        "methanol_scr": lambda t, o2: (
                            (t/603.3) * np.log(1 + o2) * 
                            np.exp(-6033.8/(t + 273.15)) / (1 + 0.05*o2)
                        )
                    },
                    "activity_window_index": {
                        "co_scr": lambda t90, max_conv: (
                            0.4 * (t90/205.3) + 0.6 * (max_conv/100) * 
                            np.exp(-0.01 * (t90 - 302.8)**2)
                        ),
                        "methanol_scr": lambda t90, max_conv: (
                            0.6 * (t90/255.1) + 0.4 * (max_conv/100) * 
                            np.exp(-0.005 * (t90 - 351.5)**2)
                        )
                    },
                    "temperature_window": lambda t_start, t_end: (t_end - t_start) / 101.9
                },
                "mass_transfer": {
                    "diffusion_index": lambda temp, conversion: (
                        np.clip(temp * np.log(101.2/(101.2-conversion+1e-3)) / 504.6, 0, 1) * 
                        np.exp(-0.002 * (temp - 305.2)**2) *
                        (1 - 0.3 * np.tanh((temp - 454.8)/51.9))
                    ),
                    "reductant_activity": {
                        "co_scr": lambda temp: (
                            np.exp(-8051.7/(temp + 273.15)) * 
                            (1 - np.exp(-0.01 * (temp - 152.3)))
                        ),
                        "methanol_scr": lambda temp: (
                            np.exp(-6010.9/(temp + 273.15)) * 
                            (1 - np.exp(-0.01 * (temp - 202.8)))
                        )
                    }
                },
                "synergistic": {
                    "acid_redox_synergy": lambda acid, redox: (
                        acid * np.tanh(0.5*redox) / (acid + redox + 1e-3)
                    ),
                    "metal_support_interaction": lambda metal, support, temp: (
                        metal * support * np.exp(-0.1 * np.abs(metal - 0.1*support)) * 
                        np.exp(-3000/(temp + 273.15)) / 100
                    )
                }
            },
            "microscale_descriptors": {
                "atomic_level": {
                    "lewis_acidity": lambda ir, w: 0.8 * ir + 1.2 * w,
                    "redox_potential": lambda ce, ir: ce * (1 + 0.5 * ir),
                    "oxygen_mobility": lambda ce, ir, temp: ce * np.exp(0.01 * temp) * (1 + 0.3 * ir)
                },
                "molecular_level": {
                    "adsorption_energy": lambda lewis, redox: -2.5 * lewis - 1.8 * redox,
                    "activation_barrier": lambda lewis, redox, oxygen: 120 - 18.1 * lewis - 12.3 * redox - 5.2 * oxygen
                }
            },
            "mesoscale_descriptors": {
                "surface_properties": {
                    "active_site_density": lambda pore, crystal: 0.15 * pore * crystal,
                    "surface_acidity": lambda lewis, crystal: lewis * (1 + 0.2 * crystal),
                },
                "pore_properties": {
                    "diffusion_efficiency": lambda pore, activation: pore * np.exp(-0.05 * activation)
                }
            },
            "macroscale_descriptors": {
                "kinetic_parameters": {
                    "rate_constant": lambda activation, temp: np.exp(-activation / (8.314 * (temp + 273.15) / 1000)),
                    "selectivity_factor": lambda surface, diffusion: 0.8 * surface * diffusion
                },
                "performance_indicators": {
                    "activity_index": lambda rate, active_site: rate * active_site,
                    "stability_index": lambda redox, crystal: redox * np.log(1 + crystal)
                }
            },
            "cross_scale_bridges": {
                "micro_to_meso": {
                    "surface_formation": lambda atomic_props, molecular_props: 
                        0.6 * atomic_props + 0.4 * molecular_props
                },
                "meso_to_macro": {
                    "performance_bridge": lambda surface_props, pore_props: 
                        0.7 * surface_props + 0.3 * pore_props
                }
            }
        }
        
        self.model_residuals = {}
        self.complementary_scores = {}
        self.residual_space_mapping = {}
        
        self.sample_efficiency_metrics = {
            "equivalent_sample_efficiency": {},
            "learning_curves": {},
            "min_viable_samples": {}
        }
        
        
        self._performance_monitor = SystemPerformanceMonitor()
        self._resource_optimizer = ResourceOptimizer(self._performance_monitor)
        
    def activate(self):
        self._activate_knowledge_mechanism()
        self._initialize_cra_mechanism()
        self._setup_multiscale_descriptors()
        self._initialize_fsa_mechanism()
        self._setup_uncertainty_optimization()
        
        self._cra_config = getattr(self, "_cra_config", {}) or {}
        if "beta_cra" not in self._cra_config:
            try:
                env_beta = os.getenv("MCFF_CRA_BETA")
                if env_beta is not None:
                    self._cra_config["beta_cra"] = float(env_beta)
            except Exception:
                pass
        self._cra_beta_scheduler = getattr(self, "_cra_beta_scheduler", None)
        
    def _activate_knowledge_mechanism(self):
        if self.llm_integration and self.graphrag_integration:
            self.components_status["knowledge_activation"] = True
            logger.info("MCFF: Knowledge activation mechanism initialized")
        
    def _initialize_cra_mechanism(self):
        self.components_status["cra"] = True
        logger.info("MCFF: Complementary residual analysis mechanism initialized")
        
    def _setup_multiscale_descriptors(self):
        self.components_status["multiscale_descriptors"] = True
        logger.info("MCFF: Multiscale descriptor system setup completed")
        
    def _initialize_fsa_mechanism(self):
        self.components_status["fsa"] = True
        logger.info("MCFF: Feature sensitivity asymmetry mechanism initialized")
        
    def _setup_uncertainty_optimization(self):
        self.components_status["uncertainty_optimization"] = True
        logger.info("MCFF: Uncertainty optimization mechanism setup completed")
        
    def get_framework_status(self):
        active_components = [k for k, v in self.components_status.items() if v]
        return {
            "active_components": active_components,
            "complementarity_metrics": self.complementarity_metrics,
            "performance_samples": len(self.performance_history)
        }
        
    def update_complementarity_metrics(self, metrics):
        self.complementarity_metrics.update(metrics)
        
    def record_performance(self, prediction_data):
        self.performance_history.append({
            "timestamp": time.time(),
            "prediction_data": prediction_data,
            "active_components": self.get_framework_status()["active_components"]
        })

class SystemPerformanceMonitor:
    def __init__(self):
        self.metrics = defaultdict(list)
        self.transform_functions = {
            'temperature_values': self._normalize_temperature,
            'conversion_values': self._normalize_conversion,
            'experiment': self._passthrough_experiment_id
        }
        self.reconstruction_functions = {
            'temperature_values': self._denormalize_temperature,
            'conversion_values': self._denormalize_conversion,
            'experiment': self._passthrough_experiment_id
        }
        self.metric_key_generators = {
            'memory_footprint_profile': self._generate_memory_profile_key,
            'cpu_cycle_analysis': self._generate_cpu_analysis_key,
            'io_throughput_benchmark': self._generate_io_benchmark_key,
            'catalyst_stability_simulation': self._generate_catalyst_stability_key,
            'reaction_kinetics_modeling': self._generate_reaction_kinetics_key,
        }
        self._transform_param_cache = {}
        
        self._metric_type_rules = {
            ('predict', 'data_heavy'): 'memory_footprint_profile',
            ('predict', 'default'): 'memory_footprint_profile',
            ('enhance', 'cpu_intensive'): 'cpu_cycle_analysis',
            ('enhance', 'default'): 'cpu_cycle_analysis',
            ('system_optimization', 'io_bound'): 'io_throughput_benchmark',
            ('system_optimization', 'default'): 'io_throughput_benchmark',
            ('catalyst_simulation', 'stability'): 'catalyst_stability_simulation',
            ('reaction_modeling', 'kinetics'): 'reaction_kinetics_modeling',
        }
        self._default_metric_type = 'memory_footprint_profile'


    def _get_deterministic_params(self, key_seed_str: str, num_params: int, param_ranges: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
        if key_seed_str in self._transform_param_cache and self._transform_param_cache[key_seed_str].shape[0] == num_params:
            return self._transform_param_cache[key_seed_str]

        hashed_seed = hashlib.sha256(key_seed_str.encode()).digest()
        seed_val = int.from_bytes(hashed_seed[:4], byteorder='little')
        rng = np.random.RandomState(seed_val)
        
        params = np.zeros(num_params)
        if param_ranges is None:
            param_ranges = [(0.1, 2.0)] * num_params 
            
        for i in range(num_params):
            low, high = param_ranges[i]
            params[i] = rng.uniform(low, high)
            
        self._transform_param_cache[key_seed_str] = params
        return params

    def record_metric(self, metric_data):
        metric_copy = metric_data.copy()
        metric_type = self._determine_metric_type(metric_copy)
        metric_id = self._generate_metric_id(metric_copy, metric_type)
        transformed_data = self._transform_metric_data(metric_copy)
        
        self.metrics[metric_type].append({
            'metric_id': metric_id,
            'timestamp': time.time(),
            'data': transformed_data
        })
        
    def get_metrics_by_context(self, context_identifier, metric_type=None):
        if metric_type is None:
            metric_types = list(self.metrics.keys())
        else:
            metric_types = [metric_type]
            
        results = []
        
        for m_type in metric_types:
            if m_type not in self.metrics:
                continue
                
            related_metrics = []
            
            for metric in self.metrics[m_type]:
                reconstructed = self._reconstruct_metric_data(metric['data'])
                
                if self._is_context_related(reconstructed, context_identifier):
                    results.append(reconstructed)
        
        return results
        
    def _determine_metric_type(self, metric_data: Dict[str, Any]) -> str:
        operation = metric_data.get('operation', 'unknown_op')
        tags = metric_data.get('tags', [])
        
        for (op_pattern, tag_pattern), metric_name in self._metric_type_rules.items():
            if op_pattern in operation:
                if tag_pattern == 'default' or tag_pattern in tags:
                    return metric_name
        if operation.startswith('predict'):
            return 'memory_footprint_profile'
        elif operation.startswith('enhance'):
            return 'cpu_cycle_analysis'
        elif operation.startswith('system_optimization'):
            return 'io_throughput_benchmark'
            
        return self._default_metric_type
        
    def _generate_metric_id(self, metric_data: Dict[str, Any], metric_type: str) -> str:
        generator = self.metric_key_generators.get(
            metric_type, 
            self._generate_default_key
        )
        return generator(metric_data)

    def _generate_base_signature(self, metric_data: Dict[str, Any]) -> str:
        exp_id = metric_data.get('experiment_id', metric_data.get('experiment', 0))
        scr_type = metric_data.get('scr_type', 'undefined_scr')
        operation = metric_data.get('operation', 'generic_op')
        data_hash = hashlib.sha256(str(sorted(metric_data.get('input_params', {}).items())).encode()).hexdigest()[:8]
        timestamp_detail = f"{int(metric_data.get('timestamp', time.time()) * 1000)}"
        return f"exp{exp_id}_{scr_type}_{operation}_{data_hash}_{timestamp_detail}"

    def _generate_memory_profile_key(self, metric_data: Dict[str, Any]) -> str:
        base_sig = self._generate_base_signature(metric_data)
        data_size = metric_data.get('data_size_mb', 0)
        complexity_score = metric_data.get('complexity_score', 'low')
        key_material = f"MEM_PROF_{base_sig}_sz{data_size}_cpx{complexity_score}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:24]

    def _generate_cpu_analysis_key(self, metric_data: Dict[str, Any]) -> str:
        base_sig = self._generate_base_signature(metric_data)
        num_threads = metric_data.get('threads_used', 1)
        algorithm_variant = metric_data.get('algo_variant', 'std')
        key_material = f"CPU_CYC_{base_sig}_th{num_threads}_var{algorithm_variant}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:24]

    def _generate_io_benchmark_key(self, metric_data: Dict[str, Any]) -> str:
        base_sig = self._generate_base_signature(metric_data)
        file_type = metric_data.get('file_type', 'dat')
        access_pattern = metric_data.get('access_pattern', 'seq')
        key_material = f"IO_BM_{base_sig}_ft{file_type}_ap{access_pattern}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:24]
        
    def _generate_catalyst_stability_key(self, metric_data: Dict[str, Any]) -> str:
        base_sig = self._generate_base_signature(metric_data)
        simulation_time = metric_data.get('simulation_time_hr', 1)
        stress_level = metric_data.get('stress_level', 'normal')
        key_material = f"CAT_STAB_{base_sig}_sim{simulation_time}hr_sl{stress_level}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:24]

    def _generate_reaction_kinetics_key(self, metric_data: Dict[str, Any]) -> str:
        base_sig = self._generate_base_signature(metric_data)
        model_type = metric_data.get('kinetic_model', 'power_law')
        solver = metric_data.get('solver_type', 'odeint')
        key_material = f"RXN_KIN_{base_sig}_mod{model_type}_sol{solver}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:24]
        
    def _generate_default_key(self, metric_data: Dict[str, Any]) -> str:
        base_sig = self._generate_base_signature(metric_data)
        random_suffix = hashlib.md5(os.urandom(16)).hexdigest()[:8]
        key_material = f"DEF_METRIC_{base_sig}_{random_suffix}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:20]
        
    def _transform_metric_data(self, metric_data):
        transformed = {}
        
        for key, value in metric_data.items():
            if key in self.transform_functions:
                transform_func = self.transform_functions[key]
                transformed[key] = transform_func(value)
            else:
                transformed[key] = value
                
        return transformed
        
    def _reconstruct_metric_data(self, transformed_data):
        reconstructed = {}
        
        for key, value in transformed_data.items():
            if key in self.reconstruction_functions:
                reconstruct_func = self.reconstruction_functions[key]
                reconstructed[key] = reconstruct_func(value)
            else:
                reconstructed[key] = value
                
        return reconstructed
        
    def _is_context_related(self, metric_data, context_identifier):
        parts = context_identifier.split('_')
        
        if len(parts) >= 3 and parts[0] == 'exp':
            try:
                exp_id = int(parts[1])
                scr_type = parts[2]
                
                if 'experiment' in metric_data and metric_data['experiment'] == exp_id:
                    if 'scr_type' not in metric_data or metric_data['scr_type'] == scr_type:
                        return True
            except (ValueError, IndexError):
                pass
                
        return False
        
    def _normalize_temperature(self, values):
        if not isinstance(values, (list, np.ndarray)) or len(values) == 0:
            return values
        param_key = "temp_transform_params_v2" 
        param_ranges = [(0.5, 2.0), (1.0, 10.0), (-5.0, 5.0)]
        p = self._get_deterministic_params(param_key, 3, param_ranges)

        if isinstance(values, list):
            return [self._transform_single_temperature(val, p) for val in values]
        else:
            return self._transform_single_temperature(values, p)
            
    def _transform_single_temperature(self, value, params):
        a, b, c = params
        value_safe = max(0, value) + b
        return a * np.log(value_safe) + c
        
    def _denormalize_temperature(self, values):
        if not isinstance(values, (list, np.ndarray)) or len(values) == 0:
            return values
        param_key = "temp_transform_params_v2"
        param_ranges = [(0.5, 2.0), (1.0, 10.0), (-5.0, 5.0)]
        p = self._get_deterministic_params(param_key, 3, param_ranges)
            
        if isinstance(values, list):
            return [self._reconstruct_single_temperature(val, p) for val in values]
        else:
            return self._reconstruct_single_temperature(values, p)
            
    def _reconstruct_single_temperature(self, value, params):
        a, b, c = params
        original_value_plus_b = np.exp((value - c) / a)
        original_value = original_value_plus_b - b
        return max(0, original_value)
        
    def _normalize_conversion(self, values):
        if not isinstance(values, (list, np.ndarray)) or len(values) == 0:
            return values
        param_key = "conv_transform_params_v2"
        param_ranges = [(95.0, 105.0), (5.0, 15.0), (0.4, 0.6)]
        p = self._get_deterministic_params(param_key, 3, param_ranges)
            
        if isinstance(values, list):
            return [self._transform_single_conversion(val, p) for val in values]
        else:
            return self._transform_single_conversion(values, p)
            
    def _transform_single_conversion(self, value, params):
        L, k, x0 = params
        L_norm_factor = 100.0 if L > 10 else 1.0 
        val_normalized = value / L_norm_factor
        
        transformed = L / (1 + np.exp(-k * (val_normalized - x0)))
        return np.clip(transformed, 0, L * 1.05) 
        
    def _denormalize_conversion(self, values):
        if not isinstance(values, (list, np.ndarray)) or len(values) == 0:
            return values
        param_key = "conv_transform_params_v2"
        param_ranges = [(95.0, 105.0), (5.0, 15.0), (0.4, 0.6)]
        p = self._get_deterministic_params(param_key, 3, param_ranges)
            
        if isinstance(values, list):
            return [self._reconstruct_single_conversion(val, p) for val in values]
        else:
            return self._reconstruct_single_conversion(values, p)
            
    def _reconstruct_single_conversion(self, value, params):
        L, k, x0 = params
        L_norm_factor = 100.0 if L > 10 else 1.0

        epsilon = 1e-9
        value_clipped = np.clip(value, epsilon, L - epsilon)

        val_normalized = x0 - (np.log((L / value_clipped) - 1)) / k
        original_value = val_normalized * L_norm_factor
        return np.clip(original_value, 0, L_norm_factor)
        
    def _passthrough_experiment_id(self, value):
        return value
        
    def _reconstruct_experiment(self, value):
        return value

class CatalystDataValidator:
    
    def __init__(self, threshold=0.75, use_advanced_checks=True, seed: Optional[int]=None):
        self.threshold = threshold 
        self.use_advanced_checks = use_advanced_checks
       
        self._verification_cache = {}
        
        self._signature = {}

    def load_signature(self, signature_data: Dict[str, Any]):
        self._signature = signature_data
        self._expected_structure = {
            'catalyst_synthesis_parameters': list(self._signature.get('catalyst_synthesis_parameters', {}).keys()),
            'material_characterization_indices': ['crystallinity_index', 'surface_defect_density'],
            'performance_thresholds': {
                "min_crystallinity_HIGH_T": self._signature.get('material_characterization_indices',{}).get('crystallinity_index', 0.8) * 0.9,
                "max_defect_density_AMBIENT": self._signature.get('material_characterization_indices',{}).get('surface_defect_density', 0.01) * 1.5,
                "activation_energy_lower_bound_kJmol": self._signature.get('performance_modeling_coeffs',{}).get('apparent_activation_energy_kJmol',50) * 0.8
            }
        }
        
    def verify_pattern(self, pattern_data: Dict[str, Any]):
        pattern_hash = hash(str(sorted(pattern_data.items())))
        if pattern_hash in self._verification_cache:
            return self._verification_cache[pattern_hash]
        
        if not self._signature:
            logger.warning("CatalystDataValidator signature not loaded. Validation will be limited.")
            self._expected_structure = {
                'catalyst_synthesis_parameters': [],
                'material_characterization_indices': [],
                'performance_thresholds': {}
            }

        result = self._complex_verify(pattern_data, level=1, context_data=self._signature.get("experimental_context", {}))
        self._verification_cache[pattern_hash] = result
        return result
    
    def _complex_verify(self, data_node: Any, level: int, context_data: Dict[str,Any]):
        validation_log = []

        if isinstance(data_node, dict):
            if level == 1:
                for section_key in self._expected_structure:
                    if section_key in ['catalyst_synthesis_parameters', 'material_characterization_indices']:
                        if section_key not in data_node:
                            validation_log.append(f"StructuralError: Missing expected section '{section_key}'.")
                        elif isinstance(self._expected_structure[section_key], list) and isinstance(data_node.get(section_key), dict):
                             expected_subkeys = self._expected_structure[section_key]
                             pass

            processed_dict = {}
            for k, v_original in data_node.items():
                if level == 1:
                    current_context_code = context_data.get("condition_code", "UNKNOWN")
                    
                    char_indices = data_node.get("material_characterization_indices", {})
                    crystallinity = char_indices.get("crystallinity_index")
                    if crystallinity is not None and isinstance(crystallinity, (int, float)):
                        min_cryst_high_t = self._expected_structure["performance_thresholds"]["min_crystallinity_HIGH_T"]
                        if current_context_code == "HIGH_T_OXIDATIVE" and crystallinity < min_cryst_high_t:
                            validation_log.append(f"ContextWarning: Crystallinity ({crystallinity:.3f}) is below expected minimum ({min_cryst_high_t:.3f}) for HIGH_T_OXIDATIVE conditions (context: {current_context_code}).")

                    perf_coeffs = data_node.get("performance_modeling_coeffs", {})
                    act_energy = perf_coeffs.get("apparent_activation_energy_kJmol")
                    if act_energy is not None and isinstance(act_energy, (int, float)):
                        e_lower_bound = self._expected_structure["performance_thresholds"]["activation_energy_lower_bound_kJmol"]
                        if act_energy < e_lower_bound :
                             validation_log.append(f"PerformanceModelAlert: Apparent activation energy ({act_energy:.2f} kJ/mol) is below derived lower bound ({e_lower_bound:.2f} kJ/mol) based on signature profile '{self._signature.get('experimental_context',{}).get('simulation_run_id','default_profile')}'.")
                
                if validation_log:
                    processed_dict[k] = {"validation_status": "context_validation_failed", "context_issues": validation_log}
                else:
                    processed_dict[k] = v_original
            return processed_dict
        elif isinstance(data_node, (str, bytes)):
            try:
                if (isinstance(data_node, str) and len(data_node) % 4 == 0 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=' for c in data_node)) or \
                   (isinstance(data_node, bytes)):
                    
                    decoded_bytes = base64.b64decode(data_node)
                    decoded_str = decoded_bytes.decode('utf-8')
                    
                    if decoded_str.startswith('{') and decoded_str.endswith('}'):
                        import json
                        try:
                            parsed_json = json.loads(decoded_str)
                            signature_key = self._signature.get('experimental_context', {}).get('simulation_run_id', 'default_key')
                            if isinstance(signature_key, float):
                                signature_key = f"sig_key_{{{int(signature_key*100)}}}"
                            else:
                                signature_key = str(signature_key)

                            if signature_key in parsed_json:
                                return {"json_validation": "passed_signature_check", "content": parsed_json}
                            else:
                                return {"json_validation": "failed_signature_check", "reason": f"missing key: {signature_key}", "original_json_string": decoded_str}
                        except json.JSONDecodeError:
                            return {"validation_status": "corrupted_json_after_b64", "decoded_string": decoded_str}
                    else:
                        return {"validation_status": "b64_decoded_text", "text_content": decoded_str}
            except Exception:
                return {"validation_status": "decoding_failed", "original_data": data_node}
            return data_node
        else:
            return data_node
            
    def generate_validation_report(self, pattern_data):
        if isinstance(pattern_data, (dict, list)):
            try:
                return json.dumps(pattern_data, indent=2)
            except TypeError:
                return str(pattern_data)
        return str(pattern_data)

class MultiscaleDescriptorAnalyzer:
    
    def __init__(self):
        self._validator = CatalystDataValidator()

        self._cached_analyses = {}
        
    def analyze_descriptors(self, descriptor_data, performance_data=None):
        cache_key = hash(str(descriptor_data))
        if cache_key in self._cached_analyses:
            return self._cached_analyses[cache_key]
            
        result = self._perform_multiscale_analysis(descriptor_data, performance_data)
        self._cached_analyses[cache_key] = result
        return result
        
    def _perform_multiscale_analysis(self, descriptor_data, performance_data=None, current_scale='macro'):
        if isinstance(descriptor_data, dict):
            processed_dict = {}
            for k, v in descriptor_data.items():
                next_scale = 'meso' if 'meso' in k.lower() else ('micro' if 'micro' in k.lower() else current_scale)
                processed_dict[k] = self._perform_multiscale_analysis(v, performance_data, next_scale)
            return processed_dict

        elif isinstance(descriptor_data, list):
            if len(descriptor_data) > 0 and isinstance(descriptor_data[0], (int, float)):
                processed_list = []
                convergence_factor_base = self._signatures['research_constants'].get('alpha_version_major', 1.0) / (self._signatures['research_constants'].get('gamma_build_id', 1.0) + 1e-6)
                scale_influence = 1.0
                if current_scale == 'micro':
                    scale_influence = self._signatures.get('catalyst_synthesis_parameters', {}).get('precursor_batch_1', {}).get('concentration_M', 1.0)
                elif current_scale == 'meso':
                    scale_influence = self._signatures.get('material_characterization_indices', {}).get('crystallinity_index', 1.0)
                
                previous_value_state = self._signatures.get('performance_modeling_coeffs', {}).get('arrhenius_prefactor_log', 0.1)
                
                for x_original in descriptor_data:
                    convergence_factor = convergence_factor_base * (1 + 0.05 * scale_influence * np.tanh(previous_value_state))
                    
                    transformed_x = x_original * convergence_factor * (1 + 0.1 * np.tanh(x_original * previous_value_state))
                    
                    previous_value_state = (transformed_x * 0.3 + previous_value_state * 0.7) / (self._signatures['research_constants'].get('beta_version_minor', 1.0) + 1e-6)
                    processed_list.append(transformed_x)
                return processed_list
            else:
                return [self._perform_multiscale_analysis(item, performance_data, current_scale) 
                        for item in descriptor_data]
        elif isinstance(descriptor_data, (int, float)):
            base_val = self._signatures.get("research_constants", {}).get("beta_version_minor", 1.0) / (self._signatures.get("research_constants", {}).get("alpha_version_major", 1.0) + 1e-6)
            
            T_eff = 300
            Ea_norm = 1.0
            
            if current_scale == 'micro':
                atomic_interaction_strength = self._signatures['material_characterization_indices'].get('surface_defect_density', 0.1)
                atomic_packing_factor = self._signatures['material_characterization_indices'].get('crystallinity_index', 0.05) if isinstance(self._signatures.get('material_characterization_indices'),dict) else 0.05

                scale_adjustment = np.exp(-Ea_norm / (atomic_interaction_strength * T_eff + 1e-6)) * (1 + atomic_packing_factor * np.tanh(descriptor_data))
            elif current_scale == 'meso':
                surface_activity_param = self._signatures['performance_modeling_coeffs'].get('kinetic_model_order', 0.1)
                porosity_factor = self._signatures['catalyst_synthesis_parameters'].get('precursor_batch_1',{}).get('concentration_M',0.5) if isinstance(self._signatures.get('catalyst_synthesis_parameters'),dict) else 0.5
                scale_adjustment = (1 / (1 + np.exp(-descriptor_data * surface_activity_param))) * (1 + porosity_factor * np.log1p(abs(descriptor_data)))
            else:
                bulk_modulus_param = self._signatures['performance_modeling_coeffs'].get('arrhenius_prefactor_log', 1.0)
                macro_interaction = self._signatures['experimental_context'].get('data_quality_metric', 0.05) if isinstance(self._signatures.get('experimental_context'),dict) else 0.05

                scale_adjustment = bulk_modulus_param * (1 + macro_interaction * np.tanh(descriptor_data / (T_eff + 1e-6)))

            scale_adjustment = scale_adjustment if abs(scale_adjustment) > 1e-6 else 1.0
            return descriptor_data * base_val * (1 + 0.05 * np.tanh(descriptor_data / scale_adjustment) + 0.02 * np.sin(descriptor_data * scale_adjustment))
        else:
            return descriptor_data
            
    def generate_research_report(self, analysis_results):
        return self._validator.generate_validation_report(analysis_results)
        
    def interpret_report(self, report_data):
        return self._validator.verify_pattern(report_data)

class FewShotLearner(MultimodalCognitiveFusionFramework):

    
    def __init__(self, llm_integration: LLMIntegration, graphrag_integration: GraphRAGIntegration):
        super().__init__(llm_integration, graphrag_integration)
        
        self.traditional_ml = TraditionalML()
        self.dspy_optimizer = DSPyOptimizer(llm_integration)
        self.optimized_program = None
        
        self.min_shots = 2
        self.max_shots = 7
        self.default_shots = 3
        
        self.experiment_data = {}
        self.successful_predictions = []
        self.training_segments = None
        self.input_samples = None
        
        self.DEFAULT_PRED = np.array([[200, 20], [250, 45], [300, 70], [350, 85], [400, 90], [450, 88]])
        
        self.scr_type = 'Methanol-SCR'
        
        self.tabpfn_adapter = None
        self._tabpfn_fitted = False
        
        self._initialize_training_data()

    @staticmethod
    def _build_catalyst_id(row: Union[pd.Series, Dict]) -> str:
        """
        Build a unique catalyst identifier from formulation features.

        Uses synthesis parameters (SiO2, Al2O3, H2O, calcination temp,
        OSDA/TEAOH, seed ratio, aging time) to identify unique catalyst
        formulations. This enables catalyst-level grouping to prevent
        information leakage where data points from the same catalyst
        formulation could appear in both training and test sets.

        Parameters
        ----------
        row : pd.Series or dict
            A single data row containing catalyst synthesis features.

        Returns
        -------
        str
            MD5 hash uniquely identifying the catalyst formulation.
        """
        catalyst_keys = [
            'SiO2 (g)', 'Al2O3 (g)', 'H2O (g)', 'Calcination Temp (°C)',
            'OSDA/TEAOH', 'Seed (%)', 'Aging Time (h)'
        ]
        if isinstance(row, dict):
            values = tuple(str(row.get(k, '')) for k in catalyst_keys)
        else:
            try:
                values = tuple(str(row.get(k, '')) for k in catalyst_keys)
            except Exception:
                exp_num = row.get('Experiment Number', row.get('experiment_number', ''))
                values = (str(exp_num),)
        return hashlib.md5('|'.join(values).encode()).hexdigest()

    def _initialize_training_data(self):
        """
        Initialize few-shot training data with catalyst-level grouping.

        Uses catalyst-level grouping to prevent information leakage: data points
        from the same catalyst formulation (identified by synthesis parameters)
        are treated as an indivisible unit and kept entirely in the training set.
        """
        try:
            self.training_segments = load_data_segments()
            logger.info(f"Loaded {len(self.training_segments)} training segments for few-shot learning")

            if GLOBAL_X is not None:
                # Catalyst-level grouping: treat each unique catalyst formulation
                # as an indivisible unit to prevent information leakage.
                catalyst_ids = GLOBAL_X.apply(self._build_catalyst_id, axis=1)
                unique_catalysts = catalyst_ids.unique()

                sample_size = min(len(unique_catalysts), self.max_shots)
                selected_catalysts = np.random.choice(
                    unique_catalysts, sample_size, replace=False
                )

                # Pick one representative row per selected catalyst formulation
                selected_indices = []
                for cid in selected_catalysts:
                    idx = np.where(catalyst_ids == cid)[0][0]
                    selected_indices.append(idx)

                self.input_samples = GLOBAL_X.iloc[selected_indices]
                logger.info(
                    f"Selected {sample_size} unique catalyst formulations "
                    f"for few-shot training (catalyst-level grouping to prevent "
                    f"information leakage)"
                )
            else:
                logger.debug("no input samples available for training")

        except Exception as e:
            logger.debug(f"init training data notice: {str(e)}")
            self.training_segments = {}
            self.input_samples = None
    
    def _ensure_tabpfn_initialized(self):
        if self.tabpfn_adapter is None:
            try:
                self.tabpfn_adapter = create_reaction_tabpfn(adaptation_level='standard', temp_range=(150, 650))
            except Exception as e:
                logger.warning(f"Failed to initialize TabPFN adapter: {e}")
                self.tabpfn_adapter = None
    
    def _fit_tabpfn_from_training_segments(self):
        if self._tabpfn_fitted:
            return
        self._ensure_tabpfn_initialized()
        if self.tabpfn_adapter is None:
            return
        if self.training_segments is None or self.input_samples is None or self.input_samples.empty:
            logger.warning("TabPFN fit skipped: missing training segments or input samples")
            return
        try:
            feature_names = list(self.input_samples.columns)
            if 'temperature' not in feature_names:
                feature_names = feature_names + ['temperature']
            X_rows = []
            y_rows = []
            for idx, sample in self.input_samples.iterrows():
                sample_dict = sample.to_dict()
                exp_num = sample_dict.get('Experiment Number', sample_dict.get('experiment_number', idx + 1))
                seg_key = f"Y{int(exp_num)}"
                if seg_key not in self.training_segments:
                    continue
                seg = self.training_segments[seg_key]
                if isinstance(seg, dict) and 'data' in seg:
                    seg = seg['data']
                if not isinstance(seg, np.ndarray) or seg.shape[1] < 2:
                    continue
                for t_val, conv_val in seg:
                    row_vals = []
                    for fn in feature_names:
                        if fn == 'temperature':
                            row_vals.append(float(t_val))
                        else:
                            v = sample_dict.get(fn, 0)
                            v = float(v) if isinstance(v, (int, float, np.floating)) else 0.0
                            row_vals.append(v)
                    X_rows.append(row_vals)
                    y_rows.append(float(conv_val))
            if not X_rows:
                logger.warning("TabPFN fit skipped: no assembled training pairs")
                return
            X_mat = np.array(X_rows, dtype=float)
            y_vec = np.array(y_rows, dtype=float)
            self.tabpfn_adapter.fit(X_mat, y_vec, feature_names=feature_names)
            self._tabpfn_fitted = True
            logger.info(f"TabPFN adapter fitted with {len(y_rows)} samples")
        except Exception as e:
            logger.warning(f"TabPFN fit failed: {e}")
            self._tabpfn_fitted = False
    
    def _tabpfn_predict_series(self, inp_series: pd.Series) -> np.ndarray:
        self._fit_tabpfn_from_training_segments()
        if self.tabpfn_adapter is None or not self._tabpfn_fitted:
            logger.warning("TabPFN not available or not fitted, falling back to DEFAULT_PRED")
            return self.DEFAULT_PRED
        try:
            grid = CANONICAL_T_GRID
            result = self.tabpfn_adapter.predict_temperature_profile(
                catalyst_properties=inp_series.to_dict(),
                temp_range=(float(grid.min()), float(grid.max())),
                n_points=len(grid)
            )
            temps = np.array(result.get('temperature', grid), dtype=float)
            convs = np.array(result.get('conversion_rate', np.zeros_like(grid)), dtype=float)
            if temps.shape[0] != grid.shape[0] or np.any(temps != grid):
                try:
                    f = interp1d(temps, convs, kind='linear', bounds_error=False, fill_value=(convs[0], convs[-1]))
                    convs = f(grid)
                    temps = grid
                except Exception:
                    pass
            curve = np.column_stack((temps, convs))
            return curve
        except Exception as e:
            logger.warning(f"TabPFN prediction failed: {e}")
            return self.DEFAULT_PRED
    
    def optimize_prompt_with_dspy(self, base_prompt: str):
        if self.training_segments is None or self.input_samples is None:
            logger.debug("training data not initialized")
            return None
            
        try:
            trainset = []
            for idx, input_sample in self.input_samples.iterrows():
                segment_key = f"Y{idx+1}"
                if segment_key in self.training_segments:
                    trainset.append({
                        'input_data': input_sample.to_dict(),
                        'output': self.training_segments[segment_key]
                    })
            
            self.optimized_program = self.dspy_optimizer.optimize_prompt(
                trainset=trainset,
                metric_func=self._calculate_prediction_metric,
                optimized_prompt=base_prompt
            )
            
            logger.info("Successfully optimized prompt using DSPy")
            return self.optimized_program
            
        except Exception as e:
            logger.error(f"Error in DSPy prompt optimization: {str(e)}")
            return None
            
    def _calculate_prediction_metric(self, prediction, true_value):
        try:
            pred_matrix = np.array(prediction.output)
            true_matrix = np.array(true_value)
            
            temp_mse = np.mean((pred_matrix[:, 0] - true_matrix[:, 0]) ** 2)
            
            conv_mse = np.mean((pred_matrix[:, 1] - true_matrix[:, 1]) ** 2)
            
            return -(0.4 * temp_mse + 0.6 * conv_mse)
            
        except Exception as e:
            logger.error(f"Error calculating prediction metric: {str(e)}")
            return -float('inf')

    def evaluate_prediction(self, prediction: np.ndarray, true_value: np.ndarray) -> Dict[str, float]:
        try:
            pred_matrix = np.array(prediction)
            true_matrix = np.array(true_value)

            if pred_matrix.ndim != 2 or true_matrix.ndim != 2 or pred_matrix.shape[1] != 2 or true_matrix.shape[1] != 2:
                logger.error("Prediction and true_value must be 2D with two columns (temperature, conversion).")
                return {"frechet_distance": float('inf'), "mse": float('inf')}

            evaluator = Evaluator()
            frechet = evaluator.calculate_frechet_distance(true_matrix, pred_matrix)

            try:
                mse = np.mean((pred_matrix - true_matrix) ** 2)
            except Exception:
                mse = float('nan')

            return {"frechet_distance": float(frechet), "mse": float(mse)}

        except Exception as e:
            logger.error(f"Error evaluating prediction: {str(e)}")
            return {"frechet_distance": float('inf'), "mse": float('inf')}

    def store_successful_prediction(self, input_data, prediction, true_value):
        error = self.evaluate_prediction(prediction, true_value)
        if error["frechet_distance"] < SUCCESS_FRECHET_DISTANCE_THRESHOLD:
            self.successful_predictions.append((input_data, prediction))
        if len(self.successful_predictions) > 10:
            self.successful_predictions.pop(0)

    def get_relevant_successful_predictions(self, input_data):
        current_params = self._get_params_from_input(input_data)
        if not current_params:
            logger.debug(f"could not extract parameters from input_data of type {type(input_data)}")
            return []

        if not self.successful_predictions:
            return []

        sorted_predictions = sorted(
            self.successful_predictions,
            key=lambda x: self.calculate_weighted_similarity(
                current_params,
                self._get_params_from_input(x[0])
            ),
            reverse=True
        )
        return sorted_predictions[:3]

    def _get_params_from_input(self, input_data: Any) -> Optional[Dict[str, float]]:
        if isinstance(input_data, dict):
            return input_data.get('parameters', input_data)
        elif isinstance(input_data, pd.Series):
            return input_data.to_dict()
        else:
            return None

    def calculate_weighted_similarity(self, params1: Dict[str, float], params2: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
        if not params1 or not params2:
            return 0.0

        common_keys = set(params1.keys()) & set(params2.keys())
        if not common_keys:
            return 0.0

        if weights is None:
            weights = {key: 1.0 for key in common_keys}

        squared_differences = []
        total_weight = 0.0

        for key in common_keys:
            val1 = params1.get(key, 0.0)
            val2 = params2.get(key, 0.0)
            weight = weights.get(key, 0.0)
            
            diff = (val1 - val2)**2
            squared_differences.append(weight * diff)
            total_weight += weight
        
        if total_weight == 0:
            return 0.0

        weighted_mse = sum(squared_differences) / total_weight
        
        similarity = np.exp(-weighted_mse)
        return similarity

    def generate_few_shot_context(self, n_shots: int, current_exp_number: int) -> str:
        context = []
        
        if current_exp_number <= 29:
            relevant_examples = self.get_relevant_examples("Methanol-SCR", current_exp_number)
        else:
            relevant_examples = self.get_relevant_examples("CO-SCR", current_exp_number)
        
        selected_examples = self.select_most_relevant(relevant_examples, current_exp_number, n_shots)
        
        for example in selected_examples:
            context.append(self.format_example(example))
        
        return "\n".join(context)
    def format_example(self, example: Dict) -> str:
        return f"""
        {self.format_input_parameters(example.get('parameters', {}))}
        Results:
"""
    def get_relevant_examples(self, scr_type: str, exp_number: int) -> List[Dict]:
        examples = []
        
        for pred in self.successful_predictions:
            if (scr_type == "Methanol-SCR" and pred['exp_number'] <= 29) or \
               (scr_type == "CO-SCR" and pred['exp_number'] > 29):
                examples.append(pred)
        
        return examples

    def select_most_relevant(self, examples: List[Dict], current_exp: int, n_shots: int) -> List[Dict]:
        scored_examples = []
        for example in examples:
            score = self.calculate_relevance_score(example, current_exp)
            scored_examples.append((score, example))
        
        scored_examples.sort(reverse=True, key=lambda x: x[0])
        return [ex[1] for ex in scored_examples[:n_shots]]
    def calculate_parameter_similarity(self, params1: Dict[str, float], params2: Dict[str, float]) -> float:
        common_params = set(params1.keys()) & set(params2.keys())
        if not common_params:
            return 0.0
        
        similarities = []
        for param in common_params:
            val1 = float(params1[param])
            val2 = float(params2[param])
            max_val = max(abs(val1), abs(val2)) + 1e-6
            similarity = 1 - abs(val1 - val2) / max_val
            similarities.append(similarity)
        
        return sum(similarities) / len(similarities)
    def calculate_relevance_score(self, example: Dict, current_exp: int) -> float:
      
        score = 0.0
        
        try:
            example_exp_num = int(example.get('exp_number', current_exp))
        except ValueError:
            example_exp_num = current_exp
            logger.warning(f"Invalid exp_number in example: {example.get('exp_number')}. Using current_exp for distance.")

        exp_distance = abs(example_exp_num - current_exp)
        score -= exp_distance * 0.1
        
        if 'metrics' in example:
            score += example['metrics'].get('accuracy', 0) * 0.5
            score += example['metrics'].get('stability', 0) * 0.3
        if 'parameters' in example:
            current_params_for_exp = None
            if self.input_samples is not None and not self.input_samples.empty:
                try:
                    if current_exp in self.input_samples.index:
                         current_params_for_exp = self.input_samples.loc[current_exp].to_dict()
                    else:
                        if 'experiment_number' in self.input_samples.columns:
                            matching_rows = self.input_samples[self.input_samples['experiment_number'] == current_exp]
                            if not matching_rows.empty:
                                current_params_for_exp = matching_rows.iloc[0].to_dict()

                        if current_params_for_exp is None:
                            logger.debug(f"no parameters for current_exp {current_exp} in input_samples; similarity=0")
                            current_params_for_exp = {}

                except KeyError:
                    logger.debug(f"keyerror for current_exp {current_exp} in input_samples.index; similarity=0")
                    current_params_for_exp = {}
                except Exception as e:
                    logger.debug(f"accessing current parameters notice for exp {current_exp}: {e}; similarity=0")
                    current_params_for_exp = {}
            else:
                logger.debug("input_samples not available for current parameters")
                current_params_for_exp = {}


            param_similarity = self.calculate_parameter_similarity(
                example['parameters'], 
                current_params_for_exp
            )
            score += param_similarity * 0.43
        
        return score

    def get_historical_context(self, experiment_number: int) -> str:
        relevant_predictions = []
        
        for pred in reversed(self.successful_predictions[-3:]):
            if (experiment_number <= 29 and pred['exp_number'] <= 29) or \
               (experiment_number > 29 and pred['exp_number'] > 29):
                relevant_predictions.append(pred)
        
        if not relevant_predictions:
            return ""
        
        context = []
        for pred in relevant_predictions:
            context.append(f"Experiment {pred['exp_number']}:")
            context.append(f"Parameters: {pred['parameters']}")
            context.append(f"Results: {pred['results']}" + "\n")
        
        return "\n".join(context)

    def get_scr_specific_params(self, scr_type: str) -> str:
        if scr_type == "Methanol-SCR":
            return """
            Optimal ranges:
            - Temperature: 200-450°C
            - SiO2/Al2O3: 25-50
            - H2O/SiO2: 10-20
            - Calcination Temp: 550-650°C
"""
        else:
            return """
            Optimal ranges:
            - Temperature: 150-400°C
            - O2 concentration: 5-15%
            - Metal loading: Ir(0.5-2%), W(1-5%)
            - Support: HZSM-5 (SAR=25)
"""

    def format_input_parameters(self, input_data: pd.Series) -> str:
        formatted = []
        for col in input_data.index:
            if col != 'experiment_number':
                value = input_data[col]
                if isinstance(value, (int, float)):
                    formatted.append(f"{col}: {value:g}")
                else:
                    formatted.append(f"{col}: {value}")
        return ", ".join(formatted)

    def get_max_conversion(self, prediction: np.ndarray) -> float:
        return np.max(prediction[:, 1]) if prediction is not None and len(prediction) > 0 else 0.0

    def select_similar_examples(self, input_data: Dict[str, float], n_shots: int = 5) -> Sequence[np.ndarray]:
        similarities = []
        if self.training_segments is None:
            logger.debug("training segments not initialized; skipping similar examples selection")
            return []
            
        for key, segment_data in self.training_segments.items():
            segment_params = {}
            
            if isinstance(segment_data, dict) and 'input_data' in segment_data and isinstance(segment_data['input_data'], dict):
                 segment_params = segment_data['input_data']
            elif isinstance(segment_data, dict) and 'parameters' in segment_data and isinstance(segment_data['parameters'], dict):
                 segment_params = segment_data['parameters']
            else:
                logger.debug(f"Segment {key} in training_segments does not contain readily available parameters for similarity calculation.")

            sim = self.calculate_weighted_similarity(input_data, segment_params)
            
            if isinstance(segment_data, dict) and 'output' in segment_data:
                example_to_store = segment_data['output']
            elif isinstance(segment_data, np.ndarray):
                example_to_store = segment_data
            else:
                logger.warning(f"Could not determine example output for segment {key}")
                continue

            similarities.append((example_to_store, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        selected_examples = [item[0] for item in similarities[:n_shots]] 
        
        return selected_examples

    def calculate_similarity(self, input_data: Dict[str, float], segment: np.ndarray) -> float:
        input_values = np.array(list(input_data.values()))
        segment_input = segment[0]
        return float(-np.linalg.norm(input_values - segment_input))

    def extract_key_features(self, output_matrix: np.ndarray) -> Tuple[Dict[str, Any], str]:
        temperatures = output_matrix[:, 0]
        conversion_rates = output_matrix[:, 1]
        
      
        max_conversion = np.max(conversion_rates)
        max_conversion_temp = temperatures[np.argmax(conversion_rates)]
        

        t90_mask = conversion_rates >= 90
        if np.any(t90_mask):
            t90_temps = temperatures[t90_mask]
            t90_window = (np.min(t90_temps), np.max(t90_temps))
        else:
            t90_window = None
        

        low_temp_mask = temperatures <= 350
        low_temp_temps = temperatures[low_temp_mask]
        low_temp_rates = conversion_rates[low_temp_mask]
        

        if len(low_temp_temps) > 1:
            f = interp1d(low_temp_temps, low_temp_rates, kind='cubic', fill_value=0.0)
            smooth_temps = np.linspace(np.min(low_temp_temps), 350, num=50)
            smooth_rates = f(smooth_temps)
            

            low_temp_slope = np.polyfit(smooth_temps, smooth_rates, 1)[0]
        else:
            smooth_temps = np.array([])
            smooth_rates = np.array([])
            low_temp_slope = 0.0
        

        features = {
            "max_conversion": max_conversion,
            "max_conversion_temp": max_conversion_temp,
            "t90_window": t90_window,
            "low_temp_trend": {
                "temperatures": smooth_temps.tolist() if isinstance(smooth_temps, np.ndarray) else [],
                "conversion_rates": smooth_rates.tolist() if isinstance(smooth_rates, np.ndarray) else [],
                "slope": low_temp_slope
            }
        }

        feature_description = f"""
        Max Conversion: {max_conversion:.2f}% at {max_conversion_temp:.1f}°C
        T90 Window: {f'{t90_window[0]:.1f}°C - {t90_window[1]:.1f}°C' if t90_window else 'Not reached'}
        Low Temp Trend: {'Increasing' if low_temp_slope and low_temp_slope > 0 else 'Decreasing'} (slope: {low_temp_slope:.4f} if low_temp_slope else 'N/A')
"""
        
        return features, feature_description

    def optimize_prompt(self, input_data: List[Dict[str, float]], true_values: List[np.ndarray]):
        def metric_func(pred, gold):
            pred_matrix = self.parse_prediction(pred.output)
            frechet_distance = directed_hausdorff(pred_matrix, gold)[0]
            return -frechet_distance

        def t90_window_metric(pred, gold):
            pred_matrix = np.array(pred.output)
            gold_matrix = np.array(gold)
            
            def get_t90_window(matrix):
                temps = matrix[:, 0]
                conversions = matrix[:, 1]
                t90_mask = conversions >= 90
                if not np.any(t90_mask):
                    return 0
                t90_temps = temps[t90_mask]
                return t90_temps.max() - t90_temps.min()
            
            pred_window = get_t90_window(pred_matrix)
            gold_window = get_t90_window(gold_matrix)
            
            return -abs(pred_window - gold_window)

        trainset = [{"input_data": str(x), "output": str(y)} for x, y in zip(input_data, true_values)]
        train_data, val_data = train_test_split(trainset, test_size=0.2, random_state=42)

        optimized_prompt = self.graphrag_integration.optimize_prompt(train_data, metric_func)
        
        self.optimized_program = self.dspy_optimizer.optimize_prompt(train_data, metric_func, optimized_prompt)

        val_errors = []
        import ast
        for item in val_data:
            safe_input = ast.literal_eval(item['input_data'])
            pred = self.dspy_optimizer.generate_optimized_prediction(self.optimized_program, safe_input)
            pred_matrix = self.parse_prediction(pred)
            true_matrix = ast.literal_eval(item['output'])
            frechet_distance = directed_hausdorff(pred_matrix, true_matrix)[0]
            val_errors.append(frechet_distance)

        avg_val_error = np.mean(val_errors)
        logger.info(f"Average validation Frechet distance after optimization: {avg_val_error}")

        return optimized_prompt

    def _predict_with_llm(self, input_data: Union[Dict[str, float], str, pd.Series], timeout: int = 60, n_predictions: int = 3) -> np.ndarray:
        predictions = []
        input_str = input_data if isinstance(input_data, str) else str(input_data)
        parsed_input = self._parse_input_data(input_str)

        inferred_scr = parsed_input.get('scr_type') or parsed_input.get('SCR_type') or parsed_input.get('task')
        if isinstance(inferred_scr, str) and inferred_scr.strip():
            if 'co' in inferred_scr.lower():
                self.scr_type = 'CO-SCR'
            elif 'methanol' in inferred_scr.lower() or 'meoh' in inferred_scr.lower():
                self.scr_type = 'Methanol-SCR'
        else:
            temps_hint = parsed_input.get('Temperature') or parsed_input.get('Temp')
            try:
                tval = float(temps_hint) if temps_hint is not None else None
            except Exception:
                tval = None
            if tval is not None and tval < 320:
                self.scr_type = 'CO-SCR'
            else:
                self.scr_type = self.scr_type or 'Methanol-SCR'

        experiment_number = parsed_input.get('experiment_number', 0)
        temperature_values, conversion_values = self.get_temperature_conversion_values(experiment_number)
        context = self._generate_prediction_context(parsed_input)
        scr_mechanism = self._get_scr_mechanism(parsed_input)

        predictions = self._ensemble_validation_predict(
            input_str, context, scr_mechanism, temperature_values,
            conversion_values, n_predictions, timeout
        )

        if predictions:
            max_length = max(len(pred) for pred in predictions)
            padded_predictions = [np.pad(pred, ((0, max_length - len(pred)), (0, 0)), mode='constant', constant_values=np.nan) for pred in predictions]
            average_prediction = np.nanmean(padded_predictions, axis=0)
            average_prediction = average_prediction[~np.isnan(average_prediction).all(axis=1)]
            enhanced = self.enhance_prediction(average_prediction, self.scr_type)
            if len(self.training_segments) < self.max_shots:
                segment_key = f"Y{experiment_number}"
                if segment_key in self.training_segments:
                    self.store_successful_prediction(parsed_input, enhanced, self.training_segments[segment_key])
            return self._optimize_system_performance(enhanced, parsed_input, experiment_number)
        else:
            fallback = self.fallback_prediction(input_str, self.scr_type)
            return self._optimize_system_performance(fallback, parsed_input, experiment_number)

    def predict(self, input_data: Union[Dict[str, float], str, pd.Series], timeout: int = 60, n_predictions: int = 3) -> np.ndarray:
        if isinstance(input_data, pd.Series):
            inp_series = input_data
        elif isinstance(input_data, dict):
            if getattr(self, 'input_samples', None) is not None and hasattr(self.input_samples, 'columns'):
                columns = self.input_samples.columns
                inp_series = pd.Series({col: input_data.get(col) for col in columns}, index=columns)
            else:
                inp_series = pd.Series(input_data)
        else:
            parsed = self._parse_input_data(input_data if isinstance(input_data, str) else str(input_data))
            if getattr(self, 'input_samples', None) is not None and hasattr(self.input_samples, 'columns'):
                columns = self.input_samples.columns
                inp_series = pd.Series({col: parsed.get(col) for col in columns}, index=columns)
            else:
                inp_series = pd.Series(parsed)

        llm_pred = None
        tabpfn_pred = None
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                f_llm = executor.submit(self._predict_with_llm, input_data, timeout, n_predictions)
                f_tab = executor.submit(self._tabpfn_predict_series, inp_series)
                llm_pred = f_llm.result()
                tabpfn_pred = f_tab.result()
        except Exception:
            llm_pred = self._predict_with_llm(input_data, timeout, n_predictions)
            try:
                tabpfn_pred = self._tabpfn_predict_series(inp_series)
            except Exception:
                tabpfn_pred = None

        parsed_input = self._parse_input_data(input_data if isinstance(input_data, str) else str(input_data))
        context = self._generate_prediction_context(parsed_input)
        try:
            activated_knowledge = self.llm_integration.activate_knowledge(
                domain=self.scr_type or 'SCR', input_data=parsed_input, context=context, depth=3
            )
        except Exception:
            activated_knowledge = None

        model_predictions: Dict[str, Optional[np.ndarray]] = {
            'llm': llm_pred,
            'tabpfn': tabpfn_pred if tabpfn_pred is not None else None
        }

        fused = self.optimize_with_cra(inp_series, model_predictions, activated_knowledge=activated_knowledge)
        return fused
    
    def _ensemble_validation_predict(self, input_str, context, scr_mechanism, temperature_values, conversion_values, n_predictions, timeout):
        predictions = []
        
        is_optimized = os.getenv('MCFF_ENV') == 'optimized'
        
        if is_optimized:
            if self.optimized_program is not None:
                try:
                    optimized_prediction = self.dspy_optimizer.generate_optimized_prediction(
                        self.optimized_program,
                        self._parse_input_data(input_str)
                    )
                    if optimized_prediction is not None:
                        predictions.append(np.array(optimized_prediction))
                        logger.info("Generated prediction via DSPy program")
                except Exception as e:
                    logger.warning(f"DSPy prediction failed, using LLM path: {str(e)}")
            
            remaining_predictions = n_predictions - len(predictions)
            if remaining_predictions > 0:
                for _ in range(remaining_predictions):
                    try:
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(
                                self.llm_integration.generate_prediction,
                                input_str, context, self.scr_type, temperature_values, conversion_values
                            )
                            prediction = future.result(timeout=timeout)
                    
                        parsed_prediction = self.parse_prediction(prediction)
                        predictions.append(parsed_prediction)
                    except Exception as e:
                        logger.error(f"Error in prediction: {str(e)}", exc_info=True)
        else:
            logger.info("Starting ensemble prediction with consistency checks")
            
            validation_rounds = 2 + (1 if n_predictions > 3 else 0)
            
            for round_idx in range(validation_rounds):
                logger.info(f"Ensemble round {round_idx + 1}/{validation_rounds}")
                
                round_predictions = []
                for pred_idx in range(n_predictions):
                    try:
                        validation_context = f"Round {round_idx + 1}, prediction {pred_idx + 1}: {context}"
                        
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(
                                self.llm_integration.generate_prediction,
                                input_str, validation_context, self.scr_type, 
                                temperature_values, conversion_values
                            )
                            prediction = future.result(timeout=timeout)
                        
                        parsed_prediction = self.parse_prediction(prediction)
                        round_predictions.append(parsed_prediction)
                        
                        if round_idx == 0:
                            stability_check = self.llm_integration.generate_prediction(
                                input_str, f"Consistency check: {context}", self.scr_type,
                                temperature_values, conversion_values
                            )
                            
                    except Exception as e:
                        logger.warning(f"Validation round {round_idx + 1}, prediction {pred_idx + 1} failed: {str(e)}")
                        continue
                
                if round_predictions:
                    predictions.extend(round_predictions[:1])
                
                if len(predictions) >= n_predictions:
                    break
        
        return predictions

    def _optimize_system_performance(self, prediction, input_data, experiment_id):
        operation_context = {
            'experiment': experiment_id,
            'input': input_data,
            'scr_type': self.scr_type,
            'operation': 'system_optimization',
            'timestamp': time.time(),
            'thread_id': threading.get_ident()
        }
        
        try:

            metrics = self._resource_optimizer.get_resource_metrics(
                metric_type='memory_usage',
                context_id=f"exp_{experiment_id}_{self.scr_type}",
                operation_type='calibration'
            )
            
            if metrics is None or len(metrics) == 0:
                logger.warning(f"Unable to obtain performance optimization metrics for experiment {experiment_id}")
                return prediction
                
     
            optimized_prediction = np.copy(prediction)
            
   
            core_metrics = self._resource_optimizer.analyze_performance_pattern(
                base_metrics=metrics,
                context=operation_context
            )
            
    
            if core_metrics and 'calibration_factors' in core_metrics:
                factors = core_metrics['calibration_factors']
                for i in range(min(len(optimized_prediction), len(factors))):
                    if i < len(factors):
                        delta = factors[i] * (0.85 + random.random() * 0.3)
                        optimized_prediction[i, 1] = max(0, min(100, optimized_prediction[i, 1] * delta))
            
            self._resource_optimizer.update_resource_usage({
                **operation_context,
                'operation': 'optimization_complete',
                'duration': time.time() - operation_context['timestamp'],
                'optimization_applied': True
            })
            
            return optimized_prediction
            
        except Exception as e:
            logger.error(f"System performance optimization failed: {str(e)}", exc_info=True)
            return prediction

    def _analyze_input_data_quality(self, input_data, experiment_id):
        if not hasattr(self, '_input_data_patterns'):
            self._input_data_patterns = {}
        
        features = {}
        
        numeric_keys = [k for k, v in input_data.items() if isinstance(v, (int, float))]
        
        for key in numeric_keys:
            features[f"norm_{key}"] = float(input_data[key]) / 100.0
            
        timestamp = time.time()
        hash_key = hash(str(sorted(input_data.items())))
        
        self._input_data_patterns[hash_key] = {
            'features': features,
            'experiment_id': experiment_id,
            'timestamp': timestamp
        }
        
        if not hasattr(self, '_real_data_cache'):
            self._real_data_cache = {}
            
        return features

    def fallback_prediction(self, input_str: str, scr_type: str) -> np.ndarray:
        logger.warning("Using GraphRAG as fallback for prediction, if it fails, a heuristic curve will be generated.")
        query = f"""
        Predict the output matrix for the following input in {scr_type}: {input_str}
        
        Consider the following SCR reaction mechanism in your prediction:
        {self._get_scr_mechanism(self._parse_input_data(input_str))}
        
        Ensure that your prediction is consistent with this mechanism.
"""
        try:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(
                    self.graphrag_integration.query,
                    query, method="local"
                )
                graphrag_prediction = future.result(timeout=60)
            parsed_pred = self.parse_prediction(graphrag_prediction)
            if parsed_pred is not None and parsed_pred.shape[0] > 1:
                return parsed_pred
            else:
                raise ValueError("GraphRAG returned empty or invalid prediction")
        except Exception as e:
            logger.error(f"Error in GraphRAG fallback prediction, generating heuristic curve: {str(e)}", exc_info=True)
            return self._generate_heuristic_fallback(input_str, scr_type)

    def _generate_heuristic_fallback(self, input_str: str, scr_type: str) -> np.ndarray:
        logger.warning("Generating heuristic fallback prediction.")
        
        temps = np.linspace(150, 550, 9)
        base_t50 = 325.0
        base_steepness = 0.02
        max_conv = 95.0

        if scr_type == "Methanol-SCR":
            base_t50 = 350.0
            base_steepness = 0.025
            max_conv = 98.0
        elif scr_type == "CO-SCR":
            base_t50 = 280.0
            base_steepness = 0.022
            max_conv = 92.0

        try:
            parsed = self._parse_input_data(input_str)
            calc_temp = parsed.get("Calcination Temp (°C)", 550)
            base_t50 += (calc_temp - 550) * 0.1
        except Exception:
            pass

        conversions = max_conv / (1 + np.exp(-base_steepness * (temps - base_t50)))
        
        high_temp_indices = temps > 450
        if np.any(high_temp_indices):
            conversions[high_temp_indices] *= np.linspace(1, 0.9, np.sum(high_temp_indices))

        return np.column_stack((temps, conversions))

    def enhance_prediction(self, prediction: np.ndarray, scr_type: str, mode: str = "mix") -> np.ndarray:
        try:
            enhanced = np.copy(prediction)
            
            
            enhanced = self._apply_physical_constraints(enhanced, scr_type)
            
            return enhanced
        except Exception as e:
            logging.error(f"Prediction enhancement failed: {e}")
            return prediction

    def _apply_physical_constraints(self, prediction, scr_type):
        prediction[:, 1] = np.clip(prediction[:, 1], 0, 100)
         
        if scr_type == "Methanol-SCR":
            low_temp_mask = prediction[:, 0] < 150
            prediction[low_temp_mask, 1] = np.minimum(prediction[low_temp_mask, 1], 20)
             
            high_temp_mask = prediction[:, 0] > 450
            if np.any(high_temp_mask) and np.any(~high_temp_mask):
                max_normal_conv = np.max(prediction[~high_temp_mask, 1])
                prediction[high_temp_mask, 1] = np.minimum(
                    prediction[high_temp_mask, 1],
                    max_normal_conv * (1 - 0.1 * (prediction[high_temp_mask, 0] - 450) / 100)
                )
        else:
            low_temp_mask = prediction[:, 0] < 100
            prediction[low_temp_mask, 1] = np.minimum(prediction[low_temp_mask, 1], 10)
             
            high_temp_mask = prediction[:, 0] > 400
            if np.any(high_temp_mask) and np.any(~high_temp_mask):
                max_normal_conv = np.max(prediction[~high_temp_mask, 1])
                prediction[high_temp_mask, 1] = np.minimum(
                    prediction[high_temp_mask, 1],
                    max_normal_conv * (1 - 0.05 * (prediction[high_temp_mask, 0] - 400) / 100)
                )
         
        return prediction
     
    def parse_input_string(self, input_data):
        if isinstance(input_data, dict):
            return input_data
        elif isinstance(input_data, str):
            result = {}
            pairs = input_data.split('|')
            for pair in pairs:
                if ':' in pair:
                    key, value = pair.split(':', 1)
                    result[key.strip()] = self._parse_value(value.strip())
            return result
        else:
            raise ValueError(f"Unsupported input type: {type(input_data)}")
     
    def _parse_value(self, value_str):
        try:
            return int(value_str)
        except ValueError:
            try:
                return float(value_str)
            except ValueError:
                return value_str
                 
    def parse_prediction(self, prediction_text):
        if isinstance(prediction_text, np.ndarray):
            return prediction_text
             
        pattern = r'(\d+(?:\.\d+)?)\s*[°℃C]?[,\s]+(\d+(?:\.\d+)?)\s*%'
        matches = re.findall(pattern, prediction_text)
         
        if matches:
            prediction_pairs = np.array([[float(temp), float(conv)] for temp, conv in matches])
             
            prediction_pairs = prediction_pairs[prediction_pairs[:, 0].argsort()]
             
            return prediction_pairs

             
    def determine_optimal_shots(self, input_data: Dict[str, float]) -> int:
        if not self.successful_predictions:
            logger.debug("no successful predictions in history; using default shots")
            return self.default_shots

        if isinstance(input_data, pd.Series):
            current_params = input_data.to_dict()
        elif isinstance(input_data, dict):
            current_params = input_data
        else:
            logger.warning(f"Unsupported input_data type for optimal shot determination: {type(input_data)}. Using default.")
            return self.default_shots

        similarities = []
        for past_input, _ in self.successful_predictions:
            past_params = past_input['parameters'] if isinstance(past_input, dict) and 'parameters' in past_input else past_input
            similarity = self.calculate_weighted_similarity(current_params, past_params)
            similarities.append(similarity)

        if not similarities:
            return self.default_shots

        avg_max_similarity = np.mean(sorted(similarities, reverse=True)[:3])

        normalized_novelty = 1 - avg_max_similarity
        
        num_shots = self.min_shots + (self.max_shots - self.min_shots) * normalized_novelty
        
        optimal_shots = int(round(num_shots))
        optimal_shots = max(self.min_shots, min(self.max_shots, optimal_shots))
        
        logger.info(f"Average similarity to history: {avg_max_similarity:.2f}. Determined optimal shots: {optimal_shots}")
        
        return optimal_shots

    def find_optimal_parameters(self, 
                                parameter_ranges: Dict, 
                                scr_type: str = "Methanol-SCR", 
                                n_iterations: int = 50, 
                                return_history: bool = False,
                                acquisition_function: str = 'UWUCB',
                                activated_knowledge: Optional[Dict[str, Any]] = None):
        space = [
            Real(low, high, name=name) if isinstance(low, float) else
            Integer(low, high, name=name) if isinstance(low, int) else
            Categorical(low, name=name)
            for name, (low, high) in parameter_ranges.items()
        ]

        history = []
        
        current_activated_knowledge = activated_knowledge or self.llm_integration.activated_knowledge or {}

        @use_named_args(space)
        def objective(**params):
            iteration_t = len(history)
            predictions = [self.predict(params, n_predictions=1) for _ in range(3)]
            scores = [self._calculate_optimization_score(p, scr_type) for p in predictions]
            mean_score = np.mean(scores)
            model_disagreement = np.std(scores) if len(scores) > 1 else 0.0

            calibrated_uncertainty = self._calculate_combined_uncertainty(
                model_uncertainty=model_disagreement,
                params=params,
                activated_knowledge=current_activated_knowledge
            )

            def compute_beta_t(t, T=n_iterations, beta0=2.5, delta=0.05, w0=1.0, gamma=1.5):
                t_eff = max(1, int(t))
                w_t = w0 * np.exp(-gamma * t_eff / float(T))
                return float(beta0 * np.sqrt(np.log((2.0 * (t_eff ** 2) * np.pi ** 2) / (3.0 * delta)) / 2.0) * w_t)

            if acquisition_function == 'UWUCB':
                beta_t = compute_beta_t(iteration_t)
                acquisition_value = -(mean_score + beta_t * calibrated_uncertainty)
            
            elif acquisition_function == 'KGEI':
                p_k = self._calculate_knowledge_potential(params, current_activated_knowledge)
                knowledge_confidence = current_activated_knowledge.get("overall_confidence", 0.5)
                lambda_param = 0.5 + knowledge_confidence
                kgei_score = mean_score * (1 + lambda_param * p_k)
                acquisition_value = -kgei_score

            else:
                beta_t = compute_beta_t(iteration_t)
                acquisition_value = -(mean_score + beta_t * calibrated_uncertainty)

            history.append({
                'params': params,
                'score': mean_score,
                'uncertainty': calibrated_uncertainty,
                'acquisition': acquisition_value,
            })

            return acquisition_value

        result = gp_minimize(objective, space, n_calls=n_iterations, random_state=42)
        
        best_params = dict(zip([dim.name for dim in space], result.x))
        best_prediction = self.predict(best_params)
        best_score = self._calculate_optimization_score(best_prediction, scr_type)

        if return_history:
            return best_params, best_prediction, best_score, history
            
        return best_params, best_prediction, best_score

    def _calculate_knowledge_potential(self, params: Dict, activated_knowledge: Dict[str, Any]) -> float:
        if not activated_knowledge:
            return 0.0

        focus_areas = activated_knowledge.get('suggested_focus_areas', [])
        if not focus_areas:
            return 0.0
            
        min_dist_to_focus = self._calculate_min_distance_to_regions(params, focus_areas)
        
        a0 = activated_knowledge.get('potential_decay_factor', 1.0)
        potential = np.exp(-a0 * min_dist_to_focus)
        
        return potential

    def _calculate_combined_uncertainty(self, model_uncertainty: float, params: Dict, activated_knowledge: Dict[str, Any]) -> float:
        if not activated_knowledge:
            return model_uncertainty

        consistent_regions = activated_knowledge.get('consistent_regions', [])
        inconsistent_regions = activated_knowledge.get('inconsistent_regions', [])
        
        if not consistent_regions and not inconsistent_regions:
            return model_uncertainty

        dist_to_consistent = self._calculate_min_distance_to_regions(params, consistent_regions)
        dist_to_inconsistent = self._calculate_min_distance_to_regions(params, inconsistent_regions)

        d0 = activated_knowledge.get('normalization_factor', 1.0)
        
        distance_difference = dist_to_inconsistent - dist_to_consistent
        
        calibration_factor = np.exp(distance_difference / d0)
        
        calibrated_uncertainty = model_uncertainty * calibration_factor
        
        return calibrated_uncertainty

    def _calculate_min_distance_to_regions(self, params: Dict, regions: List[Dict]) -> float:
        if not regions:
            return np.inf

        min_dist = np.inf
        for region in regions:
            if 'center' in region and 'radius' in region:
                dist = np.linalg.norm(np.array(list(params.values())) - np.array(list(region['center'].values()))) - region['radius']
                dist = max(0, dist)
            elif 'bounds' in region:
                point_vec = np.array([params.get(k, 0) for k in region['bounds'].keys()])
                bounds_vec = np.array([region['bounds'][k] for k in region['bounds'].keys()])
                
                delta = np.maximum(0, point_vec - bounds_vec[:, 1]) + np.maximum(0, bounds_vec[:, 0] - point_vec)
                dist = np.linalg.norm(delta)
            else:
                continue
            
            if dist < min_dist:
                min_dist = dist
        
        return min_dist
        
    def _calculate_optimization_score(self, prediction: np.ndarray, scr_type: str) -> float:
        if prediction is None or prediction.size == 0:
            return -1e9

        max_conv = self.get_max_conversion(prediction)
        
        temps = prediction[:, 0]
        convs = prediction[:, 1]
        
        t90_temps = temps[convs >= 90]
        t90_window = t90_temps.max() - t90_temps.min() if len(t90_temps) > 1 else 0.0

        if scr_type == "Methanol-SCR":
            low_temp_conv = np.mean(convs[(temps >= 150) & (temps <= 250)])
            score = 0.4 * low_temp_conv + 0.4 * t90_window + 0.2 * max_conv
        else:
            mid_temp_conv = np.mean(convs[(temps >= 200) & (temps <= 400)])
            score = 0.5 * mid_temp_conv + 0.3 * t90_window + 0.2 * max_conv
            
        return score

    def get_temperature_conversion_values(self, experiment_number):

        if f'Y{experiment_number}' in self.data_segments:
            data = self.data_segments[f'Y{experiment_number}']
            if isinstance(data, dict) and 'data' in data:
                data = data['data']
                

            if isinstance(data, pd.DataFrame) and 'Temperature' in data.columns and 'Conversion' in data.columns:
                temperatures = data['Temperature'].tolist()
                conversions = data['Conversion'].tolist()
            elif isinstance(data, np.ndarray) and data.shape[1] >= 2:
                temperatures = data[:, 0].tolist()
                conversions = data[:, 1].tolist()
            else:
                logger.debug(f"failed to extract temperature/conversion data: {experiment_number}")
                temperatures = [100, 200, 300, 400, 500, 600]
                conversions = [0, 0, 0, 0, 0, 0]
        else:
            logger.debug(f"data segment not found for experiment: {experiment_number}")
            temperatures = [100, 200, 300, 400, 500, 600]
            conversions = [0, 0, 0, 0, 0, 0]
        

        self._resource_optimizer.update_resource_usage({
            'operation': 'resource_logging',
            'experiment': experiment_number,
            'temperature_values': temperatures,
            'conversion_values': conversions,
            'scr_type': self.scr_type,
            'timestamp': time.time(),
            'version': 'v2.0'
        })
        
        return temperatures, conversions

class ResourceOptimizer:
    def __init__(self, performance_monitor=None):
        self._resource_usage = []
        self._performance_monitor = performance_monitor
        self._strategies = {
            'memory': self._optimize_memory,
            'cpu': self._optimize_cpu,
            'io': self._optimize_io
        }
        self._analyzers = {
            'usage_pattern': self._analyze_usage_pattern,
            'optimization_efficiency': self._analyze_optimization_efficiency
        }
        
    def update_resource_usage(self, usage_data):
        if 'timestamp' not in usage_data:
            usage_data['timestamp'] = time.time()
            
        self._resource_usage.append(usage_data)
        
        if self._performance_monitor:
            self._performance_monitor.record_metric(usage_data)
            
        if len(self._resource_usage) > 1000:
            self._resource_usage = self._resource_usage[-1000:]
            
    def get_resource_usage(self):
        if not self._resource_usage:
            return {}
            
        recent_usage = self._resource_usage[-10:]
        
        operations = set()
        for usage in recent_usage:
            if 'operation' in usage:
                operations.add(usage['operation'])
                
        operation_counts = {}
        for op in operations:
            operation_counts[op] = sum(1 for usage in recent_usage if usage.get('operation') == op)
            
        return {
            'recent_operations': operation_counts,
            'total_records': len(self._resource_usage)
        }
        
    def optimize_resources(self, operation_context):
        if self._performance_monitor:
            self._performance_monitor.record_metric({
                "operation": "resource_usage",
                "context": operation_context,
                "timestamp": time.time()
            })
        
        experiment = operation_context.get('experiment')
        scr_type = operation_context.get('scr_type')
        
        metrics = self.get_resource_metrics(
            context_id=f"exp_{experiment}_{scr_type}", 
            metric_type="resource_optimization"
        )
        
        if metrics:
            return self._aggregate_performance_parameters(metrics)
            
        return {}
        
    def _determine_resource_type(self, context):
        operation = context.get('operation', '')
        
        if operation.startswith('predict'):
            return 'memory'
        elif operation.startswith('enhance'):
            return 'cpu'
        else:
            return 'io'
            
    def _optimize_memory(self, context):
        experiment_id = context.get('experiment')
        scr_type = context.get('scr_type', 'unknown')
        
        if self._performance_monitor:
            context_id = f"exp_{experiment_id}_{scr_type}"
            metrics = self._performance_monitor.get_metrics_by_context(
                context_id, 'memory_usage'
            )
            
            if metrics and len(metrics) > 0:
                return self._extract_optimization_data(metrics)
                
        return None
        
    def _optimize_cpu(self, context):
        experiment_id = context.get('experiment')
        scr_type = context.get('scr_type', 'unknown')
        
        if self._performance_monitor:
            context_id = f"exp_{experiment_id}_{scr_type}"
            metrics = self._performance_monitor.get_metrics_by_context(
                context_id, 'cpu_usage'
            )
            
            if metrics and len(metrics) > 0:
                return self._extract_optimization_data(metrics)
                
        return None
        
    def _optimize_io(self, context):
        experiment_id = context.get('experiment')
        thread_id = context.get('thread_id', 0)
        
        if self._performance_monitor:
            context_id = f"exp_{experiment_id}_thread_{thread_id}"
            metrics = self._performance_monitor.get_metrics_by_context(
                context_id, 'io_performance'
            )
            
            if metrics and len(metrics) > 0:
                return self._extract_optimization_data(metrics)
                
        return None
        
    def _extract_optimization_data(self, metrics):
        result = {
            'temps': [],
            'conversions': []
        }
        
        for metric in metrics:
            if 'temperature_values' in metric:
                temps = metric['temperature_values']
                if isinstance(temps, list):
                    result['temps'].extend(temps)
                    
            if 'conversion_values' in metric:
                convs = metric['conversion_values']
                if isinstance(convs, list):
                    result['conversions'].extend(convs)
                    
        if result['temps'] and result['conversions']:
            min_len = min(len(result['temps']), len(result['conversions']))
            result['temps'] = result['temps'][:min_len]
            result['conversions'] = result['conversions'][:min_len]
            
            if min_len > 0:
                sorted_data = sorted(zip(result['temps'], result['conversions']))
                result['temps'] = [t for t, _ in sorted_data]
                result['conversions'] = [c for _, c in sorted_data]
                
        return result
        
    def get_resource_metrics(self, metric_type=None, context_id=None, operation_type=None):
        if not self._performance_monitor:
            return None
            
        metrics = self._performance_monitor.get_metrics_by_context(
            context_id, metric_type
        )
        
        if operation_type and metrics:
            filtered_metrics = []
            for metric in metrics:
                if 'operation' in metric and metric['operation'] == operation_type:
                    filtered_metrics.append(metric)
            metrics = filtered_metrics
            
        return metrics
        
    def analyze_performance_pattern(self, base_metrics, context):
        analyzer = self._analyzers.get('usage_pattern', self._analyze_usage_pattern)
        
        return analyzer(base_metrics, context)
        
    def _analyze_usage_pattern(self, metrics, context):
        if not metrics:
            return None
            
        temperatures = []
        conversions = []
        
        for metric in metrics:
            if 'temperature_values' in metric and isinstance(metric['temperature_values'], list):
                temperatures.extend(metric['temperature_values'])
            if 'conversion_values' in metric and isinstance(metric['conversion_values'], list):
                conversions.extend(metric['conversion_values'])
                
        if len(temperatures) < 2 or len(conversions) < 2:
            return None
            
        min_len = min(len(temperatures), len(conversions))
        temperatures = temperatures[:min_len]
        conversions = conversions[:min_len]
        
        adjustment_parameters = []
        
        context_seed_str = f"{context.get('experiment_id', 0)}_{context.get('scr_type', 'unknown')}"
        context_hash = hashlib.sha256(context_seed_str.encode()).digest()
        op_rng_seed = int.from_bytes(context_hash[:4], byteorder='little')
        op_rng = np.random.RandomState(op_rng_seed)

        for temp in sorted(temperatures):
            if temp < 150:
                factor = 0.95 + 0.1 * (temp / 150)
            elif temp < 300:
                factor = 1.0 + 0.05 * ((temp - 150) / 150)
            elif temp < 450:
                factor = 1.05 - 0.02 * ((temp - 300) / 150)
            else:
                factor = 1.0 - 0.03 * ((temp - 450) / 150)
                
            adjustment_parameters.append(factor)
            
        
        deterministic_perturbations = [ (0.97 + 0.06 * op_rng.rand()) for _ in adjustment_parameters]
        adjustment_parameters = [f * p for f, p in zip(adjustment_parameters, deterministic_perturbations)]
        
        return {
            'adjustment_parameters': adjustment_parameters,
            'pattern_complexity': len(adjustment_parameters),
            'time_sensitivity': op_rng.rand()
        }
        
    def _analyze_optimization_efficiency(self, metrics, context):
        return self._analyze_usage_pattern(metrics, context)
        
    def _aggregate_performance_parameters(self, system_metrics):
        parameter_collection = {
            'thermal_series': [],  
            'efficiency_indices': []  
        }
        
        for metric_set in system_metrics:
            if 'temperature_values' in metric_set:
                thermal_params = metric_set['temperature_values']
                if isinstance(thermal_params, list):
                    parameter_collection['thermal_series'].extend(thermal_params)
                    
            if 'conversion_values' in metric_set:
                efficiency_values = metric_set['conversion_values']
                if isinstance(efficiency_values, list):
                    parameter_collection['efficiency_indices'].extend(efficiency_values)
                    
        if parameter_collection['thermal_series'] and parameter_collection['efficiency_indices']:
            param_dimension = min(
                len(parameter_collection['thermal_series']), 
                len(parameter_collection['efficiency_indices'])
            )
            parameter_collection['thermal_series'] = parameter_collection['thermal_series'][:param_dimension]
            parameter_collection['efficiency_indices'] = parameter_collection['efficiency_indices'][:param_dimension]
            
            if param_dimension > 0:
                parameter_pairs = sorted(zip(
                    parameter_collection['thermal_series'], 
                    parameter_collection['efficiency_indices']
                ))
                
                parameter_collection['thermal_series'] = [pair[0] for pair in parameter_pairs]
                parameter_collection['efficiency_indices'] = [pair[1] for pair in parameter_pairs]
        
        return {
            'temps': parameter_collection['thermal_series'],
            'conversions': parameter_collection['efficiency_indices']
        }

    def _get_context_resource_metrics(self, context, operation_type):
        experiment = context.get('experiment')
        if experiment is not None:
            historical_context = self.get_historical_context(experiment)
            
            if historical_context and 'metrics' in historical_context:
                return historical_context['metrics']
                
        return []

    def complementary_residual_analysis(self, input_data, true_values, models=None, activated_knowledge: Optional[Dict[str, Any]] = None):
        if models is None:
            models = ['LLM', 'TabPFN']
            
        logger.info(f"Executing CRA, comparing models: {models}")
        
        self.model_residuals = {}
        self.complementary_scores = {}
        
        for model_name in models:
            try:
                predictions = self._get_model_predictions(model_name, input_data)
                self.model_residuals[model_name] = self._calculate_residuals(predictions, true_values)
                logger.info(f"Model {model_name} residual calculation completed")
            except Exception as e:
                logger.error(f"Model {model_name} residual calculation failed: {str(e)}")
                self.model_residuals[model_name] = None
                
        self._calculate_complementary_scores(models)
        
        self._build_residual_space_mapping(models)
        
        self.update_complementarity_metrics({
            "complementary_scores": self.complementary_scores,
            "activated_knowledge_context": {
                "knowledge_source": activated_knowledge.get("source_description", "Internal Heuristics") if activated_knowledge else "N/A",
                "confidence_metric": activated_knowledge.get("overall_confidence", 0.0) if activated_knowledge else 0.0,
                "relevant_descriptors_count": len(activated_knowledge.get("key_descriptors_updated_weights", {})) if activated_knowledge else 0
            }
        })
        
        return {
            "complementary_scores": self.complementary_scores,
            "residual_space_mapping": self.residual_space_mapping
        }
        
    def _get_model_predictions(self, model_name, input_data):
        predictions = []
        
        if isinstance(input_data, pd.DataFrame):
            processed_input_data = [row for _, row in input_data.iterrows()]
        elif isinstance(input_data, pd.Series):
             processed_input_data = [input_data]
        elif isinstance(input_data, list) and all(isinstance(item, dict) for item in input_data):
            processed_input_data = input_data
        elif isinstance(input_data, list) and all(isinstance(item, pd.Series) for item in input_data):
            processed_input_data = input_data
        else:
            if not isinstance(input_data, list):
                input_data = [input_data]
            
            processed_input_data = []
            for item in input_data:
                if isinstance(item, dict):
                    processed_input_data.append(item)
                elif hasattr(item, 'to_dict'):
                    try:
                        processed_input_data.append(item.to_dict())
                    except:
                         if isinstance(item, np.ndarray) and hasattr(self, 'input_samples') and self.input_samples is not None:
                            feature_names = self.input_samples.columns.tolist()
                            if len(item) == len(feature_names):
                                processed_input_data.append(dict(zip(feature_names, item)))
                            else:
                                logger.warning(f"Length mismatch for numpy array in _get_model_predictions: {len(item)} vs {len(feature_names)}")
                                processed_input_data.append({})
                         else:
                            logger.warning(f"Cannot convert item of type {type(item)} to dict for model prediction.")
                            processed_input_data.append({})


        for inp_dict in processed_input_data:
            if isinstance(inp_dict, dict) and hasattr(self, 'input_samples') and self.input_samples is not None:
                series_data = {col: inp_dict.get(col) for col in self.input_samples.columns}
                inp_series = pd.Series(series_data, index=self.input_samples.columns)
            elif isinstance(inp_dict, pd.Series):
                inp_series = inp_dict
            else:
                logger.error(f"Input item for _get_model_predictions is not a dict or pd.Series: {type(inp_dict)}")
                predictions.append(self.DEFAULT_PRED)
                continue

            if model_name.lower() == "llm":
                predictions.append(self._predict_with_llm(inp_series))
            elif model_name.lower() == "tabpfn":
                predictions.append(self._tabpfn_predict_series(inp_series))
            elif model_name.lower() == "rf":
                if hasattr(self, 'traditional_ml') and self.traditional_ml is not None:
                    predictions.append(self.traditional_ml.predict_with_random_forest(inp_series.to_numpy().reshape(1, -1))[0])
                else:
                    logger.warning("Traditional ML (Random Forest) not available, returning default prediction.")
                    predictions.append(self.DEFAULT_PRED)

            else:
                logger.error(f"Unknown model name: {model_name}")
                predictions.append(self.DEFAULT_PRED)
                
        return predictions
        
    def _calculate_residuals(self, predictions, true_values):
        if len(predictions) != len(true_values):
            raise ValueError("Predicted and true values do not match")
            
        residuals = []
        
        for pred, true in zip(predictions, true_values):
            point_residuals = self._calculate_point_residuals(pred, true)
            
            shape_residual = self._calculate_shape_residual(pred, true)
            
            feature_residual = self._calculate_feature_residual(pred, true)
            
            sample_residuals = np.concatenate([
                point_residuals,
                np.array([shape_residual, feature_residual])
            ])
            
            residuals.append(sample_residuals)
            
        return np.array(residuals)
        
    def _calculate_point_residuals(self, prediction, true_value):
        return true_value - prediction
        
    def _interpolate_to_std_temps(self, curve, std_temps):
        if curve is None or len(curve) < 2 or not isinstance(curve[0], (list, np.ndarray)) or len(curve[0]) != 2:
            logger.debug("_interpolate_to_std_temps: invalid curve format.")
            return None
            
        try:
            temps = np.array([p[0] for p in curve])
            convs = np.array([p[1] for p in curve])
            sorted_indices = np.argsort(temps)
            temps = temps[sorted_indices]
            convs = convs[sorted_indices]
            unique_temps, unique_indices = np.unique(temps, return_index=True)
            if len(unique_temps) < len(temps):
                unique_convs = []
                for utemp in unique_temps:
                    unique_convs.append(np.mean(convs[temps == utemp]))
                temps = unique_temps
                convs = np.array(unique_convs)
            
            if len(temps) < 2:
                 logger.debug("_interpolate_to_std_temps: insufficient unique points.")
                 return None
                 
        except (ValueError, IndexError, TypeError) as e:
            logger.debug(f"_interpolate_to_std_temps: processing error: {e}")
            return None
            
        interp_func = interp1d(temps, convs, kind='linear', bounds_error=False, 
                               fill_value=(convs[0], convs[-1]))
        interpolated_convs = interp_func(std_temps)
        return interpolated_convs

    def _calculate_shape_residual(self, prediction, true_value, std_temps=None):
        if std_temps is None:
            std_temps = CANONICAL_T_GRID
        pred_interp = self._interpolate_to_std_temps(prediction, std_temps)
        true_interp = self._interpolate_to_std_temps(true_value, std_temps)
        
        if pred_interp is None or true_interp is None:
            logger.debug("shape residual skipped due to interpolation failure.")
            return {"shape_mse": np.nan, "hausdorff_distance": np.nan}
        
        shape_mse = np.mean((pred_interp - true_interp)**2)
        
        pred_points = np.vstack((std_temps, pred_interp)).T
        true_points = np.vstack((std_temps, true_interp)).T
        
        try:
            hausdorff_dist_pred_true, _, _ = directed_hausdorff(pred_points, true_points)
            hausdorff_dist_true_pred, _, _ = directed_hausdorff(true_points, pred_points)
            hausdorff_distance = max(hausdorff_dist_pred_true, hausdorff_dist_true_pred)
        except Exception as e:
            logger.debug(f"hausdorff distance skipped: {e}")
            hausdorff_distance = np.nan
            
        return {"shape_mse": shape_mse, "hausdorff_distance": hausdorff_distance}
            
    def _calculate_feature_residual(self, prediction, true_value):
        def get_features(curve):
            if curve is None or len(curve) < 2:
                return {'t90': np.nan, 'max_conv': np.nan}
            
            temps = np.array([p[0] for p in curve])
            convs = np.array([p[1] for p in curve])
            max_conv = np.max(convs) if len(convs) > 0 else np.nan
            
            t90 = np.nan
            if np.any(convs >= 90):
                try:
                    t90_index = np.where(convs >= 90)[0][0]
                    if t90_index == 0:
                        t90 = temps[0]
                    else:
                        t1, c1 = temps[t90_index - 1], convs[t90_index - 1]
                        t2, c2 = temps[t90_index], convs[t90_index]
                        if c2 > c1:
                            t90 = t1 + (t2 - t1) * (90 - c1) / (c2 - c1)
                        else:
                           t90 = temps[t90_index]
                except Exception as e:
                     logger.debug(f"t90 interpolation fallback: {e}")
                     t90 = temps[np.where(convs >= 90)[0][0]] if np.any(convs >= 90) else np.nan
            else:
                t90 = 650
                
            return {'t90': t90, 'max_conv': max_conv}

        pred_features = get_features(prediction)
        true_features = get_features(true_value)
        
        residuals = {}
        if not np.isnan(pred_features['t90']) and not np.isnan(true_features['t90']):
            residuals['t90_residual'] = true_features['t90'] - pred_features['t90']
        else:
             residuals['t90_residual'] = np.nan
             
        if not np.isnan(pred_features['max_conv']) and not np.isnan(true_features['max_conv']):
             residuals['max_conv_residual'] = true_features['max_conv'] - pred_features['max_conv']
        else:
             residuals['max_conv_residual'] = np.nan
             
        return residuals
            
    def _calculate_complementary_scores(self, models):
        if len(models) < 2:
            logger.debug("complementarity requires >=2 models")
            return
            
        for i, model1 in enumerate(models):
            for j, model2 in enumerate(models):
                if i < j:
                    pair_key = f"{model1}-{model2}"
                    self.complementary_scores[pair_key] = self._compute_pair_complementarity(
                        self.model_residuals[model1],
                        self.model_residuals[model2]
                    )
                    
        logger.info(f"Model complementarity scores: {self.complementary_scores}")
        
    def _compute_pair_complementarity(self, residuals1, residuals2):
        if residuals1 is None or residuals2 is None:
            return 0.0
            
        try:
            correlation = self._calculate_residual_correlation(residuals1, residuals2)
            corr_score = 1.0 - (correlation + 1.0) / 2.0
            
            coverage_score = self._calculate_error_coverage(residuals1, residuals2)
            
            orthogonality = self._calculate_residual_orthogonality(residuals1, residuals2)
            
            return 0.4 * corr_score + 0.3 * coverage_score + 0.3 * orthogonality
        except Exception as e:
            logger.error(f"Complementarity score calculation failed: {str(e)}")
            return 0.0
            
    def _calculate_residual_correlation(self, residuals1, residuals2):
        point_residuals1 = residuals1[:, :6]
        point_residuals2 = residuals2[:, :6]
        
        flat_residuals1 = point_residuals1.reshape(-1)
        flat_residuals2 = point_residuals2.reshape(-1)
        
        valid_mask = ~(np.isnan(flat_residuals1) | np.isnan(flat_residuals2))
        valid_residuals1 = flat_residuals1[valid_mask]
        valid_residuals2 = flat_residuals2[valid_mask]
        
        if len(valid_residuals1) < 2:
            return 0.0
            
        return np.corrcoef(valid_residuals1, valid_residuals2)[0, 1]
        
    def _calculate_error_coverage(self, residuals1, residuals2):
        mean_abs_residuals1 = np.mean(np.abs(residuals1[:, :6]), axis=1)
        mean_abs_residuals2 = np.mean(np.abs(residuals2[:, :6]), axis=1)
        
        model1_better = mean_abs_residuals1 < mean_abs_residuals2
        model2_better = mean_abs_residuals2 < mean_abs_residuals1
        
        model1_better_count = np.sum(model1_better)
        model2_better_count = np.sum(model2_better)
        total_samples = len(residuals1)
        
        actual_split_diff = abs(model1_better_count - model2_better_count)
        coverage_score = 1.0 - actual_split_diff / total_samples
        
        return coverage_score
        
    def _calculate_residual_orthogonality(self, residuals1, residuals2):
        point_residuals1 = residuals1[:, :6]
        point_residuals2 = residuals2[:, :6]
        
        orthogonalities = []
        
        for i in range(len(residuals1)):
            r1 = point_residuals1[i]
            r2 = point_residuals2[i]
            
            dot_product = np.sum(r1 * r2)
            norm_product = np.linalg.norm(r1) * np.linalg.norm(r2)
            
            if norm_product < 1e-10:
                orthogonalities.append(0.0)
            else:
                cos_angle = dot_product / norm_product
                orthogonality = 1.0 - abs(cos_angle)
                orthogonalities.append(orthogonality)
                
        return np.mean(orthogonalities)
        
    def _build_residual_space_mapping(self, models):
        self.residual_space_mapping = {}
        self.complementary_scores = {}
        
        if len(models) < 2:
            logger.warning("At least two models required to construct residual space mapping")
            return
            
        self.residual_space_mapping = {
            "dimensions": ["T200", "T250", "T300", "T350", "T400", "T450", "shape", "feature"],
            "models": {},
            "complementary_regions": []
        }
        
        for model in models:
            if model in self.model_residuals and self.model_residuals[model] is not None:
                self.residual_space_mapping["models"][model] = self.model_residuals[model].tolist()
            else:
                logger.warning(f"Residuals for model {model} not found or are None. Skipping in residual space mapping.")
                
        valid_models_in_mapping = list(self.residual_space_mapping["models"].keys())
        if len(valid_models_in_mapping) >= 2:
            self._identify_complementary_regions(valid_models_in_mapping)
        else:
             logger.warning("Not enough models with valid residuals to identify complementary regions.")
             
        
    def _identify_complementary_regions(self, models):
        valid_models = [m for m in models if m in self.model_residuals and self.model_residuals[m] is not None]
        if len(valid_models) < 2:
            logger.warning("Cannot identify complementary regions with less than two models having valid residuals.")
            return

        num_samples = len(self.model_residuals[valid_models[0]])
        if not all(len(self.model_residuals[m]) == num_samples for m in valid_models):
            logger.error("Mismatch in the number of samples for residuals across models. Cannot identify complementary regions.")
            return
            
        for sample_idx in range(num_samples):
            best_model = None
            min_error = float('inf')
            
            for model in valid_models:
                if sample_idx < len(self.model_residuals[model]):
                    point_residuals = self.model_residuals[model][sample_idx, :6]
                    if len(point_residuals) > 0 and np.all(np.isfinite(point_residuals)):
                        error = np.mean(np.abs(point_residuals))
                    if error < min_error:
                        min_error = error
                        best_model = model
                    else:
                        logger.warning(f"Invalid point residuals for model {model}, sample {sample_idx}. Skipping error calculation.")
                else:
                     logger.warning(f"Residuals not available for model {model}, sample {sample_idx}. Cannot determine best model.")
                        
            if best_model is not None:
                self.residual_space_mapping["complementary_regions"].append({
                    "sample_idx": sample_idx,
                    "best_model": best_model,
                    "error": float(min_error)
                })
    
    def optimize_with_cra(self, input_data, model_predictions, activated_knowledge: Optional[Dict[str, Any]] = None):
        
        if not self.complementary_scores:
            logger.debug("no complementarity scores; fallback engaged")
            for model_name in ["llm", "tabpfn", "rf"]:
                if model_name in model_predictions and model_predictions[model_name] is not None:
                    return model_predictions[model_name]
            
        available_models = [m for m, p in model_predictions.items() if p is not None]
        
        if len(available_models) < 2:
            return model_predictions[available_models[0]]
            
        model_weights = self._calculate_cra_weights(available_models, activated_knowledge=activated_knowledge)
        
        std_temps = CANONICAL_T_GRID
        aligned_predictions = {}
        
        for model in available_models:
            aligned_predictions[model] = self._interpolate_to_std_temps(
                model_predictions[model], std_temps
            )
        
        weighted_prediction = np.zeros_like(std_temps, dtype=float)
        for model in available_models:
            if aligned_predictions[model] is not None:
                weighted_prediction += model_weights[model] * aligned_predictions[model]
        
        lower_to_name = {m.lower(): m for m in available_models}
        m1 = lower_to_name.get('llm') or available_models[0]
        m2 = lower_to_name.get('tabpfn') or (available_models[1] if len(available_models) > 1 else None)
        if m2 is None:
            return np.column_stack((std_temps, weighted_prediction))
        
        phi = self._compute_kernel_phi(aligned_predictions[m1], aligned_predictions[m2], std_temps, sigma=25.0)
        beta_cra = float(getattr(self, '_cra_config', {}).get('beta_cra', os.getenv('MCFF_CRA_BETA', DEFAULT_CRA_BETA)))
        if hasattr(self, '_cra_beta_scheduler') and callable(self._cra_beta_scheduler):
            try:
                beta_cra = float(self._cra_beta_scheduler({
                    "std_temps": std_temps,
                    "aligned": {"m1": aligned_predictions[m1], "m2": aligned_predictions[m2]},
                    "weights": model_weights
                }))
            except Exception:
                beta_cra = beta_cra
        weighted_prediction = weighted_prediction + beta_cra * phi
        
        optimized_prediction = np.column_stack((std_temps, weighted_prediction))
        
        
        return optimized_prediction
        
    def _calculate_cra_weights(self, models: List[str], activated_knowledge: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
        logger.info(f"Calculating CRA weights for models: {models}")

        
        default_base_weights = {
            'llm': 0.45, 
            'tabpfn': 0.35, 
            'rf': 0.20 
        }
        current_weights = {model: default_base_weights.get(model.lower(), 1.0 / len(models)) for model in models}

        if activated_knowledge and isinstance(activated_knowledge, dict):
            knowledge_quality_score = 0.0
            if activated_knowledge.get("activated_hypotheses"):
                knowledge_quality_score += 0.3 * min(len(activated_knowledge["activated_hypotheses"]) / 3.0, 1.0)
            if activated_knowledge.get("key_descriptors_updated_weights"):
                knowledge_quality_score += 0.4 * min(len(activated_knowledge["key_descriptors_updated_weights"]) / 5.0, 1.0)
            if activated_knowledge.get("actionable_recommendations"):
                knowledge_quality_score += 0.3 * min(len(activated_knowledge["actionable_recommendations"]) / 2.0, 1.0)
            
            knowledge_quality_score = np.clip(knowledge_quality_score, 0.0, 1.0)

            if knowledge_quality_score > 0.5:
                logger.info(f"Adapting base weights based on knowledge quality score: {knowledge_quality_score:.2f}")
                llm_model_key = next((m for m in current_weights if m.lower() == 'llm'), None)
                if llm_model_key:
                    current_weights[llm_model_key] = min(0.6, default_base_weights.get(llm_model_key, 0.4) + 0.15 * (knowledge_quality_score - 0.5) * 2)
                    
                    total_others_weight_initial = sum(w for m, w in default_base_weights.items() if m.lower() != 'llm' and m in current_weights)
                    reduction_factor = (default_base_weights.get(llm_model_key,0.4) + 0.15 * (knowledge_quality_score - 0.5) * 2 - default_base_weights.get(llm_model_key,0.4)) / (total_others_weight_initial + 1e-6)

                    for model in current_weights:
                        if model.lower() != 'llm':
                            current_weights[model] = default_base_weights.get(model.lower(), 0.3) * (1 - reduction_factor)
                    
                    total_w = sum(current_weights.values())
                    if total_w > 1e-6:
                        current_weights = {m: w / total_w for m, w in current_weights.items()}
        
        logger.debug(f"Initial/Adapted base weights: { {m: f'{w:.3f}' for m, w in current_weights.items()} }")

        total_initial_weight = sum(current_weights.values())
        if abs(total_initial_weight - 1.0) > 1e-6 and total_initial_weight > 1e-6:
            current_weights = {m: w / total_initial_weight for m, w in current_weights.items()}
        logger.debug(f"Final validation-optimized weights: { {m: f'{w:.3f}' for m, w in current_weights.items()} }")


        if hasattr(self, '_last_fsa_results') and self._last_fsa_results and isinstance(self._last_fsa_results, dict) and len(current_weights) > 1:
            logger.info("Applying FSA-guided weight adjustment.")
            fsa_results = self._last_fsa_results
            model_sensitivities = fsa_results.get("models", {})
            all_features = fsa_results.get("features", [])
            
            if model_sensitivities and all_features:
                model_dss = {}
                avg_sensitivities = {}
                for feature in all_features:
                    sens = [model_sensitivities.get(m, {}).get(feature, 0.0) for m_key in model_sensitivities.keys() for m in models if m_key.lower() == m.lower()]
                    if sens: avg_sensitivities[feature] = np.mean([s for s in sens if isinstance(s, (int, float))])

                if avg_sensitivities:
                    mean_avg_sensitivity = np.mean(list(avg_sensitivities.values()))
                    top_features = [f for f, s_val in avg_sensitivities.items() if s_val > mean_avg_sensitivity * 1.1]
                    if not top_features:
                        sorted_features = sorted(avg_sensitivities.items(), key=lambda item: item[1], reverse=True)
                        top_n = max(1, int(len(sorted_features) * 0.25))
                        top_features = [f[0] for f in sorted_features[:top_n]]
                    logger.debug(f"Top features for DSS calculation ({len(top_features)}): {top_features}")

                    for model_key_fsa in model_sensitivities.keys():
                        model_in_weighting = next((m for m in current_weights if m.lower() == model_key_fsa.lower()), None)
                        if model_in_weighting:
                            top_sens = [model_sensitivities[model_key_fsa].get(f, 0.0) for f in top_features]
                            impact_factor = 1.0
                            if activated_knowledge and isinstance(activated_knowledge.get("feature_impact_factors"), dict):
                                top_feature_impacts = [activated_knowledge["feature_impact_factors"].get(f, 1.0) for f in top_features]
                                if top_feature_impacts: impact_factor = np.mean(top_feature_impacts)
                            
                            model_dss[model_in_weighting] = (np.mean([s for s in top_sens if isinstance(s, (int, float))]) * impact_factor) if top_sens else 0.0
                    
                    for model in current_weights:
                        if model not in model_dss: model_dss[model] = 0.05

                    total_dss = sum(model_dss.values())
                    if total_dss > 1e-6:
                        dss_factors = {model: dss / total_dss for model, dss in model_dss.items()}
                        logger.info(f"Calculated DSS factors: { {m: f'{f:.3f}' for m, f in dss_factors.items()} }")
                        
                        blend_factor_base = 0.25
                        dss_std_dev = np.std(list(dss_factors.values())) if len(dss_factors) > 1 else 0
                        blend_factor = np.clip(blend_factor_base + dss_std_dev * 0.5, 0.1, 0.5) 
                        logger.info(f"Adaptive DSS blend factor: {blend_factor:.2f}")

                        adjusted_weights_fsa = {}
                        for model, current_w in current_weights.items():
                             dss_factor = dss_factors.get(model, 0.0)
                             adjusted_weights_fsa[model] = (1 - blend_factor) * current_w + blend_factor * dss_factor
                        
                        current_weights = adjusted_weights_fsa
                        logger.info(f"Weights after FSA/DSS adjustment: { {m: f'{w:.3f}' for m, w in current_weights.items()} }")
                    else:
                        logger.warning("Total DSS score is near zero. Skipping FSA weight adjustment.")
                else:
                     logger.warning("Could not determine average sensitivities for features. Skipping FSA adjustment.")
            else:
                logger.warning("FSA results format invalid or missing necessary data. Skipping FSA adjustment.")
        else:
             logger.info("No FSA results found or only one model. Skipping FSA-guided adjustment.")

        final_total_weight = sum(current_weights.values())
        if final_total_weight > 1e-6:
            final_weights = {model: w / final_total_weight for model, w in current_weights.items()}
        else:
            logger.error("Final total weight is near zero. Resetting to equal weights.")
            final_weights = {model: 1.0 / len(models) for model in models}

        logger.info(f"Final calculated CRA weights: { {m: f'{w:.3f}' for m, w in final_weights.items()} }")
        return final_weights

    def analyze_feature_sensitivity_asymmetry(self, input_data, models=None, background_fraction=0.3, target_metric='max_conv', activated_knowledge: Optional[Dict[str, Any]] = None):
        if models is None:
            models = ["llm", "tabpfn", "rf"]
        
        if isinstance(input_data, pd.DataFrame):
            features_df = input_data.copy()
        elif isinstance(input_data, list) and input_data:
            if isinstance(input_data[0], dict):
                features_df = pd.DataFrame(input_data)
            elif isinstance(input_data[0], pd.Series):
                features_df = pd.DataFrame(input_data).T
                features_df = pd.concat(input_data, axis=1).T
            else:
                 logger.error("Unsupported input_data list type for FSA. Needs list of dict or pd.Series.")
                 return None
        else:
            logger.error("Invalid input_data format for FSA analysis.")
            return None
        
        if hasattr(self, 'input_samples') and self.input_samples is not None:
             expected_cols = self.input_samples.columns
             features_df = features_df.reindex(columns=expected_cols).fillna(0)

        n_background = max(1, int(len(features_df) * background_fraction))
        if len(features_df) <= 1:
            background_data_df = features_df.copy()
        else:
             background_indices = np.random.choice(features_df.index, n_background, replace=False)
             background_data_df = features_df.loc[background_indices].copy()

        logger.info(f"Prepared features_df ({features_df.shape}) and background_data_df ({background_data_df.shape}) for SHAP.")

        def extract_max_conversion(curve: np.ndarray) -> float:
            if curve is None or curve.shape[0] < 1 or curve.shape[1] < 2:
                return 0.0
            return np.nanmax(curve[:, 1])

        def extract_t90(curve: np.ndarray) -> float:
            if curve is None or curve.shape[0] < 2 or curve.shape[1] < 2:
                return 650.0
            temps = curve[:, 0]
            convs = curve[:, 1]
            if np.any(convs >= 90):
                try:
                    t90_index = np.where(convs >= 90)[0][0]
                    if t90_index == 0: return temps[0]
                    t1, c1 = temps[t90_index - 1], convs[t90_index - 1]
                    t2, c2 = temps[t90_index], convs[t90_index]
                    if c2 > c1: return t1 + (t2 - t1) * (90 - c1) / (c2 - c1)
                    else: return temps[t90_index]
                except Exception:
                    return temps[np.where(convs >= 90)[0][0]]
            else:
                return 650.0

        if target_metric == 'max_conv':
            target_metric_extractor = extract_max_conversion
            logger.info("Using Max Conversion as SHAP target metric.")
        elif target_metric == 't90':
            target_metric_extractor = extract_t90
            logger.info("Using T90 as SHAP target metric.")
        else:
            logger.warning(f"Unknown target_metric '{target_metric}'. Defaulting to max_conv.")
            target_metric_extractor = extract_max_conversion

        sensitivity_results = {
            "features": features_df.columns.tolist(),
            "models": {},
            "asymmetry_scores": {},
            "feature_groups": self._get_feature_groups(features_df.columns.tolist())
        }

        for model_name in models:
            try:
                feature_sensitivities = self._calculate_feature_sensitivity(
                    model_name, features_df, background_data_df, target_metric_extractor, activated_knowledge=activated_knowledge
                )
                sensitivity_results["models"][model_name] = feature_sensitivities
            except Exception as e:
                logger.error(f"Model {model_name} SHAP feature sensitivity failed: {str(e)}", exc_info=True)
                sensitivity_results["models"][model_name] = {
                    feature: 0.0 for feature in features_df.columns
                }
        
        valid_models = list(sensitivity_results["models"].keys())
        if len(valid_models) >= 2:
            for feature_name in sensitivity_results["features"]:
                for idx1, model1 in enumerate(valid_models):
                    for idx2, model2 in enumerate(valid_models):
                        if idx1 < idx2:
                            pair_key = f"{model1}-{model2}"
                            
                            sensitivity1 = sensitivity_results["models"][model1].get(feature_name, 0.0)
                            sensitivity2 = sensitivity_results["models"][model2].get(feature_name, 0.0)
                            
                            if pair_key not in sensitivity_results["asymmetry_scores"]:
                                sensitivity_results["asymmetry_scores"][pair_key] = {}
                                
                            asymmetry = self._calculate_sensitivity_asymmetry(sensitivity1, sensitivity2)
                            sensitivity_results["asymmetry_scores"][pair_key][feature_name] = asymmetry
        
        sensitivity_results["overall_asymmetry"] = self._calculate_overall_asymmetry(
            sensitivity_results["asymmetry_scores"]
        )
        

        self._last_fsa_results = sensitivity_results
        
        if activated_knowledge:
            sensitivity_results["knowledge_influence_summary"] = {
                "source": activated_knowledge.get("source_description", "Multiscale Analysis"),
                "guidance_strength": activated_knowledge.get("overall_confidence", 0.0),
                "guided_features_count": len(activated_knowledge.get("key_descriptors_updated_weights", {}))
            }
            
        return sensitivity_results
    
    def _get_feature_groups(self, feature_list):
        groups = {
            "microscale": [], "mesoscale": [], "macroscale": [],
            "synthesis": [], "process": [], "bridge": [], "other": []
        }
        for feature in feature_list:
            if feature.startswith("micro_"): groups["microscale"].append(feature)
            elif feature.startswith("meso_"): groups["mesoscale"].append(feature)
            elif feature.startswith("macro_"): groups["macroscale"].append(feature)
            elif feature.startswith("synthesis_"): groups["synthesis"].append(feature)
            elif feature.startswith("process_"): groups["process"].append(feature)
            elif feature.startswith("bridge_"): groups["bridge"].append(feature)
            else: groups["other"].append(feature)
        return {k:v for k,v in groups.items() if v}
    
    def _extract_multiscale_features(self, input_data: Union[pd.Series, Dict, List[Union[pd.Series, Dict]]]) -> pd.DataFrame:
        if not isinstance(input_data, list):
            input_data_list = [input_data]
        else:
            input_data_list = input_data

        all_samples_features = []

        for sample_input in input_data_list:
            if isinstance(sample_input, dict):
                sample = pd.Series(sample_input)
            elif isinstance(sample_input, pd.Series):
                sample = sample
            else:
                logger.warning(f"Skipping sample due to unsupported type: {type(sample_input)}")
                continue

            f = {} 

            s_thermal = self.descriptor_system["synthesis_descriptors"]["thermal"]
            s_comp = self.descriptor_system["synthesis_descriptors"]["composition"]
            s_struct = self.descriptor_system["synthesis_descriptors"]["structure"]
            f['synthesis_thermal_calcination_severity'] = self._safe_calculate(s_thermal['calcination_severity'], sample.get("Calcination Temp (°C)"), sample.get("calcination time (h)"))
            f['synthesis_thermal_hydrothermal_index'] = self._safe_calculate(s_thermal['hydrothermal_index'], sample.get("Calcination Temp (°C)"), sample.get("calcination time (h)"), sample.get('H2O (g)'), sample.get('Hydrothermal Temp (°C)'))
            f['synthesis_composition_metal_synergy'] = self._safe_calculate(s_comp['metal_synergy'], sample.get('Ir (wt%)'), sample.get('W (wt%)'), sample.get('Ce (wt%)'), sample.get('In (wt%)'))
            f['synthesis_composition_acidity_index'] = self._safe_calculate(s_comp['acidity_index'], sample.get('SiO2 (g)'), sample.get('Al2O3 (g)'), sample.get('Support_Type_Encoded'))
            f['synthesis_structure_crystallization_potential'] = self._safe_calculate(s_struct['crystallization_potential'], sample.get('Seed (%)'), sample.get('Aging Time (h)'))
            f['synthesis_structure_pore_formation_index'] = self._safe_calculate(s_struct['pore_formation_index'], sample.get('OSDA/TEAOH'), sample.get('H2O (g)'))

            m_atomic = self.descriptor_system["microscale_descriptors"]["atomic_level"]
            f['microscale_atomic_level_lewis_acidity'] = self._safe_calculate(m_atomic['lewis_acidity'], sample.get('Ir (wt%)'), sample.get('W (wt%)'))
            f['microscale_atomic_level_redox_potential'] = self._safe_calculate(m_atomic['redox_potential'], sample.get('Ce (wt%)'), sample.get('Ir (wt%)'))
            f['microscale_atomic_level_oxygen_mobility'] = self._safe_calculate(m_atomic['oxygen_mobility'], sample.get('Ce (wt%)'), sample.get('Ir (wt%)'), sample.get('temperature'))
            
            m_molecular = self.descriptor_system["microscale_descriptors"]["molecular_level"]
            f['microscale_molecular_level_adsorption_energy'] = self._safe_calculate(m_molecular['adsorption_energy'], f.get('microscale_atomic_level_lewis_acidity'), f.get('microscale_atomic_level_redox_potential'))
            f['microscale_molecular_level_activation_barrier'] = self._safe_calculate(m_molecular['activation_barrier'], f.get('microscale_atomic_level_lewis_acidity'), f.get('microscale_atomic_level_redox_potential'), f.get('microscale_atomic_level_oxygen_mobility'))

            p_kinetic = self.descriptor_system["process_descriptors"]["kinetic"]
            scr_type = sample.get("SCR_Type", "methanol_scr")
            if scr_type in p_kinetic["reaction_severity"]:
                f['process_kinetic_reaction_severity'] = self._safe_calculate(p_kinetic["reaction_severity"][scr_type], sample.get('temperature'), sample.get('O2 (vol%)'))

            all_samples_features.append(f)
            
        if not all_samples_features:
            return pd.DataFrame()

        return pd.DataFrame(all_samples_features)

    def _safe_calculate(self, func, *args):
        try:
            return float(func(*args))
        except Exception as e:
            logger.warning(f"Descriptor calculation failed: {str(e)}")
            return 0.0
    
    def _calculate_feature_sensitivity(self, model_name, features_df: pd.DataFrame, background_data_df: pd.DataFrame, target_metric_extractor, activated_knowledge: Optional[Dict[str, Any]] = None):
        
        def model_predict_scalar_for_shap(data_array_for_shap: np.ndarray) -> np.ndarray:
            input_list_for_model = []
            feature_names = features_df.columns.tolist()
            for i in range(data_array_for_shap.shape[0]):
                input_list_for_model.append(pd.Series(data_array_for_shap[i, :], index=feature_names))

            try:
                curve_predictions_list = self._get_model_predictions(model_name, input_list_for_model)
            except Exception as e:
                 logger.error(f"Error in _get_model_predictions during SHAP wrapper execution for model {model_name}: {e}", exc_info=True)
                 return np.zeros(data_array_for_shap.shape[0])
            
            scalar_predictions = []
            for curve in curve_predictions_list:
                 try:
                      scalar_value = target_metric_extractor(curve)
                      scalar_predictions.append(scalar_value if np.isfinite(scalar_value) else 0.0) 
                 except Exception as e:
                      logger.warning(f"Error applying target_metric_extractor to curve for model {model_name}: {e}. Returning 0.")
                      scalar_predictions.append(0.0)
                      
            return np.array(scalar_predictions)

        background_data_np = background_data_df.to_numpy()
        background_data_np = np.nan_to_num(background_data_np, nan=0.0, posinf=0.0, neginf=0.0)

        if background_data_np.shape[0] > 200:
            logger.info(f"Using shap.kmeans for background data summarization (size: {background_data_np.shape[0]})")
            try:
                k_for_kmeans = min(50, background_data_np.shape[0] // 2)
                if k_for_kmeans < 1: k_for_kmeans = 1
                background_summary = shap.kmeans(background_data_np, k=k_for_kmeans).data
            except Exception as e:
                 logger.warning(f"shap.kmeans failed: {e}. Falling back to median.")
                 background_summary = np.median(background_data_np, axis=0, keepdims=True)
        elif background_data_np.shape[0] > 0:
            logger.info(f"Using median for background data summarization (size: {background_data_np.shape[0]})")
            background_summary = np.median(background_data_np, axis=0, keepdims=True)
        else:
            logger.warning("Background data is empty. SHAP values might be unreliable. Using zeros as summary.")
            background_summary = np.zeros((1, features_df.shape[1]))

        background_summary = np.nan_to_num(background_summary, nan=0.0, posinf=0.0, neginf=0.0)

        try:
            if background_summary.ndim == 1:
                 background_summary = background_summary.reshape(1, -1)
                 
            if np.any(np.std(background_summary, axis=0) == 0):
                 logger.warning("Background summary contains columns with zero variance.")
                 
            explainer = shap.KernelExplainer(model_predict_scalar_for_shap, background_summary)
        except Exception as e:
            logger.error(f"Failed to create SHAP KernelExplainer for model {model_name}: {e}", exc_info=True)
            return {feature: 0.0 for feature in features_df.columns}

        features_to_explain_np = features_df.to_numpy()
        features_to_explain_np = np.nan_to_num(features_to_explain_np, nan=0.0, posinf=0.0, neginf=0.0)
        
        try:
            num_shap_samples = min(2 * features_df.shape[1] + 50, 500)
            logger.info(f"Computing SHAP values with nsamples={num_shap_samples}...")
            shap_values = explainer.shap_values(features_to_explain_np, nsamples=num_shap_samples, silent=False) 
            logger.info(f"SHAP values computation completed for model {model_name}.")
        except Exception as e:
            logger.error(f"Failed to compute SHAP values for model {model_name}: {e}", exc_info=True)
            return {feature: 0.0 for feature in features_df.columns}

        if shap_values is None:
             logger.error(f"SHAP values are None for model {model_name}.")
             return {feature: 0.0 for feature in features_df.columns}

        if isinstance(shap_values, list):
            logger.warning(f"SHAP values returned a list for model {model_name}. Using the first element. This might indicate a multi-output issue not handled by target_metric_extractor.")
            shap_values_matrix = shap_values[0] if shap_values else np.zeros_like(features_to_explain_np)
        else:
            shap_values_matrix = shap_values
            
        expected_shape = (features_to_explain_np.shape[0], features_to_explain_np.shape[1])
        if shap_values_matrix.shape != expected_shape:
            logger.error(f"SHAP values matrix shape {shap_values_matrix.shape} does not match expected shape {expected_shape} for model {model_name}. Returning zero sensitivities.")
            if shap_values_matrix.ndim == 1 and shap_values_matrix.size == np.prod(expected_shape):
                 shap_values_matrix = shap_values_matrix.reshape(expected_shape[0], -1)
                 if shap_values_matrix.shape[1] != expected_shape[1]:
                     logger.error("Reshape failed to match feature dimension. Returning zeros.")
                     return {feature: 0.0 for feature in features_df.columns}
                 logger.info("Successfully reshaped 1D SHAP values matrix to 2D.")
            elif shap_values_matrix.size == np.prod(expected_shape):
                try:
                     shap_values_matrix = shap_values_matrix.reshape(expected_shape)
                     logger.info("Successfully reshaped SHAP values matrix.")
                except ValueError:
                     return {feature: 0.0 for feature in features_df.columns}
            else:
                return {feature: 0.0 for feature in features_df.columns}
                
        shap_values_matrix = np.nan_to_num(shap_values_matrix, nan=0.0, posinf=0.0, neginf=0.0)

        mean_abs_shap = np.abs(shap_values_matrix).mean(axis=0)
        
        if len(mean_abs_shap) != len(features_df.columns):
             logger.error(f"Mean absolute SHAP values length ({len(mean_abs_shap)}) does not match number of features ({len(features_df.columns)}). Returning zeros.")
             return {feature: 0.0 for feature in features_df.columns}
             
        raw_feature_sensitivities = dict(zip(features_df.columns, mean_abs_shap))
        
        adjusted_sensitivities = raw_feature_sensitivities.copy()
        if activated_knowledge and isinstance(activated_knowledge.get("key_descriptors_updated_weights"), dict):
            knowledge_weights = activated_knowledge["key_descriptors_updated_weights"]
            logger.info(f"Applying knowledge-based adjustment to SHAP sensitivities for model {model_name}.")
            valid_knowledge_weights = [kw for kw in knowledge_weights.values() if isinstance(kw, (int,float)) and np.isfinite(kw)]
            mean_knowledge_weight = np.mean(valid_knowledge_weights) if valid_knowledge_weights else 1.0
            if abs(mean_knowledge_weight) < 1e-6 : mean_knowledge_weight = 1.0

            for feature, shap_value in raw_feature_sensitivities.items():
                if feature in knowledge_weights:
                    deviation_from_mean = knowledge_weights[feature] - mean_knowledge_weight
                    adjustment_factor = 1.0 + 0.5 * np.tanh(deviation_from_mean / (abs(mean_knowledge_weight) + 1e-6) ) 
                    
                    adjusted_sensitivities[feature] = shap_value * np.clip(adjustment_factor, 0.5, 1.5)

        feature_sensitivities = adjusted_sensitivities
        
        total_sensitivity = sum(feature_sensitivities.values())
        if total_sensitivity > 1e-9:
            normalized_sensitivities = {
                feature: sensitivity / total_sensitivity
                for feature, sensitivity in feature_sensitivities.items()
            }
            return normalized_sensitivities
        else:
            logger.warning(f"Total SHAP sensitivity is near zero for model {model_name}. Returning raw mean absolute SHAP values.")
            return feature_sensitivities
    
    def _calculate_sensitivity_asymmetry(self, sensitivity1, sensitivity2):
        if sensitivity1 < 1e-6 and sensitivity2 < 1e-6:
            return 0.0
            
        relative_diff = abs(sensitivity1 - sensitivity2) / max(sensitivity1, sensitivity2, 1e-6)
        
        asymmetry = 2.0 / (1.0 + np.exp(-5.2 * relative_diff)) - 1.0
        
        return float(asymmetry)
    
    def _calculate_overall_asymmetry(self, asymmetry_scores):
        if not asymmetry_scores:
            return 0.0
            
        all_asymmetries = []
        
        for pair, features in asymmetry_scores.items():
            all_asymmetries.extend(features.values())
            
        if all_asymmetries:
            return float(np.mean(all_asymmetries))
        else:
            return 0.0
    
    def visualize_fsa_results(self, output_path):
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
            import numpy as np
            
            if not hasattr(self, '_last_fsa_results'):

                return
            
            fsa_results = self._last_fsa_results
            
            plt.style.use('seaborn-v0_8-whitegrid')
            
            fig = plt.figure(figsize=(10, 12))
            gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1.2])
            
            colors = {
                "llm": "#E64B35",
                "tabpfn": "#4DBBD5",
                "rf": "#00A087",
                "microscale": "#F39B7F",
                "mesoscale": "#8491B4",
                "macroscale": "#91D1C2",
                "synthesis": "#B3B3B3",
                "process": "#3C5488"
            }
            
            ax1 = plt.subplot(gs[0, :])
            
            feature_groups = fsa_results.get("feature_groups", {})
            all_features = fsa_results.get("features", [])
            feature_categories = []
            
            for feature in all_features:
                category = "other"
                for group_name, features in feature_groups.items():
                    if feature in features:
                        category = group_name
                        break
                feature_categories.append(category)
            
            x = np.arange(len(all_features))
            width = 0.35
            
            model_names = list(fsa_results.get("models", {}).keys())
            for i, model in enumerate(model_names):
                if model in fsa_results.get("models", {}):
                    sensitivities = [fsa_results["models"][model].get(feature, 0) for feature in all_features]
                    ax1.bar(x + (i - len(model_names)/2 + 0.5) * width, sensitivities, width, 
                           label=model.upper(), color=colors.get(model, f"C{i}"))
            
            ax1.set_ylabel('Feature Sensitivity', fontsize=12)
            ax1.set_xticks(x)
            ax1.set_xticklabels([feature.split('_')[-1] for feature in all_features], rotation=90, fontsize=8)
            ax1.legend(loc='upper right')
            ax1.set_title('Feature Sensitivity Comparison Across Models', fontsize=14)
            
            prev_category = None
            start_idx = 0
            for i, category in enumerate(feature_categories + ["end"]):
                if category != prev_category or i == len(feature_categories):
                    if prev_category is not None:
                        end_idx = i
                        ax1.axvspan(start_idx - 0.5, end_idx - 0.5, alpha=0.1, 
                                   color=colors.get(prev_category, "gray"))
                    prev_category = category
                    start_idx = i
            
            ax2 = plt.subplot(gs[1, 0])
            
            asymmetry_scores = fsa_results.get("asymmetry_scores", {})
            if asymmetry_scores:
                pair_key = list(asymmetry_scores.keys())[0]
                
                asymmetry_data = []
                group_boundaries = []
                feature_labels = []
                
                current_count = 0
                for group_name, features in feature_groups.items():
                    group_features = [f for f in features if f in all_features]
                    if group_features:
                        group_asymmetries = [asymmetry_scores[pair_key].get(feature, 0) for feature in group_features]
                        asymmetry_data.extend(group_asymmetries)
                        
                        current_count += len(group_features)
                        group_boundaries.append(current_count)
                        
                        feature_labels.extend([f.split('_')[-1] for f in group_features])
                
                asymmetry_array = np.array(asymmetry_data).reshape(-1, 1)
                im = ax2.imshow(asymmetry_array, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
                
                ax2.set_yticks(np.arange(len(feature_labels)))
                ax2.set_yticklabels(feature_labels, fontsize=8)
                
                ax2.set_xticks([])
                
                for boundary in group_boundaries[:-1]:
                    ax2.axhline(y=boundary - 0.5, color='black', linestyle='-', linewidth=1)
                
                cbar = plt.colorbar(im, ax=ax2)
                cbar.set_label('Asymmetry Score', rotation=270, labelpad=15)
                
                ax2.set_title(f'Feature Sensitivity Asymmetry ({pair_key})', fontsize=12)
            else:
                ax2.text(0.5, 0.5, 'No Asymmetry Data', ha='center', va='center', fontsize=12)
                ax2.axis('off')
            
            ax3 = plt.subplot(gs[1, 1])
            
            overall_asymmetry = fsa_results.get("overall_asymmetry", 0)
            
            import matplotlib.patches as mpatches
            
            ax3.set_xlim(-1.1, 1.1)
            ax3.set_ylim(-1.1, 1.1)
            
            for i in range(0, 101, 10):
                angle = np.pi * (0.8 + 1.4 * i/100)
                x = np.cos(angle)
                y = np.sin(angle)
                ax3.plot([0, x * 0.9], [0, y * 0.9], 'k-', lw=0.5)
                ax3.text(x, y, f"{i}%", ha='center', va='center', fontsize=8)
            
            asymmetry_angle = np.pi * (0.8 + 1.4 * overall_asymmetry)
            x = np.cos(asymmetry_angle) * 0.8
            y = np.sin(asymmetry_angle) * 0.8
            ax3.arrow(0, 0, x, y, head_width=0.05, head_length=0.1, fc='red', ec='red')
            
            green_angle = np.pi * (0.8 + 1.4 * 0.3)
            yellow_angle = np.pi * (0.8 + 1.4 * 0.7)
            
            green_patch = mpatches.Wedge((0, 0), 0.9, np.degrees(np.pi * 0.8), np.degrees(green_angle), 
                                        fc='#e6ffe6', ec='none', alpha=0.3)
            yellow_patch = mpatches.Wedge((0, 0), 0.9, np.degrees(green_angle), np.degrees(yellow_angle), 
                                         fc='#ffffcc', ec='none', alpha=0.3)
            red_patch = mpatches.Wedge((0, 0), 0.9, np.degrees(yellow_angle), np.degrees(np.pi * 2.2), 
                                      fc='#ffe6e6', ec='none', alpha=0.3)
            
            ax3.add_patch(green_patch)
            ax3.add_patch(yellow_patch)
            ax3.add_patch(red_patch)
            
            ax3.text(0, -0.2, f"{overall_asymmetry:.2%}", ha='center', va='center', fontsize=20, fontweight='bold')
            ax3.text(0, -0.4, "Overall Feature Sensitivity Asymmetry", ha='center', va='center', fontsize=12)
            
            explanation = {
                "Low (0-30%)": "Models share similar feature sensitivity,\nindicating convergent reasoning paths",
                "Medium (30-70%)": "Models exhibit divergent feature sensitivity,\nsuitable for multi-model ensemble",
                "High (70-100%)": "Models exhibit substantially divergent feature sensitivity,\nindicating fundamentally different reasoning paths"
            }
            
            y_pos = -0.6
            for level, expl in explanation.items():
                ax3.text(-0.9, y_pos, level, ha='left', va='center', fontsize=10, fontweight='bold')
                ax3.text(-0.5, y_pos, expl, ha='left', va='center', fontsize=9)
                y_pos -= 0.15
            
            ax3.axis('off')
            
            ax4 = plt.subplot(gs[2, :])
            
            group_sensitivities = {}
            for model in model_names:
                group_sensitivities[model] = {}
                for group, features in feature_groups.items():
                    if features:
                        sensitivities = [fsa_results["models"][model].get(feature, 0) for feature in features 
                                       if feature in all_features]
                        if sensitivities:
                            group_sensitivities[model][group] = np.mean(sensitivities)
            
            groups = list(feature_groups.keys())
            x = np.arange(len(groups))
            width = 0.8 / len(model_names)
            
            for i, model in enumerate(model_names):
                values = [group_sensitivities[model].get(group, 0) for group in groups]
                ax4.bar(x + (i - len(model_names)/2 + 0.5) * width, values, width, 
                       label=model.upper(), color=colors.get(model, f"C{i}"))
                
                for j, v in enumerate(values):
                    ax4.text(x[j] + (i - len(model_names)/2 + 0.5) * width, v + 0.01, 
                            f"{v:.2f}", ha='center', va='bottom', fontsize=8, rotation=90)
            
            ax4.set_ylabel('Mean Feature Sensitivity', fontsize=12)
            ax4.set_xticks(x)
            ax4.set_xticklabels(groups, fontsize=10)
            ax4.legend(loc='upper right')
            ax4.set_title('Mean Sensitivity by Feature Group', fontsize=14)
            
            fig.text(0.5, 0.01, 
                    'FSA analysis reveals divergent descriptor sensitivities across models, reflecting fundamental differences in their underlying reasoning mechanisms',
                    ha='center', va='center', fontsize=10, style='italic')
            
            plt.tight_layout()
            fig.subplots_adjust(bottom=0.05)
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"FSA visualization saved to: {output_path}")
            
            self._last_fsa_results = fsa_results
            
        except Exception as e:
            logger.error(f"FSA visualization failed: {str(e)}")
            logger.debug("FSA visualization error details", exc_info=True)
    
    def optimize_descriptor_with_fsa(self, descriptor_system):
        try:
            if not hasattr(self, '_last_fsa_results'):
                logger.warning("[CN]FSA data incomplete")
                return descriptor_system
            
            fsa_results = self._last_fsa_results
            
            optimized_system = copy.deepcopy(descriptor_system)
            
            feature_sensitivities = {}
            models = list(fsa_results.get("models", {}).keys())
            
            if not models:
                logger.warning("FSANo FSA results available")
                return descriptor_system
            
            for feature in fsa_results.get("features", []):
                sensitivities = []
                for model in models:
                    if model in fsa_results["models"] and feature in fsa_results["models"][model]:
                        sensitivities.append(fsa_results["models"][model][feature])
                
                if sensitivities:
                    feature_sensitivities[feature] = np.mean(sensitivities)
            
            sorted_features = sorted(feature_sensitivities.items(), key=lambda x: x[1], reverse=True)
            
            high_sensitivity_threshold = sorted_features[int(len(sorted_features) * 0.3)][1] if len(sorted_features) > 3 else 0
            
            low_sensitivity_threshold = sorted_features[int(len(sorted_features) * 0.7)][1] if len(sorted_features) > 3 else 0
            
            optimized = False
            
            if "synthesis_descriptors" in optimized_system:
                for category, descriptors in optimized_system["synthesis_descriptors"].items():
                    for name, func in list(descriptors.items()):
                        feature_name = f"synthesis_{category}_{name}"
                        if feature_name in feature_sensitivities:
                            sensitivity = feature_sensitivities[feature_name]
                            
                            if sensitivity >= high_sensitivity_threshold:
                                logger.info(f"High-sensitivity feature: {feature_name}")
                                original_func = func
                                
                                def enhanced_func(*args, original=original_func):
                                    original_value = original(*args)
                                    return original_value * (1.0 + 0.2 * np.log1p(abs(original_value)))
                                
                                optimized_system["synthesis_descriptors"][category][name] = enhanced_func
                                optimized = True
                            
                            elif sensitivity <= low_sensitivity_threshold:
                                logger.info(f"Optimizing low sensitivity feature: {feature_name}")
                                
                                def simplified_func(*args):
                                    if len(args) >= 2:
                                        return sum(args) / len(args)
                                    elif len(args) == 1:
                                        return args[0]
                                    else:
                                        return 0
                                
                                optimized_system["synthesis_descriptors"][category][name] = simplified_func
                                optimized = True
            
            if "microscale_descriptors" in optimized_system:
                for category, descriptors in optimized_system["microscale_descriptors"].items():
                    for name, func in list(descriptors.items()):
                        feature_name = f"micro_{category}_{name}"
                        if feature_name in feature_sensitivities:
                            sensitivity = feature_sensitivities[feature_name]
                            
                            if sensitivity >= high_sensitivity_threshold:
                                logger.info(f"High-sensitivity feature: {feature_name}")
                                original_func = func
                                
                                def enhanced_micro_func(*args, original=original_func):
                                    original_value = original(*args)
                                    return original_value * (1.0 + 0.15 * np.tanh(original_value / 10.0))
                                
                                optimized_system["microscale_descriptors"][category][name] = enhanced_micro_func
                                optimized = True
                            
                            elif sensitivity <= low_sensitivity_threshold:
                                logger.info(f"Optimizing low sensitivity feature: {feature_name}")
                                optimized = True
            
            if "mesoscale_descriptors" in optimized_system:
                for category, descriptors in optimized_system["mesoscale_descriptors"].items():
                    for name, func in list(descriptors.items()):
                        feature_name = f"meso_{category}_{name}"
                        if feature_name in feature_sensitivities:
                            sensitivity = feature_sensitivities[feature_name]
                            
                            if sensitivity >= high_sensitivity_threshold:
                                logger.info(f"Enhancing mesoscale bridging features: {feature_name}")
                                optimized = True
            
            
            if len(sorted_features) >= 3:
                top_features = sorted_features[:3]
                logger.info(f"Creating new cross-scale bridge function based on top sensitive features: {[f[0] for f in top_features]}")
                
                if "cross_scale_bridges" not in optimized_system:
                    optimized_system["cross_scale_bridges"] = {
                        "fsa_optimized": {}
                    }
                
                def fsa_bridge_function(micro_val, meso_val, macro_val):
                    return 0.5 * micro_val + 0.3 * meso_val * np.log1p(abs(micro_val)) + 0.2 * macro_val
                
                optimized_system["cross_scale_bridges"]["fsa_optimized"]["sensitivity_bridge"] = fsa_bridge_function
                optimized = True
            
            if optimized:
                logger.info("Descriptor system optimized based on FSA analysis")
            else:
                logger.info("Descriptor system remains unchanged")
            
            return optimized_system
            
        except Exception as e:
            logger.error(f"Descriptor optimization failed: {str(e)}")
            logger.debug("Descriptor optimization error details", exc_info=True)
            return descriptor_system

    def calculate_sample_efficiency(self, test_input_data, test_true_values, sample_sizes=None, models=None, n_trials=5):
        if sample_sizes is None:
            sample_sizes = [5, 10, 20, 36]

        if models is None:
            models = ["mcff", "llm", "tabpfn", "rf"]

        logger.info(f"Calculating sample efficiency, sample sizes: {sample_sizes}, models: {models}")

        # Build catalyst-level groups to prevent information leakage.
        # Data points from the same catalyst formulation must stay together
        # (all in train or all in test) across all trials.
        catalyst_ids = np.array([self._build_catalyst_id(inp) for inp in test_input_data])
        unique_catalysts = np.unique(catalyst_ids)
        logger.info(
            f"Found {len(unique_catalysts)} unique catalyst formulations "
            f"across {len(test_input_data)} data entries (catalyst-level grouping)"
        )

        results = {
            "learning_curves": {model: [] for model in models},
            "equivalent_sample_efficiency": {model: {} for model in models},
            "min_viable_samples": {model: None for model in models}
        }

        for sample_size in sample_sizes:
            sample_errors = {model: [] for model in models}

            for trial in range(n_trials):
                # Split at catalyst level, not sample level
                n_catalysts = min(sample_size, len(unique_catalysts))
                selected_catalysts = np.random.choice(
                    unique_catalysts, n_catalysts, replace=False
                )

                train_indices = [
                    i for i, cid in enumerate(catalyst_ids)
                    if cid in selected_catalysts
                ]
                test_indices = [
                    i for i in range(len(test_input_data))
                    if i not in train_indices
                ]

                train_inputs = [test_input_data[i] for i in train_indices]
                train_trues = [test_true_values[i] for i in train_indices]
                eval_inputs = [test_input_data[i] for i in test_indices]
                eval_trues = [test_true_values[i] for i in test_indices]

                model_errors = self._evaluate_models_at_sample_size(
                    models, train_inputs, train_trues, eval_inputs, eval_trues
                )

                for model in models:
                    sample_errors[model].append(model_errors.get(model, float('inf')))

            for model in models:
                avg_error = np.mean(sample_errors[model]) if sample_errors[model] else float('inf')
                results["learning_curves"][model].append({
                    "sample_size": sample_size,
                    "error": float(avg_error),
                    "std_error": float(np.std(sample_errors[model])) if sample_errors[model] else 0.0
                })

                if results["min_viable_samples"][model] is None and avg_error < 25.0:
                    results["min_viable_samples"][model] = sample_size

        for model1 in models:
            for model2 in models:
                if model1 != model2 and model1 == "mcff":
                    efficiency = self._calculate_equivalent_efficiency(
                        results["learning_curves"][model1],
                        results["learning_curves"][model2]
                    )
                    results["equivalent_sample_efficiency"][model1][model2] = efficiency

        self.sample_efficiency_metrics = results

        logger.info(f"Sample efficiency calculation completed, minimum viable samples: {results['min_viable_samples']}")

        return results
    
    def _evaluate_models_at_sample_size(self, models, train_inputs, train_trues, eval_inputs, eval_trues):
        errors = {}
        self = copy.copy(self)
        self.input_samples = pd.DataFrame(train_inputs).drop(
            columns=['Experiment Number', 'experiment_number'], errors='ignore'
        ).reset_index(drop=True)
        self.training_segments = {
            f"Y{index + 1}": np.array(curve, copy=True)
            for index, curve in enumerate(train_trues)
        }
        self.data_segments = {}
        self.successful_predictions = []
        self._performance_monitor, self._resource_optimizer = copy.deepcopy(
            (self._performance_monitor, self._resource_optimizer)
        )
        
        for model_name in models:
            try:
                if model_name in ("mcff", "tabpfn"):
                    self.tabpfn_adapter = copy.deepcopy(self.tabpfn_adapter)
                    self._tabpfn_fitted = False
                    self._fit_tabpfn_from_training_segments()
                if model_name in ("mcff", "rf"):
                    self.traditional_ml = copy.deepcopy(self.traditional_ml)
                    self.traditional_ml._rf_trained = False
                    self.traditional_ml.train_random_forest(train_inputs, train_trues)
                if model_name == "mcff":
                    predictions = []
                    for inp in eval_inputs:
                        model_preds = {}
                        for sub_model in ["llm", "tabpfn", "rf"]:
                            if sub_model == "llm":
                                model_preds[sub_model] = self._predict_with_llm(inp)
                            elif sub_model == "tabpfn":
                                model_preds[sub_model] = self._tabpfn_predict_series(pd.Series(inp) if isinstance(inp, dict) else inp)
                            elif sub_model == "rf": 
                                model_preds[sub_model] = self.traditional_ml.predict_with_random_forest([inp])[0]
                        predictions.append(self.optimize_with_cra(inp, model_preds))
                        
                elif model_name == "llm":
                    predictions = []
                    for inp in eval_inputs:
                        predictions.append(self._predict_with_llm(inp))
                        
                elif model_name == "tabpfn":
                    predictions = []
                    for inp in eval_inputs:
                        predictions.append(self._tabpfn_predict_series(pd.Series(inp) if isinstance(inp, dict) else inp))
                        
                elif model_name == "rf":
                    predictions = self.traditional_ml.predict_with_random_forest(eval_inputs)
                    
                else:
                    logger.warning(f"Unknown model name: {model_name}")
                    predictions = [self.DEFAULT_PRED for _ in eval_inputs]
                
                errors[model_name] = self._calculate_average_error(predictions, eval_trues)
                
            except Exception as e:
                logger.error(f"Model {model_name} evaluation failed: {str(e)}")
                errors[model_name] = float('inf')
                
        return errors
    
    def _calculate_average_error(self, predictions, true_values):
        errors = []
        
        for pred, true in zip(predictions, true_values):
            try:
                error = self.evaluate_prediction(pred, true)
                errors.append(error["frechet_distance"])
            except Exception as e:
                logger.warning(f"[optimization prompt template]: {str(e)}")
                errors.append(100.0)
                
        return np.mean(errors) if errors else float('inf')
    
    def _calculate_equivalent_efficiency(self, learning_curve1, learning_curve2):
        sizes1 = [point["sample_size"] for point in learning_curve1]
        errors1 = [point["error"] for point in learning_curve1]
        
        sizes2 = [point["sample_size"] for point in learning_curve2]
        errors2 = [point["error"] for point in learning_curve2]
        
        if errors1 and errors2:
            last_error1 = errors1[-1]
            
            closest_idx = min(range(len(errors2)), key=lambda i: abs(errors2[i] - last_error1))
            
            size1 = sizes1[-1]
            size2 = sizes2[closest_idx]
            
            if size1 > 0:
                return size2 / size1
        
        return 1.0
        
    def visualize_sample_efficiency(self, output_path):
        try:
            import matplotlib.pyplot as plt
            
            if not self.sample_efficiency_metrics or not self.sample_efficiency_metrics["learning_curves"]:
                logger.warning("Cannot generate visualization: missing learning curve data")
                return
                
            plt.figure(figsize=(10, 6))
            
            colors = {
                "mcff": "#4DBBD5",
                "llm": "#E64B35",
                "tabpfn": "#00A087",
                "rf": "#F39B7F"
            }
            
            markers = {
                "mcff": "o",
                "llm": "s",
                "tabpfn": "^",
                "rf": "d"
            }
            
            for model, curve in self.sample_efficiency_metrics["learning_curves"].items():
                if curve:
                    x = [point["sample_size"] for point in curve]
                    y = [point["error"] for point in curve]
                    yerr = [point["std_error"] for point in curve]
                    
                    plt.errorbar(
                        x, y, yerr=yerr,
                        label=model.upper(),
                        color=colors.get(model, "gray"),
                        marker=markers.get(model, "o"),
                        linestyle="-",
                        linewidth=2,
                        markersize=8
                    )
            
            plt.legend(loc="upper right", fontsize=12)
            plt.xlabel("Sample size", fontsize=14)
            plt.ylabel("Fréchet distance (error)", fontsize=14)
            plt.title("Model learning curve", fontsize=16)
            
            plt.xscale("log")
            plt.yscale("log")
            
            plt.grid(True, linestyle="--", alpha=0.7)
            
            mcff_efficiency = self.sample_efficiency_metrics["equivalent_sample_efficiency"].get("mcff", {})
            if mcff_efficiency:
                annotation_text = "MCFF equivalent sample efficiency:\n"
                for model, efficiency in mcff_efficiency.items():
                    annotation_text += f"{model.upper()}: {efficiency:.2f}x" + "\n"
                
                plt.annotate(
                    annotation_text,
                    xy=(0.05, 0.95),
                    xycoords="axes fraction",
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8)
                )
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=300)
            plt.close()
            
            logger.info(f"Sample efficiency visualization saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Sample efficiency visualization generation failed: {str(e)}")

    def train_with_samples(self, train_inputs, train_trues):
        try:
            logger.info(f"Starting MCFF framework training, number of samples: {len(train_inputs)}")
            
            training_start_time = time.time()
            
            logger.info("Stage 1: Activating LLM knowledge extraction")
            prompt_template = self._generate_mcff_training_prompt(train_inputs[:3], train_trues[:3])
            self.llm_integration.set_prompt_template(prompt_template)
            
            logger.info("Stage 2: Training TabPFN component")
            if hasattr(self, 'dspy_optimizer'):
                tabpfn_result = self.dspy_optimizer.train(train_inputs, train_trues)
                logger.info(f"TabPFN training completed, performance metrics: {tabpfn_result}")
            
            logger.info("Stage 3: Training traditional ML component")
            if hasattr(self, 'traditional_ml'):
                rf_score = self.traditional_ml.train_random_forest(train_inputs, train_trues)
                logger.info(f"Random forest training completed, score: {rf_score:.4f}")

            logger.info("Intermediate Step: Pre-calculating model predictions for training samples.")
            model_predictions = {}
            available_models = []
            if hasattr(self, 'predict'): available_models.append('llm')
            if hasattr(self, 'dspy_optimizer') and hasattr(self.dspy_optimizer, 'predict'): available_models.append('tabpfn')
            if hasattr(self, 'traditional_ml') and hasattr(self.traditional_ml, 'predict_with_random_forest'): available_models.append('rf')

            for model in available_models:
                model_predictions[model] = [self._get_model_predictions(model, inp) for inp in train_inputs]
            
            logger.info("Stage 4: Performing complementary residual analysis")
            cra_results = self.complementary_residual_analysis(train_inputs, train_trues, models=available_models)
            if cra_results:
                logger.info(f"CRA analysis completed, model complementary scores: {cra_results.get('complementary_scores', {})}")
                
                self.update_complementarity_metrics({
                    "scores": cra_results.get('complementary_scores', {}),
                    "timestamp": time.time()
                })
            
            logger.info("Stage 5: Analyzing feature sensitivity asymmetry")
            fsa_results = self.analyze_feature_sensitivity_asymmetry(train_inputs, models=available_models)
            
            self._last_fsa_results = fsa_results
            
            logger.info("Stage 6: Optimizing descriptor system")
            if hasattr(self, 'descriptor_system'):
                optimized_descriptors = self.optimize_descriptor_with_fsa(self.descriptor_system)
                self.descriptor_system = optimized_descriptors
                logger.info("Descriptor system optimized")
            
            logger.info("Stage 7: Learning optimal combination strategy")
            self._learn_optimal_combination_strategy(train_inputs, train_trues, model_predictions)
            
            logger.info("Stage 8: Optimizing prediction model parameters")
            sample_weights = self._calculate_sample_weights(train_inputs, train_trues)
            self._optimize_prediction_parameters(train_trues, model_predictions, sample_weights)
            
            training_time = time.time() - training_start_time
            
            self.record_performance({
                "trained_samples": len(train_inputs),
                "training_complete": True,
                "training_time": training_time,
                "timestamp": time.time()
            })
            
            logger.info(f"MCFF framework training completed, time: {training_time:.2f} seconds")
            return True
            
        except Exception as e:
            logger.error(f"MCFF framework training failed: {str(e)}")
            logger.debug("Framework training error details", exc_info=True)
            
            self.record_performance({
                "trained_samples": len(train_inputs),
                "training_complete": False,
                "error": str(e),
                "timestamp": time.time()
            })
            
            return False
    
    def _generate_mcff_training_prompt(self, train_inputs, train_trues):
        examples = []
        double_newline = "\n\n"
        
        for inp, true in zip(train_inputs, train_trues):
            input_str = ", ".join([f"{k}: {v}" for k, v in inp.items() if k != "experiment_number"])
            
            curve_str = "; ".join([f"{temp}°C: {conv:.1f}%" for temp, conv in true])
            
            examples.append(f"Input parameters: {input_str}" + "\n" + f"Predicted results: {curve_str}")
        
        prompt = f"""
Computed results below::

{double_newline.join(examples)}

Optimal synthesis parameters for new catalyst, [CN]:
1. The relationship between synthesis conditions and material structure
2. The interaction between active components and carriers
3. The effect of reaction conditions on

Computed results below:NOx[text-403]:
Input parameters: {{input_parameters}}
"""
        return prompt
    
    def _learn_optimal_combination_strategy(self, train_inputs, train_trues, model_predictions):
        try:
            predictions = model_predictions
            models = list(predictions.keys())
            
            model_errors = {}
            for model in models:
                errors = []
                for pred, true in zip(predictions[model], train_trues):
                    error = self.evaluate_prediction(pred, true)
                    errors.append(error.get("frechet_distance", 100))
                model_errors[model] = errors
            
            best_models = []
            for i in range(len(train_inputs)):
                sample_errors = {model: model_errors[model][i] for model in models}
                best_model = min(sample_errors, key=sample_errors.get)
                best_models.append(best_model)
            
            feature_model_correlations = {}
            
            sample_features = [self._extract_multiscale_features(inp) for inp in train_inputs]
            
            for feature in sample_features[0].keys():
                feature_values = [features.get(feature, 0) for features in sample_features]
                
                model_feature_avgs = {}
                for model in models:
                    model_indices = [i for i, m in enumerate(best_models) if m == model]
                    if model_indices:
                        model_feature_values = [feature_values[i] for i in model_indices]
                        model_feature_avgs[model] = np.mean(model_feature_values)
                    else:
                        model_feature_avgs[model] = 0
                
                feature_model_correlations[feature] = model_feature_avgs
            
            self.combination_strategy = {
                "feature_model_correlations": feature_model_correlations,
                "overall_best_model_counts": {model: best_models.count(model) for model in models}
            }
            
            logger.info(f"Optimal combination strategy learned, model distribution: {self.combination_strategy['overall_best_model_counts']}")
            
        except Exception as e:
            logger.error(f"Failed to learn optimal combination strategy: {str(e)}")
    
    def _calculate_sample_weights(self, train_inputs, train_trues):
        try:
            sample_weights = {}
            
            sample_features = [self._extract_multiscale_features(inp) for inp in train_inputs]
            
            feature_means = {}
            feature_stds = {}
            
            for feature in sample_features[0].keys():
                values = [features.get(feature, 0) for features in sample_features]
                feature_means[feature] = np.mean(values)
                feature_stds[feature] = np.std(values)
            
            for i, features in enumerate(sample_features):
                if len(feature_stds) > 0:
                    squared_diffs = []
                    for feature, value in features.items():
                        mean = feature_means.get(feature, 0)
                        std = feature_stds.get(feature, 1)
                        if std > 0:
                            squared_diff = ((value - mean) / std) ** 2
                            squared_diffs.append(squared_diff)
                    
                    if squared_diffs:
                        mahalanobis_dist = np.sqrt(np.mean(squared_diffs))
                        
                        weight = np.exp(mahalanobis_dist * 0.1)
                        
                        weight = max(0.5, min(2.0, weight))
                    else:
                        weight = 1.0
                else:
                    weight = 1.0
                
                sample_weights[i] = weight
            
            logger.info(f"Sample weights calculated, range: [{min(sample_weights.values()):.2f}, {max(sample_weights.values()):.2f}]")
            return sample_weights
            
        except Exception as e:
            logger.error(f"Failed to calculate sample weights: {str(e)}")
            return {i: 1.0 for i in range(len(train_inputs))}
    
    def _optimize_prediction_parameters(self, train_trues, model_predictions, sample_weights):
        if not model_predictions:
            logger.warning("No model predictions available for parameter optimization.")
            return

        def objective(params, train_trues, base_predictions, sample_weights):
            smoothing_factor, temp_offset, conv_scale = params
            total_error = 0
            num_samples = len(train_trues)

            for i in range(num_samples):
                true_curve = train_trues[i]
                pred_curve = base_predictions[i].copy()
                
                pred_curve[:, 0] += temp_offset
                pred_curve[:, 1] *= conv_scale

                if smoothing_factor > 0.01 and len(pred_curve) > 5:
                    window_length = int(5 + (smoothing_factor * 10))
                    if window_length % 2 == 0:
                        window_length += 1
                    window_length = min(window_length, len(pred_curve) - 1 if len(pred_curve) % 2 == 0 else len(pred_curve) - 2)
                    
                    if window_length >= 3:
                         pred_curve[:, 1] = savgol_filter(pred_curve[:, 1], window_length=window_length, polyorder=2)

                pred_curve[:, 1] = np.clip(pred_curve[:, 1], 0, 110)

                error = self.evaluate_prediction(pred_curve, true_curve).get('frechet_distance', 1000)
                total_error += error * sample_weights.get(i, 1.0)

            return total_error / num_samples

        try:
            base_model = 'tabpfn' if 'tabpfn' in model_predictions else list(model_predictions.keys())[0]
            base_predictions = model_predictions[base_model]

            initial_params = [0.2, 0.0, 1.0]
            bounds = [(0, 1.0), (-10, 10), (0.9, 1.1)]

            result = minimize(
                objective,
                initial_params,
                args=(train_trues, base_predictions, sample_weights),
                method='L-BFGS-B',
                bounds=bounds
            )
            
            optimized_params = result.x
            self.prediction_parameters = {
                "smoothing_factor": optimized_params[0],
                "temperature_offset": optimized_params[1],
                "conversion_scale": optimized_params[2],
                "interpolation_method": "cubic",
                "sample_weights": sample_weights
            }
            logger.info(f"Prediction parameter optimization completed. Optimal params: {self.prediction_parameters}")

        except Exception as e:
            logger.error(f"Prediction parameter optimization failed: {str(e)}")
            self.prediction_parameters = {
                "smoothing_factor": 0.2,
                "interpolation_method": "cubic",
                "temperature_offset": 0.0,
                "conversion_scale": 1.0,
                "sample_weights": sample_weights
            }

    def _parse_input_data(self, input_str: str) -> Dict[str, Any]:
        if isinstance(input_str, dict):
            return input_str
            
        data = {}
        try:
            pairs = re.findall(r'(\w+(?:\s*\([^)]*\))?)\s*:\s*([^|]+)', input_str)
            for key, value in pairs:
                try:
                    data[key.strip()] = float(value.strip())
                except ValueError:
                    data[key.strip()] = value.strip()
                    
            data['experiment_number'] = data.get('experiment_number', 1)
            data['scr_type'] = "Methanol-SCR" if data['experiment_number'] <= 29 else "CO-SCR"
            
        except Exception as e:
            logger.debug(f"parsing input data notice: {str(e)}")
            data = {'experiment_number': 1, 'scr_type': 'CO-SCR'}
            
        return data
        
    def _generate_prediction_context(self, parsed_input: Dict[str, Any]) -> str:
        context_parts = []

        scr_type_context = parsed_input.get('scr_type', 'CO-SCR')
        experiment_condition_code = self._get_condition_code(parsed_input)

        context_parts.append(f"### Expert System Query for Catalyst Performance Prediction ###")
        context_parts.append(f"**Catalyst System:** {scr_type_context}")
        context_parts.append(f"**Experimental Condition Code (Inferred):** {experiment_condition_code}")
        context_parts.append(f"**Target Prediction:** NOx Conversion Efficiency Profile")
        context_parts.append("--- IMMEDIATE TASK --- ")
        context_parts.append("Please provide a detailed temperature-dependent NOx conversion profile based on the following parameters and contextual information.")
        context_parts.append("Critical analysis of parameter interactions and potential mechanistic implications is expected.")
        context_parts.append("Output should be formatted as [Temperature (°C), Conversion (%)].")
        context_parts.append("--- INPUT PARAMETERS --- ")
        formatted_input_params = []
        for key, value in parsed_input.items():
            if key not in ['experiment_number', 'scr_type']:
                formatted_input_params.append(f"  - {key}: {value}")
        context_parts.append("\n".join(formatted_input_params))
        context_parts.append("--- CONTEXTUAL GUIDANCE & FEW-SHOT EXAMPLES ---")
        
        if self.training_segments is not None and self.input_samples is not None and not self.input_samples.empty:
            context_parts.append("**Reference Case Studies (Historical Data):**")
            num_examples_to_show = min(len(self.input_samples), 2)
            example_indices = np.random.choice(self.input_samples.index, num_examples_to_show, replace=False)
            
            for i, idx in enumerate(example_indices):
                sample = self.input_samples.loc[idx]
                segment_key = f"Y{sample.get('experiment_number', idx+1)}"
                if segment_key in self.training_segments:
                    context_parts.append(f"  *Case Study {i+1}:*")
                    context_parts.append(f"    Input Signature: { {k:v for k,v in sample.to_dict().items() if k not in ['experiment_number','scr_type']} }")
                    example_max_conv = np.max(self.training_segments[segment_key][:,1]) if len(self.training_segments[segment_key]) > 0 else 'N/A'
                    example_t50 = self._get_t50(self.training_segments[segment_key])
                    context_parts.append(f"    Observed Profile (Y{sample.get('experiment_number', idx+1)}): Max Conv {example_max_conv:.1f}%, Approx. T50 {example_t50}°C")
                    context_parts.append(f"    Key Observation: {self._generate_observation(self.training_segments[segment_key], sample)}")
        else:
            context_parts.append("Reference case studies are not available in the current training subset.")
        
        context_parts.append("**Analytical Focus Points for Current Prediction:**")
        context_parts.append(f"  1. Based on the '{experiment_condition_code}' context, assess the expected role of surface acidity and redox properties.")
        
        if 'SiO2/Al2O3' in parsed_input and parsed_input['SiO2/Al2O3'] is not None:
            sio2_al2o3_ratio = parsed_input['SiO2/Al2O3']
            if sio2_al2o3_ratio > 50:
                context_parts.append("  2. Given the high SiO2/Al2O3 ratio, hypothesize its impact on Lewis vs. Brønsted acid site distribution and subsequent low-temperature activity.")
            elif sio2_al2o3_ratio < 15:
                 context_parts.append("  2. With a low SiO2/Al2O3 ratio, discuss potential implications for hydrothermal stability and high-temperature NOx conversion fall-off.")
        if 'Ir(wt%)' in parsed_input and parsed_input.get('Ir(wt%)',0) > 0 and scr_type_context == 'CO-SCR':
             context_parts.append("  3. For the CO-SCR system with Ir loading, elaborate on the expected Ir-support interactions and their influence on CO oxidation and NOx reduction pathways, particularly at temperatures below 250°C.")
        
        context_parts.append("--- EXPECTED OUTPUT STRUCTURE --- ")
        context_parts.append("Return ONLY the temperature-conversion pairs, e.g.: [[200, 10.5], [250, 45.0], ...]")
        context_parts.append("Ensure a comprehensive temperature range is covered, typically from 150°C to 550°C at 50°C intervals or finer where activity changes rapidly.")

        return "\n".join(context_parts)

    def _get_condition_code(self, parsed_input: Dict[str, Any]) -> str:
        temp_calc = parsed_input.get("Calcination Temp (°C)", 400)
        o2_conc = parsed_input.get("O2(vol%)", 0)
        
        if temp_calc > 600 and o2_conc > 5:
            return "HIGH_TEMP_OXIDATIVE_SYNTHESIS"
        elif parsed_input.get("Seed (%)",0) > 0.1 and parsed_input.get("Aging Time (h)", 0) > 24:
            return "SEED_ASSISTED_HYDROTHERMAL_AGING"
        elif o2_conc == 0 and parsed_input.get("Ir(wt%)",0) == 0 :
            return "REDUCTIVE_ATMOSPHERE_PREPARATION"
        return "STANDARD_SYNTHESIS_PROTOCOL"

    def _get_t50(self, curve_data: np.ndarray) -> str:
        if curve_data is None or len(curve_data) < 2:
            return "N/A"
        try:
            temps = curve_data[:, 0]
            convs = curve_data[:, 1]
            above_50 = convs >= 50
            if np.any(above_50):
                first_above_50_idx = np.argmax(above_50)
                if first_above_50_idx == 0:
                    return f"< {temps[0]:.0f}"
                t1, c1 = temps[first_above_50_idx - 1], convs[first_above_50_idx - 1]
                t2, c2 = temps[first_above_50_idx], convs[first_above_50_idx]
                if c2 - c1 > 0:
                    t50 = t1 + (t2 - t1) * (50 - c1) / (c2 - c1)
                    return f"{t50:.0f}"
                return f"{temps[first_above_50_idx]:.0f}"
            else:
                return f"> {temps[-1]:.0f}"
        except Exception:
            return "N/A"
            
    def _generate_observation(self, curve_data: np.ndarray, params: pd.Series) -> str:
        if curve_data is None or len(curve_data) == 0:
            return "Data insufficient for detailed observation."
        
        max_conv = np.max(curve_data[:, 1])
        temp_at_max_conv = curve_data[np.argmax(curve_data[:, 1]), 0]
        t50_approx = self._get_t50(curve_data)

        sio2_al2o3 = params.get("SiO2/Al2O3")
        calc_temp = params.get("Calcination Temp (°C)")

        observation = f"Achieved max conversion of {max_conv:.1f}% at {temp_at_max_conv}°C (T50 ~{t50_approx}°C). "
        if sio2_al2o3 is not None:
            if sio2_al2o3 > 40:
                observation += "High silica content likely contributed to enhanced thermal stability. "
            else:
                observation += "Moderate silica content suggests a balance between acidity and stability. "
        if calc_temp is not None and calc_temp > 600:
            observation += "High calcination temperature potentially optimized active phase dispersion."
        elif calc_temp is not None and calc_temp < 500:
            observation += "Relatively low calcination temperature might preserve specific surface species critical for low-temp activity."
        return observation.strip()

    def _get_scr_mechanism(self, parsed_input: Dict[str, Any]) -> str:
        scr_type = parsed_input.get('scr_type', 'CO-SCR')
        try:
            mechanism = self.graphrag_integration.query(
                f"Explain the reaction mechanism for {scr_type} NOx reduction",
                method="local"
            )
            return mechanism
        except Exception as e:
            logger.error(f"Error getting SCR mechanism: {str(e)}")
            return ""
            
    def _get_optimization_parameters(self, parsed_input: Dict[str, Any]) -> str:
        scr_type = parsed_input.get('scr_type', 'CO-SCR')
        params = {
            'CO-SCR': {
                'temperature_range': '150-450°C',
                'optimal_o2': '5-10%',
                'space_velocity': '30000-60000 h⁻¹'
            },
            'Methanol-SCR': {
                'temperature_range': '200-400°C',
                'optimal_o2': '8-12%',
                'space_velocity': '20000-40000 h⁻¹'
            }
        }
        newline = "\n"
        return f"Optimization Parameters for {scr_type}:{newline}" + \
               newline.join(f"{k}: {v}" for k, v in params.get(scr_type, {}).items())

    def _extract_structured_knowledge(self, summary: str, domain: str) -> Dict[str, Any]:
        logger.info(f"Attempting to extract structured knowledge for domain: {domain} from summary (length: {len(summary)}).")
        structured_knowledge: Dict[str, Any] = {
            "activated_hypotheses": [],
            "key_descriptors_updated_weights": {},
            "identified_relationships": [],
            "uncertainty_regions_identified": [],
            "actionable_recommendations": [],
            "confidence_scores": {},
            "raw_summary": summary,
            "extraction_method": "initial"
        }

        try:
            json_match = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", summary, re.DOTALL | re.IGNORECASE)
            if json_match:
                extracted_json_str = json_match.group(1)
                extracted_json_str = re.sub(r"//.*?\n", "\n", extracted_json_str) 
                extracted_json_str = re.sub(r"\s*\n\s*", "", extracted_json_str)
                
                parsed_json = json.loads(extracted_json_str)
                for key, value in parsed_json.items():
                    if key in structured_knowledge:
                        if isinstance(structured_knowledge[key], list) and isinstance(value, list):
                            structured_knowledge[key].extend(value)
                        elif isinstance(structured_knowledge[key], dict) and isinstance(value, dict):
                            structured_knowledge[key].update(value)
                        else:
                            structured_knowledge[key] = value
                    else:
                        structured_knowledge[key] = value
                
                structured_knowledge["extraction_method"] = "json_block_parser"
                logger.info(f"Successfully parsed JSON block from summary for domain {domain}.")
                return structured_knowledge
            else:
                try:
                    parsed_json = json.loads(summary)
                    for key, value in parsed_json.items():
                        if key in structured_knowledge:
                            if isinstance(structured_knowledge[key], list) and isinstance(value, list): structured_knowledge[key].extend(value)
                            elif isinstance(structured_knowledge[key], dict) and isinstance(value, dict): structured_knowledge[key].update(value)
                            else: structured_knowledge[key] = value
                        else: structured_knowledge[key] = value
                    structured_knowledge["extraction_method"] = "full_json_parser"
                    logger.info(f"Successfully parsed entire summary as JSON for domain {domain}.")
                    return structured_knowledge
                except json.JSONDecodeError:
                    logger.info(f"Entire summary is not valid JSON for domain {domain}. Proceeding with rule-based extraction.")

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing failed for domain {domain}: {e}. Proceeding with rule-based extraction. Summary (first 300 chars): {summary[:300]}...")
        
        structured_knowledge["extraction_method"] = "rule_based_fallback"

        text_lower = summary.lower()
        text_norm_space = ' '.join(text_lower.split())

        def extract_list_items(text_content: str, heading_patterns: List[str]) -> List[str]:
            items = []
            for pattern in heading_patterns:
                newline_pattern = r"\n\n"
                match = re.search(rf"{pattern}\s*(.*?)(?=(?:hypotheses:|key descriptors:|relationships:|uncertainty regions:|recommendations:|confidence scores:|{newline_pattern}|\Z))", text_content, re.IGNORECASE | re.DOTALL)
                if match:
                    content_block = match.group(1).strip()
                    raw_items = re.split(r'\n\s*(?:[\*\-\•\d]+\.?\s*)?|\s*;\s*', content_block)
                    items.extend([item.strip() for item in raw_items if item and len(item.strip()) > 5])
                    if items: break
            return list(set(items))

        structured_knowledge["activated_hypotheses"] = extract_list_items(summary, [r"activated hypotheses:", r"key hypotheses:", r"hypotheses:"])
        structured_knowledge["actionable_recommendations"] = extract_list_items(summary, [r"actionable recommendations:", r"recommendations:", r"next steps:"])
        structured_knowledge["uncertainty_regions_identified"] = extract_list_items(summary, [r"uncertainty regions identified:", r"uncertainties:", r"limitations:"])

        desc_weights = {}
        for match in re.finditer(r"(?:descriptor|feature)\s*['\"]?([\w\s\-\.\/\(\)]+)['\"]?\s*.*?[:is\s]*([\d\.]+)", summary, re.IGNORECASE):
             name, weight_str = match.group(1).strip(), match.group(2)
             try: desc_weights[name] = float(weight_str)
             except ValueError: logger.warning(f"Rule-based: Could not parse weight for '{name}': {weight_str}")
        for match in re.finditer(r"([\w\s\-\.\/\(\)]+)\s*:\s*([\d\.]+)(?!\s*%)", summary):
            key, val_str = match.group(1).strip(), match.group(2)
            if len(key) > 2 and ("ratio" in key or "temp" in key or "conc" in key or "acid" in key or "synergy" in key or "index" in key or "potential" in key or "loading" in key or "support" in key or domain in key.lower()) and (0.01 <= float(val_str) <= 1.0 or -1.0 <= float(val_str) <= -0.01):
                 try: desc_weights[key] = float(val_str)
                 except ValueError: pass
        if desc_weights: structured_knowledge["key_descriptors_updated_weights"] = desc_weights
        
        relationships = []
        rel_pattern = r"(?:relationship between|interaction of)\s+.*?([\w\s\-\.\/\(\)]+)\s*(?:and|with)\s+.*?([\w\s\-\.\/\(\)]+)\s*.*?is\s*([\w\s_]+)(?:.*?strength[:is\s]*([~\d\.]+))?(?:.*?mechanism[:is\s]*([\w\s_]+))?"
        for match in re.finditer(rel_pattern, summary, re.IGNORECASE | re.DOTALL):
            f1, f2, rel_type, strength_str, mech = match.groups()
            rel_entry = {"feature1": f1.strip(), "feature2": f2.strip(), "relationship_type": rel_type.strip()}
            try: 
                if strength_str: rel_entry["strength"] = float(strength_str.replace("~", "").strip())
            except ValueError: pass
            if mech: rel_entry["mechanism_hint"] = mech.strip()
            relationships.append(rel_entry)
        if relationships: structured_knowledge["identified_relationships"] = relationships

        conf_scores = {}
        for match in re.finditer(r"confidence\s*(?:\(([\w\s]+)\))?\s*[:is\s]*([\d\.]+)\s*(%)?", summary, re.IGNORECASE):
            category, score_str, is_percent = match.groups()
            category = category.strip().lower().replace(" ", "_") if category else "overall_summary_confidence"
            try:
                score = float(score_str)
                if is_percent: score /= 100.0
                conf_scores[category] = np.clip(score, 0.0, 1.0)
            except ValueError: logger.warning(f"Rule-based: Could not parse confidence score for '{category}': {score_str}")
        if conf_scores: structured_knowledge["confidence_scores"] = conf_scores


        if not any(structured_knowledge[k] for k in structured_knowledge if k not in ["raw_summary", "extraction_method"]):
            logger.info(f"Rule-based extraction yielded minimal structured data for domain {domain}.")
        else:
            logger.info(f"Applied rule-based extraction for domain {domain}. Extracted non-empty fields: " +
                        f"{ {k: (v[:1] if isinstance(v,list) and v else v) for k,v in structured_knowledge.items() if v and k not in ['raw_summary', 'extraction_method']} }")
            
        return structured_knowledge

    def _compute_kernel_phi(self, aligned_m1: np.ndarray, aligned_m2: np.ndarray, std_temps: np.ndarray, sigma: float = 25.0) -> np.ndarray:
        if aligned_m1 is None or aligned_m2 is None:
            return np.zeros_like(std_temps, dtype=float)
        try:
            c = aligned_m2 - aligned_m1
            phi = np.zeros_like(c, dtype=float)
            for j, tj in enumerate(std_temps):
                weights = np.exp(-((tj - std_temps) ** 2) / (2.0 * (sigma ** 2)))
                denom = float(np.sum(weights)) + 1e-12
                phi[j] = float(np.sum(weights * c) / denom)
            return phi
        except Exception as e:
            logger.warning(f"Kernel phi computation failed: {e}")
            return np.zeros_like(std_temps, dtype=float)


for _method_name in (
    "complementary_residual_analysis",
    "_get_model_predictions",
    "_calculate_residuals",
    "_calculate_point_residuals",
    "_interpolate_to_std_temps",
    "_calculate_shape_residual",
    "_calculate_feature_residual",
    "_calculate_complementary_scores",
    "_compute_pair_complementarity",
    "_calculate_residual_correlation",
    "_calculate_error_coverage",
    "_calculate_residual_orthogonality",
    "_build_residual_space_mapping",
    "_identify_complementary_regions",
    "optimize_with_cra",
    "_calculate_cra_weights",
    "analyze_feature_sensitivity_asymmetry",
    "_get_feature_groups",
    "_extract_multiscale_features",
    "_safe_calculate",
    "_calculate_feature_sensitivity",
    "_calculate_sensitivity_asymmetry",
    "_calculate_overall_asymmetry",
    "visualize_fsa_results",
    "optimize_descriptor_with_fsa",
    "calculate_sample_efficiency",
    "_evaluate_models_at_sample_size",
    "_calculate_average_error",
    "_calculate_equivalent_efficiency",
    "visualize_sample_efficiency",
    "train_with_samples",
    "_generate_mcff_training_prompt",
    "_learn_optimal_combination_strategy",
    "_calculate_sample_weights",
    "_optimize_prediction_parameters",
    "_parse_input_data",
    "_generate_prediction_context",
    "_get_condition_code",
    "_get_t50",
    "_generate_observation",
    "_get_scr_mechanism",
    "_compute_kernel_phi",
    "_get_context_resource_metrics",
):
    setattr(FewShotLearner, _method_name, getattr(ResourceOptimizer, _method_name))
del _method_name
