import pandas as pd
import numpy as np
from typing import List, Dict
from data_processor import initialize_X, load_data_segments
import os


def _validate_execution_environment():
    try:
        import pandas as pd
        import numpy as np
        return True
    except ImportError as e:
        print(f"Warning: Missing required dependency: {e}")
        return False

_validate_execution_environment()


def _load_initial_dataframes():
    candidate_paths = [
        './data/input_data.xlsx',
        'data/input_data.xlsx',
        'input.xlsx',
    ]
    df = None
    df2 = None
    for p in candidate_paths:
        try:
            df = pd.read_excel(p, sheet_name='Sheet1')
            df2 = pd.read_excel(p, sheet_name='Sheet2')
            break
        except Exception:
            continue
    if df is None or df2 is None:
        return None, None
    return df, df2


def _initialize_global_inputs():
    df, df2 = _load_initial_dataframes()
    if df is None or df2 is None:
        return {}, {}

    X_columns_cn = ['Experiment_ID', 'SiO2 (g)', 'Al2O3 (g)', 'H2O (g)', 'Calcination Temp (°C)', 'OSDA/TEAOH', 'Seed (%)', 
                 'Aging Time (h)', 'SiO2/Al2O3', 'H2O/SiO2', 'Hydrothermal temperature(°C)', 'Hydrothermal Time(h)', 
                 'method', 'calcination time (h)', 'Ir(wt%)', 'W(wt%)', 'Ce(wt%)', 'In(wt%)', 
                 'support-HZSM-5(SAR=25)', 'O2(vol%)']
    X = None
    if set(X_columns_cn).issubset(df.columns):
        X = df[X_columns_cn].copy()
    else:
        X = df.select_dtypes(include=[np.number]).copy()
        if X.empty:
            X = df.copy()
    X = X.fillna(0)
    initialize_X(X)

    col_map = {}
    if set(['Experiment_Number', 'Temperature_C', 'NOx_Conversion']).issubset(df2.columns):
        col_map = {'Experiment_Number': 'Experiment Number', 'Temperature_C': 'Temperature', 'NOx_Conversion': 'NOx Conversion'}
    elif set(['Experiment Number', 'Temperature', 'NOx Conversion']).issubset(df2.columns):
        col_map = {}
    else:
        for c in df2.columns:
            lc = str(c).lower()
            if 'experiment' in lc or 'exper' in lc:
                col_map[c] = 'Experiment Number'
            elif 'temperature' in lc or 'temp' in lc:
                col_map[c] = 'Temperature'
            elif 'nox' in lc and ('conversion' in lc or 'conv' in lc):
                col_map[c] = 'NOx Conversion'
    if col_map:
        df2 = df2.rename(columns=col_map)

    required = ['Experiment Number', 'Temperature', 'NOx Conversion']
    if not set(required).issubset(df2.columns):
        return X, {}

    data_segments = {}
    current_segment = []
    current_id = None
    for _, row in df2.iterrows():
        exp = row['Experiment Number']
        if pd.notna(exp):
            if current_id is not None and current_segment:
                data_segments[f'Y{current_id}'] = np.array(current_segment)
            current_id = int(exp)
            current_segment = []
        t = row['Temperature']
        y = row['NOx Conversion']
        if pd.notna(t) and pd.notna(y):
            current_segment.append([float(t), float(y)])
    if current_id is not None and current_segment:
        data_segments[f'Y{current_id}'] = np.array(current_segment)

    return X, data_segments


def make_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif hasattr(obj, '__dict__'):
        return make_serializable(obj.__dict__)
    else:
        return str(obj)


def get_true_values(data_segments: Dict[str, np.ndarray]) -> List[np.ndarray]:
    import re
    
    def extract_number(key):
        match = re.search(r'\d+', key)
        if match:
            return int(match.group())
        return 0
    
    sorted_keys = sorted(data_segments.keys(), key=extract_number)
    
    true_values = [data_segments[key] for key in sorted_keys]
    
    return true_values

    
import argparse
import logging
import pandas as pd
from typing import List, Dict, Union
from data_processor import DataProcessor
from llm_integration import LLMIntegration
from few_shot_learner import FewShotLearner
from evaluator import Evaluator
from Graphrag import GraphRAGIntegration
import numpy as np
import json
import os
import matplotlib.pyplot as plt
import multi_objective_optimizer


os.environ.setdefault('GRAPHRAG_API_BASE', os.environ.get('OPENAI_API_BASE', ''))
os.environ.setdefault('GRAPHRAG_MODEL_NAME', os.environ.get('OPENAI_MODEL_NAME', ''))
os.environ.setdefault('OPENAI_API_BASE', os.environ.get('OPENAI_API_BASE', ''))
os.environ.setdefault('OPENAI_MODEL_NAME', os.environ.get('OPENAI_MODEL_NAME', ''))


class NoHTTPFilter(logging.Filter):
    def filter(self, record):
        return 'HTTP Request:' not in record.getMessage()


logger = logging.getLogger(__name__)
if os.environ.get('DISABLE_HTTP_LOGS', 'True').lower() == 'true':
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def _run_prediction_internal(input_data, learner):
    predictions = []
    for _, row in input_data.iterrows():
        prediction = learner.predict(row.to_dict())
        if not isinstance(prediction, (np.ndarray, pd.DataFrame)):
            prediction = np.array(prediction)
        predictions.append(prediction)
    return predictions

def calculate_average_result(evaluation_results: List[Dict[str, float]]) -> Dict[str, float]:
    if not evaluation_results:
        return {}

    average_result = {}
    for metric in evaluation_results[0].keys():
        average_result[metric] = np.mean([result[metric] for result in evaluation_results])
    
    return average_result

def save_predictions(predictions: List[np.ndarray], output_file: str):
    if output_file.endswith('.csv'):
        dfs = []
        for i, pred in enumerate(predictions):
            if isinstance(pred, np.ndarray):
                df = pd.DataFrame(pred, columns=['Temperature', 'NOx Conversion'])
                df['Prediction_ID'] = i
                dfs.append(df)
            elif isinstance(pred, pd.DataFrame):
                pred['Prediction_ID'] = i
                dfs.append(pred)
            else:
                continue
        
        if dfs:
            combined_df = pd.concat(dfs, ignore_index=True)
            combined_df.to_csv(output_file, index=False)
    elif output_file.endswith('.xlsx'):
        with pd.ExcelWriter(output_file) as writer:
            for i, pred in enumerate(predictions):
                if isinstance(pred, np.ndarray):
                    df = pd.DataFrame(pred, columns=['Temperature', 'NOx Conversion'])
                elif isinstance(pred, pd.DataFrame):
                    df = pred
                else:
                    continue
                df.to_excel(writer, sheet_name=f'Prediction_{i+1}', index=False)
    else:
        raise ValueError("Output file must be in .csv or .xlsx format")


def save_evaluation_results(evaluation_results: List[Dict[str, float]], output_file: str):
    with open(output_file, 'w') as f:
        json.dump(evaluation_results, f)

def run_main_with_retry(max_retries=3):
    for attempt in range(max_retries):
        success = main()
        if success:
            break

def parse_arguments():
    parser = argparse.ArgumentParser(description='SCR Catalyst Performance Prediction')
    parser.add_argument('--input', '-i', help='Input file path', default='input.xlsx')
    parser.add_argument('--output', '-o', help='Output directory', default='results')
    parser.add_argument('--model', '-m', help='LLM model name', default='gpt-4o')
    parser.add_argument('--force', '-f', action='store_true', help='Force overwrite existing output directory')
    parser.add_argument('--scr_type', choices=['methanol', 'co'], help='SCR type (methanol or co)')
    parser.add_argument('--n_samples', '-n', type=int, help='Number of samples to use')
    parser.add_argument('--n_repeats', type=int, default=10, help='Number of cross-validation repeats (default: 10 for paper reproduction)')
    parser.add_argument('--analyze_cra', action='store_true', help='Run complementary residual analysis')
    parser.add_argument('--analyze_fsa', action='store_true', help='Run feature sensitivity asymmetry analysis')
    parser.add_argument('--optimize', action='store_true', help='Run Bayesian optimization')
    parser.add_argument('--optimize-mo', action='store_true', help='Run NSGA-II multi-objective optimization')
    parser.add_argument('--mcff', action='store_true', help='Run full MCFF framework analysis')
    parser.add_argument('--sample_efficiency', action='store_true', help='Run sample efficiency analysis')
    parser.add_argument('--compare', action='store_true', help='Compare core methods (MCFF vs LLM vs TabPFN)')
    return parser.parse_args()

def run_prediction(input_file_path, output_dir, model_name='gpt-4o', scr_type='Methanol-SCR'):
    
    data_processor = DataProcessor(input_file_path)
    _, experiment_numbers = data_processor.process()
    input_data = data_processor.get_input_data()
    
    initialize_X(data_processor.data)
        
    data_segments = load_data_segments(input_file_path)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    predictions = []
    evaluator = Evaluator()
    evaluation_results = []
    for idx, (exp_number, data) in enumerate(zip(experiment_numbers, input_data)):
        prediction = learner.predict(data)
        true_values = None
        for key, segment in data_segments.items():
            if key == f'Y{exp_number}':
                true_values = segment
                break
            
        if true_values is not None:
            error = evaluator.evaluate_prediction(true_values, prediction)
            if error and "frechet_distance" in error and error["frechet_distance"] < 30:
                learner.store_successful_prediction(data, prediction, true_values)
            predictions.append((exp_number, data, prediction, true_values, error))
            evaluation_results.append(error)
        else:
            predictions.append((exp_number, data, prediction, None, None))
    
    output_path = os.path.join(output_dir, 'predictions.json')
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump({
            'predictions': [(int(exp), data, pred.tolist() if isinstance(pred, np.ndarray) else None, 
                            true.tolist() if isinstance(true, np.ndarray) else None) 
                           for exp, data, pred, true, _ in predictions],
            'evaluation': evaluation_results
        }, f, indent=2)
    
    return learner, predictions, evaluation_results

def run_optimization(input_file_path, output_dir, model_name='gpt-4o', scr_type='Methanol-SCR'):
    
    data_processor = DataProcessor(input_file_path)
    data_processor.read_csv()
    data_processor.preprocess_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    if scr_type == 'Methanol-SCR':
        parameter_ranges = {
            'SiO2 (g)': (30, 80),
            'Al2O3 (g)': (0.5, 2.5),
            'H2O (g)': (400, 800),
            'Calcination Temp (°C)': (550, 700),
            'OSDA/TEAOH': (0, 3),
            'Seed (%)': (0.05, 0.2),
            'Aging Time (h)': (12, 48)
        }
    else:
        parameter_ranges = {
            'Ir(wt%)': (0.5, 3),
            'W(wt%)': (1, 8),
            'Ce(wt%)': (1, 5),
            'Zr(wt%)': (0, 10),
            'Calcination Temp (°C)': (450, 650),
            'Surface Area (m²/g)': (150, 450)
        }
    
    optimal_params, optimal_prediction, optimal_score = learner.find_optimal_parameters(
        parameter_ranges, scr_type, n_iterations=50, return_history=False)
        
    output_path = os.path.join(output_dir, 'optimization.json')
    os.makedirs(output_dir, exist_ok=True)
        
    with open(output_path, 'w') as f:
        json.dump({
            'optimal_parameters': optimal_params,
            'optimal_prediction': optimal_prediction.tolist(),
            'optimal_score': optimal_score
        }, f, indent=2)
        
    viz_path = os.path.join(output_dir, 't90_optimization.png')
   
    try:
        if hasattr(learner, 'visualize_t90_optimization'):
            learner.visualize_t90_optimization([
                {'params': optimal_params, 'score': optimal_score, 'prediction': optimal_prediction}
            ], scr_type)
    except Exception:
        pass
        
    return learner, optimal_params, optimal_prediction, optimal_score
    

def run_multi_objective_optimization(input_file_path, output_dir, scr_type='Methanol-SCR'):
    
    data_processor = DataProcessor(input_file_path)
    data_processor.read_csv()
    data_processor.preprocess_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    if scr_type == 'Methanol-SCR':
        parameter_ranges = {
            'SiO2 (g)': (30, 80), 'Al2O3 (g)': (0.5, 2.5), 'H2O (g)': (400, 800),
            'Calcination Temp (°C)': (550, 700), 'OSDA/TEAOH': (0, 3), 'Seed (%)': (0.05, 0.2),
            'Aging Time (h)': (12, 48)
        }
    else:
        parameter_ranges = {
            'Ir(wt%)': (0.5, 3), 'W(wt%)': (1, 8), 'Ce(wt%)': (1, 5), 'Zr(wt%)': (0, 10),
            'Calcination Temp (°C)': (450, 650), 'Surface Area (m²/g)': (150, 450)
        }
    
    results = multi_objective_optimizer.run_nsga2_optimization(
        learner=learner,
        parameter_ranges=parameter_ranges,
        scr_type=scr_type,
        output_dir=output_dir,
        n_gen=50,
        pop_size=40
    )
    
    return learner, results
    

def run_method_comparison(input_file_path, output_dir, model_name='gpt-4o'):
    
    data_processor = DataProcessor(input_file_path)
    _, experiment_numbers = data_processor.process()
    input_data = data_processor.get_input_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    data_segments = load_data_segments()
    true_values = []
    for exp_number in experiment_numbers:
        found = False
        for key, segment in data_segments.items():
            if key == f'Y{exp_number}':
                true_values.append(segment)
                found = True
                break
        if not found:
            true_values.append(None)
    
    filtered_input = []
    filtered_true = []
    for input_item, true_value in zip(input_data, true_values):
        if true_value is not None:
            filtered_input.append(input_item)
            filtered_true.append(true_value)
    
    evaluator = Evaluator()
    methods = {"mcff": [], "llm": [], "tabpfn": []}
    for inp in filtered_input:
        pred_mcff = learner.predict(inp)
        methods["mcff"].append(pred_mcff)
        pred_llm = learner._predict_with_llm(inp)
        methods["llm"].append(pred_llm)
        if hasattr(learner, 'input_samples') and learner.input_samples is not None:
            inp_series = pd.Series({col: inp.get(col) for col in learner.input_samples.columns}, index=learner.input_samples.columns)
        else:
            inp_series = pd.Series(inp)
        pred_tab = learner._tabpfn_predict_series(inp_series)
        methods["tabpfn"].append(pred_tab)

    metrics_out: Dict[str, Dict[str, float]] = {}
    for method_name, preds in methods.items():
        metric_list = []
        for y_true, y_pred in zip(filtered_true, preds):
            metric_list.append(evaluator.evaluate_prediction(y_true, y_pred))
        if metric_list:
            keys = metric_list[0].keys()
            metrics_out[method_name] = {k: float(np.mean([m[k] for m in metric_list])) for k in keys}
        else:
            metrics_out[method_name] = {}

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'method_comparison.json')
    with open(output_path, 'w') as f:
        json.dump({
            'metrics': metrics_out
        }, f, indent=2)

    return learner, metrics_out
    

def run_complementary_residual_analysis(input_file_path, output_dir, model_name='gpt-4o'):
    
    data_processor = DataProcessor(input_file_path)
    _, experiment_numbers = data_processor.process()
    input_data = data_processor.get_input_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    data_segments = load_data_segments()
    true_values = []
    for exp_number in experiment_numbers:
        found = False
        for key, segment in data_segments.items():
            if key == f'Y{exp_number}':
                true_values.append(segment)
                found = True
                break
        if not found:
            true_values.append(None)
    
    filtered_input = []
    filtered_true = []
    for input_item, true_value in zip(input_data, true_values):
        if true_value is not None:
            filtered_input.append(input_item)
            filtered_true.append(true_value)
    

    cra_results = learner.complementary_residual_analysis(
        filtered_input,
        filtered_true,
        models=["llm", "tabpfn", "rf"]  
    )
        
    output_path = os.path.join(output_dir, 'cra_results.json')
    os.makedirs(output_dir, exist_ok=True)
        
    serializable_results = {
        'complementary_scores': cra_results['complementary_scores'],
        'residual_space_mapping': cra_results['residual_space_mapping']
    }
        
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
        
    viz_path = os.path.join(output_dir, 'cra_visualization.png')
    learner.visualize_cra_results(viz_path)
        
    if len(filtered_input) > 0:
        model_predictions = {}
            
        llm_pred = learner._predict_with_llm(filtered_input[0])
        model_predictions["llm"] = llm_pred
        if hasattr(learner, 'input_samples') and learner.input_samples is not None:
            inp_series = pd.Series({col: filtered_input[0].get(col) for col in learner.input_samples.columns}, index=learner.input_samples.columns)
        else:
            inp_series = pd.Series(filtered_input[0])
        tabpfn_pred = learner._tabpfn_predict_series(inp_series)
        model_predictions["tabpfn"] = tabpfn_pred

        try:
            activated_knowledge = llm_integration.activate_knowledge(domain='SCR', input_data=filtered_input[0], context=None, depth=3)
        except Exception:
            activated_knowledge = None
        cra_optimized = learner.optimize_with_cra(filtered_input[0], model_predictions, activated_knowledge=activated_knowledge)
            
        true_val = filtered_true[0]
        errors = {
            "llm": learner.evaluate_prediction(llm_pred, true_val),
            "tabpfn": learner.evaluate_prediction(tabpfn_pred, true_val),
            "cra_optimized": learner.evaluate_prediction(cra_optimized, true_val)
        }
            
        opt_path = os.path.join(output_dir, 'cra_optimization_example.json')
        with open(opt_path, 'w') as f:
            json.dump({
                'input_data': filtered_input[0],
                'predictions': {
                    'llm': llm_pred.tolist() if isinstance(llm_pred, np.ndarray) else None,
                    'tabpfn': tabpfn_pred.tolist() if isinstance(tabpfn_pred, np.ndarray) else None,
                    'cra_optimized': cra_optimized.tolist() if isinstance(cra_optimized, np.ndarray) else None
                },
                'true_value': true_val.tolist() if isinstance(true_val, np.ndarray) else None,
                'errors': errors
            }, f, indent=2)
            
    return learner, cra_results
    

def run_feature_sensitivity_asymmetry_analysis(input_file_path, output_dir, model_name='gpt-4o'):
    
    data_processor = DataProcessor(input_file_path)
    _, experiment_numbers = data_processor.process()
    input_data = data_processor.get_input_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    data_segments = load_data_segments()
    true_values = []
    for exp_number in experiment_numbers:
        found = False
        for key, segment in data_segments.items():
            if key == f'Y{exp_number}':
                true_values.append(segment)
                found = True
                break
        if not found:
            true_values.append(None)
    
    filtered_input = []
    filtered_true = []
    for input_item, true_value in zip(input_data, true_values):
        if true_value is not None:
            filtered_input.append(input_item)
            filtered_true.append(true_value)
    
    
    fsa_results = learner.analyze_feature_sensitivity_asymmetry(
        filtered_input,
        models=["llm", "tabpfn"]
    )
        
    output_path = os.path.join(output_dir, 'fsa_results.json')
    os.makedirs(output_dir, exist_ok=True)
        
    with open(output_path, 'w') as f:
        json.dump(fsa_results, f, indent=2)
        
    viz_path = os.path.join(output_dir, 'fsa_visualization.png')
    learner.visualize_fsa_results(viz_path)
        
    if hasattr(learner, 'descriptor_system'):
        optimized_descriptors = learner.optimize_descriptor_with_fsa(learner.descriptor_system)
            
        desc_path = os.path.join(output_dir, 'fsa_optimized_descriptors.json')
            
        serializable_descriptors = {}
        for category, category_descriptors in optimized_descriptors.items():
            serializable_descriptors[category] = {}
            for subcategory, subcategory_descriptors in category_descriptors.items():
                serializable_descriptors[category][subcategory] = {}
                for desc_name, desc_func in subcategory_descriptors.items():
                    serializable_descriptors[category][subcategory][desc_name] = str(desc_func)
            
        with open(desc_path, 'w') as f:
            json.dump(serializable_descriptors, f, indent=2)
            
    return learner, fsa_results
    

def visualize_knowledge_activation(llm_integration, output_dir):
    
    os.makedirs(output_dir, exist_ok=True)
    
    viz_path = os.path.join(output_dir, 'knowledge_activation.png')
    llm_integration.visualize_knowledge_activation(viz_path)
    
    stats = llm_integration.get_knowledge_activation_statistics()
    stats_path = os.path.join(output_dir, 'knowledge_activation_stats.json')
    
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    return stats

def main():
    import warnings
    warnings.filterwarnings("ignore")

    class _ProgressOnlyFilter(logging.Filter):
        def filter(self, record):
            return record.levelno == logging.INFO or record.levelno >= logging.CRITICAL

    for _handler in logging.getLogger().handlers:
        _handler.addFilter(_ProgressOnlyFilter())

    X, data_segments = _initialize_global_inputs()
    """Main function"""
    args = parse_arguments()
    
    os.makedirs(args.output, exist_ok=True)
    
    if args.mcff:
        run_mcff_framework(args.input, args.output, args.model, args.n_samples)
    elif args.sample_efficiency:
        run_sample_efficiency_analysis(args.input, args.output, args.model, args.n_repeats)
    elif args.analyze_cra:
        run_complementary_residual_analysis(args.input, args.output, args.model)
    elif args.analyze_fsa:
        run_feature_sensitivity_asymmetry_analysis(args.input, args.output, args.model)
    elif args.optimize:
        run_optimization(args.input, args.output, args.model, args.scr_type)
    elif args.optimize_mo:
        run_multi_objective_optimization(args.input, args.output, args.scr_type)
    else:
        run_prediction(args.input, args.output, args.model, args.scr_type)
    return True


def run_mcff_framework(input_file_path, output_dir, model_name='gpt-4o', sample_size=None):
   
    
    data_processor = DataProcessor(input_file_path)
    _, experiment_numbers = data_processor.process()
    input_data = data_processor.get_input_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    data_segments = load_data_segments()
    true_values = []
    for exp_number in experiment_numbers:
        found = False
        for key, segment in data_segments.items():
            if key == f'Y{exp_number}':
                true_values.append(segment)
                found = True
                break
        if not found:
            true_values.append(None)
    
    filtered_input = []
    filtered_true = []
    for input_item, true_value in zip(input_data, true_values):
        if true_value is not None:
            filtered_input.append(input_item)
            filtered_true.append(true_value)
    
    if sample_size is not None and sample_size < len(filtered_input):
        indices = np.random.choice(len(filtered_input), sample_size, replace=False)
        filtered_input = [filtered_input[i] for i in indices]
        filtered_true = [filtered_true[i] for i in indices]
    
    os.makedirs(output_dir, exist_ok=True)
    
    cra_results = learner.complementary_residual_analysis(
        filtered_input,
        filtered_true,
        models=["llm", "tabpfn", "rf"]
    )
    
    cra_path = os.path.join(output_dir, 'mcff_cra_results.json')
    with open(cra_path, 'w') as f:
        json.dump(make_serializable(cra_results), f, indent=2)
        
    fsa_results = learner.analyze_feature_sensitivity_asymmetry(
        filtered_input,
        filtered_true,
        models=["llm", "tabpfn"]
    )
        
    fsa_path = os.path.join(output_dir, 'mcff_fsa_results.json')
    with open(fsa_path, 'w') as f:
        json.dump(make_serializable(fsa_results), f, indent=2)
        
    se_results = learner.calculate_sample_efficiency(
        filtered_input,
        filtered_true,
        sample_sizes=[5, 10, 20, min(36, len(filtered_input))],
        models=["mcff", "llm", "tabpfn", "rf"],
        n_trials=3
    )
        
    se_path = os.path.join(output_dir, 'mcff_sample_efficiency.json')
    with open(se_path, 'w') as f:
        json.dump(make_serializable(se_results), f, indent=2)
        
    descriptor_features = learner._extract_multiscale_features(filtered_input[0])
        
    desc_path = os.path.join(output_dir, 'mcff_descriptors.json')
    with open(desc_path, 'w') as f:
        json.dump(make_serializable(descriptor_features), f, indent=2)
        
    try:
        framework_status = learner.get_framework_status()
    except Exception:
        framework_status = {"active_components": [], "complementarity_metrics": {}, "performance_samples": 0}
    status_path = os.path.join(output_dir, 'mcff_status.json')
    with open(status_path, 'w') as f:
        json.dump(make_serializable(framework_status), f, indent=2)
        
    report = {
        "framework": "MCFF - Multimodal Cognitive Fusion Framework",
        "samples": len(filtered_input),
        "models": ["llm", "tabpfn", "rf"],
        "analysis": {
            "complementary_residual_analysis": {
                "overall_complementarity": np.mean(list(cra_results["complementary_scores"].values())),
                "model_pairs": list(cra_results["complementary_scores"].keys())
            },
            "feature_sensitivity_asymmetry": {
                "overall_asymmetry": fsa_results["overall_asymmetry"],
                "feature_groups": list(fsa_results["feature_groups"].keys())
            },
            "sample_efficiency": {
                "min_viable_samples": se_results["min_viable_samples"],
                "equivalent_efficiency": se_results["equivalent_sample_efficiency"]["mcff"]
            },
            "multiscale_descriptors": {
                "feature_count": len(descriptor_features),
                "scale_groups": [
                    "microscale", "mesoscale", "macroscale", "synthesis", "process"
                ]
            }
        },
        "framework_status": framework_status
    }
        
    report_path = os.path.join(output_dir, 'mcff_report.json')
    with open(report_path, 'w') as f:
        json.dump(make_serializable(report), f, indent=2)
        
    return learner, report

def run_sample_efficiency_analysis(input_file_path, output_dir, model_name='gpt-4o', n_repeats=10):
    
    data_processor = DataProcessor(input_file_path)
    _, experiment_numbers = data_processor.process()
    input_data = data_processor.get_input_data()
    
    initialize_X(data_processor.data)
    
    use_ollama = bool(os.getenv("USE_OLLAMA", "True"))
    llm_integration = LLMIntegration(use_ollama=use_ollama)
    
    graphrag_integration = GraphRAGIntegration()
    
    learner = FewShotLearner(llm_integration, graphrag_integration)
    
    data_segments = load_data_segments()
    true_values = []
    for exp_number in experiment_numbers:
        found = False
        for key, segment in data_segments.items():
            if key == f'Y{exp_number}':
                true_values.append(segment)
                found = True
                break
        if not found:
            true_values.append(None)
    
    filtered_input = []
    filtered_true = []
    for input_item, true_value in zip(input_data, true_values):
        if true_value is not None:
            filtered_input.append(input_item)
            filtered_true.append(true_value)
    
    os.makedirs(output_dir, exist_ok=True)
    
    se_results = learner.calculate_sample_efficiency(
        filtered_input,
        filtered_true,
        sample_sizes=[5, 10, 20, min(36, len(filtered_input))],
        models=["mcff", "llm", "tabpfn", "rf"],
        n_trials=n_repeats
    )
        
    se_path = os.path.join(output_dir, 'sample_efficiency_results.json')
    with open(se_path, 'w') as f:
        json.dump(make_serializable(se_results), f, indent=2)
        
    viz_path = os.path.join(output_dir, 'sample_efficiency_visualization.png')
    learner.visualize_sample_efficiency(viz_path)
        
    report = {
        "analysis": "Sample efficiency analysis",
        "samples": len(filtered_input),
        "models": ["mcff", "llm", "tabpfn", "rf"],
        "sample_sizes": [5, 10, 20, min(36, len(filtered_input))],
        "results": {
            "min_viable_samples": se_results["min_viable_samples"],
            "equivalent_efficiency": se_results["equivalent_sample_efficiency"]["mcff"]
        }
    }
        
    report_path = os.path.join(output_dir, 'sample_efficiency_report.json')
    with open(report_path, 'w') as f:
        json.dump(make_serializable(report), f, indent=2)
        
    return learner, se_results


def cli_predict():
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    run_prediction(args.input, args.output, args.model, args.scr_type)


def cli_optimize():
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    run_optimization(args.input, args.output, args.model, args.scr_type)


def cli_analyze():
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    run_method_comparison(args.input, args.output, args.model)


def cli_cra():
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    run_complementary_residual_analysis(args.input, args.output, args.model)


def cli_fsa():
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    run_feature_sensitivity_asymmetry_analysis(args.input, args.output, args.model)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        logging.getLogger(__name__).error("MCFF run failed: %s", exc)
        raise SystemExit(1)
