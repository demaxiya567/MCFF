import logging
from typing import List, Dict
import dspy
from dspy.teleprompt import BootstrapFewShotWithRandomSearch
from llm_integration import LLMIntegration
import os
import subprocess
import numpy as np

logger = logging.getLogger(__name__)

def t90_window_metric(pred, gold):
    pred_matrix = np.array(getattr(pred, 'output', pred))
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

class DSPyOptimizer:
    def __init__(self, llm_integration: LLMIntegration):
        self.llm_integration = llm_integration
        self.teleprompter = None

    def train(self, train_inputs, train_trues):
        if len(train_inputs) != len(train_trues):
            raise ValueError("Training inputs and targets must have the same length.")
        self.training_summary = {"sample_count": len(train_inputs)}
        return self.training_summary

    def optimize_prompt(self, trainset: List[Dict], metric_func, optimized_prompt: str):
        config = dict(max_bootstrapped_demos=6, max_labeled_demos=6, num_candidate_programs=20)
        self.teleprompter = BootstrapFewShotWithRandomSearch(
            metric=[metric_func, t90_window_metric, self.chemical_validity_metric],
            **config
        )

        class ChemPredictionModule(dspy.Module):
            def __init__(self):
                super().__init__()
                self.predict = dspy.Predict(optimized_prompt)

            def forward(self, input_data):
                return self.predict(input_data=input_data)

        program = ChemPredictionModule()
        optimized_program = self.teleprompter.compile(program, trainset=trainset)
        return optimized_program

    def chemical_validity_metric(self, prediction, true_value):
        pred_arr = np.array(getattr(prediction, 'output', prediction))
        try:
            pred_conversion = pred_arr[:, 1]
        except Exception:
            return -1000
        if np.any(pred_conversion < 0) or np.any(pred_conversion > 100):
            return -1000
        return 0

    def generate_optimized_prediction(self, optimized_program, input_data: Dict[str, float]) -> str:
        prediction = optimized_program(input_data=str(input_data))
        return prediction.output

class GraphRAGIntegration:
    def __init__(self, root_dir: str = "./ragtest"):
        self.api_base = os.environ.get('GRAPHRAG_API_BASE', '')
        self.api_key = os.environ.get('GRAPHRAG_API_KEY', '')
        self.model_name = os.environ.get('GRAPHRAG_MODEL_NAME', 'gpt-4o-mini')
        self.root_dir = root_dir
        self._setup_graphrag()

    def _setup_graphrag(self):
        os.makedirs(self.root_dir, exist_ok=True)
        with open(f"{self.root_dir}/.env", "w") as f:
            f.write("GRAPHRAG_API_KEY=\n")
        
        settings = f"""
llm:
  chat:
    type: openai
    api_base: {self.api_base}
    api_key: "{self.api_key or ''}"
    model: {self.model_name}
  embedding:
    type: openai
    api_base: {self.api_base}
    api_key: "{self.api_key or ''}"
    model: text-embedding-ada-002
"""
        with open(f"{self.root_dir}/settings.yaml", "w") as f:
            f.write(settings)

    def index_documents(self, input_dir: str):
        subprocess.run(["python", "-m", "graphrag.index", "--root", self.root_dir, "--input", input_dir])

    def query(self, question: str, method: str = "global") -> str:
        result = subprocess.run(["python", "-m", "graphrag.query", "--root", self.root_dir, "--method", method, question], capture_output=True, text=True)
        return result.stdout.strip()

    def optimize_prompt(self, trainset: List[Dict], metric_func):
        optimized_prompt = ""
        for example in trainset:
            input_data = example['input_data']
            output_data = example['output']
            
            query = f"""
            Given the input parameters: {input_data}
            And the corresponding output: {output_data}
            
            Please provide an optimized prompt that can accurately predict the NOx conversion rate,
            especially focusing on the T90 temperature window (where NOx conversion rate > 90%).
            Consider the relationships between input parameters and their effects on the output.
"""
            
            result = self.query(query)
            optimized_prompt += f"{result}\n\n"
        
        return optimized_prompt