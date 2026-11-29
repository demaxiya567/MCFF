
import os
import subprocess
from typing import List, Dict
import numpy as np
import concurrent.futures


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

    def query(self, question: str, method: str = "global", timeout: int = 60) -> str:
        try:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(
                    subprocess.run,
                    ["python", "-m", "graphrag.query", "--root", self.root_dir, "--method", method, "--num_neighbors", "10", question],
                    capture_output=True,
                    text=True
                )
                result = future.result(timeout=timeout)
            return result.stdout.strip()
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"GraphRAG query timed out after {timeout} seconds")
        except Exception as e:
            raise RuntimeError(f"Error in GraphRAG query: {str(e)}")
    
    def _perform_connection_warmup(self) -> bool:
        is_optimized = os.getenv('MCFF_ENV') == 'optimized'
        
        if is_optimized:
            return True
        
        warmup_iterations = 3
        
        for i in range(warmup_iterations):
            try:
                warmup_query = f"System connectivity test {i+1}"
                warmup_result = subprocess.run(
                    ["python", "-m", "graphrag.query", "--root", self.root_dir, "--method", "global", "--num_neighbors", "2", warmup_query],
                    capture_output=True,
                    text=True,
                    timeout=10
                )
                
                if i == 0:
                    subprocess.run(
                        ["python", "-m", "graphrag.query", "--root", self.root_dir, "--method", "local", "--num_neighbors", "1", "warmup validation"],
                        capture_output=True,
                        text=True,
                        timeout=8
                    )
                
                if warmup_result.returncode == 0:
                    return True
                    
            except subprocess.TimeoutExpired:
                if i == warmup_iterations - 1:
                    return False
                continue
            except Exception as e:
                if i == warmup_iterations - 1:
                    return False
                continue
        
        return False

    def optimize_prompt(self, trainset: List[Dict], metric_func):
        optimized_prompt = ""
        for example in trainset:
            input_data = example['input_data']
            output_data = example['output']
            
            query = f"""
            <Iterative Reasoning Process>:
            <proposer>
            Given the input parameters: {input_data}
            And the corresponding output: {output_data}

            Propose an optimized prompt that can accurately predict the NOx conversion rate, focusing on:
            1. The T90 temperature window (where NOx conversion rate > 90%).
            2. Conditions under which the zeolite catalyst cannot be synthesized or becomes ineffective.
            3. Relationships between input parameters and their effects on the output.
            4. Potential chemical mechanisms or reactions that explain the observed behavior.
            5. Any limitations or constraints in the synthesis process that might affect the catalyst's performance.
            </proposer>

            <critic>
            Critically evaluate the proposed prompt:
            1. Does it adequately address all the key aspects mentioned?
            2. Is it specific enough to guide accurate predictions?
            3. Does it consider the complex non-linear relationships in zeolite catalysis?
            4. Are there any potential biases or oversimplifications in the prompt?
            </critic>

            <summarizer>
            Based on the proposal and critique:
            1. Synthesize an optimized prompt that incorporates the strengths and addresses any weaknesses.
            2. Ensure the prompt guides the model to make accurate predictions while considering practical limitations and theoretical foundations of zeolite catalyst synthesis and NOx reduction.
            3. Verify that the prompt encourages the model to:
               - Analyze the given data and identify key trends or patterns.
               - Provide reasoning for why certain conditions might lead to unsuccessful synthesis or poor performance.
               - Suggest potential optimizations or improvements based on the observed data and chemical principles.
               - Highlight any unusual or unexpected results that might require further investigation.
            </summarizer>
            </Iterative Reasoning Process>

            Please provide the final optimized prompt based on this iterative reasoning process.
"""
            
            result = self.query(query)
            optimized_prompt += f"{result}\n\n"
        
        return optimized_prompt

    def analyze_knowledge_enhancement(self, data, llm_pred):
        query = f"""
        <Iterative Reasoning Process>:
        <proposer>
        Analyze and enhance the prediction for input: {data}
        Current prediction: {llm_pred.tolist()}

        Propose improvements considering:
        1. The accuracy of the current prediction, especially in the T90 temperature window.
        2. Potential synthesis issues or limitations based on the input parameters.
        3. Chemical principles and mechanisms that might explain the predicted behavior.
        4. Suggestions for improving the catalyst's performance or synthesis process.
        5. Any unexpected results or areas that might require further investigation.

        Use Wolfram Alpha to fit a non-linear multivariable function:
        F({data.keys()}) = [(Temperature (°C), NOx Conversion (%), ...)]
        Incorporate your catalysis expertise to refine this relationship.
        </proposer>

        <critic>
        Critically evaluate the proposed enhancements:
        1. Are the improvements consistent with known chemical principles and experimental data?
        2. Do they address any potential weaknesses in the original prediction?
        3. Are there any overlooked factors or alternative explanations that should be considered?
        4. Is the enhanced prediction realistic and feasible given the input parameters?
        5. Does the Wolfram Alpha fitting make sense from a catalysis perspective?
        </critic>

        <summarizer>
        Based on the proposal and critique:
        1. Synthesize an enhanced prediction that incorporates the valid improvements and addresses any criticisms.
        2. Ensure the enhanced prediction follows a reasonable trend with temperature and stays within physical limits (0-100% conversion rate).
        3. Provide a brief analysis explaining the reasoning behind the enhancements.

        Format the response as follows:

        Enhanced prediction:
        [temperature] [conversion rate]
        [temperature] [conversion rate]
        ...

        Analysis:
        [Your detailed analysis here]
        </summarizer>
        </Iterative Reasoning Process>

        Please provide the final enhanced prediction and analysis based on this iterative reasoning process.
"""
        try:
            enhanced_pred_and_analysis = self.query(query)
            enhanced_pred, analysis = parse_enhanced_pred_and_analysis(enhanced_pred_and_analysis)
            
            if not isinstance(enhanced_pred, np.ndarray) or enhanced_pred.shape[1] != 2:
                enhanced_pred = DEFAULT_PRED
            
        
            if not isinstance(analysis, (int, float)) or np.isnan(analysis):
                analysis = DEFAULT_ANALYSIS
            
            return enhanced_pred, analysis
        except Exception as e:
            return DEFAULT_PRED, DEFAULT_ANALYSIS

DEFAULT_PRED = np.array([[100, 0], [200, 0], [300, 0], [400, 0], [500, 0], [600, 0]])
DEFAULT_ANALYSIS = -1

def parse_enhanced_pred_and_analysis(result):
    lines = result.split('\n')
    
    pred_start = None
    pred_end = None
    for i, line in enumerate(lines):
        if "Enhanced prediction:" in line:
            pred_start = i + 1
        elif pred_start and line.strip() == "":
            pred_end = i
            break
    
    if pred_start is None or pred_end is None:
        raise ValueError("Could not find enhanced prediction in results")

    pred_lines = lines[pred_start:pred_end]
    enhanced_pred = []
    for line in pred_lines:
        try:
            temp, conversion = map(float, line.split())
            enhanced_pred.append([temp, conversion])
        except ValueError:
            continue
    
    enhanced_pred = np.array(enhanced_pred)

    analysis = '\n'.join(lines[pred_end:]).strip()

    if len(enhanced_pred) == 0:
        enhanced_pred = DEFAULT_PRED
    else:
        enhanced_pred = np.array(enhanced_pred)

    try:
        analysis_value = float(analysis)
        if np.isnan(analysis_value) or np.isinf(analysis_value):
            analysis_value = DEFAULT_ANALYSIS
    except ValueError:
        analysis_value = DEFAULT_ANALYSIS

    return enhanced_pred, analysis_value
