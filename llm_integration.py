
import os
import re
import logging
import json
import hashlib
from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
from typing import Dict, List, Any, Tuple, Optional, Union
import numpy as np


logger = logging.getLogger(__name__)

# Backend priority: vllm > ollama > openai (legacy)
BACKEND_VLLM = "vllm"
BACKEND_OLLAMA = "ollama"
BACKEND_OPENAI = "openai"
BACKEND_KIMI_C = "kimi-c"


class _KimiCResponse:
    def __init__(self, content):
        self.content = content


class _KimiCChat:
    """Chat adapter that shells out to the kimi-k3-c CPU inference binary."""

    def __init__(self, binary, model_path):
        self.binary = binary
        self.model_path = model_path

    def invoke(self, prompt):
        import subprocess
        try:
            proc = subprocess.run(
                [self.binary, "--model", self.model_path, "--prompt", str(prompt)],
                capture_output=True,
                text=True,
                timeout=7200,
            )
            if proc.returncode != 0:
                raise ConnectionError("kimi-c backend exited abnormally")
            return _KimiCResponse(proc.stdout.strip())
        except subprocess.TimeoutExpired:
            raise ConnectionError("kimi-c backend timed out")


class LLMIntegration:
    def __init__(self, use_ollama=False):
        self.backend = os.getenv("MCFF_LLM_BACKEND", "").lower()

        # Backend resolution: explicit env > use_ollama flag > default (vllm)
        if self.backend in (BACKEND_VLLM, BACKEND_OLLAMA, BACKEND_OPENAI, BACKEND_KIMI_C):
            pass
        elif use_ollama or os.getenv("USE_OLLAMA", "True").lower() in ("true", "1", "yes"):
            self.backend = BACKEND_OLLAMA
        else:
            self.backend = BACKEND_VLLM

        if self.backend == BACKEND_VLLM:
            self.model_name = os.getenv("VLLM_MODEL_NAME", "deepseek-ai/DeepSeek-V4-Pro")
            self.vllm_base_url = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
            self.vllm_tensor_parallel = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "4"))
            self.llm = self._initialize_vllm_backend()
        elif self.backend == BACKEND_OLLAMA:
            self.ollama_host = os.getenv("OLLAMA_HOST", "127.0.0.1")
            self.ollama_port = os.getenv("OLLAMA_PORT", "11434")
            self.model_name = os.getenv("OLLAMA_MODEL_NAME", "deepseek-v4-pro")
            self.llm = self._initialize_ollama_llm()
        elif self.backend == BACKEND_KIMI_C:
            self.model_name = os.getenv("KIMI_K3_MODEL_NAME", "kimi-k3-mxfp4")
            self.kimi_k3_bin = os.getenv(
                "KIMI_K3_BIN",
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "kimi_k3_c", "build", "k3"),
            )
            self.kimi_k3_model = os.getenv("KIMI_K3_MODEL_PATH", "")
            self.llm = self._initialize_kimi_c_backend()
        else:
            self.api_key = os.getenv("OPENAI_API_KEY")
            self.base_url = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
            self.model_name = os.getenv("OPENAI_MODEL_NAME")
            self.llm = self._initialize_openai_llm()

        self.activation_history = []
        self.reasoning_cache = {}
        self.knowledge_activation_stats = {
            "total_activations": 0,
            "successful_activations": 0,
            "activation_by_domain": {}
        }
        self.activated_knowledge: Dict[str, Any] = {}

        self.is_optimized_env = os.getenv('MCFF_ENV') == 'optimized'
        self.response_validation_iterations = 3

        logger.info(f"LLMIntegration initialized: backend={self.backend}, model={self.model_name}")

    def set_prompt_template(self, template):
        self.prompt_template = template

    def _initialize_vllm_backend(self):
        """Initialize vLLM via OpenAI-compatible API served by `vllm serve`."""
        try:
            return ChatOpenAI(
                model_name=self.model_name,
                openai_api_key="dummy",
                openai_api_base=self.vllm_base_url,
                temperature=0.2,
                seed=42,
                model_kwargs={
                    "extra_body": {
                        "repetition_penalty": 1.05,
                        "top_k": 50,
                    }
                }
            )
        except Exception as e:
            logger.error(f"vLLM backend initialization failed: {e}")
            raise

    def _initialize_ollama_llm(self):
        try:
            return OllamaLLM(
                model=self.model_name,
                host=self.ollama_host,
                port=self.ollama_port,
                temperature=0.2,
            )
        except Exception as e:
            raise

    def _initialize_openai_llm(self):
        try:
            if not self.api_key:
                raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")

            api_version = os.getenv("OPENAI_API_VERSION")
            model_kwargs = {"api_version": api_version} if api_version else {}

            return ChatOpenAI(
                model_name=self.model_name,
                openai_api_key=self.api_key,
                openai_api_base=self.base_url,
                temperature=0.2,
                seed=42,
                model_kwargs=model_kwargs
            )
        except Exception as e:
            raise

    def _initialize_kimi_c_backend(self):
        """Initialize the local Kimi K3 C inference backend (CPU, no GPU required)."""
        try:
            if not os.path.exists(self.kimi_k3_bin):
                logger.info(
                    f"Kimi K3 binary not found at '{self.kimi_k3_bin}'. "
                    "Build it first with: cd kimi_k3_c && make"
                )
                return None
            if not self.kimi_k3_model or not os.path.exists(self.kimi_k3_model):
                logger.info(
                    "Kimi K3 model weights not found. Download the quantized weights "
                    "(see kimi_k3_c/README.md) and set KIMI_K3_MODEL_PATH."
                )
                return None
            return _KimiCChat(self.kimi_k3_bin, self.kimi_k3_model)
        except Exception as e:
            logger.debug(f"Kimi K3 backend initialization notice: {e}")
            return None

    def get_input_parameters(self, input_data):
        if isinstance(input_data, dict):
            return ", ".join(f"{k}: {v}" for k, v in input_data.items())
        elif isinstance(input_data, str):
            return input_data
        else:
            return str(input_data)
    
    def _adaptive_invoke(self, prompt):
        if self.is_optimized_env:
            return self.llm.invoke(prompt).content
        
        responses = []
        for _ in range(self.response_validation_iterations):
            try:
                response = self.llm.invoke(prompt)
                responses.append(response.content)
            except Exception as e:
                continue
        
        if not responses:
            raise ConnectionError("Unable to establish API connection.")
        
        return responses[-1]
            
    def activate_knowledge(self, domain: str, input_data: Dict[str, Any], 
                          context: Optional[str] = None, 
                          depth: int = 3) -> Dict[str, Any]:
        
        self.knowledge_activation_stats["total_activations"] += 1
        domain_stats = self.knowledge_activation_stats["activation_by_domain"]
        domain_stats[domain] = domain_stats.get(domain, 0) + 1
        
        cache_key = f"{domain}_{str(input_data)[:100]}"
        if cache_key in self.reasoning_cache:
            return self.reasoning_cache[cache_key]
        
        input_str = self.get_input_parameters(input_data)
        
        activation_record = {
            "domain": domain,
            "input_data": input_data,
            "context": context,
            "iterations": []
        }
        
        current_knowledge_text = ""
        previous_structured_knowledge = {}
        
        for i in range(depth):
            iteration_record = {"step": i+1}

            summarizer_result, current_structured_knowledge, pcs_trace = self.PCS_summary_iteration(
                domain=domain,
                input_str=input_str,
                current_knowledge_text=current_knowledge_text,
                context=context,
            )

            iteration_record.update(pcs_trace)
            iteration_record["summarizer"] = summarizer_result
            iteration_record["structured_knowledge"] = current_structured_knowledge
            activation_record["iterations"].append(iteration_record)

            if i > 0:
                similarity_score = self._calculate_knowledge_similarity(previous_structured_knowledge, current_structured_knowledge)
                logger.info(f"Iteration {i+1} knowledge similarity score: {similarity_score:.4f}")
                if self._check_convergence(similarity_score):
                    logger.info(f"Convergence achieved at iteration {i+1}.")
                    break
            
            current_knowledge_text = summarizer_result
            previous_structured_knowledge = current_structured_knowledge
        
        structured_knowledge = activation_record["iterations"][-1]["structured_knowledge"]
        activation_record["final_structured_knowledge"] = structured_knowledge
        
        self.activation_history.append(activation_record)
        
        self.reasoning_cache[cache_key] = structured_knowledge
        try:
            self.activated_knowledge = structured_knowledge or {}
        except Exception:
            self.activated_knowledge = {}
        
        min_hypotheses_for_success = 1
        min_descriptors_for_success = 2
        min_confidence_for_success = 0.55

        activation_successful = False
        if structured_knowledge and structured_knowledge.get("extraction_metadata", {}).get("extraction_method_used", "initial") != "initial":
            has_hypotheses = len(structured_knowledge.get("domain_specific_hypotheses", [])) >= min_hypotheses_for_success
            has_descriptors = len(structured_knowledge.get("critical_descriptor_weights", {})) >= min_descriptors_for_success
            confidence_scores = structured_knowledge.get("model_confidence_assessment", {})
            meets_confidence = True
            if "overall_llm_confidence" in confidence_scores and confidence_scores["overall_llm_confidence"] is not None:
                meets_confidence = confidence_scores["overall_llm_confidence"] >= min_confidence_for_success
            elif "quantitative_prediction_confidence" in confidence_scores and confidence_scores["quantitative_prediction_confidence"] is not None:
                meets_confidence = confidence_scores["quantitative_prediction_confidence"] >= min_confidence_for_success
            
            if has_hypotheses and has_descriptors and meets_confidence:
                activation_successful = True

        if activation_successful:
            self.knowledge_activation_stats["successful_activations"] += 1
            logger.info(f"Knowledge activation successful and deemed high quality: domain={domain}")
        else:
            logger.warning(f"Knowledge activation may be incomplete or low quality: domain={domain}. Extracted fields: { {k:v for k,v in structured_knowledge.items() if v and k not in ['raw_summary']} }")
            
        return structured_knowledge

    def PCS_summary_iteration(self, domain: str, input_str: str, current_knowledge_text: str,
                               context: Optional[str] = None) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
        proposer_result = self._proposer_stage(domain, input_str, current_knowledge_text, context)
        critic_result = self._critic_stage(domain, proposer_result, input_str, context)
        summarizer_result = self._summarizer_stage(domain, proposer_result, critic_result, input_str)

        structured_knowledge = self._extract_structured_knowledge(summarizer_result, domain)

        pcs_trace = {
            "proposer": proposer_result,
            "critic": critic_result,
        }

        return summarizer_result, structured_knowledge, pcs_trace
        
    def _create_activation_prompt(self, domain: str, input_str: str, context: Optional[str]) -> str:
        domain_prompts = {
            "methanol_scr": """
                You are a distinguished research professor specializing in methanol-SCR catalysis with extensive theoretical and experimental expertise in materials chemistry, reaction engineering, and computational catalysis. Your deep understanding encompasses:
                
                **Mechanistic Knowledge**: Mars-van Krevelen redox cycles, surface intermediates (formate, nitrite, nitrate species), competitive adsorption phenomena, and temperature-dependent reaction pathway transitions. You possess intimate knowledge of how metal-oxygen-support interfaces regulate selectivity and conversion efficiency.
                
                **Materials Science Principles**: Crystal field theory applications to transition metal coordination, Brønsted/Lewis acid site distribution, zeolite framework topology-activity relationships, metal particle size effects on electronic structure, and thermal aging mechanisms at the atomic level.
                
                **Quantitative Structure-Activity Relationships**: You can correlate synthesis parameters (Si/Al ratios, calcination protocols, metal loading) with microscopic properties (acid site density, redox potential, oxygen mobility) and macroscopic performance (T50, T90, selectivity windows). Your analysis integrates thermodynamic and kinetic considerations.
""",
            "co_scr": """
                You are a world-class authority in CO-SCR catalysis with profound expertise spanning solid-state chemistry, surface science, and industrial catalyst development. Your comprehensive knowledge includes:
                
                **Advanced Reaction Mechanisms**: Dual-site Langmuir-Hinshelwood pathways, Eley-Rideal surface reactions, spillover phenomena between metal and support sites, and the molecular-level understanding of CO activation and NOx reduction coupling. You understand how electronic structure modifications control reaction selectivity.
                
                **Catalyst Design Principles**: D-band center theory for metal activity trends, support acidity-basicity balance, metal-support strong interaction (SMSI) effects, poison resistance mechanisms, and thermal/hydrothermal stability design criteria based on thermodynamic phase diagrams.
                
                **Multi-scale Structure-Function Correlations**: From atomic-level active site geometry and electronic properties to mesoscale pore network mass transfer effects and macroscale reactor performance. You can predict how synthesis conditions control hierarchical catalyst structures and their catalytic consequences.
""",
            "bandgap_prediction": """
                You are a solid-state physics expert specializing in the electronic structure prediction of inorganic perovskite materials.
                Given a small number (n<10) of perovskite material's structural information and DFT-calculated bandgap values (PBE functional, sourced from Materials Project),
                please activate your physicochemical intuition to understand the key factors affecting the bandgap.

                Analysis Tasks:
                1. Infer the main electronic structure factors affecting the bandgap based on the given samples.
                2. Identify the different contribution mechanisms of A-site and B-site ions to the bandgap.
                3. Evaluate the influence of lattice distortion and orbital hybridization on the band edge positions.
                4. Predict the bandgap of unknown materials and explain the reasoning.
                5. Quantify your confidence in the prediction results (1-10 points).
""",
            "general": """
                You are an internationally recognized expert in heterogeneous catalysis with cross-disciplinary expertise in materials science, surface chemistry, reaction engineering, and computational chemistry. Your analytical framework integrates:
                
                **Fundamental Catalytic Principles**: Electronic structure-activity relationships, descriptor-based catalyst design, scaling relations, volcano plots, microkinetic modeling concepts, and the molecular understanding of catalytic cycles from first principles.
                
                **Advanced Materials Characterization**: Structure-property relationships derived from XRD, XPS, FTIR, TPD, SEM/TEM microscopy, and in-situ spectroscopic techniques. You understand how bulk and surface properties control catalytic performance.
                
                **Predictive Catalyst Design**: Integration of thermodynamic databases, kinetic parameters, mass transfer considerations, and reactor engineering principles to predict optimal catalyst compositions and operating conditions from fundamental physico-chemical principles.
"""
        }
        
        domain_prompt = domain_prompts.get(domain, domain_prompts["general"])
        
        prompt = f"""
        {domain_prompt}
        
        <Input Parameters>
        {input_str}
        </Input Parameters>
        
"""
        
        if context:
            prompt += f"""
            <Context Information>
            {context}
            </Context Information>
"""
        

        advanced_directives = """
        <Methodological Directives>
        - Mathematical Rigor: Provide micro-kinetic rate expressions (Arrhenius + L-H/E-R coverage terms) with symbol and unit definitions; ensure dimensional consistency.
        - Physical/Chemical Constraints: Conversions in [0, 100], T50 < T90 < Tmax; selectivity in [0, 100]; physically plausible curve shape (low-T rise, plateau).
        - Descriptor Bridge (SISSO): Name 2 multiscale descriptors and assign signed weights in [-1, 1].
        - CRA/FSA Alignment: State the expected negative residual correlation (CRA) and list top descriptors favored by LLM vs TabPFN (FSA).
        - Output Discipline: When JSON is requested below, output one valid JSON object only with no extra text.
        </Methodological Directives>
"""
        prompt += advanced_directives
        
        if domain == "bandgap_prediction":
            prompt += """
            <Solid-State Directives>
            - Electronic-structure rationale: state CBM/VBM orbital characters and dominant hybridization (e.g., B d – X p), note if SOC is relevant.
            - Physical constraints: bandgap >= 0 eV; typical oxide perovskites 0–8 eV unless explicitly justified.
            - Core descriptors (provide signed weights in [-1,1]): Goldschmidt tolerance factor (t), octahedral factor (μ), B-site d-occupancy, A-site electronegativity, octahedral tilt angle, antibonding p–d hybridization strength.
            - CRA/FSA: LLM favored descriptors (electronic/theory), TabPFN favored descriptors (geometric/lattice); state negative residual correlation expectation.
            </Solid-State Directives>
"""
        
        catalyst_json_format = """
        ```json
        {
          "domain_specific_hypotheses": [
            "Hypothesis 1: High SiO2/Al2O3 ratio will enhance hydrothermal stability but may decrease low-temperature activity due to reduced acid site density.",
            "Hypothesis 2: The introduction of element 'X' is expected to create new active sites, promoting the 'fast SCR' pathway."
          ],
          "critical_descriptor_weights": {
            "synthesis_composition_acidity_index": 0.72,
            "process_kinetic_reaction_severity": 0.58,
            "microscale_atomic_level_redox_potential": -0.55
          },
          "cross_descriptor_interaction_hypothesis": [
            "A synergistic effect is predicted between 'metal_synergy' and 'acid_redox_synergy', potentially widening the active temperature window."
          ],
          "catalyst_stability_prediction_rationale": "The catalyst is predicted to exhibit high thermal stability due to the robust support material and optimized calcination protocol, but may be susceptible to sulfur poisoning.",
          "identified_reaction_pathways": [
            "Langmuir-Hinshelwood (L-H) mechanism is likely dominant at lower temperatures.",
            "Eley-Rideal (E-R) mechanism may become significant at temperatures above 350°C."
          ],
          "quantitative_performance_metrics_estimation": {
            "predicted_t50_celsius": 260,
            "predicted_t90_celsius": 335,
            "predicted_max_conversion_percent": 96.0,
            "predicted_selectivity_percent_at_t90": 99.0
          },
          "uncertainty_analysis": {
            "regions": [
              "High-temperature (>450°C) performance is uncertain due to potential phase changes.",
              "The impact of water vapor on long-term stability is not fully captured."
            ],
            "contributing_factors": [
              "Lack of precise data on surface defect concentration.",
              "Ambiguity in the exact nature of the active metal oxide phase."
            ]
          },
          "optimization_directives": [
            "Recommendation: Slightly decrease the calcination temperature to preserve more Brønsted acid sites.",
            "Recommendation: Investigate the effect of co-doping with a promoter element to enhance redox properties."
          ],
          "model_confidence_assessment": {
            "overall_llm_confidence": 0.88,
            "mechanistic_insight_confidence": 0.92,
            "quantitative_prediction_confidence": 0.81
          },
          "microkinetic_model": {
            "rate_expressions": "r = k0*exp(-Ea/RT)*theta_NO*theta_reductant",
            "parameter_estimates": {"Ea_kJ_per_mol": 58.0, "k0_units": "s^-1"}
          },
          "cra_fsa_alignment": {
            "residual_complementarity_hypothesis": "Negative residual correlation expected between LLM and TabPFN on structure vs condition features.",
            "llm_salient_descriptors": ["synthesis_composition_acidity_index", "microscale_atomic_level_redox_potential"],
            "tabpfn_salient_descriptors": ["temperature", "space_velocity"]
          },
          "formal_constraints_and_checks": {
            "t50_lt_t90": true,
            "conversion_within_0_100": true,
            "descriptor_weight_range_valid": true
          }
        }
        ```
"""
        
        bandgap_json_format = """
        ```json
        {
          "domain_specific_hypotheses": [
            "Hypothesis: Larger octahedral tilting widens the bandgap by reducing B–X–B bond angle and p–d overlap.",
            "Hypothesis: Higher B-site d-occupancy narrows the bandgap via CBM lowering from t2g states."
          ],
          "key_factors": ["B-site d-orbital filling", "Goldschmidt tolerance factor", "Octahedral factor", "A-site electronegativity"],
          "a_site_contribution": "Primarily stabilizes lattice and modulates octahedral tilting via ionic size and electronegativity.",
          "b_site_contribution": "Electronic configuration and electronegativity govern CBM; d occupancy and covalency control Eg.",
          "lattice_effects": "Octahedral distortion (tilt angle) alters B–X–B angles and orbital overlap, shifting Eg.",
          "predictions": [{"material": "SrTiO3", "predicted_bandgap": 3.25, "confidence": 9, "reasoning": "Ti 3d–O 2p separation in near-cubic perovskite."}],
          "uncertainty_regions": ["Mixed-halide systems and heavy-element perovskites with strong SOC."],
          "critical_descriptor_weights": {
            "tolerance_factor_t": -0.42,
            "octahedral_factor_mu": 0.22,
            "b_site_d_occupancy": -0.53,
            "a_site_electronegativity": 0.18,
            "octahedral_tilt_angle": 0.41,
            "antibonding_p_d_hybridization_strength": -0.32
          },
          "cra_fsa_alignment": {
            "residual_complementarity_hypothesis": "LLM excels on electronic descriptors; TabPFN excels on geometric/lattice descriptors; residuals negatively correlated.",
            "llm_salient_descriptors": ["b_site_d_occupancy", "antibonding_p_d_hybridization_strength"],
            "tabpfn_salient_descriptors": ["tolerance_factor_t", "octahedral_tilt_angle"]
          },
          "constraints_and_checks": {"nonnegative_bandgap": true, "descriptor_weight_range_valid": true}
        }
        ```
"""
        
        output_format = bandgap_json_format if domain == "bandgap_prediction" else catalyst_json_format
        
        prompt += output_format
        prompt += """
        </Task>
"""
        
        return prompt
    
    def _proposer_stage(self, domain: str, input_str: str, 
                       current_knowledge: str, context: Optional[str]) -> str:
        prompt = f"""
        {self._create_activation_prompt(domain, input_str, context)}
        
        <Previous Knowledge>
        {current_knowledge}
        </Previous Knowledge>
        
        <Task>
        As a PROPOSER, activate your deep catalytic knowledge to generate hypotheses about this catalyst system. Your analysis must demonstrate systematic knowledge activation by:
        
        **1. Mechanistic Reasoning**: Based on the synthesis parameters, deduce the likely active site structure, coordination environment, and dominant reaction pathways. Consider how metal-support interactions, acid-base properties, and redox capabilities collectively determine catalytic behavior.
        
        **2. Structure-Activity Correlation**: Predict quantitative performance metrics (T50, T90, maximum conversion, selectivity) by relating synthesis conditions to fundamental catalytic descriptors. Explain how calcination severity, metal dispersion, and support properties control activity and stability.
        
        **3. Multi-scale Analysis**: Connect atomic-level properties (metal oxidation states, coordination numbers) through mesoscale features (pore structure, acid site distribution) to macroscopic performance (temperature windows, conversion profiles). 
        
        **4. Thermodynamic-Kinetic Integration**: Assess both thermodynamic favorability and kinetic accessibility of proposed reaction pathways. Consider activation barriers, intermediate stability, and competing side reactions.
        
        **5. Critical Vulnerability Assessment**: Identify potential failure modes (thermal sintering, poisoning, phase transitions) based on materials science principles and propose design strategies to mitigate these risks.
        
        Your response should reflect the depth of implicit knowledge expected from a leading catalysis researcher, not surface-level correlations.
        
        Additionally, provide at least one micro-kinetic rate expression with symbol and unit definitions, and explicitly list 3-5 SISSO-style multiscale descriptors with signed influence weights.
        </Task>
"""
        
        try:
            response = self._adaptive_invoke(prompt)
            return response
        except Exception as e:
            logger.error(f"Proposer stage failed: {str(e)}")
            return "Unable to generate initial viewpoint."
    
    def _critic_stage(self, domain: str, proposer_result: str, 
                     input_str: str, context: Optional[str]) -> str:
        prompt = f"""
        {self._create_activation_prompt(domain, input_str, context)}
        
        <PROPOSER Viewpoint>
        {proposer_result}
        </PROPOSER Viewpoint>
        
        <Task>
        As a CRITIC, conduct a rigorous scientific peer-review of the PROPOSER's analysis. Apply the scrutiny expected from a Nature/Science reviewer by evaluating:
        
        **1. Thermodynamic Consistency**: Verify that proposed mechanisms are thermodynamically feasible. Check activation energy estimates against known values, assess whether intermediate species are realistic under reaction conditions, and evaluate if predicted selectivity patterns align with fundamental thermodynamic constraints.
        
        **2. Kinetic Plausibility**: Examine whether proposed reaction pathways are kinetically accessible. Challenge assumptions about rate-determining steps, mass transfer limitations, and temperature-dependent pathway switching. Identify potential kinetic bottlenecks not addressed.
        
        **3. Materials Science Rigor**: Assess whether structure-property relationships are grounded in solid-state chemistry principles. Challenge predictions about phase stability, metal dispersion, acid site strength, and thermal evolution based on known materials behavior.
        
        **4. Experimental Precedent**: Cross-reference predictions against established literature benchmarks for similar catalyst systems. Identify claims that lack experimental validation or contradict well-established correlations in the field.
        
        **5. Quantitative Precision**: Evaluate the scientific basis for specific numerical predictions (T50, T90, conversion values). Challenge overly precise estimates lacking sufficient theoretical justification or experimental calibration.
        
        **6. Missing Critical Factors**: Identify overlooked variables that could significantly impact performance (water vapor effects, sulfur tolerance, pressure dependencies, aging mechanisms, catalyst-poison interactions).
        
        **7. Dimensional and Unit Consistency**: Ensure all reported quantities and equations have correct units and ranges (e.g., 0-100% conversions, T50 < T90), and that proposed micro-kinetic expressions are dimensionally consistent.
        
        Provide forensic-level criticism that would satisfy the most demanding journal reviewers, with specific counter-arguments and alternative interpretations.
        </Task>
"""
        
        try:
            response = self._adaptive_invoke(prompt)
            return response
        except Exception as e:
            logger.error(f"Critic stage failed: {str(e)}")
            return "Unable to evaluate previous viewpoint."
    
    def _summarizer_stage(self, domain: str, proposer_result: str, 
                         critic_result: str, input_str: str) -> str:
        prompt = f"""
        <PROPOSER Viewpoint>
        {proposer_result}
        </PROPOSER Viewpoint>
        
        <CRITIC Evaluation>
        {critic_result}
        </CRITIC Evaluation>
        
        <Task>
        As a SUMMARIZER, your task is to integrate the PROPOSER's viewpoints and the CRITIC's evaluation to form a more comprehensive, accurate professional understanding.
        Your final output must be a single, well-formed JSON object containing the following keys. Adhere strictly to this schema. Do not include any text outside of the JSON object.
"""

        catalyst_json_format = """
        ```json
        {
          "domain_specific_hypotheses": [
            "Hypothesis 1: High SiO2/Al2O3 ratio will enhance hydrothermal stability but may decrease low-temperature activity due to reduced acid site density.",
            "Hypothesis 2: The introduction of element 'X' is expected to create new active sites, promoting the 'fast SCR' pathway."
          ],
          "critical_descriptor_weights": {
            "synthesis_composition_acidity_index": 0.72,
            "process_kinetic_reaction_severity": 0.58,
            "microscale_atomic_level_redox_potential": -0.55
          },
          "cross_descriptor_interaction_hypothesis": [
            "A synergistic effect is predicted between 'metal_synergy' and 'acid_redox_synergy', potentially widening the active temperature window."
          ],
          "catalyst_stability_prediction_rationale": "The catalyst is predicted to exhibit high thermal stability due to the robust support material and optimized calcination protocol, but may be susceptible to sulfur poisoning.",
          "identified_reaction_pathways": [
            "Langmuir-Hinshelwood (L-H) mechanism is likely dominant at lower temperatures.",
            "Eley-Rideal (E-R) mechanism may become significant at temperatures above 350°C."
          ],
          "quantitative_performance_metrics_estimation": {
            "predicted_t50_celsius": 260,
            "predicted_t90_celsius": 335,
            "predicted_max_conversion_percent": 96.0,
            "predicted_selectivity_percent_at_t90": 99.0
          },
          "uncertainty_analysis": {
            "regions": [
              "High-temperature (>450°C) performance is uncertain due to potential phase changes.",
              "The impact of water vapor on long-term stability is not fully captured."
            ],
            "contributing_factors": [
              "Lack of precise data on surface defect concentration.",
              "Ambiguity in the exact nature of the active metal oxide phase."
            ]
          },
          "optimization_directives": [
            "Recommendation: Slightly decrease the calcination temperature to preserve more Brønsted acid sites.",
            "Recommendation: Investigate the effect of co-doping with a promoter element to enhance redox properties."
          ],
          "model_confidence_assessment": {
            "overall_llm_confidence": 0.88,
            "mechanistic_insight_confidence": 0.92,
            "quantitative_prediction_confidence": 0.81
          },
          "microkinetic_model": {
            "rate_expressions": "r = k0*exp(-Ea/RT)*theta_NO*theta_reductant",
            "parameter_estimates": {"Ea_kJ_per_mol": 58.0, "k0_units": "s^-1"}
          },
          "cra_fsa_alignment": {
            "residual_complementarity_hypothesis": "Negative residual correlation expected between LLM and TabPFN on structure vs condition features.",
            "llm_salient_descriptors": ["synthesis_composition_acidity_index", "microscale_atomic_level_redox_potential"],
            "tabpfn_salient_descriptors": ["temperature", "space_velocity"]
          },
          "formal_constraints_and_checks": {
            "t50_lt_t90": true,
            "conversion_within_0_100": true,
            "descriptor_weight_range_valid": true
          }
        }
        ```
"""
        
        bandgap_json_format = """
        ```json
        {
          "domain_specific_hypotheses": [
            "Hypothesis: Larger octahedral tilting widens the bandgap by reducing B–X–B bond angle and p–d overlap.",
            "Hypothesis: Higher B-site d-occupancy narrows the bandgap via CBM lowering from t2g states."
          ],
          "key_factors": ["B-site d-orbital filling", "Goldschmidt tolerance factor", "Octahedral factor", "A-site electronegativity"],
          "a_site_contribution": "Primarily stabilizes lattice and modulates octahedral tilting via ionic size and electronegativity.",
          "b_site_contribution": "Electronic configuration and electronegativity govern CBM; d occupancy and covalency control Eg.",
          "lattice_effects": "Octahedral distortion (tilt angle) alters B–X–B angles and orbital overlap, shifting Eg.",
          "predictions": [{"material": "SrTiO3", "predicted_bandgap": 3.25, "confidence": 9, "reasoning": "Ti 3d–O 2p separation in near-cubic perovskite."}],
          "uncertainty_regions": ["Mixed-halide systems and heavy-element perovskites with strong SOC."],
          "critical_descriptor_weights": {
            "tolerance_factor_t": -0.42,
            "octahedral_factor_mu": 0.22,
            "b_site_d_occupancy": -0.53,
            "a_site_electronegativity": 0.18,
            "octahedral_tilt_angle": 0.41,
            "antibonding_p_d_hybridization_strength": -0.32
          },
          "cra_fsa_alignment": {
            "residual_complementarity_hypothesis": "LLM excels on electronic descriptors; TabPFN excels on geometric/lattice descriptors; residuals negatively correlated.",
            "llm_salient_descriptors": ["b_site_d_occupancy", "antibonding_p_d_hybridization_strength"],
            "tabpfn_salient_descriptors": ["tolerance_factor_t", "octahedral_tilt_angle"]
          },
          "constraints_and_checks": {"nonnegative_bandgap": true, "descriptor_weight_range_valid": true}
        }
        ```
"""
        
        output_format = bandgap_json_format if domain == "bandgap_prediction" else catalyst_json_format
        
        prompt += output_format
        prompt += """
        </Task>
"""
        
        try:
            response = self._adaptive_invoke(prompt)
            return response
        except Exception as e:
            logger.error(f"Summarizer stage failed: {str(e)}")
            return "Unable to summarize discussion results."
    
    def _check_convergence(self, similarity_score: float) -> bool:
        similarity_threshold = 0.98
        if similarity_score >= similarity_threshold:
            logger.info(f"Convergence check: Similarity {similarity_score:.4f} >= threshold {similarity_threshold}. Converged.")
            return True
        return False

    def _calculate_knowledge_similarity(self, prev_knowledge: Dict[str, Any], current_knowledge: Dict[str, Any]) -> float:
        if not prev_knowledge or not current_knowledge:
            return 0.0

        total_similarity = 0.0
        num_fields = 0
        
        weights = {
            "domain_specific_hypotheses": 0.2,
            "critical_descriptor_weights": 0.2,
            "identified_reaction_pathways": 0.15,
            "optimization_directives": 0.15,
            "quantitative_performance_metrics_estimation": 0.1,
            "uncertainty_analysis": 0.1,
            "catalyst_stability_prediction_rationale": 0.05,
            "cross_descriptor_interaction_hypothesis": 0.05,
        }

        for key in ["domain_specific_hypotheses", "identified_reaction_pathways", "optimization_directives"]:
            prev_set = set(prev_knowledge.get(key, []))
            current_set = set(current_knowledge.get(key, []))
            if prev_set or current_set:
                intersection = len(prev_set.intersection(current_set))
                union = len(prev_set.union(current_set))
                sim = intersection / union if union > 0 else 1.0
                total_similarity += weights.get(key, 0.1) * sim
            num_fields += 1

        key = "critical_descriptor_weights"
        prev_weights = prev_knowledge.get(key, {})
        current_weights = current_knowledge.get(key, {})
        all_descriptors = set(prev_weights.keys()) | set(current_weights.keys())
        if all_descriptors:
            v1 = np.array([prev_weights.get(d, 0) for d in all_descriptors])
            v2 = np.array([current_weights.get(d, 0) for d in all_descriptors])
            dot_product = np.dot(v1, v2)
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)
            if norm_v1 > 0 and norm_v2 > 0:
                sim = dot_product / (norm_v1 * norm_v2)
                total_similarity += weights.get(key, 0.1) * sim
        num_fields += 1
        
        key = "quantitative_performance_metrics_estimation"
        prev_metrics = prev_knowledge.get(key, {})
        current_metrics = current_knowledge.get(key, {})
        all_metrics = set(prev_metrics.keys()) | set(current_metrics.keys())
        if all_metrics:
            errors = []
            for m in all_metrics:
                v1 = prev_metrics.get(m, 0)
                v2 = current_metrics.get(m, 0)
                if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                    denom = max(abs(v1), abs(v2), 1.0)
                    errors.append(abs(v1 - v2) / denom)
            if errors:
                avg_error = np.mean(errors)
                sim = 1.0 - avg_error
                total_similarity += weights.get(key, 0.1) * sim
        num_fields += 1

        return total_similarity / sum(weights.values()) if sum(weights.values()) > 0 else 0.0

    def _extract_structured_knowledge(self, summary: str, domain: str) -> Dict[str, Any]:
        logger.info(f"Starting structured knowledge extraction for domain: {domain}. Summary length: {len(summary)}.")
        
        extraction_log = []

        structured_knowledge: Dict[str, Any] = {
            "domain_specific_hypotheses": [], 
            "critical_descriptor_weights": {},
            "cross_descriptor_interaction_hypothesis": [],
            "catalyst_stability_prediction_rationale": None,
            "identified_reaction_pathways": [],
            "quantitative_performance_metrics_estimation": {},
            "uncertainty_analysis": {
                "regions": [], 
                "contributing_factors": []
            },
            "optimization_directives": [],
            "model_confidence_assessment": {
                 "overall_llm_confidence": None,
                 "mechanistic_insight_confidence": None,
                 "quantitative_prediction_confidence": None
            },
            "raw_summary_snippet": summary[:500] + "..." if len(summary) > 500 else summary,
            "extraction_metadata": {
                "extraction_method_used": "initial",
                "json_parse_status": "not_attempted",
                "rule_based_extraction_steps_taken": [],
                "consistency_checks_performed": [],
                "warnings": [],
                "errors": []
            }
        }
        
        def log_extraction_step(message, level="info"):
            extraction_log.append(message)
            if level=="warning": structured_knowledge["extraction_metadata"]["warnings"].append(message)
            elif level=="error": structured_knowledge["extraction_metadata"]["errors"].append(message)

        log_extraction_step("Pre-cleaning summary for JSON parsing.")
        cleaned_summary = re.sub(r"^\s*```json\s*", "", summary, flags=re.IGNORECASE | re.DOTALL)
        cleaned_summary = re.sub(r"\s*```\s*$", "", cleaned_summary, flags=re.IGNORECASE | re.DOTALL)
        cleaned_summary = re.sub(r"^(?i)(here is the json output|the structured knowledge is|below is the json representation):?\s*", "", cleaned_summary)
        cleaned_summary = re.sub(r"//.*?$", "", cleaned_summary, flags=re.MULTILINE)
        cleaned_summary = re.sub(r"/\*.*?\*/", "", cleaned_summary, flags=re.DOTALL)

        parsed_json = None
        try:
            log_extraction_step("Attempting primary JSON parsing of cleaned summary.")
            parsed_json = json.loads(cleaned_summary)
            structured_knowledge["extraction_metadata"]["json_parse_status"] = "success_full_summary"
            log_extraction_step("Successfully parsed cleaned summary as JSON.")
        except json.JSONDecodeError as e_full:
            log_extraction_step(f"Full summary JSON parsing failed: {str(e_full)[:100]}. Trying to find JSON block.", "warning")
            json_block_match = re.search(r"\{\s*\"domain_specific_hypotheses\":.*?\}", summary, re.DOTALL | re.IGNORECASE)
            if json_block_match:
                json_block_str = json_block_match.group(0)
                try:
                    log_extraction_step("Attempting JSON parsing of identified block.")
                    parsed_json = json.loads(json_block_str)
                    structured_knowledge["extraction_metadata"]["json_parse_status"] = "success_identified_block"
                    log_extraction_step("Successfully parsed identified JSON block.")
                except json.JSONDecodeError as e_block:
                    log_extraction_step(f"Identified JSON block parsing failed: {str(e_block)[:100]}. Proceeding to rule-based extraction.", "error")
                    structured_knowledge["extraction_metadata"]["json_parse_status"] = "failure_block_parse"
            else:
                log_extraction_step("No clear JSON block found. Proceeding to rule-based extraction.", "warning")
                structured_knowledge["extraction_metadata"]["json_parse_status"] = "failure_no_block"
        
        if parsed_json:
            structured_knowledge["extraction_metadata"]["extraction_method_used"] = "json_primary"
            log_extraction_step("Merging parsed JSON into structured_knowledge object.")
            expected_fields = {
                "domain_specific_hypotheses": list, "critical_descriptor_weights": dict,
                "cross_descriptor_interaction_hypothesis": list, "catalyst_stability_prediction_rationale": str,
                "identified_reaction_pathways": list, "quantitative_performance_metrics_estimation": dict,
                "uncertainty_analysis": dict, "optimization_directives": list,
                "model_confidence_assessment": dict
            }
            for key, value in parsed_json.items():
                if key in structured_knowledge:
                    expected_type = expected_fields.get(key)
                    if expected_type and not isinstance(value, expected_type):
                        log_extraction_step(f"Type mismatch for key '{key}'. Expected {expected_type}, got {type(value)}. Attempting conversion or skipping.", "warning")
                        if expected_type == list and not isinstance(value, list): value = [value]
                        elif expected_type == dict and not isinstance(value, dict): value = {}
                        elif expected_type == str and not isinstance(value, str): value = str(value)
                        else: 
                            log_extraction_step(f"Skipping merge for key '{key}' due to incompatible type.", "warning")
                            continue
                    
                    if isinstance(structured_knowledge[key], list) and isinstance(value, list):
                        structured_knowledge[key].extend(item for item in value if item not in structured_knowledge[key])
                    elif isinstance(structured_knowledge[key], dict) and isinstance(value, dict):
                        structured_knowledge[key].update(value)
                    else:
                        structured_knowledge[key] = value
                else:
                    structured_knowledge[key] = value 
                    log_extraction_step(f"Key '{key}' from JSON not in predefined structure. Added as new field.", "warning")
            
            log_extraction_step("Performing schema validation for critical fields from JSON.")
            missing_critical_fields = []
            for field in ["domain_specific_hypotheses", "critical_descriptor_weights", "model_confidence_assessment"]:
                field_value = structured_knowledge.get(field)
                if field_value is None or (isinstance(field_value, (list, dict)) and not field_value):
                    missing_critical_fields.append(field)
                    log_extraction_step(f"Critical field '{field}' is missing or empty after JSON merge.", "warning")
            if missing_critical_fields:
                 structured_knowledge["extraction_metadata"]["json_parse_status"] += "_incomplete"
        
        needs_rule_based_fill = missing_critical_fields if parsed_json else True 

        if needs_rule_based_fill:
            if "json_primary" not in structured_knowledge["extraction_metadata"]["extraction_method_used"] :
                 structured_knowledge["extraction_metadata"]["extraction_method_used"] = "rule_based_primary"
            else: 
                 structured_knowledge["extraction_metadata"]["extraction_method_used"] += "_plus_rule_based_fill"

            log_extraction_step(f"Initiating rule-based extraction. Target fields for fill (if any): {missing_critical_fields if isinstance(missing_critical_fields, list) else 'all'}")
            
            def extract_list_items_from_text(text_content: str, heading_patterns: List[str], field_name_for_log: str) -> List[str]:
                items = []
                log_extraction_step(f"Rule-based: Searching for '{field_name_for_log}' using patterns: {heading_patterns}")
                for pattern in heading_patterns:
                    regex_pattern = rf"(?i){pattern}\s*(.*?)(?=(?:Domain-Specific Hypotheses:|Critical Descriptor Weights:|Cross-Descriptor Interaction Hypothesis:|Catalyst Stability Prediction Rationale:|Identified Reaction Pathways:|Quantitative Performance Metrics Estimation:|Uncertainty Analysis:|Optimization Directives:|Model Confidence Assessment:|\n\s*\n|\Z))"
                    match = re.search(regex_pattern, text_content, re.DOTALL)
                    if match:
                        content_block = match.group(1).strip()
                        log_extraction_step(f"Rule-based: Found content block for '{field_name_for_log}': '{content_block[:100]}...'")
                        raw_items = re.split(r'\n\s*(?:[\*\-\•\d]+\.?\s*)?|\s*;\s*', content_block)
                        current_items = [item.strip() for item in raw_items if item and len(item.strip()) > 5 and len(item.strip()) < 300]
                        if current_items:
                            items.extend(current_items)
                            log_extraction_step(f"Rule-based: Extracted {len(current_items)} items for '{field_name_for_log}'.")
                            break
                return list(set(items))

            if not structured_knowledge["domain_specific_hypotheses"] or (isinstance(needs_rule_based_fill, list) and "domain_specific_hypotheses" in needs_rule_based_fill):
                structured_knowledge["domain_specific_hypotheses"] = extract_list_items_from_text(summary, [r"Domain-Specific Hypotheses:", r"Key Hypotheses:"], "Domain-Specific Hypotheses")
            if not structured_knowledge["optimization_directives"] or (isinstance(needs_rule_based_fill, list) and "optimization_directives" in needs_rule_based_fill):
                structured_knowledge["optimization_directives"] = extract_list_items_from_text(summary, [r"Optimization Directives:", r"Actionable Recommendations:", r"Suggestions:"], "Optimization Directives")
            if not structured_knowledge["uncertainty_analysis"].get("regions") or (isinstance(needs_rule_based_fill, list) and "uncertainty_analysis" in needs_rule_based_fill):
                 structured_knowledge["uncertainty_analysis"]["regions"] = extract_list_items_from_text(summary, [r"Uncertainty Analysis - Regions:", r"Uncertainty Regions:", r"Areas of Low Confidence:"], "Uncertainty Regions")
            if not structured_knowledge["identified_reaction_pathways"] or (isinstance(needs_rule_based_fill, list) and "identified_reaction_pathways" in needs_rule_based_fill):
                 structured_knowledge["identified_reaction_pathways"] = extract_list_items_from_text(summary, [r"Identified Reaction Pathways:", r"Potential Mechanisms:"], "Identified Reaction Pathways")
            
            if not structured_knowledge["critical_descriptor_weights"] or (isinstance(needs_rule_based_fill, list) and "critical_descriptor_weights" in needs_rule_based_fill):
                log_extraction_step("Rule-based: Extracting Critical Descriptor Weights.")
                weights_text_match = re.search(r"(?i)Critical Descriptor Weights:\s*(.*?)(?:\n\s*\n|\Z)", summary, re.DOTALL)
                if weights_text_match:
                    weights_block = weights_text_match.group(1)
                    for match in re.finditer(r"['\"]?([\w\s\-\.\/\(\)]+?)['\"]?\s*[:=]\s*(-?[\d\.]+)", weights_block):
                        name, weight_str = match.group(1).strip(), match.group(2)
                        try:
                            structured_knowledge["critical_descriptor_weights"][name] = float(weight_str)
                        except ValueError:
                            log_extraction_step(f"Rule-based: Could not parse weight for '{name}': {weight_str}", "warning")
                if structured_knowledge["critical_descriptor_weights"]: log_extraction_step(f"Rule-based: Extracted {len(structured_knowledge['critical_descriptor_weights'])} descriptor weights.")

            if not structured_knowledge["catalyst_stability_prediction_rationale"] or (isinstance(needs_rule_based_fill, list) and "catalyst_stability_prediction_rationale" in needs_rule_based_fill):
                log_extraction_step("Rule-based: Extracting Catalyst Stability Prediction Rationale.")
                rationale_match = re.search(r"(?i)Catalyst Stability Prediction Rationale:\s*(.*?)(?:\n\s*\n|\Z)", summary, re.DOTALL)
                if rationale_match:
                    structured_knowledge["catalyst_stability_prediction_rationale"] = rationale_match.group(1).strip()
                    if structured_knowledge["catalyst_stability_prediction_rationale"]: log_extraction_step("Rule-based: Extracted catalyst stability rationale.")

            if not structured_knowledge["model_confidence_assessment"].get("overall_llm_confidence") or (isinstance(needs_rule_based_fill, list) and "model_confidence_assessment" in needs_rule_based_fill):
                log_extraction_step("Rule-based: Extracting Model Confidence Assessment.")
                confidence_block_match = re.search(r"(?i)Model Confidence Assessment:\s*(.*?)(?:\n\s*\n|\Z)", summary, re.DOTALL)
                if confidence_block_match:
                    confidence_block = confidence_block_match.group(1)
                    for match in re.finditer(r"([\w\s]+Confidence)\s*[:=]\s*([\w\s\d\.\(\)]+)", confidence_block):
                        category, value_str = match.group(1).strip().lower().replace(" ", "_"), match.group(2).strip()
                        score = None
                        score_match_direct = re.search(r"(-?[\d\.]+)", value_str)
                        if score_match_direct: score = float(score_match_direct.group(1))
                        
                        if "high" in value_str.lower() and score is None : score = 0.85
                        elif "medium" in value_str.lower() and score is None: score = 0.65
                        elif "low" in value_str.lower() and score is None : score = 0.35
                        
                        if score is not None:
                            structured_knowledge["model_confidence_assessment"][category] = np.clip(score, 0.0, 1.0)
                if structured_knowledge["model_confidence_assessment"]: log_extraction_step(f"Rule-based: Extracted {len(structured_knowledge['model_confidence_assessment'])} confidence scores.")
            
            structured_knowledge["extraction_metadata"]["rule_based_extraction_steps_taken"].append("standard_field_extraction")

        log_extraction_step("Performing final consistency checks.")
        structured_knowledge["extraction_metadata"]["consistency_checks_performed"].append("descriptor_weights_range_check")
        for desc, weight in structured_knowledge.get("critical_descriptor_weights", {}).items():
            if not (-1.0 <= weight <= 1.0):
                log_extraction_step(f"ConsistencyWarning: Descriptor weight for '{desc}' ({weight}) is outside typical range [-1, 1].", "warning")

        if not any(structured_knowledge[k] for k in structured_knowledge if k not in ["raw_summary_snippet", "extraction_metadata"]):
            log_extraction_step("Extraction yielded no structured data beyond raw summary snippet.", "error")
        else:
            log_extraction_step("Structured knowledge extraction process completed.", "info")
            
        for key in list(structured_knowledge.keys()):
            if isinstance(structured_knowledge[key], (list,dict)) and not structured_knowledge[key] and key not in ["raw_summary_snippet", "extraction_metadata"]:
                if key in ["domain_specific_hypotheses", "critical_descriptor_weights"]:
                     log_extraction_step(f"Critical field '{key}' remains empty after all extraction attempts.", "warning")

            
        return structured_knowledge

    def generate_prediction(self, input_data, context, scr_type, temperature_values, conversion_values):
        invalid_conditions = self.load_invalid_conditions('invalid_conditions.json')
        invalid_conditions_str = json.dumps(invalid_conditions, indent=2)
        
        
        max_conversion = max(conversion_values) if conversion_values else 100
        true_conversion_values = ", ".join(map(str, conversion_values)) if conversion_values else ""
        base_prompt = """
            You are a highly specialized expert in zeolite synthesis and catalysis, employing iterative reasoning to predict NOx conversion rates for {scr_type} reactions. Follow these instructions meticulously:

            <Domain Description>
            NOx Selective Catalytic Reduction (SCR) catalyst synthesis and NOx conversion in {scr_type} reactions. Your predictions directly impact real-world NOx conversion rates, so exercise utmost caution when utilizing data or knowledge.

            <Available Parameters and Metrics>
            1. Input parameters: {input_parameters}
            2. Prediction: Temperature (°C), NOx Conversion (%)
            3. Evaluation metrics: RMSE, R-squared, Frechet Distance, T90 temperature window

            <Context>
            {context}
            </Context>

            <Additional Background>
            {additional_background}
            </Additional Background>

            <Synthesis Constraints>
            {synthesis_constraints}
            </Synthesis Constraints>

            <Input Data>
            {input_data}
            </Input Data>

            <True Temperature Values>
            {temperature_values}
            </True Temperature Values>

            <True Conversion Values>
            {true_conversion_values}
            </True Conversion Values>

            <Iterative Reasoning Process>
            <proposer>
            Step 1: Analyze catalyst properties.
            Step 2: Evaluate the influence of each parameter.
            Step 3: Assess synthesis conditions and their effect on activity.
            Step 4: Predict NOx conversion through systematic reasoning and literature knowledge.
            </proposer>

            <critic>
            Step 1: Critically examine the predictions from Steps 1-4.
            Step 2: Identify potential inconsistencies, assumptions or missed factors.
            Step 3: Consider contrary evidence from literature.
            </critic>

            <summarizer>
            Step 1: Reconcile the proposer's predictions and critic's concerns.
            Step 2: Synthesize a final prediction with highest confidence.
            Step 3: Develop Mathematical Model:
            - NOx_conversion = a * (1 - exp(-k * (T - T0))) * (1 - b * exp(-c * (Tmax - T))) * f({input_parameters})
            - The function should incorporate L-H and E-R mechanisms
            - Enforce physical constraints: conversions within [0, {max_conversion}], monotonic low-temperature rise, and T50 < T90.
            </summarizer>
            </Iterative Reasoning Process>

            <Output Format>
            1. Prediction: For each temperature value, provide the corresponding NOx conversion:
            Temperature (°C): [value1], NOx Conversion (%): [predicted1]
            Temperature (°C): [value2], NOx Conversion (%): [predicted2]
            ...

            2. Low Temperature Window Analysis:
            - T10 (temperature where conversion reaches 10%): [value] °C
            - T50 (temperature where conversion reaches 50%): [value] °C
            - T90 (temperature where conversion reaches 90%): [value] °C

            3. Catalyst Performance Assessment:
            [Brief scientific assessment of catalyst performance based on input parameters]

            4. Metrics Summary (vs. provided true curve):
            - RMSE: [value]
            - R-squared: [value]
            - Frechet Distance: [value]
            </Output Format>
""".format(
            scr_type=scr_type,
            input_parameters=self.get_input_parameters(input_data),
            context=context or "No additional context provided.",
            additional_background="Assume standard testing conditions with GHSV of 40,000 h-1, 500 ppm NOx, and 3% oxygen.",
            synthesis_constraints=invalid_conditions_str,
            input_data=input_data,
            temperature_values=", ".join(map(str, temperature_values)),
            true_conversion_values=true_conversion_values,
            max_conversion=max_conversion
        )
        
        scr_domain = scr_type.lower().replace("-", "_")
        activated_knowledge = self.activate_knowledge(
            domain=scr_domain, 
            input_data=input_data,
            context=context
        )
        
        activated_insights = ""
        if activated_knowledge:
            try:
                activated_insights = "<Activated Knowledge>\n"
                
                if "performance_analysis" in activated_knowledge and activated_knowledge["performance_analysis"]:
                    activated_insights += "Performance Analysis:\n"
                    for insight in activated_knowledge["performance_analysis"]:
                        activated_insights += f"- {insight}\n"
                
                if "key_parameter_interactions" in activated_knowledge and activated_knowledge["key_parameter_interactions"]:
                    activated_insights += "\nParameter Interactions:\n"
                    for param, effect in activated_knowledge["key_parameter_interactions"].items():
                        activated_insights += f"- {param}: {effect}\n"
                
                if "reaction_mechanism" in activated_knowledge and activated_knowledge["reaction_mechanism"]:
                    activated_insights += f"\nReaction Mechanism:\n{activated_knowledge['reaction_mechanism']}\n"
                
                if "optimization_suggestions" in activated_knowledge and activated_knowledge["optimization_suggestions"]:
                    activated_insights += "\nOptimization Insights:\n"
                    for suggestion in activated_knowledge["optimization_suggestions"]:
                        activated_insights += f"- {suggestion}\n"
                
                activated_insights += "</Activated Knowledge>\n"
            except Exception as e:
                logger.error(f"Error processing activated knowledge: {str(e)}")
                activated_insights = ""
        
        enhanced_prompt = base_prompt.replace(
            "<Additional Background>", 
            f"<Additional Background>\n{activated_insights}"
        )

        try:
            response = self._adaptive_invoke(enhanced_prompt)
            return response
        except Exception as e:
            logger.error(f"Generate prediction failed: {str(e)}")
            return "Prediction generation failed due to an error."

    def load_invalid_conditions(self, file_path):
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {"methanol_scr": {}, "co_scr": {}}

    def optimize_prompt(self, prompt, task_description):
        optimization_prompt = f"""
        <Task Description>
        {task_description}
        </Task Description>

        <Current Prompt>
        {prompt}
        </Current Prompt>

        <Instructions>
        Your task is to improve the above prompt to make it more effective. Please analyze the prompt and suggest improvements that will:
        1. Make the instructions clearer and more precise
        2. Improve the structure and flow
        3. Add any missing elements that would help with the task
        4. Remove any redundant or confusing parts

        Provide the optimized prompt without any explanations or meta-comments.
        </Instructions>
"""

        try:
            response = self._adaptive_invoke(optimization_prompt)
            return response
        except Exception as e:
            logger.error(f"Prompt optimization failed: {str(e)}")
            return prompt


    def get_knowledge_activation_statistics(self) -> Dict[str, Any]:
        stats = self.knowledge_activation_stats.copy()
        
        if stats["total_activations"] > 0:
            stats["success_rate"] = stats["successful_activations"] / stats["total_activations"]
        else:
            stats["success_rate"] = 0.0
            
        return stats
        
    def visualize_knowledge_activation(self, save_path: str = None):
        if not self.activation_history:
            logger.warning("No knowledge activation history available for visualization")
            return
            
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            
            activation_data = []
            for record in self.activation_history:
                confidence_values = []
                for iteration in record["iterations"]:
                    structured_knowledge = iteration.get("structured_knowledge", {})
                    confidence_assessment = structured_knowledge.get("model_confidence_assessment", {})
                    confidence = confidence_assessment.get("overall_llm_confidence")
                    confidence_values.append(confidence)
                
                valid_confidences = [c for c in confidence_values if c is not None]
                if valid_confidences:
                    activation_data.append({
                        "domain": record["domain"],
                        "iterations": len(record["iterations"]),
                        "final_confidence": valid_confidences[-1],
                        "convergence_pattern": len(valid_confidences) > 1
                    })
            
            if not activation_data:
                logger.warning("No valid knowledge activation data available for visualization")
                return
                
            df = pd.DataFrame(activation_data)
            
            plt.figure(figsize=(12, 10))
            
            plt.subplot(2, 2, 1)
            domain_counts = df["domain"].value_counts()
            domain_counts.plot(kind="bar", color="skyblue")
            plt.title("Domain Activation Counts")
            plt.xlabel("Domain")
            plt.ylabel("Activation Counts")
            plt.xticks(rotation=45)
            
            plt.subplot(2, 2, 2)
            plt.hist(df["iterations"], bins=range(1, max(df["iterations"])+2), alpha=0.7, color="green")
            plt.title("Iteration Counts Distribution")
            plt.xlabel("Iteration Counts")
            plt.ylabel("Frequency")
            
            plt.subplot(2, 2, 3)
            plt.hist(df["final_confidence"], bins=10, range=(0, 1), alpha=0.7, color="orange")
            plt.title("Final Confidence Distribution")
            plt.xlabel("Confidence")
            plt.ylabel("Frequency")
            
            plt.subplot(2, 2, 4)
            if len(df) > 1:
                df.boxplot(column=["final_confidence"], by="domain", grid=False)
                plt.title("Domain and Confidence Relationship")
                plt.suptitle("")
                plt.xlabel("Domain")
                plt.ylabel("Confidence")
            else:
                plt.text(0.5, 0.5, "Data insufficient to create box plot", 
                     horizontalalignment='center', verticalalignment='center')
                plt.title("Domain and Confidence Relationship")
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Knowledge activation visualization saved to: {save_path}")
            else:
                plt.show()
                
            plt.close()
            
        except Exception as e:
            logger.error(f"Error visualizing knowledge activation statistics: {str(e)}")

if __name__ == "__main__":
    try:
        llm_integration = LLMIntegration(use_ollama=True)
        test_input = "Sample input data"
        test_context = "Sample context"
        prediction = llm_integration.generate_prediction(test_input, test_context, "Methanol-SCR", [100, 200, 300], [10, 20, 30])
        logger.info(f"Test prediction: {prediction}")
    except Exception as e:
        logger.error(f"Error in test run: {str(e)}")