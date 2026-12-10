## Model Card: TabPFN-MCFF (Multi-modal Cognitive Fusion Framework)

### Overview
- **Purpose**: Few‑shot (n≤10) catalyst performance prediction and optimization for Methanol‑SCR and CO‑SCR, with cross‑domain validation on perovskite bandgap prediction.
- **Architecture**: LLM knowledge activation (PCS: Proposer‑Critic‑Summarizer) + TabPFN v2 (regression/classification) inference; fusion via CRA (Complementary Residual Analysis) and FSA (Feature Sensitivity Asymmetry); optimization via UGBO (Uncertainty‑Guided Bayesian Optimization).
- The LLM is used for knowledge activation and uncertainty calibration (no fine‑tuning); TabPFN is used for inference only.

### Data
- **Tasks/Sources**:
  - Methanol‑SCR & CO‑SCR: curated experiments/literature; 36 independent hold‑out samples for final evaluation.
  - Perovskite bandgap: Materials Project (see main text and Supplement S2.6).
- **Access**: Source data (including the split files) ship with the paper as the Source Data archive; the code is public in this repository. The Zenodo record (DOI: 10.5281/zenodo.17120513) is kept as the archive snapshot of the reviewed version.
- **Preprocessing**: Standardized temperature grids as defined in Supplement S2.1 (literature benchmarking library: 7-point grid, 150/233/317/400/483/567/650 °C; in-house validation: 50 °C step over 150–600 °C) for a unified evaluation domain; feature standardization and fold‑internal fitting; no cross‑fold leakage.

### Evaluation
- **Splits**: 10 independent random-split trials with strict formulation-level grouping (train n = 10, test ~90 formulations per trial; every temperature point of a given formulation is assigned exclusively to one side) and a 36-sample independent hold-out set; trial seeds = [42, 123, 456, 789, 1011, 1337, 1618, 1989, 2024, 2357] (split draws and TabPFN seeds aligned to these values).
- **Metrics**: R², MAE, Fréchet Distance, DTW, AUC difference; statistical tests (p‑values, effect sizes).
- **Baselines**: XGBoost, Random Forest, MAML, Prototypical Networks, ChemLIFT‑ICL (DeepSeek V4 Pro), GraphRAG‑LLM, etc. (see main text and Tab S23/S24).
- **Representative results**: At n=10 on the 100-catalyst literature benchmark, MCFF achieves pooled R² = 0.850 ± 0.034 (10 trials); on the 36-catalyst in-house hold-out, R² > 0.88 for methanol-SCR.

### Model and Inference
- **LLM path**: PCS produces `K_activated` (mechanistic hypotheses, descriptor weights, confidence scores) used to guide CRA/FSA/UGBO weights and uncertainty calibration.
- **TabPFN path**: TabPFN v2 regression/classification for fast inference on small tabular datasets.
- **Fusion**: CRA learns complementarity in the residual space; FSA (KernelSHAP‑based) quantifies models’ asymmetric sensitivities to chemical features and provides weighting signals.
- **Optimization**: UGBO (KGEI/UWUCB) combines calibrated uncertainty and knowledge potential to propose the next experiments.

### Environment
- **LLM backbones (as used for reported results)**: DeepSeek V4 Pro (primary), Tencent HY3 (secondary), MiniMax-Text-01 (tertiary), Llama 4 Scout (control) — all open-source, deployed locally via vLLM (configurations and decoding parameters in README and Supplement S1.3).
- **Software**: Python 3.9; dependencies as declared in `requirements.txt`. TabPFN v2 per the integrated `TabPFN/` directory; inference-only, no task-specific weight fine-tuning.
- **Reproducibility**: A containerized reference environment is provided (see README); source data for all figures and tables are provided as CSV files to enable independent verification.
- **Data snapshots**: SCR literature benchmarking library assembled 2024-08 through 2025-02; perovskite bandgap data retrieved from Materials Project (API v2024.5.1, snapshot 2024-03-15) via pymatgen 2024.5.1.
- **Random seeds**: Global seed=42 for NumPy/PyTorch; random-split trial seeds = [42, 123, 456, 789, 1011, 1337, 1618, 1989, 2024, 2357]; fold-internal fitting to prevent cross-fold leakage.

### Intended Use
- Few‑shot catalyst formulation screening, temperature–conversion curve prediction, knowledge‑guided experiment planning/optimization, with expert oversight.

### License
- Apache‑2.0.
