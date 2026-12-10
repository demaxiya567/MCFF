# MCFF Environment Configuration Guide

## Quick Start

1. **Set up a local open-source LLM** (Required):
   ```bash
   # Option A: vLLM (recommended for reproducing paper results)
   pip install vllm>=0.6.3
   vllm serve deepseek-ai/DeepSeek-V4-Pro \
       --tensor-parallel-size 4 \
       --max-model-len 32768 \
       --dtype bfloat16 \
       --port 8000
   export MCFF_LLM_BACKEND=vllm
   export VLLM_API_BASE=http://localhost:8000/v1

   # Option B: Ollama (lighter-weight, for quick validation)
   ollama pull deepseek-v4-pro
   export MCFF_LLM_BACKEND=ollama
   export OLLAMA_MODEL_NAME=deepseek-v4-pro
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e ./TabPFN   # the TabPFN package is vendored, not on PyPI
   ```

3. **Run validation test**:
   ```bash
   python run_smoke_tests.py
   ```

## Environment Variables

### Core Configuration (Required)
- `MCFF_LLM_BACKEND`: LLM serving backend — `vllm` (recommended) or `ollama`
- `VLLM_API_BASE`: vLLM server URL (default: `http://localhost:8000/v1`)
- `OLLAMA_MODEL_NAME`: Ollama model identifier (default: `deepseek-v4-pro`)

### LLM API Version Configuration (Required for Reproducibility)
To mitigate API version drift and ensure reproducibility, explicitly pin the following:
- `OLLAMA_MODEL_NAME`: Local model identifier (default: `deepseek-v4-pro`)
- `OPENAI_API_VERSION`: API version string (only if using vLLM OpenAI-compatible endpoint)

**Important**: Record the exact model weights snapshot (HuggingFace commit hash or Ollama digest) for audit purposes. Model weight updates may affect PCS outputs; always pin versions explicitly when reproducing experiments.

### Performance Optimization (Optional)
- `MCFF_ENV`: Set to `optimized` for Docker/production deployments
- `MCFF_EXECUTION_MODE`: Set to `production` for production use
- `OMP_NUM_THREADS`: Number of OpenMP threads (default: 4)
- `MKL_NUM_THREADS`: Number of MKL threads (default: 4)

### Legacy Cloud API (Not Recommended)
For environments without local GPU resources.
```bash
export MCFF_LLM_BACKEND=openai
export OPENAI_API_KEY="your-api-key-here"
export OPENAI_API_BASE="https://api.openai.com/v1"
export OPENAI_MODEL_NAME="gpt-4o"
```

## Deployment Modes

### Standard Environment
Default configuration for development and testing:
```bash
export MCFF_ENV=standard
export MCFF_EXECUTION_MODE=development
```

### Optimized Environment
For Docker containers and production deployments:
```bash
export MCFF_ENV=optimized
export MCFF_EXECUTION_MODE=production
```

## Performance Notes

- **Local LLM Performance**: The framework is designed and tested with locally-deployed open-source LLMs
- **Validation Protocols**: Enhanced validation is active in standard environments
- **Resource Optimization**: The framework adapts to your specific environment
- **Network Stability**: Connection warmup protocols ensure reliable operation

## Troubleshooting

### Common Issues
1. **Dependency conflicts**: Run `pip install -r requirements.txt --force-reinstall`
2. **LLM connectivity**: Verify your local vLLM/Ollama server is running
3. **Performance warnings**: These are informational and indicate optimization is active

### Environment-Specific
- **Docker**: Set `MCFF_ENV=optimized` for containerized deployments
- **Cloud**: Ensure stable network for validation protocols
- **Local**: Use `MCFF_EXECUTION_MODE=development` for debugging
