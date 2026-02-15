# ExLlamaV2 LoRA Adapter Inference

> Load LoRA adapters onto a quantized ExLlamaV2 model and generate text with adapted behavior.

## Overview

### What is this?

This workflow lets you apply LoRA (Low-Rank Adaptation) fine-tuned adapters to a quantized language model at inference time. Instead of running a fully fine-tuned model, you keep one base model and swap in lightweight adapter files that steer the model's behavior toward specific tasks, styles, or domains.

### Why use this?

Fine-tuning a full language model requires significant compute and produces a separate copy of all model weights. LoRA adapters solve this by storing only the small weight differences learned during fine-tuning (typically <1% of base model size). This workflow lets you:

- Serve multiple fine-tuned behaviors from a single base model
- Quickly compare base model output vs. adapted output
- Test LoRA adapters during development without modifying the base model
- Switch between adapters at runtime with no model reload

### When to use this?

Use this workflow when you have:

- A quantized base model (EXL2 or GPTQ format)
- One or more LoRA adapter directories (HuggingFace PEFT format)
- A need to generate text that reflects the adapter's fine-tuned behavior

**Example use cases:**

- Evaluating a newly trained LoRA adapter against the base model
- Running inference with a task-specific adapter (e.g., JSON output formatting, code generation, domain Q&A)
- Serving multiple adapter variants from one GPU-loaded base model
- A/B testing different fine-tuning strategies on the same base

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- A quantized model in EXL2 or GPTQ format
- A LoRA adapter directory containing `adapter_config.json` and `adapter_model.safetensors`

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-turboderp-org-exllamav2-lora-adapter-inference.git
cd workflow-turboderp-org-exllamav2-lora-adapter-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate text with a LoRA adapter
python scripts/run_inference.py \
    --model-dir /path/to/exl2-model \
    --lora-dir /path/to/lora-adapter \
    --prompt "Explain quantum computing in simple terms."

# Compare base model vs. LoRA output
python scripts/compare_lora.py \
    --model-dir /path/to/exl2-model \
    --lora-dir /path/to/lora-adapter \
    --prompt "Write a haiku about machine learning."
```

---

## Project Structure

```
workflow-turboderp-org-exllamav2-lora-adapter-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml           # Default configuration template
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_loader.py    # Base model loading (config, cache, autosplit)
│   ├── lora/
│   │   ├── __init__.py
│   │   └── adapter.py         # LoRA adapter loading from PEFT directories
│   └── inference/
│       ├── __init__.py
│       └── generator.py       # LoRA-aware text generation wrapper
└── scripts/
    ├── run_inference.py        # Main entry point for LoRA inference
    └── compare_lora.py         # Side-by-side base vs. LoRA comparison
```

**Why this structure?** This is an inference workflow, so the code is organized around the three main concerns: model loading (`models/`), adapter management (`lora/`), and text generation (`inference/`). Scripts provide clear entry points for different use cases.

---

## Configuration

You can drive the workflow either through CLI flags or a YAML config file.

### Using a Config File

```bash
python scripts/run_inference.py --config config/default.yaml --prompt "Your prompt here"
```

Edit `config/default.yaml` to set your model and adapter paths:

```yaml
model:
  model_dir: "/path/to/your/exl2-model"
  max_seq_len: 32768

lora:
  lora_dir: "/path/to/your/lora-adapter"
  lora_scaling: 1.0

generation:
  max_new_tokens: 500
  add_bos: true
  stop_conditions:
    - "###"

sampling:
  greedy: true
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model-dir` | Path to quantized base model directory | Required |
| `--lora-dir` | Path to LoRA adapter directory (PEFT format) | Required |
| `--lora-scaling` | Adapter strength multiplier (0.0-1.0+) | `1.0` |
| `--max-seq-len` | KV cache sequence length | `32768` |
| `--max-new-tokens` | Maximum tokens to generate | `500` |
| `--greedy` | Use greedy (deterministic) decoding | `True` |
| `--temperature` | Sampling temperature (when not greedy) | `0.8` |
| `--top-k` | Top-k sampling parameter | `50` |
| `--top-p` | Nucleus sampling parameter | `0.8` |
| `--stop` | Stop condition strings | `None` |
| `--compare` | Generate with and without LoRA | `False` |
| `--no-bos` | Skip BOS token prepend | `False` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow executes four steps:

**Step 1: Base Model Loading**
Load the quantized model with automatic GPU splitting, allocate the KV cache, and initialize the tokenizer.

**Step 2: LoRA Adapter Loading**
Read the adapter directory (must contain `adapter_config.json` and weight files), map LoRA A/B matrices to the base model's linear layers, and compute the scaling factor (`lora_alpha / r * lora_scaling`).

**Step 3: Generator Configuration**
Create the ExLlamaV2 Dynamic Generator and activate the LoRA adapter via `set_loras()`. All subsequent forward passes will inject the adapter weights.

**Step 4: Text Generation**
Generate text using the standard ExLlamaV2 generation API. The LoRA adapter modifies the model's behavior transparently.

### Comparison Mode

To see how the adapter changes model behavior:

```bash
python scripts/run_inference.py \
    --model-dir /path/to/model \
    --lora-dir /path/to/lora \
    --prompt "Your prompt" \
    --compare
```

This generates the same prompt twice: once with the base model and once with the adapter active.

### Adjusting LoRA Strength

The `--lora-scaling` flag controls how strongly the adapter influences the output:

```bash
# Full adapter effect
python scripts/run_inference.py --lora-scaling 1.0 ...

# Half-strength adapter
python scripts/run_inference.py --lora-scaling 0.5 ...
```

### Using as a Library

```python
from src.models import load_base_model
from src.lora import load_lora_adapter
from src.inference import LoRAGenerator

model, cache, tokenizer = load_base_model("/path/to/model")
lora = load_lora_adapter(model, "/path/to/lora")

gen = LoRAGenerator(model, cache, tokenizer)
gen.set_loras(lora)
output = gen.generate("Your prompt here", max_new_tokens=200)
```

### LoRA Adapter Format

The adapter directory must follow the HuggingFace PEFT format:

```
lora-adapter/
├── adapter_config.json         # Required: r, lora_alpha, target_modules
└── adapter_model.safetensors   # Required: LoRA A/B weight matrices
```

The `adapter_config.json` specifies the adapter architecture:

```json
{
  "r": 16,
  "lora_alpha": 32,
  "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
  "bias": "none",
  "task_type": "CAUSAL_LM"
}
```

---

## References

- [ExLlamaV2 Repository](https://github.com/turboderp/exllamav2) - High-performance inference engine for quantized LLMs
- [ExLlamaV2 Dynamic Generator Guide](https://github.com/turboderp/exllamav2/blob/master/doc/dynamic.md) - Dynamic generator documentation
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) - Original LoRA paper
- [PEFT Library](https://github.com/huggingface/peft) - HuggingFace Parameter-Efficient Fine-Tuning

---

## License

This project follows the same license as [ExLlamaV2](https://github.com/turboderp/exllamav2) (MIT License).
