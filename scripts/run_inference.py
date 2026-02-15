#!/usr/bin/env python3
"""
LoRA Adapter Inference - Main Entry Point

Generate text using an ExLlamaV2 model with a LoRA adapter applied.
Supports both config-file and command-line driven execution.

Usage:
    python scripts/run_inference.py --model-dir /path/to/model --lora-dir /path/to/lora --prompt "Hello"
    python scripts/run_inference.py --config config/default.yaml
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.model_loader import load_base_model
from src.lora.adapter import load_lora_adapter
from src.inference.generator import LoRAGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides other CLI args).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Path to the quantized base model directory (EXL2/GPTQ).",
    )
    parser.add_argument(
        "--lora-dir",
        type=str,
        default=None,
        help="Path to the LoRA adapter directory (HuggingFace PEFT format).",
    )
    parser.add_argument(
        "--lora-scaling",
        type=float,
        default=1.0,
        help="LoRA strength multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=32768,
        help="Maximum sequence length for KV cache (default: 32768).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Text prompt for generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=500,
        help="Maximum number of tokens to generate (default: 500).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        default=True,
        help="Use greedy decoding (default: True).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature when not using greedy (default: 0.8).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling when not using greedy (default: 50).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="Top-p (nucleus) sampling when not using greedy (default: 0.8).",
    )
    parser.add_argument(
        "--stop",
        type=str,
        nargs="*",
        default=None,
        help="Stop condition strings (e.g., --stop '###' '<|end|>').",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        default=False,
        help="Generate both with and without LoRA for comparison.",
    )
    parser.add_argument(
        "--no-bos",
        action="store_true",
        default=False,
        help="Do not prepend BOS token to the prompt.",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_prompt_from_config(config: dict) -> str:
    """Build a prompt string from the config's prompt section."""
    prompt_cfg = config.get("prompt", {})
    template = prompt_cfg.get("template", "{user}")
    system = prompt_cfg.get("system", "")
    user = prompt_cfg.get("user", "Hello, how are you?")
    return template.format(system=system, user=user)


def main() -> None:
    args = parse_args()

    # Load from config file if provided
    if args.config:
        logger.info("Loading configuration from: %s", args.config)
        config = load_config(args.config)

        model_dir = config.get("model", {}).get("model_dir", args.model_dir)
        max_seq_len = config.get("model", {}).get("max_seq_len", args.max_seq_len)
        lora_dir = config.get("lora", {}).get("lora_dir", args.lora_dir)
        lora_scaling = config.get("lora", {}).get("lora_scaling", args.lora_scaling)
        max_new_tokens = config.get("generation", {}).get("max_new_tokens", args.max_new_tokens)
        add_bos = config.get("generation", {}).get("add_bos", not args.no_bos)
        stop_conditions = config.get("generation", {}).get("stop_conditions", args.stop)
        greedy = config.get("sampling", {}).get("greedy", args.greedy)
        prompt = args.prompt or build_prompt_from_config(config)
    else:
        model_dir = args.model_dir
        max_seq_len = args.max_seq_len
        lora_dir = args.lora_dir
        lora_scaling = args.lora_scaling
        max_new_tokens = args.max_new_tokens
        add_bos = not args.no_bos
        stop_conditions = args.stop
        greedy = args.greedy
        prompt = args.prompt

    # Validate required arguments
    if not model_dir:
        logger.error("--model-dir is required (or set model.model_dir in config).")
        sys.exit(1)
    if not lora_dir:
        logger.error("--lora-dir is required (or set lora.lora_dir in config).")
        sys.exit(1)
    if not prompt:
        logger.error("--prompt is required (or set prompt section in config).")
        sys.exit(1)

    # Step 1: Load base model
    logger.info("Step 1/4: Loading base model...")
    model, cache, tokenizer = load_base_model(model_dir, max_seq_len=max_seq_len)

    # Step 2: Load LoRA adapter
    logger.info("Step 2/4: Loading LoRA adapter...")
    lora = load_lora_adapter(model, lora_dir, lora_scaling=lora_scaling)

    # Step 3: Configure generator
    logger.info("Step 3/4: Configuring generator...")
    gen = LoRAGenerator(model, cache, tokenizer)

    # Build sampling settings
    from exllamav2.generator import ExLlamaV2Sampler
    if greedy:
        gen_settings = ExLlamaV2Sampler.Settings.greedy()
    else:
        gen_settings = ExLlamaV2Sampler.Settings()
        gen_settings.temperature = args.temperature
        gen_settings.top_k = args.top_k
        gen_settings.top_p = args.top_p

    # Build stop conditions
    effective_stop = [tokenizer.eos_token_id]
    if stop_conditions:
        effective_stop.extend(stop_conditions)

    # Step 4: Generate
    logger.info("Step 4/4: Generating text...")

    if args.compare:
        results = gen.generate_comparison(
            prompt=prompt,
            loras=lora,
            max_new_tokens=max_new_tokens,
            gen_settings=gen_settings,
            stop_conditions=effective_stop,
            add_bos=add_bos,
        )
        print("\n" + "=" * 80)
        print("WITHOUT LoRA:")
        print("=" * 80)
        print(results["without_lora"])
        print("\n" + "=" * 80)
        print("WITH LoRA:")
        print("=" * 80)
        print(results["with_lora"])
    else:
        gen.set_loras(lora)
        output = gen.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            gen_settings=gen_settings,
            stop_conditions=effective_stop,
            add_bos=add_bos,
        )
        print("\n" + "=" * 80)
        print("OUTPUT:")
        print("=" * 80)
        print(output)

    print()
    logger.info("Generation completed successfully.")


if __name__ == "__main__":
    main()
