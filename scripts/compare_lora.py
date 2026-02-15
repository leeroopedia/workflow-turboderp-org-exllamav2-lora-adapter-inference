#!/usr/bin/env python3
"""
LoRA Comparison Script

Generate text with and without a LoRA adapter to see the adapter's effect
on model output. Useful for evaluating LoRA adapters during development.

Usage:
    python scripts/compare_lora.py \\
        --model-dir /path/to/model \\
        --lora-dir /path/to/lora \\
        --prompt "Your prompt here"
    python scripts/compare_lora.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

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
        "--model-dir",
        type=str,
        required=True,
        help="Path to the quantized base model directory.",
    )
    parser.add_argument(
        "--lora-dir",
        type=str,
        required=True,
        help="Path to the LoRA adapter directory.",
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
        required=True,
        help="Text prompt for generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=500,
        help="Maximum number of tokens to generate (default: 500).",
    )
    parser.add_argument(
        "--stop",
        type=str,
        nargs="*",
        default=None,
        help="Stop condition strings.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load model
    logger.info("Loading base model...")
    model, cache, tokenizer = load_base_model(args.model_dir, max_seq_len=args.max_seq_len)

    # Load LoRA
    logger.info("Loading LoRA adapter...")
    lora = load_lora_adapter(model, args.lora_dir, lora_scaling=args.lora_scaling)

    # Create generator
    gen = LoRAGenerator(model, cache, tokenizer)

    # Build stop conditions
    stop_conditions = [tokenizer.eos_token_id]
    if args.stop:
        stop_conditions.extend(args.stop)

    # Run comparison
    results = gen.generate_comparison(
        prompt=args.prompt,
        loras=lora,
        max_new_tokens=args.max_new_tokens,
        stop_conditions=stop_conditions,
    )

    # Print results
    print()
    print("=" * 80)
    print("PROMPT:")
    print("=" * 80)
    print(args.prompt)

    print()
    print("-" * 80)
    print("WITHOUT LoRA (base model):")
    print("-" * 80)
    print(results["without_lora"])

    print()
    print("-" * 80)
    print("WITH LoRA:")
    print("-" * 80)
    print(results["with_lora"])

    print()
    logger.info("Comparison completed.")


if __name__ == "__main__":
    main()
