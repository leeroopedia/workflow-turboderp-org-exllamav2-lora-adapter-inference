"""
LoRA adapter loading for ExLlamaV2.

Loads LoRA (Low-Rank Adaptation) adapters from HuggingFace PEFT format
directories and maps their weight matrices to the base model's layers.
"""

import logging
from typing import List, Optional

from exllamav2 import ExLlamaV2, ExLlamaV2Lora

logger = logging.getLogger(__name__)


def load_lora_adapter(
    model: ExLlamaV2,
    lora_dir: str,
    lora_scaling: float = 1.0,
) -> ExLlamaV2Lora:
    """
    Load a LoRA adapter from a HuggingFace PEFT directory.

    The directory must contain:
    - adapter_config.json: Specifies rank (r), lora_alpha, target_modules
    - adapter_model.safetensors (or adapter_model.bin): LoRA weight matrices

    Args:
        model: Loaded ExLlamaV2 base model.
        lora_dir: Path to the LoRA adapter directory.
        lora_scaling: Strength multiplier for the adapter (1.0 = full effect).

    Returns:
        Loaded ExLlamaV2Lora instance with weights mapped to model layers.

    Raises:
        ValueError: If no adapter files found in lora_dir or adapter is
            incompatible with the base model.
    """
    logger.info("Loading LoRA adapter from: %s (scaling=%.2f)", lora_dir, lora_scaling)
    lora = ExLlamaV2Lora.from_directory(model, lora_dir, lora_scaling=lora_scaling)
    logger.info(
        "LoRA adapter loaded (rank=%d, alpha=%.1f, scaling=%.4f)",
        lora.lora_r,
        lora.lora_alpha,
        lora.lora_scaling,
    )
    return lora


def load_multiple_lora_adapters(
    model: ExLlamaV2,
    lora_dirs: List[str],
    lora_scaling: Optional[List[float]] = None,
) -> List[ExLlamaV2Lora]:
    """
    Load multiple LoRA adapters for multi-adapter batching.

    Args:
        model: Loaded ExLlamaV2 base model.
        lora_dirs: List of paths to LoRA adapter directories.
        lora_scaling: Optional list of scaling factors (one per adapter).
            Defaults to 1.0 for each.

    Returns:
        List of loaded ExLlamaV2Lora instances.
    """
    if lora_scaling is None:
        lora_scaling = [1.0] * len(lora_dirs)
    if len(lora_scaling) != len(lora_dirs):
        raise ValueError(
            f"lora_scaling length ({len(lora_scaling)}) must match "
            f"lora_dirs length ({len(lora_dirs)})"
        )

    adapters = []
    for i, (lora_dir, scaling) in enumerate(zip(lora_dirs, lora_scaling)):
        logger.info("Loading adapter %d/%d...", i + 1, len(lora_dirs))
        adapter = load_lora_adapter(model, lora_dir, lora_scaling=scaling)
        adapters.append(adapter)

    logger.info("All %d LoRA adapters loaded.", len(adapters))
    return adapters
