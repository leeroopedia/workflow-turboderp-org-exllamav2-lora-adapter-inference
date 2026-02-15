"""
Base model loading for ExLlamaV2.

Handles configuration, cache allocation, model weight loading with
auto-split across GPUs, and tokenizer initialization.
"""

import logging
from typing import Tuple

from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache, ExLlamaV2Tokenizer

logger = logging.getLogger(__name__)


def load_base_model(
    model_dir: str,
    max_seq_len: int = 32768,
) -> Tuple[ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Tokenizer]:
    """
    Load a quantized base model with auto-split across available GPUs.

    Args:
        model_dir: Path to the EXL2/GPTQ model directory containing
            config.json and safetensors files.
        max_seq_len: Maximum sequence length for the KV cache.

    Returns:
        Tuple of (model, cache, tokenizer) ready for inference.

    Raises:
        FileNotFoundError: If model_dir does not exist or lacks required files.
        RuntimeError: If model loading fails (e.g., insufficient VRAM).
    """
    logger.info("Initializing model configuration from: %s", model_dir)
    config = ExLlamaV2Config(model_dir)
    config.arch_compat_overrides()

    logger.info("Creating model instance...")
    model = ExLlamaV2(config)

    logger.info("Allocating KV cache (max_seq_len=%d, lazy=True)...", max_seq_len)
    cache = ExLlamaV2Cache(model, max_seq_len=max_seq_len, lazy=True)

    logger.info("Loading model weights with auto-split...")
    model.load_autosplit(cache, progress=True)

    logger.info("Initializing tokenizer...")
    tokenizer = ExLlamaV2Tokenizer(config)

    logger.info("Base model loaded successfully.")
    return model, cache, tokenizer
