"""
LoRA-aware text generator for ExLlamaV2.

Wraps the ExLlamaV2DynamicGenerator with LoRA adapter management,
providing methods to generate text with or without adapters active.
"""

import logging
from typing import List, Optional, Union

from exllamav2 import ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Tokenizer, ExLlamaV2Lora
from exllamav2.generator import ExLlamaV2Sampler, ExLlamaV2DynamicGenerator

logger = logging.getLogger(__name__)


class LoRAGenerator:
    """
    Text generator with LoRA adapter support.

    Wraps ExLlamaV2DynamicGenerator and manages LoRA adapter activation,
    making it easy to toggle adapters on/off between generations.

    Args:
        model: Loaded ExLlamaV2 base model.
        cache: Allocated ExLlamaV2Cache.
        tokenizer: Initialized ExLlamaV2Tokenizer.
    """

    def __init__(
        self,
        model: ExLlamaV2,
        cache: ExLlamaV2Cache,
        tokenizer: ExLlamaV2Tokenizer,
    ):
        self.model = model
        self.cache = cache
        self.tokenizer = tokenizer
        self.generator = ExLlamaV2DynamicGenerator(
            model=model,
            cache=cache,
            tokenizer=tokenizer,
        )
        self._active_loras: List[ExLlamaV2Lora] = []
        logger.info("LoRA generator initialized.")

    def set_loras(self, loras: Optional[Union[ExLlamaV2Lora, List[ExLlamaV2Lora]]]) -> None:
        """
        Activate LoRA adapter(s) for subsequent generations.

        Args:
            loras: A single LoRA adapter, a list of adapters, or None to
                disable all adapters.
        """
        if loras is None:
            logger.info("Disabling all LoRA adapters.")
            self.generator.set_loras(None)
            self._active_loras = []
        elif isinstance(loras, list):
            logger.info("Activating %d LoRA adapter(s).", len(loras))
            self.generator.set_loras(loras)
            self._active_loras = loras
        else:
            logger.info("Activating single LoRA adapter.")
            self.generator.set_loras(loras)
            self._active_loras = [loras]

    def generate(
        self,
        prompt: Union[str, List[str]],
        max_new_tokens: int = 500,
        gen_settings: Optional[ExLlamaV2Sampler.Settings] = None,
        stop_conditions: Optional[List[Union[int, str]]] = None,
        add_bos: bool = True,
        seed: Optional[int] = None,
        encode_special_tokens: bool = False,
        decode_special_tokens: bool = False,
        token_healing: bool = False,
    ) -> Union[str, List[str]]:
        """
        Generate text using the current model (with or without LoRA).

        Args:
            prompt: Input text prompt or list of prompts for batch generation.
            max_new_tokens: Maximum number of tokens to generate.
            gen_settings: Sampling settings. Defaults to greedy decoding.
            stop_conditions: List of stop strings/token IDs.
            add_bos: Whether to prepend the BOS token.
            seed: Random seed for sampling reproducibility.
            encode_special_tokens: Encode special tokens in the prompt.
            decode_special_tokens: Decode special tokens in the output.
            token_healing: Regenerate last prompt token with prefix constraint.

        Returns:
            Generated text string, or list of strings for batch input.
        """
        if gen_settings is None:
            gen_settings = ExLlamaV2Sampler.Settings.greedy()

        if stop_conditions is None:
            stop_conditions = [self.tokenizer.eos_token_id]

        lora_status = f"with {len(self._active_loras)} LoRA(s)" if self._active_loras else "without LoRA"
        logger.info("Generating %s (max_new_tokens=%d)...", lora_status, max_new_tokens)

        output = self.generator.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            gen_settings=gen_settings,
            stop_conditions=stop_conditions,
            add_bos=add_bos,
            seed=seed,
            encode_special_tokens=encode_special_tokens,
            decode_special_tokens=decode_special_tokens,
            token_healing=token_healing,
        )

        return output

    def generate_comparison(
        self,
        prompt: str,
        loras: Union[ExLlamaV2Lora, List[ExLlamaV2Lora]],
        max_new_tokens: int = 500,
        gen_settings: Optional[ExLlamaV2Sampler.Settings] = None,
        stop_conditions: Optional[List[Union[int, str]]] = None,
        add_bos: bool = True,
    ) -> dict:
        """
        Generate text both with and without LoRA for side-by-side comparison.

        Args:
            prompt: Input text prompt.
            loras: LoRA adapter(s) to compare against the base model.
            max_new_tokens: Maximum number of tokens to generate.
            gen_settings: Sampling settings. Defaults to greedy decoding.
            stop_conditions: List of stop strings/token IDs.
            add_bos: Whether to prepend the BOS token.

        Returns:
            Dictionary with keys 'without_lora' and 'with_lora' containing
            the respective generated texts.
        """
        logger.info("Running comparison: base model vs. LoRA adapter...")

        # Generate without LoRA
        self.set_loras(None)
        output_base = self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            gen_settings=gen_settings,
            stop_conditions=stop_conditions,
            add_bos=add_bos,
        )

        # Generate with LoRA
        self.set_loras(loras)
        output_lora = self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            gen_settings=gen_settings,
            stop_conditions=stop_conditions,
            add_bos=add_bos,
        )

        return {
            "without_lora": output_base,
            "with_lora": output_lora,
        }
