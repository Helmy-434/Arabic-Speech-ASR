"""Canonical model/processor loader and checkpoint saver for Person 2."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    SpeechT5Tokenizer,
)


def load_model_and_processor(
    checkpoint: str,
    backend: str = "huggingface_speecht5",
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, Any, Any]:
    """Load model, processor, and tokenizer following Section 4.4 of PROJECT_CONTEXT.md.

    Args:
        checkpoint: HuggingFace repo ID (e.g. 'MBZUAI/artst_asr') or local checkpoint path.
        backend: 'huggingface_speecht5' (default) or 'huggingface_whisper' (fallback).
        device: Target torch device.

    Returns:
        Tuple of (model, processor, tokenizer).
    """
    if backend == "huggingface_speecht5":
        tokenizer = SpeechT5Tokenizer.from_pretrained(checkpoint)
        processor = SpeechT5Processor.from_pretrained(checkpoint, tokenizer=tokenizer)
        model = SpeechT5ForSpeechToText.from_pretrained(checkpoint).to(device)

        # Ensure special token IDs match ArTST checkpoint config
        if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id
        if model.config.decoder_start_token_id is None and tokenizer.eos_token_id is not None:
            model.config.decoder_start_token_id = tokenizer.eos_token_id

    elif backend == "huggingface_whisper":
        processor = AutoProcessor.from_pretrained(checkpoint)
        tokenizer = processor.tokenizer
        model = AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint).to(device)
    else:
        raise ValueError(
            f"Unsupported model.backend='{backend}'. "
            "Expected 'huggingface_speecht5' or 'huggingface_whisper'."
        )

    return model, processor, tokenizer


def save_checkpoint_bundle(
    out_dir: str | Path,
    model: torch.nn.Module,
    processor: Any,
    tokenizer: Any,
    run_info: dict[str, Any],
    trainer_state: dict[str, Any] | None = None,
) -> Path:
    """Save model, processor, tokenizer, and run_info.json per Section 4.4."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Unwrap DDP/DataParallel if ever used
    raw_model = model.module if hasattr(model, "module") else model

    raw_model.save_pretrained(out_path)
    processor.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)

    payload = {
        **run_info,
        "transformers_version": transformers.__version__,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_path / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    if trainer_state is not None:
        torch.save(trainer_state, out_path / "trainer_state.pt")

    return out_path