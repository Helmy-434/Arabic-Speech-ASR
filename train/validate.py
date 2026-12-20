"""Validation loop computing cross-entropy loss and WER via jiwer."""

from __future__ import annotations

import logging
from typing import Any

import jiwer
import torch
from torch.utils.data import DataLoader

from common.text import normalize_text

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    processor: Any,
    device: torch.device,
    use_fp16: bool = True,
    num_beams: int = 1,
    max_new_tokens: int = 256,
    log_examples: int = 3,
) -> tuple[float, float]:
    """Compute validation cross-entropy loss and Word Error Rate (WER).

    Returns:
        Tuple of (mean_val_loss, val_wer_decimal).
    """
    model.eval()
    raw_model = model.module if hasattr(model, "module") else model

    total_loss = 0.0
    total_batches = 0
    references: list[str] = []
    hypotheses: list[str] = []

    amp_enabled = use_fp16 and device.type == "cuda"

    for batch in val_loader:
        input_values = batch["input_values"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            forward_kwargs: dict[str, Any] = {
                "input_values": input_values,
                "labels": labels,
            }
            if attention_mask is not None:
                forward_kwargs["attention_mask"] = attention_mask

            outputs = raw_model(**forward_kwargs)
            total_loss += float(outputs.loss.item())
            total_batches += 1

            gen_kwargs: dict[str, Any] = {
                "input_values": input_values,
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
            }
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask

            generated_ids = raw_model.generate(**gen_kwargs)

        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)

        for ref_raw, hyp_raw in zip(batch["texts"], decoded):
            ref_norm = normalize_text(ref_raw)
            hyp_norm = normalize_text(hyp_raw)
            if ref_norm:  # guard against empty reference strings in jiwer 4.0
                references.append(ref_norm)
                hypotheses.append(hyp_norm)

    mean_val_loss = total_loss / max(total_batches, 1)
    val_wer = float(jiwer.wer(references, hypotheses)) if references else 1.0

    for idx in range(min(log_examples, len(references))):
        logger.info("  [Val Sample %d] REF: %s", idx + 1, references[idx])
        logger.info("  [Val Sample %d] HYP: %s", idx + 1, hypotheses[idx])

    model.train()
    return mean_val_loss, val_wer