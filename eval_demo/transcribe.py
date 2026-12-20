
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.audio import load_audio
from common.text import normalize_text

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
MAX_CHUNK_SECONDS = 15.0
ENERGY_WINDOW_SECONDS = 0.2
SEARCH_TAIL_SECONDS = 1.5
# Duration-scaled text budget with a fixed safety ceiling. Model configuration
# limits (when exposed) further reduce this budget.
TOKENS_PER_SECOND = 25
TOKEN_BUDGET_MARGIN = 20
ABSOLUTE_MAX_NEW_TOKENS = 600
NO_REPEAT_NGRAM_SIZE = 0
STUB_TRANSCRIPT = "هذا نص تجريبي للتعرف على الكلام العربي"

_MODEL_CACHE: OrderedDict[tuple[str, str], tuple[Any, Any]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
MAX_CACHED_MODELS = 2
MIN_CHUNK_SECONDS = 0.25


def _load_config() -> dict[str, Any]:
    """Read and return the repository YAML configuration.

    Raises ``FileNotFoundError`` for a missing config and ``ValueError`` when
    its YAML root is not a mapping.
    """
    with CONFIG_PATH.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {CONFIG_PATH}")
    return config


def _resolve_checkpoint(checkpoint: str | None, config: dict[str, Any]) -> tuple[str, str | None]:
    """Resolve a configured/explicit checkpoint and preserve HF ID fallback.

    Returns ``(load_location, hf_id_if_interpreted)``. A nonexistent path is
    treated as a HuggingFace repo ID per the project contract.
    """
    selected = checkpoint or config.get("model", {}).get("checkpoint")
    if not isinstance(selected, str) or not selected:
        raise ValueError("checkpoint must be provided or configured as model.checkpoint")
    local = REPO_ROOT / selected
    if local.exists():
        return str(local.resolve()), None
    return selected, selected


def _get_model(checkpoint: str | None, config: dict[str, Any]) -> tuple[Any, Any, str]:
    """Load or retrieve the cached model and processor, plus its device.

    Imports torch and transformers lazily. Raises dependency/model errors with
    both the attempted local path and HuggingFace interpretation in the message.
    """
    import torch
    from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

    load_location, hf_id = _resolve_checkpoint(checkpoint, config)
    local_candidate = REPO_ROOT / (checkpoint or config["model"]["checkpoint"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (load_location, device)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(key)
            return cached[0], cached[1], device
        try:
            tokenizer = SpeechT5Tokenizer.from_pretrained(load_location)
            processor = SpeechT5Processor.from_pretrained(load_location, tokenizer=tokenizer)
            model = SpeechT5ForSpeechToText.from_pretrained(load_location).to(device)
            model.eval()
        except Exception as exc:
            interpretation = hf_id if hf_id is not None else "not applicable (local path exists)"
            raise RuntimeError(
                f"Could not load checkpoint; tried local path {local_candidate} and "
                f"HuggingFace ID interpretation {interpretation} (load location {load_location})"
            ) from exc
        _MODEL_CACHE[key] = (model, processor)
        generation_config = getattr(model, "generation_config", None)
        LOGGER.info(
            "Loaded SpeechT5 generation settings: length_penalty=%s, eos_token_id=%s, max_length=%s",
            getattr(generation_config, "length_penalty", None),
            getattr(generation_config, "eos_token_id", None),
            getattr(generation_config, "max_length", None),
        )
        while len(_MODEL_CACHE) > MAX_CACHED_MODELS:
            _MODEL_CACHE.popitem(last=False)
            if device == "cuda":
                torch.cuda.empty_cache()
        return model, processor, device


def clear_cache() -> None:
    """Drop cached models and release unused CUDA memory when possible.

    Call this after replacing checkpoint files at an existing path.
    """
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
        torch_module = sys.modules.get("torch")
        if torch_module is not None and torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()


def _split_audio(waveform: np.ndarray, sr: int, max_seconds: float = MAX_CHUNK_SECONDS) -> list[np.ndarray]:
    """Split audio into contiguous windows, preferring low-energy tail cuts.

    Windows cover every input sample exactly once and do not exceed the limit.
    Raises ``ValueError`` for invalid sample rates or window lengths.
    """
    if sr <= 0 or max_seconds <= 0:
        raise ValueError("sr and max_seconds must be positive")
    max_samples = max(1, int(max_seconds * sr))
    if len(waveform) <= max_samples:
        return [waveform]
    search_start_offset = max(0, max_samples - int(SEARCH_TAIL_SECONDS * sr))
    energy_samples = max(1, int(ENERGY_WINDOW_SECONDS * sr))
    search_step = max(1, sr // 100)  # 10 ms resolution for the lowest-energy stretch.
    chunks: list[np.ndarray] = []
    start = 0
    while len(waveform) - start > max_samples:
        remaining = len(waveform) - start
        hard_end = start + max_samples
        if remaining <= max_samples + int(MIN_CHUNK_SECONDS * sr):
            hard_end = min(hard_end, len(waveform) - int(MIN_CHUNK_SECONDS * sr))
        search_start = start + search_start_offset
        # Evaluate complete 0.2 s stretches ending no later than hard_end.
        candidates = range(search_start + energy_samples, hard_end + 1, search_step)
        best_end = hard_end
        best_energy = float("inf")
        for end in candidates:
            section = waveform[end - energy_samples:end]
            energy = float(np.mean(np.square(section, dtype=np.float64)))
            if energy < best_energy:
                best_energy, best_end = energy, end - energy_samples // 2
        chunks.append(waveform[start:best_end])
        start = best_end
    chunks.append(waveform[start:])
    return chunks


def _max_new_tokens(duration_s: float, model: Any) -> int:
    """Calculate a duration-scaled token budget, capped by exposed model limits."""
    budget = min(ABSOLUTE_MAX_NEW_TOKENS, math.ceil(duration_s * TOKENS_PER_SECOND) + TOKEN_BUDGET_MARGIN)
    model_config = getattr(model, "config", None)
    limits: list[int] = []
    for name in ("max_text_positions",):
        value = getattr(model_config, name, None)
        if isinstance(value, int) and value > 0:
            limits.append(value)
    if limits:
        # Reserve decoder start token when the model limit describes total length.
        budget = min(budget, max(1, min(limits) - 1))
    return max(1, budget)


def _confidence(output: Any, num_beams: int, model: Any) -> float | None:
    """Compute confidence from generated token log probabilities when available.

    Returns a clipped float or ``None`` on unsupported output or calculation failure.
    """
    try:
        import torch

        sequences = output.sequences
        if num_beams > 1:
            values = getattr(output, "sequences_scores", None)
            if values is None or values.numel() == 0:
                return None
            eos_id = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
            eos_ids = set(eos_id) if isinstance(eos_id, (list, tuple)) else ({eos_id} if eos_id is not None else set())
            generated_ids = sequences[0, 1:]
            count = len(generated_ids)
            for index, token_id in enumerate(generated_ids):
                if int(token_id) in eos_ids:
                    count = index + 1
                    break
            length_penalty = float(getattr(getattr(model, "generation_config", None), "length_penalty", 1.0))
            # HF beam sequence score is sum(log p) / length**length_penalty.
            # Undo that normalization and divide by length for mean token log p.
            mean_log_probability = values[0].float() * (max(1, count) ** (length_penalty - 1.0))
            score = float(torch.exp(mean_log_probability).item())
        else:
            scores = getattr(output, "scores", None)
            if not scores:
                return None
            try:
                transition = model.compute_transition_scores(
                    sequences, scores, normalize_logits=True
                )
                token_scores = transition[0]
            except Exception:
                token_ids = sequences[0, -len(scores):]
                token_scores = torch.stack([
                    torch.log_softmax(step[0].float(), dim=-1)[token_ids[i]]
                    for i, step in enumerate(scores)
                ])
            token_scores = token_scores[token_scores.isfinite()]
            if token_scores.numel() == 0:
                return None
            score = float(torch.exp(token_scores.float().mean()).item())
        if not math.isfinite(score):
            return None
        return min(1.0, max(0.0, score))
    except Exception as exc:
        LOGGER.warning("Could not compute transcription confidence: %s", exc)
        return None


def _generate(waveform: np.ndarray, sr: int, model: Any, processor: Any,
              device: str, config: dict[str, Any]) -> tuple[str, float | None, int]:
    """Generate normalized text for one window and return confidence and token count.

    Raises model/processor errors; confidence failures are logged and return None.
    """
    import torch

    features = processor(audio=waveform, sampling_rate=sr, return_tensors="pt")
    input_values = features["input_values"].to(device)
    decode = config.get("decode", {})
    mode = decode.get("mode", "greedy")
    if mode not in {"greedy", "beam"}:
        raise ValueError(f"Unsupported decode.mode: {mode!r}")
    num_beams = 1 if mode == "greedy" else int(decode.get("num_beams", 4))
    if num_beams < 1:
        raise ValueError("decode.num_beams must be >= 1")
    generation: dict[str, Any] = {
        "num_beams": num_beams,
        "max_new_tokens": _max_new_tokens(len(waveform) / sr, model),
        "return_dict_in_generate": True,
        "output_scores": num_beams == 1,
    }
    if NO_REPEAT_NGRAM_SIZE > 0:
        generation["no_repeat_ngram_size"] = NO_REPEAT_NGRAM_SIZE
    with torch.inference_mode():
        output = model.generate(input_values=input_values, **generation)
    decoded = processor.batch_decode(output.sequences, skip_special_tokens=True)[0]
    text = normalize_text(decoded)
    confidence = _confidence(output, num_beams, model)
    token_count = max(1, int(output.sequences.shape[-1]) - 1)
    return text, confidence, token_count


def transcribe(audio_path: str, checkpoint: str | None = None) -> dict:
    """Transcribe one audio file and return normalized text and confidence.

    Raises ``FileNotFoundError`` for missing files, ``ValueError`` for empty
    audio, and configuration/dependency/model errors in real inference mode.
    Stub mode still validates and loads the audio file.
    """
    waveform = load_audio(audio_path)
    if os.environ.get("ARABIC_ASR_STUB") == "1":
        return {"text": normalize_text(STUB_TRANSCRIPT), "confidence": None}
    config = _load_config()
    model, processor, device = _get_model(checkpoint, config)
    chunks = _split_audio(waveform, 16000)
    if len(chunks) > 1:
        LOGGER.warning("Audio longer than 15 s was chunked into %d windows", len(chunks))
    results = [_generate(chunk, 16000, model, processor, device, config) for chunk in chunks]
    text = normalize_text(" ".join(item[0] for item in results))
    total_tokens = sum(item[2] for item in results)
    if all(item[1] is not None for item in results):
        combined_log_probability = sum(
            math.log(max(float(item[1]), 1e-300)) * item[2] for item in results
        ) / total_tokens
        confidence = min(1.0, max(0.0, math.exp(combined_log_probability)))
    else:
        confidence = None
    return {"text": text, "confidence": confidence}


def transcribe_many(audio_paths: list[str], checkpoint: str | None = None,
                    batch_size: int = 8) -> list[dict]:
    """Transcribe paths in order with single-file parity.

    ``batch_size`` is validated for API compatibility; files are processed
    individually to guarantee identical text regardless of padding behavior.
    Raises the same audio/model errors as ``transcribe``.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [transcribe(path, checkpoint=checkpoint) for path in audio_paths]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_path")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    print(json.dumps(transcribe(args.audio_path, args.checkpoint), ensure_ascii=False))
