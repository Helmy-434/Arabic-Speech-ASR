"""Dataset and seq2seq data collator for Arabic ASR fine-tuning."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from common.audio import load_audio
from common.text import normalize_text

logger = logging.getLogger(__name__)

REQUIRED_MANIFEST_KEYS = {
    "id",
    "audio_path",
    "text",
    "duration",
    "dialect",
    "gender",
    "speaker_id",
    "split",
}


class ArabicASRDataset(Dataset):
    """PyTorch Dataset backed by a JSONL manifest conforming to Section 4.3."""

    def __init__(
        self,
        manifest_path: str | Path,
        repo_root: str | Path = ".",
        sample_rate: int = 16000,
        min_duration: float = 1.0,
        max_duration: float = 15.0,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.repo_root = Path(repo_root)
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.samples: list[dict[str, Any]] = []

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        skipped_duration = 0
        skipped_empty_text = 0

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)

                missing = REQUIRED_MANIFEST_KEYS - set(record.keys())
                if missing:
                    raise ValueError(
                        f"{self.manifest_path}:{line_num} missing required keys: {sorted(missing)}"
                    )

                dur = float(record["duration"])
                if dur < self.min_duration or dur > self.max_duration:
                    skipped_duration += 1
                    continue

                clean_text = normalize_text(record["text"])
                if not clean_text:
                    skipped_empty_text += 1
                    continue

                record["text"] = clean_text
                self.samples.append(record)

        if not self.samples:
            raise RuntimeError(f"No valid utterances loaded from {self.manifest_path}")

        if skipped_duration or skipped_empty_text:
            logger.info(
                "Loaded %d utterances from %s (skipped %d out-of-range duration, %d empty text)",
                len(self.samples),
                self.manifest_path,
                skipped_duration,
                skipped_empty_text,
            )

    @property
    def total_hours(self) -> float:
        """Total audio duration in hours across valid utterances."""
        return sum(float(s["duration"]) for s in self.samples) / 3600.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        audio_full_path = self.repo_root / item["audio_path"]
        waveform = load_audio(str(audio_full_path), target_sr=self.sample_rate)

        return {
            "id": item["id"],
            "waveform": waveform,
            "text": item["text"],
            "duration": float(item["duration"]),
        }


@dataclass
class Seq2SeqSpeechCollator:
    """Batches raw 16 kHz waveforms and target transcripts for SpeechT5ForSpeechToText."""

    processor: Any
    sample_rate: int = 16000

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        waveforms = [sample["waveform"] for sample in batch]
        texts = [sample["text"] for sample in batch]

        audio_features = self.processor(
            audio=waveforms,
            sampling_rate=self.sample_rate,
            padding=True,
            return_tensors="pt",
        )

        label_features = self.processor(
            text_target=texts,
            padding=True,
            return_tensors="pt",
        )

        labels = label_features["input_ids"]
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels = labels.masked_fill(labels == pad_id, -100)

        collated: dict[str, Any] = {
            "input_values": audio_features["input_values"],
            "labels": labels,
            "texts": texts,
            "ids": [sample["id"] for sample in batch],
        }
        if "attention_mask" in audio_features:
            collated["attention_mask"] = audio_features["attention_mask"]

        return collated