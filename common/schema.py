from __future__ import annotations

import math
from pathlib import PurePosixPath, PureWindowsPath
from typing import TypedDict

# Placeholder value when dialect, gender, or speaker_id is unknown.
UNK = "unk"

# ---------------------------------------------------------------------------
# Manifest JSONL keys 
# ---------------------------------------------------------------------------
MANIFEST_ID = "id"
MANIFEST_AUDIO_PATH = "audio_path"
MANIFEST_TEXT = "text"
MANIFEST_DURATION = "duration"
MANIFEST_DIALECT = "dialect"
MANIFEST_GENDER = "gender"
MANIFEST_SPEAKER_ID = "speaker_id"
MANIFEST_SPLIT = "split"

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    MANIFEST_ID,
    MANIFEST_AUDIO_PATH,
    MANIFEST_TEXT,
    MANIFEST_DURATION,
    MANIFEST_DIALECT,
    MANIFEST_GENDER,
    MANIFEST_SPEAKER_ID,
    MANIFEST_SPLIT,
)

ALLOWED_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})


# ---------------------------------------------------------------------------
# predictions.jsonl keys (Section 4.6)
# ---------------------------------------------------------------------------
PRED_ID = "id"
PRED_REFERENCE = "reference"
PRED_HYPOTHESIS = "hypothesis"
PRED_DIALECT = "dialect"
PRED_GENDER = "gender"
PRED_DURATION = "duration"

# ---------------------------------------------------------------------------
# metrics.json keys (Section 4.6)
# ---------------------------------------------------------------------------
METRIC_CHECKPOINT = "checkpoint"
METRIC_NUM_SAMPLES = "num_samples"
METRIC_WER = "wer"
METRIC_CER = "cer"
METRIC_WER_RELAXED = "wer_relaxed"
METRIC_CER_RELAXED = "cer_relaxed"
METRIC_ERRORS = "errors"
METRIC_BY_DIALECT = "by_dialect"
METRIC_BY_GENDER = "by_gender"
METRIC_BY_DURATION = "by_duration"

ERROR_SUBSTITUTIONS = "substitutions"
ERROR_DELETIONS = "deletions"
ERROR_INSERTIONS = "insertions"
ERROR_HITS = "hits"

GROUP_COUNT = "n"
GROUP_WER = "wer"
GROUP_CER = "cer"


# ---------------------------------------------------------------------------
# TypedDict definitions
# ---------------------------------------------------------------------------
class ManifestRow(TypedDict):
    """Single utterance row in manifests/*.jsonl."""

    id: str
    audio_path: str
    text: str
    duration: float
    dialect: str
    gender: str
    speaker_id: str
    split: str


class Prediction(TypedDict):
    """Single utterance row in results/<run_name>/predictions.jsonl."""

    id: str
    reference: str
    hypothesis: str
    dialect: str
    gender: str
    duration: float


class ErrorCounts(TypedDict):
    """Word/alignment error counts in metrics.json."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int


class GroupMetrics(TypedDict):
    """Per-dialect or per-gender metrics entry in metrics.json."""

    n: int
    wer: float
    cer: float


class DurationGroupMetrics(TypedDict):
    """Per-duration bucket metrics entry in metrics.json.

    Note: Section 4.6 example omits `cer` from `by_duration` entries.
    """

    n: int
    wer: float


class Metrics(TypedDict):
    """Top-level structure of results/<run_name>/metrics.json."""

    checkpoint: str
    num_samples: int
    wer: float
    cer: float
    wer_relaxed: float | None
    cer_relaxed: float | None
    errors: ErrorCounts
    by_dialect: dict[str, GroupMetrics]
    by_gender: dict[str, GroupMetrics]
    by_duration: dict[str, DurationGroupMetrics]


def validate_manifest_row(row: dict) -> list[str]:
    """Validate a single manifest JSONL row against the Section 4.3 contract.

    Checks:
    - All required keys are present.
    - ``id`` is a non-empty string.
    - ``duration`` is a finite positive number (bools rejected).
    - ``audio_path`` is a non-empty relative path using forward slashes only.
    - ``split`` is in ``ALLOWED_SPLITS``.
    - ``text`` is a non-empty string (whitespace-only rejected).
    - ``dialect``, ``gender``, and ``speaker_id`` are non-empty strings
      (``"unk"`` is valid).

    Args:
        row: Dictionary parsed from one line of a manifest JSONL file.

    Returns:
        A list of human-readable problem descriptions. An empty list means
        the row is valid.
    """
    problems: list[str] = []

    if not isinstance(row, dict):
        return [f"row must be a dict, got {type(row).__name__}"]

    for key in REQUIRED_MANIFEST_KEYS:
        if key not in row:
            problems.append(f"missing required key: '{key}'")

    if MANIFEST_ID in row:
        row_id = row[MANIFEST_ID]
        if not isinstance(row_id, str) or not row_id.strip():
            problems.append("'id' must be a non-empty string")

    if MANIFEST_DURATION in row:
        duration = row[MANIFEST_DURATION]
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0
        ):
            problems.append(
                f"'duration' must be a finite positive number, got {duration!r}"
            )

    if MANIFEST_AUDIO_PATH in row:
        audio_path = row[MANIFEST_AUDIO_PATH]
        if not isinstance(audio_path, str) or not audio_path.strip():
            problems.append("'audio_path' must be a non-empty string")
        else:
            if "\\" in audio_path:
                problems.append(
                    f"'audio_path' must use forward slashes ('/'), got {audio_path!r}"
                )
            if (
                PurePosixPath(audio_path).is_absolute()
                or PureWindowsPath(audio_path).is_absolute()
            ):
                problems.append(
                    f"'audio_path' must be relative, not absolute: {audio_path!r}"
                )

    if MANIFEST_SPLIT in row:
        split = row[MANIFEST_SPLIT]
        if not isinstance(split, str) or split not in ALLOWED_SPLITS:
            allowed = ", ".join(sorted(ALLOWED_SPLITS))
            problems.append(
                f"'split' must be one of {{{allowed}}}, got {split!r}"
            )

    if MANIFEST_TEXT in row:
        text = row[MANIFEST_TEXT]
        if not isinstance(text, str) or not text.strip():
            problems.append("'text' must be a non-empty string")

    for field in (MANIFEST_DIALECT, MANIFEST_GENDER, MANIFEST_SPEAKER_ID):
        if field in row:
            val = row[field]
            if not isinstance(val, str) or not val.strip():
                problems.append(
                    f"'{field}' must be a non-empty string ('{UNK}' is valid)"
                )

    return problems
