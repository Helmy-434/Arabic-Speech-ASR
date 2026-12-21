"""Evaluate an Arabic ASR checkpoint against a validated JSONL manifest."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, TextIO

# Direct-file invocation puts eval_demo on sys.path; add the repository root
# first so common and eval_demo imports work in both supported entry forms.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from common.schema import (
    ERROR_DELETIONS, ERROR_HITS, ERROR_INSERTIONS, ERROR_SUBSTITUTIONS,
    GROUP_CER, GROUP_COUNT, GROUP_WER, MANIFEST_AUDIO_PATH, MANIFEST_DIALECT,
    MANIFEST_DURATION, MANIFEST_GENDER, MANIFEST_ID, MANIFEST_TEXT,
    METRIC_BY_DIALECT, METRIC_BY_DURATION, METRIC_BY_GENDER, METRIC_CER,
    METRIC_CER_RELAXED, METRIC_CHECKPOINT, METRIC_ERRORS, METRIC_NUM_SAMPLES,
    METRIC_WER, METRIC_WER_RELAXED, PRED_DIALECT, PRED_DURATION, PRED_GENDER,
    PRED_HYPOTHESIS, PRED_ID, PRED_REFERENCE, validate_manifest_row,
)
from common.text import normalize_text, normalize_text_relaxed
from eval_demo.transcribe import transcribe_many

LOGGER = logging.getLogger(__name__)
DURATION_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("1-4s", 1.0, 4.0), ("4-7s", 4.0, 7.0), ("7-15s", 7.0, 15.0),
)


def load_manifest(path: Path) -> tuple[list[dict], list[str]]:
    """Return valid manifest rows and problem messages; raises OSError on read failure."""
    rows: list[dict] = []
    problems: list[str] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue
            row_problems = validate_manifest_row(row)
            if row_problems:
                row_id = row.get(MANIFEST_ID, "<missing>") if isinstance(row, dict) else "<invalid>"
                problems.append(f"line {line_number}, id={row_id!r}: " + "; ".join(row_problems))
            else:
                rows.append(row)
    return rows, problems


def _counts(references: list[str], hypotheses: list[str]) -> tuple[float, float, dict[str, int]]:
    """Return corpus WER, CER, and word counts; raises ValueError for mismatched lists."""
    if len(references) != len(hypotheses):
        raise ValueError("reference and hypothesis counts differ")
    empty_counts = {ERROR_SUBSTITUTIONS: 0, ERROR_DELETIONS: 0, ERROR_INSERTIONS: 0, ERROR_HITS: 0}
    if not references:
        return 0.0, 0.0, empty_counts
    try:
        from jiwer import process_characters, process_words
    except ImportError as exc:
        raise RuntimeError("Evaluation metrics require jiwer==4.0.0") from exc
    words = process_words(references, hypotheses)
    chars = process_characters(references, hypotheses)
    return float(words.wer), float(chars.cer), {
        ERROR_SUBSTITUTIONS: int(words.substitutions),
        ERROR_DELETIONS: int(words.deletions),
        ERROR_INSERTIONS: int(words.insertions),
        ERROR_HITS: int(words.hits),
    }


def compute_metrics(rows: list[dict], checkpoint: str) -> dict:
    """Compute schema-shaped corpus and subgroup metrics; rejects empty references."""
    refs = [normalize_text(row["reference"]) for row in rows]
    hyps = [normalize_text(row["hypothesis"]) for row in rows]
    if any(not ref for ref in refs):
        raise ValueError("compute_metrics requires non-empty normalized references")
    wer, cer, errors = _counts(refs, hyps)
    relaxed_wer, relaxed_cer, _ = _counts(
        [normalize_text_relaxed(value) for value in refs],
        [normalize_text_relaxed(value) for value in hyps],
    )

    def grouped(field: str) -> dict[str, dict[str, int | float]]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            groups[str(row[field])].append(row)
        result: dict[str, dict[str, int | float]] = {}
        for label, group in groups.items():
            group_wer, group_cer, _ = _counts(
                [normalize_text(item["reference"]) for item in group],
                [normalize_text(item["hypothesis"]) for item in group],
            )
            result[label] = {GROUP_COUNT: len(group), GROUP_WER: group_wer, GROUP_CER: group_cer}
        return result

    duration_groups: dict[str, list[dict]] = {name: [] for name, _, _ in DURATION_BUCKETS}
    warned = False
    for row in rows:
        duration = float(row["duration"])
        if duration < 1:
            bucket = DURATION_BUCKETS[0][0]
        elif duration > 15:
            bucket = DURATION_BUCKETS[-1][0]
        else:
            bucket = next(name for name, low, high in DURATION_BUCKETS if low <= duration < high or (name == "7-15s" and duration == high))
        if duration < 1 or duration > 15:
            if not warned:
                LOGGER.warning("Duration outside [1, 15] seconds found; bucketing into nearest edge bucket")
                warned = True
            # TODO(spec): nearest duration bucket is undefined; clamp to edge bucket.
        duration_groups[bucket].append(row)
    by_duration: dict[str, dict[str, int | float]] = {}
    for name, group in duration_groups.items():
        bucket_wer = _counts(
            [normalize_text(item["reference"]) for item in group],
            [normalize_text(item["hypothesis"]) for item in group],
        )[0]
        by_duration[name] = {GROUP_COUNT: len(group), GROUP_WER: bucket_wer}

    return {
        METRIC_CHECKPOINT: checkpoint,
        METRIC_NUM_SAMPLES: len(rows),
        METRIC_WER: wer,
        METRIC_CER: cer,
        METRIC_WER_RELAXED: relaxed_wer,
        METRIC_CER_RELAXED: relaxed_cer,
        METRIC_ERRORS: errors,
        METRIC_BY_DIALECT: grouped("dialect"),
        METRIC_BY_GENDER: grouped("gender"),
        METRIC_BY_DURATION: by_duration,
    }


def _stage_file(path: Path, writer: Callable[[TextIO], Any]) -> str:
    """Write a sibling temporary file and return its path; raises OSError."""
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            writer(stream)
        return temporary
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _rounded_for_json(value: Any) -> Any:
    """Round metric floats at serialization time while preserving nested structure."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: _rounded_for_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded_for_json(item) for item in value]
    return value


def main(argv: list[str] | None = None) -> int:
    """Evaluate a manifest and write outputs; returns nonzero on setup/failure threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if os.environ.get("ARABIC_ASR_STUB") == "1":
        LOGGER.error("Refusing evaluation while ARABIC_ASR_STUB=1; stub metrics are not meaningful")
        return 2
    if args.batch_size <= 0 or (args.limit is not None and args.limit < 0):
        LOGGER.error("--batch-size must be positive and --limit must be nonnegative")
        return 2
    checkpoint = args.checkpoint
    if checkpoint is None:
        try:
            with (REPO_ROOT / "config.yaml").open("r", encoding="utf-8") as stream:
                checkpoint = yaml.safe_load(stream)["model"]["checkpoint"]
        except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
            LOGGER.error("Could not read model.checkpoint from config.yaml: %s", exc)
            return 2
    try:
        manifest_rows, problems = load_manifest(args.manifest)
    except OSError as exc:
        LOGGER.error("Could not read manifest: %s", exc)
        return 2
    for problem in problems:
        LOGGER.warning("Skipping invalid manifest row: %s", problem)
    if args.limit is not None:
        manifest_rows = manifest_rows[:args.limit]

    eligible: list[tuple[dict, Path, str]] = []
    empty_reference = 0
    for row in manifest_rows:
        reference = normalize_text(row[MANIFEST_TEXT])
        if not reference:
            empty_reference += 1
            LOGGER.warning("Skipping utterance id=%s: normalized reference is empty", row[MANIFEST_ID])
            continue
        eligible.append((row, (REPO_ROOT / row[MANIFEST_AUDIO_PATH]).resolve(), reference))

    hypotheses: list[str | None] = [None] * len(eligible)
    failed = 0
    for start in range(0, len(eligible), args.batch_size):
        batch = eligible[start:start + args.batch_size]
        try:
            outputs = transcribe_many([str(item[1]) for item in batch], checkpoint=args.checkpoint, batch_size=args.batch_size)
            if len(outputs) != len(batch):
                raise ValueError(f"transcriber returned {len(outputs)} outputs for {len(batch)} inputs")
            for offset, output in enumerate(outputs):
                hypotheses[start + offset] = output["text"]
        except Exception as batch_exc:
            LOGGER.warning("Batch beginning at utterance %d failed (%s); retrying individually", start + 1, batch_exc)
            for offset, (row, audio_path, _) in enumerate(batch):
                index = start + offset
                try:
                    outputs = transcribe_many([str(audio_path)], checkpoint=args.checkpoint, batch_size=1)
                    hypotheses[index] = outputs[0]["text"]
                except Exception as exc:
                    failed += 1
                    LOGGER.error("Transcription failed for utterance id=%s: %s", row[MANIFEST_ID], exc)
        LOGGER.info("Processed %d/%d utterances", min(start + args.batch_size, len(eligible)), len(eligible))

    scored: list[dict] = []
    predictions: list[dict] = []
    for (row, _, reference), raw_hypothesis in zip(eligible, hypotheses):
        if raw_hypothesis is None:
            continue
        hypothesis = normalize_text(raw_hypothesis)
        scored.append({"reference": reference, "hypothesis": hypothesis, "dialect": row[MANIFEST_DIALECT],
                       "gender": row[MANIFEST_GENDER], "duration": float(row[MANIFEST_DURATION])})
        predictions.append({
            PRED_ID: row[MANIFEST_ID], PRED_REFERENCE: reference, PRED_HYPOTHESIS: hypothesis,
            PRED_DIALECT: row[MANIFEST_DIALECT], PRED_GENDER: row[MANIFEST_GENDER],
            PRED_DURATION: float(row[MANIFEST_DURATION]),
        })
        
    if not scored:
        LOGGER.error("No utterances were scored; not writing outputs")
        return 1

    metrics = compute_metrics(scored, str(checkpoint))
    args.out.mkdir(parents=True, exist_ok=True)
    prediction_path = args.out / "predictions.jsonl"
    metrics_path = args.out / "metrics.json"
    staged: list[str] = []
    try:
        staged.append(_stage_file(prediction_path, lambda stream: [
            stream.write(json.dumps(item, ensure_ascii=False) + "\n") for item in predictions
        ]))
        staged.append(_stage_file(metrics_path, lambda stream: (
            json.dump(_rounded_for_json(metrics), stream, ensure_ascii=False, indent=2), stream.write("\n")
        )))
        os.replace(staged[0], prediction_path)
        os.replace(staged[1], metrics_path)
    except OSError as exc:
        LOGGER.error("Could not write evaluation outputs: %s", exc)
        return 2
    finally:
        for temporary in staged:
            if os.path.exists(temporary):
                os.unlink(temporary)
    skipped = len(problems) + empty_reference
    print(f"WER={metrics[METRIC_WER]:.4f} CER={metrics[METRIC_CER]:.4f} scored={len(scored)} skipped={skipped} failed={failed}")
    if manifest_rows and failed / len(manifest_rows) > 0.05:
        LOGGER.warning("More than 5%% of manifest rows failed transcription (%d/%d)", failed, len(manifest_rows))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
