from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from transformers import SpeechT5Tokenizer

from common.audio import get_duration, load_audio
from common.schema import (
    MANIFEST_AUDIO_PATH,
    MANIFEST_DIALECT,
    MANIFEST_DURATION,
    MANIFEST_GENDER,
    MANIFEST_ID,
    MANIFEST_SPEAKER_ID,
    MANIFEST_SPLIT,
    MANIFEST_TEXT,
    UNK,
    validate_manifest_row,
)
from common.text import normalize_text

CKPT = "MBZUAI/artst_asr"
RAW_ROOT = Path("data/raw")
WAV_DIR = Path("data/wav")
MANIFEST_DIR = Path("manifests")

MIN_DUR = 1.0
MAX_DUR = 15.0
SAMPLE_RATE = 16000
TARGET_HOURS_TOTAL = 20.0  # set to None to keep everything available
SEED = 42
TINY_TRAIN_N = 300
TINY_VAL_N = 100


def map_gender(raw_val: str, fallback: str) -> str:
    g = (raw_val or "").strip().lower()
    if g.startswith("male") or g == "m":
        return "M"
    if g.startswith("female") or g == "f":
        return "F"
    return fallback


def collect_candidates(tokenizer: SpeechT5Tokenizer) -> list[dict]:
    unk_id = tokenizer.unk_token_id
    candidates: list[dict] = []
    seen_ids: set[str] = set()
    dropped = defaultdict(int)

    for subdir, default_gender in [("male", "M"), ("female", "F")]:
        base = RAW_ROOT / subdir
        clips_dir = base / "clips"
        if not clips_dir.is_dir():
            print(f"[WARN] Missing folder: {clips_dir}")
            continue

        for tsv_name in ("train.tsv", "dev.tsv", "test.tsv"):
            tsv_path = base / tsv_name
            if not tsv_path.is_file():
                continue

            with open(tsv_path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    rel_file = (row.get("path") or "").strip()
                    if not rel_file:
                        dropped["missing_path"] += 1
                        continue

                    clip_id = Path(rel_file).stem
                    if clip_id in seen_ids:
                        dropped["duplicate_id"] += 1
                        continue

                    audio_path = clips_dir / rel_file
                    if not audio_path.is_file():
                        dropped["file_not_found"] += 1
                        continue

                    raw_text = row.get("sentence") or ""
                    norm_text = normalize_text(raw_text)
                    if not norm_text:
                        dropped["empty_text"] += 1
                        continue

                    ids = tokenizer.encode(norm_text, add_special_tokens=False)
                    if unk_id in ids:
                        dropped["has_unk"] += 1
                        continue

                    try:
                        dur = get_duration(str(audio_path))
                    except Exception:
                        dropped["bad_audio"] += 1
                        continue

                    if not (MIN_DUR <= dur <= MAX_DUR):
                        dropped["duration_out_of_range"] += 1
                        continue

                    speaker = (row.get("client_id") or "").strip() or UNK
                    gender = map_gender(row.get("gender") or "", default_gender)

                    seen_ids.add(clip_id)
                    candidates.append(
                        {
                            "id": clip_id,
                            "src_path": audio_path,
                            "text": norm_text,
                            "duration": round(dur, 3),
                            "dialect": "MSA",
                            "gender": gender,
                            "speaker_id": speaker,
                        }
                    )

    print(f"Kept candidates: {len(candidates)} | Dropped: {dict(dropped)}")
    return candidates


def assign_speaker_disjoint_splits(rows: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_speaker[r["speaker_id"]].append(r)

    # Shuffle speakers within each dominant gender for balanced M/F splits
    male_spks, female_spks, other_spks = [], [], []
    for spk, items in by_speaker.items():
        if spk == UNK:
            other_spks.append(spk)
            continue
        g = items[0]["gender"]
        if g == "M":
            male_spks.append(spk)
        elif g == "F":
            female_spks.append(spk)
        else:
            other_spks.append(spk)

    for lst in (male_spks, female_spks, other_spks):
        rng.shuffle(lst)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    def distribute(spk_list: list[str]) -> None:
        # Sort-free proportional speaker assignment by utterance count: 80% / 10% / 10%
        total_items = sum(len(by_speaker[s]) for s in spk_list)
        val_target = total_items * 0.10
        test_target = total_items * 0.10
        val_n = 0
        test_n = 0
        for s in spk_list:
            items = by_speaker[s]
            if test_n < test_target and s != UNK:
                splits["test"].extend(items)
                test_n += len(items)
            elif val_n < val_target and s != UNK:
                splits["val"].extend(items)
                val_n += len(items)
            else:
                splits["train"].extend(items)

    distribute(male_spks)
    distribute(female_spks)
    distribute(other_spks)
    return splits


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            problems = validate_manifest_row(r)
            if problems:
                raise ValueError(f"Invalid manifest row {r.get('id')}: {problems}")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = SpeechT5Tokenizer.from_pretrained(CKPT)
    candidates = collect_candidates(tokenizer)

    if TARGET_HOURS_TOTAL is not None:
        rng = random.Random(SEED)
        rng.shuffle(candidates)
        cap_sec = TARGET_HOURS_TOTAL * 3600.0
        selected, acc = [], 0.0
        for c in candidates:
            if acc >= cap_sec:
                break
            selected.append(c)
            acc += c["duration"]
        candidates = selected

    splits = assign_speaker_disjoint_splits(candidates, seed=SEED)

    # Convert to 16 kHz mono PCM WAV and build validated manifest rows
    final_splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for split_name, items in splits.items():
        for i, item in enumerate(items, 1):
            wav_name = f"{item['id']}.wav"
            out_wav = WAV_DIR / wav_name
            if not out_wav.is_file():
                samples = load_audio(str(item["src_path"]), target_sr=SAMPLE_RATE)
                sf.write(str(out_wav), samples, SAMPLE_RATE, subtype="PCM_16")

            row = {
                MANIFEST_ID: item["id"],
                MANIFEST_AUDIO_PATH: f"data/wav/{wav_name}",
                MANIFEST_TEXT: item["text"],
                MANIFEST_DURATION: item["duration"],
                MANIFEST_DIALECT: item["dialect"],
                MANIFEST_GENDER: item["gender"],
                MANIFEST_SPEAKER_ID: item["speaker_id"],
                MANIFEST_SPLIT: split_name,
            }
            final_splits[split_name].append(row)
            if i % 500 == 0:
                print(f"[{split_name}] converted {i}/{len(items)}")

    # Verify speaker-disjointness across splits
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sa = {r[MANIFEST_SPEAKER_ID] for r in final_splits[a] if r[MANIFEST_SPEAKER_ID] != UNK}
        sb = {r[MANIFEST_SPEAKER_ID] for r in final_splits[b] if r[MANIFEST_SPEAKER_ID] != UNK}
        overlap = sa & sb
        assert not overlap, f"Speaker overlap between {a} and {b}: {len(overlap)}"

    for split_name in ("train", "val", "test"):
        rows = final_splits[split_name]
        write_manifest(MANIFEST_DIR / f"{split_name}.jsonl", rows)
        hrs = sum(r[MANIFEST_DURATION] for r in rows) / 3600.0
        n_m = sum(1 for r in rows if r[MANIFEST_GENDER] == "M")
        n_f = sum(1 for r in rows if r[MANIFEST_GENDER] == "F")
        print(f"Wrote manifests/{split_name}.jsonl: {len(rows)} rows | {hrs:.2f} h | M={n_m}, F={n_f}")

    # Tiny manifests for quick debugging by Persons 2 & 3
    rng = random.Random(SEED)
    train_tiny = rng.sample(final_splits["train"], min(TINY_TRAIN_N, len(final_splits["train"])))
    val_tiny = rng.sample(final_splits["val"], min(TINY_VAL_N, len(final_splits["val"])))
    write_manifest(MANIFEST_DIR / "train_tiny.jsonl", train_tiny)
    write_manifest(MANIFEST_DIR / "val_tiny.jsonl", val_tiny)
    print(
        f"Wrote manifests/train_tiny.jsonl ({len(train_tiny)} rows) "
        f"and manifests/val_tiny.jsonl ({len(val_tiny)} rows)"
    )


if __name__ == "__main__":
    main()