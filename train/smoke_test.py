"""Pre-flight verification script for Person 2's environment and contracts.

Usage:
    python train/smoke_test.py --config config.yaml --manifest manifests/train_tiny.jsonl
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import jiwer
import torch
import transformers
import yaml
from torch.utils.data import DataLoader
from importlib.metadata import version
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.text import normalize_text
from train.dataset import ArabicASRDataset, Seq2SeqSpeechCollator
from train.model_loader import load_model_and_processor, save_checkpoint_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test Person 2 pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--manifest", type=str, default="manifests/train_tiny.jsonl")
    args = parser.parse_args()

    with open(REPO_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"[1/5] Environment: transformers={transformers.__version__}, jiwer={version('jiwer')}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"      Device: {device}")

    checkpoint = cfg["model"]["base_checkpoint"]
    backend = cfg["model"].get("backend", "huggingface_speecht5")
    print(f"[2/5] Loading {checkpoint} ({backend})...")
    model, processor, tokenizer = load_model_and_processor(checkpoint, backend=backend, device=device)
    print(
        f"      vocab_size={len(tokenizer)}, pad_token_id={model.config.pad_token_id}, "
        f"decoder_start_token_id={model.config.decoder_start_token_id}"
    )

    print(f"[3/5] Loading manifest {args.manifest} via common/ contracts...")
    ds = ArabicASRDataset(
        manifest_path=REPO_ROOT / args.manifest,
        repo_root=REPO_ROOT,
        sample_rate=cfg["data"]["sample_rate"],
        min_duration=cfg["data"]["min_duration"],
        max_duration=cfg["data"]["max_duration"],
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=Seq2SeqSpeechCollator(processor))
    batch = next(iter(loader))
    print(f"      input_values shape={tuple(batch['input_values'].shape)}, labels shape={tuple(batch['labels'].shape)}")

    print("[4/5] Running 1 forward/backward step + greedy .generate()...")
    model.train()
    outputs = model(
        input_values=batch["input_values"].to(device),
        labels=batch["labels"].to(device),
    )
    assert outputs.loss is not None and torch.isfinite(outputs.loss), "Invalid loss!"
    outputs.loss.backward()
    print(f"      Cross-entropy loss={outputs.loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        gen_ids = model.generate(input_values=batch["input_values"].to(device), max_new_tokens=64)
    preds = [normalize_text(p) for p in processor.batch_decode(gen_ids, skip_special_tokens=True)]
    print(f"      Sample REF: {batch['texts'][0]}")
    print(f"      Sample HYP: {preds[0]}")

    print("[5/5] Testing checkpoint bundle save & reload...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="artst_smoke_"))
    try:
        save_checkpoint_bundle(
            out_dir=tmp_dir,
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            run_info={"base_model": checkpoint, "steps": 1, "best_val_wer": 0.5},
        )
        load_model_and_processor(str(tmp_dir), backend=backend, device="cpu")
        print("      Save + reload succeeded!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("ALL SMOKE TESTS PASSED.")


if __name__ == "__main__":
    main()