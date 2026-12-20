"""Main fine-tuning entrypoint for Arabic ASR.

Usage:
    # 1. Fast sanity run on tiny manifests:
    python train/train.py --config config.yaml \
        --train_manifest manifests/train_tiny.jsonl \
        --val_manifest manifests/val_tiny.jsonl \
        --output_dir checkpoints/tiny_sanity \
        --max_steps 40 --eval_steps 20 --save_steps 20

    # 2. Full training run using config.yaml defaults:
    python train/train.py --config config.yaml
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

# Ensure repo root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.dataset import ArabicASRDataset, Seq2SeqSpeechCollator
from train.model_loader import load_model_and_processor, save_checkpoint_bundle
from train.validate import evaluate_validation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

LOG_HEADER = ["step", "train_loss", "val_loss", "val_wer", "lr"]


def set_seed(seed: int) -> None:
    """Set RNG seeds for reproducible fine-tuning."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ArTST ASR checkpoint via HuggingFace.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--train_manifest", type=str, default=None, help="Override data.train_manifest")
    parser.add_argument("--val_manifest", type=str, default=None, help="Override data.val_manifest")
    parser.add_argument("--output_dir", type=str, default=None, help="Override train.output_dir")
    parser.add_argument("--max_steps", type=int, default=None, help="Override train.max_steps")
    parser.add_argument("--eval_steps", type=int, default=None, help="Override train.eval_steps")
    parser.add_argument("--save_steps", type=int, default=None, help="Override train.save_steps")
    parser.add_argument("--lr", type=float, default=None, help="Override train.lr")
    parser.add_argument("--batch_size", type=int, default=None, help="Override train.batch_size")
    parser.add_argument("--grad_accum", type=int, default=None, help="Override train.grad_accum")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Linear warmup fraction")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Optional path to checkpoints/<run>/last to resume training",
    )
    return parser.parse_args()


def append_csv_row(
    csv_path: Path,
    step: int,
    train_loss: float | None,
    val_loss: float | None,
    val_wer: float | None,
    lr: float,
) -> None:
    """Append one row matching Section 4.7: step,train_loss,val_loss,val_wer,lr."""
    row = [
        step,
        f"{train_loss:.6f}" if train_loss is not None else "",
        f"{val_loss:.6f}" if val_loss is not None else "",
        f"{val_wer:.6f}" if val_wer is not None else "",
        f"{lr:.8e}",
    ]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)
        f.flush()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    config_path = REPO_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    # Resolve config + CLI overrides
    backend = cfg["model"].get("backend", "huggingface_speecht5")
    base_checkpoint = cfg["model"]["base_checkpoint"]
    load_checkpoint = args.resume_from if args.resume_from else base_checkpoint

    train_manifest = args.train_manifest or cfg["data"]["train_manifest"]
    val_manifest = args.val_manifest or cfg["data"]["val_manifest"]
    sample_rate = int(cfg["data"].get("sample_rate", 16000))
    min_duration = float(cfg["data"].get("min_duration", 1.0))
    max_duration = float(cfg["data"].get("max_duration", 15.0))

    output_dir = Path(args.output_dir or cfg["train"]["output_dir"])
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    run_name = output_dir.name

    lr = float(args.lr if args.lr is not None else cfg["train"]["lr"])
    batch_size = int(args.batch_size if args.batch_size is not None else cfg["train"]["batch_size"])
    grad_accum = int(args.grad_accum if args.grad_accum is not None else cfg["train"]["grad_accum"])
    max_steps = int(args.max_steps if args.max_steps is not None else cfg["train"]["max_steps"])
    eval_steps = int(args.eval_steps if args.eval_steps is not None else cfg["train"]["eval_steps"])
    save_steps = int(args.save_steps if args.save_steps is not None else cfg["train"]["save_steps"])
    use_fp16 = bool(cfg["train"].get("fp16", True))

    decode_mode = cfg.get("decode", {}).get("mode", "greedy")
    num_beams = int(cfg.get("decode", {}).get("num_beams", 1)) if decode_mode == "beam" else 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s | Backend: %s | Base checkpoint: %s", device, backend, base_checkpoint)

    # Load model & processor
    model, processor, tokenizer = load_model_and_processor(
        checkpoint=load_checkpoint,
        backend=backend,
        device=device,
    )

    # Build datasets & dataloaders
    train_dataset = ArabicASRDataset(
        manifest_path=REPO_ROOT / train_manifest,
        repo_root=REPO_ROOT,
        sample_rate=sample_rate,
        min_duration=min_duration,
        max_duration=max_duration,
    )
    val_dataset = ArabicASRDataset(
        manifest_path=REPO_ROOT / val_manifest,
        repo_root=REPO_ROOT,
        sample_rate=sample_rate,
        min_duration=min_duration,
        max_duration=max_duration,
    )

    collator = Seq2SeqSpeechCollator(processor=processor, sample_rate=sample_rate)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    logger.info(
        "Train utterances: %d (%.2f h) | Val utterances: %d (%.2f h) | Effective batch: %d | Steps/epoch: %d",
        len(train_dataset),
        train_dataset.total_hours,
        len(val_dataset),
        val_dataset.total_hours,
        batch_size * grad_accum,
        steps_per_epoch,
    )

    # Optimizer, scheduler, and AMP scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    warmup_steps = int(max_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )
    amp_enabled = use_fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    global_step = 0
    epochs_completed = 0
    best_val_wer = float("inf")

    if args.resume_from:
        state_file = Path(args.resume_from) / "trainer_state.pt"
        if state_file.exists():
            state = torch.load(state_file, map_location="cpu")
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            global_step = int(state["global_step"])
            epochs_completed = int(state["epochs_completed"])
            best_val_wer = float(state["best_val_wer"])
            logger.info("Resumed training state at step %d (best_val_wer=%.4f)", global_step, best_val_wer)

    # Prepare CSV log (Section 4.7)
    results_dir = REPO_ROOT / "results" / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path = results_dir / "train_log.csv"
    if not (args.resume_from and log_csv_path.exists()):
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_HEADER)

    def build_run_info(step: int, epoch_float: float, current_best_wer: float) -> dict[str, Any]:
        return {
            "base_model": base_checkpoint,
            "steps": step,
            "epochs": round(epoch_float, 3),
            "lr": lr,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "train_hours": round(train_dataset.total_hours, 4),
            "seed": args.seed,
            "best_val_wer": round(current_best_wer, 6),
        }

    # Step 0 baseline validation (captures zero-shot performance before fine-tuning)
    if global_step == 0:
        logger.info("Running initial validation at step 0...")
        val_loss, val_wer = evaluate_validation(
            model=model,
            val_loader=val_loader,
            processor=processor,
            device=device,
            use_fp16=use_fp16,
            num_beams=num_beams,
        )
        best_val_wer = val_wer
        logger.info("Step 0 | val_loss=%.4f | val_wer=%.4f", val_loss, val_wer)
        append_csv_row(log_csv_path, step=0, train_loss=None, val_loss=val_loss, val_wer=val_wer, lr=0.0)
        save_checkpoint_bundle(
            out_dir=output_dir / "best",
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            run_info=build_run_info(0, 0.0, best_val_wer),
        )

    # Main training loop
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_loss = 0.0

    while global_step < max_steps:
        for batch in train_loader:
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

                outputs = model(**forward_kwargs)
                raw_loss = outputs.loss
                scaled_loss = raw_loss / grad_accum

            scaler.scale(scaled_loss).backward()
            accum_loss += float(raw_loss.item())
            micro_step += 1

            if micro_step % grad_accum != 0:
                continue

            # Optimizer update
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            global_step += 1
            step_train_loss = accum_loss / grad_accum
            accum_loss = 0.0
            current_lr = float(scheduler.get_last_lr()[0])
            epoch_progress = global_step / steps_per_epoch

            is_eval_step = (global_step % eval_steps == 0) or (global_step == max_steps)
            is_save_step = (global_step % save_steps == 0) or (global_step == max_steps)

            if is_eval_step:
                val_loss, val_wer = evaluate_validation(
                    model=model,
                    val_loader=val_loader,
                    processor=processor,
                    device=device,
                    use_fp16=use_fp16,
                    num_beams=num_beams,
                )
                logger.info(
                    "Step %d/%d | train_loss=%.4f | val_loss=%.4f | val_wer=%.4f | lr=%.2e",
                    global_step,
                    max_steps,
                    step_train_loss,
                    val_loss,
                    val_wer,
                    current_lr,
                )
                append_csv_row(
                    log_csv_path,
                    step=global_step,
                    train_loss=step_train_loss,
                    val_loss=val_loss,
                    val_wer=val_wer,
                    lr=current_lr,
                )

                if val_wer < best_val_wer:
                    best_val_wer = val_wer
                    logger.info("New best val_wer=%.4f -> saving %s", best_val_wer, output_dir / "best")
                    save_checkpoint_bundle(
                        out_dir=output_dir / "best",
                        model=model,
                        processor=processor,
                        tokenizer=tokenizer,
                        run_info=build_run_info(global_step, epoch_progress, best_val_wer),
                    )
            else:
                if global_step % 25 == 0 or global_step == 1:
                    logger.info(
                        "Step %d/%d | train_loss=%.4f | lr=%.2e",
                        global_step,
                        max_steps,
                        step_train_loss,
                        current_lr,
                    )
                append_csv_row(
                    log_csv_path,
                    step=global_step,
                    train_loss=step_train_loss,
                    val_loss=None,
                    val_wer=None,
                    lr=current_lr,
                )

            if is_save_step:
                trainer_state = {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "global_step": global_step,
                    "epochs_completed": epochs_completed,
                    "best_val_wer": best_val_wer,
                }
                save_checkpoint_bundle(
                    out_dir=output_dir / "last",
                    model=model,
                    processor=processor,
                    tokenizer=tokenizer,
                    run_info=build_run_info(global_step, epoch_progress, best_val_wer),
                    trainer_state=trainer_state,
                )

            if global_step >= max_steps:
                break

        epochs_completed += 1

    logger.info("Training complete. Best val_wer=%.4f | Checkpoints in %s", best_val_wer, output_dir)


if __name__ == "__main__":
    main()