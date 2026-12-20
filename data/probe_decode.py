import csv
from pathlib import Path

import torch
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

from common.audio import get_duration, load_audio
from common.text import normalize_text

CKPT = "MBZUAI/artst_asr"
AUDIO_DIR = Path("data/raw/male/clips")
TSV_PATH = Path("data/raw/male/train.tsv")
LIMIT = 20

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = SpeechT5Tokenizer.from_pretrained(CKPT)
processor = SpeechT5Processor.from_pretrained(CKPT, tokenizer=tokenizer)
model = SpeechT5ForSpeechToText.from_pretrained(CKPT).to(device).eval()

refs = {}
if TSV_PATH and Path(TSV_PATH).is_file():
    with open(TSV_PATH, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            refs[row["path"]] = row.get("sentence", "")

files = sorted(
    [p for p in AUDIO_DIR.rglob("*") if p.suffix.lower() in {".mp3", ".wav", ".flac"}]
)

checked = 0
for p in files:
    try:
        dur = get_duration(str(p))
    except Exception:
        continue
    if not (1.0 <= dur <= 15.0):
        continue

    wav = load_audio(str(p), target_sr=16000)
    inputs = processor(audio=wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        pred_ids = model.generate(
            input_values=inputs["input_values"].to(device),
            max_new_tokens=128,
        )
    hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]

    print(f"[{checked + 1}] {p.name} ({dur:.2f}s)")
    print(f"    HYP: {hyp}")
    if p.name in refs:
        norm_ref = normalize_text(refs[p.name])
        ids = tokenizer.encode(norm_ref, add_special_tokens=False)
        has_unk = tokenizer.unk_token_id in ids
        print(f"    REF: {norm_ref} | has_unk={has_unk}")

    checked += 1
    if checked >= LIMIT:
        break

for sample in ["0123456789", "٠١٢٣٤٥٦٧٨٩", "@user 95%", "أحمد إلى آسيا مستشفى مدرسة"]:
    toks = tokenizer.tokenize(sample)
    ids = tokenizer.encode(sample, add_special_tokens=False)
    print(f"TOKENIZE {sample!r} -> {toks} | has_unk={tokenizer.unk_token_id in ids}")