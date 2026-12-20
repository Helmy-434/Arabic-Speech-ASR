from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import transformers

from common.audio import load_audio
from eval_demo.transcribe import _get_model, _load_config, clear_cache, transcribe

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT = "MBZUAI/artst_asr"
SAMPLE_WAV = REPO_ROOT / "eval_demo" / "samples" / "hanan.wav"
SR = 16000


def _check_contract(result: dict, label: str) -> None:
    assert isinstance(result, dict), f"{label}: expected dict, got {type(result)}"
    assert set(result.keys()) == {"text", "confidence"}, (
        f"{label}: bad keys {set(result.keys())}"
    )
    assert isinstance(result["text"], str), f"{label}: text must be str"
    conf = result["confidence"]
    if conf is not None:
        assert type(conf) is float, (
            f"{label}: confidence must be Python float, got {type(conf)}"
        )
        assert math.isfinite(conf) and 0.0 <= conf <= 1.0, (
            f"{label}: invalid confidence {conf}"
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if os.environ.get("ARABIC_ASR_STUB") == "1":
        raise SystemExit("Unset ARABIC_ASR_STUB=1 before running this smoke test.")
    if not SAMPLE_WAV.exists():
        raise FileNotFoundError(f"Sample WAV not found: {SAMPLE_WAV}")

    print(f"transformers: {transformers.__version__} (repo targets 4.46.3)")
    cfg = _load_config()
    clear_cache()

    # 1. Cold call (downloads/loads weights + transcribes)
    t0 = time.perf_counter()
    r1 = transcribe(str(SAMPLE_WAV), checkpoint=CKPT)
    t1 = time.perf_counter()
    _check_contract(r1, "call1")

    # 2. Inspect loaded model from cache (instant hit)
    model, proc, dev = _get_model(CKPT, cfg)
    print("device:", dev)
    print("decode config:", cfg.get("decode", {}))
    print("generation_config:", model.generation_config)
    print("vocab_size:", proc.tokenizer.vocab_size, "eos:", model.config.eos_token_id)

    # 3. Warm call (cached model)
    r2 = transcribe(str(SAMPLE_WAV), checkpoint=CKPT)
    t2 = time.perf_counter()
    _check_contract(r2, "call2")

    assert r1["text"] == r2["text"], f"Non-deterministic text:\n  {r1['text']!r}\n  {r2['text']!r}"
    conf_same = (
        r1["confidence"] == r2["confidence"]
        if (r1["confidence"] is None or r2["confidence"] is None)
        else math.isclose(r1["confidence"], r2["confidence"], abs_tol=1e-6)
    )
    print(f"call1 (cold)={t1 - t0:.2f}s | call2 (cached)={t2 - t1:.2f}s | conf_same={conf_same}")
    print("result:", r1)
    print("chars:", list(r1["text"][:25]))

    # 4. Edge cases in a temporary directory
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        silence_path = tmp_path / "silence.wav"
        sf.write(silence_path, np.zeros(2 * SR, dtype=np.float32), SR, subtype="PCM_16")
        r_silence = transcribe(str(silence_path), checkpoint=CKPT)
        _check_contract(r_silence, "silence")
        print("silence:", r_silence)

        short_path = tmp_path / "short.wav"
        sf.write(short_path, np.zeros(int(0.3 * SR), dtype=np.float32), SR, subtype="PCM_16")
        r_short = transcribe(str(short_path), checkpoint=CKPT)
        _check_contract(r_short, "short_0.3s")
        print("short_0.3s:", r_short)

        wav = load_audio(str(SAMPLE_WAV))
        reps = math.ceil((25 * SR) / len(wav))
        long_path = tmp_path / "long_25s.wav"
        sf.write(long_path, np.tile(wav, reps)[: 25 * SR], SR, subtype="PCM_16")
        r_long = transcribe(str(long_path), checkpoint=CKPT)
        _check_contract(r_long, "long_25s")
        print("long_25s:", r_long)

    print("ALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
