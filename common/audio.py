from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load an audio file as a mono float32 waveform at ``target_sr`` Hz.

    Args:
        path: Path to the input audio file.
        target_sr: Target sample rate in Hz (default: 16000).

    Returns:
        1D ``np.ndarray`` with ``dtype=np.float32``, mono, at ``target_sr`` Hz,
        with values clipped to ``[-1.0, 1.0]``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the audio file is empty (0 samples) or ``target_sr <= 0``.
        ImportError: If resampling is needed and ``torchaudio`` is not installed.
    """
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")

    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    samples, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)

    if samples.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    # Convert multi-channel audio (frames, channels) to mono by averaging channels.
    if samples.ndim > 1:
        samples = samples.mean(axis=1, dtype=np.float32)

    samples = np.asarray(samples, dtype=np.float32)

    if orig_sr != target_sr:
        try:
            import torch
            import torchaudio.functional as TAF
        except ImportError as exc:
            raise ImportError(
                "torchaudio (and torch) is required to resample audio from "
                f"{orig_sr} Hz to {target_sr} Hz, but it is not installed."
            ) from exc

        waveform = torch.from_numpy(samples)
        resampled = TAF.resample(waveform, orig_freq=orig_sr, new_freq=target_sr)
        samples = resampled.numpy().astype(np.float32, copy=False)

    samples = np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)
    return np.ascontiguousarray(samples)


def get_duration(path: str) -> float:
    """Return the duration of an audio file in seconds without loading samples.

    Args:
        path: Path to the audio file.

    Returns:
        Duration in seconds as a float.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file reports zero frames or invalid sample rate.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    info = sf.info(str(audio_path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(
            f"Audio file has invalid duration metadata (frames={info.frames}, "
            f"samplerate={info.samplerate}): {path}"
        )
    return float(info.duration)
