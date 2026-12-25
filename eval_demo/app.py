from __future__ import annotations

import argparse
import inspect
import logging
import os
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import gradio as gr
import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # Direct script execution adds eval_demo, not the repository root, to sys.path.
    sys.path.insert(0, str(REPO_ROOT))

from common.audio import get_duration
from eval_demo.transcribe import transcribe

LOGGER = logging.getLogger(__name__)
CONFIG_PATH = REPO_ROOT / "config.yaml"
SUPPORTED_AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".ogg"})
STUB_BANNER = "STUB MODE: not a real transcription"


def _read_model_config() -> dict[str, Any]:
    """Read model settings from config.yaml.

    Returns the model configuration mapping. Raises FileNotFoundError for a
    missing config and ValueError when the YAML has no model mapping.
    """
    with CONFIG_PATH.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError("config.yaml must contain a model mapping.")
    return config["model"]


def _looks_like_local_path(checkpoint: str) -> bool:
    """Return whether a checkpoint string resembles a local path.

    Returns True for path-like names and False for Hugging Face owner/repo IDs.
    """
    posix_path = PurePosixPath(checkpoint.replace("\\", "/"))
    windows_path = PureWindowsPath(checkpoint)
    parts = posix_path.parts
    return (
        Path(checkpoint).is_absolute()
        or windows_path.is_absolute()
        or checkpoint.startswith((".", "~"))
        or len(parts) != 2
        or parts[0].lower() in {"checkpoints", "models", "outputs"}
    )


def _is_local_checkpoint(checkpoint: str, repo_root: Path) -> bool:
    """Return whether a checkpoint exists inside the repository.

    Returns False for missing checkpoints and paths that resolve outside repo_root.
    """
    candidate = (repo_root / checkpoint).resolve()
    root = repo_root.resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return candidate.exists()


def _build_checkpoint_choices(
    fine_tuned_checkpoint: str,
    base_checkpoint: str,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[tuple[str, str]], str]:
    """Build labeled dropdown choices and choose the initial checkpoint.

    Returns (choices, selected_checkpoint). A missing local fine-tuned path is
    omitted; checkpoint IDs are retained. Raises ValueError for empty values.
    """
    if not fine_tuned_checkpoint or not base_checkpoint:
        raise ValueError("Both fine-tuned and base checkpoints must be configured.")

    choices: list[tuple[str, str]] = []
    if (
        fine_tuned_checkpoint == base_checkpoint
        or _is_local_checkpoint(fine_tuned_checkpoint, repo_root)
        or not _looks_like_local_path(fine_tuned_checkpoint)
    ):
        choices.append(("Fine-tuned (our model)", fine_tuned_checkpoint))
    if base_checkpoint != fine_tuned_checkpoint:
        choices.append(("Pretrained ArTST (zero-shot)", base_checkpoint))

    if not choices:
        choices.append(("Pretrained ArTST (zero-shot)", base_checkpoint))
    selected = choices[0][1]
    return choices, selected


def _with_stub_banner(status: str) -> str:
    """Add the visible stub-mode warning when stub inference is enabled.

    Returns the input status, optionally prefixed by the stub warning.
    """
    if os.environ.get("ARABIC_ASR_STUB") == "1":
        return f"{STUB_BANNER} | {status}"
    return status


def run_transcription(
    audio_path: str | None,
    model_choice: str | None,
) -> tuple[str, str]:
    """Transcribe one selected audio file for the Gradio button.

    Returns (transcript, status text), keeping transcripts empty on errors.
    Missing, unreadable, unsupported, or invalid audio returns a plain status;
    inference failures are logged with a traceback and reported as model errors.
    """
    if audio_path is None:
        return "", _with_stub_banner("Please record or upload audio first.")

    try:
        audio_file = Path(audio_path)
        if audio_file.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
            return "", _with_stub_banner(
                "Unsupported audio format. Please use WAV, MP3, or OGG."
            )
        duration = get_duration(str(audio_file))
    except FileNotFoundError:
        return "", _with_stub_banner("Audio file not found.")
    except (ValueError, OSError, sf.LibsndfileError):
        return "", _with_stub_banner(
            "Could not read audio. Please use a valid, non-empty audio file."
        )
    except Exception:
        LOGGER.exception("Could not inspect input audio")
        return "", _with_stub_banner(
            "Could not read audio. Please use a valid, non-empty audio file."
        )

    try:
        model_config = _read_model_config()
        configured_checkpoint = model_config.get("checkpoint")
        selected_checkpoint = model_choice or configured_checkpoint
        if not isinstance(selected_checkpoint, str) or not selected_checkpoint:
            raise ValueError("No model checkpoint is configured.")
        checkpoint_argument = (
            None if selected_checkpoint == configured_checkpoint else selected_checkpoint
        )

        started = time.perf_counter()
        result = transcribe(str(audio_file), checkpoint=checkpoint_argument)
        processing_time = time.perf_counter() - started
        transcript = result["text"]
        details = [
            f"Audio: {duration:.2f} s",
            f"Processing: {processing_time:.2f} s",
            f"Model: {selected_checkpoint}",
        ]
        confidence = result.get("confidence")
        if confidence is not None:
            details.append(f"Confidence: {float(confidence) * 100:.1f}%")
        if duration > 15.0:
            details.append("Audio over 15 s was split into windows.")
        return transcript, _with_stub_banner(" | ".join(details))
    except FileNotFoundError:
        return "", _with_stub_banner("Audio file not found.")
    except sf.LibsndfileError:
        return "", _with_stub_banner(
            "Could not read audio. Please use a valid, non-empty audio file."
        )
    except Exception as exc:
        LOGGER.exception("Transcription failed")
        short_message = " ".join(str(exc).split())[:180] or type(exc).__name__
        return "", _with_stub_banner(f"Model error: {short_message}")


def _warm_up(checkpoint: str | None) -> None:
    """Run one second of silence through the transcriber to prime its cache.

    Returns None. Raises an inference or audio-writing exception for main() to
    log and tolerate while continuing startup.
    """
    with tempfile.TemporaryDirectory(prefix="arabic_asr_warmup_") as directory:
        silence_path = Path(directory) / "silence.wav"
        sf.write(str(silence_path), np.zeros(16000, dtype=np.float32), 16000)
        transcribe(str(silence_path), checkpoint=checkpoint)


def build_demo(default_checkpoint: str | None = None) -> gr.Blocks:
    """Create and return the Gradio interface without launching a server.

    Args:
        default_checkpoint: Optional fine-tuned checkpoint override.

    Returns:
        A configured Gradio Blocks application.

    Raises:
        FileNotFoundError or ValueError if the repository configuration is missing
        or invalid; Gradio construction errors are propagated to the caller.
    """
    model_config = _read_model_config()
    fine_tuned_checkpoint = default_checkpoint or model_config.get("checkpoint")
    base_checkpoint = model_config.get("base_checkpoint")
    if not isinstance(fine_tuned_checkpoint, str) or not isinstance(base_checkpoint, str):
        raise ValueError("config.yaml must define model.checkpoint and model.base_checkpoint.")
    checkpoint_choices, selected_checkpoint = _build_checkpoint_choices(
        fine_tuned_checkpoint,
        base_checkpoint,
    )

    audio_parameters = inspect.signature(gr.Audio).parameters
    source_argument = "sources" if "sources" in audio_parameters else "source"
    audio_options: dict[str, Any] = {
        source_argument: ["microphone", "upload"],
        "type": "filepath",
        "label": "Record or upload speech",
    }
    # Microphone recordings can arrive in browser-specific formats (for
    # example WebM/Opus). Normalize them before run_transcription checks the
    # suffix and passes the file to soundfile/model preprocessing.
    if "format" in audio_parameters:
        audio_options["format"] = "wav"

    textbox_parameters = inspect.signature(gr.Textbox).parameters
    textbox_options: dict[str, Any] = {
        "label": "Arabic transcript",
        "lines": 4,
        "placeholder": "Your transcript will appear here.",
        "elem_id": "arabic-transcript",
    }
    if "rtl" in textbox_parameters:
        textbox_options["rtl"] = True
    if "buttons" in textbox_parameters:
        textbox_options["buttons"] = ["copy"]
    elif "show_copy_button" in textbox_parameters:
        textbox_options["show_copy_button"] = True
    if "text_align" in textbox_parameters:
        textbox_options["text_align"] = "right"

    queue_parameters = inspect.signature(gr.Blocks.queue).parameters
    queue_options: dict[str, Any] = {}
    if "default_concurrency_limit" in queue_parameters:
        queue_options["default_concurrency_limit"] = 1
    elif "concurrency_count" in queue_parameters:
        queue_options["concurrency_count"] = 1

    css = """
    #arabic-transcript textarea {
        direction: rtl;
        text-align: right;
        font-size: 1.5rem;
        line-height: 1.8;
    }
    """
    with gr.Blocks(title="Arabic Speech Transcription", css=css) as demo:
        gr.Markdown("# Arabic Speech Transcription")
        gr.Markdown(
            "Record or upload Modern Standard Arabic or Arabic dialect speech, "
            "up to a few minutes long. This demo uses ArTST for speech recognition."
        )
        with gr.Row():
            audio = gr.Audio(**audio_options)
            model = gr.Dropdown(
                choices=checkpoint_choices,
                value=selected_checkpoint,
                label="Model",
            )
        # TODO(spec): Gradio Audio has no upload allow-list; reject unsupported suffixes in the handler.
        gr.Markdown("Supported audio uploads: WAV, MP3, and OGG.")
        transcribe_button = gr.Button("Transcribe", variant="primary")
        transcript = gr.Textbox(**textbox_options)
        initial_status = (
            f"{STUB_BANNER} | Ready to transcribe."
            if os.environ.get("ARABIC_ASR_STUB") == "1"
            else "Ready. Record or upload audio, then select Transcribe."
        )
        status = gr.Textbox(
            label="Status",
            lines=1,
            interactive=False,
            value=initial_status,
        )
        transcribe_button.click(
            fn=run_transcription,
            inputs=[audio, model],
            outputs=[transcript, status],
        )

        sample_directory = REPO_ROOT / "eval_demo" / "samples"
        if sample_directory.is_dir():
            examples = sorted(
                str(path)
                for path in sample_directory.glob("*.wav")
                if path.is_file()
            )
            if examples:
                gr.Examples(
                    examples=examples,
                    inputs=audio,
                    cache_examples=False,
                    label="Example audio",
                )

    demo.queue(**queue_options)
    return demo


def main() -> None:
    """Parse command-line options and start the Gradio server.

    Returns None. Invalid arguments are reported by argparse; warm-up failures
    are logged as warnings, while launch failures are reported by Gradio.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    parser.add_argument("--port", type=int, default=7860, help="Local server port.")
    parser.add_argument("--host", default="127.0.0.1", help="Server bind address.")
    parser.add_argument(
        "--checkpoint",
        help="Override the fine-tuned checkpoint shown as the default model.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the one-second silence warm-up before serving.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if not args.no_warmup and os.environ.get("ARABIC_ASR_STUB") != "1":
        model_config = _read_model_config()
        choices, _ = _build_checkpoint_choices(
            args.checkpoint or model_config["checkpoint"],
            model_config["base_checkpoint"],
        )
        for _, checkpoint in choices:
            try:
                _warm_up(checkpoint)
            except Exception:
                LOGGER.warning("Warm-up failed for %s", checkpoint, exc_info=True)

    demo = build_demo(default_checkpoint=args.checkpoint)
    demo.launch(
        share=args.share,
        server_name=args.host,
        server_port=args.port,
    )


if __name__ == "__main__":
    main()
