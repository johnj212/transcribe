#!/usr/bin/env python3
import logging
import os
import sys
import warnings

# Suppress all warnings during library imports
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

# Pre-configure specific loggers before they're created
for logger_name in ["urllib3", "pytorch_lightning", "whisperx", "pyannote", "speechbrain"]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

import argparse
import contextlib
import io
import torch

# Fix for PyTorch 2.6+ safe loading issue with pyannote models
# Monkey-patch torch.load to use weights_only=False for trusted pyannote models
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import whisperx
from whisperx.diarize import DiarizationPipeline
from concurrent.futures import ThreadPoolExecutor


def get_default_device():
    """Auto-detect CUDA availability."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_default_compute_type(device):
    """Return optimal compute type for device: float16 for GPU, int8 for CPU."""
    return "float16" if device == "cuda" else "int8"


# Global quiet flag for status messages
_quiet = False


@contextlib.contextmanager
def suppress_output():
    """Context manager to suppress stdout/stderr output (for noisy library messages)."""
    if _quiet:
        # Save original file descriptors
        old_stdout_fd = os.dup(1)
        old_stderr_fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        # Also capture Python-level streams
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            os.dup2(old_stdout_fd, 1)
            os.dup2(old_stderr_fd, 2)
            os.close(old_stdout_fd)
            os.close(old_stderr_fd)
            os.close(devnull)
    else:
        yield


def log_status(message):
    """Print status message to stderr unless quiet mode is enabled."""
    if not _quiet:
        print(message, file=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker diarization using WhisperX and pyannote"
    )
    parser.add_argument("audio_file", help="Path to the audio file to transcribe")
    parser.add_argument("-o", "--output", help="Output file path (default: stdout)")
    parser.add_argument(
        "-d", "--device", default=None, choices=["cpu", "cuda"],
        help="Device to use for inference (default: auto-detect CUDA)"
    )
    parser.add_argument(
        "-m", "--model", default="base",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: base)"
    )
    parser.add_argument(
        "--compute-type", default=None,
        choices=["int8", "float16", "float32"],
        help="Compute type for model (default: float16 for CUDA, int8 for CPU)"
    )
    parser.add_argument(
        "--min-speakers", type=int, default=None,
        help="Minimum number of speakers (default: auto-detect)"
    )
    parser.add_argument(
        "--max-speakers", type=int, default=None,
        help="Maximum number of speakers (default: auto-detect)"
    )
    parser.add_argument(
        "--no-diarize", action="store_true",
        help="Skip speaker diarization"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress status messages"
    )
    parser.add_argument(
        "-t", "--timestamps", action="store_true",
        help="Include timestamps in output"
    )
    return parser.parse_args()


def transcribe(audio_file, device, model_size, compute_type):
    log_status("Loading WhisperX model...")
    with suppress_output():
        model = whisperx.load_model(model_size, device, compute_type=compute_type)
    log_status("Loading audio...")
    audio = whisperx.load_audio(audio_file)
    log_status("Transcribing...")
    with suppress_output():
        result = model.transcribe(audio)
    return audio, result


def align(audio, result, device):
    log_status("Aligning timestamps...")
    with suppress_output():
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device
        )
        return whisperx.align(result["segments"], model_a, metadata, audio, device)


def diarize(audio, device, hf_token, min_speakers, max_speakers):
    """Run speaker diarization and return diarize_segments."""
    log_status("Running speaker diarization...")
    with suppress_output():
        diarizer = DiarizationPipeline(use_auth_token=hf_token, device=device)
        return diarizer(audio, min_speakers=min_speakers, max_speakers=max_speakers)


def format_output(result, include_speakers=True, include_timestamps=False):
    lines = []
    current_speaker = None
    for segment in result["segments"]:
        if include_speakers:
            speaker = segment.get("speaker", "UNKNOWN")
            if speaker != current_speaker:
                if include_timestamps:
                    start = segment.get("start", 0)
                    timestamp = f" ({start:.1f}s)"
                else:
                    timestamp = ""
                lines.append(f"\n[{speaker}]{timestamp}")
                current_speaker = speaker
        lines.append(segment["text"].strip())
    return "\n".join(lines)


def main():
    global _quiet
    args = parse_args()
    _quiet = args.quiet

    # Suppress library logging in quiet mode
    if _quiet:
        logging.getLogger("whisperx").setLevel(logging.ERROR)
        logging.getLogger("pyannote").setLevel(logging.ERROR)
        logging.getLogger("speechbrain").setLevel(logging.ERROR)

    # Auto-detect device and compute-type if not specified
    device = args.device if args.device else get_default_device()
    compute_type = args.compute_type if args.compute_type else get_default_compute_type(device)
    log_status(f"Using device: {device}, compute type: {compute_type}")

    # Fail-fast: validate HF_TOKEN before any model loading if diarization is enabled
    hf_token = None
    if not args.no_diarize:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            print("ERROR: HF_TOKEN environment variable not set.", file=sys.stderr)
            print("Get a token at: https://huggingface.co/settings/tokens", file=sys.stderr)
            print("Then run: export HF_TOKEN='your_token_here'", file=sys.stderr)
            sys.exit(1)

    if not os.path.exists(args.audio_file):
        print(f"ERROR: Audio file not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)

    audio, result = transcribe(args.audio_file, device, args.model, compute_type)

    if args.no_diarize:
        # No diarization - just align
        result = align(audio, result, device)
    else:
        # Parallelize alignment and diarization
        with ThreadPoolExecutor(max_workers=2) as executor:
            align_future = executor.submit(align, audio, result, device)
            diarize_future = executor.submit(
                diarize, audio, device, hf_token, args.min_speakers, args.max_speakers
            )
            aligned_result = align_future.result()
            diarize_segments = diarize_future.result()

        # Combine results
        result = whisperx.assign_word_speakers(diarize_segments, aligned_result)

    output = format_output(
        result,
        include_speakers=not args.no_diarize,
        include_timestamps=args.timestamps
    )

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        log_status(f"\n--- Saved to {args.output} ---")
    else:
        print(output)


if __name__ == "__main__":
    main()
