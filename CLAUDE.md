# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Audio transcription tool using WhisperX for speech-to-text and pyannote for speaker diarization. Single-script Python project that processes audio files and outputs speaker-labeled transcriptions.

## Running the Script

```bash
# Install dependencies
pip install -r requirements.txt

# Set HuggingFace token (required for pyannote speaker diarization)
export HF_TOKEN='your_token_here'

# Basic usage (outputs to stdout)
python3 transcribe.py audio.m4a

# Save to file
python3 transcribe.py audio.m4a -o transcript.txt

# Use GPU and larger model
python3 transcribe.py audio.m4a -d cuda -m large-v3

# Specify speaker count
python3 transcribe.py audio.m4a --min-speakers 2 --max-speakers 4

# Skip diarization (transcription only)
python3 transcribe.py audio.m4a --no-diarize

# Quiet mode (suppress all status messages and warnings)
python3 transcribe.py audio.m4a --quiet

# Include timestamps in output
python3 transcribe.py audio.m4a --timestamps

# Combine options
python3 transcribe.py audio.m4a -q -t -o transcript.txt
```

## CLI Options

| Option | Description |
|--------|-------------|
| `audio_file` | Path to audio file (required) |
| `-o, --output` | Output file (default: stdout) |
| `-d, --device` | `cpu` or `cuda` (default: auto-detect) |
| `-m, --model` | Model size: tiny, base, small, medium, large-v2, large-v3 (default: base) |
| `--compute-type` | int8, float16, float32 (default: float16 for CUDA, int8 for CPU) |
| `--min-speakers` | Minimum speakers (default: auto-detect) |
| `--max-speakers` | Maximum speakers (default: auto-detect) |
| `--no-diarize` | Skip speaker diarization |
| `-q, --quiet` | Suppress status messages and warnings |
| `-t, --timestamps` | Include timestamps in speaker labels |

## Dependencies

See `requirements.txt`. Key packages:
- `whisperx` - Speech recognition and alignment
- `torch` - PyTorch (2.6+ requires the torch.load monkey-patch in the script)
- `pyannote.audio` - Speaker diarization (requires HuggingFace token with model access)

## Architecture

The script follows a linear pipeline:
1. Load WhisperX model (base, int8 quantized) and transcribe audio
2. Align transcription to word-level timestamps
3. Run speaker diarization to identify speakers
4. Output formatted transcription with speaker labels

## Environment Variables

- `HF_TOKEN`: HuggingFace API token (required for speaker diarization)
