# Transcribe

Audio transcription tool using [WhisperX](https://github.com/m-bain/whisperX) for speech-to-text and [pyannote](https://github.com/pyannote/pyannote-audio) for speaker diarization.

## Features

- Fast, accurate speech-to-text transcription
- Speaker diarization (identifies who said what)
- Word-level timestamp alignment
- GPU acceleration support
- Multiple Whisper model sizes

## Installation

```bash
pip install -r requirements.txt
```

## Setup

Speaker diarization requires a HuggingFace token with access to pyannote models:

1. Create a token at https://huggingface.co/settings/tokens
2. Accept the model terms at https://huggingface.co/pyannote/speaker-diarization-3.1
3. Set the environment variable:

```bash
export HF_TOKEN='your_token_here'
```

## Usage

```bash
# Basic usage (outputs to stdout)
python3 transcribe.py audio.m4a

# Save to file
python3 transcribe.py audio.m4a -o transcript.txt

# Use GPU with larger model
python3 transcribe.py audio.m4a -d cuda -m large-v3

# Specify speaker count
python3 transcribe.py audio.m4a --min-speakers 2 --max-speakers 4

# Skip diarization (transcription only)
python3 transcribe.py audio.m4a --no-diarize

# Quiet mode with timestamps
python3 transcribe.py audio.m4a -q -t -o transcript.txt
```

## Options

| Option | Description |
|--------|-------------|
| `audio_file` | Path to audio file (required) |
| `-o, --output` | Output file (default: stdout) |
| `-d, --device` | `cpu` or `cuda` (default: auto-detect) |
| `-m, --model` | Model size: tiny, base, small, medium, large-v2, large-v3 (default: base) |
| `--compute-type` | int8, float16, float32 (default: float16 for CUDA, int8 for CPU) |
| `--min-speakers` | Minimum number of speakers |
| `--max-speakers` | Maximum number of speakers |
| `--no-diarize` | Skip speaker diarization |
| `-q, --quiet` | Suppress status messages |
| `-t, --timestamps` | Include timestamps in output |

## Output Format

```
[SPEAKER_00]
Hello, how are you today?

[SPEAKER_01] (2.5s)
I'm doing well, thanks for asking.
```

## License

MIT
