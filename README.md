# video2srt

Convert video and audio files to SRT subtitles with short, natural lines — not the paragraph-style blocks most tools produce.

Uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for transcription and [pyannote.audio](https://github.com/pyannote/pyannote-audio) for optional speaker diarization. Subtitles are segmented to look like what you'd see on a movie screen: short lines, timed to speech, split at natural boundaries.

## Features

- **Short, readable subtitles** — 42 chars/line, 2 lines max, split at sentence boundaries and pauses
- **Speaker diarization** — detects speakers and breaks subtitles at speaker changes
- **Batch processing** — pass multiple files or shell globs
- **Anti-hallucination** — VAD pre-filtering, deterministic decoding, and low-confidence word filtering to minimize phantom words
- **GPU accelerated** — CUDA support for both transcription and diarization

## Requirements

- Python 3.12+
- ffmpeg / ffprobe
- CUDA-capable GPU (recommended) or CPU

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

pip install faster-whisper

# For speaker diarization
pip install pyannote.audio
```

The first run downloads the Whisper model (~1.5 GB for `large-v3-turbo`). Diarization models are downloaded from ungated HuggingFace mirrors — no access tokens needed.

## Usage

```bash
# Single file
python video2srt.py movie.mkv

# With speaker diarization
python video2srt.py movie.mkv --diarize

# Batch processing
python video2srt.py ~/videos/*.mkv
python video2srt.py episode1.mkv episode2.mkv episode3.mkv

# Custom output path (single file only)
python video2srt.py movie.mkv -o subtitles.srt

# Specify language (skips auto-detection)
python video2srt.py movie.mkv -l en

# CPU-only transcription
python video2srt.py movie.mkv --device cpu
```

Output SRT files are written next to each input file with a `.srt` extension.

## Options

| Flag | Default | Description |
|---|---|---|
| `-o`, `--output` | `<input>.srt` | Output SRT path (single file only) |
| `--backend` | `whisper` | ASR backend (`whisper` or `parakeet`) |
| `-m`, `--model` | `large-v3-turbo` | Whisper model name |
| `-l`, `--language` | auto-detect | Language code (e.g. `en`, `ja`, `fr`) |
| `--device` | `cuda` | Transcription device (`cuda` or `cpu`) |
| `--diarize` | off | Enable speaker diarization |
| `--diarize-device` | `cuda` | Diarization device (`cuda` or `cpu`) |
| `--max-chars` | `42` | Max characters per subtitle line |
| `--max-lines` | `2` | Max lines per subtitle block |
| `--max-duration` | `3.0` | Max seconds per subtitle block |
| `--pause-threshold` | `0.3` | Pause gap (seconds) that triggers a new block |

## How segmentation works

Words are grouped into subtitle blocks by splitting at (in priority order):

1. Speaker changes (from diarization)
2. Pause gaps (>0.3s by default)
3. Sentence boundaries (`.` `!` `?`)
4. Duration limit (3s)
5. Character limit (42 chars/line, 2 lines)

Post-processing enforces minimum display duration (0.7s) and minimum gap between blocks (80ms) so subtitles don't flash or overlap.

## License

MIT
