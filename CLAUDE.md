# video2srt

CLI tool that converts video/audio to SRT subtitles with short, natural lines and speaker-aware segmentation.

## Architecture

Single-file script (`video2srt.py`) with four stages:

1. **Audio extraction** — ffmpeg demux to 16kHz mono WAV (when needed for diarization or parakeet)
2. **Transcription** — word-level timestamps via faster-whisper (default) or NeMo Parakeet
3. **Diarization** — optional speaker detection via pyannote.audio
4. **Segmentation** — custom algorithm that breaks words into short subtitle blocks

## Environment

- **System deps**: ffmpeg, ffprobe
- `faster-whisper` — Whisper transcription (uses ctranslate2)
- `pyannote.audio` — speaker diarization

### CUDA / GPU Notes

- **`nvidia-cublas-cu12` 12.8.x has a broken `cublasSgemmStridedBatched`** — all batched GEMM ops fail, both float16 and float32. Affects any model using multi-head attention. This is a bug in the cuBLAS library bundled with PyTorch's cu128 wheels, not the driver.
- **Fix**: use PyTorch built against CUDA 12.6 (`cu126`) or 12.4 (`cu124`). Install with: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126`
- torch and torchaudio must use the same CUDA version — mismatched versions cause a `RuntimeError` at import time.

## Pyannote Diarization Setup

Uses ungated HuggingFace mirror (`fatymatariq/speaker-diarization-3.1`) to avoid pyannote's gated model access forms. The PLDA download is monkey-patched out at init time since `AgglomerativeClustering` doesn't use it.

## Segmentation Algorithm

Breaks word-level timestamps into subtitle blocks by splitting at (in priority order):
1. Speaker changes (from diarization)
2. Pause gaps (default >0.3s)
3. Sentence boundaries (`.` `!` `?`)
4. Duration limit (default 3s)
5. Character limit (default 42 chars/line, 2 lines max)

Post-processing enforces minimum display duration (0.7s) and minimum gap between blocks (80ms).
