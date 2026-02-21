#!/usr/bin/env python3
"""Convert video/audio to SRT subtitles with short, natural lines."""

import argparse
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS_PER_LINE = 42
MAX_LINES = 2
MAX_BLOCK_DURATION = 3.0
PAUSE_THRESHOLD = 0.3
MIN_DISPLAY_DURATION = 0.7
MIN_GAP = 0.08

WHISPER_DEFAULT_MODEL = "large-v3-turbo"
PARAKEET_DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v2"


WORD_PROBABILITY_THRESHOLD = 0.2

@dataclass
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0
    speaker: str | None = None


# -- Audio helpers --


def extract_audio(input_path):
    """Extract audio to temp 16kHz mono WAV using ffmpeg."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    subprocess.run(
        ["ffmpeg", "-i", str(input_path), "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", "-y", tmp.name],
        capture_output=True, check=True,
    )
    return Path(tmp.name)


def get_duration(file_path):
    """Get media duration in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(file_path)],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


# -- Transcription backends --


def load_whisper_model(model_size, device):
    from faster_whisper import WhisperModel

    print("Loading Whisper model...")
    return WhisperModel(model_size, device=device, compute_type="float16")


def transcribe_whisper(model, file_path, language):
    segments, info = model.transcribe(
        str(file_path),
        word_timestamps=True,
        beam_size=5,
        language=language,
        vad_filter=True,
        condition_on_previous_text=False,
        hallucination_silence_threshold=0.5,
        # Disable threshold-based temperature fallback — VAD handles silence,
        # and re-decoding at higher temps causes hallucinated words.
        no_speech_threshold=None,
        log_prob_threshold=None,
        temperature=0.0,
    )

    words = []
    dropped = 0
    for segment in segments:
        elapsed = segment.end
        print(f"\r  [{int(elapsed // 60):02d}:{int(elapsed % 60):02d}] transcribing...",
              end="", flush=True)
        if not segment.words:
            continue
        for w in segment.words:
            if w.probability < WORD_PROBABILITY_THRESHOLD:
                dropped += 1
                continue
            words.append(Word(
                text=w.word.strip(), start=w.start, end=w.end,
                probability=w.probability,
            ))

    print()
    if dropped:
        print(f"  Filtered {dropped} low-confidence words (p < {WORD_PROBABILITY_THRESHOLD})")
    return words, info.language, info.language_probability, info.duration


def load_parakeet_model(model_name, device):
    import nemo.collections.asr as nemo_asr

    print("Loading Parakeet model...")
    model = nemo_asr.models.ASRModel.from_pretrained(model_name)
    if device == "cuda":
        model = model.cuda()
    return model


def transcribe_parakeet(model, file_path, audio_path):
    output = model.transcribe([str(audio_path)], timestamps=True)

    word_stamps = output[0].timestamp["word"]
    words = []
    for stamp in word_stamps:
        text = stamp["word"] if "word" in stamp else stamp["char"]
        if "start_offset" in stamp:
            start, end = stamp["start_offset"], stamp["end_offset"]
        else:
            start, end = stamp["start"], stamp["end"]
        words.append(Word(text=text.strip(), start=start, end=end))

    duration = get_duration(str(file_path))
    return words, "en", 1.0, duration


# -- Speaker diarization --


def load_diarize_pipeline(device):
    """Load pyannote speaker diarization pipeline (ungated mirror)."""
    from pyannote.audio import Pipeline
    import pyannote.audio.pipelines.speaker_diarization as sd_module

    print("Loading diarization pipeline...")

    # Bypass gated PLDA download — only needed for VBxClustering,
    # and the mirror config uses AgglomerativeClustering.
    original_get_plda = sd_module.get_plda
    sd_module.get_plda = lambda *args, **kwargs: None
    try:
        pipeline = Pipeline.from_pretrained(
            "fatymatariq/speaker-diarization-3.1",
        )
    finally:
        sd_module.get_plda = original_get_plda
    if device == "cuda":
        import torch
        pipeline.to(torch.device("cuda"))

    return pipeline


def diarize(pipeline, audio_path):
    """Run speaker diarization on audio file."""
    print("  Running speaker diarization...")
    result = pipeline(str(audio_path))

    # Use exclusive diarization (no overlapping speech) — better for subtitles
    annotation = result.exclusive_speaker_diarization

    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({"start": turn.start, "end": turn.end, "speaker": speaker})

    speakers = {t["speaker"] for t in turns}
    print(f"  Found {len(speakers)} speakers")
    return turns


def assign_speakers(words, turns):
    """Assign speaker labels to words based on diarization turns."""
    turn_idx = 0
    for word in words:
        word_mid = (word.start + word.end) / 2
        # Advance turn index to keep pace with word timestamps
        while turn_idx < len(turns) and turns[turn_idx]["end"] < word_mid:
            turn_idx += 1
        if turn_idx < len(turns) and turns[turn_idx]["start"] <= word_mid:
            word.speaker = turns[turn_idx]["speaker"]
    return words


# -- Subtitle segmentation --


def ends_sentence(text):
    return text.rstrip().endswith((".", "!", "?"))


def segment_into_subtitles(words, max_chars, max_lines, max_duration, pause_threshold):
    if not words:
        return []

    subtitles = []
    block_words = []
    current_line = ""
    lines = []
    block_start = None
    block_speaker = None

    def finalize():
        nonlocal block_words, current_line, lines, block_start, block_speaker
        if current_line:
            lines.append(current_line)
        if lines and block_words:
            subtitles.append({
                "start": block_start,
                "end": block_words[-1].end,
                "text": "\n".join(lines),
                "speaker": block_speaker,
            })
        block_words = []
        current_line = ""
        lines = []
        block_start = None
        block_speaker = None

    for w in words:
        # Break on speaker change
        if block_words and w.speaker and block_speaker and w.speaker != block_speaker:
            finalize()

        # Break on pause gap
        if block_words and (w.start - block_words[-1].end) > pause_threshold:
            finalize()

        # Break after sentence-ending punctuation
        if block_words and ends_sentence(block_words[-1].text):
            finalize()

        # Break if block duration exceeded
        if block_start is not None and (w.end - block_start) > max_duration:
            finalize()

        # Try fitting word on current line
        test_line = f"{current_line} {w.text}".strip() if current_line else w.text

        if len(test_line) > max_chars:
            if len(lines) < max_lines - 1:
                lines.append(current_line)
                current_line = w.text
            else:
                finalize()
                current_line = w.text
        else:
            current_line = test_line

        if block_start is None:
            block_start = w.start
            block_speaker = w.speaker
        block_words.append(w)

    finalize()
    return subtitles


# -- Timing and formatting --


def fix_timing(subtitles, min_display, min_gap):
    """Enforce minimum display duration and gaps between subtitles."""
    for i, sub in enumerate(subtitles):
        if sub["end"] - sub["start"] < min_display:
            sub["end"] = sub["start"] + min_display

        if i + 1 < len(subtitles):
            gap = subtitles[i + 1]["start"] - sub["end"]
            if gap < min_gap:
                sub["end"] = subtitles[i + 1]["start"] - min_gap

    return subtitles


def format_timestamp(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_srt(subtitles):
    blocks = []
    for i, sub in enumerate(subtitles, 1):
        blocks.append(
            f"{i}\n"
            f"{format_timestamp(sub['start'])} --> {format_timestamp(sub['end'])}\n"
            f"{sub['text']}"
        )
    return "\n\n".join(blocks) + "\n"


# -- CLI --


def process_file(input_path, output_path, asr_model, diarize_pipeline, args):
    """Transcribe and subtitle a single file."""
    audio_path = None
    needs_audio = args.backend == "parakeet" or args.diarize

    try:
        if needs_audio:
            print("  Extracting audio...")
            audio_path = extract_audio(input_path)

        if args.backend == "whisper":
            words, lang, lang_prob, duration = transcribe_whisper(
                asr_model, input_path, args.language,
            )
        else:
            words, lang, lang_prob, duration = transcribe_parakeet(
                asr_model, input_path, audio_path,
            )

        print(f"  Language: {lang} ({lang_prob:.0%}) | Duration: {duration:.1f}s")

        if diarize_pipeline:
            turns = diarize(diarize_pipeline, audio_path)
            words = assign_speakers(words, turns)

        subtitles = segment_into_subtitles(
            words, args.max_chars, args.max_lines, args.max_duration, args.pause_threshold,
        )
        subtitles = fix_timing(subtitles, MIN_DISPLAY_DURATION, MIN_GAP)

        srt_content = format_srt(subtitles)
        output_path.write_text(srt_content, encoding="utf-8")
        print(f"  Wrote {len(subtitles)} subtitles to {output_path}")

    finally:
        if audio_path:
            audio_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Convert video/audio to SRT subtitles with short, natural lines.",
    )
    parser.add_argument("inputs", nargs="+", help="Input video or audio files")
    parser.add_argument("-o", "--output",
                        help="Output SRT file (only valid with a single input)")
    parser.add_argument("--backend", choices=["whisper", "parakeet"], default="whisper",
                        help="ASR backend (default: whisper)")
    parser.add_argument("-m", "--model", default=None,
                        help="Model name (default: large-v3-turbo for whisper,"
                             " nvidia/parakeet-tdt-0.6b-v2 for parakeet)")
    parser.add_argument("-l", "--language", default=None,
                        help="Language code, e.g. 'en' (default: auto-detect, whisper only)")
    parser.add_argument("--device", default="cuda",
                        help="Device: cuda or cpu (default: cuda)")
    parser.add_argument("--diarize", action="store_true",
                        help="Enable speaker diarization (requires pyannote.audio)")
    parser.add_argument("--diarize-device", default="cuda",
                        help="Device for diarization: cuda or cpu (default: cuda)")
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS_PER_LINE,
                        help=f"Max characters per subtitle line (default: {MAX_CHARS_PER_LINE})")
    parser.add_argument("--max-lines", type=int, default=MAX_LINES,
                        help=f"Max lines per subtitle block (default: {MAX_LINES})")
    parser.add_argument("--max-duration", type=float, default=MAX_BLOCK_DURATION,
                        help=f"Max seconds per subtitle block (default: {MAX_BLOCK_DURATION})")
    parser.add_argument("--pause-threshold", type=float, default=PAUSE_THRESHOLD,
                        help=f"Pause gap (seconds) that triggers a new block (default: {PAUSE_THRESHOLD})")

    args = parser.parse_args()

    input_paths = [Path(p) for p in args.inputs]
    missing = [p for p in input_paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"Error: {p} not found", file=sys.stderr)
        sys.exit(1)

    if args.output and len(input_paths) > 1:
        print("Error: -o/--output cannot be used with multiple input files", file=sys.stderr)
        sys.exit(1)

    if args.model is None:
        args.model = PARAKEET_DEFAULT_MODEL if args.backend == "parakeet" else WHISPER_DEFAULT_MODEL

    # Load models once
    print(f"Backend: {args.backend} | Model: {args.model} | Device: {args.device}")

    if args.backend == "whisper":
        asr_model = load_whisper_model(args.model, args.device)
    else:
        asr_model = load_parakeet_model(args.model, args.device)

    diarize_pipeline = None
    if args.diarize:
        diarize_pipeline = load_diarize_pipeline(args.diarize_device)

    # Process each file
    for i, input_path in enumerate(input_paths):
        if len(input_paths) > 1:
            print(f"\n[{i + 1}/{len(input_paths)}] {input_path.name}")
        else:
            print(f"\nProcessing: {input_path.name}")

        output_path = Path(args.output) if args.output else input_path.with_suffix(".srt")
        process_file(input_path, output_path, asr_model, diarize_pipeline, args)


if __name__ == "__main__":
    main()
