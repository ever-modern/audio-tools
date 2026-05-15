"""
silence_remover.py — Remove / trim silence from audio files using ffmpeg.

Features:
  - trim_middle=False → only leading/trailing silence removed (atrim)
  - trim_middle=True  → all silence periods removed throughout (aselect + concat)
"""
import argparse
import math
import os
import re
import subprocess
import sys

import config

# Windows console fix for Unicode filenames in print()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _default_output(input_file: str) -> str:
    if "." in input_file:
        base, ext = input_file.rsplit(".", 1)
        return f"{base}_trimmed.{ext}"
    return f"{input_file}_trimmed"


def _parse_silence(text: str) -> tuple[list[float], list[float], float | None]:
    """Return (silence_ends, silence_starts, total_duration) from ffmpeg stderr."""
    ends = [float(m) for m in re.findall(r"silence_end: ([\d.]+)", text)]
    starts = [float(m) for m in re.findall(r"silence_start: ([\d.]+)", text)]
    total = None
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if m:
        total = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return ends, starts, total


def _detect_silence(
    input_file: str, threshold: str, min_duration: float, ff: str
) -> tuple[list[float], list[float], float | None]:
    """Run silencedetect and return parsed results."""
    cmd = [
        ff, "-i", input_file,
        "-af", f"silencedetect=noise={threshold}:d={min_duration}",
        "-f", "null", "nul",
    ]
    print(f"Detecting: silencedetect noise={threshold} d={min_duration}s")
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg silencedetect failed:\n{err}")
    text = r.stderr.decode("utf-8", errors="replace")
    return _parse_silence(text)


def _build_aselect_expr(segments: list[tuple[float, float]]) -> str:
    """Build aselect expression keeping only given [start, end) segments."""
    parts = [f"between(t,{s:.4f},{e:.4f})" for s, e in segments]
    return "+".join(parts)


def remove_silence(
    input_file: str,
    output_file: str = "",
    threshold: str = "",
    min_duration: float = 0.0,
    padding: float = 0.0,
    trim_middle: bool = True,
    ffmpeg_path: str = "",
) -> str:
    """
    Remove silence from audio using ffmpeg.

    Two modes:
      trim_middle=False — only leading/trailing silence trimmed (atrim).
      trim_middle=True  — all silence periods removed throughout (aselect).

    Args:
        input_file:   path to input audio
        output_file:  path for output (auto-generated if empty)
        threshold:    silence threshold in dB, e.g. "-50dB" (default from config)
        min_duration: minimum silence duration in seconds (default from config)
        padding:      seconds of silence to re-add at end (default from config)
        trim_middle:  if True, remove silence throughout the file (default: True)
        ffmpeg_path:  path to ffmpeg executable (default from config)

    Returns:
        path to the trimmed output file
    """
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    target_file = output_file if output_file else _default_output(input_file)
    thresh = threshold or config.silence_threshold()
    dur = min_duration or config.silence_min_duration()
    pad = padding if padding is not None else config.silence_padding()
    ff = ffmpeg_path or config.ffmpeg_path()

    # ── Step 1: Detect silence ──────────────────────────────────────────
    ends, starts, total_dur = _detect_silence(input_file, thresh, dur, ff)

    if not starts or not ends:
        print("No silence detected — copying input as-is")
        if target_file != input_file:
            import shutil
            shutil.copy2(input_file, target_file)
        return target_file

    # ── Step 2: Build audio (non-silence) segments ──────────────────────
    # Silence periods are pairs of (silence_start[i], silence_end[i]).
    # Audio segments live in between.
    audio_segments: list[tuple[float, float]] = []

    # Leading audio before first silence
    if starts[0] > 0.5:
        audio_segments.append((0.0, starts[0]))
    else:
        # File starts with silence — use silence_end as audio start
        pass  # first segment will be after first silence

    # Middle segments: after each silence_end, before next silence_start
    for i in range(len(ends)):
        seg_start = ends[i]
        seg_end = starts[i + 1] if i + 1 < len(starts) else (total_dur or seg_start + 1)
        if seg_end - seg_start > 0.01:  # skip zero-length
            audio_segments.append((seg_start, seg_end))

    if total_dur and audio_segments:
        # Ensure last segment doesn't exceed total duration
        last = audio_segments[-1]
        if last[1] > total_dur:
            audio_segments[-1] = (last[0], total_dur)

    if not audio_segments:
        print("No non-silence audio found — copying as-is")
        if target_file != input_file:
            import shutil
            shutil.copy2(input_file, target_file)
        return target_file

    # ── Step 3: Apply trim ──────────────────────────────────────────────
    if not trim_middle:
        # ── Edge-only trim (atrim) ──────────────────────────────────────
        trim_start = audio_segments[0][0]
        trim_end = audio_segments[-1][1]
        filter_parts = [f"atrim=start={trim_start}:end={trim_end}"]
        print(f"Edge trim: first audio {trim_start:.1f}s, last audio {trim_end:.1f}s, "
              f"keeping {trim_end - trim_start:.1f}s")
    else:
        # ── Full silence removal (aselect) ──────────────────────────────
        expr = _build_aselect_expr(audio_segments)
        kept = sum(e - s for s, e in audio_segments)
        print(f"Full trim: {len(audio_segments)} audio segments, "
              f"keeping {kept:.1f}s of content")
        filter_parts = [f"aselect='{expr}'", "asetpts=N/SR/TB"]

    if pad > 0:
        filter_parts.append(f"apad=pad_dur={pad}")

    filter_str = ",".join(filter_parts)
    cmd = [ff, "-y", "-i", input_file, "-af", filter_str, target_file]

    print(f"Running: ffmpeg -i {os.path.basename(input_file)} ...")
    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg trim failed:\n{err}")

    if not os.path.isfile(target_file):
        raise RuntimeError(f"ffmpeg exited ok but output file not created: {target_file}")

    size = os.path.getsize(target_file) / (1024 * 1024)
    print(f"Trimmed: {target_file}  ({size:.1f} MB)")
    return target_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Remove / trim silence from audio via ffmpeg"
    )
    parser.add_argument("input", help="Input audio file")
    parser.add_argument("-o", "--output", default="", help="Output file path")
    parser.add_argument(
        "-t", "--threshold", default=config.silence_threshold(),
        help="Silence threshold in dB (default: %(default)s)"
    )
    parser.add_argument(
        "-d", "--min-duration", type=float, default=config.silence_min_duration(),
        help="Minimum silence duration in seconds (default: %(default)s)"
    )
    parser.add_argument(
        "-p", "--padding", type=float, default=config.silence_padding(),
        help="Seconds of silence to re-add at end (default: %(default)s)"
    )
    parser.add_argument(
        "--trim-edges-only", action="store_true",
        help="Only trim leading/trailing silence (default: remove all silence)"
    )
    parser.add_argument(
        "--ffmpeg-path", default=config.ffmpeg_path(),
        help="ffmpeg executable (default: %(default)s)"
    )
    args = parser.parse_args()

    out = remove_silence(
        args.input,
        args.output,
        args.threshold,
        args.min_duration,
        args.padding,
        trim_middle=not args.trim_edges_only,
        ffmpeg_path=args.ffmpeg_path,
    )
    print(out)
