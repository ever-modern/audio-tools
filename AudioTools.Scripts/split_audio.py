"""
split_audio.py — Split audio into N equal parts, or into fixed-duration chunks.

Functions:
  split_audio(input_file, num_parts, ...)           → equal-length parts
  split_audio_by_duration(input_file, chunk_dur, ...) → fixed-duration chunks
"""
import argparse
import os
import re
import subprocess
import sys

import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _get_duration(input_file: str, ff: str) -> float:
    """Return total duration in seconds."""
    r = subprocess.run(
        [ff, "-i", input_file],
        capture_output=True, timeout=60,
    )
    text = r.stderr.decode("utf-8", errors="replace")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if not m:
        raise RuntimeError(f"Could not read duration from {input_file}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _resolve_prefix(input_file: str, output_prefix: str, suffix: str) -> str:
    """Auto-generate prefix from input filename if not provided."""
    if output_prefix:
        return output_prefix
    stem = os.path.splitext(os.path.basename(input_file))[0]
    return f"{stem}_{suffix}"


def _split_impl(
    input_file: str,
    split_points: list[float],
    output_prefix: str,
    output_dir: str,
    num_parts: int,
    ff: str,
) -> list[str]:
    """Shared implementation: run ffmpeg segment muxer and collect outputs."""
    out_dir = output_dir or os.path.dirname(input_file) or "."
    os.makedirs(out_dir, exist_ok=True)

    out_pattern = os.path.join(out_dir, f"{output_prefix}_%03d.wav")
    times_str = ",".join(f"{t:.3f}" for t in split_points)

    cmd = [
        ff, "-y", "-i", input_file,
        "-f", "segment",
        "-segment_times", times_str,
        "-reset_timestamps", "1",
        out_pattern,
    ]

    print(f"Segment times: {times_str}")
    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg split failed:\n{err}")

    # Collect output files
    outputs = sorted(
        os.path.join(out_dir, f)
        for f in os.listdir(out_dir)
        if f.startswith(output_prefix) and f.endswith(".wav")
    )

    if not outputs:
        raise RuntimeError("No output files created — split may have failed")

    for i, p in enumerate(outputs):
        sz = os.path.getsize(p) / (1024 * 1024)
        print(f"  [{i + 1}/{num_parts}] {os.path.basename(p)}  ({sz:.1f} MB)")

    return outputs


# ───────────────────────────────────────────────────────────────────────
# Public functions
# ───────────────────────────────────────────────────────────────────────


def split_audio(
    input_file: str,
    num_parts: int = 2,
    output_prefix: str = "",
    output_dir: str = "",
    ffmpeg_path: str = "",
) -> list[str]:
    """
    Split an audio file into *num_parts* equal-length files.

    Args:
        input_file:    path to input audio
        num_parts:     number of equal-length parts (default: 2)
        output_prefix: base name for output files (auto from input if empty)
        output_dir:    directory for output files (same as input if empty)
        ffmpeg_path:   path to ffmpeg executable (default from config)

    Returns:
        list of paths to the created part files
    """
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if num_parts < 1:
        raise ValueError("num_parts must be >= 1")
    if num_parts == 1:
        return [input_file]

    ff = ffmpeg_path or config.ffmpeg_path()
    total = _get_duration(input_file, ff)
    seg_dur = total / num_parts

    print(f"Input: {os.path.basename(input_file)}  ({total:.1f}s)")
    print(f"Splitting into {num_parts} parts of ~{seg_dur:.1f}s each")

    prefix = _resolve_prefix(input_file, output_prefix, "part")
    split_points = [seg_dur * i for i in range(1, num_parts)]

    return _split_impl(input_file, split_points, prefix, output_dir, num_parts, ff)


def split_audio_by_duration(
    input_file: str,
    chunk_duration: float = 6.0,
    output_prefix: str = "",
    output_dir: str = "",
    ffmpeg_path: str = "",
) -> list[str]:
    """
    Split an audio file into fixed-duration chunks.

    The last chunk may be shorter than *chunk_duration*.

    Args:
        input_file:     path to input audio
        chunk_duration: target chunk length in seconds (default: 30.0)
        output_prefix:  base name for output files (auto from input if empty)
        output_dir:     directory for output files (same as input if empty)
        ffmpeg_path:    path to ffmpeg executable (default from config)

    Returns:
        list of paths to the created chunk files
    """
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if chunk_duration <= 0:
        raise ValueError("chunk_duration must be > 0")

    ff = ffmpeg_path or config.ffmpeg_path()
    total = _get_duration(input_file, ff)
    num_chunks = max(1, int(total / chunk_duration) + (1 if total % chunk_duration > 0.01 else 0))

    print(f"Input: {os.path.basename(input_file)}  ({total:.1f}s)")
    print(f"Splitting into ~{chunk_duration}s chunks = {num_chunks} file(s)")

    prefix = _resolve_prefix(input_file, output_prefix, f"chunk{int(chunk_duration)}s")
    split_points = [chunk_duration * i for i in range(1, num_chunks)]

    return _split_impl(input_file, split_points, prefix, output_dir, num_chunks, ff)


# ───────────────────────────────────────────────────────────────────────
# CLI
# ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split an audio file — by number of parts or by chunk duration"
    )
    parser.add_argument("input", help="Input audio file")
    parser.add_argument(
        "--ffmpeg-path", default=config.ffmpeg_path(),
        help="ffmpeg executable (default: %(default)s)"
    )

    sub = parser.add_subparsers(dest="mode", required=True)

    # ── split by count ──────────────────────────────────────────────────
    sp = sub.add_parser("parts", help="Split into N equal-length parts")
    sp.add_argument(
        "-n", "--num-parts", type=int, default=2,
        help="Number of equal-length parts (default: %(default)s)"
    )
    sp.add_argument("-p", "--prefix", default="", help="Output filename prefix")
    sp.add_argument("-o", "--output-dir", default="", help="Output directory")

    # ── split by duration ───────────────────────────────────────────────
    sd = sub.add_parser("chunks", help="Split into fixed-duration chunks")
    sd.add_argument(
        "-d", "--chunk-duration", type=float, default=30.0,
        help="Target chunk length in seconds (default: %(default)s)"
    )
    sd.add_argument("-p", "--prefix", default="", help="Output filename prefix")
    sd.add_argument("-o", "--output-dir", default="", help="Output directory")

    args = parser.parse_args()

    if args.mode == "parts":
        out = split_audio(
            args.input, args.num_parts, args.prefix, args.output_dir, args.ffmpeg_path,
        )
    else:
        out = split_audio_by_duration(
            args.input, args.chunk_duration, args.prefix, args.output_dir, args.ffmpeg_path,
        )

    for p in out:
        print(p)
