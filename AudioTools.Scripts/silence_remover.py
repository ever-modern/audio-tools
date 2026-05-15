"""
silence_remover.py — Remove / trim silence from audio files using ffmpeg.
"""
import argparse
import os
import subprocess

import config


def _default_output(input_file: str) -> str:
    if "." in input_file:
        return f"{input_file.rsplit('.', 1)[0]}_trimmed{input_file[input_file.rfind('.'):]}"
    return f"{input_file}_trimmed"


def remove_silence(
    input_file: str,
    output_file: str = "",
    threshold: str = "",
    min_duration: float = 0.0,
    padding: float = 0.0,
    trim_middle: bool = False,
    ffmpeg_path: str = "",
) -> str:
    """
    Remove leading/trailing (and optionally mid-file) silence via ffmpeg.

    Uses the ffmpeg ``silenceremove`` audio filter.

    Args:
        input_file:   path to input audio
        output_file:  path for output (auto-generated if empty)
        threshold:    silence threshold in dB, e.g. "-50dB" (default from config)
        min_duration: minimum silence duration in seconds (default from config)
        padding:      seconds of silence to re-add at start/end (default from config)
        trim_middle:  if True, also remove silence throughout the file (stop_periods=-1)
        ffmpeg_path:  path to ffmpeg executable (default from config)

    Returns:
        path to the trimmed output file
    """
    target_file = output_file if output_file else _default_output(input_file)
    thresh = threshold or config.silence_threshold()
    dur = min_duration or config.silence_min_duration()
    pad = padding if padding is not None else config.silence_padding()
    ff = ffmpeg_path or config.ffmpeg_path()

    # Build silenceremove filter string
    stop_periods = "-1" if trim_middle else "1"

    pad_filter = ""
    if pad > 0:
        pad_filter = f",adelay=delays={int(pad * 1000)}|{int(pad * 1000)}"

    filter_str = (
        f"silenceremove="
        f"start_periods=1:start_duration={dur}:start_threshold={thresh}:"
        f"detection=peak:"
        f"stop_periods={stop_periods}:stop_duration={dur}:stop_threshold={thresh}"
        f"{pad_filter}"
    )

    cmd = [
        ff, "-y",
        "-i", input_file,
        "-af", filter_str,
        target_file,
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        msg = result.stderr or result.stdout or "unknown error"
        raise RuntimeError(f"ffmpeg silence removal failed: {msg}")

    print(f"Trimmed: {target_file}")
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
        help="Seconds of silence to re-add at start/end (default: %(default)s)"
    )
    parser.add_argument(
        "--trim-middle", action="store_true",
        help="Also remove silence throughout the file (not just start/end)"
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
        args.trim_middle,
        args.ffmpeg_path,
    )
    print(out)
