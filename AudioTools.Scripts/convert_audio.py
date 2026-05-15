"""
convert_audio.py — Convert audio files to WAV using ffmpeg.
"""
import argparse
import subprocess

import config


def _default_wav_name(input_file: str) -> str:
    if "." in input_file:
        return f"{input_file.rsplit('.', 1)[0]}.wav"
    return f"{input_file}.wav"


def convert_to_wav(
    input_file: str,
    output_file: str = "",
    sample_rate: int = 0,
    ffmpeg_path: str = "",
) -> str:
    """
    Convert an audio file to single-channel WAV at the given sample rate.

    Args:
        input_file:  path to input audio
        output_file: path for output .wav (auto-generated if empty)
        sample_rate: target sample rate in Hz (default from config)
        ffmpeg_path: path to ffmpeg executable (default from config)

    Returns:
        path to the converted .wav file
    """
    target_file = output_file if output_file else _default_wav_name(input_file)
    sr = sample_rate or config.sample_rate()
    ff = ffmpeg_path or config.ffmpeg_path()

    cmd = [ff, "-y", "-i", input_file, "-ar", str(sr), "-ac", "1", target_file]
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
    return target_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert audio to WAV via ffmpeg")
    parser.add_argument("input", help="Input audio file")
    parser.add_argument("-o", "--output", default="", help="Output WAV path")
    parser.add_argument(
        "-sr", "--sample-rate", type=int, default=config.sample_rate(),
        help="Sample rate in Hz (default: %(default)s)"
    )
    parser.add_argument(
        "--ffmpeg-path", default=config.ffmpeg_path(),
        help="ffmpeg executable (default: %(default)s)"
    )
    args = parser.parse_args()

    out = convert_to_wav(args.input, args.output, args.sample_rate, args.ffmpeg_path)
    print(out)
