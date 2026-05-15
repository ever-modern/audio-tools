"""
voice_separator.py — UVR5 vocal separation.
"""
import argparse
import os
import sys
import torch

import config


def _default_vocal_output(input_file: str) -> str:
    if "." in input_file:
        return f"{input_file.rsplit('.', 1)[0]}_vocal.wav"
    return f"{input_file}_vocal.wav"


def separate_vocals(
    input_file: str,
    output_vocals_file: str = "",
    output_instrumental_file: str = "",
    model_name: str = "",
    storage_root: str = "",
) -> str:
    """
    Separate vocals and instrumental from an audio file using UVR5.

    Args:
        input_file:               path to input audio
        output_vocals_file:       path for vocal output (auto if empty)
        output_instrumental_file: path for instrumental output (auto if empty)
        model_name:               UVR5 model name (default from config)
        storage_root:             override config value

    Returns:
        path to the vocal output file
    """
    root = storage_root or config.storage_root()
    model = model_name or config.voice_separator_model()

    python_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, python_dir)
    sys.path.insert(0, root)
    os.chdir(python_dir)

    config.apply_env()

    from infer.modules.uvr5.vr import AudioPre

    model_path = os.path.join(root, "assets", "uvr5_weights", f"{model}.pth")
    device = config.resolve_device()
    is_half = device.startswith("cuda")
    sep = AudioPre(10, model_path, device, is_half)

    vocal_target = output_vocals_file if output_vocals_file else _default_vocal_output(input_file)
    instrumental_target = (
        output_instrumental_file
        if output_instrumental_file
        else vocal_target.replace("_vocal.wav", "_instrumental.wav")
    )

    sep._path_audio_(
        input_file,
        vocal_root=os.path.dirname(vocal_target),
        ins_root=os.path.dirname(instrumental_target),
        format="wav",
    )

    return vocal_target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UVR5 vocal separation")
    parser.add_argument("input", help="Input audio file")
    parser.add_argument("-v", "--vocals-output", default="", help="Vocal output path")
    parser.add_argument(
        "-i", "--instrumental-output", default="",
        help="Instrumental output path"
    )
    parser.add_argument(
        "-m", "--model-name", default=config.voice_separator_model(),
        help="UVR5 model name (default: %(default)s)"
    )
    parser.add_argument(
        "--storage-root", default=config.storage_root(),
        help=f"Override storage root (default: %(default)s)"
    )
    args = parser.parse_args()

    out = separate_vocals(
        args.input,
        args.vocals_output,
        args.instrumental_output,
        args.model_name,
        args.storage_root,
    )
    print(out)
