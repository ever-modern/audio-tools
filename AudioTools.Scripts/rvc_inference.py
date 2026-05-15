"""
rvc_inference.py — RVC voice conversion inference.
"""
import argparse
import os
import sys

import config


def run_inference(
    input_wav: str,
    model_name: str,
    f0_key: int = 0,
    output_wav: str | None = None,
    f0_method: str = "",
    index_rate: float = 0.0,
    index_path: str = "",
    storage_root: str = "",
) -> None:
    """
    Re-voice an input WAV using a trained RVC model.

    Args:
        input_wav:   path to clean vocals (wav)
        output_wav:  where to save the result
        model_name:  .pth model name (without extension)
        f0_key:      pitch shift in semitones (-12..12)
        f0_method:   F0 extraction method (default from config)
        index_rate:  index influence strength 0..1 (default from config)
        index_path:  path to index file (empty = no index)
        storage_root: override config value
    """
    root = storage_root or config.storage_root()
    python_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, python_dir)
    sys.path.insert(0, root)
    os.chdir(python_dir)

    index_path = index_path or os.path.join(root, f"{model_name}.index")

    if output_wav is None:
        base, _ = os.path.splitext(os.path.basename(input_wav))
        output_wav = os.path.join(os.path.dirname(input_wav), f"{base}_revoiced_by_{model_name}.wav")

    config.apply_env()

    from configs.config import Config
    from infer.modules.vc.modules import VC
    from scipy.io import wavfile

    cfg = Config()
    vc = VC(cfg)
    vc.get_vc(f"{model_name}.pth")

    _, wav_opt = vc.vc_single(
        0,
        input_wav,
        f0_key,
        config.defaults("slice_db"),                     # slice_db
        f0_method or config.inference_f0_method(),
        index_path,
        None,                                            # index_info
        index_rate or config.inference_index_rate(),
        config.defaults("filter_radius", 3),             # filter_radius
        0,                                               # resample_sr
        config.defaults("rms_mix_rate", 1.0),            # rms_mix_rate
        config.defaults("protect", 0.33),                # protect
    )

    if wav_opt is not None:
        wavfile.write(output_wav, wav_opt[0], wav_opt[1])
    else:
        raise RuntimeError("Model returned no audio")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RVC voice conversion inference")
    parser.add_argument("input_wav", help="Input vocal WAV")
    parser.add_argument("-o", "--output-wav", required=True, help="Output WAV path")
    parser.add_argument(
        "-m", "--model-name", default=config.inference_model(),
        help="Model name (without .pth) (default: %(default)s)"
    )
    parser.add_argument(
        "-k", "--f0-key", type=int, default=0,
        help="Pitch shift in semitones (default: %(default)s)"
    )
    parser.add_argument(
        "--f0-method", default=config.inference_f0_method(),
        help="F0 method (default: %(default)s)"
    )
    parser.add_argument(
        "--index-rate", type=float, default=config.inference_index_rate(),
        help="Index influence 0..1 (default: %(default)s)"
    )
    parser.add_argument("--index-path", default="", help="Path to index file")
    parser.add_argument(
        "--storage-root", default=config.storage_root(),
        help=f"Override storage root (default: %(default)s)"
    )
    args = parser.parse_args()

    run_inference(
        input_wav=args.input_wav,
        model_name=args.model_name,
        f0_key=args.f0_key,
        output_wav=args.output_wav,
        f0_method=args.f0_method,
        index_rate=args.index_rate,
        index_path=args.index_path,
        storage_root=args.storage_root,
    )
