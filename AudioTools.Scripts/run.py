"""
run.py — Training example: train an RVC model from WAV samples.

Usage:
  python run.py              # train with defaults
  python run.py --epochs 200  # override epochs
  python run.py --help         # this help
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rvc_trainer import train_rvc
from rvc_inference import run_inference
from silence_remover import remove_silence
from split_audio import split_audio_by_duration
from transliterate_filenames import transliterate_filenames
import config


def main():
    parser = argparse.ArgumentParser(description="Train an RVC model")
    parser.add_argument(
        "--sample-dir",
        default=r"C:\Users\evermodern\Documents\tacksad_samples_vocals",
        help="Directory containing training WAV files",
    )
    parser.add_argument(
        "--exp-name", default="slava_full", help="Experiment/model name"
    )
    parser.add_argument(
        "--epochs", type=int, default=config.train_epochs(), help="Training epochs"
    )
    parser.add_argument(
        "--sample-rate", type=int, default=config.sample_rate(), help="Sample rate"
    )
    parser.add_argument(
        "--version", default=config.train_version(), help='Model version (v1 or v2)'
    )
    args = parser.parse_args()

    sample_dir = os.path.abspath(r"C:\Users\evermodern\Documents\tacksad_good_samples")
    wav_files = sorted(
        os.path.join(sample_dir, f)
        for f in os.listdir(sample_dir)
        if f.endswith(".wav")
    )
    
    # transliterate_filenames(sample_dir, )

    # return 0

    if not wav_files:
        print(f"No WAV files found in {sample_dir}")
        sys.exit(1)

    # for file in wav_files:
    #     remove_silence(file)    

    # for file in wav_files:
    #     split_audio_by_duration(file, 6)    

    print(f"Found {len(wav_files)} WAV files in {sample_dir}")
    print(f"Experiment: {args.exp_name}")
    print(f"Storage root: {config.storage_root()}")
    print(f"Sample rate: {args.sample_rate}")
    print(f"Epochs: {args.epochs}")
    print(f"Version: {args.version}")

    python_exe = sys.executable

    model_name = "meladze"

    # result = train_rvc(
    #     wav_files,
    #     model_name,
    #     epochs=300,
    #     sample_rate=args.sample_rate,
    #     version=args.version,
    #     python_executable=python_exe,
    # )

    # print("\nTraining result:", result)

    run_inference(r"C:\Users\evermodern\Downloads\vocal_Наутилус Помпилиус - Скованные одной цепью.wav_10.wav", model_name)


if __name__ == "__main__":
    main()
