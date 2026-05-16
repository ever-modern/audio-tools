"""
rvc_trainer.py — RVC model training.
Accepts all config as primitives, no file reads.
"""
import argparse
import json
import os
import random
import shutil
import subprocess

import faiss
import numpy as np
import torch

import config


def _generate_mute_files(mute_dir: str, srk: str, feat_dim: int = 256) -> None:
    """Generate silence/padding files needed by the training data loader."""
    import numpy as np
    from scipy.io import wavfile

    mute_wav = os.path.join(mute_dir, "0_gt_wavs", f"mute{srk}.wav")
    if not os.path.isfile(mute_wav):
        os.makedirs(os.path.dirname(mute_wav), exist_ok=True)
        wavfile.write(mute_wav, 16000, np.zeros(16000, dtype=np.int16))

    for subdir, ext in [
        (f"3_feature{feat_dim}", ".npy"),
        ("2a_f0", ".wav.npy"),
        ("2b-f0nsf", ".wav.npy"),
    ]:
        path = os.path.join(mute_dir, subdir, f"mute{ext}")
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, np.zeros((1, feat_dim), dtype=np.float32))


def _run_python(storage_root: str, python_exe: str, script: str, *args: str) -> None:
    print (f'storage_root at {storage_root}')
    python_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(python_dir, script)
    cmd = [python_exe, script_path] + list(args)
    print(repr(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = python_dir
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(cmd, cwd=storage_root, env=env, capture_output=True, text=True, errors="replace", timeout=3_600_0, encoding="utf-8")
    if result.stdout:
        print(result.stdout.strip())
    if result.returncode != 0:
        msg = result.stderr or result.stdout or "unknown error"
        raise RuntimeError(f"{script} failed (exit {result.returncode}): {msg}")


def _build_index(log_dir: str, version: str, exp_name: str) -> str:
    """
    Build a FAISS index from extracted training features.
    Saves {exp_name}.index alongside the .pth file.
    Returns the path to the index file.
    """
    feat_dir_name = "3_feature768" if "v2" in version else "3_feature256"
    feat_dir = os.path.join(log_dir, feat_dir_name)

    if not os.path.isdir(feat_dir):
        print(f"[index] feature dir not found: {feat_dir}, skipping index build")
        return ""

    npy_files = sorted(
        [os.path.join(feat_dir, f) for f in os.listdir(feat_dir) if f.endswith(".npy")]
    )
    if not npy_files:
        print(f"[index] no .npy files in {feat_dir}, skipping")
        return ""

    print(f"[index] building FAISS index from {len(npy_files)} feature files...")
    big_npy = np.concatenate([np.load(f) for f in npy_files])
    print(f"[index] feature array shape: {big_npy.shape}")

    dim = big_npy.shape[1]
    n_ivf = min(max(big_npy.shape[0] // 5, 1), 256)

    index = faiss.index_factory(dim, f"IVF{n_ivf},Flat")
    index = faiss.IndexIDMap(index)
    index.train(big_npy)
    index.add_with_ids(big_npy, np.arange(big_npy.shape[0]))

    index_path = os.path.join(log_dir, f"{exp_name}.index")
    faiss.write_index(index, index_path)
    print(f"[index] saved to {index_path}")
    return index_path


def train_rvc(
    wav_files: list[str],
    exp_name: str,
    epochs: int = 0,
    sample_rate: int = 0,
    version: str = "",
    storage_root: str = "",
    python_executable: str = "",
    config_json: str = "",
    output_path: str = "",
) -> str:
    """
    Train an RVC model from a list of WAV files.

    Args:
        wav_files:         list of paths to training WAV files
        exp_name:          experiment / model name
        epochs:            number of training epochs (default from config)
        sample_rate:       audio sample rate (default from config)
        version:           model version "v1" or "v2" (default from config)
        storage_root:      root directory for model data (default from config)
        python_executable: path to Python (default from config)
        config_json:       JSON string of model architecture config
                           (auto-generated from template if empty)
        output_path:       optional custom path for the .pth file

    Returns:
        path to the trained .pth model file
    """
    root = storage_root or config.storage_root()
    py_exe = python_executable or config.python_executable()
    sr = sample_rate or config.sample_rate()
    ver = version or config.train_version()
    ep = epochs or config.train_epochs()
    bs = config.train_batch_size()

    log_dir = os.path.join(root, config.logs_dir(), exp_name)

    os.makedirs(log_dir, exist_ok=True)

    config_dst = os.path.join(log_dir, "config.json")
    if config_json:
        with open(config_dst, "w") as f:
            f.write(config_json)
    elif not os.path.isfile(config_dst):
        # Auto-generate config from template based on version + sample rate
        scripts_dir = os.path.dirname(os.path.abspath(__file__))
        template = os.path.join(scripts_dir, "configs", ver, f"{sr // 1000}k.json")
        if os.path.isfile(template):
            with open(template) as f:
                _cfg = json.load(f)
            _cfg["train"]["batch_size"] = bs
            _cfg["data"]["sampling_rate"] = sr
            with open(config_dst, "w") as f:
                json.dump(_cfg, f, indent=2)
        else:
            raise FileNotFoundError(
                f"No config template at {template}. "
                f"Provide --config-json or ensure configs/{ver}/{sr // 1000}k.json exists."
            )
    # else: existing config.json found, reuse it

    data_dir = os.path.dirname(wav_files[0]) if wav_files else ""

    _run_python(
        root, py_exe,
        os.path.join("infer","modules","train","preprocess.py"),
        data_dir,
        str(sr),
        "4",
        log_dir,
        "False",
        str(config.defaults("preprocess_per", 3.7)),
    )

    _run_python(
        root, py_exe,
        os.path.join("infer","modules","train","extract","extract_f0_rmvpe.py"),
        "1", "0", "0",
        log_dir,
        "True",
    )

    feat_device = config.resolve_device()
    _run_python(
        root, py_exe,
        os.path.join("infer","modules","train","extract_feature_print.py"),
        feat_device,
        "1", "0", "0",
        log_dir,
        ver,
        "True",
    )

    # Mute files
    mute_dir = os.path.join(root, config.mute_dir())
    srk = f"{sr // 1000}k"
    feat_dim = 768 if "v2" in ver else 256
    _generate_mute_files(mute_dir, srk, feat_dim)

    # Filelist for embedding training
    gt_dir = os.path.join(log_dir, "0_gt_wavs")
    feat_dir = os.path.join(log_dir, f"3_feature{feat_dim}")
    f0_dir = os.path.join(log_dir, "2a_f0")
    f0nsf_dir = os.path.join(log_dir, "2b-f0nsf")

    names = list(
        set(f.replace(".wav", "") for f in os.listdir(gt_dir) if f.endswith(".wav"))
        & set(f.replace(".npy", "") for f in os.listdir(feat_dir) if f.endswith(".npy"))
    )

    lines = []
    for n in names:
        line = "|".join([
            os.path.join(gt_dir, f"{n}.wav"),
            os.path.join(feat_dir, f"{n}.npy"),
            os.path.join(f0_dir, f"{n}.wav.npy"),
            os.path.join(f0nsf_dir, f"{n}.wav.npy"),
            "0",
        ])
        lines.append(line)

    for _ in range(2):
        line = "|".join([
            os.path.join(mute_dir, "0_gt_wavs", f"mute{srk}.wav"),
            os.path.join(mute_dir, f"3_feature{feat_dim}", "mute.npy"),
            os.path.join(mute_dir, "2a_f0", "mute.wav.npy"),
            os.path.join(mute_dir, "2b-f0nsf", "mute.wav.npy"),
            "0",
        ])
        lines.append(line)

    random.shuffle(lines)
    with open(os.path.join(log_dir, "filelist.txt"), "w") as f:
        f.write("\n".join(lines))

    _run_python(
        root, py_exe,
        os.path.join("tools","launch_train.py"),
        "-e", exp_name,
        "-sr", srk,
        "-f0", str(config.defaults("train_f0", 1)),
        "-bs", str(bs),
        "-g", "0" if torch.cuda.is_available() else "-1",
        "-te", str(ep),
        "-se", str(max(1, ep // 5)),
        "-l", "1",
        "-c", "0",
        "-sw", "1",
        "-v", ver,
    )

    result_pth = os.path.join(log_dir, f"{exp_name}.pth")

    # ── Build FAISS index ──────────────────────────────────────────────
    _build_index(log_dir, ver, exp_name)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        shutil.copy2(result_pth, output_path)
        return output_path
    return result_pth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RVC model training")
    parser.add_argument("wav_files", nargs="+", help="Training WAV files")
    parser.add_argument("-e", "--exp-name", required=True, help="Experiment name")
    parser.add_argument(
        "--epochs", type=int, default=config.train_epochs(),
        help="Training epochs (default: %(default)s)"
    )
    parser.add_argument(
        "-sr", "--sample-rate", type=int, default=config.sample_rate(),
        help="Sample rate (default: %(default)s)"
    )
    parser.add_argument(
        "--version", default=config.train_version(),
        help='Model version "v1" or "v2" (default: %(default)s)'
    )
    parser.add_argument(
        "--storage-root", default=config.storage_root(),
        help=f"Override storage root (default: %(default)s)"
    )
    parser.add_argument(
        "--python-executable", default=config.python_executable(),
        help="Python executable for child processes (default: %(default)s)"
    )
    parser.add_argument(
        "--config-json", default="",
        help="Model architecture JSON (auto-generated if empty)"
    )
    parser.add_argument(
        "-o", "--output-path", default="",
        help="Custom output path for .pth file"
    )
    args = parser.parse_args()

    result = train_rvc(
        args.wav_files,
        args.exp_name,
        args.epochs,
        args.sample_rate,
        args.version,
        args.storage_root,
        args.python_executable,
        args.config_json,
        args.output_path,
    )
    print(result)
