"""
rvc_trainer.py — CSnakes-compatible wrapper for RVC model training.
Accepts all config as primitives from C#, no file reads.
"""
import json
import os
import random
import shutil
import subprocess
import threading
import torch

_output: list[str] = []
_current_progress: int = 0
_total_progress: int = 4
_result: str = ""
_running: bool = False
_stopped: bool = False
_thread: threading.Thread | None = None
_error: str = ""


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
            np.save(path, np.zeros((1, 256), dtype=np.float32))


def _run_python(storage_root: str, python_executable: str, script: str, *args: str) -> None:
    python_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(python_dir, script)
    cmd = [python_executable, script_path] + list(args)
    env = os.environ.copy()
    env["PYTHONPATH"] = python_dir
    result = subprocess.run(cmd, cwd=storage_root, env=env, capture_output=True, text=True, timeout=3_600_0)
    if result.stdout:
        accept_output(result.stdout.strip())
    if result.returncode != 0:
        msg = result.stderr or result.stdout or "unknown error"
        raise RuntimeError(f"{script} failed (exit {result.returncode}): {msg}")


def train_rvc(
    wav_files: list[str],
    exp_name: str,
    epochs: int,
    sample_rate: int,
    version: str,
    storage_root: str,
    python_executable: str,
    config_json: str,
    output_path: str = "",
) -> str:
    log_dir = os.path.join(storage_root, "logs", exp_name)

    # Write config from C# (never reads a file)
    config_dst = os.path.join(log_dir, "config.json")
    os.makedirs(log_dir, exist_ok=True)
    with open(config_dst, "w") as f:
        f.write(config_json)

    data_dir = os.path.dirname(wav_files[0]) if wav_files else ""

    _run_python(
        storage_root,
        python_executable,
        "infer/modules/train/preprocess.py",
        data_dir,
        str(sample_rate),
        "4",
        log_dir,
        "False",
        "3.7",
    )

    _run_python(
        storage_root,
        python_executable,
        "infer/modules/train/extract/extract_f0_rmvpe.py",
        "1",
        "0",
        "0",
        log_dir,
        "True",
    )

    feat_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    _run_python(
        storage_root,
        python_executable,
        "infer/modules/train/extract_feature_print.py",
        feat_device,
        "1",
        "0",
        "0",
        log_dir,
        version,
        "True",
    )

    # Generate mute files for training data loader
    mute_dir = os.path.join(storage_root, "logs", "mute")
    srk = f"{sample_rate // 1000}k"
    feat_dim = 768 if "v2" in version else 256
    _generate_mute_files(mute_dir, srk, feat_dim)

    # Build filelist for embedding training tool (pipe-separated paths)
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
            "0"
        ])
        lines.append(line)

    # Mute entries (silence padding)
    for _ in range(2):
        line = "|".join([
            os.path.join(mute_dir, "0_gt_wavs", f"mute{srk}.wav"),
            os.path.join(mute_dir, f"3_feature{feat_dim}", "mute.npy"),
            os.path.join(mute_dir, "2a_f0", "mute.wav.npy"),
            os.path.join(mute_dir, "2b-f0nsf", "mute.wav.npy"),
            "0"
        ])
        lines.append(line)

    random.shuffle(lines)
    with open(os.path.join(log_dir, "filelist.txt"), "w") as f:
        f.write("\n".join(lines))

    _run_python(
        storage_root,
        python_executable,
        "tools/launch_train.py",
        "-e",
        exp_name,
        "-sr",
        srk,
        "-f0",
        "1",
        "-bs",
        "4",
        "-g",
        "0" if torch.cuda.is_available() else "-1",
        "-te",
        str(epochs),
        "-se",
        str(max(1, epochs // 5)),
        "-l",
        "1",
        "-c",
        "0",
        "-sw",
        "1",
        "-v",
        version,
    )

    result_pth = os.path.join(log_dir, f"{exp_name}.pth")
    # If custom output_path specified, copy result there
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        shutil.copy2(result_pth, output_path)
        return output_path
    return result_pth


def _reset_state() -> None:
    global _output, _current_progress, _total_progress, _result, _stopped, _error
    _output = []
    _current_progress = 0
    _total_progress = 4
    _result = ""
    _stopped = False
    _error = ""


def _worker(
    wav_files: list[str],
    exp_name: str,
    epochs: int,
    sample_rate: int,
    version: str,
    storage_root: str,
    python_executable: str,
    config_json: str,
    output_path: str = "",
) -> None:
    global _running, _result, _current_progress, _error

    try:
        accept_output("Starting training")

        if _stopped:
            accept_output("Job stopped")
            return

        _current_progress = 1
        result_file = train_rvc(
            wav_files,
            exp_name,
            epochs,
            sample_rate,
            version,
            storage_root,
            python_executable,
            config_json,
            output_path,
        )
        _current_progress = 4
        _result = result_file
        accept_output(f"Saved: {result_file}")
        accept_output("Job completed")
    except Exception as e:
        _error = str(e)
        accept_output(f"Error: {e}")
    finally:
        _running = False


def start(
    wav_files: list[str],
    exp_name: str,
    epochs: int,
    sample_rate: int,
    version: str,
    storage_root: str,
    python_executable: str,
    config_json: str,
    output_path: str = "",
) -> None:
    global _thread, _running

    if _running:
        raise RuntimeError("Job is already running")

    _reset_state()
    _running = True
    _thread = threading.Thread(
        target=_worker,
        args=(wav_files, exp_name, epochs, sample_rate, version, storage_root, python_executable, config_json, output_path),
        daemon=True,
    )
    _thread.start()


def drain_output() -> list[str]:
    global _output
    result = _output.copy()
    _output.clear()
    return result


def get_progress() -> tuple[int, int]:
    return (_current_progress, _total_progress)


def get_result() -> str:
    return _result


def is_running() -> bool:
    return _running


def stop() -> None:
    global _stopped
    _stopped = True


def get_error() -> str:
    return _error


def accept_output(text: str) -> None:
    _output.append(text)
