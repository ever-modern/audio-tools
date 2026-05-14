"""
voice_separator.py — CSnakes-compatible wrapper for UVR5 vocal separation.
"""
import os
import sys
import threading
import torch

_output: list[str] = []
_current_progress: int = 0
_total_progress: int = 1
_result: str = ""
_running: bool = False
_stopped: bool = False
_thread: threading.Thread | None = None
_error: str = ""


def _default_vocal_output(input_file: str) -> str:
    if "." in input_file:
        return f"{input_file.rsplit('.', 1)[0]}_vocal.wav"
    return f"{input_file}_vocal.wav"


def _bootstrap_rvc(storage_root: str) -> None:
    # Python folder where infer/ module is bundled (in build output)
    python_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, python_dir)
    # storage_root for model weights and user data
    sys.path.insert(0, storage_root)
    os.chdir(python_dir)
    os.environ["weight_uvr5_root"] = os.path.join(storage_root, "assets", "uvr5_weights")
    os.environ["weight_root"] = os.path.join(storage_root, "assets", "weights")

    _load = torch.load
    torch.load = (
        lambda f, *a, **kw: _load(f, *a, **{**kw, "weights_only": False})
        if "weights_only" not in kw
        else _load(f, *a, **kw)
    )


def separate_vocals(
    input_file: str,
    output_vocals_file: str,
    output_instrumental_file: str,
    model_name: str,
    storage_root: str,
) -> str:
    _bootstrap_rvc(storage_root)
    from infer.modules.uvr5.vr import AudioPre

    model_path = os.path.join(storage_root, "assets", "uvr5_weights", f"{model_name}.pth")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    is_half = torch.cuda.is_available()
    model = AudioPre(10, model_path, device, is_half)

    vocal_target = output_vocals_file if output_vocals_file else _default_vocal_output(input_file)
    instrumental_target = (
        output_instrumental_file
        if output_instrumental_file
        else vocal_target.replace("_vocal.wav", "_instrumental.wav")
    )

    vocal_root = os.path.dirname(vocal_target)
    ins_root = os.path.dirname(instrumental_target)
    model._path_audio_(
        input_file,
        vocal_root=vocal_root,
        ins_root=ins_root,
        format="wav",
    )

    _result_path = vocal_target
    return _result_path


def _reset_state() -> None:
    global _output
    global _current_progress
    global _total_progress
    global _result
    global _stopped

    _output = []
    _current_progress = 0
    _total_progress = 1
    _result = ""
    _stopped = False


def _worker(
    input_file: str,
    output_vocals_file: str,
    output_instrumental_file: str,
    model_name: str,
    storage_root: str,
) -> None:
    global _running
    global _result
    global _current_progress

    try:
        accept_output("Starting vocal separation")

        if _stopped:
            accept_output("Job stopped")
            return

        result_file = separate_vocals(
            input_file,
            output_vocals_file,
            output_instrumental_file,
            model_name,
            storage_root,
        )
        _current_progress = 1
        _result = result_file

        accept_output(f"Saved: {result_file}")
        accept_output("Job completed")
    except Exception as e:
        _error = str(e)
        accept_output(f"Error: {e}")
    finally:
        _running = False


def start(
    input_file: str,
    output_vocals_file: str,
    output_instrumental_file: str,
    model_name: str,
    storage_root: str,
) -> None:
    global _thread
    global _running

    if _running:
        raise RuntimeError("Job is already running")

    _reset_state()
    _running = True
    _thread = threading.Thread(
        target=_worker,
        args=(input_file, output_vocals_file, output_instrumental_file, model_name, storage_root),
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
