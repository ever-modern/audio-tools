"""
rvc_inference.py — CSnakes-compatible wrapper for RVC inference.
"""
import os
import sys

# RTX 5070 Ti (Blackwell sm_120) not yet supported by PyTorch CUDA builds
os.environ["CUDA_VISIBLE_DEVICES"] = ""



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


def _bootstrap_rvc(storage_root: str) -> None:
    python_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, python_dir)
    sys.path.insert(0, storage_root)
    os.chdir(python_dir)
    os.environ["weight_root"] = os.path.join(storage_root, "assets", "weights")
    os.environ["index_root"] = os.path.join(storage_root, "logs")
    os.environ["outside_index_root"] = os.path.join(storage_root, "assets", "indices")
    os.environ["rmvpe_root"] = os.path.join(storage_root, "assets", "rmvpe")

    _load = torch.load
    torch.load = (
        lambda f, *a, **kw: _load(f, *a, **{**kw, "weights_only": False})
        if "weights_only" not in kw
        else _load(f, *a, **kw)
    )


def run_inference(
    input_wav: str,
    output_wav: str,
    model_name: str,
    f0_key: int,
    f0_method: str,
    index_rate: float,
    index_path: str,
    storage_root: str,
) -> None:
    """Переозвучивает входной wav голосом обученной модели.

    Args:
        input_wav: путь к чистому вокалу (wav)
        output_wav: куда сохранить результат
        model_name: имя .pth модели (без расширения)
        f0_key: сдвиг тона (-12..12 полутонов)
        f0_method: метод извлечения F0 (harvest, pm, crepe, rmvpe, fcpe, dio)
        index_rate: сила влияния индекса (0..1)
        index_path: путь к индексному файлу (пустая строка = без индекса)
    """
    _bootstrap_rvc(storage_root)

    from configs.config import Config
    from infer.modules.vc.modules import VC
    from scipy.io import wavfile

    config = Config()
    vc = VC(config)
    vc.get_vc(f'{model_name}.pth')

    _, wav_opt = vc.vc_single(
        0, input_wav,
        f0_key,
        None,              # slice_db
        f0_method,
        index_path,
        None,              # index_info
        index_rate,
        3,                 # filter_radius
        0,                 # resample_sr
        1,                 # rms_mix_rate
        0.33,              # protect
    )

    if wav_opt is not None:
        wavfile.write(output_wav, wav_opt[0], wav_opt[1])
    else:
        raise RuntimeError('Модель не вернула аудио')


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
    input_wav: str,
    output_wav: str,
    model_name: str,
    f0_key: int,
    f0_method: str,
    index_rate: float,
    index_path: str,
    storage_root: str,
) -> None:
    global _running
    global _result
    global _current_progress

    try:
        accept_output("Starting inference")

        if _stopped:
            accept_output("Job stopped")
            return

        run_inference(
            input_wav,
            output_wav,
            model_name,
            f0_key,
            f0_method,
            index_rate,
            index_path,
            storage_root,
        )
        _current_progress = 1
        _result = output_wav
        accept_output(f"Saved: {output_wav}")
        accept_output("Job completed")
    except Exception as e:
        _error = str(e)
        accept_output(f"Error: {e}")
    finally:
        _running = False


def start(
    input_wav: str,
    output_wav: str,
    model_name: str,
    f0_key: int,
    f0_method: str,
    index_rate: float,
    index_path: str,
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
        args=(input_wav, output_wav, model_name, f0_key, f0_method, index_rate, index_path, storage_root),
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
