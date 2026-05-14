import subprocess
import threading

_output: list[str] = []
_current_progress: int = 0
_total_progress: int = 1
_result: str = ""
_running: bool = False
_stopped: bool = False
_thread: threading.Thread | None = None
_error: str = ""


def _default_wav_name(input_file: str) -> str:
    if "." in input_file:
        return f"{input_file.rsplit('.', 1)[0]}.wav"
    return f"{input_file}.wav"


def convert_to_wav(
    input_file: str,
    output_file: str,
    sample_rate: int,
    ffmpeg_path: str,
) -> str:
    target_file = output_file if output_file else _default_wav_name(input_file)

    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        input_file,
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        target_file,
    ]

    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
    return target_file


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


def _worker(input_file: str, output_file: str, sample_rate: int, ffmpeg_path: str) -> None:
    global _running
    global _result
    global _current_progress

    try:
        accept_output("Starting conversion")

        if _stopped:
            accept_output("Job stopped")
            return

        result_file = convert_to_wav(input_file, output_file, sample_rate, ffmpeg_path)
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
    output_file: str,
    sample_rate: int,
    ffmpeg_path: str,
) -> None:
    global _thread
    global _running

    if _running:
        raise RuntimeError("Job is already running")

    _reset_state()
    _running = True
    _thread = threading.Thread(
        target=_worker,
        args=(input_file, output_file, sample_rate, ffmpeg_path),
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
