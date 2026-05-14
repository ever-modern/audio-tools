import threading
import time

_output: list[str] = []
_current_progress: int = 0
_total_progress: int = 100
_result: str = ""
_running: bool = False
_stopped: bool = False
_thread: threading.Thread | None = None


def _reset_state() -> None:
    global _output
    global _current_progress
    global _total_progress
    global _result
    global _stopped

    _output = []
    _current_progress = 0
    _total_progress = 100
    _result = ""
    _stopped = False


def _worker(name: str) -> None:
    global _current_progress
    global _result
    global _running

    try:
        accept_output(f"Starting greeting for {name}")

        for i in range(101):
            if _stopped:
                accept_output("Job stopped")
                return

            _current_progress = i

            if i % 10 == 0:
                accept_output(f"Progress: {i}%")

            time.sleep(0.02)

        message = f"Hello, {name}!"

        accept_output(message)

        _result = f"Greeting sent to {name}"

        accept_output("Job completed")

    finally:
        _running = False


def start(name: str) -> None:
    global _thread
    global _running

    if _running:
        raise RuntimeError("Job is already running")

    _reset_state()

    _running = True

    _thread = threading.Thread(
        target=_worker,
        args=(name,),
        daemon=True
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


def accept_output(text: str) -> None:
    _output.append(text)