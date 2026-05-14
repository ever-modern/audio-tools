from typing import Any


class job:
    def __init__(self, total_progress: int = 100):
        self._output: list[str] = []
        self._current_progress: int = 0
        self._total_progress: int = total_progress
        self._result: Any = None
        self._stopped: bool = False

    def drain_output(self) -> list[str]:
        output = self._output.copy()
        self._output.clear()
        return output

    def get_progress(self) -> tuple[int, int]:
        return self._current_progress, self._total_progress

    def get_result(self):
        return self._result

    def update_progress(self, current: int):
        self._current_progress = current

    def accept_output(self, text: str):
        self._output.append(text)

    def stop(self):
        self._stopped = True

    def set_result(self, result):
        self._result = result