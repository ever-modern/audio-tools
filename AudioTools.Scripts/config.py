"""
config.py — Loads AudioTools.Scripts config.json and exposes typed accessors.
"""
import json
import os
from typing import Any, Optional


def _script_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _load() -> dict[str, Any]:
    path = os.path.join(_script_dir(), "config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── singleton ────────────────────────────────────────────────────────────
_config: Optional[dict[str, Any]] = None


def _get() -> dict[str, Any]:
    global _config
    if _config is None:
        _config = _load()
    return _config


# ── top-level accessors ──────────────────────────────────────────────────

def storage_root() -> str:
    return _get()["storage_root"]


def subpath(key: str) -> str:
    """Resolve a named subpath relative to storage_root."""
    return os.path.join(storage_root(), _get()["paths"][key])


# ── path helpers (resolved) ──────────────────────────────────────────────

def weight_root() -> str:
    return subpath("weight_root")


def index_root() -> str:
    return subpath("index_root")


def outside_index_root() -> str:
    return subpath("outside_index_root")


def rmvpe_root() -> str:
    return subpath("rmvpe_root")


def weight_uvr5_root() -> str:
    return subpath("weight_uvr5_root")


def hubert_root() -> str:
    return subpath("hubert_root")


def logs_dir() -> str:
    return subpath("logs_dir")


def mute_dir() -> str:
    return subpath("mute_dir")


# ── default values ───────────────────────────────────────────────────────

def defaults(key: str, fallback: Any = None) -> Any:
    return _get().get("defaults", {}).get(key, fallback)


def sample_rate() -> int:
    return defaults("sample_rate", 40000)


def ffmpeg_path() -> str:
    return defaults("ffmpeg_path", "ffmpeg")


def python_executable() -> str:
    return defaults("python_executable", "python")


def voice_separator_model() -> str:
    return defaults("voice_separator_model", "HP2_all_vocals")


def inference_model() -> str:
    return defaults("inference_model", "Slava")


def inference_f0_method() -> str:
    return defaults("inference_f0_method", "harvest")


def inference_index_rate() -> float:
    return defaults("inference_index_rate", 0.66)


def train_version() -> str:
    return defaults("train_version", "v1")


def train_epochs() -> int:
    return defaults("train_epochs", 100)


def train_batch_size() -> int:
    return defaults("train_batch_size", 4)


def silence_threshold() -> str:
    return defaults("silence_threshold", "-50dB")


def silence_min_duration() -> float:
    return float(defaults("silence_min_duration", 0.1))


def silence_padding() -> float:
    return float(defaults("silence_padding", 0.0))


# ── runtime flags ────────────────────────────────────────────────────────

def runtime(key: str, fallback: Any = None) -> Any:
    return _get().get("runtime", {}).get(key, fallback)


def allow_cpu() -> bool:
    """False = raise if CUDA not available. True = allow CPU fallback."""
    return runtime("allow_cpu", False)


def resolve_device() -> str:
    """Return 'cuda:0' if available, otherwise 'cpu' if allow_cpu, else raise."""
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if allow_cpu():
        return "cpu"
    raise RuntimeError(
        "CUDA is not available and allow_cpu=false in config.json. "
        "Set allow_cpu: true to run on CPU (slow)."
    )


# ── one-shot bootstrap (sets all env vars that scripts depend on) ───────

def apply_env() -> None:
    """Set RVC-required environment variables from config."""
    import torch

    os.environ["weight_root"] = weight_root()
    os.environ["index_root"] = index_root()
    os.environ["outside_index_root"] = outside_index_root()
    os.environ["rmvpe_root"] = rmvpe_root()
    os.environ["weight_uvr5_root"] = weight_uvr5_root()
    os.environ["hubert_root"] = hubert_root()

    # unbind weights_only so RVC/fairseq can load legacy .pth files
    _load = torch.load
    torch.load = (
        lambda f, *a, **kw: _load(f, *a, **{**kw, "weights_only": False})
        if "weights_only" not in kw
        else _load(f, *a, **kw)
    )
