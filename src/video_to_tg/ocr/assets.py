"""Automatic downloader & local cache for GuitarOCR models and llama.cpp CUDA/Vulkan/CPU runtime."""

from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

console = Console()

GUITAROCR_RELEASE_BASE = (
    "https://github.com/Flurry-L/guitarOCR/releases/download/v0.1.0-resources"
)

# Verified official GuitarOCR CUDA build & ggml-org/llama.cpp Windows x64 Vulkan & CPU builds
LLAMACPP_WIN_CUDA_URL = (
    f"{GUITAROCR_RELEASE_BASE}/llamacpp-8019dc563b1e-windows-x64-cuda.zip"
)
LLAMACPP_WIN_VULKAN_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13171/"
    "llama-b13171-bin-win-vulkan-x64.zip"
)
LLAMACPP_WIN_CPU_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13171/"
    "llama-b13171-bin-win-cpu-x64.zip"
)

MODEL_FILES: dict[str, str] = {
    "layout_onnx": "auxiliary-layout.onnx",
    "score_ocr_model": "score_ocr-gguf-model-Q8_0.gguf",
    "score_ocr_vision": "score_ocr-gguf-vision-F16.gguf",
}


@dataclass(frozen=True)
class ModelAssets:
    """Resolved local paths to all required GuitarOCR ONNX/GGUF models and llama-server."""

    models_dir: Path
    layout_onnx: Path
    score_ocr_model: Path
    score_ocr_vision: Path
    llama_server: Path
    vulkan_enabled: bool
    backend: Literal["cuda", "vulkan", "cpu"] = "vulkan"


def has_nvidia_cuda_gpu() -> bool:
    """Return True iff an NVIDIA CUDA-capable GPU is available on this machine."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    creation_flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        res = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5.0,
            creationflags=creation_flags,
        )
        return res.returncode == 0 and bool((res.stdout or "").strip())
    except Exception:
        return False


def default_models_dir() -> Path:
    return Path.home() / ".cache" / "video-to-tg" / "models"


def _download_file(url: str, dest: Path, label: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "video-to-tg/0.2"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with Progress(
            TextColumn("[cyan]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Downloading {label}", total=total if total > 0 else None)
            with tmp.open("wb") as fp:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    fp.write(chunk)
                    progress.update(task, advance=len(chunk))

    tmp.replace(dest)
    return dest


def _find_llama_server(runtime_dir: Path) -> Path | None:
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    direct = runtime_dir / exe_name
    if direct.exists():
        return direct
    for p in runtime_dir.rglob(exe_name):
        return p
    return None


def _ensure_llama_server(
    models_dir: Path,
    prefer_vulkan: bool = True,
    prefer_cuda: bool = True,
) -> tuple[Path, bool, Literal["cuda", "vulkan", "cpu"]]:
    # Select GPU backend: NVIDIA CUDA (when present) -> Vulkan (AMD RX 7600 / Intel) -> CPU
    use_cuda = sys.platform == "win32" and prefer_cuda and has_nvidia_cuda_gpu()
    if use_cuda:
        runtime_name = "llamacpp-cuda"
        backend: Literal["cuda", "vulkan", "cpu"] = "cuda"
    elif sys.platform == "win32" and prefer_vulkan:
        runtime_name = "llamacpp-win-vulkan"
        backend = "vulkan"
    else:
        runtime_name = "llamacpp-win-cpu"
        backend = "cpu"
    runtime_dir = models_dir / runtime_name

    found = _find_llama_server(runtime_dir)
    if found is not None:
        return found, backend in ("cuda", "vulkan"), backend

    if sys.platform != "win32":
        sys_bin = shutil.which("llama-server")
        if sys_bin:
            return Path(sys_bin), False, "cpu"
        raise RuntimeError(
            "llama-server not found in PATH. Please install llama.cpp or specify --llama-server."
        )

    if backend == "cuda":
        zip_url = LLAMACPP_WIN_CUDA_URL
        dl_label = "llama.cpp (NVIDIA CUDA)"
    elif backend == "vulkan":
        zip_url = LLAMACPP_WIN_VULKAN_URL
        dl_label = "llama.cpp (Vulkan RX7600)"
    else:
        zip_url = LLAMACPP_WIN_CPU_URL
        dl_label = "llama.cpp (CPU)"

    zip_dest = models_dir / f"{runtime_name}.zip"
    _download_file(zip_url, zip_dest, dl_label)

    extract_tmp = models_dir / f"{runtime_name}_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_dest, "r") as zf:
        zf.extractall(extract_tmp)

    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    extract_tmp.replace(runtime_dir)
    zip_dest.unlink(missing_ok=True)

    found = _find_llama_server(runtime_dir)
    if found is None:
        raise RuntimeError(f"llama-server.exe not found inside extracted archive at {runtime_dir}")
    return found, backend in ("cuda", "vulkan"), backend


def ensure_model_assets(
    models_dir: Path | None = None,
    llama_server_override: Path | None = None,
    prefer_vulkan: bool = True,
    prefer_cuda: bool = True,
) -> ModelAssets:
    """Ensure all GuitarOCR models (~1.72GB) and llama-server binary exist locally."""
    root = Path(models_dir).expanduser().resolve() if models_dir else default_models_dir()
    root.mkdir(parents=True, exist_ok=True)

    resolved: dict[str, Path] = {}
    for key, filename in MODEL_FILES.items():
        dest = root / filename
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{GUITAROCR_RELEASE_BASE}/{filename}"
            _download_file(url, dest, filename)
        resolved[key] = dest

    if llama_server_override is not None:
        srv = Path(llama_server_override).expanduser().resolve()
        if not srv.exists():
            raise FileNotFoundError(f"Specified llama-server not found: {srv}")
        backend: Literal["cuda", "vulkan", "cpu"] = (
            "cuda" if (prefer_cuda and has_nvidia_cuda_gpu()) else ("vulkan" if prefer_vulkan else "cpu")
        )
        gpu_enabled = backend in ("cuda", "vulkan")
    else:
        srv, gpu_enabled, backend = _ensure_llama_server(
            root, prefer_vulkan=prefer_vulkan, prefer_cuda=prefer_cuda
        )

    return ModelAssets(
        models_dir=root,
        layout_onnx=resolved["layout_onnx"],
        score_ocr_model=resolved["score_ocr_model"],
        score_ocr_vision=resolved["score_ocr_vision"],
        llama_server=srv,
        vulkan_enabled=gpu_enabled,
        backend=backend,
    )
