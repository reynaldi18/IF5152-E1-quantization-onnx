"""Utilities: seeding, environment audit, file sizes, timing."""
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
import time

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def _run(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def env_audit(out_path: str | None = None) -> dict:
    """Phase 1: record accelerator, versions, CPU, VRAM, disk."""
    import onnxruntime as ort
    import torchvision

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or _run("lscpu | grep 'Model name'"),
        "cpu_count": os.cpu_count(),
        "cpu_flags_avx512_vnni": "avx512_vnni" in _run("grep -m1 flags /proc/cpuinfo"),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnxruntime": ort.__version__,
        "ort_providers": ort.get_available_providers(),
        "quantized_engines": torch.backends.quantized.supported_engines,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "nvcc": _run("nvcc --version | tail -n 2"),
        "nvidia_smi": _run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1),
    }
    try:
        import onnx
        info["onnx"] = onnx.__version__
    except ImportError:
        info["onnx"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu_name"] = p.name
        info["gpu_vram_gb"] = round(p.total_memory / 1e9, 2)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(info, f, indent=2)
    return info


def state_dict_size_mb(model: torch.nn.Module) -> float:
    """Serialized size of a model's state_dict (what you would ship)."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / 1e6
    os.remove(path)
    return size


def file_size_mb(path: str) -> float:
    return os.path.getsize(path) / 1e6


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0
