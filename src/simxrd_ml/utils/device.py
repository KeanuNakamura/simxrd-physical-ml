"""Device selection and capability checks.

Policy: if CUDA is *explicitly* requested and unavailable we raise instead of silently falling
back to CPU (production runs must not quietly run on CPU).
"""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{requested}' was explicitly requested but torch.cuda.is_available() is False "
                f"(torch {torch.__version__}, built for CUDA {torch.version.cuda}). Refusing to fall back "
                "to CPU. Run scripts/doctor.py and see docs/DGX_SETUP.md."
            )
        return torch.device(req)
    if req == "mps":
        if not (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()):
            raise RuntimeError("MPS explicitly requested but not available.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device '{requested}'")


def resolve_precision(precision: str, device: torch.device) -> torch.dtype | None:
    """Return autocast dtype (None means full fp32).

    'auto' -> bf16 on CUDA devices that support it, otherwise fp32. fp16 autocast is not offered by
    default because small strain signals are sensitive to reduced mantissa precision.
    """
    p = (precision or "fp32").lower()
    if p in ("fp32", "float32", "32"):
        return None
    if p == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None
    if p in ("bf16", "bfloat16"):
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but this CUDA device does not support it")
        return torch.bfloat16
    if p in ("fp16", "float16"):
        if device.type != "cuda":
            raise RuntimeError("fp16 autocast is only supported on CUDA here")
        return torch.float16
    raise ValueError(f"Unknown precision '{precision}'")


@dataclass
class DeviceReport:
    python: str
    platform: str
    machine: str
    torch: str
    torch_cuda_build: str | None
    cuda_available: bool
    cuda_device_count: int
    cuda_devices: list
    bf16_supported: bool
    mps_available: bool
    cudnn: int | None
    num_threads: int

    def to_dict(self) -> dict:
        return asdict(self)


def device_report() -> DeviceReport:
    cuda = torch.cuda.is_available()
    devs = []
    if cuda:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            devs.append(
                {
                    "index": i,
                    "name": p.name,
                    "capability": f"{p.major}.{p.minor}",
                    "total_memory_gb": round(p.total_memory / 1e9, 2),
                    "multi_processor_count": p.multi_processor_count,
                }
            )
    mps = bool(getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
    return DeviceReport(
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        torch=torch.__version__,
        torch_cuda_build=torch.version.cuda,
        cuda_available=cuda,
        cuda_device_count=torch.cuda.device_count() if cuda else 0,
        cuda_devices=devs,
        bf16_supported=bool(cuda and torch.cuda.is_bf16_supported()),
        mps_available=mps,
        cudnn=torch.backends.cudnn.version() if cuda else None,
        num_threads=torch.get_num_threads(),
    )
