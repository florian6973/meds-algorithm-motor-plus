"""Device selection and GPU measurement.

SPEC section 6 asks for real GPU numbers when there is a GPU, and `null` -- not zero, and not a
guess -- when there is not. `torch.cuda`'s own counters are exact and in-process, which is all this
port needs: unlike ports that shell out to an upstream CLI, every command here runs its model in
this process.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def resolve_device(requested: str):
    """`auto` picks CUDA when it is actually usable, otherwise CPU.

    Resolved eagerly and recorded in the manifest, so a run that silently fell back to CPU is
    visible in its evidence rather than only in its wall time.
    """
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(precision: str, device):
    """Autocast dtype for a requested precision.

    `auto` means bfloat16 on CUDA and full float32 on CPU. bfloat16 on CPU is supported by torch but
    is slower than float32 on most hosts and buys nothing at the sizes a CPU run reaches, so `auto`
    does not select it.
    """
    import torch

    if precision == "auto":
        return torch.bfloat16 if device.type == "cuda" else None
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None, "no": None}[precision]


def reset_gpu_peak(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def gpu_probe(device) -> Callable[[], dict[str, Any] | None]:
    """A `measured_artifact` GPU probe. Returns None on a host without CUDA, which reads as `null`."""
    import torch

    if device.type != "cuda":
        return lambda: None

    def probe() -> dict[str, Any]:
        torch.cuda.synchronize()
        return {
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "source": "torch.cuda.max_memory_allocated",
        }

    return probe


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch.

    FEMR's batching draws from the *global* `random` module (`processor.py` calls `random.random()`
    to subsample task labels), so seeding `random` is load-bearing here rather than a formality.
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
