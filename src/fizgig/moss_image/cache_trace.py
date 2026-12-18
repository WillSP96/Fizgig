"""Opt-in breadcrumbs for the MOSS text cache subprocess only."""

import os
import sys
from functools import lru_cache

enabled = False


def start():
    global enabled
    import faulthandler

    import torch

    enabled = True
    mark(
        "start",
        pid=os.getpid(),
        python=sys.version.split()[0],
        torch=torch.__version__,
        override=os.environ.get("FIZGIG_TE_FROM_FILE", "auto"),
    )
    # The GUI uses pythonw. Only the cache child has a redirected stderr.
    if not faulthandler.is_enabled():
        try:
            faulthandler.enable(file=sys.stderr)
        except (OSError, RuntimeError, ValueError) as exc:
            mark("fault handler unavailable", error=exc)


@lru_cache(maxsize=1)
def _performance_info():
    import ctypes as ct
    from ctypes import wintypes

    class Info(ct.Structure):
        _fields_ = (
            [("cb", wintypes.DWORD)]
            + [
                (field, ct.c_size_t)
                for field in (
                    "CommitTotal",
                    "CommitLimit",
                    "CommitPeak",
                    "PhysicalTotal",
                    "PhysicalAvailable",
                    "SystemCache",
                    "KernelTotal",
                    "KernelPaged",
                    "KernelNonpaged",
                    "PageSize",
                )
            ]
            + [
                (field, wintypes.DWORD)
                for field in ("HandleCount", "ProcessCount", "ThreadCount")
            ]
        )

    return Info()


def _memory():
    import ctypes as ct

    info = _performance_info()
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(info), ct.sizeof(info)):
        return "memory unavailable"
    mib = info.PageSize / 2**20
    return (
        f"commitMiB={info.CommitTotal * mib:.0f}/{info.CommitLimit * mib:.0f} "
        f"freeCommitMiB={(info.CommitLimit - info.CommitTotal) * mib:.0f} "
        f"availableRAMMiB={info.PhysicalAvailable * mib:.0f}"
    )


def mark(operation, **fields):
    if not enabled:
        return
    details = " ".join(f"{k}={v}" for k, v in fields.items())
    memory = ""
    if os.name == "nt":
        try:
            memory = _memory()
        except (AttributeError, OSError, ValueError):
            memory = "memory unavailable"
    print("[moss-text]", operation, details, memory, file=sys.stderr, flush=True)


def casts(items, dtype):
    for key, tensor in items:
        mark(
            "cast",
            key=key,
            shape=tuple(tensor.shape),
            source=tensor.dtype,
            target=dtype,
        )
        yield key, tensor
