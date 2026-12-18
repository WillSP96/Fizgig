"""Checkpoint reads for Fizgig model loaders. Native safetensors is the default."""
import math
import os
from sys import platform

from fizgig.utils.st_meta import _header


def memory_guard_enabled():
    return platform == "win32" and os.environ.get("FIZGIG_WINDOWS_MEMORY_GUARD") == "1"


def safe_open(filename, framework, device="cpu"):
    """Context manager for PyTorch checkpoints and header-only model probes."""
    if framework == "pt" and memory_guard_enabled():
        return _DirectReader(filename, device)
    from safetensors import safe_open as native_open
    return native_open(filename, framework=framework, device=device)


def load_file(filename, device="cpu"):
    if not memory_guard_enabled():
        from safetensors.torch import load_file as native_load
        return native_load(filename, device=device)
    return read_tensors(filename, device)


def read_tensors(filename, device, dtype=None):
    """Convert each tensor before the next read, avoiding a second full state dict."""
    with _DirectReader(filename, device) as reader:
        # Follow disk order, transferring each tensor before reading the next.
        return {key: reader.get_tensor(key, dtype) for key in reader.offset_keys()}


class _SliceInfo:
    """The shape and dtype queries used by the Klein and Krea loaders."""
    def __init__(self, spec):
        self.spec = spec

    def get_shape(self):
        return list(self.spec["shape"])

    def get_dtype(self):
        return self.spec["dtype"]


class _DirectReader:
    """Read into the final CPU allocation without mapping or copying the entire file."""

    def __init__(self, filename, device):
        self.filename = filename
        self.device = device

    def __enter__(self):
        self.file = open(self.filename, "rb")
        try:
            size, self.specs = _header(self.file)
            self.start = 8 + size
            self.meta = self.specs.pop("__metadata__", None)
            self._validate(os.fstat(self.file.fileno()).st_size - self.start)
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, *args):
        self.file.close()

    def _validate(self, length):
        import torch
        types = {"BOOL": torch.bool, "BF16": torch.bfloat16, "F16": torch.float16,
                 "F32": torch.float32, "F64": torch.float64, "F8_E4M3": torch.float8_e4m3fn,
                 "F8_E5M2": torch.float8_e5m2}
        for bits in (8, 16, 32, 64):
            types[f"I{bits}"] = getattr(torch, f"int{bits}")
            types[f"U{bits}"] = getattr(torch, f"uint{bits}")
        self.dtypes = {}
        end = 0
        for key in self.offset_keys():
            spec = self.specs[key]
            dtype = types.get(spec["dtype"])
            if dtype is None:
                raise ValueError(f"Unsupported checkpoint dtype for {key}: {spec['dtype']}")
            shape = spec["shape"]
            first, last = spec["data_offsets"]
            if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                    or type(first) is not int or type(last) is not int or first != end
                    or last > length or last - first != math.prod(shape) * dtype.itemsize):
                raise ValueError(f"Invalid checkpoint shape or offsets for {key}")
            self.dtypes[key] = dtype
            end = last
        if end != length:
            raise ValueError("Checkpoint data length does not match its header")

    def metadata(self):
        return self.meta

    def keys(self):
        return sorted(self.specs)

    def offset_keys(self):
        return sorted(self.specs, key=lambda k: self.specs[k]["data_offsets"])

    def get_slice(self, key):
        return _SliceInfo(self.specs[key])

    def get_tensor(self, key, dtype=None):
        import torch
        spec = self.specs[key]
        offset, end = spec["data_offsets"]
        tensor = torch.empty(spec["shape"], dtype=self.dtypes[key], device="cpu")
        if end > offset:
            self.file.seek(self.start + offset)
            # Use a byte view for BF16 and float8, which NumPy cannot represent.
            buf = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
            while buf:
                n = self.file.readinto(buf)
                if not n:
                    raise EOFError(f"Short checkpoint read for {key}")
                buf = buf[n:]
        return tensor.to(device=self.device, dtype=dtype)
