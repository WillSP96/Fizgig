"""MOSS OFTv2 source validation, independent of the selected training precision."""

import math
import struct
from collections import Counter
from functools import lru_cache
from pathlib import Path

from fizgig.utils.st_meta import read_header

WARNING = (
    "Prequantized model selected — OFTv2 results may be less reliable. "
    "OFTv2 was validated primarily with original BF16 files. Quantization can add numerical error, "
    "reduce base-model preservation and affect how the exported adapter behaves. "
    "For best results use original BF16 weights. You can still select INT8 under Memory & Precision "
    "to reduce VRAM usage. Training can continue with this model."
)
AUX = (".comfy_quant", ".weight_scale", ".input_scale")


@lru_cache(maxsize=8)
def _marked(path, size, mtime_ns):
    header = read_header(path)
    return isinstance(header, dict) and any(key.endswith(AUX) for key in header)


def source_warning(path):
    """The form refreshes frequently. Never map weights or import torch here."""
    if not path:
        return ""
    try:
        p = Path(path)
        stat = p.stat()
        return WARNING if _marked(p, stat.st_size, stat.st_mtime_ns) else ""
    except (OSError, ValueError, TypeError, struct.error):
        return ""  # Training reports missing or invalid files.


def quantized_keys(header):
    return {
        k.removesuffix(".comfy_quant") for k in header if k.endswith(".comfy_quant")
    }


def validate_quantization(reader):
    """Check codes and auxiliary tensors before either loader allocates the model."""
    import torch

    from fizgig.minimax.convrot import parse_comfy_quant

    header = reader.header
    configs = {}
    for base in quantized_keys(header):
        weight = header.get(base + ".weight", {})
        shape = weight.get("shape", [])
        marker = header[base + ".comfy_quant"]
        if (
            weight.get("dtype") != "I8"
            or len(shape) != 2
            or min(shape) <= 0
            or marker["dtype"] != "U8"
            or len(marker["shape"]) != 1
            or not 0 < marker["shape"][0] <= 65536
        ):
            raise ValueError(f"Prequantized MOSS weight or marker is invalid: {base}")
        if base.endswith(".proj.qkv") and shape[0] % 3:
            raise ValueError(f"Invalid fused QKV shape: {base}")
        conf = parse_comfy_quant(reader.get_tensor(base + ".comfy_quant"))
        if not isinstance(conf, dict) or conf.get("format") != "int8_tensorwise":
            raise ValueError(f"Unsupported MOSS quantization format: {base}")
        if type(conf.get("convrot", False)) is not bool:
            raise ValueError(f"Invalid ConvRot flag: {base}")
        if conf.get("convrot"):
            group = conf.get("convrot_groupsize", 256)
            if (
                type(group) is not int
                or group < 4
                or group & (group - 1)
                or group.bit_length() % 2 == 0
                or shape[1] % group
            ):
                raise ValueError(f"Invalid ConvRot group size: {base}")
        for suffix in (".weight_scale", ".input_scale"):
            name = base + suffix
            if suffix == ".input_scale" and name not in header:
                continue
            spec = header.get(name, {})
            if spec.get("dtype") not in ("F32", "F16", "BF16") or spec["shape"] not in (
                [],
                [1],
                [1, 1],
                [shape[0]],
                [shape[0], 1],
            ):
                raise ValueError(f"Missing or malformed scale: {name}")
            scale = reader.get_tensor(name).float()
            if not torch.isfinite(scale).all() or (scale < 0).any():
                raise ValueError(f"Invalid scale: {name}")
        configs[base] = conf
    for k in header:
        if k.endswith(AUX) and k.rsplit(".", 1)[0] not in configs:
            raise ValueError(f"Orphan quantization metadata: {k}")
    return configs


def open_source(path):
    from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen

    class StreamFile(MemoryEfficientSafeOpen):
        def _read_header(self):
            # Construction can fail before Reader enters its context.
            try:
                return super()._read_header()
            except BaseException:
                self.file.close()
                raise

    return StreamFile(str(path), disable_numpy_memmap=True)


def checkpoint_provenance(path):
    """Read the header and small quantization records only."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".safetensors":
        raise ValueError("OFTv2 requires one MOSS safetensors checkpoint")
    counts = Counter()
    matrices = 0
    size = p.stat().st_size
    with open_source(p) as reader:
        header = reader.header
        widths = {"BF16": 2, "F32": 4, "F16": 2, "I8": 1, "U8": 1}
        end = 0
        specs = [(k, v) for k, v in header.items() if k != "__metadata__"]
        for key, spec in sorted(specs, key=lambda item: item[1]["data_offsets"]):
            first, last = spec["data_offsets"]
            shape, dtype = spec["shape"], spec["dtype"]
            if (
                type(first) is not int
                or type(last) is not int
                or first != end
                or not isinstance(shape, list)
                or any(type(n) is not int or n < 0 for n in shape)
                or dtype not in widths
                or last - first != math.prod(shape) * widths[dtype]
            ):
                raise ValueError(f"Invalid MOSS tensor layout or dtype: {key}")
            end = last
        if end + 8 + reader.header_size != size:
            raise ValueError("MOSS checkpoint data length does not match the header")
        configs = validate_quantization(reader)
        for key, spec in specs:
            if key.endswith(".comfy_attention.config") or key in (
                "rope.bands",
                "diffusion_model.rope.bands",
                "model.diffusion_model.rope.bands",
            ):
                continue
            dtype = spec["dtype"]
            counts[dtype] += 1
            if key.endswith(AUX) or (key.endswith(".weight") and key[:-7] in configs):
                continue
            if dtype not in ("BF16", "F32"):
                raise ValueError(f"Unsupported MOSS source tensor {dtype}: {key}")
            if key.endswith(".weight") and len(spec["shape"]) == 2 and dtype == "BF16":
                matrices += 1
    if not matrices and not configs:
        raise ValueError("No BF16 or supported INT8 matrix weights found")
    return {
        "path": str(p.resolve()),
        "bytes": size,
        "source_dtype_counts": dict(counts),
        "bf16_matrices": matrices,
        "prequantized": bool(configs),
    }


def training_source(path, logger):
    info = checkpoint_provenance(path)
    if info["prequantized"]:
        logger.warning("[OFTv2] %s", WARNING)
    return info
