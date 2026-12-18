"""Run from Fizgig's root with its existing Python. No downloads or model writes."""

import argparse
import faulthandler
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

KEY = "model.language_model.embed_tokens.weight"
MODES = ("plain", "safe", "storage-small", "storage-full")


def log(*parts):
    print(*parts, flush=True)


def probe(path, mode):
    faulthandler.enable()
    import safetensors
    import torch

    from fizgig.moss_image import cache_trace
    from fizgig.utils.st_meta import _header

    cache_trace.start()
    with path.open("rb") as f:
        header_bytes, header = _header(f)
    entry = header[KEY]
    start, end = entry["data_offsets"]
    size = path.stat().st_size
    first = header_bytes + 8 + start
    last = header_bytes + 8 + end
    if not (
        0 <= start < end
        and last <= size
        and entry["dtype"] == "BF16"
        and end - start == 2 * math.prod(entry["shape"])
    ):
        raise ValueError("Unexpected embedding metadata or invalid file bounds")
    log(
        mode,
        "safetensors",
        safetensors.__version__,
        "file bytes",
        size,
        "embedding",
        entry,
        "absolute offsets",
        first,
        last,
    )
    if mode == "plain":
        from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen

        with MemoryEfficientSafeOpen(str(path)) as reader:
            cache_trace.mark("plain get_tensor")
            tensor = reader.get_tensor(KEY)
    elif mode == "safe":
        cache_trace.mark("safe_open")
        with safetensors.safe_open(str(path), "pt") as reader:
            cache_trace.mark("safe get_tensor")
            tensor = reader.get_tensor(KEY)
    else:
        cache_trace.mark("torch private file mapping")
        storage = torch.UntypedStorage.from_file(str(path), False, size)
        if mode == "storage-small":
            last = min(first + 4096, last)
        cache_trace.mark("storage slice", start=first, stop=last)
        part = storage[first:last]
        cache_trace.mark("slice returned", length=len(part))
        tensor = torch.empty(0, dtype=torch.uint8).set_(part, 0, (last - first,), (1,))
    cache_trace.mark("read returned", shape=tuple(tensor.shape), dtype=tensor.dtype)
    raw = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
    if len(raw) != last - first:
        raise ValueError("Unexpected tensor byte count")
    cache_trace.mark("hash bytes", count=len(raw))
    log("SHA256", hashlib.sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    root = Path.cwd()
    sys.path.insert(0, str(root / "src"))
    path = args.model
    if path is None:
        prefs = json.loads(
            (root / "user_data/prefs.json").read_text(encoding="utf-8-sig")
        )
        path = Path(prefs["moss_image_text_encoder"])
    if not path.is_file():
        parser.error("Pass --model with the path to the single BF16 encoder file")
    if args.mode:
        probe(path, args.mode)
        return
    results = {}
    digests = {}
    for mode in MODES:
        log("Starting", mode)
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--model",
                str(path),
                "--mode",
                mode,
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
        log(result.stdout)
        results[mode] = f"0x{result.returncode & 0xFFFFFFFF:08X}"
        for line in result.stdout.splitlines():
            if line.startswith("SHA256 ") and mode != "storage-small":
                digests[mode] = line.split()[1]
        log(mode, "exit", results[mode])
    log("Exit codes", results)
    log("Full embedding hashes", digests)
    if len(set(digests.values())) > 1:
        log("ERROR: readers returned different bytes")
    return int(
        any(code != "0x00000000" for code in results.values())
        or len(digests) != 3
        or len(set(digests.values())) != 1
    )


if __name__ == "__main__":
    sys.exit(main())
