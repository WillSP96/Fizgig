"""Run from the instrumented Fizgig root. No training, cache writes or downloads."""

import argparse
import faulthandler
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

KEY = "model.language_model.embed_tokens.weight"
STAGES = ("control", "imports", "cuda", "tokenizer", "meta", "combined")


def inspect_slice(torch):
    """Optional second pass, confined to a disposable child."""
    original = torch.UntypedStorage.__getitem__

    def observed(storage, index):
        print("slice requested", index, flush=True)
        print("storage bytes", storage.nbytes(), "device", storage.device, flush=True)
        address = storage.data_ptr()
        print("storage pointer nonzero", bool(address), flush=True)
        if os.name == "nt" and address and isinstance(index, slice):
            import ctypes as ct
            from ctypes import wintypes as wt

            class Region(ct.Structure):
                _fields_ = [
                    ("base", ct.c_void_p),
                    ("allocation", ct.c_void_p),
                    ("initial", wt.DWORD),
                    ("partition", wt.WORD),
                    ("length", ct.c_size_t),
                    ("state", wt.DWORD),
                    ("protection", wt.DWORD),
                    ("kind", wt.DWORD),
                ]

            query = ct.windll.kernel32.VirtualQuery
            query.argtypes = [ct.c_void_p, ct.POINTER(Region), ct.c_size_t]
            query.restype = ct.c_size_t
            for offset in (0, index.start or 0, (index.stop or storage.nbytes()) - 1):
                region = Region()
                if query(address + offset, ct.byref(region), ct.sizeof(region)):
                    print(
                        "region",
                        offset,
                        "state",
                        hex(region.state),
                        "protect",
                        hex(region.protection),
                        "type",
                        hex(region.kind),
                        "bytes",
                        region.length,
                        flush=True,
                    )
                else:
                    print("VirtualQuery failed", offset, flush=True)
        result = original(storage, index)
        print("storage slice returned", flush=True)
        return result

    torch.UntypedStorage.__getitem__ = observed


def run(stage, path, inspect):
    faulthandler.enable()
    import torch

    if stage != "control":
        from fizgig.families import cache, quant
        from fizgig.scripts import cache_text

        print("cache imports", cache.__name__, cache_text.__name__)
        quant.apply_vram_cap()
        driver = cache.get("moss_image").load_driver()
    import safetensors

    from fizgig.moss_image import cache_trace as trace

    trace.start()
    print(
        "stage",
        stage,
        "safetensors",
        safetensors.__version__,
        "path uses /",
        "/" in path,
    )
    if stage in ("cuda", "combined"):
        print("cuda available", torch.cuda.is_available())
    if stage in ("tokenizer", "combined"):
        from transformers import AutoTokenizer

        from fizgig.moss_image.embedder import TOKENIZER_REPO, ensure_chat_template

        trace.mark("local tokenizer")
        tokenizer = ensure_chat_template(
            driver.from_pretrained(AutoTokenizer, TOKENIZER_REPO, subfolder="tokenizer")
        )
        print("loaded", type(tokenizer).__name__)
    if stage in ("cuda", "combined"):
        trace.mark("free_vram_gb")
        print("free VRAM GiB", quant.free_vram_gb())
    if stage in ("meta", "combined"):
        from fizgig.moss_image.embedder import _Wrapper

        trace.mark("meta model")
        with torch.device("meta"):
            wrapper = _Wrapper()
        print("model", type(wrapper).__name__)
    print(
        "CUDA initialized",
        torch.cuda.is_initialized(),
        "grad",
        torch.is_grad_enabled(),
        "inference",
        torch.is_inference_mode_enabled(),
        "default device",
        torch.get_default_device(),
    )
    trace.mark("safe_open", size=os.path.getsize(path))
    with safetensors.safe_open(path, "pt") as reader:
        trace.mark("opened")
        print("keys", len(reader.keys()))
        if inspect:
            inspect_slice(torch)
        trace.mark("get_tensor", key=KEY)
        tensor = reader.get_tensor(KEY)
        trace.mark("returned", shape=tuple(tensor.shape), dtype=tensor.dtype)
        raw = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
        print("first 4096 bytes SHA256", hashlib.sha256(raw[:4096]).hexdigest())
    trace.mark("done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--child", choices=STAGES, help=argparse.SUPPRESS)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd() / "src"))
    path = (
        args.model
        or json.loads(Path("user_data/prefs.json").read_text(encoding="utf-8-sig"))[
            "moss_image_text_encoder"
        ]
    )
    if not os.path.isfile(path):
        parser.error("Pass --model with the path to the BF16 text encoder")
    if args.child:
        run(args.child, path, args.inspect)
        return 0
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONIOENCODING="utf-8",
    )
    results = {}
    for stage in args.stages:
        print("Starting", stage, flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--child",
            stage,
            "--model",
            path,
        ]
        if args.inspect:
            cmd.append("--inspect")
        result = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        print(result.stdout, flush=True)
        results[stage] = f"0x{result.returncode & 0xFFFFFFFF:08X}"
        print(stage, results[stage], flush=True)
    print("Results", results)
    return int(any(v != "0x00000000" for v in results.values()))


if __name__ == "__main__":
    sys.exit(main())
