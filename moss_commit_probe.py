"""Run from the instrumented Fizgig root. No training, cache writes or downloads."""

import argparse
import faulthandler
import json
import os
import subprocess
import sys
from pathlib import Path

KEY = "model.language_model.embed_tokens.weight"
STAGES = ("control", "imports", "cuda", "tokenizer", "meta", "combined")


def run(stage, path):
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
    import gc

    size = os.path.getsize(path)
    storage_type = torch.UntypedStorage
    original = storage_type.from_file
    descriptor = vars(storage_type).get("from_file")

    def measured(*args, **kwargs):
        trace.mark(
            "BEFORE torch.from_file",
            shared=kwargs.get("shared"),
            nbytes=kwargs.get("nbytes"),
            fileMiB=round(size / 2**20, 2),
        )
        storage = original(*args, **kwargs)
        trace.mark("AFTER torch.from_file", storage_bytes=storage.nbytes())
        try:
            valid = bool(storage.data_ptr())
        except RuntimeError as exc:
            print("invalid storage inside safe_open:", exc, flush=True)
            raise
        if not valid:
            raise RuntimeError("storage has a null pointer")
        trace.mark("storage valid inside safe_open")
        return storage

    storage_type.from_file = staticmethod(measured)
    try:
        with safetensors.safe_open(path, "pt") as reader:
            trace.mark("safe_open returned", keys=len(reader.keys()))
        del reader
    finally:
        if descriptor is None:
            del storage_type.from_file
        else:
            storage_type.from_file = descriptor
        gc.collect()
        trace.mark("direct map after safe_open cleanup")
        direct = original(path, shared=False, nbytes=size)
        trace.mark(
            "single mapping", valid=bool(direct.data_ptr()), size=direct.nbytes()
        )
    trace.mark("done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument(
        "--stages", nargs="+", choices=STAGES, default=("control", "combined")
    )
    parser.add_argument("--child", choices=STAGES, help=argparse.SUPPRESS)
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
        run(args.child, path)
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
        results[stage] = hex(result.returncode & 0xFFFFFFFF)
        print(stage, results[stage], flush=True)
    print("Results", results)
    return int(any(v != "0x0" for v in results.values()))


if __name__ == "__main__":
    sys.exit(main())
