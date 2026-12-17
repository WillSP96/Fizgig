"""Local Windows qualification using the approved benchmark package and cached inputs."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "OFT_Success_First_External"
RUN = PACKAGE / "runs" / "oft_success_first_external_v1"
DATA = RUN / "dataset"
APPROVED = "708c62fc3a773b7a42135360e199ae98b80df866406c3e95a21423bcad438a2b"


def prepare(out, full):
    from fg.train_success import args_for
    from shared import read, setflag, toml, verify

    benchmark = read(PACKAGE / "benchmark.json")
    manifest = read(verify(DATA / "approved_manifest.json", APPROVED))
    for role in ("base", "text", "vae"):
        verify(benchmark["paths"][role], benchmark["models"][role]["sha256"])
    kind = "concept" if full else "qualification"
    recorded = read(RUN / "report.json")["caches"]
    hashes = {
        PureWindowsPath(path).name: value
        for files in recorded.values()
        for path, value in files.items()
    }
    folder = DATA / kind
    cache = out / "cache"
    dataset = toml(folder, cache, out / "training.toml")
    selected = [
        r for r in manifest["concept"] if (folder / (r["id"] + ".png")).exists()
    ]
    if len(selected) != (128 if full else 8):
        raise ValueError("Approved training inputs missing")
    for row in selected:
        for name, expected in row["files"].items():
            verify(folder / name, expected)
        for suffix in (
            "_1024x1024_mossimage.safetensors",
            "_mossimage_te.safetensors",
        ):
            source = DATA / (kind + "_cache") / (row["id"] + suffix)
            shutil.copy2(verify(source, hashes[source.name]), cache / source.name)
    banks = []
    bank_cache = out / "bank_cache"
    bank_cache.mkdir()
    for group, count, weight in (("universal", 3, 0.5), ("related", 1, 1.0)):
        rows = [r["id"] for r in manifest["bank"] if r["group"] == group]
        for stem in rows:
            for suffix in (
                "_1024x1024_mossimage.safetensors",
                "_mossimage_te.safetensors",
            ):
                source = DATA / "bank_cache" / (stem + suffix)
                shutil.copy2(
                    verify(source, hashes[source.name]), bank_cache / source.name
                )
        banks.append(
            dict(
                group="general" if group == "universal" else group,
                rows=rows,
                weight=weight,
                count=count,
                noise=8,
                cache=str(bank_cache),
            )
        )
    config = out / "references.json"
    config.write_text(json.dumps(banks), encoding="utf-8")
    cmd = args_for(
        benchmark, benchmark["paths"], dataset, out, {"scale": 1.0}, 8 if full else 2
    )
    setflag(cmd, "--save_every_n_epochs", 2 if full else 1)
    return [
        sys.executable,
        str(ROOT / "src/fizgig/families/train.py"),
        *cmd,
        "--reference_config",
        str(config),
    ]


def train(out, full):
    import torch
    from oft_audit import audit_export
    from shared import setflag, write

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Windows qualification")
    out.mkdir(parents=True, exist_ok=False)
    cmd = prepare(out, full)

    def execute(args, folder):
        start = time.monotonic()
        with (folder / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                args,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={
                    **os.environ,
                    "FIZGIG_OFTV2_LOSS_LOG": "1",
                    "PYTHONIOENCODING": "utf-8",
                },
            )
        report = audit_export(folder / "probe.safetensors")
        report["seconds"] = time.monotonic() - start
        text = (folder / "training.log").read_text(encoding="utf-8", errors="replace")
        report["memory"] = [
            json.loads(line.split("epoch memory: ", 1)[1])
            for line in text.splitlines()
            if "epoch memory: " in line
        ]
        report["prior_steps"] = text.count("[preservation] concept=")
        report["reference_steps"] = text.count("[references] step=")
        report["dop_steps"] = sum(
            int(n) for n in re.findall(r"preservation loss \S+ over (\d+) step", text)
        )
        expected = 1024 if full else 8 if "--resume" in args else 16
        if (report["prior_steps"], report["reference_steps"], report["dop_steps"]) != (
            expected,
            expected // 4,
            expected // 4,
        ):
            raise RuntimeError(
                "Preservation cadence differs from the approved runner. Inspect training.log"
            )
        if not report["memory"] or any(
            r["int8_fallback_calls"] for r in report["memory"]
        ):
            raise RuntimeError("Missing epoch telemetry or unexpected INT8 fallback")
        write(folder / "validation.json", report)

    execute(cmd, out)
    if not full:
        resumed = out / "resumed"
        resumed.mkdir()
        setflag(cmd, "--output_dir", resumed)
        execute(cmd + ["--resume", str(out / "probe-000001-state")], resumed)
        from safetensors.torch import load_file

        diffs = {}
        for name in ("probe.safetensors", "probe-raw.safetensors"):
            a, b = load_file(str(out / name)), load_file(str(resumed / name))
            diffs[name] = max((a[k] - b[k]).abs().max().item() for k in a)
        write(out / "resume_max_abs.json", diffs)
        print("Review raw and EMA resume differences", diffs)


def comfy(out, url, loras, full):
    from comfy_api import Server
    from reference_api import compare, require
    from runner import graph, inference, stage_adapter
    from sentinel_policy import evaluate
    from shared import read, sha, write

    benchmark = read(PACKAGE / "benchmark.json")
    work = out / ("evaluation" if full else "sentinel")
    work.mkdir(exist_ok=True)
    report_path = work / "report.json"
    report = read(report_path) if report_path.is_file() else {"cases": {}}

    def flush():
        write(report_path, report)

    def run(key, adapter=None, strength=1.0):
        return graph(
            benchmark,
            work,
            key,
            benchmark["prompts"]["render_trigger"],
            42,
            25,
            adapter,
            strength,
        )

    server = Server(url, work, report, flush, 1200)

    sentinel_hash = benchmark["sentinel"]["sha256"]
    original = next(
        (
            candidate
            for candidate in (
                ROOT
                / "OFTv2_Overnight"
                / "runs"
                / PureWindowsPath(benchmark["workspace"]).name
                / "images"
                / "sentinel_base.png",
                RUN / "images" / "sentinel_base.png",
            )
            if candidate.is_file() and sha(candidate) == sentinel_hash
        ),
        None,
    )
    if original is None:
        raise RuntimeError(
            "The benchmark sentinel image is missing or has changed in the local package."
        )
    base = server.generate("base", run("base"))
    evaluate(server, report, flush, original, base, run("sentinel_repeat_v2"))
    args = argparse.Namespace(lora_dir=loras)

    def stage(path):
        return stage_adapter(args, server, path, "integration", sha(path))

    adapter = stage(out / "probe.safetensors")
    for strength in (0, 1):
        key = f"strength_{strength}"
        image = server.generate(key, run(key, adapter, strength))
        report[key] = compare(image, base)
        flush()
    require(report["strength_0"]["pixel_mae"] <= 0.5, "Zero strength differs from base")
    require(
        report["strength_1"]["pixel_mae"]
        > max(0.01, report["strength_0"]["pixel_mae"]),
        "Adapter effect unresolved",
    )
    if full:
        inference(
            server,
            benchmark,
            work,
            report,
            flush,
            "base",
            benchmark["final"],
            50,
            benchmark["seeds"],
        )
        for epoch in (2, 4, 8):
            name = f"probe-{epoch:06d}.safetensors"
            (original,) = (RUN / "trials/P_full").glob("*/" + name)
            for label, path in (("original", original), ("integration", out / name)):
                inference(
                    server,
                    benchmark,
                    work,
                    report,
                    flush,
                    f"{label}_E{epoch}",
                    benchmark["final" if epoch == 8 else "core"],
                    50,
                    benchmark["seeds"] if epoch == 8 else [42],
                    stage(path),
                )
    print("Review images and report in", work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "full", "sentinel", "evaluate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:7821")
    parser.add_argument("--loras", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(PACKAGE), str(ROOT / "src")]
    if args.action in ("smoke", "full"):
        train(args.output.resolve(), args.action == "full")
    else:
        if not args.loras or not args.loras.is_dir():
            parser.error("--loras must point to ComfyUI's LoRA directory")
        comfy(args.output.resolve(), args.url, args.loras, args.action == "evaluate")


if __name__ == "__main__":
    main()
