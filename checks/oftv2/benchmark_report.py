"""Build or audit a contact-sheet release from an explicit JSON selection."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageDraw, ImageFont, ImageOps

SIDE = 512
HEADER = 38


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(root: Path, name: str) -> Path:
    """Only accept portable relative paths below root, including on Windows."""
    if not name or "\\" in name or ":" in name or PureWindowsPath(name).anchor:
        raise ValueError(name)
    path = root
    for part in name.split("/"):
        if part in {"", ".", ".."} or part.endswith((" ", ".")):
            raise ValueError(name)
        path /= part
        if path.is_symlink():
            raise ValueError(name)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(name)
    return path


def copy_verified(source: Path, dest: Path) -> None:
    with source.open("rb") as src, dest.open("xb") as out:
        shutil.copyfileobj(src, out)
    if dest.stat().st_size != source.stat().st_size or digest(dest) != digest(source):
        raise ValueError(f"Copy mismatch for {source}")


def save(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tile(source: Path, label: str, crop: list[int] | None):
    font = ImageFont.load_default(size=20)
    if not label or "\n" in label or font.getlength(label) > SIDE - 24:
        raise ValueError(f"Invalid label {label!r}")
    panel = Image.new("RGB", (SIDE, SIDE + HEADER), "#25292e")
    ImageDraw.Draw(panel).text((12, 7), label, font=font, fill="white")
    with Image.open(source) as im:
        size = im.size
        if crop:
            x, y, right, bottom = crop
            if not (0 <= x < right <= im.width and 0 <= y < bottom <= im.height):
                raise ValueError(crop)
            view = im.crop(crop)
            if max(view.size) > SIDE:
                raise ValueError("Detail crop must fit at native scale")
        else:
            view = ImageOps.contain(im, (SIDE, SIDE), Image.Resampling.LANCZOS)
        panel.paste(
            view, ((SIDE - view.width) // 2, HEADER + (SIDE - view.height) // 2)
        )
    return panel, list(size)


def metadata(graph: dict) -> dict:
    sampler = next(
        (v["inputs"] for v in graph.values() if v["class_type"] == "KSampler"), {}
    )
    adapter = next(
        (
            v["inputs"]
            for v in graph.values()
            if v["class_type"] == "LoraLoaderModelOnly"
        ),
        {},
    )
    result = {
        k: sampler.get(k) for k in ("seed", "steps", "cfg", "scheduler", "denoise")
    }
    for key, field in [("positive", "prompt"), ("negative", "negative_prompt")]:
        node = sampler.get(key, [None])[0]
        result[field] = graph.get(str(node), {}).get("inputs", {}).get("text")
    result["sampler"] = sampler.get("sampler_name")
    result["adapter_strength"] = (
        adapter.get("strength_model") if adapter or not graph else 0
    )
    result["checkpoint"] = (
        PureWindowsPath(adapter["lora_name"]).name if adapter else None
    )
    return result


def build(root: Path, recipe: Path, output: Path) -> None:
    spec = read(recipe)
    if ".." in output.parts or any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError(output)
    if not spec["sheets"]:
        raise ValueError("No sheets selected")
    output.mkdir()
    (output / "configs").mkdir()
    (output / "evidence").mkdir()
    copy_verified(recipe, output / "configs/selection.json")
    manifest = {"files": {}, "sources": {}, "sheets": [], "tiles": []}
    hashes = manifest["sources"]

    def record(name):
        if name not in hashes:
            hashes[name] = digest(relative(root, name))
        return hashes[name]

    for name in spec.get("sources", []):
        record(name)
    reports = {}
    for sheet in spec["sheets"]:
        cols = sheet["columns"]
        if cols < 1:
            raise ValueError("Columns must be positive")
        rows, remainder = divmod(len(sheet["tiles"]), cols)
        if not rows or remainder:
            raise ValueError("Incomplete grid")
        name = "evidence/" + sheet["name"] + ".webp"
        dest = relative(output, name)
        canvas = Image.new("RGB", (cols * SIDE, rows * (SIDE + HEADER)))
        for index, item in enumerate(sheet["tiles"]):
            row, col = divmod(index, cols)
            source = item["source"]
            graph = item.get("graph")
            if graph:
                record(graph)
            data = metadata(read(relative(root, graph)) if graph else {})
            image, size = tile(relative(root, source), item["label"], item.get("crop"))
            canvas.paste(image, (col * SIDE, row * (SIDE + HEADER)))
            checkpoint = item.get("checkpoint_path")
            sha = record(checkpoint) if checkpoint else None
            if sha and data["checkpoint"] and sha[:16] not in data["checkpoint"]:
                raise ValueError(f"Checkpoint mismatch for {source}")
            report = item.get("report")
            if report:
                record(report)
                if report not in reports:
                    reports[report] = read(relative(root, report))["cases"]
                case = reports[report][Path(source).stem]
                if case["status"] != "PASS" or case["sha256"] != record(source):
                    raise ValueError(f"Unverified image {source}")
            fields = {
                key: item.get(key)
                for key in (
                    "run_id",
                    "epoch",
                    "source_commit",
                    "score",
                    "comment",
                    "crop",
                )
            }
            manifest["tiles"].append(
                {
                    **fields,
                    **item,
                    **data,
                    "sheet": name,
                    "row": row,
                    "column": col,
                    "dimensions": size,
                    "sha256": record(source),
                    "checkpoint_sha256": sha,
                }
            )
        with dest.open("xb") as stream:
            canvas.save(stream, "WEBP", quality=90, method=6)
        manifest["sheets"].append(
            {"path": name, "dimensions": list(canvas.size), "sha256": digest(dest)}
        )
    for name in spec.get("include", []):
        path = relative(output, name)
        path.parent.mkdir(exist_ok=True, parents=True)
        copy_verified(relative(recipe.parent.parent, name), path)
    manifest["files"] = {
        p.relative_to(output).as_posix(): digest(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
    }
    save(output / "manifest.json", manifest)


def validate(output: Path, root: Path | None = None) -> None:
    manifest = read(output / "manifest.json")
    for base, entries in [(output, manifest["files"]), (root, manifest["sources"])]:
        if base:
            for name, expected in entries.items():
                if digest(relative(base, name)) != expected:
                    raise ValueError(f"Hash mismatch for {name}")
    positions = set()
    for sheet in manifest["sheets"]:
        name = sheet["path"]
        with Image.open(relative(output, name)) as im:
            im.load()
            if (
                list(im.size) != sheet["dimensions"]
                or manifest["files"][name] != sheet["sha256"]
            ):
                raise ValueError(name)
            positions.update(
                (name, r, c)
                for r in range(im.height // (SIDE + HEADER))
                for c in range(im.width // SIDE)
            )
    for entry in manifest["tiles"]:
        positions.remove((entry["sheet"], entry["row"], entry["column"]))
        for field, key in [
            ("source", "sha256"),
            ("checkpoint_path", "checkpoint_sha256"),
        ]:
            if entry[key] != manifest["sources"].get(entry.get(field)):
                raise ValueError(entry[field])
    if positions:
        raise ValueError("Unmapped tiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Original workspace or archive workspace"
    )
    parser.add_argument(
        "--recipe", type=Path, help="Omit to verify an existing release"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    print(f"OFTv2 historical evidence: {args.output}", flush=True)
    if args.recipe:
        if not args.root:
            parser.error("Building requires --root")
        build(args.root, args.recipe, args.output)
    validate(args.output, args.root)
    manifest = read(args.output / "manifest.json")
    print(f"PASS: {len(manifest['files'])} public file hashes")
    print(f"PASS: {len(manifest['sheets'])} contact sheets (decode, dimensions, hashes)")
    print(f"PASS: {len(manifest['tiles'])} tile positions and recorded source links")
    if args.root:
        print(f"PASS: {len(manifest['sources'])} original source hashes")
    else:
        print(f"NOT RUN: {len(manifest['sources'])} original source hashes (no --root)")
    print("NOT RUN: OFTv2 training, inference, numerical and visual quality validation")
    elapsed = time.perf_counter() - started
    print(f"Historical evidence verification passed in {elapsed:.2f}s")
