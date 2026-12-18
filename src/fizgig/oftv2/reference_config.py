"""MOSS reference banks use separate cache jobs and never enter the training dataset."""

import hashlib
import json
import math
from pathlib import Path

from fizgig.dataset.masks import is_mask_file

GROUPS = ("general", "related")
DEFAULTS = {
    "REFERENCE_ON": False,
    "REFERENCE_NOISE": "8",
    "OFTV2_TARGETS": "full",
    "OFTV2_DOP_WEIGHT": "2",
    "OFTV2_DOP_EVERY": "2",
}
for group, weight, frequency in (("GENERAL", "0.5", "3"), ("RELATED", "1", "1")):
    DEFAULTS.update(
        {
            f"REFERENCE_{group}_DIR": "",
            f"REFERENCE_{group}_WEIGHT": weight,
            f"REFERENCE_{group}_COUNT": frequency,
        }
    )


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_share(value):
    raw = str(value).strip().replace("%", "")
    if not raw:
        return
    try:
        parts = [float(part) for part in raw.split(":")]
        if len(parts) not in (1, 3, 4, 5):
            raise ValueError
        if any(not 0 <= n <= 100 for n in parts[:3:2]):
            raise ValueError
        if any(not n.is_integer() or n < 1 for n in parts[1:2] + parts[3:]):
            raise ValueError
        if len(parts) >= 4 and parts[3] < parts[1]:
            raise ValueError
    except ValueError:
        raise ValueError(
            "Clean-end shares must be 0–100%, with positive whole epochs in order."
        ) from None


def dop_settings(values):
    weight = float(values.get("OFTV2_DOP_WEIGHT", 2))
    every = int(str(values.get("OFTV2_DOP_EVERY", 2)))
    if not math.isfinite(weight) or weight < 0 or every < 1:
        raise ValueError(
            "DOP needs a nonnegative weight and a positive microbatch interval."
        )
    return weight, every


def sources(folder, extension):
    if not folder.is_dir():
        raise ValueError(f"Missing reference folder {folder}")
    rows = {}
    for image in sorted(folder.iterdir()):
        if is_mask_file(image):
            continue
        if image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            continue
        caption = image.with_suffix(extension)
        if (
            image.stem in rows
            or not caption.is_file()
            or not caption.read_text(encoding="utf-8-sig").strip()
        ):
            raise ValueError(
                f"Each reference needs a unique stem and a nonempty {extension} caption: {image.name}"
            )
        rows[image.stem] = [
            [p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in (image, caption)
        ]
    if not rows:
        raise ValueError(f"No reference images in {folder}")
    return rows


def validate_isolation(manifest, training_folders):
    """Compare actual dataset roots, including expanded subfolders and aliases."""
    training = {Path(folder).resolve() for folder in training_folders if folder}
    for bank in manifest:
        if not bank.get("folder"):
            raise ValueError("Reference manifest needs a source folder for each bank.")
        folder = Path(bank["folder"]).resolve()
        if folder in training:
            raise ValueError(
                f"The {bank['group']} reference folder is also a training dataset: {folder}. "
                "Move the references outside the training set or disable training on subfolders."
            )


def banks(values):
    if not values.get("REFERENCE_ON"):
        return []
    noise = int(str(values.get("REFERENCE_NOISE", 8)))
    if not 1 <= noise <= 64:
        raise ValueError("Choose 1–64 reference noise realizations.")
    result = []
    seen = {Path(values["image_folder"]).resolve()}
    for group in GROUPS:
        prefix = "REFERENCE_" + group.upper()
        path = str(values.get(prefix + "_DIR", "")).strip()
        if not path:
            continue
        folder = Path(path).resolve()
        if folder in seen:
            raise ValueError(
                "Use separate folders for training and each reference bank."
            )
        seen.add(folder)
        weight = float(values[prefix + "_WEIGHT"])
        count = int(str(values[prefix + "_COUNT"]))
        if not math.isfinite(weight) or weight < 0 or not 1 <= count <= 16:
            raise ValueError(
                f"{group} needs a nonnegative weight and 1–16 passes per 16 microbatches."
            )
        rows = sources(folder, values.get("caption_ext") or ".txt")
        result.append(
            dict(
                group=group,
                folder=str(folder),
                count=count,
                weight=weight,
                noise=noise,
                rows=rows,
            )
        )
    if not result:
        raise ValueError("Choose at least one reference folder.")
    return result
