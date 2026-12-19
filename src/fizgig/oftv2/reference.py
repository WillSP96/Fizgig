"""Deterministic MOSS preservation, following the approved success-first runner."""

import hashlib
import logging
import random
import re
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from fizgig.dataset import compact_text
from fizgig.oftv2.reference_config import digest
from fizgig.oftv2.trainer import file_identity

SIGMAS = (0.15, 0.25, 0.375, 0.5, 0.625, 0.75, 0.85, 0.95)
logger = logging.getLogger(__name__)


def scheduled(bank, step, seed):
    count = bank["count"]
    related = bank["group"] == "related"
    slots = [0, 4, 8, 12] + [i for i in range(16) if i % 4]
    if not related:
        slots = slots[1:4] + slots[:1] + slots[4:]
    block, slot = divmod(step, 16)
    if slot not in slots[:count] or not bank["weight"]:
        return None
    pos = block * count + sorted(slots[:count]).index(slot)
    ids = sorted(bank["rows"])
    cycle, j = divmod(pos, len(ids))
    order = list(range(len(ids)))
    random.Random(seed + 700001 + cycle * 101 + related * 17).shuffle(order)
    idx = order[j]
    stem = ids[idx]
    n = bank["noise"]
    realization = (idx + cycle) % n
    sigma = SIGMAS[realization] if n == 8 else (realization + 0.5) / n
    data = f"{seed}:{stem}:{realization}".encode()
    noise_seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "little") % (
        2**63 - 1
    )
    return stem, sigma, noise_seed


def cached_target(path, make):
    if path.exists():
        target = load_file(str(path))["prediction"]
    else:
        target = make().detach().float().cpu().contiguous()
        if not torch.isfinite(target).all():
            raise ValueError("Nonfinite reference teacher prediction")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            save_file({"prediction": target}, str(tmp))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if target.dtype != torch.float32 or not torch.isfinite(target).all():
        raise ValueError(f"Invalid cached teacher prediction {path}")
    return target


def drain(dit):
    offloader = getattr(dit, "offloader", None)
    if offloader:
        for index in list(offloader.futures):
            offloader._wait_blocks_move(index)
        torch.cuda.synchronize()


class References:
    def __init__(self, banks, seed, identity, *, runtime=None):
        if (
            not banks
            or len(banks) > 2
            or len({b["group"] for b in banks}) != len(banks)
        ):
            raise ValueError("Expected one or two distinct reference banks")
        self.banks = banks
        self.seed = seed
        self.files = {}
        hashes = {}
        for bank in banks:
            if (
                bank["group"] not in ("general", "related")
                or not bank["rows"]
                or type(bank["count"]) is not int
                or not 1 <= bank["count"] <= 16
                or type(bank["noise"]) is not int
                or not 1 <= bank["noise"] <= 64
                or not 0 <= bank["weight"] < float("inf")
            ):
                raise ValueError(
                    "Invalid reference group, rows, weight, cadence or noise count"
                )
            folder = Path(bank["cache"])
            files = {}
            for item in folder.glob("*_mossimage.safetensors"):
                match = re.fullmatch(r"(.+)_\d+x\d+_mossimage.safetensors", item.name)
                if match:
                    files.setdefault(match[1], []).append(item)
            for stem in bank["rows"]:
                paths = files.get(stem, [])
                if len(paths) != 1:
                    raise ValueError(
                        f"Expected one cached reference latent for {stem} in {folder}"
                    )
                text = folder / f"{stem}_mossimage_te.safetensors"
                pair = (paths[0], text)
                key = (bank["group"], stem)
                hashes[str(key)] = [file_identity(p, content=True) for p in pair]
                self.files[key] = pair
            logger.info(
                "[references] %s: %d cached inputs, %d passes per 16 microbatches",
                bank["group"],
                len(bank["rows"]),
                bank["count"],
            )
        self.contract = digest([1, banks, seed, identity, hashes])
        # Runtime differences require fresh targets but do not change the dataset contract.
        self.identity = digest(
            [2, identity, runtime, hashes, [b["cache"] for b in banks]]
        )

    def backward(self, step, driver, dit, teacher, device, accum):
        for bank in self.banks:
            sample = scheduled(bank, step, self.seed)
            if sample is None:
                continue
            stem, sigma, noise_seed = sample
            lp, cp = self.files[bank["group"], stem]
            (latent,) = [
                v for k, v in load_file(str(lp)).items() if k.startswith("latent_")
            ]
            x = latent[None].to(device)
            cond = {
                k[6:]: v[None].to(device)
                for k, v in compact_text.load(str(cp)).items()
                if k.startswith("cond__")
            }
            noise = torch.randn(
                x.shape,
                generator=torch.Generator().manual_seed(noise_seed),
                dtype=torch.float32,
            )
            state = {"xt": (1 - sigma) * x + sigma * noise.to(device), "t": sigma}
            key = digest([self.identity, bank["group"], sample])
            path = lp.parent / "teacher" / (key + ".safetensors")
            drain(dit)

            def predict():
                result = driver.predict(dit, state, cond)
                drain(dit)
                return result

            hit = path.exists()
            target = cached_target(path, lambda: teacher.base(predict))
            pred = driver.predict(dit, state, cond).float()
            if pred.shape != target.shape:
                raise ValueError("Reference prediction and teacher shapes differ")
            loss = torch.nn.functional.mse_loss(pred, target.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite reference loss")
            (loss * bank["weight"] / accum).backward()
            logger.info(
                "[references] step=%d group=%s cache=%s loss=%g weight=%g",
                step + 1,
                bank["group"],
                "hit" if hit else "miss",
                loss.item(),
                bank["weight"],
            )
