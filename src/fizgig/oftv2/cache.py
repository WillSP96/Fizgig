"""Identities for derived OFTv2 conditioning and teacher predictions."""

import os

import torch

from fizgig.oftv2.reference_config import digest
from fizgig.oftv2.trainer import file_identity


def auxiliary_text_key(encoder_path):
    """Stat large encoder shards and hash local tokenizer inputs without network access."""
    from huggingface_hub import try_to_load_from_cache

    from fizgig.moss_image.embedder import TOKENIZER_REPO
    from fizgig.moss_image.model import _files

    shards = _files(os.fspath(encoder_path))
    if not shards:
        raise FileNotFoundError(f"No MOSS text encoder weights at {encoder_path}")
    tokenizer = {}
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
    ):
        path = try_to_load_from_cache(TOKENIZER_REPO, f"tokenizer/{name}")
        if isinstance(path, str):
            tokenizer[name] = file_identity(path, content=True)
    return digest(
        ["moss-text-v1", [file_identity(p) for p in shards], TOKENIZER_REPO, tokenizer]
    )[:24]


def teacher_runtime(hardware, strict):
    """Scope prediction reuse to the execution environment, independent of resume policy."""
    cuda = torch.backends.cuda
    return {
        "device": {k: hardware.get(k) for k in ("name", "capability", "cuda", "hip")},
        "strict": strict,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "tf32": cuda.matmul.allow_tf32,
        "cudnn": torch.backends.cudnn.version(),
        "sdpa": [
            cuda.flash_sdp_enabled(),
            cuda.mem_efficient_sdp_enabled(),
            cuda.math_sdp_enabled(),
            cuda.cudnn_sdp_enabled(),
        ],
    }
