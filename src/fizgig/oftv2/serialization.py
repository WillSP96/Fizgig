"""Compact FP32 OFTv2 export and strict weight-only restore."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from collections.abc import Mapping
import torch
from safetensors.torch import save_file, load_file
from safetensors import safe_open
from .rotation import OFTv2Rotation

SUFFIX = '.oft_R.weight'
SCALED = '.oft_R.scaled_oft'


def _expected(adapters: Mapping[str, OFTv2Rotation]):
    if not adapters:
        raise ValueError('no adapters supplied')
    result = {}
    for stem, module in adapters.items():
        if not isinstance(stem, str) or not stem or stem.endswith(SUFFIX) or not isinstance(module, OFTv2Rotation):
            raise ValueError('invalid key stem or adapter')
        result[stem + SUFFIX] = module
    return result


def adapter_tensors(adapters: Mapping[str, OFTv2Rotation]):
    tensors = {}
    for key, module in _expected(adapters).items():
        t = module.weight.detach().to(device='cpu', dtype=torch.float32).contiguous().clone()
        if not torch.isfinite(t).all():
            raise ValueError(f'nonfinite generator: {key}')
        tensors[key] = t
        if module.scaled:
            tensors[key[:-len(SUFFIX)] + SCALED] = torch.tensor(True)
    return tensors


def save_adapters(path, adapters: Mapping[str, OFTv2Rotation], metadata=None):
    tensors = adapter_tensors(adapters)
    sizes = {m.block_size for m in adapters.values()}
    if len(sizes) != 1:
        raise ValueError("mixed OFTv2 block sizes")
    md = {k: str(v) for k, v in (metadata or {}).items()}
    scaled = {m.scaled for m in adapters.values()}
    if len(scaled) != 1:
        raise ValueError("mixed scaled/unscaled rotations")
    md.update(network_type="oftv2", rotation="scaled_neumann5" if next(iter(scaled)) else "unscaled_neumann5", oftv2_block_size=str(next(iter(sizes))), oftv2_format="1")
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(tensors, str(tmp), metadata=md)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def load_adapters(path, adapters: Mapping[str, OFTv2Rotation]):
    expected = _expected(adapters)
    with safe_open(str(path), framework='pt', device='cpu') as f:
        md = f.metadata() or {}
    convention = 'scaled_neumann5' if next(iter(expected.values())).scaled else 'unscaled_neumann5'
    if md.get('network_type') != 'oftv2' or md.get('rotation') != convention:
        raise ValueError('unsupported or missing OFTv2 format metadata')
    if md.get('oftv2_format') != '1' or any(md.get('oftv2_block_size') != str(m.block_size) for m in expected.values()):
        raise ValueError('unsupported OFTv2 format or block size')
    actual = load_file(str(path), device='cpu')
    flags = {k[:-len(SUFFIX)] + SCALED for k,m in expected.items() if m.scaled}
    wanted = set(expected) | flags
    if set(actual) != wanted:
        raise ValueError(f'key mismatch: missing={sorted(wanted-set(actual))}, extra={sorted(set(actual)-wanted)}')
    if any(actual[k].dtype != torch.bool or actual[k].ndim != 0 or not bool(actual[k]) for k in flags):
        raise ValueError('Invalid scaled OFT flag')
    # Validate every tensor before altering any parameter.
    for key, module in expected.items():
        t = actual[key]
        if t.shape != module.weight.shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError(f'invalid tensor: {key}')
    aliases = {}
    for key, module in expected.items():
        if id(module) in aliases and not torch.equal(actual[key], actual[aliases[id(module)]]):
            raise ValueError('Shared QKV restore requires identical packed generators')
        aliases[id(module)] = key
    for key, module in expected.items():
        module.weight.copy_(actual[key])
    return len(expected)
