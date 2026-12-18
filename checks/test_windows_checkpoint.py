"""CPU-only checks for the opt-in Windows checkpoint reader."""
import json
import struct

import numpy as np
import pytest
import safetensors.torch
import torch

from fizgig.utils import checkpoint


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "model.safetensors"
    data = {
        "embed_tokens.weight": torch.arange(4096, dtype=torch.bfloat16).reshape(1, -1),
        "scale": torch.tensor(0.25),
        "indices": torch.tensor([-1, 1], dtype=torch.int64),
        "empty": torch.empty((2, 0)),
        "mask": torch.tensor([False, True]),
        "byte": torch.tensor([255], dtype=torch.uint8),
    }
    safetensors.torch.save_file(data, str(path), metadata={"family": "toy"})
    return path, data


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setattr(checkpoint, "platform", "win32")
    monkeypatch.setenv("FIZGIG_WINDOWS_MEMORY_GUARD", "1")

    def unexpected(*args, **kwargs):
        pytest.fail("Windows guard attempted a mapped load")

    monkeypatch.setattr(safetensors, "safe_open", unexpected)
    monkeypatch.setattr(safetensors.torch, "load_file", unexpected)
    monkeypatch.setattr(np, "memmap", unexpected)


@pytest.mark.parametrize("platform,value", [("win32", None), ("win32", "0"), ("linux", "1")])
def test_native_by_default(monkeypatch, platform, value):
    monkeypatch.setattr(checkpoint, "platform", platform)
    if value is None:
        monkeypatch.delenv("FIZGIG_WINDOWS_MEMORY_GUARD", raising=False)
    else:
        monkeypatch.setenv("FIZGIG_WINDOWS_MEMORY_GUARD", value)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda path, device: (path, device))
    monkeypatch.setattr(safetensors, "safe_open", lambda path, framework, device: (path, framework, device))
    assert checkpoint.load_file("test", "cpu") == ("test", "cpu")
    assert checkpoint.safe_open("test", "pt") == ("test", "pt", "cpu")


def test_direct_contents_and_cleanup(weights, guarded):
    path, data = weights
    with checkpoint.safe_open(path, "pt") as reader:
        assert reader.metadata() == {"family": "toy"}
        assert reader.keys() == sorted(data)
        assert reader.get_slice("scale").get_shape() == []
        assert reader.get_slice("embed_tokens.weight").get_dtype() == "BF16"
        for key in reversed(reader.keys()):
            torch.testing.assert_close(reader.get_tensor(key), data[key], rtol=0, atol=0)
    loaded = checkpoint.load_file(path, torch.device("cpu"))
    path.unlink()  # no mapping or file handle held by the loaded weights
    torch.testing.assert_close(loaded, data, rtol=0, atol=0)


def test_model_paths(weights, guarded):
    from fizgig.flux3.model import is_quantized
    from fizgig.krea2.embedder import qwen3_vl_size
    from fizgig.vimoo.text import _load_file
    from fizgig.utils.safetensors import load_safetensors
    from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen

    path, data = weights
    assert not is_quantized(path)
    assert qwen3_vl_size(path) == "8b"
    torch.testing.assert_close(_load_file(path), data, rtol=0, atol=0)
    torch.testing.assert_close(load_safetensors(path, "cpu"), data, rtol=0, atol=0)
    cast = load_safetensors(path, "cpu", dtype=torch.float32, disable_mmap=True)
    torch.testing.assert_close(cast, {k: v.float() for k, v in data.items()}, rtol=0, atol=0)
    with MemoryEfficientSafeOpen(path, mmap_cpu=True) as reader:
        assert torch.equal(reader.get_tensor("indices"), data["indices"])


@pytest.mark.parametrize("shape,offsets", [([2], [0, 4]), ([1], [4, 8]), ([-1], [0, 4]), ([1], [0, 8])])
def test_invalid_layout_before_allocation(tmp_path, guarded, monkeypatch, shape, offsets):
    path = tmp_path / "bad.safetensors"
    header = json.dumps({"x": {"dtype": "F32", "shape": shape, "data_offsets": offsets}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("allocated invalid shape"))
    with pytest.raises(ValueError, match="shape or offsets"):
        checkpoint.load_file(path)
    path.unlink()
