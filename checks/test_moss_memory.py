"""CPU checks for MOSS text encoder residency and mapping failures."""

import pytest
import torch
from safetensors.torch import save_file

from fizgig.moss_image.embedder import (
    MOSSTextEncoder,
    QWEN35_9B,
    _Wrapper,
    text_load_policy,
)
from fizgig.web import oom


@pytest.mark.parametrize("guard", [None, "0"])
@pytest.mark.parametrize(
    "total,vram,override,expected",
    [
        (32, 7, "", (True, False)),
        (24, 7, "", (True, True)),
        (30, 7, "", (True, False)),
        (24, 18, "", (False, False)),
        (64, 7, "1", (True, True)),
        (24, 7, "0", (True, False)),
        (64, 24, "1", (False, False)),
    ],
)
def test_original_policy_without_guard(monkeypatch, total, vram, override, expected, guard):
    if guard is None:
        monkeypatch.delenv("FIZGIG_WINDOWS_MEMORY_GUARD", raising=False)
    else:
        monkeypatch.setenv("FIZGIG_WINDOWS_MEMORY_GUARD", guard)
    monkeypatch.setenv("FIZGIG_TE_FROM_FILE", override)
    # A missing path also catches an unexpected file-size probe on the default path.
    assert text_load_policy(
        "missing.safetensors", vram, total_ram_gib=total, available_ram_gib=1
    ) == expected


@pytest.mark.parametrize(
    "total,avail,vram,force,expected",
    [
        (31.15, 20.43, 7.03, "", (True, True)),  # measured failure system
        (64, 48, 7, "", (True, False)),
        (64, 48, 24, "", (False, False)),
        (64, 20, 24, "", (True, True)),  # GPU fits but host staging does not
        (24, 23, 24, "", (True, True)),
        (64, 48, 24, "1", (True, True)),
        (32, 20, 7, "0", (True, False)),
        (32, 20, 24, "0", (False, False)),
    ],
)
def test_loader_policy(tmp_path, monkeypatch, total, avail, vram, force, expected):
    f = tmp_path / "te.safetensors"
    f.touch()
    monkeypatch.setattr("fizgig.utils.checkpoint.platform", "win32")
    monkeypatch.setenv("FIZGIG_WINDOWS_MEMORY_GUARD", "1")
    monkeypatch.setenv("FIZGIG_TE_FROM_FILE", force)
    assert (
        text_load_policy(
            f, vram, total_ram_gib=total, available_ram_gib=avail
        )
        == expected
    )


def test_compact_checkpoint_decode_budget(tmp_path, monkeypatch):
    f = tmp_path / "quant.safetensors"
    f.touch()
    monkeypatch.setattr("fizgig.utils.checkpoint.platform", "win32")
    monkeypatch.setenv("FIZGIG_WINDOWS_MEMORY_GUARD", "1")
    monkeypatch.delenv("FIZGIG_TE_FROM_FILE", raising=False)
    monkeypatch.setattr("os.path.getsize", lambda p: 9 * 1024**3)
    assert text_load_policy(
        f, 24, total_ram_gib=64, available_ram_gib=30
    ) == (True, True)


class Tokenizer:
    chat_template = "test"

    def apply_chat_template(self, turns, **kw):
        return turns[0]["content"]

    def __call__(self, prompt, **kw):
        return {
            "input_ids": torch.tensor(
                [[1, 2, 3] if prompt == "short" else [3, 2, 4, 5, 6]]
            )
        }


@pytest.mark.parametrize("prefix", ["", "model."])
def test_exact_disk_streamed_qwen_bf16(tmp_path, prefix):
    cfg = {
        **QWEN35_9B,
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "partial_rotary_factor": 0.5,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
    }
    torch.manual_seed(41)
    m = _Wrapper(cfg).eval().to(torch.bfloat16)
    path = tmp_path / "te.safetensors"
    save_file(
        {prefix + k: v.contiguous() for k, v in m.state_dict().items()}, str(path)
    )
    kw = dict(device="cpu", tokenizer=Tokenizer(), cfg=cfg)
    full = MOSSTextEncoder(str(path), **kw)
    ram = MOSSTextEncoder(str(path), stream=True, **kw)
    disk = MOSSTextEncoder(str(path), stream=True, from_file=True, **kw)
    prompts = ["short", "long"]
    expected = full.encode(prompts)
    for _ in range(2):
        actual = disk.encode(prompts)
        assert all(
            torch.equal(a, b) and a.dtype == torch.bfloat16 and torch.isfinite(a).all()
            for a, b in zip(actual, expected)
        )
        assert all(torch.equal(a, b) for a, b in zip(ram.encode(prompts), expected))
        assert all(p.is_meta for layer in disk.model.layers for p in layer.parameters())
    assert torch.equal(disk.encode_one("short"), expected[0])


@pytest.mark.parametrize(
    "message", ["OSError: os error 1455", "RuntimeError: invalid python storage"]
)
def test_mapping_error(message):
    watch = oom.Watch()
    watch.feed("[MOSS text] Mapping encoder weights on Windows")
    watch.feed(message)
    assert "FIZGIG_TE_FROM_FILE=1" in oom.mapping_advice(1, watch)
    assert not oom.mapping_advice(0, watch)


def test_access_violation_only_during_mapping():
    watch = oom.Watch()
    assert not oom.mapping_advice(3221225477, watch)
    watch.feed("[MOSS text] Mapping encoder weights on Windows")
    assert "uncertain" in oom.mapping_advice(3221225477, watch)
    assert "uncertain" in oom.mapping_advice(-1073741819, watch)
    assert not oom.mapping_advice(1, watch)
    watch.feed("[MOSS text] Encoder mapping complete")
    assert not oom.mapping_advice(3221225477, watch)
