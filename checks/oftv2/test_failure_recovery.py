"""Fault injection at OFTv2 device, reader and training boundaries."""

import os

import pytest
import torch
from safetensors.torch import save_file

from fizgig.families import train
from fizgig.krea2 import safetensors_utils
from fizgig.moss_image import model
from fizgig.oftv2 import hardware, numerics, stream_probe


@pytest.mark.parametrize(
    "stage,error,fallback",
    [
        ("mm", NotImplementedError("missing kernel"), True),
        ("mm", RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED"), True),
        ("mm", torch.OutOfMemoryError("unsupported allocation"), False),
        ("mm", RuntimeError("driver requires restart"), False),
        ("mm", RuntimeError("illegal memory access in unsupported operation"), False),
        ("allocation", RuntimeError("unsupported allocator"), False),
        ("sync", RuntimeError("unsupported driver"), False),
    ],
)
def test_int8_fallback_only_for_missing_kernel(monkeypatch, stage, error, fallback):
    cleanup = []

    def fail(*args, **kwargs):
        raise error

    def allocate(shape, **kwargs):
        return torch.empty((), dtype=torch.int8).expand(shape)

    def mm(a, b):
        return torch.tensor(a.shape[1], dtype=torch.int32).expand(
            a.shape[0], b.shape[1]
        )

    monkeypatch.setattr(torch, "ones", fail if stage == "allocation" else allocate)
    monkeypatch.setattr(torch, "_int_mm", fail if stage == "mm" else mm, raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleanup.append(True))
    if fallback:
        assert hardware.probe_int8() == (False, str(error))
    else:
        with pytest.raises(RuntimeError) as caught:
            hardware.probe_int8()
        assert caught.value is error
    assert cleanup == [True]


@pytest.mark.parametrize("stage", ["header", "mapping", "read"])
def test_stream_failure_closes_file(tmp_path, monkeypatch, stage):
    path = tmp_path / "model.safetensors"
    if stage == "header":
        path.write_bytes(b"\xff" * 8)
    else:
        save_file({"weight": torch.ones(2, 2)}, path)
    with path.open("rb") as handle:
        monkeypatch.setattr(
            safetensors_utils, "open", lambda *args, **kwargs: handle, raising=False
        )
        if stage == "read":
            reader = stream_probe.Reader(path, {"weight": (2, 2)})
            tiny = torch.nn.Linear(2, 2, bias=False, device="meta")

            def fail(*args, **kwargs):
                raise OSError("interrupted read")

            monkeypatch.setattr(reader, "get_tensor", fail)
            monkeypatch.setattr(
                stream_probe, "stream_dit", lambda *_: (tiny, reader, torch.bfloat16)
            )
            with pytest.raises(OSError, match="interrupted read"):
                stream_probe.load_bf16(None, path, "cpu")
        else:
            with pytest.raises(ValueError):
                stream_probe.Reader(path, {"weight": (1, 2)})
        assert handle.closed


def test_failed_training_restores_numeric_policy(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def snapshot():
        return (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.flash_sdp_enabled(),
            model.sdpa_kernel,
        )

    before = snapshot()
    with (
        pytest.raises(RuntimeError, match="training failed"),
        numerics.execution("math", True, True),
    ):
        assert snapshot()[0] == ":4096:8"
        assert torch.are_deterministic_algorithms_enabled()
        assert model.sdpa_kernel is not before[-1]
        raise RuntimeError("training failed")
    assert snapshot() == before


def test_failed_dop_teacher_restores_swapping_and_adapter():
    events = []

    class Driver:
        def noise_latents(self, *args, **kwargs):
            return {}

        def block_swap_mode(self, dit, inference):
            events.append(("inference", inference))

        def set_trainable_multiplier(self, value):
            events.append(("multiplier", value))

        def predict(self, *args):
            assert not torch.is_grad_enabled()
            raise RuntimeError("teacher failed")

    driver = Driver()
    with pytest.raises(RuntimeError, match="teacher failed"):
        train._dop_step(
            driver,
            None,
            driver,
            None,
            {},
            None,
            weight=1,
            min_t=0,
            max_t=1,
            accum=4,
            swapped=True,
        )
    assert events == [
        ("multiplier", 0),
        ("inference", True),
        ("multiplier", 1),
        ("inference", False),
    ]
