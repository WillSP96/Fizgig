"""Single-file MOSS sources, with source storage independent of runtime precision."""

import json
import logging

import pytest
import torch
from safetensors.torch import save_file

from fizgig.families import form, quant
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.minimax.convrot import rotate
from fizgig.moss_image import model
from fizgig.oftv2 import gui, stream_probe
from fizgig.oftv2.source import WARNING, checkpoint_provenance, training_source

CONFIG = {
    "dim": 64,
    "ffn_dim": 128,
    "num_heads": 4,
    "num_layers": 2,
    "text_dim": 64,
    "freq_dim": 64,
    "latent_channels": 16,
}
BASE = "layers.0.proj.qkv"


def marker(**overrides):
    config = {
        "format": "int8_tensorwise",
        "convrot": True,
        "convrot_groupsize": 4,
        **overrides,
    }
    return torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)


def packed():
    return {
        BASE + ".weight": (torch.arange(192 * 64).reshape(192, 64) % 127 - 63).to(
            torch.int8
        ),
        BASE + ".weight_scale": torch.linspace(0.001, 0.1, 192).reshape(-1, 1),
        BASE + ".comfy_quant": marker(),
    }


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("precision", ["int8", "bf16"])
def test_loaders_and_warning(tmp_path, monkeypatch, caplog, encoded, precision):
    monkeypatch.setattr(model, "MOSS_CONFIG", CONFIG)
    monkeypatch.setenv("FIZGIG_TE_FROM_FILE", "0")
    # Misleading filenames ensure detection uses the file contents.
    path = tmp_path / ("original.safetensors" if encoded else "convrot.safetensors")
    torch.manual_seed(31)
    state = model.MOSSImageDiT(**CONFIG).bfloat16().state_dict()
    if encoded:
        for key in "qkv":
            del state[f"layers.0.proj.{key}.weight"]
        state.update(packed())
    save_file(state, str(path))
    with caplog.at_level(logging.WARNING):
        info = training_source(path, logging.getLogger(__name__))
    assert info["prequantized"] is encoded
    assert (WARNING in caplog.text) is encoded
    for network in (gui.LABEL, "LoRA (standard)", "LoKR (Kronecker)"):
        values = {
            **form.DEFAULTS,
            "NETWORK_TYPE": network,
            "FAMILY_PRECISION": form.launch.PRECISION_LABELS[precision],
        }
        ui = form.state(MOSS_IMAGE, values, base_file=str(path))
        assert (WARNING in ui["notes"].get("NETWORK_TYPE", "")) == (
            encoded and network == gui.LABEL
        )
        assert (
            "FAMILY_PRECISION" not in ui["force"]
            or ui["force"]["FAMILY_PRECISION"] == values["FAMILY_PRECISION"]
        )

    driver = MOSS_IMAGE.load_driver()
    driver.set_options({})
    standard = model.load_moss_dit(
        str(path), device="cpu", config=CONFIG
    ).requires_grad_(False)
    if encoded:
        # The inverse Hadamard is applied to each row before OFT sees the matrix.
        expected = rotate(
            state[BASE + ".weight"].float() * state[BASE + ".weight_scale"], 4
        ).bfloat16()
        for name, block in zip("qkv", expected.chunk(3)):
            assert torch.equal(
                standard.state_dict()[f"layers.0.proj.{name}.weight"], block
            )
    if precision == "int8":
        quant.quantize(standard, driver, precision, "cpu")
        streamed, reader, dtype = stream_probe.stream_dit(driver, str(path))
        with reader, torch.no_grad():
            quant._stream_fill(
                streamed, driver, reader, dtype, str(path), "cpu", precision, 0
            )
        for name, linear in quant._targets(standard, driver):
            assert torch.equal(
                linear._int8_wscale, streamed.get_submodule(name)._int8_wscale
            )
    else:
        streamed = stream_probe.load_bf16(driver, str(path), "cpu")
    torch.testing.assert_close(
        streamed.state_dict(), standard.state_dict(), atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("weight", torch.ones(192, 64)),
        ("weight_scale", None),
        ("weight_scale", torch.ones(191)),
        ("weight_scale", torch.tensor(float("nan"))),
        ("comfy_quant", marker(format="unknown")),
        ("comfy_quant", marker(convrot_groupsize=8)),
        ("comfy_quant", torch.zeros(4, dtype=torch.uint8)),
        ("comfy_quant", None),
    ],
)
def test_bad_storage(tmp_path, key, value):
    tensors = packed()
    if value is None:
        del tensors[BASE + "." + key]
    else:
        tensors[BASE + "." + key] = value
    path = tmp_path / "bad.safetensors"
    save_file(tensors, str(path))
    with pytest.raises(ValueError):
        checkpoint_provenance(path)


def test_unrotated_int8_without_bf16_matrices(tmp_path):
    data = packed()
    data[BASE + ".comfy_quant"] = marker(convrot=False)
    path = tmp_path / "source.safetensors"
    save_file(data, str(path))
    assert checkpoint_provenance(path)["prequantized"]
    expected = {f"layers.0.proj.{k}.weight": (64, 64) for k in "qkv"}
    with stream_probe.Reader(path, expected) as reader:
        dense = data[BASE + ".weight"].float() * data[BASE + ".weight_scale"]
        for key, part in zip(expected, dense.chunk(3)):
            assert torch.equal(reader.get_tensor(key), part.bfloat16())
