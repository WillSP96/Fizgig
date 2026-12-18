"""Legacy presets and the MOSS text cache must retain their pre-OFTv2 behavior."""

from types import SimpleNamespace

import pytest

from fizgig.families import form, launch, quant
from fizgig.families.registry import get
from fizgig.moss_image import embedder
from fizgig.oftv2 import gui, reference_config


def settings(desc, values, folder):
    result = form.inputs(
        desc,
        values,
        models={},
        python="python",
        repo_dir=".",
        image_folder=str(folder),
        cache_root=str(folder / "cache"),
        samples_dir=str(folder / "samples"),
    )
    result.update(DATASET_CONFIG="dataset.toml", LORA_OUTPUT_DIR="output")
    return result


@pytest.mark.parametrize("family", ["moss_image", "klein"])
@pytest.mark.parametrize("method", ["LoRA (standard)", "LoKR (Kronecker)"])
def test_legacy_round_trip_and_method_switch(family, method, tmp_path):
    desc = get(family)
    assert form.DEFAULTS["NETWORK_TYPE"] == "LoRA (standard)"
    assert not form.DEFAULTS["REFERENCE_ON"]
    old = {
        "NETWORK_TYPE": method,
        "NETWORK_DIM": "24",
        "NETWORK_ALPHA": "12",
        "LOKR_FACTOR": "4",
        "LEARNING_RATE": "5e-5",
        "LORA_NAME": "legacy",
    }
    clean = form.apply_preset(desc, {**form.DEFAULTS, "LORA_NAME": "current"}, old)
    stale = {
        **clean,
        "NETWORK_TYPE": gui.LABEL,
        "OFTV2_BLOCK_SIZE": "bad",
        "OFTV2_DETERMINISTIC": True,
        "OFTV2_INIT_WEIGHTS": "missing",
        "REFERENCE_ON": True,
        "REFERENCE_GENERAL_DIR": "missing",
        "OFTV2_DOP_EVERY": "bad",
    }
    switched = form.apply_preset(desc, stale, old)
    saved = form.to_preset(desc, switched)
    assert switched["LORA_NAME"] == "current"
    assert "LORA_NAME" not in saved
    assert all(saved[k] == v for k, v in old.items() if k != "LORA_NAME")
    assert not any(k.startswith(("OFTV2_", "REFERENCE_")) for k in saved)
    assert set(reference_config.DEFAULTS) <= set(form.state(desc, switched)["hidden"])
    base = settings(desc, clean, tmp_path)
    run = settings(desc, switched, tmp_path)
    assert run == base
    command = launch.train_command(desc, run, launch.LaunchPlan())
    assert command == launch.train_command(desc, base, launch.LaunchPlan())
    assert not any(arg.startswith(("--oftv2", "--reference_config")) for arg in command)
    assert ("lokr" in command) == method.startswith("LoKR")
    assert "oftv2=1" not in launch.cache_command(desc, run, "text")


@pytest.mark.parametrize(
    "oft,free,expected",
    [
        (False, 24, (False, False)),
        (False, 10, (True, False)),
        (True, 24, (False, False)),
        (True, 10, (True, False)),
    ],
)
def test_cache_uses_original_text_policy(tmp_path, monkeypatch, oft, free, expected):
    from transformers import AutoTokenizer

    desc = get("moss_image")
    run = settings(desc, {"NETWORK_TYPE": gui.LABEL} if oft else {}, tmp_path)
    cmd = launch.cache_command(desc, run, "text")
    aux = dict(cmd[i + 1].split("=", 1) for i, arg in enumerate(cmd) if arg == "--aux")
    assert "oftv2" not in aux
    assert "oftv2=1" not in launch.cache_command(desc, run, "latents")
    driver = desc.load_driver()
    driver.cache_stage("text", [], SimpleNamespace(batch_size=None), "cpu", aux)
    monkeypatch.setattr(quant, "free_vram_gb", lambda: free)
    monkeypatch.delenv("FIZGIG_WINDOWS_MEMORY_GUARD", raising=False)
    monkeypatch.setattr(embedder, "from_file_wanted", lambda total_ram_gb=None: False)
    monkeypatch.setattr(driver, "from_pretrained", lambda cls, *a, **kw: cls)
    monkeypatch.setattr(embedder, "ensure_chat_template", lambda tok: tok)

    def encode(path, **kw):
        assert kw["tokenizer"] is AutoTokenizer
        return kw["stream"], kw["from_file"]

    monkeypatch.setattr(embedder, "MOSSTextEncoder", encode)
    assert driver.load_text_encoder("stub", "cpu") == expected


@pytest.mark.parametrize("oft", [False, True])
def test_strict_share_validation_is_opt_in(tmp_path, oft):
    desc = get("moss_image")
    values = {"MOSS_LOWNOISE_PCT": "11:7:40:8:0", "LORA_NAME": "legacy"}
    if oft:
        values["NETWORK_TYPE"] = gui.LABEL
    problems = launch.start_problems(desc, settings(desc, values, tmp_path))
    assert any("Clean-end shares" in p for p in problems) == oft


def test_conventional_full_mask_keeps_base_forward(monkeypatch):
    import torch

    driver = get("moss_image").load_driver()
    driver.set_options({})
    calls = []

    def forward(dit, xt, t, cond):
        calls.append(t)
        return torch.zeros_like(xt)

    monkeypatch.setattr(driver, "_forward", forward)
    mask = torch.ones(1, 1, 2, 2)
    x = torch.ones(1, 2, 2, 2)
    prior = SimpleNamespace(weight=1, base=lambda predict: predict())
    loss, _ = driver.training_loss(
        None, x, {}, torch.Generator().manual_seed(7), loss_mask=mask, prior=prior
    )
    assert len(calls) == 2
    expected = torch.randn(x.shape, generator=torch.Generator().manual_seed(7)) - x
    torch.testing.assert_close(loss, expected.square().mean())


def test_disable_remove_and_reattach_preserves_base():
    import torch
    from torch import nn

    from fizgig.families.lora import TRAINABLE, FamilyLoRA

    driver = SimpleNamespace(
        description=get("moss_image"), lora_target_names=lambda model: ["proj"]
    )
    model = nn.Module()
    model.proj = nn.Linear(16, 16, bias=False).requires_grad_(False)
    with torch.no_grad():
        model.proj.weight.copy_(torch.eye(16))
    original = model.proj.weight
    x = torch.eye(16)
    net = FamilyLoRA(model, driver, device="cpu")
    net.add_trainable(16, 16, kind="oftv2", oftv2_compute="fp32")
    with torch.no_grad():
        net.parameters()[0][0, 0] = 0.1
    changed = model.proj(x)
    assert not torch.equal(changed, x)
    net.set_trainable_multiplier(0)
    assert torch.equal(model.proj(x), x)
    net.set_trainable_multiplier(1)
    assert torch.equal(model.proj(x), changed)
    net.remove(TRAINABLE)
    assert torch.equal(model.proj(x), x)
    assert not net.parameters()
    net.set_trainable_multiplier(1)
    assert TRAINABLE not in model.proj.scales
    net.add_trainable(4, 4, kind="lora")
    assert torch.equal(model.proj(x), x)
    assert model.proj.base.weight is original
    assert torch.equal(original, torch.eye(16))


@pytest.mark.parametrize("method", ["LoRA (standard)", "LoKR (Kronecker)", gui.LABEL])
def test_moss_adaptive_preset_and_background_reduction(tmp_path, method):
    desc = get("moss_image")
    values = form.apply_preset(desc, form.DEFAULTS, desc.presets[0][1])
    values.update(
        NETWORK_TYPE=method,
        MASKED_TRAINING=True,
        BACKGROUND_KEPT="To a quarter (fastest)",
    )
    state = form.state(desc, values)
    run = settings(desc, values, tmp_path)
    command = launch.train_command(desc, run, launch.LaunchPlan())
    assert "--masked_training" in command
    assert "BACKGROUND_KEPT" not in state["hidden"]
    assert command[command.index("--background_kept") + 1] == "0.25"
    if method == gui.LABEL:
        assert not run["ADAPTIVE_LR"]
        assert run["LEARNING_RATE"] == 5e-5
        assert "prodigyplus" in state["disabled_choices"]["OPTIMIZER_TYPE"]
    else:
        assert run["ADAPTIVE_LR"]
        assert command[command.index("--adaptive_lr_min") + 1] == "1e-4"
        assert command[command.index("--adaptive_lr_max") + 1] == "2e-4"


@pytest.mark.parametrize(
    "choice, expected",
    [
        ("Auto", "auto"),
        ("Off (send all of it)", "1"),
        ("To half", "0.5"),
        ("To a quarter (fastest)", "0.25"),
    ],
)
def test_oft_background_plan_matches_launch(tmp_path, choice, expected):
    from fizgig.web import batch_plan

    desc = get("moss_image")
    values = dict(
        form.DEFAULTS,
        NETWORK_TYPE=gui.LABEL,
        MASKED_TRAINING=True,
        BACKGROUND_KEPT=choice,
    )
    for enabled in (True, False):
        values["MASKED_TRAINING"] = enabled
        plan = batch_plan.run_for(desc, values, {})
        run = settings(desc, values, tmp_path)
        command = launch.train_command(desc, run, launch.LaunchPlan())
        actual = (
            command[command.index("--background_kept") + 1]
            if "--background_kept" in command
            else "1"
        )
        assert (
            actual == plan.get("background_kept", "1") == (expected if enabled else "1")
        )
