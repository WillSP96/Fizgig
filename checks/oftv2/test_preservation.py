import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fizgig.families import form, launch
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.families.train import _dop_step, _MaskPrior, _save_state, setup_parser
from fizgig.oftv2 import gui
from fizgig.oftv2.reference import References, cached_target, scheduled
from fizgig.oftv2.reference_config import banks, validate_share
from fizgig.oftv2.rotation import OFTv2Rotation


def test_fp64_reference():
    torch.manual_seed(38)
    layer = OFTv2Rotation(32, compute="fp32")
    layer.weight.data.normal_(std=0.002)
    x = torch.randn(3, 7, 32, requires_grad=True)
    q = layer.skew().double()
    eye = torch.eye(16, dtype=torch.double)
    matrix = (
        eye + 2 * q + 2 * q.matrix_power(2) + 2 * q.matrix_power(3) + q.matrix_power(4)
    )
    expected = torch.einsum(
        "...nk,nkj->...nj", x.double().reshape(3, 7, 2, 16), matrix
    ).reshape_as(x)
    out = layer(x)
    assert layer(x, 0) is x
    torch.testing.assert_close(out, expected.float(), rtol=2e-7, atol=2e-7)
    for g, h in zip(
        torch.autograd.grad(out.sum(), (x, layer.weight)),
        torch.autograd.grad(expected.sum(), (x, layer.weight)),
    ):
        torch.testing.assert_close(g, h, rtol=2e-5, atol=5e-6)
    torch.testing.assert_close(
        matrix.mT @ matrix,
        eye - 2 * q.matrix_power(4) + q.matrix_power(8),
        rtol=0,
        atol=2e-15,
    )


def test_independent_schedule():
    general = dict(group="general", count=3, weight=0.5, noise=8, rows=["g"])
    related = dict(general, group="related", count=1)
    rng = torch.get_rng_state()
    assert [i for i in range(16) if scheduled(general, i, 42)] == [4, 8, 12]
    assert [i for i in range(16) if scheduled(related, i, 42)] == [0]
    assert all(scheduled(dict(related, count=16), i, 42) for i in range(16))
    assert scheduled(dict(related, weight=0), 0, 42) is None
    assert torch.equal(rng, torch.get_rng_state())


def test_reference_and_dop(tmp_path):
    save_file(
        {"latent_2x2": torch.ones(1, 2, 2)},
        str(tmp_path / "a_32x32_mossimage.safetensors"),
    )
    save_file(
        {"cond__hidden_states": torch.ones(2)},
        str(tmp_path / "a_mossimage_te.safetensors"),
    )
    bank = dict(
        group="related", rows=["a"], noise=8, weight=0.5, count=1, cache=str(tmp_path)
    )
    refs = References([bank], 42, "model")
    scale = torch.nn.Parameter(torch.tensor(2.0))
    calls = []

    class Model:
        def set_trainable_multiplier(self, value):
            self.mult = value

        def predict(self, dit, state, cond):
            calls.append((self.mult, torch.is_grad_enabled(), state))
            return state["xt"] + scale * self.mult

        def noise_latents(self, x, gen, **kwargs):
            return {"xt": x}

    model = Model()
    teacher = _MaskPrior(model, None, model, 1, False)
    refs.backward(0, model, None, teacher, "cpu", 4)
    assert scale.grad.item() == pytest.approx(0.5)
    assert calls[0][:2] == (0, False) and calls[1][:2] == (1, True)
    assert calls[0][2] is calls[1][2]
    refs.backward(0, model, None, teacher, "cpu", 4)
    assert len(calls) == 3
    _dop_step(
        model,
        None,
        model,
        torch.ones(1),
        {},
        None,
        weight=0.5,
        min_t=0,
        max_t=1,
        accum=4,
    )
    assert scale.grad.item() == pytest.approx(1.5)
    assert calls[-1][2] is calls[-2][2]
    assert References([bank], 42, "other").contract != refs.contract


def test_atomic_failures(tmp_path):
    path = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError):
        cached_target(path, lambda: torch.tensor(float("nan")))
    assert not path.exists()

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    net = SimpleNamespace(kind="oftv2", save=fail)
    with pytest.raises(OSError):
        _save_state(
            tmp_path, "run", net, None, epoch=1, global_step=1, arch_id="mossimage"
        )
    assert not (tmp_path / "run-000001-state").exists()


@pytest.mark.parametrize(
    "value", ["101", "0:1:5:0", "-1", "11:7", "nan", "11:7:40:8:0"]
)
def test_bad_share(value):
    with pytest.raises(ValueError):
        validate_share(value)


def test_share():
    driver = MOSS_IMAGE.load_driver()
    for raw in ("", "11", "11:7:40", "11:7:40:8", "11:7:40:8:3"):
        validate_share(raw)
        driver.set_options({"lownoise_pct": raw})
        assert driver._share(1) == ("11" if raw else "", False)
    assert [driver._share(i) for i in range(1, 15)] == [("11", False)] * 7 + [
        ("40", False)
    ] * 3 + [("11", True)] + [("40", False)] * 2 + [("11", True)]


def test_form_and_cache_plan(tmp_path, monkeypatch):
    values = {
        **form.DEFAULTS,
        "NETWORK_TYPE": gui.LABEL,
        "REFERENCE_ON": True,
        "FAMILY_DOP": True,
        "OFTV2_DOP_WEIGHT": "0.5",
        "OFTV2_DOP_EVERY": "4",
        "MASKED_TRAINING": True,
        "MASK_PRIOR": "0.25",
        "FAMILY_PRECISION": launch.PRECISION_LABELS["int8"],
    }
    assert "REFERENCE_GENERAL_DIR" not in form.state(MOSS_IMAGE, values)["hidden"]
    assert (
        "REFERENCE_GENERAL_DIR"
        in form.state(MOSS_IMAGE, dict(values, REFERENCE_ON=False))["hidden"]
    )
    values.update(
        image_folder=str(tmp_path / "train"),
        cache_root=str(tmp_path / "cache"),
        DATASET_CONFIG=str(tmp_path / "data.toml"),
        LORA_OUTPUT_DIR=str(tmp_path),
        LORA_NAME="test",
        python="python",
        repo_dir=".",
    )
    with pytest.raises(ValueError):
        banks(values)
    values["REFERENCE_GENERAL_DIR"] = str(tmp_path)
    (tmp_path / "a.png").touch()
    with pytest.raises(ValueError):
        banks(values)
    (tmp_path / "a.txt").write_text("a tree")
    monkeypatch.setattr(launch, "_model", lambda *args: str(tmp_path / "a.png"))
    plan = launch.LaunchPlan(
        dataset_toml="[general]\nresolution = [1024,1024]\n[[datasets]]\n"
    )
    cmd = launch.train_command(MOSS_IMAGE, values, plan)
    launch._reference_stages(MOSS_IMAGE, values, plan, cmd)
    import tomllib

    parsed = tomllib.loads(plan.files[-2][1])
    assert parsed["datasets"][0]["image_directory"] == str(tmp_path)
    assert (
        parsed["datasets"][0]["cache_directory"]
        == json.loads(plan.files[-1][1])[0]["cache"]
    )
    assert len(plan.stages) == 2 and json.loads(plan.files[-1][1])[0]["count"] == 3
    assert cmd[cmd.index("--dop_every") + 1] == "4"
    assert cmd[cmd.index("--mask_prior") + 1] == "0.25"
    assert cmd[cmd.index("--oftv2_compute") + 1] == "fp32"
    assert setup_parser().get_default("reference_config") is None


def test_weight_only_int8_backward():
    from fizgig.modules.int8_train import int8_weight_only_forward

    layer = OFTv2Rotation(16, compute="fp32")
    base = SimpleNamespace(
        weight=torch.eye(16, dtype=torch.int8), bias=None, _int8_wscale=torch.ones(16)
    )
    x = torch.arange(16, dtype=torch.bfloat16)[None]
    y = int8_weight_only_forward(base, layer(x))
    assert torch.equal(x, y)
    y.float().sum().backward()
    assert layer.weight.grad.isfinite().all() and layer.weight.grad.count_nonzero()


@pytest.mark.parametrize("kept", [1.0, 0.5, 0.25])
def test_moss_epoch_resume_all_objectives(tmp_path, kept, monkeypatch):
    from fizgig.families.lora import FamilyLoRA
    from fizgig.families.train import _load_state
    from fizgig.moss_image.model import MOSSImageDiT
    from fizgig.oftv2.trainer import contract, restore_schedule
    from fizgig.training.ema import EMAWeights

    driver = MOSS_IMAGE.load_driver()
    driver.oftv2_training = True
    driver.background_kept = kept
    selections = []
    forward = driver._forward

    def record_forward(dit, xt, t, cond, keep=None):
        if keep is not None:
            selections.append(keep.clone())
        return forward(dit, xt, t, cond, keep)

    monkeypatch.setattr(driver, "_forward", record_forward)
    driver.set_options({"lownoise_pct": "11:7:40:8:3"})

    def initialize():
        torch.manual_seed(70)
        dit = MOSSImageDiT(
            dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=2,
            text_dim=64,
            freq_dim=64,
            latent_channels=16,
        ).requires_grad_(False)
        net = FamilyLoRA(dit, driver, device="cpu")
        net.add_trainable(16, 16, kind="oftv2", oftv2_compute="fp32")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda epoch: 1.0)
        return net, opt, sched, EMAWeights(net, 0.98, on_cpu=True)

    x = torch.ones(1, 16, 16, 16)
    cond = {"hidden_states": torch.ones(1, 5, 64)}
    mask = torch.ones(1, 1, 16, 16)
    save_file(
        {"latent_4x4": x[0, :, :4, :4].contiguous()},
        str(tmp_path / "a_64x64_mossimage.safetensors"),
    )
    save_file(
        {"cond__hidden_states": cond["hidden_states"][0]},
        str(tmp_path / "a_mossimage_te.safetensors"),
    )
    refs = References(
        [
            dict(
                group="general",
                rows=["a"],
                noise=8,
                weight=0.5,
                count=16,
                cache=str(tmp_path),
            )
        ],
        42,
        "tiny",
    )
    net, opt, sched, ema = initialize()

    def settings(net, fraction=kept):
        return contract(
            net,
            epochs=2,
            steps_per_epoch=2,
            accum=2,
            references=refs.contract,
            background_kept=fraction,
        )

    def epoch(net, opt, sched, ema, index):
        prior = _MaskPrior(driver, net.dit, net, 0.25, False)
        gen = torch.Generator().manual_seed(42 + index)
        opt.zero_grad()
        for i in range(2):
            step = index * 2 + i
            loss, _ = driver.training_loss(
                net.dit, x, cond, gen, loss_mask=mask, prior=prior
            )
            (loss / 2).backward()
            _dop_step(
                driver,
                net.dit,
                net,
                x,
                cond,
                torch.Generator().manual_seed(900001 + step),
                weight=0.5,
                min_t=0,
                max_t=1,
                accum=2,
            )
            refs.backward(step, driver, net.dit, prior, "cpu", 2)
        opt.step()
        sched.step()
        ema.update()

    with pytest.warns(UserWarning, match="Full mask"):
        driver.training_loss(
            net.dit,
            x,
            cond,
            torch.Generator(),
            loss_mask=mask,
            prior=_MaskPrior(driver, net.dit, net, 0.25, False),
        )
    assert not selections
    mask[:, :, :12] = 0.2
    epoch(net, opt, sched, ema, 0)
    if kept < 1:
        assert len(selections) == 4
        for base, trained in zip(selections[::2], selections[1::2]):
            assert torch.equal(base, trained)
            assert 0 < trained.numel() < mask.numel()
            assert torch.isin(torch.arange(12 * 16, 16 * 16), trained).all()
        assert not torch.equal(selections[0], selections[2])
    else:
        assert not selections
        assert "background_kept" not in settings(net)["settings"]
    folder = _save_state(
        tmp_path,
        "tiny",
        net,
        opt,
        epoch=1,
        global_step=2,
        arch_id="mossimage",
        ema=ema,
        extra={"oftv2": settings(net), "oftv2_scheduler": sched.state_dict()},
    )
    epoch(net, opt, sched, ema, 1)
    other, optim, scheduler, avg = initialize()
    with pytest.raises(ValueError, match="training settings"):
        _load_state(
            folder,
            other,
            optim,
            "cpu",
            "mossimage",
            oft_contract=settings(other, 1.0 if kept < 1 else 0.25),
            ema=avg,
        )
    start, step, meta = _load_state(
        folder, other, optim, "cpu", "mossimage", oft_contract=settings(other), ema=avg
    )
    assert (start, step) == (1, 2)
    avg.load_state_dict(
        torch.load(tmp_path / "tiny-000001-state/ema.pt", weights_only=True)
    )
    restore_schedule(scheduler, optim, meta)
    epoch(other, optim, scheduler, avg, start)
    for a, b in zip(
        list(net.parameters()) + ema.shadow, list(other.parameters()) + avg.shadow
    ):
        assert torch.equal(a, b)


def test_preservation_preflight_and_preset(tmp_path):
    data = {
        **form.DEFAULTS,
        "NETWORK_TYPE": gui.LABEL,
        "REFERENCE_ON": True,
        "MOSS_LOWNOISE_PCT": "11:7:40",
        "OFTV2_TARGETS": "attention",
        "REFERENCE_GENERAL_DIR": str(tmp_path),
        "FAMILY_REG_ON": True,
    }
    preset = form.to_preset(MOSS_IMAGE, data)
    assert "REFERENCE_GENERAL_DIR" not in preset
    restored = form.apply_preset(MOSS_IMAGE, {}, preset)
    assert restored["MOSS_LOWNOISE_PCT"] == "11:7:40"
    assert restored["OFTV2_TARGETS"] == "attention"
    inputs = form.inputs(
        MOSS_IMAGE,
        data,
        models={},
        python="python",
        repo_dir=".",
        image_folder=str(tmp_path / "train"),
        cache_root=str(tmp_path / "cache"),
        samples_dir=str(tmp_path / "samples"),
    )
    inputs.update(
        DATASET_CONFIG=str(tmp_path / "config.toml"),
        LORA_OUTPUT_DIR=str(tmp_path / "output"),
    )
    assert any(
        "conventional regularisation" in error
        for error in launch.start_problems(MOSS_IMAGE, inputs)
    )
    for setting, invalid in (
        ("REFERENCE_GENERAL_COUNT", "17"),
        ("REFERENCE_GENERAL_WEIGHT", "nan"),
        ("REFERENCE_NOISE", "0"),
    ):
        with pytest.raises(ValueError):
            banks({**inputs, setting: invalid})
