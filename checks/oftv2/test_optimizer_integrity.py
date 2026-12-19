"""CPU checkpoint integrity and exact continuation for OFTv2 optimizers."""

import copy
from pathlib import Path

import pytest
import torch

from fizgig.families import train
from fizgig.families.lora import FamilyLoRA
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.moss_image.model import MOSSImageDiT
from fizgig.oftv2 import trainer
from fizgig.training.optimizers import create_optimizer


def make_run(kind):
    driver = MOSS_IMAGE.load_driver()
    driver.set_options({})
    model = MOSSImageDiT(
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=1,
        text_dim=64,
        freq_dim=64,
        latent_channels=16,
    ).requires_grad_(False)
    net = FamilyLoRA(model, driver, device="cpu")
    net.add_trainable(4, 4, kind="oftv2", oftv2_compute="fp32")
    lr = 1.0 if kind == "prodigy" else 0.001
    opt, _ = create_optimizer(kind, net.parameters(), lr, "")
    trainer.validate_optimizer_configuration(opt, kind)
    return net, opt


def schedule(opt, kind):
    return train._step_scheduler(
        opt, "constant" if kind == "prodigy" else "linear", 0, 6
    )


def step(net, opt, sched, index):
    # Equal shapes must have distinguishable moments, including after resume.
    gen = torch.Generator().manual_seed(100 + index)
    for i, p in enumerate(net.parameters()):
        p.grad = torch.randn(p.shape, generator=gen) * (i + 1) / 100
    opt.step()
    sched.step()


def save_run(root, kind):
    net, opt = make_run(kind)
    sched = schedule(opt, kind)
    for i in range(2):
        step(net, opt, sched, i)
    contract = trainer.contract(net, epochs=3, steps_per_epoch=2, accum=1)
    folder = train._save_state(
        root,
        "tiny",
        net,
        opt,
        epoch=1,
        global_step=2,
        arch_id="mossimage",
        extra={"oftv2": contract, "oftv2_scheduler": sched.state_dict()},
    )
    return net, opt, sched, Path(folder), contract


@pytest.mark.parametrize("kind", ["adamw", "muon", "adafactor", "prodigy"])
def test_exact_checkpoint_continuation(tmp_path, kind):
    net, opt, sched, folder, contract = save_run(tmp_path, kind)
    fresh, other = make_run(kind)
    epoch, steps, meta = train._load_state(
        folder, fresh, other, "cpu", "mossimage", oft_contract=contract
    )
    assert (epoch, steps) == (1, 2)
    restored = schedule(other, kind)
    trainer.restore_schedule(restored, other, meta)
    for i in range(2, 5):
        step(net, opt, sched, i)
        step(fresh, other, restored, i)
        assert sched.get_last_lr() == restored.get_last_lr()
        for p, q in zip(net.parameters(), fresh.parameters(), strict=True):
            assert torch.equal(p, q)
        original, resumed = opt.state_dict(), other.state_dict()
        assert original["param_groups"] == resumed["param_groups"]
        torch.testing.assert_close(original["state"], resumed["state"], rtol=0, atol=0)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "negative",
        "weight_decay",
        "betas",
        "missing_eps",
        "initial_lr",
        "nan_lr",
        "wrong_lr",
        "bad_id",
        "extra_state",
        "missing_moment",
        "bad_step",
    ],
)
def test_reject_before_mutating_live_state(tmp_path, fault):
    _, _, _, folder, contract = save_run(tmp_path, "adamw")
    path = folder / "optimizer.pt"
    sd = torch.load(path, weights_only=True)
    group = sd["param_groups"][0]
    first = sd["state"][0]
    if fault == "order":
        i, j = next(
            (i, j)
            for i, a in sd["state"].items()
            for j, b in sd["state"].items()
            if i < j and a["exp_avg"].shape == b["exp_avg"].shape
        )
        assert not torch.equal(sd["state"][i]["exp_avg"], sd["state"][j]["exp_avg"])
        group["params"][i], group["params"][j] = j, i
    elif fault == "negative":
        first["exp_avg_sq"][0, 0] = -1
    elif fault == "weight_decay":
        group["weight_decay"] = 100.0
    elif fault == "betas":
        group["betas"] = (0.3, 0.4)
    elif fault == "missing_eps":
        del group["eps"]
    elif fault == "initial_lr":
        group["initial_lr"] = 42.0
    elif fault == "wrong_lr":
        group["lr"] = 0.5
    elif fault == "nan_lr":
        group["lr"] = float("nan")
    elif fault == "bad_id":
        group["params"][0] = False
    elif fault == "extra_state":
        sd["state"][999] = first
    elif fault == "missing_moment":
        del first["exp_avg"]
    elif fault == "bad_step":
        first["step"] += 1
    torch.save(sd, path)
    net, opt = make_run("adamw")
    before = [p.detach().clone() for p in net.parameters()]
    original = copy.deepcopy(opt.state_dict())
    with pytest.raises(ValueError, match="OFTv2"):
        train._load_state(folder, net, opt, "cpu", "mossimage", oft_contract=contract)
    assert opt.state_dict() == original
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before, strict=True))


def test_amsgrad_requires_valid_running_maximum():
    p = torch.nn.Parameter(torch.ones(2, 4))
    opt = torch.optim.AdamW([p], amsgrad=True)
    p.grad = torch.ones_like(p)
    opt.step()
    sd = opt.state_dict()
    trainer.validate_optimizer_state(sd, opt, 1)
    sd["state"][0]["max_exp_avg_sq"].zero_()
    with pytest.raises(ValueError, match="AMSGrad"):
        trainer.validate_optimizer_state(sd, opt, 1)
    del sd["state"][0]["max_exp_avg_sq"]
    with pytest.raises(ValueError, match="state keys"):
        trainer.validate_optimizer_state(sd, opt, 1)


@pytest.mark.parametrize("nested", [False, True])
def test_bnb_float_second_moment(nested):
    opt = type("AdamW8bit", (), {})()
    p = torch.nn.Parameter(torch.ones(2, 4))
    opt.param_groups = [{"params": [p], "lr": 0.001, "weight_decay": 0.01}]
    moments = {"state1": torch.zeros_like(p), "state2": torch.ones_like(p)}
    entry = {"__bnb_optimizer_quant_state__": moments} if nested else moments
    sd = {
        "state": {0: {"step": 1, **entry}},
        "param_groups": [{**opt.param_groups[0], "params": [0]}],
    }
    trainer.validate_optimizer_state(sd, opt, 1)
    moments["state2"][0, 0] = -1
    with pytest.raises(ValueError, match="second moment"):
        trainer.validate_optimizer_state(sd, opt, 1)


def test_legacy_adamw_implicit_decoupled_decay():
    p = torch.nn.Parameter(torch.ones(2, 4))
    opt = torch.optim.AdamW([p])
    p.grad = torch.ones_like(p)
    opt.step()
    sd = opt.state_dict()
    sd["param_groups"][0].pop("decoupled_weight_decay", None)
    trainer.validate_optimizer_state(sd, opt, 1)
    assert "decoupled_weight_decay" not in sd["param_groups"][0]
    sd["param_groups"][0]["decoupled_weight_decay"] = False
    with pytest.raises(ValueError, match="hyperparameter"):
        trainer.validate_optimizer_state(sd, opt, 1)


@pytest.mark.parametrize("kind", ["muon", "adafactor", "prodigy"])
def test_other_optimizers_reject_permuted_ids(kind):
    net, opt = make_run(kind)
    step(net, opt, schedule(opt, kind), 0)
    sd = opt.state_dict()
    sd["param_groups"][0]["params"].reverse()
    with pytest.raises(ValueError, match="parameter order"):
        trainer.validate_optimizer_state(sd, opt, 1)
