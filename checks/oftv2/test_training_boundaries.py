"""Small CPU oracles for accumulated objectives and derived cache reuse."""

import pytest
import torch
from safetensors.torch import save_file

from fizgig.families import cache, driver, train
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.oftv2.cache import auxiliary_text_key, teacher_runtime
from fizgig.oftv2.reference import References
from fizgig.oftv2.trainer import prepare_gradients


class Toy:
    def __init__(self):
        self.weight = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
        self.mult = 1
        self.teachers = 0

    def set_trainable_multiplier(self, value):
        self.mult = value

    def predict(self, dit, state, cond):
        if not self.mult:
            assert not torch.is_grad_enabled()
            self.teachers += 1
        return state["xt"] + self.mult * self.weight * cond["hidden_states"]

    def noise_latents(self, x, gen, **kwargs):
        return {"xt": x}


def bank(folder, group, weight, feature):
    folder.mkdir()
    save_file({"latent_2x2": torch.ones(2)}, folder / "one_32x32_mossimage.safetensors")
    save_file(
        {"cond__hidden_states": torch.tensor([feature])},
        folder / "one_mossimage_te.safetensors",
    )
    return {
        "group": group,
        "cache": str(folder),
        "rows": ["one"],
        "count": 16,
        "weight": weight,
        "noise": 1,
    }


@pytest.mark.parametrize("length,clip", [(5, 0.0), (6, 0.4), (8, 0.0)])
def test_mean_of_combined_objectives_before_clipping(tmp_path, length, clip):
    model = Toy()
    banks = [
        bank(tmp_path / "a", "general", 0.5, 2.0),
        bank(tmp_path / "b", "related", 0.25, 3.0),
    ]
    refs = References(banks, 42, "model")
    actual = torch.optim.SGD([model.weight], lr=0.01)
    oracle = model.weight.detach().clone().requires_grad_()
    mask = torch.tensor([[1.0, 0.0]])
    for start in range(0, length, 4):
        actual.zero_grad()
        window = range(start, min(start + 4, length))
        expected = []
        for i in window:
            target = i / 10
            se = (model.weight[None] - target).square()
            loss = driver.weighted_loss(se, mask)
            prior = train._MaskPrior(model, None, model, 0.75, False)
            loss = driver.with_prior(
                loss, prior, torch.zeros_like(se), model.weight[None].square(), mask
            )
            dop = {"hidden_states": 1.5} if i % 2 == 0 else None
            train._backward_objectives(
                loss,
                model,
                None,
                model,
                torch.zeros(1, 2),
                step=i,
                accum=4,
                swapped=False,
                dop_cond=dop,
                dop_gen=None,
                dop_weight=0.3,
                min_t=0,
                max_t=1,
                references=refs,
            )
            # Explicit scalar objective, independent of the production scaling helpers.
            value = (oracle[0] - target).square() + 0.75 * oracle[1].square()
            value = value + (0.5 * 2**2 + 0.25 * 3**2) * oracle.square().mean()
            if dop is not None:
                value = value + 0.3 * (oracle * 1.5).square().mean()
            expected.append(value)
        (grad,) = torch.autograd.grad(torch.stack(expected).mean(), oracle)
        norm = prepare_gradients([model.weight], len(window), 4, clip)
        torch.testing.assert_close(norm, grad.norm())
        if clip:
            grad = grad * min(1, clip / (grad.norm() + 1e-6))
        torch.testing.assert_close(model.weight.grad, grad)
        actual.step()
        oracle = (oracle - 0.01 * grad).detach().requires_grad_()
        torch.testing.assert_close(model.weight, oracle)


@pytest.mark.parametrize("clip", [0, 1])
def test_partial_window_rejects_invalid_gradients(clip):
    param = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(RuntimeError, match="Missing"):
        prepare_gradients([param], 1, 4, clip)
    param.grad = torch.tensor([float("nan")])
    with pytest.raises(RuntimeError, match="non-finite"):
        prepare_gradients([param], 1, 4, clip)


def test_reference_hits_and_invalidation(tmp_path):
    model = Toy()
    folder = tmp_path / "bank"
    config = bank(folder, "related", 0.5, 1.0)
    teacher = train._MaskPrior(model, None, model, 1, False)

    def run(*, seed=42, base="A", strict=False, device="A"):
        runtime = teacher_runtime({"name": device}, strict)
        refs = References([config], seed, base, runtime=runtime)
        model.weight.grad = None
        refs.backward(0, model, None, teacher, "cpu", 1)
        return refs.contract, model.weight.grad.clone()

    contract, grad = run()
    torch.testing.assert_close(run()[1], grad)
    assert model.teachers == 1
    assert run(strict=True)[0] == contract
    assert run(device="B")[0] == contract
    assert model.teachers == 3
    run(seed=43)
    run(base="B")
    assert model.teachers == 5
    save_file(
        {"cond__hidden_states": torch.tensor([2.0])},
        folder / "one_mossimage_te.safetensors",
    )
    changed, new_grad = run()
    assert changed != contract and model.teachers == 6
    torch.testing.assert_close(new_grad, grad * 4)
    save_file(
        {"latent_2x2": torch.zeros(2)}, folder / "one_32x32_mossimage.safetensors"
    )
    assert run()[0] != changed and model.teachers == 7


def test_auxiliary_text_cache_uses_encoder_shards_and_tokenizer(tmp_path, monkeypatch):
    import huggingface_hub

    template = tmp_path / "chat_template.jinja"
    template.write_text("template A")

    def lookup(_repo, name):
        return str(template) if name.endswith(template.name) else None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "first.safetensors").write_bytes(b"first")
    shard = encoder / "second.safetensors"
    shard.write_bytes(b"second")
    main = str(tmp_path / "one_mossimage_te.safetensors")

    def paths():
        key = auxiliary_text_key(encoder)
        return train._dop_path(main, key), train._uncond_path(
            tmp_path, "mossimage", key
        )

    original = paths()
    for path, caption in zip(original, ("person", ""), strict=True):
        cache.save_cond_file(
            MOSS_IMAGE, path, caption, {"hidden_states": torch.ones(2)}
        )
        assert cache.cond_file_matches(path, caption)
        assert not cache.cond_file_matches(path, "different")
    assert not list(tmp_path.glob("*_mossimage_te.safetensors"))
    assert original == paths()
    shard.write_bytes(b"changed weights")
    changed = paths()
    assert set(original).isdisjoint(changed)
    template.write_text("template B")
    assert set(changed).isdisjoint(paths())
