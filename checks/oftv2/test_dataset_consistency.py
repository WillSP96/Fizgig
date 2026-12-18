"""CPU regressions for reference isolation and epoch-boundary caption edits."""

import json
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from fizgig.families import cache, form, launch, train
from fizgig.families.loss_watch import Watch
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.oftv2 import gui, trainer


@pytest.mark.parametrize(
    "nested,recursive", [(True, True), (False, True), (True, False)]
)
def test_reference_isolation_in_launch_plan(tmp_path, nested, recursive):
    root = tmp_path / "train"
    ref = (root if nested else tmp_path) / "controls"
    for folder in (root, ref):
        folder.mkdir()
        Image.new("RGB", (256, 256)).save(folder / "one.png")
        (folder / "one.txt").write_text("photo")
    values = {
        **form.DEFAULTS,
        "NETWORK_TYPE": gui.LABEL,
        "LORA_NAME": "tiny",
        "DATASET_MEGAPIXELS": "1.0",
        "FAMILY_KIND": "standard",
        "OPTIMIZER_TYPE": "adamw",
        "FAMILY_DOP": False,
        "SAMPLE_ENABLED": False,
        "TRAIN_SUBFOLDERS": recursive,
        "REFERENCE_ON": True,
        "REFERENCE_GENERAL_DIR": str(ref / ".." / "controls"),
    }
    models = {}
    for f in MOSS_IMAGE.model_files:
        if f.required:
            path = tmp_path / (f.pref_key + ".safetensors")
            path.touch()
            models[f.pref_key] = str(path)
    inputs = form.inputs(
        MOSS_IMAGE,
        values,
        models=models,
        python="python",
        repo_dir=".",
        image_folder=str(root),
        cache_root=str(tmp_path / "cache"),
        samples_dir=str(tmp_path / "samples"),
    )
    inputs.update(
        DATASET_CONFIG=str(tmp_path / "data.toml"),
        LORA_OUTPUT_DIR=str(tmp_path / "out"),
    )
    plan = launch.plan(MOSS_IMAGE, inputs)
    if nested and recursive:
        assert any(
            "also a training dataset" in msg and str(ref) in msg
            for msg in plan.problems
        )
        assert not plan.files and not plan.stages
    else:
        assert not plan.problems
        assert str(ref).replace("\\", "/") not in plan.dataset_toml
        assert json.loads(plan.files[-1][1])[0]["folder"] == str(ref.resolve())


@pytest.fixture
def edit_run(tmp_path):
    path = str(tmp_path / "one_mossimage_te.safetensors")
    item = SimpleNamespace(
        item_key="one", text_encoder_output_cache_path=path, caption="tok in red"
    )
    ds = SimpleNamespace(batch_manager=SimpleNamespace(buckets={"tiny": [item]}))
    group = SimpleNamespace(datasets=[ds])

    def encode(_te, texts):
        return [
            {"hidden_states": torch.tensor(list(text.encode()), dtype=torch.float32)}
            for text in texts
        ]

    driver = SimpleNamespace(
        description=MOSS_IMAGE,
        load_text_encoder=lambda *_: None,
        unload_text_encoder=lambda *_: None,
        encode_text=encode,
    )
    text_key = "encoder-a"
    dop = {path: train._dop_path(path, text_key)}
    for file, text in [(path, item.caption), (dop[path], "person in red")]:
        cache.save_cond_file(MOSS_IMAGE, file, text, encode(None, [text])[0])
    watch = Watch(str(tmp_path), group, {}, driver, te_path="stub")
    queue = tmp_path / "loss_log" / "caption_updates.json"
    queue.parent.mkdir(exist_ok=True)
    settings = {
        "epochs": 3,
        "steps_per_epoch": 1,
        "accum": 1,
        "dataset_cache": trainer.dataset_identity(group),
        "dop": [
            "tok",
            "person",
            1,
            1,
            [trainer.file_identity(dop[path], content=True)],
        ],
    }

    def edit(text):
        queue.write_text(json.dumps({"one": text}))
        writer = partial(
            train._write_oft_captions,
            driver,
            group,
            settings,
            dop,
            [("tok", "person")] if "dop" in settings else None,
            text_key=text_key,
        )
        watch.boundary(1, None, "cpu", parkable=False, caption_writer=writer)

    return SimpleNamespace(
        edit=edit,
        text_key=text_key,
        path=path,
        dop=dop,
        settings=settings,
        group=group,
        queue=queue,
        item=item,
        driver=driver,
    )


@pytest.mark.parametrize("dop_enabled", [True, False])
def test_edit_and_resume_contract(edit_run, tmp_path, dop_enabled):
    run = edit_run
    if not dop_enabled:
        run.settings.pop("dop")
        run.dop.clear()
    torch.save({"torch": torch.get_rng_state()}, tmp_path / "rng.pt")
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
    for text, target in [
        ("tok in blue jacket", "person in blue jacket"),
        ("plain photo", None),
        ("tok outdoors", "person outdoors"),
    ]:
        run.edit(text)
        assert cache.cond_file_matches(run.path, text)
        assert run.item.caption == text
        expected = {
            "epochs": 3,
            "steps_per_epoch": 1,
            "accum": 1,
            "dataset_cache": trainer.dataset_identity(run.group),
        }
        hashes = []
        if dop_enabled and target is not None:
            assert run.dop == {run.path: train._dop_path(run.path, run.text_key)}
            file = run.dop[run.path]
            assert cache.cond_file_matches(file, target)
            assert train._load_dop_cond(file)["hidden_states"][0].tolist() == list(
                target.encode()
            )
            hashes.append(trainer.file_identity(file, content=True))
        else:
            assert not run.dop
        if dop_enabled:
            expected["dop"] = ["tok", "person", 1, 1, hashes]
        meta = {
            "architecture": "mossimage",
            "optimizer": "AdamW",
            "epoch": 1,
            "global_step": 1,
            "oftv2": {"settings": run.settings},
            "oftv2_scheduler": {"last_epoch": 1},
        }
        trainer.validate_resume(
            json.loads(json.dumps(meta)),
            {"settings": expected},
            opt,
            None,
            tmp_path,
            "mossimage",
        )


def test_failed_edit_rolls_back_and_requeues(edit_run, monkeypatch):
    run = edit_run
    before = json.dumps(run.settings)
    original = trainer.dataset_identity

    def fail(_group):
        raise OSError("fingerprint failed")

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "dataset_identity", fail)
        with pytest.raises(OSError, match="fingerprint failed"):
            run.edit("tok outdoors")
    assert json.loads(run.queue.read_text()) == {"one": "tok outdoors"}
    assert cache.cond_file_matches(run.path, "tok in red")
    assert cache.cond_file_matches(run.dop[run.path], "person in red")
    assert json.dumps(run.settings) == before
    assert original(run.group) == run.settings["dataset_cache"]


@pytest.mark.parametrize("steps,accum", [(1, 1), (5, 4)])
def test_pause_after_edit_matches_uninterrupted_update(
    edit_run, tmp_path, steps, accum
):
    from fizgig.families.lora import FamilyLoRA
    from fizgig.moss_image.model import MOSSImageDiT

    run = edit_run
    run.settings.update(steps_per_epoch=steps, accum=accum)
    updates = (steps + accum - 1) // accum

    def initialize():
        torch.manual_seed(17)
        model = MOSSImageDiT(
            dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=2,
            text_dim=64,
            freq_dim=64,
            latent_channels=16,
        ).requires_grad_(False)
        driver = MOSS_IMAGE.load_driver()
        driver.set_options({})
        net = FamilyLoRA(model, driver, device="cpu")
        net.add_trainable(16, 16, kind="oftv2", oftv2_compute="fp32")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
        sched = train._step_scheduler(opt, "linear", 0, 3 * updates)
        return net, opt, sched

    def update(net, opt, sched, dop_path):
        opt.zero_grad()
        x = torch.ones(1, 16, 4, 4)

        def cond(path):
            tokens = train._load_dop_cond(path)["hidden_states"]
            return {"hidden_states": tokens.unsqueeze(-1).expand(-1, -1, 64) / 128}

        driver = net.driver
        driver.begin_epoch(sched.last_epoch + 1)
        gen = torch.Generator().manual_seed(42 + sched.last_epoch)
        for i in range(steps):
            loss, _ = driver.training_loss(net.dit, x, cond(run.path), gen)
            train._backward_objectives(
                loss,
                driver,
                net.dit,
                net,
                x,
                step=i,
                accum=accum,
                swapped=False,
                dop_cond=cond(dop_path),
                dop_gen=gen,
                dop_weight=1,
                min_t=0,
                max_t=1,
                references=None,
            )
            pending = i % accum + 1
            if pending == accum or i == steps - 1:
                trainer.prepare_gradients(list(net.parameters()), pending, accum, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

    net, opt, sched = initialize()
    update(net, opt, sched, run.dop[run.path])
    run.edit("tok outdoors")
    folder = train._save_state(
        tmp_path,
        "tiny",
        net,
        opt,
        epoch=1,
        global_step=steps,
        arch_id="mossimage",
        extra={
            "oftv2": trainer.contract(net, **run.settings),
            "oftv2_scheduler": sched.state_dict(),
        },
    )
    update(net, opt, sched, run.dop[run.path])
    fresh, other, schedule = initialize()
    dop_path = train._dop_path(run.path, run.text_key)
    expected = trainer.contract(
        fresh,
        epochs=3,
        steps_per_epoch=steps,
        accum=accum,
        dataset_cache=trainer.dataset_identity(run.group),
        dop=["tok", "person", 1, 1, [trainer.file_identity(dop_path, content=True)]],
    )
    _, _, meta = train._load_state(
        folder, fresh, other, "cpu", "mossimage", oft_contract=expected
    )
    trainer.restore_schedule(schedule, other, meta)
    update(fresh, other, schedule, dop_path)
    for a, b in zip(net.parameters(), fresh.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
