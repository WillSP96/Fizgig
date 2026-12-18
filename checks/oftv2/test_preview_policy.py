"""Exercise MOSS preview preflight and queued continuation without launching training."""

import json

import pytest
from PIL import Image

from fizgig.families import form, launch, train
from fizgig.families.moss_image import MOSS_IMAGE as MOSS
from fizgig.oftv2 import gui, planner
from fizgig.web import server


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / "photos"
    root.mkdir()
    Image.new("RGB", (256, 256)).save(root / "one.png")
    (root / "one.txt").write_text("a tree")
    models = {}
    for row in MOSS.model_files:
        if row.required and row.role != "preview_dit":
            path = tmp_path / (row.pref_key + ".safetensors")
            path.touch()
            models[row.pref_key] = str(path)
    values = {
        **form.DEFAULTS,
        "NETWORK_TYPE": gui.LABEL,
        "LORA_NAME": "tiny",
        "LORA_OUTPUT_DIR": str(tmp_path / "out"),
        "DATASET_MEGAPIXELS": "1.0",
        "FAMILY_KIND": "standard",
        "OPTIMIZER_TYPE": "adamw",
        "MAX_TRAIN_EPOCHS": "4",
        "SAMPLE_ENABLED": True,
        "SAMPLE_PROMPT": "a tree",
        "SAMPLE_EVERY_N_EPOCHS": "1",
        "SAMPLE_CHECKPOINT": True,
        "FAMILY_TURBO_ON": True,
        "FAMILY_PREVIEW_LOOK": False,
    }
    monkeypatch.setattr(server, "load_prefs", dict)
    monkeypatch.setattr(server, "load_state", dict)
    monkeypatch.setattr(server, "DATASET_DIR", str(tmp_path))
    monkeypatch.setattr(server, "pref_path", lambda prefs, key: models.get(key, ""))
    return values, models, str(root)


def command(run):
    values, _, root = run
    _, _, plan = server._plan(MOSS.key, values, root)
    assert not plan.problems
    return plan.stages[-1].cmd


@pytest.mark.parametrize("enabled", [False, True])
def test_same_base_without_sft(run, enabled):
    values, _, _ = run
    values["SAMPLE_ENABLED"] = enabled
    cmd = command(run)
    assert ("--sample_prompts" in cmd) == enabled
    assert not {"--preview_checkpoint", "--speed_lora", "--preview_lora"}.intersection(
        cmd
    )


def test_stale_turbo_is_irrelevant_for_oft(run, tmp_path):
    values, models, _ = run
    stale = str(tmp_path / "missing.safetensors")
    models[MOSS.preview_speed().pref_key] = stale
    models["moss_image_sft_dit"] = stale
    cmd = command(run)
    assert stale not in cmd and "--sample_prompts" in cmd
    state = form.state(MOSS, values, speed_missing=stale)
    assert "TURBO_MISSING" in state["hidden"]
    assert "TURBO_MISSING" not in state["notes"]
    installed = form.state(MOSS, values, speed_file=True, checkpoint_file=True)
    assert not installed["turbo_file"] and not installed["checkpoint_file"]


@pytest.mark.parametrize("label", ["LoRA (standard)", "LoKR (Kronecker)"])
def test_conventional_previews_keep_file_checks(run, tmp_path, label):
    values, models, root = run
    values["NETWORK_TYPE"] = label
    turbo = tmp_path / "moved.safetensors"
    models[MOSS.preview_speed().pref_key] = str(turbo)
    problems = server._plan(MOSS.key, values, root)[2].problems
    assert any("SFT DiT" in message for message in problems)
    assert any(str(turbo) in message for message in problems)
    sft = tmp_path / "sft.safetensors"
    sft.touch()
    models["moss_image_sft_dit"] = str(sft)
    turbo.touch()
    cmd = command(run)
    assert cmd[cmd.index("--preview_checkpoint") + 1] == str(sft)
    values["SAMPLE_CHECKPOINT"] = False
    cmd = command(run)
    assert cmd[cmd.index("--speed_lora") + 1] == str(turbo)


def test_auto_precision_note_describes_both_plans(run):
    note = form.state(MOSS, run[0])["notes"]["FAMILY_PRECISION"]
    assert "Auto uses INT8" not in note
    assert "BF16" in note and "INT8" in note
    assert planner.plan("auto", -1, 1.0, 16, 23, 24)[:2] == ("bf16", 0)
    assert planner.plan("auto", -1, 1.0, 16, 6.94, 8)[:2] == ("int8", 36)


@pytest.mark.parametrize(
    "precision,activation,compute", [("auto", "int8", "bf16"), ("int8", "bf16", "fp32")]
)
def test_queued_continue_replans_from_latest_complete_state(
    run, tmp_path, monkeypatch, precision, activation, compute
):
    values, models, root = run
    values.update(
        OFTV2_INIT_WEIGHTS="old-init.safetensors",
        OFTV2_ATTENTION="math",
        OFTV2_DETERMINISTIC=True,
        FAMILY_PRECISION=launch.PRECISION_LABELS[precision],
    )
    models[MOSS.preview_speed().pref_key] = str(tmp_path / "stale-turbo.safetensors")
    out = tmp_path / "out"
    record = {
        "family": MOSS.key,
        "source": "web",
        "lora": "tiny",
        "output_dir": str(out),
        "image_folder": root,
        "values": values,
        "result": "stopped",
    }
    monkeypatch.setattr(server.history, "get", lambda _rid: record)
    monkeypatch.setattr(server.history, "last_values", lambda *_: values)
    monkeypatch.setattr(server, "_run", {"proc": None, "state": "running"})
    monkeypatch.setattr(server.captions, "status", lambda: {"state": "idle"})
    monkeypatch.setattr(server.webqueue, "resumed", lambda: None)
    queue = []
    monkeypatch.setattr(server.webqueue, "add", lambda *args: queue.append(args))
    plans = []

    def start(family, settings, folder, **kwargs):
        assert kwargs["carry"] == "run-id"
        _, _, plan = server._plan(family, settings, folder, resume=kwargs["resume"])
        plans.append(plan)
        return {"problems": plan.problems} if plan.problems else {"ok": True}

    monkeypatch.setattr(server, "_start", start)

    def save(epoch):
        path = out / f"tiny-{epoch:06d}-state"
        path.mkdir(parents=True)
        settings = {
            "epochs": 4,
            "loader": "stream",
            "attention": "math",
            "deterministic": True,
            "precision": "int8",
            "swap": 36,
            "activation": activation,
            "compute": compute,
        }
        (path / "training_state.json").write_text(
            json.dumps({"epoch": epoch, "oftv2": {"settings": settings}})
        )
        return path

    save(1)
    assert server._continue_run("run-id")["queued"]
    family, queued, folder, *_ = queue[0]
    latest = save(2)
    (out / "tiny-000003-state").mkdir()
    server._run["state"] = "idle"
    item = {"family": family, "values": queued, "image_folder": folder}
    ok, reason = server._queue_starter(item)
    assert ok, reason
    cmd = plans[-1].stages[-1].cmd
    args = train.setup_parser().parse_args(cmd[2:])
    assert args.resume == str(latest) and args.oftv2_init_weights is None
    assert args.oftv2_deterministic and args.oftv2_attention == "math"
    assert args.oftv2_compute == compute and args.oftv2_activation == activation
    assert args.precision == precision and args.network_type == "oftv2"
    assert planner.plan(
        args.precision,
        args.blocks_to_swap,
        1,
        args.oftv2_block_size,
        23,
        24,
        resume=args.resume,
    )[:2] == ("int8", 36)
    queued["MAX_TRAIN_EPOCHS"] = "5"
    assert not server._queue_starter(item)[0]
    queued["MAX_TRAIN_EPOCHS"] = "4"
    # A valid conventional preview setup must not mask a switch away from OFTv2.
    models.pop(MOSS.preview_speed().pref_key)
    sft = tmp_path / "sft.safetensors"
    sft.touch()
    models["moss_image_sft_dit"] = str(sft)
    queued["NETWORK_TYPE"] = "LoRA (standard)"
    ok, reason = server._queue_starter(item)
    assert not ok and "OFTv2" in reason
