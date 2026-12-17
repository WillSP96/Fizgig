"""Small in-memory benchmark examples, independent of the private snapshot."""

import json
from pathlib import Path

import pytest
from benchmark_report import (
    HEADER,
    SIDE,
    build,
    copy_verified,
    relative,
    tile,
    validate,
)
from PIL import Image


def fixture(tmp_path: Path):
    Image.new("RGB", (80, 40), "red").save(tmp_path / "source.png")
    recipe = tmp_path / "selection.json"
    recipe.write_text(
        json.dumps(
            {
                "sheets": [
                    {
                        "name": "demo",
                        "columns": 2,
                        "tiles": [
                            {"source": "source.png", "label": label}
                            for label in ["First", "Second"]
                        ],
                    }
                ]
            }
        )
    )
    return recipe


def test_aspect_and_detail(tmp_path):
    fixture(tmp_path)
    panel, size = tile(tmp_path / "source.png", "Photo", None)
    assert size == [80, 40]
    assert panel.getpixel((0, HEADER)) == panel.getpixel((0, HEADER + SIDE - 1))
    assert panel.getpixel((0, HEADER + SIDE // 4)) == (255, 0, 0)
    detail, _ = tile(tmp_path / "source.png", "Crop", [10, 10, 30, 30])
    assert {color: count for count, color in detail.getcolors()}[(255, 0, 0)] == 400
    with pytest.raises(ValueError):
        tile(tmp_path / "source.png", "Bad", [0, 0, 81, 10])
    with pytest.raises(ValueError):
        tile(tmp_path / "source.png", "long" * 60, None)


def test_manifest_and_missing_metadata(tmp_path):
    recipe = fixture(tmp_path)
    first, second = tmp_path / "a", tmp_path / "b"
    for out in [first, second]:
        build(tmp_path, recipe, out)
        validate(out, tmp_path)
    assert (first / "manifest.json").read_bytes() == (
        second / "manifest.json"
    ).read_bytes()
    entries = json.loads((first / "manifest.json").read_text())["tiles"]
    assert [(e["column"], e["label"]) for e in entries] == [(0, "First"), (1, "Second")]
    assert (
        entries[0]["score"]
        is entries[0]["seed"]
        is entries[0]["adapter_strength"]
        is None
    )
    with pytest.raises(FileExistsError):
        build(tmp_path, recipe, first)
    (tmp_path / "source.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Hash mismatch"):
        validate(first, tmp_path)
    (first / "evidence/demo.webp").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Hash mismatch"):
        validate(first)


@pytest.mark.parametrize(
    "name", ["../source", "/abs", "a/../b", "C:/input", r"..\input", "a//b", ".", ""]
)
def test_traversal(tmp_path, name):
    with pytest.raises(ValueError):
        relative(tmp_path, name)


def test_link(tmp_path):
    link = tmp_path / "link"
    try:
        link.symlink_to(tmp_path.parent, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError):
        relative(tmp_path, "link/file")


def test_failed_copy(tmp_path, monkeypatch):
    source = fixture(tmp_path)
    output = tmp_path / "out"
    monkeypatch.setattr(
        "shutil.copyfileobj", lambda src, dst: dst.write(b"x" * source.stat().st_size)
    )
    with pytest.raises(ValueError, match="Copy mismatch"):
        copy_verified(source, output)
    with pytest.raises(FileExistsError):
        copy_verified(source, output)


def test_unverified_image(tmp_path):
    recipe = fixture(tmp_path)
    spec = json.loads(recipe.read_text())
    spec["sheets"][0]["tiles"][0]["report"] = "report.json"
    recipe.write_text(json.dumps(spec))
    (tmp_path / "report.json").write_text(
        json.dumps({"cases": {"source": {"sha256": "bad", "status": "PASS"}}})
    )
    with pytest.raises(ValueError, match="Unverified"):
        build(tmp_path, recipe, tmp_path / "release")
    assert not (tmp_path / "release/manifest.json").exists()
