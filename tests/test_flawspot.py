import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PIL import Image, PngImagePlugin

from rulz_optimizer import advisor, flawspot
from rulz_optimizer._proc import RunResult


def knowledge():
    syms = {
        "burned": NS(id="burned", label="Burned", kind="visual", description="Crunchy."),
        "plastic_skin": NS(id="plastic_skin", label="Plastic skin", kind="both", description="Waxy."),
        "oom": NS(id="oom", label="Out of memory", kind="metric", description="Crash."),
    }
    return NS(symptoms=syms)


def make_png(path, size=(64, 48), meta=True):
    im = Image.new("RGBA", size, (200, 100, 50, 255))
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", "secret trigger word")
    exif = Image.Exif()
    exif[0x010E] = "caption text"
    kw = {"pnginfo": info, "exif": exif.tobytes(), "icc_profile": b"x" * 10} if meta else {}
    try:
        im.save(path, **kw)
    except Exception:  # an ICC profile that is not valid is fine to drop for the fixture
        kw.pop("icc_profile", None)
        im.save(path, **kw)
    return path


def test_prepare_strips_metadata_and_names(tmp_path):
    src = make_png(tmp_path / "my secret name.png")
    assert Image.open(src).info  # the fixture really carries metadata
    out = flawspot.prepare_images([src], tmp_path / "out")
    assert [p.name for p in out] == ["img1.png"]
    im = Image.open(out[0])
    assert im.mode == "RGB" and im.format == "PNG"
    assert not im.text and "exif" not in im.info and "icc_profile" not in im.info
    assert b"secret" not in out[0].read_bytes() and b"caption text" not in out[0].read_bytes()


def test_prepare_resizes_long_side(tmp_path):
    big = tmp_path / "big.png"
    Image.new("RGB", (3000, 1500), "white").save(big)
    small = make_png(tmp_path / "small.png", (100, 80), meta=False)
    out = flawspot.prepare_images([big, small], tmp_path / "o")
    assert Image.open(out[0]).size == (flawspot.MAX_SIDE, flawspot.MAX_SIDE // 2)
    assert Image.open(out[1]).size == (100, 80) and out[1].name == "img2.png"


def test_prepare_cap_and_unreadable(tmp_path):
    paths = [make_png(tmp_path / f"a{i}.png") for i in range(flawspot.MAX_IMAGES + 1)]
    with pytest.raises(ValueError):
        flawspot.prepare_images(paths, tmp_path / "o")
    assert len(flawspot.prepare_images(paths[:flawspot.MAX_IMAGES], tmp_path / "o2")) == flawspot.MAX_IMAGES
    bad = tmp_path / "broken.png"
    bad.write_text("not an image")
    with pytest.raises(ValueError) as e:
        flawspot.prepare_images([bad], tmp_path / "o3")
    assert "broken.png" in str(e.value) and str(tmp_path) not in str(e.value)


def test_context_content_and_no_paths():
    text = flawspot.build_context(knowledge())
    assert "`burned`" in text and "`plastic_skin`" in text and "oom" not in text
    assert '{"flaws": [{"id": "<flaw id>", "images": [1, 3], "why": "<one sentence>"}]}' in text
    assert "person LoRA" in text and "Do not describe the person" in text
    for bad in ("\\", "C:", "/home", "/tmp", "trigger", "caption:"):
        assert bad not in text


IDS = ["burned", "plastic_skin"]


def test_parse_ok_plain_fence_and_prose():
    body = {"flaws": [{"id": "burned", "images": [1, 3], "why": "crunchy"}]}
    for text in (json.dumps(body), "```json\n" + json.dumps(body) + "\n```", "Here you go: " + json.dumps(body) + " Done."):
        a = flawspot.parse_answer(text, IDS, 3)
        assert a.status == "ok" and a.raw == text
        assert a.suggestions == [flawspot.Suggestion("burned", [1, 3], "crunchy")]


def test_parse_empty_list_is_ok_not_declined():
    a = flawspot.parse_answer('{"flaws": []}', IDS, 2)
    assert a.status == "ok" and a.suggestions == []


def test_parse_drops_unknown_and_out_of_range_and_merges():
    body = {"flaws": [{"id": "burned", "images": [1, 9, 0, "2"], "why": "a"},
                      {"id": "nope", "images": [1], "why": "x"},
                      {"id": "burned", "images": [3], "why": "b"},
                      {"id": "plastic_skin", "images": "1", "why": "z" * 1000}, "junk"]}
    a = flawspot.parse_answer(json.dumps(body), IDS, 3)
    assert a.status == "ok" and [s.id for s in a.suggestions] == ["burned", "plastic_skin"]
    assert a.suggestions[0].images == [1, 2, 3] and a.suggestions[0].why == "a"
    assert a.suggestions[1].images == [] and len(a.suggestions[1].why) <= flawspot.MAX_WHY


@pytest.mark.parametrize("text", ["", "   ", "I'm sorry, but I can't help with that image.",
                                  "I cannot analyse explicit content.", "This violates my safety policy."])
def test_parse_declined(text):
    a = flawspot.parse_answer(text, IDS, 2)
    assert a.status == "declined" and a.suggestions == [] and a.message


def test_parse_unusable():
    a = flawspot.parse_answer("The images look fine to me, mostly sharp.", IDS, 2)
    assert a.status == "unusable" and a.raw.startswith("The images")
    assert flawspot.parse_answer('{"other": 1}', IDS, 2).status == "unusable"


def test_ask_flaws_end_to_end(monkeypatch, tmp_path):
    imgs = [make_png(tmp_path / f"s{i}.png") for i in range(2)]
    seen = {}

    def fake_run(args, **kw):
        seen["args"] = args
        seen["files"] = sorted(p.name for p in Path(kw["cwd"]).iterdir())
        seen["img"] = Image.open(Path(kw["cwd"]) / "img1.png").info
        return RunResult(0, '{"flaws": [{"id": "burned", "images": [2], "why": "w"}]}', "", False)

    monkeypatch.setattr(advisor.shutil, "which", lambda n: "C:/bin/codex.cmd")
    monkeypatch.setattr(advisor._proc, "run_capture", fake_run)
    a = flawspot.ask_flaws("codex", knowledge(), imgs)
    assert a.status == "ok" and a.suggestions[0].images == [2]
    assert seen["files"] == ["advisor_context.md", "img1.png", "img2.png"]
    args = seen["args"]
    assert args[args.index("-i") + 1] == "img1.png" and args.count("-i") == 2
    assert args[-2] == "--" and "img1.png img2.png" in args[-1]
    assert not seen["img"].get("prompt")


def test_ask_flaws_failures(monkeypatch, tmp_path):
    imgs = [make_png(tmp_path / "s.png")]
    monkeypatch.setattr(advisor.shutil, "which", lambda n: "C:/bin/x")
    monkeypatch.setattr(advisor._proc, "run_capture", lambda a, **k: RunResult(2, "", "429 rate limit", False))
    a = flawspot.ask_flaws("grok", knowledge(), imgs)
    assert a.status == "failed" and "quota" in a.message
    monkeypatch.setattr(advisor._proc, "run_capture", lambda a, **k: RunResult(0, " ", "", False))
    assert flawspot.ask_flaws("grok", knowledge(), imgs).status == "declined"
    monkeypatch.setattr(advisor.shutil, "which", lambda n: None)
    assert flawspot.ask_flaws("grok", knowledge(), imgs).status == "failed"


def test_parse_refusal_around_empty_json_is_declined_and_unknown_only_is_unusable():
    assert flawspot.parse_answer('I cannot analyze these images. {"flaws": []}', IDS, 2).status == "declined"
    assert flawspot.parse_answer('{"flaws": [{"id": "unknown", "images": [1]}]}', IDS, 2).status == "unusable"
