"""The info card beside a LoRA copied to ComfyUI (rulztrainer/comfycard.py): what it holds with and without a Test
LoRAs pick, what it never holds, which files it may overwrite, its names (Keep both, a pair), that it never fails a
copy, the pick route, the classic copy paths and the trigger word of a LoRA Isolation run. Temporary folders only."""
import asyncio
import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import webui  # noqa: E402

from rulztrainer import comfycard, comfycopy, isolation  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

PROMPT = "gwelt standing in a secret kitchen"


def lora(path: Path, step: int = 500, seed: int = 1) -> Path:
    header = json.dumps({"__metadata__": {"ss_steps": str(step)},
                         "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<ff", seed, seed + 1))
    return path


def png(path: Path, color=(200, 10, 10)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", PROMPT)  # what a probe or test picture may carry
    Image.new("RGB", (16, 16), color).save(path, pnginfo=info)
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job(tmp_path, probe=True, config=True, **over) -> tuple[Path, Path]:
    """(job folder, its final LoRA)."""
    d = tmp_path / "output" / "myjob"
    src = lora(d / "myjob.safetensors")
    if config:
        cfg = TrainConfig(job_name="myjob", trigger_word="gwelt", sample_prompts=[PROMPT],
                          dataset_dir=str(tmp_path / "private photos"), **over)
        cfg.save(d / "config.yaml")
    if probe:
        png(d / "probes" / "step000500_face_1.png")
    return d, src


def copy(tmp_path, src, name=None) -> Path:
    folder = tmp_path / "loras"
    folder.mkdir(exist_ok=True)
    target = folder / (name or src.name)
    target.write_bytes(src.read_bytes())
    return target


def read(target: Path) -> dict:
    return json.loads((target.parent / (target.stem + ".rulz.json")).read_text(encoding="utf-8"))


def test_case(tmp_path, src, strength=0.8, companions=None, contestant_extra=None) -> Path:
    """A finished test of this PC whose one LoRA is src: two strengths and the base column."""
    d = tmp_path / "output" / "_tests" / "t20261201-000000-abcd"
    spec = {"version": 1, "test_id": d.name, "name": "secret test name", "prompts": [PROMPT, "second"],
            "prompt_kinds": ["face", "both"], "seeds": [1], "strengths": [0.0, 0.8, 1.0], "devices": ["cuda:0"],
            "contestants": [{"id": "c1", "label": "label", "lora": str(src), "config": str(src.parent / "config.yaml"),
                             "run_id": "r1", **(contestant_extra or {})}], "soups": []}
    cells = []
    for s, scores in ((0.0, (10, 11)), (0.8, (50, 90)), (1.0, (60, 61))):
        for pi, score in enumerate(scores):
            image = f"images/c1/s{s:.2f}_p{pi}_seed1.png"
            png(d / image, color=(int(s * 100), pi * 100, 0))
            cells.append({"contestant": "c1", "strength": s, "prompt": pi, "seed": 1, "image": image,
                          "combined": score})
    results = {"contestants": [{"id": "c1", "label": "label", "sha256": sha(src), "kind": "file"}], "cells": cells,
               "columns": [{"contestant": "c1", "strength": s, "combined": 50, "n": 2} for s in (0.0, 0.8, 1.0)],
               "render": {"width": 512, "height": 512, "steps": 9, "cfg": 2.0}}
    if companions:
        results["companions"] = companions
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (d / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return d


test_case.__test__ = False  # a helper


def remember(tmp_path, d, strength=0.8, **kw):
    root = tmp_path / "output" / "_tests"
    return comfycard.remember_pick(d, "c1", strength, tests_root=root, base=tmp_path, **kw)


def write(tmp_path, src, target):
    return comfycard.write_card([src], [target], comfycard.picks_path(tmp_path / "output" / "_tests"))


def assert_clean(tmp_path, target: Path) -> None:
    text = (target.parent / (target.stem + ".rulz.json")).read_text(encoding="utf-8")
    for secret in (str(tmp_path), str(tmp_path).replace("\\", "\\\\"), "private photos", "secret", "output",
                   PROMPT, "combined", "likeness", "_tests"):
        assert secret not in text, secret
    picture = target.parent / (target.stem + ".preview.png")
    if picture.exists():
        assert b"tEXt" not in picture.read_bytes() and b"iTXt" not in picture.read_bytes()
        with Image.open(picture) as im:
            assert not im.info


# ---------------------------------------------------------------- what the card holds


def test_without_a_pick_the_strength_is_one_and_marked_not_tested(tmp_path):
    d, src = job(tmp_path, sample_steps=8, sample_cfg=1.0, model_path="krea/Krea-2-Raw", model_arch="krea2")
    target = copy(tmp_path, src)
    out = write(tmp_path, src, target)
    assert out["written"] and "1.0, not tested" in out["note"]
    card = read(target)
    assert card["made_by"] == "RulZ AI Trainer" and card["version"] == 1 and card["family"] == "krea2"
    assert card["files"] == [{"name": "myjob.safetensors", "sha256": sha(src)}]
    assert (card["trigger"], card["strength"], card["strength_source"]) == ("gwelt", 1.0, "not tested")
    assert (card["steps"], card["cfg"], card["companions"]) == (8, 1.0, [])
    assert card["turbo_lora"] == "krea2_turbo_lora_rank_64_bf16.safetensors"  # "auto", by the family's rule
    picture = target.parent / "myjob.preview.png"
    assert card["preview"] == {"name": "myjob.preview.png", "sha256": sha(picture)}
    assert_clean(tmp_path, target)


def test_without_a_config_or_a_picture_those_fields_are_left_out(tmp_path):
    d, src = job(tmp_path, probe=False, config=False)
    target = copy(tmp_path, src)
    out = write(tmp_path, src, target)
    assert out["written"] and "settings could not be read" in out["note"]
    card = read(target)
    assert not {"trigger", "steps", "cfg", "family", "turbo_lora", "preview"} & set(card)
    assert card["strength_source"] == "not tested" and not (target.parent / "myjob.preview.png").exists()


def test_a_distilled_sampling_model_gets_no_turbo_lora_and_is_named(tmp_path):
    d, src = job(tmp_path, model_arch="krea2", model_path="krea/Krea-2-Raw",
                 sample_model_path=str(tmp_path / "private photos" / "Krea-2-Turbo"), sample_steps=8)
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    card = read(target)
    assert "turbo_lora" not in card
    assert card["notes"] == ["Steps and CFG are for the sampling model Krea-2-Turbo, a distilled model: use it "
                             "without a turbo LoRA."]
    assert_clean(tmp_path, target)


def test_a_pick_gives_its_strength_render_settings_companions_and_best_picture(tmp_path):
    d, src = job(tmp_path, model_arch="krea2", model_path="krea/Krea-2-Raw", sample_steps=28)
    t = test_case(tmp_path, src, companions=[{"name": "detail.safetensors", "strength": 0.5, "sha256": "a" * 64}])
    assert remember(tmp_path, t, file=src) == 0.8
    target = copy(tmp_path, src)
    out = write(tmp_path, src, target)
    assert out["written"] and "0.80, from your Test LoRAs pick" in out["note"]
    card = read(target)
    assert (card["strength"], card["strength_source"], card["steps"], card["cfg"]) == (0.8, "test pick", 9, 2.0)
    assert card["turbo_lora"].startswith("krea2_turbo")
    assert card["companions"] == [{"name": "detail.safetensors", "strength": 0.5}]
    with Image.open(target.parent / "myjob.preview.png") as im:  # the column's highest combined cell (0.8, prompt 1)
        assert im.convert("RGB").getpixel((0, 0)) == (80, 100, 0)
    assert_clean(tmp_path, target)


def test_a_pick_never_names_a_strength_for_another_file(tmp_path):
    d, src = job(tmp_path)
    t = test_case(tmp_path, src)
    remember(tmp_path, t)
    lora(src, step=500, seed=9)  # the run overwrote the file after the test
    with pytest.raises(comfycard.PickError, match="changed since the test"):
        remember(tmp_path, t, file=src)
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    assert (read(target)["strength"], read(target)["strength_source"]) == (1.0, "not tested")


@pytest.mark.parametrize("strength", [0.0, 0.9, -1.0, None])
def test_only_a_column_of_the_test_above_zero_is_remembered(tmp_path, strength):
    d, src = job(tmp_path)
    t = test_case(tmp_path, src)
    with pytest.raises(comfycard.PickError):
        remember(tmp_path, t, strength=strength)
    assert not (tmp_path / "output" / "_tests" / "picks.json").exists()


def test_a_pick_whose_test_is_gone_keeps_its_strength_and_takes_the_runs_picture(tmp_path):
    d, src = job(tmp_path)
    t = test_case(tmp_path, src)
    remember(tmp_path, t)
    (t / "results.json").unlink()
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    assert read(target)["strength"] == 0.8
    with Image.open(target.parent / "myjob.preview.png") as im:
        assert im.convert("RGB").getpixel((0, 0)) == (200, 10, 10)


def test_a_broken_picks_file_is_read_as_empty(tmp_path):
    d, src = job(tmp_path)
    (tmp_path / "output" / "_tests").mkdir(parents=True)
    (tmp_path / "output" / "_tests" / "picks.json").write_text("{nonsense", encoding="utf-8")
    target = copy(tmp_path, src)
    assert write(tmp_path, src, target)["written"] and read(target)["strength_source"] == "not tested"


@pytest.mark.parametrize("over", [
    {"model_path": "krea/Krea-2-Turbo"},
    {"model_path": "krea/Krea-2-Raw", "sample_model_path": "krea/Krea-2-Turbo"},
])
def test_a_turbo_lora_set_by_hand_is_not_named_for_a_distilled_model(tmp_path, over):
    d, src = job(tmp_path, model_arch="krea2", turbo_lora="/x/krea2_turbo_lora_rank_64_bf16.safetensors",
                 turbo_lora_strength=0.7, **over)
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    assert not {"turbo_lora", "turbo_strength"} & set(read(target))
    remember(tmp_path, test_case(tmp_path, src))  # the pick's saved settings neither
    write(tmp_path, src, target)
    card = read(target)
    assert card["strength_source"] == "test pick" and not {"turbo_lora", "turbo_strength"} & set(card)
    assert "without a turbo LoRA" in card["notes"][0] or "needs no turbo LoRA" in card["notes"][0]


@pytest.mark.parametrize("arch, folder", [("wan22_14b", "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1"),
                                          ("wan22_14b_i2v", "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1")])
def test_the_lightning_pair_gets_its_own_steps_cfg_and_release_folder(tmp_path, arch, folder):
    pair = (f"{folder}/high_noise_model.safetensors", f"{folder}/low_noise_model.safetensors")
    how = comfycard.sampling(TrainConfig(model_arch=arch, sample_steps=40, sample_cfg=4.0))
    assert (how["steps"], how["cfg"], how["turbo_lora"], how["turbo_lora_2"]) == (4, 1.0, *pair)
    cached = [f"C:\\Users\\someone\\hub\\snapshots\\abc\\{p}".replace("/", "\\") for p in pair]  # resolved downloads
    how = comfycard.sampling(TrainConfig(model_arch=arch, turbo_lora=cached[0], turbo_lora_2=cached[1],
                                         sample_steps=40, sample_cfg=4.0))
    assert (how["steps"], how["cfg"], how["turbo_lora"], how["turbo_lora_2"]) == (4, 1.0, *pair)
    own = comfycard.sampling(TrainConfig(model_arch=arch, turbo_lora="/a/mine/high_noise_model.safetensors",
                                         turbo_lora_2="/a/mine/low_noise_model.safetensors", sample_steps=40))
    assert (own["steps"], own["cfg"]) == (4, 1.0)  # any pair renders so
    assert (own["turbo_lora"], own["turbo_lora_2"]) == ("high_noise_model.safetensors", "low_noise_model.safetensors")
    off = comfycard.sampling(TrainConfig(model_arch=arch, turbo_lora="", sample_steps=40, sample_cfg=4.0))
    assert (off["steps"], off["cfg"]) == (40, 4.0) and "turbo_lora" not in off
    # a pick keeps both: the test's record holds sample_steps, not what the pair rendered at
    d, src = job(tmp_path, model_arch=arch, sample_steps=40, sample_cfg=4.0)
    for where in ("pc", "vast1"):
        remember(tmp_path, test_case(tmp_path, src), where=where)
        target = copy(tmp_path, src)
        write(tmp_path, src, target)
        card = read(target)
        assert (card["strength_source"], card["steps"], card["cfg"]) == ("test pick", 4, 1.0)
        assert (card["turbo_lora"], card["turbo_lora_2"]) == pair


def test_a_sample_lora_carries_its_strength(tmp_path):
    d, src = job(tmp_path, sample_lora="/x/style.safetensors", sample_lora_strength=0.5)
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    assert (read(target)["sample_lora"], read(target)["sample_lora_strength"]) == ("style.safetensors", 0.5)
    remember(tmp_path, test_case(tmp_path, src))
    write(tmp_path, src, target)
    card = read(target)
    assert (card["strength_source"], card["sample_lora_strength"]) == ("test pick", 0.5)
    assert "sample_lora_strength" not in comfycard.sampling(TrainConfig(sample_lora="/x/style.safetensors"))


def test_an_instance_tests_pick_gives_the_steps_and_cfg_it_rendered_with(tmp_path):
    d, src = job(tmp_path, model_arch="krea2", model_path="krea/Krea-2-Raw", sample_steps=28, sample_cfg=4.0)
    remember(tmp_path, test_case(tmp_path, src), where="vast1")  # it rendered at 9 steps, CFG 2
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    card = read(target)
    assert (card["strength_source"], card["steps"], card["cfg"]) == ("test pick", 9, 2.0)
    assert card["turbo_lora"].startswith("krea2_turbo") and "the test's" in card["notes"][0]


# ---------------------------------------------------------------- the trigger word


@pytest.mark.parametrize("over, words", [
    ({}, ["gwelt"]),
    ({"isolation": True, "isolation_class": "man"}, ["gweltman"]),
    ({"isolation": True, "trigger_word": "gweltwoman"}, ["gweltwoman"]),
    ({"isolation": True, "isolation_kind": "style"}, ["gwelt"]),
    ({"isolation": True}, None),  # the class came from the captions: not certain
    ({"datasets": [{"path": "/a", "trigger": "anna"}, {"path": "/b"}]}, ["anna", "gwelt"]),
    ({"isolation": True, "datasets": [{"path": "/a", "trigger": "anna", "class": "a woman"}, {"path": "/b"}]}, None),
])
def test_the_trigger_is_the_word_the_run_trained_on_or_is_left_out(over, words):
    cfg = TrainConfig(**{"trigger_word": "gwelt", **over})
    got, why = isolation.prompt_triggers(cfg)
    assert (got, why) == (([], isolation.NO_TRIGGER) if words is None else (words, ""))


def test_an_isolation_run_without_a_certain_trigger_says_so(tmp_path):
    d, src = job(tmp_path, isolation=True)
    target = copy(tmp_path, src)
    out = write(tmp_path, src, target)
    card = read(target)
    assert "trigger" not in card and isolation.NO_TRIGGER in out["note"] and isolation.NO_TRIGGER in card["notes"]
    assert_clean(tmp_path, target)


def test_several_subjects_are_listed_apart(tmp_path):
    d, src = job(tmp_path, datasets=[{"path": "/x/a", "trigger": "anna"}, {"path": "/x/b", "trigger": "ben"}])
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    assert read(target)["triggers"] == ["anna", "ben"] and "trigger" not in read(target)


# ---------------------------------------------------------------- which files it may write


def test_a_card_or_picture_of_another_program_is_left_alone(tmp_path):
    d, src = job(tmp_path)
    target = copy(tmp_path, src)
    foreign = target.parent / "myjob.rulz.json"
    foreign.write_text('{"mine": true}', encoding="utf-8")
    out = write(tmp_path, src, target)
    assert not out["written"] and "not made by this app" in out["note"]
    assert foreign.read_text(encoding="utf-8") == '{"mine": true}'
    assert not (target.parent / "myjob.preview.png").exists()
    foreign.unlink()
    picture = png(target.parent / "myjob.preview.png", color=(1, 2, 3))
    before = picture.read_bytes()
    out = write(tmp_path, src, target)
    assert out["written"] and "myjob.preview.png was not made by this app" in out["note"]
    assert picture.read_bytes() == before and "preview" not in read(target)
    assert write(tmp_path, src, target)["written"] and picture.read_bytes() == before


def test_its_own_card_is_refreshed_and_a_stale_picture_of_its_own_goes(tmp_path):
    d, src = job(tmp_path)
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    first = read(target)["preview"]["sha256"]
    (d / "probes" / "step000500_face_1.png").unlink()
    write(tmp_path, src, target)  # the same LoRA, no picture any more: the one there stays
    assert read(target)["preview"]["sha256"] == first
    lora(src, seed=7)
    target = copy(tmp_path, src)
    write(tmp_path, src, target)  # another LoRA: our picture of the old one would mislead
    assert "preview" not in read(target) and not (target.parent / "myjob.preview.png").exists()
    assert read(target)["files"][0]["sha256"] == sha(src)
    assert not list(target.parent.glob("*.tmp"))


def test_keep_both_and_a_pair_name_the_card_after_the_copy(tmp_path):
    d, src = job(tmp_path)
    write(tmp_path, src, copy(tmp_path, src, "myjob_2.safetensors"))
    assert (tmp_path / "loras" / "myjob_2.rulz.json").is_file()
    assert (tmp_path / "loras" / "myjob_2.preview.png").is_file()
    hi, lo = lora(d / "myjob_high_noise.safetensors", seed=2), lora(d / "myjob_low_noise.safetensors", seed=3)
    targets = [copy(tmp_path, hi, "myjob_3_high_noise.safetensors"),
               copy(tmp_path, lo, "myjob_3_low_noise.safetensors")]
    assert comfycard.write_card([hi, lo], targets, None)["written"]
    card = json.loads((tmp_path / "loras" / "myjob_3.rulz.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in card["files"]] == [t.name for t in targets]


def test_a_card_that_cannot_be_written_never_raises(tmp_path):
    d, src = job(tmp_path)
    target = copy(tmp_path, src)
    (target.parent / "myjob.rulz.json").mkdir()  # something in the way
    out = write(tmp_path, src, target)
    assert out["written"] is False and out["note"]
    out = comfycard.write_card([src], [tmp_path / "gone.safetensors"], None)
    assert out["written"] is False and "could not be written" in out["note"]


# ---------------------------------------------------------------- the switch


def test_the_switch_is_on_unless_saved_off_and_other_keys_stay(tmp_path):
    f = tmp_path / "s.json"
    assert comfycopy.card_enabled(f)
    f.write_text(json.dumps({"notify": {"x": 1}}), encoding="utf-8")
    comfycopy.save_settings(f, {"comfy_loras": "a", "comfy_card": False})
    assert not comfycopy.card_enabled(f)
    comfycopy.save_settings(f, {"comfy_loras": "b"})  # not named: kept
    saved = json.loads(f.read_text(encoding="utf-8"))
    assert saved["comfy_card"] is False and saved["notify"] == {"x": 1} and saved["comfy_loras"] == "b"


# ---------------------------------------------------------------- the classic copy paths


class Dlg:
    def close(self):
        pass


def panel(tmp_path, monkeypatch, files, card=True):
    notes: list = []
    monkeypatch.setattr(webui.ui, "notify", lambda text, **kw: notes.append(text))

    async def io_bound(fn, *a, **kw):
        return fn(*a, **kw)

    monkeypatch.setattr(webui.run, "io_bound", io_bound)
    monkeypatch.setattr(webui, "lt_root", lambda: tmp_path / "output" / "_tests")
    folder = tmp_path / "loras"
    folder.mkdir(exist_ok=True)
    settings = tmp_path / "settings.json"
    comfycopy.save_settings(settings, {"comfy_loras": str(folder), "comfy_subfolders": False, "comfy_card": card})
    p = webui.JobFiles.__new__(webui.JobFiles)
    p.job_dir = files[0].parent
    p.picked_files = lambda: files
    p.job_family = lambda: ""
    p.comfy_settings_path = lambda: settings
    return p, folder, notes


def test_classic_copy_writes_the_card_also_when_the_file_is_already_there(tmp_path, monkeypatch):
    d, src = job(tmp_path)
    p, folder, notes = panel(tmp_path, monkeypatch, [src])
    asyncio.run(webui.JobFiles.copy_to_comfy(p))
    assert (folder / "myjob.rulz.json").is_file() and any("Info card written" in n for n in notes)
    (folder / "myjob.rulz.json").unlink()
    notes.clear()
    asyncio.run(webui.JobFiles.copy_to_comfy(p))  # "Already in ComfyUI"
    assert (folder / "myjob.rulz.json").is_file() and notes[0].startswith("Already in ComfyUI")
    asyncio.run(webui.JobFiles.finish_copy(p, Dlg(), src, folder / src.name, "", "both"))
    assert (folder / "myjob_2.rulz.json").is_file()


def test_classic_pair_copies_write_one_card(tmp_path, monkeypatch):
    d, _ = job(tmp_path)
    files = [lora(d / "myjob_high_noise.safetensors", seed=2), lora(d / "myjob_low_noise.safetensors", seed=3)]
    p, folder, notes = panel(tmp_path, monkeypatch, files)
    asyncio.run(webui.JobFiles.copy_to_comfy(p))
    assert (folder / "myjob.rulz.json").is_file()
    pairs = [(f, folder / f.name) for f in files]
    lora(files[0], seed=8)
    asyncio.run(webui.JobFiles.finish_copy_pair(p, Dlg(), pairs, "", "replace"))
    listed = {f["name"]: f["sha256"] for f in read(folder / "myjob.safetensors")["files"]}
    assert listed == {f.name: sha(f) for f in files}


def test_classic_copy_with_the_switch_off_writes_nothing(tmp_path, monkeypatch):
    d, src = job(tmp_path)
    p, folder, notes = panel(tmp_path, monkeypatch, [src], card=False)
    asyncio.run(webui.JobFiles.copy_to_comfy(p))
    assert [f.name for f in folder.iterdir()] == ["myjob.safetensors"] and len(notes) == 1
    write(tmp_path, src, folder / src.name)  # a card from before the switch went off
    old = (folder / "myjob.rulz.json").read_bytes()
    lora(src, seed=8)
    notes.clear()
    asyncio.run(webui.JobFiles.finish_copy(p, Dlg(), src, folder / src.name, "", "replace"))
    assert (folder / "myjob.rulz.json").read_bytes() == old
    assert any("describes an earlier file" in n for n in notes)


def test_classic_pick_remembers_the_strength(tmp_path, monkeypatch):
    d, src = job(tmp_path)
    t = test_case(tmp_path, src)
    monkeypatch.setattr(webui, "lt_root", lambda: tmp_path / "output" / "_tests")
    ok, text = webui.lt_remember_pick(t, "c1", 0.8, base=tmp_path)
    assert ok and "0.80" in text
    ok, text = webui.lt_remember_pick(t, "c1", 0.0, base=tmp_path)
    assert not ok and "Strength 0" in text
    target = copy(tmp_path, src)
    write(tmp_path, src, target)
    assert read(target)["strength"] == 0.8


# ---------------------------------------------------------------- the new UI's routes


@pytest.fixture
def world(tmp_path, monkeypatch):
    import test_test_routes as R

    import demo_runs

    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    return R.make_world(tmp_path, monkeypatch)


def post(w, path, body):
    return w.client.post("/api/v1" + path, json=body, headers=w.head)


def test_the_pick_route_remembers_and_the_copy_writes_that_strength(world, tmp_path):
    tid = world.tests["done"]
    url = f"/tests/pc/{tid}/pick/c1"
    for bad in ({}, {"strength": 0}, {"strength": 0.55}, {"strength": "1.0"}):
        assert post(world, url, bad).status_code == 400, bad
    assert post(world, f"/tests/pc/{tid}/pick/c9", {"strength": 1.0}).status_code == 404
    assert post(world, url, {"strength": 0.8}).json() == {"remembered": True, "strength": 0.8}
    folder = tmp_path / "comfy"
    folder.mkdir()
    r = world.client.put("/api/v1/settings/comfyui", headers=world.head,
                         json={"folder": str(folder), "subfolders": False})
    assert r.status_code == 200
    answer = post(world, f"/runs/{world.a}/comfyui", {"name": "finished-elena_000200.safetensors"}).json()
    assert answer["card"]["written"] and "0.80" in answer["card"]["note"]
    assert json.loads((folder / "finished-elena_000200.rulz.json").read_text(encoding="utf-8"))["strength"] == 0.8
    r = world.client.put("/api/v1/settings/comfyui", headers=world.head,
                         json={"folder": str(folder), "subfolders": False, "card": False})
    assert r.status_code == 200 and world.client.get("/api/v1/settings/comfyui").json()["card"] is False
    again = post(world, f"/runs/{world.a}/comfyui", {"name": "finished-elena_000200.safetensors"}).json()
    assert "card" not in again
    assert world.client.put("/api/v1/settings/comfyui", headers=world.head,
                            json={"folder": "", "subfolders": False, "card": 1}).status_code == 400


def test_a_card_that_fails_leaves_the_copy_successful(world, tmp_path, monkeypatch):
    folder = tmp_path / "comfy"
    folder.mkdir()
    world.client.put("/api/v1/settings/comfyui", headers=world.head,
                     json={"folder": str(folder), "subfolders": False})

    def broken(*a, **k):
        raise RuntimeError("no room")

    monkeypatch.setattr(comfycard, "write_card", broken)
    r = post(world, f"/runs/{world.a}/comfyui", {"name": "finished-elena.safetensors"})
    assert r.status_code == 200 and r.json()["result"] == "copied" and r.json()["card"]["written"] is False
    assert (folder / "finished-elena.safetensors").is_file()


def test_the_pick_route_refuses_an_instance_test_that_cannot_be_checked(world):
    tid = world.tests["instance"]
    url = f"/tests/4242/{tid}/pick/c1"
    r = post(world, url, {"strength": 1.0})
    assert r.status_code == 409 and "not on this PC" in r.json()["message"]
    here = world.root / "fleet" / "4242" / "vast-run" / "vast-run_000200.safetensors"
    here.parent.mkdir(parents=True)
    here.write_bytes(b"not the file the test used")
    r = post(world, url, {"strength": 1.0})
    assert r.status_code == 409 and "changed since the test" in r.json()["message"]
    import demo_runs

    here.write_bytes(demo_runs.demo_lora_bytes(200))
    assert post(world, url, {"strength": 1.0}).status_code == 200
    (world.root / "fleet" / "4242" / "_tests" / tid / "remote.json").unlink()
    assert post(world, url, {"strength": 1.0}).status_code == 409
