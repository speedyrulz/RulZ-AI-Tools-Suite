"""The readouts and shortcuts beside Train settings (parity release 4.105.0, slice K): rulztrainer/app/extrasroutes.py,
GET /train/extras. The draft is the real one (webui.headless_form, in the test's temporary folder); the classic functions
are the real webui ones read through Hooks.classic, and every number is compared with what the classic function gives for
the same values. Nothing is trained, nothing leaves this machine, no GPU is used."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import config as C  # noqa: E402
from rulztrainer.app import api, extrasroutes, security  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)


def make_dataset(folder: Path, n: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (16, 16), (i * 10 % 255, 0, 0)).save(folder / f"p{i}.png")
        (folder / f"p{i}.txt").write_text("a photo", encoding="utf-8")
    return folder


class World:
    def __init__(self, tmp: Path, classic=None):
        self.tmp = tmp
        self.app = FastAPI()
        real = lambda name: getattr(webui, name, None)  # noqa: E731
        hooks = api.Hooks(version="t", form_factory=webui.headless_form, draft_file=tmp / ".webui_draft.json",
                          gpus=lambda: ["cpu"], app_root=tmp, classic=real if classic is None else classic)
        # (api.mount ends with a catch-all, so the router goes on the app first; it reaches the draft through the mount)
        router = APIRouter(prefix="/api/v1")
        extrasroutes.register(router, SimpleNamespace(hooks=hooks, draft=lambda: self.ui.draft()),
                              no_store=api.NO_STORE)
        self.app.include_router(router)
        self.ui = api.mount(self.app, hooks, dist_dir=tmp / "dist", names={"mypc"})
        self.client = TestClient(self.app, base_url=BASE, client=HERE)
        self.token = self.ui.tokens.issue()

    def change(self, changes: dict):
        d = self.ui.draft()
        r = self.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": changes},
                              headers={security.TOKEN_HEADER: self.token})
        assert r.status_code == 200, r.text
        return r.json()

    def get(self, parts: str = ""):
        r = self.client.get("/api/v1/train/extras" + (f"?parts={parts}" if parts else ""))
        assert r.status_code == 200, r.text
        return r.json()


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# ---------------------------------------------------------------- the presets and the answer's frame

def test_presets_are_the_classic_constants(world):
    body = world.get("sample")
    clean = {p["id"]: p["value"] for p in body["presets"]["clean"]}
    assert clean == {"slide": webui.CLEAN_SLIDE, "slide_muon": webui.CLEAN_SLIDE_MUON, "slide_ft": webui.CLEAN_SLIDE_FT,
                     "h3_image_40": webui.CLEAN_H3_IMAGE}
    assert [p["label"] for p in body["presets"]["clean"]] == ["Slide", "Slide Muon", "Slide FT", "H3 Image 40"]
    assert body["presets"]["h3_likeness"]["set"] == webui.H3_LIKENESS_RECIPE
    assert body["presets"]["h3_likeness"]["family"] == "minimax_h3_image"
    assert body["presets"]["still"]["targets"] == list(C.STILL_FFN_TARGETS)
    d = world.ui.draft()
    assert (body["id"], body["rev"]) == (d.id, d.rev)


def test_only_the_asked_parts_are_worked_out(world):
    body = world.get("sample")
    assert "sample" in body and "steps" not in body and "alpha" not in body and "clean" not in body
    assert set(world.get()) >= {"steps", "alpha", "clean", "sample", "presets", "id", "rev", "family"}


def test_an_unknown_part_is_a_400(world):
    r = world.client.get("/api/v1/train/extras?parts=steps,nope")
    assert r.status_code == 400 and r.json()["error"] == "bad_request"


def test_no_hooks_no_numbers_and_no_buttons(tmp_path):
    w = World(tmp_path, classic=lambda name: None)
    body = w.get()
    assert body["steps"] == "" and body["clean"] == "" and body["sample"] == ""
    assert body["presets"]["clean"] == [] and body["presets"]["h3_likeness"] is None


# ---------------------------------------------------------------- steps to epochs

def test_steps_readout_matches_the_classic_text(world, tmp_path):
    a = make_dataset(tmp_path / "ds_a", 5)
    b = make_dataset(tmp_path / "ds_b", 3)
    world.change({"datasets": [{"path": str(a), "resolutions": [1.0], "repeats": 4},
                               {"path": str(b), "resolutions": [1.0], "repeats": 2, "samples": 4}],
                  "steps": 200, "batch_size": 2, "gradient_accumulation": 2})
    got = world.get("steps")["steps"]
    # 5 x 4 = 20 and min(3 x 2, 4) = 4 pictures per epoch, 4 per step: 200 steps = 800 pictures = 33 epochs
    assert got == webui.steps_readout(200, 2, 2, 1, [(5, 4, 0), (3, 2, 4)], crops=False)
    assert got.startswith("About 33 epochs: 24 photos per epoch (repeats counted), 4 per step")


def test_steps_readout_counts_the_gpus_in_data_parallel_and_says_crops(world, tmp_path):
    a = make_dataset(tmp_path / "ds_a", 10)
    world.change({"datasets": [{"path": str(a), "resolutions": [1.0], "repeats": 1}], "steps": 100, "batch_size": 1,
                  "gradient_accumulation": 1, "crop_augment": "face"})
    plain = world.get("steps")["steps"]
    assert plain == webui.steps_readout(100, 1, 1, 1, [(10, 1, 0)], crops=True)
    assert plain.endswith("automatic crops are not counted.")
    world.change({"multi_gpu": "data_parallel", "devices": "cuda:0,cuda:1"})
    form = world.ui.draft().whole_state()["form"]
    if form["multi_gpu"] == "data_parallel":  # (this machine may not offer the mode: then the rule keeps it off)
        two = world.get("steps")["steps"]
        assert two == webui.steps_readout(100, 1, 1, 2, [(10, 1, 0)], crops=True)
        assert "2 per step" in two


def test_steps_readout_waits_for_an_uncounted_dataset(world, tmp_path):
    a = make_dataset(tmp_path / "ds_a", 5)
    world.change({"datasets": [{"path": str(a), "resolutions": [1.0], "repeats": 1},
                               {"path": str(tmp_path / "gone"), "resolutions": [1.0], "repeats": 1}]})
    assert world.get("steps")["steps"] == ""


def test_steps_readout_is_empty_without_a_dataset(world):
    world.change({"datasets": []})
    assert world.get("steps")["steps"] == ""


def test_steps_answer_names_no_path(world, tmp_path):
    a = make_dataset(tmp_path / "ds_secret_name", 2)
    world.change({"datasets": [{"path": str(a), "resolutions": [1.0], "repeats": 1}]})
    assert "ds_secret_name" not in world.client.get("/api/v1/train/extras").text


def test_picture_counts_are_kept_a_moment(tmp_path, monkeypatch):
    calls = []
    real = webui.dataset_counts

    def counting(paths, control_dirs=None):
        calls.append(list(paths))
        return real(paths, control_dirs)

    monkeypatch.setattr(webui, "dataset_counts", counting)
    w = World(tmp_path)
    a = make_dataset(tmp_path / "ds_a", 2)
    w.change({"datasets": [{"path": str(a), "resolutions": [1.0], "repeats": 1}]})
    w.get("steps")
    w.get("steps")
    assert len(calls) == 1


# ---------------------------------------------------------------- the alpha note

def test_alpha_note_is_empty_while_alpha_follows_rank(world):
    assert world.get("alpha")["alpha"] is None


def test_alpha_note_matches_config_when_alpha_differs(world):
    world.change({"lora_rank": 32, "lora_alpha": 8})
    cfg = world.ui.draft().config()
    rec = webui.wizard_recommendations(cfg, None, [], None).get("learning_rate")
    want = C.alpha_lr_note(cfg, rec[0] if rec else None)
    assert want is not None
    got = world.get("alpha")["alpha"]
    assert got == {"text": want[0], "warn": bool(want[1])}
    assert "alpha 8 at rank 32 scales each update by 8/32" in got["text"]


def test_alpha_note_warns_when_the_equivalent_rate_is_far_from_the_recommendation(world):
    world.change({"lora_rank": 64, "lora_alpha": 1, "learning_rate": 1e-3, "optimizer": "adamw8bit"})
    cfg = world.ui.draft().config()
    rec = webui.wizard_recommendations(cfg, None, [], None).get("learning_rate")
    want = C.alpha_lr_note(cfg, rec[0] if rec else None)
    got = world.get("alpha")["alpha"]
    assert got == {"text": want[0], "warn": bool(want[1])}


def test_alpha_scale_that_does_nothing_is_said(world):
    # lr_alpha_scale is greyed out while alpha equals rank, so the readout speaks through the config the classic helper reads
    cfg = world.ui.draft().config()
    cfg.lr_alpha_scale = True
    assert C.alpha_lr_note(cfg) == ("Scale LR to alpha = rank does nothing: alpha equals rank.", False)


# ---------------------------------------------------------------- the clean-end readout

def test_clean_end_readout_matches_the_classic_hint(world):
    cfg_form = SimpleNamespace(to_config=world.ui.draft().config)
    assert world.get("clean")["clean"] == webui.clean_share_hint(cfg_form)
    assert world.get("clean")["clean"].startswith("These timestep settings put ")


def test_clean_end_readout_says_what_the_schedule_means(world):
    world.change({"clean_share": "60:7:30:8:3"})
    got = world.get("clean")["clean"]
    assert got == webui.clean_share_hint(SimpleNamespace(to_config=world.ui.draft().config))
    assert "With the schedule: 60% until epoch 7, sliding to 30% by epoch 8" in got


def test_clean_end_readout_names_a_schedule_it_cannot_read(world):
    world.change({"clean_share": "abc"})
    got = world.get("clean")["clean"]
    assert got == webui.clean_share_hint(SimpleNamespace(to_config=world.ui.draft().config))
    assert got.startswith("Check the clean-end share:")


def test_clean_end_readout_is_kept_per_config(tmp_path, monkeypatch):
    calls = []
    real = webui.clean_share_hint

    def counting(form):
        calls.append(1)
        return real(form)

    monkeypatch.setattr(webui, "clean_share_hint", counting)
    w = World(tmp_path)
    w.get("clean")
    w.get("clean")
    assert len(calls) == 1
    w.change({"clean_share": "40"})
    w.get("clean")
    assert len(calls) == 2


# ---------------------------------------------------------------- the sample size

@pytest.mark.parametrize("aspect,mp,down", [("1:1", 1.0, 1), ("16:9", 2.0, 1), ("3:4", 16.0, 2), ("21:9", 0.25, 3)])
def test_sample_size_matches_the_classic_label(world, aspect, mp, down):
    world.change({"sample_aspect": aspect, "sample_mp": mp, "sample_downscale": down})
    sw, sh = webui.aspect_size(aspect, mp)
    want = f"= {sw} x {sh}"
    if down > 1:
        want += f", saved at {max(1, -(-sw // down))} x {max(1, -(-sh // down))}"
    assert world.get("sample")["sample"] == want


def test_sample_size_at_16_mp_downscaled_by_two(world):
    world.change({"sample_aspect": "1:1", "sample_mp": 16.0, "sample_downscale": 2})
    assert world.get("sample")["sample"] == "= 4096 x 4096, saved at 2048 x 2048"


# ---------------------------------------------------------------- the edit-training note

def test_edit_note_is_none_without_a_control_folder(world, tmp_path):
    a = make_dataset(tmp_path / "ds_a", 2)
    world.change({"datasets": [{"path": str(a), "resolutions": [1.0], "repeats": 1}]})
    assert world.get("edit")["edit"] is None


def test_edit_note_follows_the_ticks_and_the_model(world, tmp_path):
    a = make_dataset(tmp_path / "ds_a", 2)
    rows = [{"path": str(a), "resolutions": [1.0], "repeats": 1, "control_dir": "control"}]
    world.change({"datasets": rows})
    cfg = world.ui.draft().config()
    family = cfg.arch_name()
    got = world.get("edit")["edit"]
    text, warn = webui.edit_training_note(rows, family)  # the classic function's own answer for the same values
    assert got == {"text": text, "warn": warn} and text
    world.change({"model_preset": "FIBO-2.0-dev"})
    fibo = world.get("edit")
    assert fibo["family"] == "fibo2" and fibo["edit"]["warn"] is False and fibo["edit"]["text"].startswith("Edit training:")
    world.change({"model_preset": "SDXL-Base-1.0"})
    other = world.get("edit")
    assert other["family"] != "fibo2"
    assert other["edit"] == {"text": "Edit training is only supported for FIBO 2.0.", "warn": True}
    world.change({"datasets": []})
    assert world.get("edit")["edit"] is None


def test_a_failing_edit_note_says_so_and_spares_the_other_readouts(tmp_path, caplog):
    def classic(name):
        if name == "edit_training_note":
            def boom(*a, **k):
                raise RuntimeError("broken")
            return boom
        return getattr(webui, name, None)

    w = World(tmp_path, classic=classic)
    w.change({"datasets": [{"path": str(make_dataset(tmp_path / "ds_a", 1)), "control_dir": "control"}]})
    body = w.get()
    assert body["edit"] == {"error": "The note about control folders could not be worked out."}
    assert "sample" in body and body["sample"].startswith("= ")
    assert "edit-training note" in caplog.text


def test_edit_note_is_none_without_the_classic_function(tmp_path):
    w = World(tmp_path, classic=lambda name: None)
    assert w.get("edit")["edit"] is None


# ---------------------------------------------------------------- the family

def test_family_comes_from_the_config(world):
    assert world.get("sample")["family"] == world.ui.draft().config().arch_name()
