"""One answer to "what is the trigger word?" (rulztrainer/triggers.py): a run whose trigger is set on its dataset, not on
the run, reads it everywhere the run's own would be read (the automatic test, self-training, the reward stage, the
prompt check, crop captions), and a dropped caption trains the word of its own picture, LoRA Isolation's
joined word included. CPU only."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import autotest, promptcheck  # noqa: E402
from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import isolation as ISO  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig, apply_preset  # noqa: E402

ON_DATASET = [{"path": "data/anna", "trigger": "ohwx"}]


# ---------------------------------------------------------------- the readers of a run's word


def test_the_automatic_test_reads_the_datasets_trigger():
    cfg = TrainConfig(datasets=ON_DATASET, sample_prompts=["{trigger}, a photo of a woman in a park"])
    preset = lambda key, trigger, subject: (promptcheck.build(key, trigger, subject), "face")  # noqa: E731
    assert [p["text"] for p in autotest.prompts(cfg, preset)] == ["ohwx, a photo of a woman in a park"]
    cfg.sample_prompts = []
    assert all("ohwx" in p["text"] for p in autotest.prompts(cfg, preset))
    cfg.trigger_word = "mira"  # the run's own word comes first
    assert all("mira" in p["text"] and "ohwx" not in p["text"] for p in autotest.prompts(cfg, preset))


@pytest.mark.parametrize("over, words", [
    ({"datasets": ON_DATASET}, "ohwx"),
    ({"datasets": ON_DATASET, "trigger_word": "mira"}, "mira"),
    ({"datasets": [{"path": "data/anna"}]}, "the person"),
    ({"datasets": [{"path": "data/x"}, *ON_DATASET]}, "ohwx"),  # (the first dataset that has one)
])
@pytest.mark.parametrize("stage", ["selftrain", "reward"])
def test_self_training_and_the_reward_stage_say_the_datasets_trigger(tmp_path, over, words, stage):
    on = {"selftrain": True} if stage == "selftrain" else {"reward_steps": 10}
    tr = T.Trainer(TrainConfig(output_dir=str(tmp_path), job_name="job", device="cpu", model_arch="krea2", **on, **over))
    prompts = getattr(tr.cfg, f"{stage}_prompts")
    assert prompts and all(words in p for p in prompts), prompts


def test_the_prompt_check_and_the_identity_preset_read_the_datasets_trigger():
    cfg = TrainConfig(datasets=ON_DATASET, probe_checks=["standing_plain"])
    assert [c.prompt.split(",")[0] for c in promptcheck.extra_checks(cfg)] == ["full body photo of ohwx standing straight "
                                                                             "facing the camera"]
    out = apply_preset({"datasets": ON_DATASET}, "identity")
    assert "ohwx" in out["probe_face_prompt"] and "ohwx" in out["probe_body_prompt"]
    assert "the character" in apply_preset({"datasets": [{"path": "a"}]}, "identity")["probe_face_prompt"]


def test_the_pages_prompts_read_the_datasets_trigger():
    """The Identity preset's switch, and the Wizard's probe prompts and suggested samples (both pages' Guide)."""
    import webui
    from rulztrainer.app import guide, rules

    form = webui.headless_form()
    form.w["datasets"].value = ON_DATASET
    out = rules.identity_recipe({"datasets": form.w["datasets"].value, "trigger_word": ""})
    assert "ohwx" in out["probe_face_prompt"] and "trigger_word" not in out
    g = guide.Guide(form.w, form)
    g.set_goal("character")
    g.set_up_identity(force=True)
    assert "ohwx" in form.w["probe_face_prompt"].value and "ohwx" in form.w["probe_body_prompt"].value
    assert "ohwx" in form.w["sample_prompts"].value
    form.w["trigger_word"].value = "mira"  # the run's own word comes first
    g.set_up_identity(force=True)
    assert "mira" in form.w["probe_face_prompt"].value


def test_the_start_warning_says_what_an_uncaptioned_photo_trains_on(tmp_path):
    import webui

    folders = []
    for name in ("anna", "plain"):
        folders.append(tmp_path / name)
        folders[-1].mkdir()
        Image.new("RGB", (64, 64)).save(folders[-1] / "a.png")

    def warned(*datasets, **over):
        return next(w for w in webui.start_warnings(TrainConfig(datasets=list(datasets), **over)) if "no caption" in w)

    anna, plain = {"path": str(folders[0]), "trigger": "ohwx"}, {"path": str(folders[1])}
    assert warned(anna) == "1 of 1 images have no caption: they train on the trigger word alone."
    assert warned(plain) == "1 of 1 images have no caption: they train on an empty prompt."
    assert warned(anna, plain) == ("2 of 2 images have no caption: they train on the trigger word alone, 1 of them (no "
                                   "trigger word is set) on an empty prompt.")
    assert warned(anna, plain, trigger_word="mira").endswith("they train on the trigger word alone.")


def test_a_crop_caption_reads_the_pictures_own_trigger(tmp_path):
    anna, mira = tmp_path / "anna", tmp_path / "mira"
    cfg = TrainConfig(datasets=[{"path": str(anna), "trigger": "ohwx"}, {"path": str(mira)}], trigger_word="mira",
                      crop_augment="face", crop_face_caption="{trigger} portrait, {raw}", crop_augment_min_px=64,
                      cache_dir=str(tmp_path / "cache"), model_arch="krea2")
    items, found = [], {}
    for folder, caption in ((anna, "ohwx, smiling"), (mira, "mira, smiling")):
        folder.mkdir()
        p = folder / "1.png"
        Image.new("RGB", (2000, 2000)).save(p)
        items.append(D.Item(image=p, caption=caption, width=512, height=512, latent_path=folder / "c" / "l" / "1.st",
                            latent_flip_path=None, text_path=folder / "t.st", dataset=str(folder)))
        found[str(p.resolve())] = {"W": 2000, "H": 2000, "bbox": [800, 800, 1200, 1200], "det": 0.9}
    crops = [it for it in D.augment_items(items, cfg, found) if it.category == "face_crop"]
    assert [it.caption for it in crops] == ["ohwx portrait, smiling", "mira portrait, smiling"]


# ---------------------------------------------------------------- caption dropout


def _items(cfg, folders, tmp_path, value: float = 1.0):
    lat, own = tmp_path / "lat.safetensors", tmp_path / "own.safetensors"
    save_file({"latent": torch.zeros(128, 4, 4)}, str(lat))
    save_file({"embeds": torch.full((3, 4096), value).to(torch.bfloat16)}, str(own))
    return [D.Item(image=d / "1.png", caption="c", width=64, height=64, latent_path=lat, latent_flip_path=None,
                   text_path=own, dataset=str(d)) for d in folders]


def _train_on(items, cfg) -> list[str]:
    """Which text each picture trains on, by the text's own words: every job the text cache makes is written with a
    value of its own, and load_batch's answer is read back."""
    jobs, _ = D.text_jobs(items, cfg)
    names = {}
    for n, (path, (text, _)) in enumerate(jobs.items(), start=2):
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"embeds": torch.full((3, 4096), float(n)).to(torch.bfloat16)}, str(path))
        names[float(n)] = text
    rng = random.Random(0)
    read = [D.load_batch([it], cfg, rng)[1] for it in items]  # (one by one: a pair has another shape than a photo)
    return [names.get(float(e.float().mean()), "its caption") for e in read]


@pytest.mark.parametrize("keep", [True, False])
def test_a_dropped_caption_is_its_datasets_trigger(tmp_path, keep):
    gwelt, mira, plain = tmp_path / "gwelt", tmp_path / "mira", tmp_path / "plain"
    cfg = TrainConfig(datasets=[{"path": str(gwelt), "trigger": "gwelt"}, {"path": str(mira), "trigger": "mira"},
                                {"path": str(plain)}],
                      caption_dropout=1.0, caption_dropout_keep_trigger=keep, cache_dir=str(tmp_path / "cache"),
                      model_arch="krea2")
    items = _items(cfg, (gwelt, mira, plain), tmp_path)
    assert _train_on(items, cfg) == (["gwelt", "mira", ""] if keep else ["", "", ""])


def test_a_run_with_its_own_trigger_and_no_datasets_words_caches_and_trains_what_it_did(tmp_path):
    anna, bob = tmp_path / "anna", tmp_path / "bob"
    cfg = TrainConfig(datasets=[{"path": str(anna)}, {"path": str(bob)}], trigger_word="zkrea", caption_dropout=1.0,
                      cache_dir=str(tmp_path / "cache"), model_arch="krea2")
    items = _items(cfg, (anna, bob), tmp_path)
    jobs, total = D.text_jobs(items, cfg)
    assert jobs == {D.text_cache_path(cfg, "zkrea"): ("zkrea", None)} and total == 2  # (the captions' own file is there)
    assert _train_on(items, cfg) == ["zkrea", "zkrea"]


def test_the_text_encoder_is_asked_for_when_a_datasets_dropped_caption_is_missing(tmp_path, monkeypatch):
    """prepare_cache's own look at what is missing, before text_jobs is ever read."""
    mira = tmp_path / "mira"
    cfg = TrainConfig(datasets=[{"path": str(mira), "trigger": "mira"}], cache_dir=str(tmp_path / "cache"),
                      model_arch="krea2", sample_every=0, sample_prompts=[], probe_every=0)
    items = _items(cfg, (mira,), tmp_path)
    save_dir = cfg.resolved_cache_dir() / "text"
    save_dir.mkdir(parents=True)
    for text in ("",):  # everything an older version cached for this run
        save_file({"embeds": torch.zeros(3, 4)}, str(D.text_cache_path(cfg, text)))

    class Asked(Exception):
        pass

    def encoder(*a):
        raise Asked

    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg, tr.race_rows, tr.isolation, tr.holdout_items = cfg, None, None, []
    tr.model_dir, tr.status = None, SimpleNamespace(update=lambda **kw: None)
    tr.arch = SimpleNamespace(name="krea2", get_text_encoder=encoder, latent_tag="")
    monkeypatch.setattr(T.Trainer, "_samples_on", lambda self: False)
    monkeypatch.setattr(T.Trainer, "side_devices", lambda self: [])
    monkeypatch.setattr(T.Trainer, "_setup_reference_images", lambda self, c: [])
    with pytest.raises(Asked):
        tr.prepare_cache(items)


def _isolated(tmp_path, monkeypatch, **over):
    root = tmp_path / "gwelt"
    root.mkdir()
    for i in range(2):
        Image.new("RGB", (96, 128), (10 * i, 90, 140)).save(root / f"{i}.png")
        (root / f"{i}.txt").write_text(f"a man at a cafe {i}", encoding="utf-8")
    cfg = TrainConfig(**{"datasets": [{"path": str(root)}], "trigger_word": "gwelt", "isolation": True,
                         "isolation_pairs": 2, "resolutions": [0.25], "caption_dropout": 1.0, "model_arch": "krea2",
                         "cache_dir": str(tmp_path / "cache"), **over})
    people = []
    for n in range(2):
        p = tmp_path / f"stranger_{n}.png"
        Image.new("RGB", (64, 64), (0, 100 * n, 0)).save(p)
        people.append((p, {"file": p.name, "description": "a man", "mask": None}))
    monkeypatch.setattr(ISO, "strangers", lambda models_dir: people)
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg, tr.face_analysis, tr.isolation = cfg, {}, None
    return tr, cfg, tr._isolation_prepare(cfg, D.scan_dataset(cfg))


def _with_latents(items, tmp_path):
    lat = tmp_path / "lat.safetensors"
    save_file({"latent": torch.zeros(128, 4, 4)}, str(lat))
    for it in items:
        it.latent_path, it.latent_flip_path = lat, None
    return items


@pytest.mark.parametrize("trigger_on", ["run", "dataset"])
def test_isolation_drops_to_the_joined_word_and_never_a_side_by_side_picture(tmp_path, monkeypatch, trigger_on):
    over = {} if trigger_on == "run" else {"trigger_word": "", "datasets": [{"path": str(tmp_path / "gwelt"),
                                                                             "trigger": "gwelt"}]}
    _, cfg, items = _isolated(tmp_path, monkeypatch, **over)
    said = _train_on(_with_latents(items, tmp_path), cfg)
    pairs = [t for t, it in zip(said, items) if it.category == "pair"]
    assert [t for t, it in zip(said, items) if it.category == "image"] == ["gweltman"] * 2
    # the word alone on a picture that is half a stranger would teach the word the stranger: it keeps its caption
    assert len(pairs) == 2 and all("gweltman on the" in t for t in pairs)


def test_isolation_without_the_kept_trigger_drops_to_the_empty_prompt(tmp_path, monkeypatch):
    _, cfg, items = _isolated(tmp_path, monkeypatch, caption_dropout_keep_trigger=False)
    assert set(_train_on(_with_latents(items, tmp_path), cfg)) == {""}


def test_a_self_training_pictures_dropped_caption_keeps_the_word_of_its_prompt(tmp_path):
    """A self-training picture belongs to no dataset: its prompt says whom it shows."""
    cfg = TrainConfig(datasets=[{"path": str(tmp_path / "anna"), "trigger": "gwelt"},
                                {"path": str(tmp_path / "bob"), "trigger": "mira"}], cache_dir=str(tmp_path / "cache"),
                      model_arch="krea2")
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg, tr.isolation = cfg, None
    for word in ("gwelt", "mira", "gweltman"):
        path = D.dropout_text_path(cfg, word)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert [tr._selftrain_trigger(f"photo of {who} in a park") for who in ("mira", "gwelt", "the person")] == [
        "mira", "gwelt", None]
    tr.isolation = [ISO.Subject("anna", "gwelt", "a man", "gweltman", "person")]
    assert tr._selftrain_trigger("photo of gweltman in a park") == "gweltman"
    D.dropout_text_path(cfg, "gweltman").unlink()  # (never read a text that was not cached)
    assert tr._selftrain_trigger("photo of gweltman in a park") is None


# ---------------------------------------------------------------- the prompts the app wrote follow the word


def _draft():
    import webui
    from rulztrainer.app import draft

    return draft.Draft(webui.headless_form, None, log=lambda _line: None, gpus=lambda: ["cuda:0"])


def _patch(d, reset=(), **values):
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": values, "reset": list(reset)})
    assert status == 200 and not out["skipped"], out
    return out


def _row(name: str, trigger: str = "") -> list[dict]:
    return [{"path": f"data/{name}", "resolutions": [], "repeats": 1, **({"trigger": trigger} if trigger else {})}]


def _set_up(d, goal="character", focus=None):
    status, out = d.guide_setup_checked(d.id, d.rev, goal, focus)
    assert status == 200, out
    return out


def _names(d, word: str, *others: str) -> None:
    """Every prompt the next run starts with names `word`, and none of them one of the others."""
    _status, cfg = d.config_checked(d.id, d.rev)
    said = [cfg.probe_face_prompt, cfg.probe_body_prompt, *cfg.sample_prompts]
    assert len(said) == 5 and all(word in p for p in said), said
    assert not any(o in p for p in said for o in others), said


def test_the_set_up_first_and_the_dataset_after_it():
    """The Wizard's own order: the start page sets up, the photos page picks the dataset."""
    d = _draft()
    _set_up(d)
    _names(d, "the character")
    _patch(d, datasets=_row("anna"))
    _patch(d, datasets=_row("anna", "anna1"))
    _names(d, "anna1", "the character")


def test_a_dataset_replaced_by_the_next_persons():
    d = _draft()
    _patch(d, datasets=_row("anna", "anna1"))
    _set_up(d)
    _names(d, "anna1")
    _patch(d, datasets=_row("bob", "bob7"))
    _names(d, "bob7", "anna1")
    _patch(d, datasets=_row("bob", "bob8"))
    _names(d, "bob8", "bob7", "anna1")
    _patch(d, datasets=[])  # (the page unticks one and then ticks the next)
    _names(d, "the character", "bob8")
    _patch(d, datasets=_row("carol", "carol3"))
    _names(d, "carol3", "bob8")
    _patch(d, trigger_word="mira")  # the run's own word comes first
    _names(d, "mira", "carol3")
    app = d.app_values(["probe_face_prompt", "probe_body_prompt", "sample_prompts"])
    assert app == {k: d.form.w[k].value for k in app}


def test_the_identity_preset_switched_on_by_hand_follows_too():
    """Without the Guide's set-up: the preset wrote its probe prompts for the last person."""
    d = _draft()
    _patch(d, datasets=_row("anna", "anna1"))
    _patch(d, preset_toggle=True)
    _patch(d, datasets=_row("bob", "bob7"))
    assert "bob7" in d.form.w["probe_face_prompt"].value and "bob7" in d.form.w["probe_body_prompt"].value


def test_a_prompt_somebody_wrote_or_edited_stays():
    mine = {"probe_face_prompt": "close-up portrait photo of anna1 in a red coat",  # (starts as the preset's does)
            "sample_prompts": "photo of anna1 smiling in a sunny park, natural light"}  # (one of the three lines)
    d = _draft()
    _patch(d, datasets=_row("anna", "anna1"))
    _set_up(d)
    _patch(d, **mine)
    _patch(d, datasets=_row("bob", "bob7"))
    assert {k: d.form.w[k].value for k in mine} == mine
    assert "bob7" in d.form.w["probe_body_prompt"].value


def test_a_prompt_sent_with_the_new_word_is_the_senders():
    """One PATCH with both (the page sends what was typed together): the text in it is not the app's."""
    d = _draft()
    _patch(d, datasets=_row("anna", "anna1"))
    _set_up(d)
    text = d.form.w["sample_prompts"].value
    _patch(d, trigger_word="bob7", sample_prompts=text)
    assert d.form.w["sample_prompts"].value == text and "bob7" in d.form.w["probe_face_prompt"].value


def test_a_draft_from_before_whose_prompts_name_the_last_person():
    """5.27.0 left anna1 in them when the dataset became bob's. They are the app's, so the next change puts them right."""
    d = _draft()
    _patch(d, datasets=_row("anna", "anna1"))
    _set_up(d)
    stale = {k: d.form.w[k].value for k in ("probe_face_prompt", "probe_body_prompt", "sample_prompts")}
    _patch(d, datasets=_row("bob", "bob7"))
    for key, text in stale.items():
        d.form.w[key].value = text
    _patch(d, trigger_word="bob8")
    _names(d, "bob8", "anna1", "bob7")


@pytest.mark.parametrize("goal, first", [("style", "a lighthouse on a rocky coast at sunset, bob7 style"),
                                         ("object", "photo of bob7 on a wooden table, soft daylight")])
def test_a_styles_and_an_objects_suggested_prompts_follow(goal, first):
    d = _draft()
    _set_up(d, goal)
    _patch(d, datasets=_row("anna", "anna1"))
    _patch(d, datasets=_row("bob", "bob7"))
    assert d.form.w["sample_prompts"].value.splitlines()[0] == first
    assert d.form.w["probe_face_prompt"].value == ""  # (nothing to score: none is written)


def test_what_a_focus_put_aside_is_not_the_last_persons_either():
    """Face only keeps the body probe's prompt and references for when the focus needs them again."""
    d = _draft()
    _patch(d, datasets=_row("anna", "anna1"))
    _set_up(d, focus="face_only")
    _patch(d, datasets=_row("bob", "bob7"))
    status, out = d.guide_focus_checked(d.id, d.rev, "face_focus")
    assert status == 200, out
    _names(d, "bob7", "anna1")
    assert (d.form.w["face_refs"].value, d.form.w["body_refs"].value) == ("data/bob", "data/bob")


class _Page:
    """The classic Wizard's own handler over plain controls (its page is played in tests/golden/wizard_guide.py)."""

    def __init__(self):
        import webui

        self.form = webui.headless_form()
        self.wizard = webui.Wizard.__new__(webui.Wizard)
        webui.Guide.__init__(self.wizard, self.form.w, self.form)
        self.wizard.named = ""
        self.wizard.set_up = True

    def set(self, key: str, value) -> None:
        self.form.w[key].value = value
        self.wizard.trigger_changed()


def test_the_classic_wizard_leaves_an_edited_prompt_alone():
    """It knows no owner of a value: only a text that is word for word the app's follows."""
    page = _Page()
    w = page.form.w
    w["probe_face_prompt"].value = "close-up portrait photo of the character, neutral background, soft light"
    w["probe_body_prompt"].value = mine = "full body photo of anna1 standing straight in a red coat"
    page.set("datasets", _row("anna", "anna1"))
    assert w["probe_face_prompt"].value == "close-up portrait photo of anna1, neutral background, soft light"
    page.set("datasets", _row("bob", "bob7"))
    assert w["probe_face_prompt"].value == "close-up portrait photo of bob7, neutral background, soft light"
    assert w["probe_body_prompt"].value == mine


def test_a_load_and_a_page_put_back_keep_their_prompts():
    page = _Page()
    w, text = page.form.w, "close-up portrait photo of the character, neutral background, soft light"
    with page.form.load_scope():
        w["probe_face_prompt"].value = text
        page.set("trigger_word", "anna1")
    assert w["probe_face_prompt"].value == text and page.wizard.named == "anna1"
    page.wizard.named = None  # (restore_page: a saved page is being put back)
    page.set("trigger_word", "bob7")
    assert w["probe_face_prompt"].value == text
