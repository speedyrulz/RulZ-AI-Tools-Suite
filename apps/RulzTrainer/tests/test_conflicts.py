"""Settings that do not go together (rulztrainer/app/conflicts.py, GET /api/v1/train/conflicts; docs/new-ui-contract.md,
"Settings that do not go together"): which controls and choices the draft cannot take now, and because of which other
setting, worked out from the trainer's own first checks on scratch forms. tmp_path only, CPU only: no run, no model, no
GPU is touched.

The property under the examples: for every blocked item, the check it names really refuses it (picked on the draft, the
first issue is that text) and, once the named setting is changed on the page (a PATCH the draft accepts), picking it is
accepted and the text is gone."""
import json
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer import latechecks  # noqa: E402
from rulztrainer.app import conflicts  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_app_train_routes import Train  # noqa: E402

LINK = "https://civitai.com/models/1?modelVersionId=2"
PRODIGY = "Not with Optimizer prodigyplus. Pick another optimizer first."
FINETUNE = "Not with Fine-tune the whole model, then extract a LoRA. Turn that off first."


@pytest.fixture
def train(tmp_path, monkeypatch):
    """The new UI on a draft with one dataset folder (so the trainer's own check passes the dataset)."""
    monkeypatch.chdir(tmp_path)
    t = Train(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(b"x")
    # (a trigger word too: LoRA Isolation is refused before the start without one, which would hide the pairs below)
    t.change({"datasets": [{"path": str(data)}], "trigger_word": "ohwx"})
    return t


def ask_once(train, expect: int = 200) -> dict:
    d = train.ui.draft()
    r = train.client.get(f"/api/v1/train/conflicts?id={d.id}&rev={d.rev}")
    assert r.status_code == expect, r.text
    return r.json()


def ask(train, expect: int = 200) -> dict:
    """The settled answer: asked again while it is "pending" (a model build the checks need is still running), as the
    page does."""
    deadline = time.monotonic() + 120
    while True:
        found = ask_once(train, expect)
        if not found.get("pending") or time.monotonic() > deadline:
            return found
        time.sleep(0.05)


def options(found: dict, key: str) -> dict:
    """{value: the item} of a select's blocked choices."""
    return {x["value"]: x for x in found["option_conflicts"].get(key, [])}


# ---------------------------------------------------------------- the pairs the trainer's checks make


def test_prodigyplus_blocks_what_it_cannot_run_with(train):
    train.change({"optimizer": "prodigyplus"})
    found = ask(train)
    for key in ("per_image_lr", "likeness_lr_control", "race"):
        item = found["conflicts"][key]
        assert (item["kind"], item["by"], item["by_label"], item["text"]) == ("not_with", "optimizer", "Optimizer", PRODIGY)
        assert item["why"].startswith("optimizer prodigyplus")
    split = options(found, "multi_gpu")["model_split"]
    assert (split["kind"], split["by"], split["text"]) == ("not_with", "optimizer", PRODIGY)
    assert "model_split" in split["why"]
    assert "optimizer" not in found["option_conflicts"]  # (the optimizer itself: nothing blocks leaving it)
    assert set(found) == {"id", "rev", "conflicts", "option_conflicts"}


def test_finetune_blocks_what_it_cannot_run_with(train):
    train.change({"finetune": True})
    found = ask(train)
    for key in ("dora", "isolation", "race"):
        assert found["conflicts"][key]["by"] == "finetune" and found["conflicts"][key]["text"] == FINETUNE, key
    assert options(found, "multi_gpu")["data_parallel"]["by"] == "finetune"
    assert options(found, "network_type")["delora"]["text"] == FINETUNE
    assert "finetune" not in found["conflicts"]  # (on: never blocked)


def test_finetune_blocks_prodigyplus_and_prodigyplus_does_not_block_finetune(train):
    train.change({"finetune": True})
    assert options(ask(train), "optimizer")["prodigyplus"]["by"] == "finetune"
    train.change({"finetune": False})
    train.change({"optimizer": "prodigyplus"})
    found = ask(train)  # (the other way round: the form's own rule moves the optimizer when Fine-tune is turned on)
    assert "finetune" not in found["conflicts"]


def test_isolation_blocks_finetune_and_a_race_with_no_rows_is_not_asked_about(train):
    train.change({"isolation": True})
    item = ask(train)["conflicts"]["finetune"]
    assert (item["by"], item["kind"]) == ("isolation", "not_with") and item["text"].startswith("Not with ")
    train.change({"isolation": False})
    train.change({"race": True})  # (its own refusal, "needs at least 2 configurations", hides what comes after it)
    found = ask(train)
    assert "race" not in found["conflicts"] and "optimizer" not in found["option_conflicts"]


def test_clips_block_isolation_and_a_switch_that_is_greyed_out_is_not_listed_twice(train):
    train.change({"model_preset": "MiniMax-H3-Ref2VA"})
    train.change({"train_frames": 17})
    found = ask(train)
    item = found["conflicts"]["isolation"]
    assert (item["kind"], item["by"]) == ("not_with", "train_frames")
    assert item["text"] == "Not with Frames per training clip 17. Set that back to 1 first."
    # (sweep_split needs sweep_async, and the page greys it out: it is not a conflict as well)
    body = train.get()
    assert body["fields"]["sweep_split"]["enabled"] is False
    assert "sweep_split" not in found["conflicts"]


def test_background_kept_needs_region_weights_until_it_is_on(train):
    found = ask(train)
    for value in ("half", "quarter"):
        item = options(found, "background_kept")[value]
        assert (item["kind"], item["by"], item["by_label"]) == ("needs", "region_weights", "Region-weighted loss")
        assert item["text"] == "Needs Region-weighted loss. Turn that on first."
    train.change({"region_weights": True})
    assert "background_kept" not in ask(train)["option_conflicts"]


# ---------------------------------------------------------------- what is not blocked


def test_nothing_is_blocked_that_only_wants_a_path_a_word_or_rows_filled_in(train):
    found = ask(train)
    assert "optimizer" not in found["option_conflicts"]  # (prodigyplus on a default draft: its rules set what it needs)
    for key in ("race", "selftrain", "attn_localize", "resolution_step_up", "region_steer", "isolation", "finetune"):
        assert key not in found["conflicts"], key
    assert "prodigyplus" not in options(found, "optimizer") and "hull" not in options(found, "optimizer")


def test_hull_and_prodigyplus_are_picked_as_the_page_picks_them(train):
    """The raw config of prodigyplus says "needs learning_rate 1.0": the form's rule sets it first, so it is open."""
    train.change({"optimizer": "prodigyplus"})
    body = train.get()
    assert body["issues"] == []
    assert body["values"]["learning_rate"] == 1.0


def test_what_is_on_or_chosen_now_is_never_blocked(train):
    """Two settings that cannot go together, both on (a loaded config can hold them): neither is blocked, so a person can
    undo either."""
    train.change({"finetune": True})
    train.change({"dora": True})
    found = ask(train)
    assert "finetune" not in found["conflicts"] and "dora" not in found["conflicts"]
    train.change({"finetune": False, "dora": False})
    train.change({"optimizer": "prodigyplus", "race": True})
    found = ask(train)
    assert "race" not in found["conflicts"] and "prodigyplus" not in options(found, "optimizer")


def test_a_draft_with_an_error_of_its_own_still_finds_them(train):
    # no dataset: the check that stops there comes in the middle of the others, so a fresh draft would hide them all
    train.change({"datasets": []})
    assert train.get()["issues"][0]["message"].startswith("No dataset")
    assert ask(train)["option_conflicts"]["background_kept"]
    train.change({"finetune": True})
    assert ask(train)["conflicts"]["dora"]["by"] == "finetune"
    # an error that comes before them (a Sample downscale the trainer refuses): taken away for the tries
    train.change({"sample_downscale": 7})
    assert train.get()["issues"][0]["message"].startswith("sample_downscale must be")
    assert ask(train)["conflicts"]["isolation"]["by"] == "finetune"
    # and one that is only the draft's own to fix: Self-training with no references
    train.change({"sample_downscale": 1, "datasets": [{"path": str(train.tmp / "data")}], "selftrain": True})
    assert "selftrain" in train.get()["issues"][0]["message"]
    assert ask(train)["conflicts"]["dora"]["by"] == "finetune"
    assert "selftrain" not in ask(train)["conflicts"]  # (on)


def test_a_model_link_with_the_type_on_auto_does_not_block_on_what_some_family_passes():
    """webui.blocking's carve-out, as conflicts.refusal reads it: clips are refused for the family the form shows, but
    the linked file could be a video model, so they are not a refusal until it is downloaded."""
    cfg = TrainConfig(job_name="x", dataset_dir="d", train_frames=17)
    assert "not available for MOSS-Image" in conflicts.refusal(cfg)
    linked = TrainConfig(job_name="x", dataset_dir="d", train_frames=17, transformer_link=LINK, model_source="files")
    assert conflicts.guessed_family(linked) and conflicts.refusal(linked) is None
    linked.model_arch = "krea2"  # (a type picked: no guessing)
    assert not conflicts.guessed_family(linked) and "not available for Krea 2" in conflicts.refusal(linked)
    both = TrainConfig(job_name="x", dataset_dir="d", transformer_link=LINK, model_source="files",
                       optimizer="prodigyplus", race=True)
    assert "cannot be raced" in conflicts.refusal(both)  # (no family passes it: it stands)


# ---------------------------------------------------------------- asking changes nothing


def test_asking_leaves_the_draft_its_file_its_rev_and_its_undo_alone(train):
    train.change({"optimizer": "prodigyplus"})
    train.change({"finetune": True})
    d = train.ui.draft()
    r = train.client.post("/api/v1/draft/reset", content=json.dumps({"id": d.id, "rev": d.rev}).encode(),
                          headers={"x-rulz-token": train.token, "content-type": "application/json"})
    assert r.status_code == 200, r.text
    train.change({"optimizer": "prodigyplus"})
    before, file_before = train.get(), (train.tmp / ".webui_draft.json").read_bytes()
    rev, undo, state = d.rev, d._undo, d._state()
    notices = list(d._notices)
    found = ask(train)
    assert found["conflicts"]
    assert train.get() == before and d.rev == rev and d._undo is undo and d._state() == state
    assert (train.tmp / ".webui_draft.json").read_bytes() == file_before
    assert d._notices == notices


def test_the_answer_is_kept_per_rev_and_worked_out_again_after_a_change(train, monkeypatch):
    calls = []
    real = conflicts.compute
    monkeypatch.setattr(conflicts, "compute", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = ask(train)
    assert ask(train) == first and len(calls) == 1
    train.change({"optimizer": "prodigyplus"})
    assert "race" in ask(train)["conflicts"] and len(calls) == 2


def test_a_stale_or_malformed_ask_is_refused_as_its_neighbours_are(train):
    d = train.ui.draft()
    r = train.client.get(f"/api/v1/train/conflicts?id={d.id}&rev={d.rev + 1}")
    assert r.status_code == 409 and r.json()["error"] == "rev" and r.json()["draft"]["rev"] == d.rev
    r = train.client.get(f"/api/v1/train/conflicts?id={'0' * 16}&rev={d.rev}")
    assert r.status_code == 409 and r.json()["error"] == "rev"
    for query in ("", f"?id={d.id}", f"?rev={d.rev}", f"?id={d.id}&rev=x", f"?id={d.id}&rev=-1",
                  f"?id={d.id}&rev=%C2%B2"):
        r = train.client.get("/api/v1/train/conflicts" + query)
        assert r.status_code == 400 and r.json()["error"] == "bad_request", query


def test_anything_that_goes_wrong_inside_leaves_the_item_open(train, monkeypatch):
    train.change({"optimizer": "prodigyplus"})
    real = conflicts.Scratch.attempt

    def attempt(self, changes, gate=None):
        if ("race", True) in changes:
            raise RuntimeError("a rule broke")
        return real(self, changes, gate)

    monkeypatch.setattr(conflicts.Scratch, "attempt", attempt)
    found = ask(train)
    assert "race" not in found["conflicts"] and "per_image_lr" in found["conflicts"]
    d = train.ui.draft()
    d._conflict_kept = None
    monkeypatch.setattr(conflicts.Scratch, "build", lambda self: (_ for _ in ()).throw(RuntimeError("no form")))
    found = ask(train)
    assert found["conflicts"] == {} and found["option_conflicts"] == {}


def test_the_dataset_check_is_the_only_one_left_out_of_the_tries():
    cfg = TrainConfig(job_name="x", dataset_dir="")
    assert conflicts.refusal(cfg) is None  # ("No dataset" is validate_datasets')
    with pytest.raises(ValueError, match="No dataset"):
        cfg.validate()
    assert conflicts.refusal(TrainConfig(job_name="x", dataset_dir="", sample_downscale=7)).startswith("sample_downscale")


def test_words_and_shapes():
    assert conflicts.lowered("Optimizer") == "optimizer" and conflicts.lowered("LoRA rank") == "LoRA rank"
    assert conflicts.shape("lora_rank 3 and 0.5e-4") == conflicts.shape("lora_rank 4 and 2e-5")
    assert conflicts.shape("a 1 b") != conflicts.shape("a b")


# ---------------------------------------------------------------- an answer that is not settled yet


def fresh_builds(monkeypatch):
    """No model layout built yet (the tests before this one may have built them), and the worker free."""
    monkeypatch.setattr(latechecks, "_jobs", OrderedDict())
    monkeypatch.setattr(latechecks, "_models", OrderedDict())
    monkeypatch.setattr(latechecks, "_failed_at", {})


def test_an_answer_worked_out_while_a_build_is_pending_is_empty_pending_and_not_kept(train, monkeypatch):
    """The checks skip a rule whose model build is not ready, so what they refuse can change once it is: the answer
    then is empty with "pending": true, is not kept (the same rev is worked out again), and the settled one is the
    same whatever the builds were doing before (a draft with lora_blocks set used to give a different answer at each
    ask until the builds were done)."""
    train.change({"optimizer": "prodigyplus", "model_preset": "Krea-2-Raw"})
    train.change({"lora_blocks": "0-5"})
    fresh_builds(monkeypatch)
    monkeypatch.setattr(conflicts, "WAIT", 0.05)
    gate = threading.Event()
    real_model = latechecks._model
    monkeypatch.setattr(latechecks, "_model", lambda family: gate.wait(30) and real_model(family))
    tries = []  # (the trainer's late checks, one call each: the base draft's and every try's)
    real_check = latechecks.check
    monkeypatch.setattr(latechecks, "check", lambda *a, **k: tries.append(1) or real_check(*a, **k))
    d = train.ui.draft()
    try:
        first = ask_once(train)
        assert first["pending"] is True and first["conflicts"] == {} and first["option_conflicts"] == {}
        assert (first["id"], first["rev"]) == (d.id, d.rev)
        assert d._conflict_kept is None
        stopped_at = len(tries)
        second = ask_once(train)  # (not kept: worked out again, and given the same)
        assert second["pending"] is True and len(tries) > stopped_at and d._conflict_kept is None
    finally:
        gate.set()
    settled = ask(train)
    assert "pending" not in settled and settled["conflicts"]["race"]["by"] == "optimizer"
    assert len(tries) > 20 * stopped_at  # (the settled one went on past the first skipped rule)
    assert d._conflict_kept is not None and d._conflict_kept[0] == (d.id, d.rev)
    count = len(tries)
    assert ask_once(train) == settled and len(tries) == count  # (kept now)


def test_a_build_that_is_ready_within_the_wait_does_not_make_the_answer_pending(train, monkeypatch):
    """The first ask of a draft with new lora_blocks needs a model layout: a few milliseconds to build once the model is
    in the process, so it is waited for (conflicts.WAIT) and the answer is settled at once, not one ask later."""
    train.change({"optimizer": "prodigyplus", "model_preset": "Krea-2-Raw"})
    ask(train)  # (the family's model is built and the torch imported: only a new layout is left)
    train.change({"lora_blocks": "0-7"})
    monkeypatch.setattr(latechecks, "_jobs", OrderedDict())  # (no layout kept: it is built again by this ask)
    real = latechecks._selected
    built = []
    monkeypatch.setattr(latechecks, "_selected", lambda *a, **k: built.append(1) or real(*a, **k))
    monkeypatch.setattr(conflicts, "WAIT", 30.0)
    found = ask_once(train)
    assert "pending" not in found and found["conflicts"]["race"]["by"] == "optimizer" and built


def test_the_scratch_form_remembers_the_family_but_follows_the_model_fields(train):
    """Scratch tries ask the engine for the family tens of thousands of times with lora_blocks set (every block box that
    changes): the answer is kept per (preset, path, loaded model type), and is the engine's own whatever they are."""
    form = train.ui.draft()._make_form(lambda *a, **k: None)
    rules = form.rules
    real = rules.effective_family
    conflicts._remember_family(rules)
    assert rules.effective_family is not real
    for preset in ("Krea-2-Raw", "SDXL-Base-1.0", "Krea-2-Raw", "Wan 2.2 T2V-A14B", "SDXL-Base-1.0"):
        form.w["model_preset"].value = preset
        assert rules.effective_family() == real() == rules.effective_family()
    form.w["model_preset"].value = "Krea-2-Raw"
    assert rules.effective_family() == "krea2"
    rules.explicit_arch = ("zimage", form.w["model_preset"].value, form.w["model_path"].value)  # (a loaded model type)
    assert rules.effective_family() == real() == "zimage"
    rules.explicit_arch = None
    assert rules.effective_family() == real() == "krea2"


def test_every_settled_answer_is_the_same_whatever_the_builds_were_doing(train, monkeypatch):
    train.change({"lora_blocks": "99"})  # (a block the model does not have: the layout checks need the build)
    answers = []
    for _ in range(3):
        fresh_builds(monkeypatch)
        train.ui.draft()._conflict_kept = None
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            found = ask_once(train)
            if not found.get("pending"):
                answers.append(found)
                break
            assert found["conflicts"] == {} and found["option_conflicts"] == {}
            time.sleep(0.02)
    assert len(answers) == 3 and answers[0] == answers[1] == answers[2]


def test_a_compute_for_an_older_rev_stops_when_the_draft_has_moved_on(train, monkeypatch):
    """GET for rev N+1 waits for the lock while rev N is worked out: N stops between its tries, so the lock is free
    at once and nothing of it is kept."""
    ask(train)  # (the builds done: nothing pending from here)
    d = train.ui.draft()
    d._conflict_kept = None
    started, calls = threading.Event(), []
    real = conflicts.Scratch.evaluate

    def slow(self, *a, **k):
        calls.append(1)
        if len(calls) == 3:
            started.set()
        time.sleep(0.05)
        return real(self, *a, **k)

    monkeypatch.setattr(conflicts.Scratch, "evaluate", slow)
    old = (d.id, d.rev)
    got = {}
    worker = threading.Thread(target=lambda: got.setdefault("answer", d.conflicts_for(*old)))
    worker.start()
    assert started.wait(30)
    train.change({"finetune": True})  # (the page moved on: it asks for the new rev next)
    before = len(calls)
    begin = time.monotonic()
    worker.join(30)
    assert not worker.is_alive() and time.monotonic() - begin < 2
    assert len(calls) - before <= 3  # (the try in flight at most; a whole answer takes well over a hundred)
    assert got["answer"]["pending"] is True and d._conflict_kept is None
    monkeypatch.setattr(conflicts.Scratch, "evaluate", real)
    assert ask(train)["conflicts"]["dora"]["by"] == "finetune"


def test_a_stale_pending_ask_is_the_409_and_not_a_pending_answer(train, monkeypatch):
    ask(train)
    d = train.ui.draft()
    old = (d.id, d.rev)
    train.change({"finetune": True})
    r = train.client.get(f"/api/v1/train/conflicts?id={old[0]}&rev={old[1]}")
    assert r.status_code == 409 and r.json()["error"] == "rev"


# ---------------------------------------------------------------- the property: the named setting is the way out

DRAFTS = {
    "krea 2": {"model_preset": "Krea-2-Raw"},
    "prodigyplus": {"optimizer": "prodigyplus"},
    "fine-tune": {"finetune": True},
    "isolation": {"isolation": True},
    "race": {"race": True},
    "keel character": {"model_preset": "Krea-2-Raw", "optimizer": "keel5", "preset_toggle": True},
    "sdxl": {"model_preset": "SDXL-Base-1.0"},
    "wan 2.2 a14b": {"model_preset": "Wan 2.2 T2V-A14B"},
    "h3 clips": {"model_preset": "MiniMax-H3-Ref2VA", "train_frames": 17},
    "fine-tune with an error": {"finetune": True, "sample_downscale": 7},
}


def items(found: dict):
    """(key, value, item) of every blocked switch and choice."""
    for key, item in found["conflicts"].items():
        yield key, True, item
    for key, rows in found["option_conflicts"].items():
        for item in rows:
            yield key, item["value"], item


@pytest.mark.parametrize("name", sorted(DRAFTS))
def test_the_named_setting_is_a_way_out_of_every_block(train, name):
    d = train.ui.draft()
    train.change({k: v for k, v in DRAFTS[name].items() if k in ("model_preset",)})
    rest = {k: v for k, v in DRAFTS[name].items() if k != "model_preset"}
    for key, value in rest.items():  # (one key at a time: the page sends one change at a time too)
        train.change({key: value})
    found = ask(train)
    if "sample_downscale" in rest:  # (the draft's own error comes first in the issues: put it right to read the others)
        train.change({"sample_downscale": 1})
    saved = d._state()
    defaults = d._make_form(lambda *a, **k: None).snapshot()
    switches = {k for k, c in {**d.form.w, **d.form.extras}.items() if getattr(c, "kind", None) in ("switch", "checkbox")}
    blocked = list(items(found))
    if name not in ("sdxl", "h3"):  # (these two have nothing the checks refuse)
        assert blocked, name
    seen = set()
    for key, value, item in blocked:
        assert item["kind"] in ("not_with", "needs") and item["by"] != key and item["by_label"] and item["text"], item
        assert item["why"], item
        # the refusal is real: picked on the draft as the page picks it, the trainer's first check says that text
        d.replace(state=saved)
        r = train.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": {key: value}},
                               headers={"x-rulz-token": train.token})
        assert r.status_code == 200 and r.json()["skipped"] == [], (key, value, r.text)
        issues = [i["message"] for i in r.json()["issues"]]
        assert issues and issues[0] == item["why"], (key, value, issues, item["why"])
        # and the named setting is the way out: changed on the page, the pick goes through and the text is gone
        d.replace(state=saved)
        to = True if item["kind"] == "needs" else (False if item["by"] in switches else defaults[item["by"]])
        r = train.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": {item["by"]: to}},
                               headers={"x-rulz-token": train.token})
        assert r.status_code == 200 and r.json()["skipped"] == [], ("cause", item["by"], to, key, r.text)
        r = train.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": {key: value}},
                               headers={"x-rulz-token": train.token})
        assert r.status_code == 200 and r.json()["skipped"] == [], (key, value, item["by"], r.text)
        assert item["why"] not in [i["message"] for i in r.json()["issues"]], (key, value, item["by"])
        seen.add((key, str(value)))
    assert len(seen) == len(blocked)
    d.replace(state=saved)
    # nothing that is on or chosen now is on the list
    for key, value, _item in blocked:
        assert not (key in switches and d.form.w.get(key, d.form.extras.get(key)).value), key
        if key not in switches:
            assert d.control(key).value != value, key
