"""Release 3a stage 2: the Guide over the settings draft (rulztrainer/app/draft.py, DraftGuide), replayed against the
classic Wizard's golden (tests/golden/wizard_guide.json, recorded on the real classic page by
tests/golden/wizard_guide.py).

Every scenario of the golden is played through the draft's own requests (PATCH for what a person types, the Guide's
set-up, focus, Use and extras requests, a scan landed and the GPU rows read again for "the scan arrived" and "GPU rows
now"), and after every step the draft's values are compared with the golden's for every key the golden records. The
draft's write policy ("follow unless I set it", plan A2 to A4) differs from the classic page's on purpose where an owner
set a key the Guide later writes by itself: those steps have their own expected values (EXPECTED, each explained);
every other step must match the golden exactly. No GPU, no network: the GPU rows and the scan are the golden's
fixtures."""
import ast
import copy
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GOLDEN = ROOT / "tests" / "golden" / "wizard_guide.json"
RECORDER = ROOT / "tests" / "golden" / "wizard_guide.py"
GONE = "<gone>"
# the fresh page's values the draft serves differently by construction (the classic page holds the machine's devices)
NOT_COMPARED = {"device"}


def gpu(index: int, gb: int) -> dict:
    return {"index": index, "name": f"Test GPU {gb} GB", "util": 0, "used": 512.0, "total": float(gb * 1024)}


GPUS = {"one_24": [gpu(0, 24)], "two_16": [gpu(0, 16), gpu(1, 16)], "one_8": [gpu(0, 8)], "none": []}
DEVICES = {"one_24": ["cuda:0"], "two_16": ["cuda:0", "cuda:1"], "one_8": ["cuda:0"], "none": []}
SCANS = {"none": (0, None, 0, 0), "small": (40, 1.0, 0, 40), "big": (400, 4.0, 12, 380)}
# the recorder's typed values (its own literals, so the replay types what the page typed)
HAND_EDITS = {"job_name": "my_run", "trigger_word": "zxq woman", "lora_rank": 64, "steps": 3000, "weight_decay": 0.05,
              "sample_every": 123, "batch_size": 2, "gradient_accumulation": 2, "caption_dropout": 0.1,
              "network_type": "lokr", "probe_every": 50}
PHOTOS_EDITS = {"flip_augment": True, "enable_buckets": False, "crop_augment": "face", "resolutions": [0.5],
                "face_refs": "", "body_refs": ""}
PHOTOS_BAR = ["resolutions", "enable_buckets", "flip_augment", "crop_augment", "face_refs", "body_refs", "look_warmup"]


def recorder_other() -> dict:
    """The recorder's OTHER (the set-up's keys typed over first), read from its source."""
    tree = ast.parse(RECORDER.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "OTHER" for t in node.targets):
            return ast.literal_eval(node.value)
    raise LookupError("OTHER not found in the recorder")


def summary(paths, fixture: str):
    """The recorder's scan fixture (datasets_summary's shape)."""
    paths = [str(p) for p in paths or [] if str(p).strip()]
    if not paths:
        return None
    n, mp, outliers, captioned = SCANS[fixture]
    counts = {p: n // len(paths) + (n % len(paths) if i == 0 else 0) for i, p in enumerate(paths)}
    return {"folder": "|".join(paths), "images": n, "counts": counts, "outliers": outliers,
            "scanned": fixture != "none", "captioned": captioned, "median_mp": mp, "sample": [], "missing": []}


def plain(value):
    return json.loads(json.dumps(value, default=str))


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def webui():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import webui as w

    return w


class Replay:
    """One scenario of the golden played on a draft."""

    def __init__(self, webui, gpus: str):
        from rulztrainer.app import draft

        self.webui, self.draft_mod = webui, draft
        self.fixture = gpus
        self.d = draft.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda _l: None,
                             gpus=lambda: list(DEVICES[gpus]), gpu_stats=lambda: copy.deepcopy(GPUS[self.fixture]))
        self.goal = "character"  # the goal picked before the set-up (the Start page's choice)
        self.held_undo = False

    @property
    def body(self) -> dict:
        return self.d.get()

    def ok(self, out) -> dict:
        status, body = out
        assert status == 200, (status, body)
        return body

    def patch(self, values: dict) -> dict:
        body = self.ok(self.d.patch({"id": self.d.id, "rev": self.d.rev, "set": values}))
        return body

    def set_up(self, goal: str | None = None, focus: str | None = None):
        return self.ok(self.d.guide_setup_checked(self.d.id, self.d.rev, goal or self.d.guide.goal
                                                  if self.d.guide.set_up else goal or self.goal, focus))

    def scan(self, fixture: str):
        paths = self.d._ticked()
        return self.ok(self.d.land_scan_checked(self.d.id, self.d.rev, paths, summary(list(paths), fixture)))

    def gpus(self, fixture: str):
        self.fixture = fixture
        return self.ok(self.d.guide_refresh_checked(self.d.id, self.d.rev))

    def use(self, keys: list[str]):
        offers = {o["key"] for o in self.body["offers"]}
        keys = [k for k in keys if k in offers]
        return self.ok(self.d.guide_use_checked(self.d.id, self.d.rev, keys))

    def kind(self, path: str, kind: str):
        rows = copy.deepcopy(self.body["values"]["datasets"])
        for r in rows:
            if r["path"] == path:
                if kind == "auto":
                    r.pop("kind", None)
                else:
                    r["kind"] = kind
        return self.patch({"datasets": rows})

    def config(self, **fields):
        from rulztrainer.config import TrainConfig

        cur = self.d.config().to_dict()
        keep = {k: v for k, v in cur.items() if k in ("model_path", "model_source", "model_arch", "datasets")}
        return TrainConfig(**{"device": self.body["values"]["device"], **keep, "job_name": "loaded", **fields})

    def step(self, label: str, scenario: str):
        g = self.d.guide
        if label.startswith("fresh page") or label.startswith("Advanced") or label.startswith("review rendered"):
            return  # (the draft has no Advanced switch; the review is the summary's)
        if label.startswith("model "):
            return self.patch({"model_preset": label[len("model "):]})
        if label.startswith("datasets picked "):
            paths = ast.literal_eval(label[len("datasets picked "):])
            return self.patch({"datasets": [{"path": p} for p in paths]})
        if label.startswith("scan arrived ("):
            return self.scan(label[len("scan arrived ("):-1])
        if label.startswith("GPU rows now "):
            return self.gpus(label[len("GPU rows now "):])
        if label == "set-up":
            return self.set_up()
        if label.startswith("Reset"):
            return self.ok(self.d.guide_setup_checked(self.d.id, self.d.rev, g.goal))
        if label.startswith("goal "):
            goal = label[len("goal "):]
            if not g.set_up:
                self.goal = goal
                return
            return self.ok(self.d.guide_setup_checked(self.d.id, self.d.rev, goal))
        if label.startswith("focus "):
            focus = label.split()[1]
            if not g.set_up:
                return self.ok(self.d.guide_setup_checked(self.d.id, self.d.rev, "character", focus))
            return self.ok(self.d.guide_focus_checked(self.d.id, self.d.rev, focus))
        if label.endswith("(typed)"):
            key, value = label[:-len(" (typed)")].split("=", 1)
            return self.patch({key: json.loads(value)})
        if label == "typed over the set-up's keys":
            other = recorder_other()
            if scenario == "writes_reset":  # (a switch the set-up already turned on is typed off instead)
                v = self.body["values"]
                other = {k: (not x if isinstance(x, bool) and plain(v[k]) == x else x) for k, x in other.items()}
            return self.patch(other)
        if label == "hand edits":
            return self.patch(HAND_EDITS)
        if label == "hand edits on the Photos page":
            return self.patch(PHOTOS_EDITS)
        if label.startswith("steps and save every typed"):
            return self.patch({"steps": 6000, "save_every": 77})
        if label == "two extras on":
            return self.patch({"dora": True, "loss_type": "band"})
        if label.startswith("Use "):
            return self.use([label[len("Use "):]])
        if label.startswith("Apply recommended"):
            return self.use(PHOTOS_BAR)
        if label.startswith("apply steps, then save every"):
            return self.use(["steps", "save_every"])
        if label == "apply save every alone":
            return self.use(["save_every"])
        if label.startswith("extras "):
            return self.ok(self.d.guide_extras_checked(self.d.id, self.d.rev, label.endswith("Yes")))
        if label.endswith(" ticked alone"):
            return self.patch({"datasets": [{"path": label[:-len(" ticked alone")]}]})
        if " trigger " in label:
            path, word = label.split(" trigger ", 1)
            rows = copy.deepcopy(self.body["values"]["datasets"])
            return self.patch({"datasets": [{**r, "trigger": word} if r["path"] == path else r for r in rows]})
        if " kind " in label:
            path, rest = label.split(" kind ", 1)
            return self.kind(path, rest.split()[0])
        if label == "a config loaded (Krea 2, its own values)":
            cfg = self.config(weight_decay=0.02, timestep_sampling="content", learning_rate=3e-4)
            return self.ok(self.d.replace_checked(self.d.id, self.d.rev, config=cfg, source="file", name="x"))
        if label == "a config without the preset loaded":
            cfg = self.config(learning_rate=3e-4)
            return self.ok(self.d.replace_checked(self.d.id, self.d.rev, config=cfg, source="file", name="x"))
        if label == "a config without the preset, face probes only, loaded":
            cfg = self.config(probe_every=50, probe_face_prompt="headshot photo of zxq woman", probe_body_prompt="",
                              face_refs=[], body_refs=[])
            return self.ok(self.d.replace_checked(self.d.id, self.d.rev, config=cfg, source="file", name="x"))
        if label == "a config without the preset opened (with an Undo)":
            cfg = self.config(learning_rate=3e-4)
            return self.ok(self.d.replace_checked(self.d.id, self.d.rev, config=cfg, source="file", name="x",
                                                  what="opened"))
        if label == "its Undo":
            return self.ok(self.d.undo_checked(self.d.id, self.d.rev))
        raise LookupError(f"no replay for the step {label!r}")


def folded(golden: dict, name: str):
    """(step label, the golden's full values after it, the Wizard's state) for each step of a scenario."""
    now = dict(golden["fresh"]["values"])
    for step in golden["scenarios"][name]:
        for k, v in step.get("values", {}).items():
            if v == GONE:
                now.pop(k, None)
            else:
                now[k] = v
        yield step["step"], dict(now), step["wizard"]


LATE_SCAN = ("steps", "resolutions", "look_warmup")


def replay(webui, golden: dict, name: str) -> dict:
    """{"<step number> <label>": {key: [golden, draft]}} for each step whose values differ from the golden's.

    Two differences are the draft's contract, not the Guide's, and are held aside until the values meet again
    (normally at the next set-up, which writes those keys on both pages):
    - a key a typed PATCH skipped as hidden or greyed out (the classic page types into a hidden box; a PATCH refuses
      it, docs/new-ui-contract.md rule 1);
    - steps, resolutions and look warm-up while a scan has landed before the set-up (plan A7: the draft takes a scan's
      values only once it is set up; the classic recorder lands one before its set-up, which the real page never does:
      its Photos page comes after the set-up)."""
    steps = golden["scenarios"][name]
    gpus = steps[0]["step"].split("(")[1].rstrip(")")
    r = Replay(webui, gpus)
    out, held = {}, set()
    for i, (label, want, _wizard) in enumerate(folded(golden, name)):
        body = r.step(label, name)
        if isinstance(body, dict):
            held |= {s["key"] for s in body.get("skipped") or [] if s.get("reason") in ("hidden", "greyed out")}
        if label.startswith("scan arrived") and not r.d.guide.set_up:
            held |= set(LATE_SCAN)
        have = plain(r.body["values"])
        diff = {k: [want[k], have.get(k)] for k in want if k not in NOT_COMPARED and plain(have.get(k)) != want[k]}
        held -= {k for k in held if k not in diff}
        diff = {k: v for k, v in diff.items() if k not in held}
        if diff:
            out[f"{i + 1} {label}"] = diff
    return out, r


SCENARIOS = sorted(json.loads(GOLDEN.read_text(encoding="utf-8"))["scenarios"])

# The steps where the draft differs from the classic page, each with the values (key: [golden, the draft's]) and why.
# Every other step of every scenario must equal the golden.
PRE_SETUP_SNAPSHOT = {"resolutions": [[0.25, 0.5, 1.0], [1.0]], "steps": [4000, 2000]}
# (the Identity preset's switch off puts back what the form held when the set-up switched it on: on the classic page
# that already held the scan's steps and resolutions, which the recorder lands before its set-up; the draft takes a
# scan's values only once set up (plan A7), so its snapshot holds the fresh values)
EXPECTED: dict[str, dict] = {
    "focus_kept_without_preset": {
        "5 preset_toggle=false (typed)": PRE_SETUP_SNAPSHOT,
        "6 focus face_only": PRE_SETUP_SNAPSHOT,
        "7 steps=1234 (typed)": {"resolutions": PRE_SETUP_SNAPSHOT["resolutions"]},
        # A2 / A7: a scan after the set-up writes only the app's values; 1234 was typed (the owner's)
        "8 scan arrived (big)": {"steps": [4000, 1234.0]},
        "9 GPU rows now two_16": {"steps": [4000, 1234.0]},
    },
    "focus_preset_off": {"6 preset_toggle=false (typed)": PRE_SETUP_SNAPSHOT},
    # A7: the draft has no Advanced switch; a scan after the set-up applies its values as the page does with Advanced
    # off (the recorder has Advanced on here: only offers)
    "late_scan_advanced": {"5 scan arrived (small)": {"steps": [2000, 4000]},
                           "6 scan arrived (big)": {"look_warmup": [False, True], "steps": [2000, 4000]}},
    # "values from a Load are the owner's": the MOSS-Image family values do not go over the loaded config's values
    "load_between": {"7 model MOSS-Image-Base": {"sample_skip_layer": [-1, 22],
                                                 "timestep_sampling": ["reference", "content"],
                                                 "weight_decay": [0.0001, 0.02]}},
    # the typed Rank was refused by the PATCH (hidden for LoKr: held aside above), so Alpha has no new Rank to follow
    "reset_after_edits": {"5 hand edits": {"lora_alpha": [64.0, 32.0]}},
    # A2: typed back to the Guide's own value, the key is still the owner's: no give-back on leaving the family
    "switch_ideogram4_same_value_typed": {"9 model Krea-2-Raw": {"optimizer": ["adamw8bit", "automagic3"]}},
    "switch_moss_same_value_typed": {"9 model Krea-2-Raw": {"weight_decay": [0.01, 0.0001]}},
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_golden_replayed_through_the_draft(webui, golden, name):
    found, _r = replay(webui, golden, name)
    assert found == EXPECTED.get(name, {}), json.dumps(found, indent=1)[:6000]


# ---------------------------------------------------------------- whose each value is (plan A2 to A5)
def owners(body: dict) -> set[str]:
    return {k for k, f in body["fields"].items() if f["yours"]}


def assert_app_values(d, body: dict) -> None:
    """A5: every key that is the app's holds the app's value (the Guide's set-up for the goal and focus on the
    owner's model, then the owner's drivers)."""
    # (not the Save as path: the engine's review fills it from the job name when a reviewed key changes, so it
    # depends on the history of changes, not on the Guide; reported, not a Guide key)
    # (nor the run_as keys of release 3b: the draft's own side value, not a setting the app has a value for)
    from rulztrainer.app.draft import RUN_AS_KEYS

    keys = [k for k, f in body["fields"].items() if not f["yours"] and k != "wizard_cfg_path" and k not in RUN_AS_KEYS]
    app = d.app_values(keys)
    wrong = {k: (body["values"][k], app[k]) for k in keys if plain(app[k]) != plain(body["values"][k])}
    assert wrong == {}


@pytest.mark.parametrize("name", ["focus_face_body", "goal_style", "switch_moss", "hardware_two_16_krea",
                                  "writes_character", "use_single"])
def test_after_a_scenario_every_key_of_the_apps_holds_the_apps_value(webui, golden, name):
    _found, r = replay(webui, golden, name)
    assert_app_values(r.d, r.body)


def test_opening_never_sets_up(webui):
    from rulztrainer.app import draft

    d = draft.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda _l: None, gpus=lambda: ["cuda:0"],
                    gpu_stats=lambda: GPUS["one_24"])
    fresh = d.get()
    again = d.get()
    assert fresh["guide"]["set_up"] is False and fresh["rev"] == again["rev"] == 0
    assert fresh["values"] == again["values"] and fresh["undo"] is None
    status, body = d.patch({"id": d.id, "rev": d.rev, "set": {"model_preset": "Ideogram-4"}})
    assert status == 200 and body["guide"]["model_auto"] is None  # (no family values without the set-up)
    assert body["offers"] and all(set(o) == {"key", "value", "text", "now", "reason", "applied", "auto", "visible"}
                                  for o in body["offers"])


def test_the_set_up_writes_whoever_set_a_key_and_makes_it_the_apps(webui):
    r = Replay(webui, "one_24")
    r.patch({"datasets": [{"path": "datasets/alice"}], "lora_rank": 8, "learning_rate": 5e-4})
    assert {"lora_rank", "learning_rate"} <= owners(r.body)
    body = r.set_up("character")
    assert body["values"]["lora_rank"] == 32 and body["values"]["learning_rate"] == 1e-4
    assert not {"lora_rank", "learning_rate", "preset_toggle"} & owners(body)
    assert body["undo"]["what"] and body["guide"]["set_up"] is True
    # one Undo: the draft before the set-up, its owner's values and the Guide's record
    status, back = r.d.undo_checked(r.d.id, r.d.rev)
    assert status == 200 and back["values"]["lora_rank"] == 8 and {"lora_rank", "learning_rate"} <= owners(back)
    assert back["guide"]["set_up"] is False


def test_a_model_switch_moves_only_the_apps_family_values(webui):
    """Follow unless I set it: MOSS-Image's family values go in over the app's values only; a key the owner set
    stays, and stays out of the record (nothing to give back)."""
    r = Replay(webui, "one_24")
    r.patch({"model_preset": "Krea-2-Raw", "datasets": [{"path": "datasets/alice"}]})
    r.set_up("character")
    r.patch({"weight_decay": 0.05})
    body = r.patch({"model_preset": "MOSS-Image-Base"})
    assert body["values"]["weight_decay"] == 0.05 and "weight_decay" in owners(body)
    assert "weight_decay" not in body["guide"]["model_auto"]["applied"]
    assert body["values"]["timestep_sampling"] == "reference" and "timestep_sampling" not in owners(body)
    body = r.patch({"model_preset": "Krea-2-Raw"})
    assert body["values"]["weight_decay"] == 0.05 and body["values"]["timestep_sampling"] != "reference"


def test_use_makes_an_auto_key_follow_and_an_offer_only_key_the_owners(webui):
    r = Replay(webui, "one_24")
    r.patch({"datasets": [{"path": "datasets/alice"}], "trigger_word": "zxq woman"})
    r.set_up("character")
    body = r.patch({"steps": 5000})
    assert "steps" in owners(body)
    offer = next(o for o in body["offers"] if o["key"] == "steps")
    assert offer["auto"] is True and offer["applied"] is False
    body = r.use(["steps"])
    assert body["values"]["steps"] == offer["value"] and "steps" not in owners(body)
    iso = next(o for o in body["offers"] if o["key"] == "isolation")
    assert iso["auto"] is False and iso["value"] is True
    body = r.use(["isolation"])
    assert body["values"]["isolation"] is True and "isolation" in owners(body)
    assert body["undo"]["what"].startswith("Use")


def test_use_of_a_key_without_a_recommendation_is_refused(webui):
    from rulztrainer.app import draft

    r = Replay(webui, "one_24")
    rev = r.d.rev
    with pytest.raises(draft.GuideRefused) as e:
        r.d.guide_use_checked(r.d.id, r.d.rev, ["job_name"])
    assert e.value.code == "no_offer" and e.value.keys == ["job_name"] and r.d.rev == rev


def test_a_focus_needs_the_set_up(webui):
    from rulztrainer.app import draft

    r = Replay(webui, "one_24")
    with pytest.raises(draft.GuideRefused) as e:
        r.d.guide_focus_checked(r.d.id, r.d.rev, "face_only")
    assert e.value.code == "not_set_up"
    r.patch({"datasets": [{"path": "datasets/alice"}]})
    r.set_up("character")
    body = r.ok(r.d.guide_focus_checked(r.d.id, r.d.rev, "face_only"))
    assert body["guide"]["focus"] == "face_only" and body["values"]["body_refs"] == ""


def test_a_stale_rev_is_409_with_the_draft(webui):
    r = Replay(webui, "one_24")
    status, out = r.d.guide_setup_checked(r.d.id, r.d.rev + 1, "character")
    assert status == 409 and out["error"] == "rev" and out["draft"]["guide"]["set_up"] is False


def test_the_guide_record_is_saved_and_read_back(webui, tmp_path):
    from rulztrainer.app import draft

    path = tmp_path / ".webui_draft.json"

    def new():
        return draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda _l: None,
                           gpus=lambda: ["cuda:0"], gpu_stats=lambda: GPUS["one_24"])

    d = new()
    d.patch({"id": d.id, "rev": d.rev, "set": {"model_preset": "Krea-2-Raw",
                                               "datasets": [{"path": "datasets/alice"}]}})
    d.guide_setup_checked(d.id, d.rev, "style")
    d.patch({"id": d.id, "rev": d.rev, "set": {"model_preset": "MOSS-Image-Base"}})
    saved = json.loads(path.read_text(encoding="utf-8"))["guide"]
    assert saved["set_up"] is True and saved["goal"] == "style"
    assert saved["model_auto"]["family"] == "moss_image" and saved["kinds"]["set"]
    before = d.get()
    again = new()
    body = again.get()
    assert body["guide"]["set_up"] is True and body["guide"]["goal"] == "style"
    assert body["guide"]["model_auto"] == before["guide"]["model_auto"] and body["values"] == before["values"]
    # the record decides a later switch as before the restart: the family values given back
    status, out = again.patch({"id": again.id, "rev": again.rev, "set": {"model_preset": "Krea-2-Raw"}})
    assert status == 200 and out["values"]["weight_decay"] != 0.0001


def test_a_file_of_an_older_version_is_not_set_up(webui, tmp_path):
    from rulztrainer.app import draft

    path = tmp_path / ".webui_draft.json"
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda _l: None, gpus=lambda: ["cuda:0"])
    d.patch({"id": d.id, "rev": d.rev, "set": {"seed": 5}})
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("guide")
    path.write_text(json.dumps(data), encoding="utf-8")
    again = draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda _l: None, gpus=lambda: ["cuda:0"])
    body = again.get()
    assert body["guide"]["set_up"] is False and body["values"]["seed"] == 5 and body["rev"] == data["rev"]


def test_from_and_to_classic_carry_the_guide_record(webui):
    """The classic Wizard's record (wizard_set_up, wizard_goal, wizard_model_auto, wizard_kinds) into the draft and
    back: its family values that still hold are the app's in the draft; to-classic writes only the family values
    that are still the app's."""
    from rulztrainer.app import configfiles

    r = Replay(webui, "one_24")
    r.patch({"datasets": [{"path": "datasets/alice"}]})
    r.set_up("character")
    state = r.d.whole_state()
    classic = configfiles.draft_to_classic(state, None)
    assert classic["wizard_set_up"] is True and classic["wizard_goal"] == "character"
    assert classic["wizard_model_auto"]["family"] == "moss_image"
    assert classic["wizard_model_auto"]["applied"]["weight_decay"] == 0.0001
    other = Replay(webui, "one_24")
    status, body = other.d.from_classic_checked(other.d.id, other.d.rev, configfiles.classic_to_draft(classic),
                                                "from classic")
    assert status == 200 and body["guide"]["set_up"] is True
    assert body["guide"]["model_auto"] == r.body["guide"]["model_auto"]
    assert not set(body["guide"]["model_auto"]["applied"]) & owners(body)
    # an owner's value over a family value: not in what to-classic writes
    r.patch({"weight_decay": 0.05})
    classic = configfiles.draft_to_classic(r.d.whole_state(), None)
    assert "weight_decay" not in classic["wizard_model_auto"]["applied"]
    # a draft never set up: the classic file's own flags and no family record (as before release 3a)
    plain_draft = Replay(webui, "one_24")
    out = configfiles.draft_to_classic(plain_draft.d.whole_state(), {"wizard_set_up": True, "wizard_goal": "style"})
    assert out["wizard_set_up"] is True and out["wizard_goal"] == "style" and "wizard_model_auto" not in out


def test_a_late_scan_writes_only_the_apps_values_and_says_so(webui):
    r = Replay(webui, "one_24")
    r.set_up("character")
    r.patch({"datasets": [{"path": "datasets/alice"}]})
    body = r.scan("big")
    assert body["values"]["steps"] == 4000 and body["values"]["look_warmup"] is True
    assert any("photo scan set" in n["message"] for n in body["notices"])
    r.patch({"steps": 1234})
    body = r.scan("small")
    assert body["values"]["steps"] == 1234  # (the owner's)
    body = r.gpus("one_8")  # new GPU rows: offers only
    assert body["values"]["steps"] == 1234 and body["guide"]["gpus"][0]["total"] == 8192.0


def test_the_first_gpu_reading_is_no_news_and_a_real_change_says_so_in_plain_words(webui):
    r = Replay(webui, "one_24")

    def says(body):
        return [n["message"] for n in body["notices"] if "GPUs changed" in n["message"]]

    first = r.gpus("one_24")  # the first reading after start: nothing changed
    assert says(first) == []
    again = r.gpus("one_24")  # the same rows again
    assert says(again) == []
    changed = r.gpus("one_8")  # a different card
    assert says(changed) == ["This PC's GPUs changed, so the recommendations changed too. Press Use on one to take it."]
    assert not any("GPU rows" in n["message"] for n in changed["notices"])


def test_a_gpu_appearing_after_a_real_empty_reading_is_news(webui):
    r = Replay(webui, "none")

    def says(body):
        return [n["message"] for n in body["notices"] if "GPUs changed" in n["message"]]

    assert says(r.gpus("none")) == []  # the first reading, with no GPU: silent
    assert says(r.gpus("one_24")) != []  # a GPU after a genuine empty reading: told


def test_the_answer_lists_each_extra_with_its_place(webui):
    r = Replay(webui, "one_24")
    body = r.body
    extras = body["guide"]["extras"]
    assert set(extras["isolation"]) == {"shown", "on", "off"} and extras["isolation"]["on"] is False
    r.patch({"dora": True})
    assert r.body["guide"]["extras"]["dora"]["on"] is True and r.body["guide"]["extras_open"] is True
    body = r.ok(r.d.guide_extras_checked(r.d.id, r.d.rev, False))
    assert body["values"]["dora"] is False and body["guide"]["extras_yes"] is False and body["undo"]


def test_the_schema_has_the_guides_catalog():
    from rulztrainer.app import guide as G
    from rulztrainer.app import schema

    cat = schema.build()["guide"]
    assert [g["id"] for g in cat["goals"]] == list(G.WIZARD_GOALS)
    assert [f["id"] for f in cat["focuses"]] == list(G.CHARACTER_FOCUS)
    assert set(cat["evidence"]) == set(G.EVIDENCE)
    iso = next(e for e in cat["extras"] if e["key"] == "isolation")
    assert iso["badge"] in cat["evidence"] and iso["what"] and "isolation_pairs" in iso["sub"]
    assert {"key", "group", "title", "badge", "badge_text", "badge_tip", "short", "what", "tested", "cost",
            "control", "options", "off", "sub"} == set(iso)


# ---------------------------------------------------------------- second review of release 3a
def test_a_patch_of_a_rows_fields_does_not_scan_again(webui):
    """The scan (Hooks.datasets_summary: lists the folders, opens up to 300 image headers) runs on a PATCH only when
    the ticked folders change, as the classic page rescans only on a tick: typing in a row's Repeats does not."""
    from rulztrainer.app import draft

    calls = []

    def scan(paths):
        calls.append(list(paths))
        return summary(list(paths), "small")

    d = draft.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda _l: None, gpus=lambda: ["cuda:0"],
                    gpu_stats=lambda: GPUS["one_24"], scan=scan)

    def patch(rows):
        status, body = d.patch({"id": d.id, "rev": d.rev, "set": {"datasets": rows}})
        assert status == 200, body
        return body

    patch([{"path": "datasets/alice"}])
    assert len(calls) == 1
    patch([{"path": "datasets/alice", "repeats": 3}])
    patch([{"path": "datasets/alice", "repeats": 4, "weight": 0.5}])
    if os.name == "nt":
        patch([{"path": "datasets\\ALICE", "repeats": 4}])  # (the same folder, spelled as Windows reads it)
    assert len(calls) == 1
    body = patch([{"path": "datasets/alice"}, {"path": "datasets/bob"}])
    assert len(calls) == 2 and sorted(calls[-1]) == ["datasets/alice", "datasets/bob"]
    assert body["guide"]["scan"]["images"] == 40
    patch([{"path": "datasets/alice"}, {"path": "datasets/bob", "repeats": 2}])
    assert len(calls) == 2
    patch([{"path": "datasets/bob"}])  # (a folder unticked: a new scan)
    assert len(calls) == 3


# ---------------------------------------------------------------- review fixes (Codex review of 625293e5)
def apply_recipe(r, settings: dict) -> dict:
    from rulztrainer.app import recipes, schema

    keep = set(recipes.run_bound({k: c.get("kind") for k, c in schema.controls().items()}))
    return r.ok(r.d.apply_recipe_checked(r.d.id, r.d.rev, settings, keep, "R", "Recipe: R"))


def test_a_recipe_keeps_the_family_values_record_as_a_load_does(webui):
    """[P1] Set up on MOSS-Image, a recipe that stays on MOSS-Image: the family values are in and their record kept,
    so leaving MOSS-Image gives back what they replaced; every key of the app's holds the app's value (A5)."""
    r = Replay(webui, "one_24")
    r.patch({"model_preset": "MOSS-Image-Base", "datasets": [{"path": "datasets/alice"}]})
    r.set_up("character")
    body = apply_recipe(r, {"model_preset": "MOSS-Image-Base", "lora_rank": 48})
    assert body["values"]["lora_rank"] == 48 and body["values"]["weight_decay"] == 0.0001
    assert body["guide"]["model_auto"]["family"] == "moss_image"
    assert body["guide"]["model_auto"]["applied"].get("weight_decay") == 0.0001
    assert "weight_decay" not in owners(body)
    assert_app_values(r.d, body)
    body = r.patch({"model_preset": "Krea-2-Raw"})
    assert body["values"]["weight_decay"] == 0.01 and body["values"]["timestep_sampling"] != "reference"


def test_a_recipe_value_over_a_family_value_is_not_given_back(webui):
    r = Replay(webui, "one_24")
    r.patch({"model_preset": "MOSS-Image-Base", "datasets": [{"path": "datasets/alice"}]})
    r.set_up("character")
    body = apply_recipe(r, {"model_preset": "MOSS-Image-Base", "weight_decay": 0.05})
    assert body["values"]["weight_decay"] == 0.05 and "weight_decay" in owners(body)
    assert "weight_decay" not in body["guide"]["model_auto"]["applied"]
    body = r.patch({"model_preset": "Krea-2-Raw"})
    assert body["values"]["weight_decay"] == 0.05


def test_a_recipe_carries_hidden_run_bound_values(webui, tmp_path):
    """[P1] A run-bound value in a box hidden now (a turbo LoRA file kept while the turbo mode is auto) comes over
    as it was: it does not go through PATCH's refusals (hidden, greyed out). (The review's own example, noise files
    on Wan 2.2 A14B, cannot arise: the engine's family support empties that list on the switch, a plain PATCH as
    well.)"""
    lora = tmp_path / "t.safetensors"
    lora.write_bytes(b"x")
    r = Replay(webui, "one_24")
    r.patch({"model_preset": "Krea-2-Raw", "job_name": "keep_me"})
    r.patch({"turbo_mode": "file", "turbo_lora": str(lora)})
    body = r.patch({"turbo_mode": "auto"})
    assert not body["fields"]["turbo_lora"]["visible"] and body["values"]["turbo_lora"] == str(lora)
    body = apply_recipe(r, {"model_preset": "Krea-2-Raw", "lora_rank": 24})
    assert body["values"]["turbo_lora"] == str(lora) and body["values"]["job_name"] == "keep_me"
    assert body["values"]["lora_rank"] == 24 and "turbo_lora" in owners(body)


def test_a_refused_use_changes_nothing(webui):
    """[P2] Use of a key without a recommendation: 409 no_offer, and nothing changed: not the GPU rows the Guide
    holds, not its recommendations, not the rev."""
    from rulztrainer.app import draft

    r = Replay(webui, "one_24")
    r.patch({"datasets": [{"path": "datasets/alice"}]})
    r.set_up("character")
    before = r.body
    recs = dict(r.d.guide.recs)
    r.fixture = "one_8"  # (the machine's rows changed since)
    with pytest.raises(draft.GuideRefused) as e:
        r.d.guide_use_checked(r.d.id, r.d.rev, ["steps", "job_name"])
    assert e.value.code == "no_offer" and e.value.keys == ["job_name"]
    after = r.body
    assert after["rev"] == before["rev"] and after["guide"]["gpus"] == before["guide"]["gpus"]
    assert after["values"] == before["values"] and r.d.guide.recs == recs
    # a Use that is taken reads the new rows inside its one change
    body = r.use(["steps"])
    assert body["guide"]["gpus"][0]["total"] == 8192.0


def test_a_recipe_from_before_4_146_with_the_one_every_unit_applies_to_each_interval(webui):
    """A recipe saved before 4.149.0 holds every_unit: each interval takes that unit, and nothing is reported as not a
    setting of this version."""
    r = Replay(webui, "one_24")
    r.patch({"model_preset": "Krea-2-Raw"})
    body = apply_recipe(r, {"model_preset": "Krea-2-Raw", "every_unit": "epochs", "save_every": 2})
    units = ("save_every_unit", "save_state_every_unit", "sample_every_unit", "probe_every_unit")
    assert all(body["values"][k] == "epochs" for k in units) and body["values"]["save_every"] == 2
    assert "every_unit" not in body["values"]
    assert not any("every_unit" in str(n) for n in body.get("notices") or [])
