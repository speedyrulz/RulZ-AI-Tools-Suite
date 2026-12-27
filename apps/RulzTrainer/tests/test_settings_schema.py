"""rulztrainer/app/schema.py and settings_schema.json: the new UI's settings list (docs/new-ui-contract.md,
GET /api/v1/schema). Every TrainConfig field needs an entry; the families each entry's note names must agree with
rulztrainer/capabilities.py; the controls each field maps to (settings_form_keys.json) must be the computed ones."""
import dataclasses
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer import capabilities  # noqa: E402
from rulztrainer.app import api, schema  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402
from rulztrainer.archs import ARCH_NAMES  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
FAMILIES = set(ARCH_NAMES)
VIDEO = set(capabilities.VIDEO_FAMILIES)


@pytest.fixture(scope="module")
def entries():
    return schema.load_entries()


@pytest.fixture(scope="module")
def fields():
    return [f.name for f in dataclasses.fields(TrainConfig)]


# ---------------------------------------------------------------- coverage and shape


def test_every_train_config_field_has_an_entry_and_every_entry_names_a_field(entries, fields):
    keys = [e["key"] for e in entries]
    missing = [f for f in fields if f not in keys]
    extra = [k for k in keys if k not in fields]
    assert not missing, (
        f"TrainConfig fields without an entry in the settings list: {missing}. Add one object per field to "
        "rulztrainer/app/settings_schema.json with key, type, level (guided, all, experimental or config), section, "
        "section_order, subgroup, order (unused in its section), label, hint, classic_section, "
        "classic_advanced_only, in_wizard, family_note ('all' or the families it is limited to) and notes.")
    assert not extra, (f"entries in rulztrainer/app/settings_schema.json that are not TrainConfig fields: {extra}. "
                       "Remove them (or rename the entry when the field was renamed).")
    assert len(keys) == len(set(keys))


def test_level_section_and_type_come_from_closed_sets(entries):
    for e in entries:
        assert e["level"] in schema.LEVELS, e["key"]
        assert e["type"] in schema.TYPES, e["key"]
        assert schema.SECTIONS[e["section_order"]] == e["section"], e["key"]
        assert e["hint"].strip(), f"{e['key']} needs a hint"
        assert isinstance(e["classic_advanced_only"], bool) and isinstance(e["in_wizard"], bool), e["key"]


def test_every_setting_has_a_label_and_a_hint_and_no_label_is_only_its_key(entries):
    """No setting is shown by its key (stage 2c): every entry has a label and a hint, and no label is the key itself
    or a snake_case name (a label like "Seed" for seed is a word, not the key)."""
    bad = []
    for e in entries:
        label = e["label"].strip()
        if not label:
            bad.append(f"{e['key']}: no label")
        elif label == e["key"] or re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)+", label):
            bad.append(f"{e['key']}: the label is only the key ({label!r})")
        if not e["hint"].strip():
            bad.append(f"{e['key']}: no hint")
    assert not bad, bad


def test_orders_are_unique_inside_a_section(entries):
    places = [(e["section_order"], e["order"]) for e in entries]
    assert len(places) == len(set(places))


def test_a_broken_list_is_refused(tmp_path, entries):
    def written(mutate):
        copy = [dict(e) for e in entries[:3]]
        mutate(copy)
        p = tmp_path / "s.json"
        p.write_text(json.dumps({"version": 1, "settings": copy}), encoding="utf-8")
        return p

    for mutate in (lambda c: c[1].update(key=c[0]["key"]), lambda c: c[0].update(level="expert"),
                   lambda c: c[0].update(type="set"), lambda c: c[0].update(section="Nope"),
                   lambda c: c[1].update(order=c[0]["order"], section=c[0]["section"],
                                         section_order=c[0]["section_order"]),
                   lambda c: c[0].pop("hint")):
        with pytest.raises(schema.SchemaError):
            schema.load_entries(written(mutate))


def test_defaults_come_from_train_config(entries):
    doc = schema.build()
    cfg = TrainConfig()
    for s in doc["settings"]:
        assert s["default"] == schema._json_safe(getattr(cfg, s["key"])), s["key"]
    assert "default" not in entries[0]  # not stored


def test_the_document_is_json_and_sorted_by_section_and_order():
    doc = json.loads(json.dumps(schema.build()))
    assert doc["version"] == 1 and doc["levels"] == ["guided", "all", "experimental", "config"]
    assert [f["name"] for f in doc["families"]] == list(ARCH_NAMES)
    assert {f["name"] for f in doc["families"] if f["video"]} == VIDEO
    places = [(s["section_order"], s["order"]) for s in doc["settings"]]
    assert places == sorted(places)
    assert [s["order"] for s in doc["sections"]] == sorted({s["section_order"] for s in doc["settings"]})


# ---------------------------------------------------------------- availability from capabilities


def test_availability_kinds():
    avail = schema.availability()
    assert avail["block_swap"]["sdxl"]["kind"] == "refused"
    assert avail["block_swap"]["sdxl"]["only"] == [0]
    assert avail["block_swap"]["sdxl"]["reason"] == capabilities.reason("sdxl", "block_swap")
    assert avail["max_token_length"]["ltx2"]["kind"] == "ignored"
    kg = avail["keel_face_gain"]["sdxl"]  # conditional: holds only while the optimizer is a Keel one
    assert kg["kind"] == "limited" and kg["when"]["field"] == "optimizer" and "keel5" in kg["when"]["values"]
    assert avail["optimizer"]["sdxl"]["forbid"] == ["keel5_fb", "keel3_fb", "hull"]
    assert set(avail["train_frames"]) == FAMILIES - VIDEO
    served = {s["key"]: s["restricted"] for s in schema.build()["settings"]}
    assert served["seed"] == {} and set(served["sample_shift"]) == FAMILIES - {"moss_image"}


# ---------------------------------------------------------------- the family note vs capabilities
# A note is the catalogue's free text. Parsed forms (Note.kinds = {family: kind or None}; None = the note names no kind):
#   "all"; "not a, b"; "a, b only" / "video only" (every other family); "ignored by a, b"; "a, b (ignored)";
#   "a, b: ignored"; "VALUES refused on a, b"; "not a; ignored by b" (parts split on ";"); "(must be 0)" is dropped.
# Where capabilities has rules for the key, the families and (when the note says it) the kind must match.


def _names(text):
    names = [n.strip() for n in text.split(",") if n.strip()]
    if not names or any(n not in FAMILIES for n in names):
        raise ValueError(f"not a list of families: {text!r}")
    return set(names)


def parse_note(note: str):
    """{family: "refused" | "ignored" | None} for the families the note restricts; None when the form is not one of the
    regular ones."""
    note = re.sub(r"\s*\(must be 0\)\s*$", "", note.strip())
    if note == "all":
        return {}
    out = {}
    try:
        for part in note.split(";"):
            part = part.strip()
            m = None
            if part == "video only":
                out.update({f: None for f in FAMILIES - VIDEO})
            elif (m := re.fullmatch(r"not (.+)", part)):
                out.update({f: "refused" for f in _names(m.group(1))})
            elif (m := re.fullmatch(r"ignored by (.+)", part)):
                out.update({f: "ignored" for f in _names(m.group(1))})
            elif (m := re.fullmatch(r"(.+) \(ignored\)", part)) or (m := re.fullmatch(r"(.+): ignored", part)):
                out.update({f: "ignored" for f in _names(m.group(1))})
            elif (m := re.fullmatch(r"[a-z0-9_, ]+ refused on (.+)", part)):
                out.update({f: "refused" for f in _names(m.group(1))})
            elif (m := re.fullmatch(r"(.+) only", part)):
                out.update({f: None for f in FAMILIES - _names(m.group(1))})
            else:
                return None
    except ValueError:
        return None
    return out


def parse_available(note: str):
    """A bare list of families ("wan22_14b, wan22_14b_i2v"): the families the page shows the setting for."""
    try:
        return _names(note)
    except ValueError:
        return None


# Notes capabilities does not back: the page shows the setting for these families only, and capabilities has no rule
# for the key (nothing is refused or ignored at the start, the setting just means nothing elsewhere).
PAGE_ONLY = {
    "keel_lookahead_holdout_band": "acts only with keel_lookahead_holdout, which capabilities refuses on these families "
                                   "(the note is that setting's); the band itself has no rule",
    "transformer_file_2": "the second expert's file: a Wan 2.2 A14B pair setting, read only by the pair loader",
    "wan_experts": "which experts to train: a Wan 2.2 A14B pair setting, read only by the pair loader",
    "expert_switch_every": "how often the pair swaps: a Wan 2.2 A14B pair setting, read only by the pair loader",
    "turbo_lora_2": "the Lightning LoRA for the low-noise expert: only the Wan 2.2 A14B pair has one",
    "sample_start_images": "image-to-video start pictures: only the I2V models (and MiniMax H3) take them",
    "sample_end_images": "end pictures: only MiniMax H3 takes them",
    "sample_reference_images": "reference pictures: only MiniMax H3 takes them",
    "sample_int8_attention": "an int8 sampling attention for MiniMax-H3-Image only",
    "sample_speed_boost": "a sampling speed-up for MiniMax-H3-Image only",
    "sample_sampler": "the sampler choice (Euler or LCM-style) of MiniMax-H3-Image only",
    "sample_lcm_noise": "the LCM-style sampler's first-step noise strength: MiniMax-H3-Image only",
    "sample_lcm_noise_end": "the LCM-style sampler's last-step noise strength: MiniMax-H3-Image only",
    "audio_loss_weight": "the audio loss: only the LTX audio + video models have an audio branch",
    "video_resolution": "the clip resolution: any video model reads it; stills never do and nothing refuses it",
}
# Notes that are not one of the regular forms: the families capabilities restricts the key on must be exactly these.
IRREGULAR = {
    "background_kept": ("'only: krea2, ..., flux klein, H3 image' names model groups; capabilities lists the "
                        "families that cannot thin", FAMILIES - set(capabilities.BACKGROUND_KEPT)),
    "loss_type": ("'sdxl, ostris_mgit: mse only' puts the families first", {"sdxl", "ostris_mgit"}),
    "loss_weighting": ("'sdxl: not sigma_sqrt; ostris_mgit: none only' puts the families first", {"sdxl", "ostris_mgit"}),
    "sample_model_quant": ("'sdxl: no nvfp4' puts the family first", {"sdxl"}),
}


def caps_restricted(key):
    """{family: kind} where capabilities has a rule for the key."""
    return {f: schema.kind_of(r) for f in ARCH_NAMES if (r := capabilities.rules_for(f).get(key))}


def test_the_family_note_agrees_with_capabilities(entries):
    problems = []
    for e in entries:
        key, note = e["key"], e["family_note"]
        caps = caps_restricted(key)
        if key in IRREGULAR:
            want = IRREGULAR[key][1]
            if parse_note(note) is not None:
                problems.append(f"{key}: note {note!r} parses now: take it off the IRREGULAR list")
            if set(caps) != want:
                problems.append(f"{key}: note {note!r}; capabilities restricts {sorted(caps)}, expected {sorted(want)}")
            continue
        if key in PAGE_ONLY:
            if caps:
                problems.append(f"{key}: on the PAGE_ONLY list, but capabilities has rules for {sorted(caps)}")
            if parse_available(note) is None and parse_note(note) is None:
                problems.append(f"{key}: note {note!r} is not a family list")
            continue
        parsed = parse_note(note)
        if parsed is None:
            problems.append(f"{key}: note {note!r} is not a regular form: fix the note or add the key to "
                            "IRREGULAR / PAGE_ONLY with a reason")
            continue
        if set(parsed) != set(caps):
            problems.append(f"{key}: note {note!r} restricts {sorted(parsed)}; capabilities restricts {sorted(caps)}")
            continue
        for family, kind in parsed.items():
            if kind == "ignored" and caps[family] != "ignored":
                problems.append(f"{key}: note says ignored on {family}; capabilities says {caps[family]}")
            if kind == "refused" and caps[family] == "ignored":
                problems.append(f"{key}: note says refused on {family}; capabilities says ignored")
    assert not problems, "\n".join(problems) + (
        "\nA family rule changed in rulztrainer/capabilities.py: update the setting's family_note in "
        "rulztrainer/app/settings_schema.json to match (e.g. 'not sdxl', 'video only', 'ignored by ltx2').")


def test_the_allow_lists_are_not_stale(entries):
    keys = {e["key"] for e in entries}
    assert set(PAGE_ONLY) <= keys and set(IRREGULAR) <= keys
    for key in PAGE_ONLY:
        assert next(e for e in entries if e["key"] == key)["family_note"] != "all", key


def test_every_capabilities_key_is_a_train_config_field_with_a_note(entries, fields):
    caps_keys = {k for f in ARCH_NAMES for k in capabilities.rules_for(f)}
    assert caps_keys <= set(fields)
    notes = {e["key"]: e["family_note"] for e in entries}
    assert all(notes[k] != "all" for k in caps_keys), (
        f"capabilities.py restricts {sorted(k for k in caps_keys if notes[k] == 'all')}, but their family_note in "
        "rulztrainer/app/settings_schema.json says 'all': name the families there")


def test_parse_note_forms():
    assert parse_note("all") == {}
    assert parse_note("not sdxl, anima") == {"sdxl": "refused", "anima": "refused"}
    assert parse_note("sdxl only") == {f: None for f in FAMILIES - {"sdxl"}}
    assert set(parse_note("video only")) == FAMILIES - VIDEO
    assert parse_note("ignored by ltx2") == {"ltx2": "ignored"}
    assert parse_note("sdxl, ltx2 (ignored)") == {"sdxl": "ignored", "ltx2": "ignored"}
    assert parse_note("sdxl: ignored") == {"sdxl": "ignored"}
    assert parse_note("not anima; ignored by sdxl") == {"anima": "refused", "sdxl": "ignored"}
    assert parse_note("keel_fb, hull refused on sdxl") == {"sdxl": "refused"}
    assert parse_note("not sdxl, ltx2 (must be 0)") == {"sdxl": "refused", "ltx2": "refused"}
    assert parse_note("sdxl: mse only") is None and parse_note("not nosuchfamily") is None


# ---------------------------------------------------------------- form_keys: the draft's controls for each field


@pytest.fixture(scope="module")
def computed():
    """tests/golden/form_keys.py's map, computed now on an unwired headless form (imports webui)."""
    sys.path.insert(0, str(ROOT / "tests" / "golden"))
    import form_keys

    return form_keys, form_keys.compute()


def test_the_committed_form_keys_are_the_computed_ones(computed):
    form_keys, result = computed
    committed = json.loads(schema.FORM_KEYS_FILE.read_text(encoding="utf-8"))
    diffs = form_keys.differences(committed, form_keys.document(result))
    assert not diffs, "\n".join(diffs[:30]) + "\n" + form_keys.REGENERATE
    assert result["unsettled"] == [], (
        f"{result['unsettled']} have a control of their own name that no probe confirmed both ways: give the probe a "
        "value or a condition (PROBE_VALUES, CONDITIONS) or an entry in EXCEPTIONS with the reason, in "
        "tests/golden/form_keys.py")


def test_form_keys_name_controls_of_the_form_for_every_field(computed, fields, entries):
    form_keys, _ = computed
    keys_of = schema.load_form_keys()
    from rulztrainer.app import rules

    spec_keys = [c["key"] for c in rules.load_spec()["controls"]]
    assert list(keys_of) == fields  # every field, in TrainConfig's order
    for field, keys in keys_of.items():
        assert all(k in spec_keys for k in keys), field
        assert keys == sorted(keys, key=spec_keys.index), field
        if field in spec_keys and field not in form_keys.EXCEPTIONS:  # a control of its own name edits it
            assert field in keys, field
    for e in entries:  # a setting the classic page shows (in one of its sections) has a control that edits it
        assert not e["classic_section"] or keys_of[e["key"]], e["key"]
    for field, (keys, reason) in form_keys.EXCEPTIONS.items():
        assert field in fields and reason.strip() and all(k in spec_keys for k in keys), field


UI_KINDS = {"number", "text", "textarea", "select", "radio", "switch", "checkbox", "datasets", "race_rows",
            "merge_rows", "file", "folder"}


def test_the_schema_describes_every_control_of_the_form():
    """Stage 2c: controls holds every control of the classic form (Form.w and Form.extras: the draft's keys) with a
    page-facing kind and a label that is not its key, and only what never changes with the form's state (no value,
    no choices: those are the draft's)."""
    import webui
    from rulztrainer.app import rules

    served = schema.controls()
    spec = rules.load_spec()["controls"]
    assert list(served) == [c["key"] for c in spec]
    form = webui.headless_form()
    assert set(served) == set(form.w) | set(form.extras)
    for key, c in served.items():
        assert c["kind"] in UI_KINDS, key
        assert c["label"].strip() and c["label"] != key, key
        assert set(c) <= {"kind"} | set(schema.CONTROL_MEMBERS), (key, sorted(c))
    kinds = {k: c["kind"] for k, c in served.items()}
    assert {k for k, v in kinds.items() if v == "folder"} == {"output_dir", "tokenizer_path", "resume_state", "reg_dir"}
    assert {k for k, v in kinds.items() if v == "file"} == {
        "transformer_file", "transformer_file_2", "text_encoder_file", "vae_file", "training_adapter", "resume_from",
        "turbo_lora", "turbo_lora_2", "sample_model_path", "sample_lora", "guidance_lora", "cfg_path"}
    assert (kinds["datasets"], kinds["race_configs"], kinds["merge_loras"]) == ("datasets", "race_rows", "merge_rows")
    merge = served["merge_loras"]["rows_of"]
    assert merge["strength"] == {"kind": "number", "label": "Strength", **rules.MERGE_STRENGTH}
    assert merge["expert"]["option_pairs"] == [[k, v] for k, v in rules.MERGE_EXPERTS.items()]


def test_every_setting_a_race_row_may_change_can_be_drawn():
    """Every key of race.ALLOWED is in the race rows' rows_of.settings and resolves to a control of the form (drawn by
    its own entry in controls) or to a type the page draws generically, and has a label."""
    from rulztrainer import race

    served = schema.controls()
    settings = served["race_configs"]["rows_of"]["settings"]
    assert set(settings) == set(race.ALLOWED)
    for key, item in settings.items():
        if item.get("control"):
            assert key in served and served[key]["label"].strip(), key
        else:
            assert item["type"] in {"number", "switch", "text", "names", "numbers"} and item["label"].strip(), key
    assert settings["lora_targets"]["type"] == "names" and "q" in settings["lora_targets"]["choices"]


def test_form_key_is_the_one_control_or_null():
    served = {s["key"]: s for s in schema.build()["settings"]}
    assert (served["seed"]["form_key"], served["seed"]["form_keys"]) == ("seed", ["seed"])
    assert served["preset"]["form_key"] == "preset_toggle"
    assert served["model_path"]["form_keys"] == ["model_preset", "model_path"]
    assert served["model_path"]["form_key"] == "model_path"
    assert served["turbo_lora"]["form_keys"] == ["turbo_mode", "turbo_lora"]
    assert served["dataset_dir"]["form_key"] == served["datasets"]["form_key"] == "datasets"  # one control, two
    # several controls hold one field together: no single form_key
    assert served["lora_targets"]["form_key"] is None and "target_q" in served["lora_targets"]["form_keys"]
    assert served["sample_width"]["form_keys"] == served["sample_height"]["form_keys"] == ["sample_aspect",
                                                                                            "sample_mp"]
    assert served["sample_width"]["form_key"] is None
    # no control (the page keeps a loaded config's value)
    assert (served["model_arch"]["form_key"], served["model_arch"]["form_keys"]) == (None, [])
    assert schema.form_key_of("seed") == "seed" and schema.form_key_of("lora_targets") is None


# ---------------------------------------------------------------- the route


class Stop:
    armed = False

    def seconds_left(self):
        return None


@pytest.fixture
def world(tmp_path):
    job = JobState(job_file=tmp_path / "job.json")
    hooks = api.Hooks(version="4.72.0", job=job, history_root=lambda: tmp_path / "history",
                      queue_snapshot=lambda: {"waiting": [], "paused": False}, autostop=lambda: Stop(),
                      disk_rows=lambda: [])
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<div></div>", encoding="utf-8")
    app = FastAPI()
    api.mount(app, hooks, dist_dir=dist, names={"mypc"})
    return SimpleNamespace(client=TestClient(app, base_url=BASE, client=HERE), app=app)


def test_schema_route_body_and_etag(world):
    r = world.client.get("/api/v1/schema")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert set(body) == {"version", "sections", "families", "levels", "settings", "controls", "guide"}
    assert body["version"] == 1 and body["guide"]["extras"] and body["guide"]["goals"]  # release 3a's Guided parts
    assert body["controls"] == schema.controls()
    assert len(body["settings"]) == len(dataclasses.fields(TrainConfig))
    seed = next(s for s in body["settings"] if s["key"] == "seed")
    assert seed["default"] == TrainConfig().seed and seed["restricted"] == {} and "label" in seed
    etag = r.headers["etag"]
    assert etag.startswith('"') and etag.endswith('"') and not etag.startswith("W/")
    assert r.headers["cache-control"] == "no-cache"
    again = world.client.get("/api/v1/schema")
    assert again.headers["etag"] == etag and again.content == r.content


def test_schema_route_answers_304_to_if_none_match(world):
    etag = world.client.get("/api/v1/schema").headers["etag"]
    for header in (etag, f"W/{etag}", f'"other", {etag}', "*"):
        r = world.client.get("/api/v1/schema", headers={"if-none-match": header})
        assert r.status_code == 304 and r.content == b"" and r.headers["etag"] == etag, header
    assert world.client.get("/api/v1/schema", headers={"if-none-match": '"stale"'}).status_code == 200


def test_schema_route_needs_no_token_but_checks_the_host(world):
    assert world.client.get("/api/v1/schema").status_code == 200  # no X-RulZ-Token header
    far = TestClient(world.app, base_url="http://evil.example:7870", client=HERE)
    r = far.get("/api/v1/schema")
    assert r.status_code == 403 and r.json()["error"] == "host"
