"""The settings list of the new UI (docs/new-ui-contract.md, GET /api/v1/schema).

settings_schema.json holds one entry per TrainConfig field (level, section, subgroup, label, hint ...) and is edited by
hand; tests/test_settings_schema.py fails when a TrainConfig field has no entry. What is not stored is added when the
document is built, so it never goes stale: each setting's default (read from TrainConfig()) and the families that
restrict it (computed from rulztrainer/capabilities.py). Which controls of the classic form (the settings draft's keys)
edit each setting comes from settings_form_keys.json, computed by tests/golden/form_keys.py (the schema test fails when
it is stale)."""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from pathlib import Path

SCHEMA_FILE = Path(__file__).with_name("settings_schema.json")
# which controls of the classic form (the draft's keys) edit each field: computed by tests/golden/form_keys.py --write
FORM_KEYS_FILE = Path(__file__).with_name("settings_form_keys.json")
# the classic form's control spec, written from the real page by tests/golden/record_model_rules.py --dump-controls
CONTROLS_FILE = Path(__file__).with_name("form_controls.json")
CONTROL_MEMBERS = ("label", "min", "max", "step", "placeholder", "multiple", "rows_of")
VERSION = 1
LEVELS = ("guided", "all", "experimental", "config")
TYPES = ("str", "int", "float", "bool", "list", "list[str]", "list[int]", "list[float]", "list[dict]", "bool | str")
# the two sections of the catalogue that have no number (shown after section 8)
SECTIONS = {1: "Goal and model", 2: "Dataset", 3: "Training", 4: "Adapter", 5: "Likeness", 6: "Previews and saving",
            7: "Experiment", 8: "Where to run", 9: "Tool (not a setting)", 10: "Summary panel"}
KEYS = ("key", "type", "level", "section", "section_order", "subgroup", "order", "label", "hint", "classic_section",
        "classic_advanced_only", "in_wizard", "family_note", "notes")


class SchemaError(ValueError):
    """The settings list is malformed."""


def load_entries(path: Path = SCHEMA_FILE) -> list[dict]:
    """The stored entries, checked for shape (not for coverage of TrainConfig: that is the test's job)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != VERSION:
        raise SchemaError(f"settings_schema.json: version {data.get('version')!r}, expected {VERSION}")
    entries = data["settings"]
    seen, orders = set(), set()
    for e in entries:
        key = e.get("key")
        missing = [k for k in KEYS if k not in e]
        if missing:
            raise SchemaError(f"{key or e}: missing {missing}")
        if key in seen:
            raise SchemaError(f"{key}: listed twice")
        seen.add(key)
        if e["level"] not in LEVELS:
            raise SchemaError(f"{key}: level {e['level']!r} is not one of {LEVELS}")
        if e["type"] not in TYPES:
            raise SchemaError(f"{key}: type {e['type']!r} is not one of {TYPES}")
        if SECTIONS.get(e["section_order"]) != e["section"]:
            raise SchemaError(f"{key}: section {e['section']!r} / {e['section_order']!r} is not in {SECTIONS}")
        place = (e["section_order"], e["order"])
        if place in orders:
            raise SchemaError(f"{key}: order {e['order']} is used twice in section {e['section']!r}")
        orders.add(place)
    return entries


def config_fields() -> list[str]:
    from rulztrainer.config import TrainConfig

    return [f.name for f in dataclasses.fields(TrainConfig)]


def _json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def defaults() -> dict:
    """{field: default} from a fresh TrainConfig(), so a changed default shows up without editing the list."""
    from rulztrainer.config import TrainConfig

    cfg = TrainConfig()
    return {f.name: _json_safe(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}


def families() -> list[dict]:
    from rulztrainer import capabilities
    from rulztrainer.archs import ARCH_NAMES

    return [{"name": f, "label": capabilities.display_name(f), "video": f in capabilities.VIDEO_FAMILIES}
            for f in ARCH_NAMES]


def kind_of(rule) -> str:
    """How a rule restricts its setting: "ignored" (the run never reads it; any value passes), "limited" (it holds only
    while another setting has some value: `when` says which) or "refused" (a value is refused whatever else is set)."""
    if rule.ignored:
        return "ignored"
    return "limited" if rule.when is not None else "refused"


def availability() -> dict[str, dict[str, dict]]:
    """{field: {family: {"kind", "reason", "default", "only"?, "forbid"?, "when"?}}} from capabilities.rules_for, for the
    families that restrict the field. `only` / `forbid` list the values the family accepts / refuses (see Rule);
    `when` is {"field", "values"}: the rule holds only while that setting has one of the values. `reason` is the text
    the classic page shows ("Not available for Krea 2: ...")."""
    from rulztrainer import capabilities
    from rulztrainer.archs import ARCH_NAMES

    out: dict[str, dict[str, dict]] = {}
    for family in ARCH_NAMES:
        for key, rule in capabilities.rules_for(family).items():
            item = {"kind": kind_of(rule), "reason": capabilities.reason(family, key),
                    "default": _json_safe(rule.default)}
            if rule.only:
                item["only"] = _json_safe(rule.only)
            if rule.forbid:
                item["forbid"] = _json_safe(rule.forbid)
            if rule.when is not None:
                item["when"] = {"field": rule.when[0], "values": _json_safe(rule.when[1])}
            out.setdefault(key, {})[family] = item
    return out


def load_form_keys(path: Path = FORM_KEYS_FILE) -> dict[str, list[str]]:
    """{field: [the classic form's control keys that edit it, in the page's order]} ([] : no control; the page keeps
    the loaded config's value)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != VERSION:
        raise SchemaError(f"{Path(path).name}: version {data.get('version')!r}, expected {VERSION}")
    return {k: list(v) for k, v in data["form_keys"].items()}


def form_key(field: str, keys: list[str]) -> str | None:
    """The one control that holds the field: the one of the same name, else the only one; None when there is none or
    several hold it together (form_keys lists them: lora_targets, the target_* boxes)."""
    if field in keys:
        return field
    return keys[0] if len(keys) == 1 else None


@functools.lru_cache(maxsize=1)
def _form_keys() -> dict[str, list[str]]:
    return load_form_keys()


def form_key_of(field: str) -> str | None:
    return form_key(field, _form_keys().get(field, []))


def controls(path: Path = CONTROLS_FILE) -> dict[str, dict]:
    """Every control of the classic form (the draft's keys, in the page's order) as the new page draws it: what never
    changes with the form's state, from the control spec the real page writes (form_controls.json, --dump-controls):
    "kind" (the page-facing kind: number, text, textarea, select, radio, switch, checkbox, datasets, race_rows,
    merge_rows, file, folder), "label", and where the control has them "min", "max", "step", "placeholder", "multiple",
    "rows_of" (a row editor's row). What changes with the state (choices, a label that follows the model) is the
    draft's fields[key]."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for c in spec["controls"]:
        item = {"kind": c["ui_kind"]}
        item.update({m: c[m] for m in CONTROL_MEMBERS if m in c})
        out[c["key"]] = item
    return out


def guide_catalog(controls_spec: dict[str, dict] | None = None) -> dict:
    """The Guided view's fixed texts (release 3a), from rulztrainer/app/guide.py, so the new page never copies them:
    {"goals": [{"id", "icon", "title", "text", "kind"}], "focuses": [{"id", "icon", "title", "text", "note"}],
    "evidence": {id: {"badge", "text"}}, "extra_groups": [...], "likeness_groups": [...], "extras": [{"key", "group",
    "title", "badge" (an evidence id), "badge_text", "badge_tip", "short", "what", "tested", "cost", "control",
    "options", "off", "sub" (the extra's own settings: the draft's keys shown once it is on)}]}. Whether an extra shows
    and is on for the draft as it is: the draft answer's guide.extras."""
    from . import draft as drafts
    from . import guide as G

    keys = list((controls_spec or controls()).keys())
    extras = []
    for ex in G.EXPERIMENTS:
        prefixes = drafts.EXTRA_PREFIXES.get(ex["key"], ())
        badge, tip = G.EVIDENCE[ex["evidence"]]
        extras.append({"key": ex["key"], "group": ex["group"], "title": ex["title"], "badge": ex["evidence"],
                       "badge_text": badge, "badge_tip": tip, "short": ex.get("short", ""),
                       "what": ex.get("what", ""), "tested": ex.get("tested", ""), "cost": ex.get("cost", ""),
                       "control": ex["control"], "options": _json_safe(ex.get("options") or {}),
                       "off": _json_safe(ex["off"]),
                       "sub": [k for k in keys if k != ex["key"] and any(k.startswith(p) for p in prefixes)]})
    return {"goals": [{"id": g, "icon": icon, "title": title, "text": text, "kind": G.GOAL_KIND.get(g)}
                      for g, (icon, title, text) in G.WIZARD_GOALS.items()],
            "focuses": [{"id": f, "icon": icon, "title": title, "text": text, "note": G.FOCUS_NOTES.get(f, "")}
                        for f, (icon, title, text) in G.CHARACTER_FOCUS.items()],
            "evidence": {k: {"badge": b, "text": t} for k, (b, t) in G.EVIDENCE.items()},
            "extra_groups": list(G.EXPERIMENT_GROUPS), "likeness_groups": sorted(G.LIKENESS_GROUPS),
            "extras": extras}


def build(path: Path = SCHEMA_FILE, form_keys_path: Path = FORM_KEYS_FILE, controls_path: Path = CONTROLS_FILE) -> dict:
    """The served document: {"version", "sections", "families", "levels", "settings", "controls", "guide"}. Each
    setting is its stored entry plus "default", "restricted" ({family: {...}} from availability(); {} when no family
    restricts it), "form_keys" (the draft's keys that edit it, from settings_form_keys.json) and "form_key"
    (form_key()); "controls" is controls(); "guide" is guide_catalog() (release 3a)."""
    entries = load_entries(path)
    default, restricted = defaults(), availability()
    keys_of = load_form_keys(form_keys_path)
    settings = []
    for e in sorted(entries, key=lambda e: (e["section_order"], e["order"])):
        item = dict(e)
        item["default"] = default.get(e["key"])
        item["restricted"] = restricted.get(e["key"], {})
        item["form_keys"] = keys_of.get(e["key"], [])
        item["form_key"] = form_key(e["key"], item["form_keys"])
        settings.append(item)
    used = sorted({(e["section_order"], e["section"]) for e in entries})
    spec = controls(controls_path)
    return {"version": VERSION, "sections": [{"name": n, "order": o} for o, n in used], "families": families(),
            "levels": list(LEVELS), "settings": settings, "controls": spec, "guide": guide_catalog(spec)}


@functools.lru_cache(maxsize=1)
def served() -> tuple[bytes, str]:
    """(the JSON body, its strong ETag), built once per process."""
    body = json.dumps(build(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return body, '"' + hashlib.sha256(body).hexdigest()[:32] + '"'
