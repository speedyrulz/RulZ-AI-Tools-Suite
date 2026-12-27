"""The new UI's settings draft (docs/new-ui-contract.md: GET and PATCH /api/v1/draft).

One draft per process, held by the server, so a phone and a desktop edit one set of settings. It is the classic Train
form without a page (webui.headless_form, reached only through Hooks.form_factory: importing webui here would load a
second copy) with the classic form's Model rules: a PATCH sets each value as a person's change does, so every rule the
classic form runs on that change runs here too. Its Advanced state reaches no rule: Alpha follows Rank while lora_alpha
is not the owner's.

Release 3a ("Guided"): the classic setup Wizard's value logic runs over the draft's form as a DraftGuide (guide.Guide,
the class the classic Wizard is too), with a write policy read from `origins`: what the Guide writes on an explicit
request (a goal's set-up, Reset, a focus, Use, the extras' answer) it writes whoever set it, and those values become
the app's (Use on a key the Guide never writes by itself becomes the owner's); what it writes by itself (a model
switch's family values and their give-back, the late scan's values, the references a new dataset brings) it writes
only over the app's values. The Guide's record (goal, focus, set-up, the family values' and the Kinds' records) travels
with every whole copy of the draft as `guide`; the GPU rows and the dataset scan it reads are this process's, never
saved.

Version 2 (docs/new-ui-contract.md, "Phase 3, release 2"): a draft `id` beside the rev, and per control whose value it
holds (`origins`: the keys that are the owner's; "Whose value", rules 1 to 8), which travels with every whole copy of
the draft (the file, the roll-back of a failed PATCH, Undo, the Identity preset's snapshot). PATCH takes `set` and
`reset`; the app's value of a key comes from a second form that never reaches the draft (app_values).

The draft is kept in .webui_draft.json (Hooks.draft_file), written whole after every PATCH that changed it, and read
back on the first request after a start; a file that cannot be read is moved aside (.webui_draft.json.bad) and a fresh
draft starts (with a new id). Every read and change holds one lock: FastAPI runs the handlers in its worker threads,
never on the event loop the classic page shares; the issues (TrainConfig.validate, which reads the disk) are worked out
on a copy after the lock is released. Notices and handler errors belong to the request that raised them."""
from __future__ import annotations

import collections
import contextlib
import copy
import json
import logging
import math
import os
import re
import secrets
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from rulztrainer import capabilities
from rulztrainer.sampleprompts import SLOT
from rulztrainer.triggers import form_trigger, run_trigger

from . import guide as G
from . import recipes, rules
from . import seeds as S

VERSION = 2
MAX_BODY = 256 * 1024  # the largest PATCH body read
ID_RE = re.compile(r"[0-9a-f]{16}")
# the order a PATCH applies its keys in: the model first (the model, then a Custom path), then its source (whose
# single-files choice the page offers only for a model that takes it, so it is checked on the model this PATCH
# picks), then the turbo mode, the sampling model and the optimizer, whose rules follow the model, then the rest in the page's order
FIRST_KEYS = ("model_preset", "model_path", "model_source", "preview_recipe", "turbo_mode", "sample_model_path",
              "optimizer")
# a PATCH key refused for one of these when its turn comes is tried once more after the other keys (an earlier key of
# the same PATCH may enable or show it: automagic_lr_reset_to after automagic_lr_reset, which the order puts later)
AGAIN = ("greyed out", "hidden")
# a control that follows another while its value is the app's: the key it follows (a reset takes that key's value)
FOLLOWS = {"lora_alpha": "lora_rank"}
# values a model rule gives back on leaving a model, with the engine flag that says the rule took them (rule 3's
# second exception: whose the value was before the rule took it comes back with it)
FLAG_KEYS = {"model_source": "hf_source_by_family", "turbo_mode": "turbo_none_by_family"}
# the value each of those rules gives back (rules.follow_family_source, follow_family_turbo): the owner's value comes
# back as the owner's only when it is the value the rule took
GIVE_BACK = {"model_source": rules.FILE_SOURCE, "turbo_mode": "auto"}
# keys no rule is wired to whose value changes what a driver's change does to another key (found by
# tests/golden/sweep_keys.py --inputs, pinned by tests/test_app_draft_fix2.py): the trigger word in the Identity
# preset's probe prompts, the job name in the wizard's config path, the sample (and probe) steps and CFG in each
# other's model defaults, the frame count in the video training-data menu. The app's value replays the owner's of these with the
# owner's drivers (app_values). (The sweep also finds noise_run and soup_run, read by the Identity preset, which loads
# the whole form back with its recipe and switches both off: an owner's value of them never reaches the preset after
# it, so they are left out.)
INPUT_KEYS = ("trigger_word", "job_name", "sample_steps", "sample_cfg", "probe_steps", "probe_cfg", "train_frames")
# keys of the form a PATCH does not take, with the reason (served in values and fields all the same): none since stage
# 2c, which took the race rows and the Merge LoRAs rows (ROW_KEYS)
NOT_TAKEN: dict[str, str] = {}
# release 3b: the draft's side value run_as as two PATCH keys of their own (never the form's, never in the config, the
# schema or the control spec): peeled off `set` and `reset` before the form sees them, written to run_as under the same
# lock and rev as the rest of the PATCH, served in values and fields beside the form's keys. Each key: (its default,
# its label).
RUN_AS_KEYS = {"run_as_mode": ("one", "Run as"), "run_as_seeds": ("", "Seeds")}
# the row editors' keys (stage 2c): parsed rows over GET and PATCH alike, set through the editor's setter as a Load
# sets them, refused only when the editor could not hold them (Draft._rows_refusal), judged in the served form
# (rows_same), and the engine's family support run after them as at a Load (what it changes is `overridden`)
ROW_KEYS = ("race_configs", "merge_loras")
# from-classic of a page with no loaded config (Draft._by_value): the most passes before whose each value is must have
# settled (each pass works the app's values out again from the last pass's answer)
PASS_LIMIT = 8
# the controls whose label follows the form's state on the classic page, by the page's own function of the effective
# family (served in fields[key]["label"] where it differs from the schema's, the fresh page's); every other label is
# static (stage 2c, measured over the live visibility sweep's states)
STATE_LABELS = {"transformer_file": rules.transformer_file_label}
# what the model rules set by themselves (rules.RulesEngine.page_state), kept in the file so a later model or turbo
# change after a restart does what it would have done without one
FAMILY_FLAGS = ("hf_source_by_family", "turbo_none_by_family", "explicit_arch")
# the engine's labels that say why controls are greyed out, and the controls each one is for (the boxes its sync
# method greys out; rules.RulesEngine.sync_alpha_scale, sync_weight_noise, sync_schedule)
NOTE_ROLES = {
    "alpha_scale": ("lr_alpha_scale",),
    "weight_noise": ("weight_noise", "weight_noise_mode", "weight_noise_bound_norm"),
    "module_dropout": ("module_dropout",),
    "schedule": ("lr_scheduler", "warmup_steps", "warmup_fraction", "lr_min_factor", "lr_cycles"),
}
# ---- release 3a: the Guide over the draft
GOALS = tuple(G.WIZARD_GOALS)
FOCUSES = tuple(G.CHARACTER_FOCUS)
# the keys a focus writes (guide.focus_settings, with the references it empties or gives back)
FOCUS_KEYS = ("probe_face_prompt", "probe_body_prompt", "crop_augment", "likeness_curriculum", "face_weight",
              "body_weight", "face_loss_weight", "body_loss_weight", "face_refs", "body_refs")
# the keys the Guide writes by itself (plan A3): its basics, the recommendations its set-up takes, every family's
# values and the focus's. Use on one of these makes it the app's again (it follows the next model switch); Use on any
# other key (an offer only: isolation, ...) makes it the owner's
AUTO_KEYS = frozenset(G.WIZARD_BASICS) | frozenset(G.WIZARD_AUTO) | frozenset(FOCUS_KEYS) | frozenset(
    k for keys in G.MODEL_WIZARD_AUTO.values() for k in keys)
# what a scan that arrives after the set-up applies (guide.Guide.scanned without Advanced: the draft has no Advanced
# switch, so it applies them, but only over the app's values)
LATE_SCAN_KEYS = ("steps", "resolutions", "look_warmup")
# the place of the Guide's set-up in app_values' replay (A5): never a form key
GUIDE_MARK = "\x00guide"
# the owner's keys (other than INPUT_KEYS) the set-up and the Identity preset read, replayed before them in app_values
GUIDE_INPUTS = ("datasets",)
# an extra's own settings (shown on the page once the extra is on): the schema keys that start with these prefixes
EXTRA_PREFIXES = {"resolution_step_up": ("step_up_",), "race": ("race_",), "isolation": ("isolation_",),
                  "reward_steps": ("reward_",), "selftrain": ("selftrain_",), "region_steer": ("region_steer_",),
                  "holdout_images": ("holdout_",), "attn_localize": ("attn_localize_",), "id_align": ("id_align_",),
                  "body_align": ("body_align_",), "likeness_lr_control": ("likeness_lr_",),
                  "id_loss_weight": ("id_loss_",)}


def empty_guide() -> dict:
    """The Guide's record of a draft that never used it (a fresh draft, a file of 4.87.0 or older, Reset)."""
    return {"goal": "character", "focus": "face_focus", "set_up": False, "focus_stash": {}, "extras_yes": None,
            "kinds": None, "model_auto": None}


def guide_record(raw) -> dict:
    """A saved Guide record as the draft reads it: each member that is not the shape it should be takes the empty
    record's (never a reason to set the file aside: the record only says what the Guide did). The Kinds' and the
    family values' records are checked again where they are put back (Guide.restore_kinds, restore_model_auto)."""
    out = empty_guide()
    if not isinstance(raw, dict):
        return out
    if raw.get("goal") in GOALS:
        out["goal"] = raw["goal"]
    if raw.get("focus") in FOCUSES:
        out["focus"] = raw["focus"]
    if isinstance(raw.get("set_up"), bool):
        out["set_up"] = raw["set_up"]
    stash = raw.get("focus_stash")
    if isinstance(stash, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in stash.items()):
        out["focus_stash"] = dict(stash)
    if raw.get("extras_yes") is None or isinstance(raw.get("extras_yes"), bool):
        out["extras_yes"] = raw.get("extras_yes")
    for key in ("kinds", "model_auto"):
        if isinstance(raw.get(key), dict):
            out[key] = copy.deepcopy(raw[key])
    return out


def gpu_totals(rows) -> tuple:
    """What of the GPU rows the recommendations read (each card's memory), as a value to compare and cache by."""
    return tuple(sorted(float(r.get("total") or 0) for r in rows or [] if isinstance(r, dict)))


def scan_key(data) -> tuple | None:
    """What of a dataset scan the recommendations read, as a value to compare and cache by."""
    if not isinstance(data, dict):
        return None
    return (data.get("folder"), data.get("images"), data.get("median_mp"), data.get("outliers"),
            json.dumps(json_safe(data.get("counts") or {}), sort_keys=True))


def same_folders(a, b) -> bool:
    """Two lists of dataset folders that name the same folders (the picker's own key: case and spelling of a path as
    Windows reads it, rules.DatasetsControl.key), in any order."""
    return {rules.DatasetsControl.key(p) for p in a or ()} == {rules.DatasetsControl.key(p) for p in b or ()}


def kinds_only(a, b) -> bool:
    """Two datasets lists (as served) that differ in no more than their rows' Kinds: what the Guide's goal Kinds
    change (Guide.apply_kind); whose the list is does not move with them."""
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return False
    return all(isinstance(x, dict) and isinstance(y, dict) and
               {k: v for k, v in x.items() if k != "kind"} == {k: v for k, v in y.items() if k != "kind"}
               for x, y in zip(a, b))


class DraftGuide(G.Guide):
    """The classic Wizard's value logic over the draft's form (guide.Guide), its write policy and messages the
    draft's (Draft._guide_may, Draft._guide_wrote, the request's notices). A set-up that switches the Identity preset
    on first settles whose each value is (Draft._checkpoint), as a PATCH that switches it on does, so the preset keeps
    the right record."""

    def __init__(self, draft: "Draft", form):
        super().__init__(form.w, form)
        self.draft = draft

    def may_write(self, key: str) -> bool:
        return self.draft._guide_may(key)

    def wrote(self, key: str) -> None:
        self.draft._guide_wrote(key)

    def notify(self, text: str, type: str = "info") -> None:  # noqa: A002 - the Guide's name for it
        self.draft._notify(text, type=type)

    def put(self, key: str, value) -> None:
        d = self.draft
        if (key == "preset_toggle" and value is True and not self.w[key].value and d._judging is not None
                and self.may_write(key)):
            d._checkpoint(d._judging, {}, set())
        super().put(key, value)

    def fill_refs(self) -> None:
        """New datasets and no references yet: the datasets become the references (webui.Wizard.fill_refs)."""
        if not self.set_up:
            return
        keys = [k for k in ("face_refs", "body_refs") if not (self.w[k].value or "").strip() and k in self.recs
                and self.recs[k][0]]
        self.apply(keys)


class _Quiet(logging.Filter):
    """Drops the "rulztrainer" logger's records made by a thread while it runs the draft's check: TrainConfig.validate
    logs its advice (Z-Image's timestep sampling ...) for a run's log, and a draft checks on every request."""

    def __init__(self):
        super().__init__()
        self.threads: set[int] = set()

    def filter(self, record) -> bool:
        return threading.get_ident() not in self.threads


_QUIET = _Quiet()
logging.getLogger("rulztrainer").addFilter(_QUIET)


def json_safe(value):
    """A value as JSON can hold it: tuples and sets as lists, dict keys as text, a number that is not finite as text
    (JSON has no NaN), anything else as its text."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    return str(value)


def _now_text(ctl) -> str:
    """What a control holds now, worded as its recommendation is (G._show: "0.25 MP" beside "0.25 MP, 0.5 MP, 1 MP");
    "" for a value that cannot be worded that way (the page then words the bare value itself)."""
    try:
        value = ctl.value
        return "none" if value is None else G._show(ctl, value)
    except Exception:  # noqa: BLE001 - only the wording: the offer stands without it
        return ""


def choices(ctl) -> list:
    options = ctl.options
    return list(options.keys()) if isinstance(options, dict) else list(options or [])


def among(value, options: list) -> bool:
    """`value` is one of `options` (True is not the choice 1, nor 1 the choice True)."""
    try:
        return any(o == value and isinstance(o, bool) == isinstance(value, bool) for o in options)
    except TypeError:
        return False


def same(a, b) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def typed_text(text: str) -> bool:
    """Text a person can type or paste into a text box: no C0 control character (code points 0 to 31) but tab, line
    feed and carriage return, which a box of several lines takes (the control spec does not tell the two kinds of box
    apart; a one-line box takes them too). NUL, which no path or name can hold, is the one that matters. No lone
    surrogate either (code points 0xD800 to 0xDFFF, which JSON's escapes can give): UTF-8 cannot hold one, so neither
    the draft file nor an answer could."""
    return all((ord(c) >= 32 or ord(c) in (9, 10, 13)) and not 0xD800 <= ord(c) <= 0xDFFF for c in text)


def rows_typed(rows: list, members: tuple | None = None) -> bool:
    """Whether every text of a row editor's rows is one a text box can hold (typed_text, for each text): of each row
    every key and every text value, inside lists too (a race row: its name, its settings' names and their texts), or
    only `members` (a Merge LoRAs row: its path). A value that is not text is not checked: the editor's setter turns
    it into text (an object into its repr, which escapes a control character)."""
    def texts(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from texts(item)

    for row in rows:
        items = row.items() if members is None else ((m, row.get(m)) for m in members)
        for key, value in items:
            if members is None and not typed_text(str(key)):
                return False
            if not all(typed_text(t) for t in texts(value)):
                return False
    return True


def rows_same(a, b) -> bool:
    """A row editor's value against another, each as the draft serves it (json_safe: a number that is not finite as
    its text, so a race row's nan equals the nan GET served): the same members with the same values, a number equal
    to the same number however written (16 and 16.0, as a browser cannot tell them apart), True not the number 1."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(rows_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(rows_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return same(a, b)


def rows_unchanged(ctl, value) -> bool:
    """Whether a row editor already holds `value`, judged as GET serves it (False when its rows cannot be read)."""
    try:
        held = ctl.value
    except ValueError:
        return False
    return rows_same(json_safe(held), json_safe(value))


def experts_only(a, b) -> bool:
    """Two Merge LoRAs lists (as served) that differ in no more than their rows' experts: what the family callback
    changes when the model leaves Wan 2.2 A14B."""
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return False
    return all(isinstance(x, dict) and isinstance(y, dict) and
               {k: v for k, v in x.items() if k != "expert"} == {k: v for k, v in y.items() if k != "expert"}
               for x, y in zip(a, b))


def finite_number(value) -> bool:
    """A number JSON can hold and a number box can show: not a bool, finite, and small enough for a float (a JSON
    integer of 310 digits is not)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def dataset_rows_problem(rows: list[dict]) -> str | None:
    """Why the picker's rows (as it keeps them) hold what a person could not give: text that cannot be typed, or a
    number that is not finite (a weight given as "inf" or "nan" text); None when they are fine."""
    for row in rows:
        for member, value in row.items():
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, str) and not typed_text(item):
                    return f"{member}: holds a control character"
                if isinstance(item, (int, float)) and not isinstance(item, bool) and not finite_number(item):
                    return f"{member}: not a finite number"
    return None


class BadPatch(ValueError):
    def __init__(self, message: str, keys: list[str] | None = None):
        super().__init__(message)
        self.message, self.keys = message, keys or []


class GuideRefused(ValueError):
    """A Guide request the draft does not take as it is (409 with `code`): nothing changed."""

    def __init__(self, code: str, message: str, keys: list[str] | None = None):
        super().__init__(message)
        self.code, self.message, self.keys = code, message, keys or []


class GuideFailed(RuntimeError):
    """A Guide request that raised while it wrote: the draft was put back (or reset to a fresh one); the message says
    which."""


class NoiseRefused(ValueError):
    """The noise check's one-off Start refused (hidden for the model, or no LoRA file listed): nothing started."""


def new_id() -> str:
    """A draft id: 16 hex digits, made when a draft starts from nothing."""
    return secrets.token_hex(8)


def driver_keys(form) -> list[str]:
    """The keys the engine has a rule wired to (the model, the source, turbo, the optimizer, fine-tune, Rank, the
    Identity preset ...), read from its wiring in the order it was made: the app's value of a key depends only on the
    owner's values of these (app_values)."""
    keys = set(form.w) | set(form.extras)
    out: list[str] = []
    for _role, wired in form.rules.wired:
        for key in wired:
            if key in keys and key not in out:
                out.append(key)
    return out


def _bad_engine(engine) -> str | None:
    if not isinstance(engine, dict):
        return "engine is not an object"
    for key in ("preset_snapshot", "prodigyplus_held"):
        if engine.get(key) is not None and not isinstance(engine[key], dict):
            return f"{key} is not an object"
    return None


def _keys_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(k, str) for k in value)


def _bad_kept(kept) -> str | None:
    """Why a version 2 file's `kept` is not what the draft reads, None when it is: an object whose "preset" is null or
    a list of keys, "model_source" and "turbo_mode" true or false, "preset_note" text, and "picks" (the datasets
    picker's history) an object of lists of row keys. Other members are left alone."""
    if not isinstance(kept, dict):
        return "kept is not an object"
    if kept.get("preset") is not None and not _keys_list(kept["preset"]):
        return "kept.preset is not a list of keys"
    for key in FLAG_KEYS:
        if key in kept and not isinstance(kept[key], bool):
            return f"kept.{key} is not true or false"
    if "preset_note" in kept and not isinstance(kept["preset_note"], str):
        return "kept.preset_note is not text"
    picks = kept.get("picks")
    if picks is not None and not (isinstance(picks, dict) and set(picks) <= set(PICK_MEMBERS)
                                  and all(_keys_list(v) for v in picks.values())):
        return "kept.picks is not the picker's history"
    return None


# the datasets picker's history kept with the draft (rules.PickHistory: the picks now, of the current run of picks,
# and of the run before it), as kept["picks"]
PICK_MEMBERS = {"now": "_now", "run": "_run", "gap_anchor": "_gap_anchor"}


def upgrade_controls(values: dict) -> dict:
    """Control values of an older version in this one's keys (a saved draft's form, a recipe): the one every_unit
    control (until 4.145.0) becomes each interval's own unit control, where the values do not hold that one already
    (TrainConfig.upgrade, which config files go through). A copy when anything changed."""
    from rulztrainer.config import TrainConfig
    return TrainConfig.upgrade(values) if isinstance(values, dict) else values


def upgrade_origins(origins):
    """The owner's keys of a saved draft in this version's keys: every_unit's owner owns each unit that replaced it."""
    if not isinstance(origins, list) or "every_unit" not in origins:
        return origins
    from rulztrainer.config import EVERY_KEYS
    out = [k for k in origins if k != "every_unit"]
    return out + [u for u in EVERY_KEYS.values() if u not in out]


def from_version_1(data: dict) -> dict:
    """A version 1 file (4.74.0 to 4.75.x) as a version 2 state, without its origins (rule 8 needs a fresh form:
    Draft._load works them out). Its engine state was kept at the top level; a file of 4.74.0 to 4.75.0 lacks the
    model rules' flags, one before 4.74.0's fix prodigyplus_held: what it lacks stays out (restore's own). The three
    controls this machine fills are dropped: a version 1 draft could not set them (it held the control spec's neutral
    cpu / auto), so this machine's own values stand."""
    engine = {"preset_snapshot": data.get("preset_snapshot")}
    for key in ("prodigyplus_held",) + FAMILY_FLAGS:
        if key in data:
            engine[key] = data[key]
    form = {k: v for k, v in data["form"].items() if k not in rules.DEVICE_KEYS}
    return {"rev": data["rev"], "form": form, "origins": None, "base": None, "base_source": None, "engine": engine,
            "kept": {}, "guide": None}


class Draft:
    """The settings draft: a headless classic form (`factory(notify=..., gpus=...)`), its id and rev, kept in `path`
    (None: memory only). get() and patch() return the bodies the API sends; replace() and undo() are the whole-draft
    replacement and its one Undo (stage 2's routes call them); app_values() the app's value of keys.

    `gpus` (Hooks.gpus, webui._gpus): this machine's GPUs, which the draft's device controls hold as a fresh classic
    page does; None: the control spec's neutral values. `hidden(key)`: whether the classic page hides the control for
    the draft's values now (rules.VISIBLE, through rules.form_visible): a PATCH set or reset of a hidden key is
    skipped, and the answer's fields[key].visible is its opposite."""

    def __init__(self, factory: Callable[..., Any], path=None, log: Callable[[str], None] | None = None,
                 gpus: Callable[[], list[str]] | None = None, link_clash: Callable[[str, str], str] | None = None,
                 gpu_stats: Callable[[], list] | None = None, scan: Callable[..., dict | None] | None = None,
                 run_names: Callable[[dict, str], list[dict]] | None = None):
        self.factory = factory
        # release 3b: the draft's side value `run_as` ({"mode": "one" | "seeds", "seeds": text}: not a setting, never in
        # the config) and the hook that names a run set's runs (Hooks.run_set_names; None: <job>_s<seed>)
        self._run_as: dict = dict(S.ONE)
        self.run_names = run_names
        # the Guide's inputs that are not settings (release 3a): this machine's GPU rows (Hooks.gpu_stats, nvidia-smi
        # through webui.gpu_stats_cached) and the dataset scan (webui.datasets_summary(paths, control_dirs)), both read
        # outside the draft's lock and kept in memory only (never in the file, Undo or a roll-back); None: no rows /
        # no scan (the recommendations then assume what the classic Wizard assumes without them)
        self.gpu_stats = gpu_stats
        self.scan = scan
        self._smi: list[dict] = []
        self._smi_applied = False  # a reading (even one with no GPU) has been put in: a later change is news
        self._data: dict | None = None  # the last scan
        self._data_paths: tuple | None = None  # the ticked folders it was made for
        self._guide_force = False  # the Guide writes whoever set the key (an explicit request: set-up, Use ...)
        self._guide_written: set[str] | None = None  # while set, each key the Guide wrote
        # webui.link_clash_message (Hooks.link_clash): the either-or note under transformer_link while both a link and
        # a file are set, added here and not in the shared engine (the classic page and the model rules stay as they are)
        self.link_clash = link_clash
        self.path = Path(path) if path is not None else None
        self.log = log or (lambda line: print(line, flush=True))
        self._smi_read = False  # (the GPU rows are read the first time the Guide needs them: opening the draft never
        # starts nvidia-smi; a draft restored set up reads them as it restores, see _restore_guide)
        self.gpus = gpus
        self.hidden: Callable[[str], bool] = self._table_hidden
        self.lock = threading.RLock()
        # the replace generation: moved by every whole-draft replacement (Load, upload, Reset, Run again, Continue,
        # Bring from the classic page, Undo) and every whole state put back (a roll-back, a fresh draft), whichever
        # method does it (_replace, _load). The id stays over a replacement, so check-link's pin (set_if_holds) asks
        # this number too: a check that began before a replacement writes nothing into the new settings.
        self.generation = 0
        self._id = ""
        self._rev = 0
        self.ident: tuple[str, int] = ("", 0)  # (id, rev) as one value: the live topic reads it without the lock
        self.form = None
        self._origins: set[str] = set()  # the keys whose value is the owner's ("Whose value")
        self._kept: dict = {}  # whose a value was before the engine took it: "preset" (the origins before the
        # Identity preset), "model_source" / "turbo_mode" (before a model rule moved them)
        self._base_source: dict | None = None  # {"source", "name"}: where the draft's settings came from
        self._undo: dict | None = None  # {"state", "rev", "what"}: the draft before the last whole replacement
        self._owner: int | None = None  # the thread whose request collects notices and errors now
        self._notices: list[dict] = []
        self._errors: list[str] = []
        # raised on a form for the app's values (never the request's): the last few, for a look in a debugger
        self._shadow_errors: collections.deque[str] = collections.deque(maxlen=20)
        self._shadowing = False
        self._app_cache: dict = {}  # app_values: (the replayed owner's drivers, the key left out) -> snapshot
        self.passes = 0  # the passes the last _by_value took (from-classic; a look in a test or a debugger)
        self._judging: dict | None = None  # a PATCH's bookkeeping while it applies (the preset switch's handler)
        self._values: dict = {}  # the last values served (snapshot keeps a value it cannot read right now)
        # conflicts_for: one worker at a time, the last answer with the (id, rev) it was worked out for, and a fresh
        # form's values (this machine's: never change while the process runs)
        self._conflict_lock = threading.Lock()
        self._conflict_kept: tuple | None = None
        self._conflict_defaults: dict | None = None
        self._sink = self._on_error
        with self._request():
            self._load()
            if self._errors:
                self.log(f"[new ui] the settings draft: {len(self._errors)} rule errors while loading: "
                         + "; ".join(self._errors))

    # ---- the id and the rev; `ident` is the pair the live topic reads (without the lock), published once, when the
    # outermost request ends (the draft's making is one): never an id of one draft with the rev of another, nor a draft
    # a failed change was rolled back from
    @property
    def id(self) -> str:
        return self._id

    @id.setter
    def id(self, value: str) -> None:
        self._id = value

    @property
    def rev(self) -> int:
        return self._rev

    @rev.setter
    def rev(self, value: int) -> None:
        self._rev = value

    # ---- requests: one at a time, and what each one raised
    @contextlib.contextmanager
    def _request(self):
        with self.lock:
            if self._owner == threading.get_ident():  # (already inside this thread's request)
                yield
                return
            self._notices, self._errors = [], []
            self._owner = threading.get_ident()
            rules.ERROR_SINKS.append(self._sink)
            try:
                yield
            finally:
                with contextlib.suppress(ValueError):
                    rules.ERROR_SINKS.remove(self._sink)
                self._owner = None
                self.ident = (self._id, self._rev)

    def _notify(self, message, **kwargs) -> None:
        self._notices.append({"type": kwargs.get("type"), "message": str(message)})

    def _on_error(self, error: BaseException) -> None:
        """rules.ERROR_SINKS: a handler that raised during this draft's request is reported with it (one raised on a
        form for the app's values is kept apart); one raised by another thread's form meanwhile goes where rules would
        send it without a sink."""
        text = f"{type(error).__name__}: {error}"
        if threading.get_ident() == self._owner:
            (self._shadow_errors if self._shadowing else self._errors).append(text)
        else:
            print(f"[rules] a change handler raised {text}", file=sys.stderr, flush=True)

    # ---- the form
    def _make_form(self, notify):
        kwargs = {"notify": notify}
        if self.gpus is not None:
            kwargs["gpus"] = list(self.gpus())
        return self.factory(**kwargs)

    def _new_form(self):
        form = self._make_form(self._notify)
        sinks: dict = {}

        def family_note(key: str):
            """The page's note under a setting the picked model does not take: a label the engine writes the reason
            into (rules.apply_family_support), here a Sink per key."""
            label = sinks.get(key)
            if label is None:
                label = sinks[key] = rules.Sink()
                form.family_notes.setdefault(key, []).append(label)
            return label

        form.family_note = family_note
        form.rules.apply_family_support(form.rules.target_family)  # again, so the default model's notes land here
        # Alpha follows Rank while lora_alpha is not the owner's (the classic page: while Advanced is off)
        form.rules.alpha_follows_rank = lambda: "lora_alpha" not in self._origins
        toggle = form.w.get("preset_toggle")
        if toggle is not None:  # (after the engine's own handler: the preset has been applied or taken back)
            toggle.on_value_change(lambda e, f=form: self._on_preset(f, e))
        picker, isolation = form.w.get("datasets"), form.w.get("isolation")
        if isinstance(picker, rules.DatasetsControl) and isolation is not None:
            # the page's own handler (build_page: the per-person probe prompts show with LoRA Isolation), which the
            # headless form leaves to its owner: the picker's flag is what fields["datasets"]["shows"] reads
            picker.set_probe_visible(bool(isolation.value))
            isolation.on_value_change(lambda e, p=picker: p.set_probe_visible(bool(e.value)))
        # the Guide over this form (release 3a), told of every load's end as the classic Wizard is: the loaded values
        # are the config's own (focus and family values read again, nothing applied)
        guide = DraftGuide(self, form)
        guide.smi, guide.data = list(self._smi), self._data
        form.draft_guide = guide
        form.load_end_listeners.append(guide.after_load)
        if isinstance(picker, rules.DatasetsControl):
            picker.user_listeners.append(guide.new_training)
        model = form.w.get("model_preset")
        if model is not None:  # (the classic Wizard's own model handler, at the same point: inside the switch, before
            # the engine's deferred jobs; only during a PATCH of this draft's form)
            model.on_value_change(lambda _e, f=form: self._on_model(f))
        return form

    def _on_model(self, form) -> None:
        if form is not self.form or self._judging is None or self._guide_force or not form.draft_guide.set_up:
            return
        g = form.draft_guide
        g.refresh()
        g.follow_model_auto()

    # ---- the Guide (release 3a)
    @property
    def guide(self) -> DraftGuide:
        return self.form.draft_guide

    def _guide_may(self, key: str) -> bool:
        """The Guide's write policy: the datasets' Kinds always (the Guide's own record keeps a Kind set by hand); on an
        explicit request every key; by itself only a key whose value is the app's ("follow unless I set it")."""
        return key == "datasets" or self._guide_force or key not in self._origins

    def _guide_wrote(self, key: str) -> None:
        if self._guide_written is not None and key != "datasets":
            self._guide_written.add(key)

    @contextlib.contextmanager
    def _guiding(self, force: bool):
        """The Guide writes in here: `force` for an explicit request; yields the set of keys it wrote."""
        was = (self._guide_force, self._guide_written)
        written: set[str] = set()
        self._guide_force, self._guide_written = force, written
        try:
            yield written
        finally:
            self._guide_force, self._guide_written = was

    def _guide_state(self, guide: DraftGuide | None = None) -> dict:
        """The Guide's record as the file keeps it (guide_record's shape)."""
        g = guide or self.guide
        return {"goal": g.goal, "focus": g.focus, "set_up": bool(g.set_up), "focus_stash": dict(g.focus_stash),
                "extras_yes": getattr(g, "extras_yes", None), "kinds": g.kind_state(),
                "model_auto": g.model_auto_state()}

    def _restore_guide(self, form, raw) -> None:
        """A saved Guide record onto the Guide of a form whose values are in (restore, Undo, a replacement from a
        state): goal, focus, the focus stash, the extras' answer, the set-up flag, then the Kinds' record and the
        family values' record, which restore_model_auto decides for the form as it is (not set up: fresh; set up and
        the record fits the form's family: it; else the family noted with nothing applied). Nothing is applied."""
        rec = guide_record(raw)
        g = form.draft_guide
        g.goal, g.focus = rec["goal"], rec["focus"]
        g.focus_stash = dict(rec["focus_stash"])
        if rec["extras_yes"] is not None:
            g.extras_yes = rec["extras_yes"]
        elif hasattr(g, "extras_yes"):
            del g.extras_yes
        g.set_up = rec["set_up"]
        g.restore_kinds(rec["kinds"])
        g.restore_model_auto(rec["model_auto"])
        g.focus_loads = getattr(form, "loads", 0)
        if g.set_up and not self._smi_read:  # (a set-up draft's app values depend on the rows: read them once)
            rows = self._read_gpus()
            if rows is not None:
                self._smi_applied = True
            self._smi = rows or self._smi
        g.smi, g.data = list(self._smi), self._data
        try:
            cfg = form.to_config()
            if cfg.preset == "identity":
                g.focus = G.character_focus(cfg)
            g.family = g.family_of(cfg)
            g.recs = g.recommend(cfg)
        except Exception:  # noqa: BLE001 - a form that gives no config, or one the recommendations cannot read (a
            return  # NUL in a file name: os.stat refuses it): no recommendations until it does; the draft still loads

    def _table_hidden(self, key: str) -> bool:
        """Draft.hidden: whether the classic page hides `key` for the values the form holds now (rules.VISIBLE)."""
        return not rules.form_visible(self.form, key)

    def _on_preset(self, form, e) -> None:
        """The Identity preset switch, after the engine's handler: switched on by a person, the record of whose each
        value was is kept with the snapshot the engine kept; switched off, it comes back with the values (rule 6). A
        sync of the switch (a load, a restore) does neither."""
        if form is not self.form or form.rules.preset_sync or self._judging is None:
            return
        if e.value and form.rules.preset_snapshot is not None:
            self._kept["preset"] = sorted(self._origins - {"preset_toggle"})
        elif not e.value and form.rules.preset_snapshot is not None and self._kept.get("preset") is not None:
            self._origins = set(self._kept["preset"])
            # (what the snapshot put back is whose it was: rule 3 compares with the values from here on)
            self._judging["baseline"] = json_safe(form.snapshot(self._values))
            self._judging["flags"] = self._flags(form)

    def _sync_notes(self, form) -> None:
        """Run the engine's three greying rules once, as the page does when it is built, so their labels (and the
        controls they grey out) follow the draft's values, not only the last change a handler saw."""
        form.rules.sync_alpha_scale()
        form.rules.sync_weight_noise()
        form.rules.sync_module_dropout()
        form.rules.sync_schedule()

    def _read_saved(self) -> dict | None:
        """The saved draft as a version 2 state (with "id", None for a version 1 file, whose "origins" are None
        too), None when there is none; raises ValueError for a file that cannot be used."""
        if self.path is None:
            return None
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as e:
            raise ValueError(f"cannot be read: {e}") from e
        try:
            data = json.loads(raw)
        except ValueError as e:
            raise ValueError(f"not JSON: {e}") from e
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] not in (1, VERSION):
            raise ValueError(f"not a version 1 or {VERSION} draft")
        rev = data.get("rev")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise ValueError(f"rev {rev!r} is not a whole number")
        if not isinstance(data.get("form"), dict):
            raise ValueError("no form")
        try:  # (a JSON escape of a lone surrogate reads, but no answer or file could hold it again)
            json.dumps(data, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError as e:
            raise ValueError(f"holds text that is not UTF-8 ({e})") from e
        if data["version"] == 1:
            bad = _bad_engine(data)
            if bad:
                raise ValueError(bad)
            data["form"] = rules.classic_recipe(upgrade_controls(data["form"]))
            return {"id": None, **from_version_1(data)}
        ident = data.get("id")
        if not isinstance(ident, str) or not ID_RE.fullmatch(ident):
            raise ValueError(f"id {ident!r} is not 16 hex digits")
        origins = data.get("origins")
        if not isinstance(origins, list) or not all(isinstance(k, str) for k in origins):
            raise ValueError("origins is not a list of keys")
        for key in ("base", "base_source"):
            if data.get(key) is not None and not isinstance(data[key], dict):
                raise ValueError(f"{key} is not an object")
        bad = _bad_engine(data.get("engine"))
        if bad:
            raise ValueError(bad)
        kept = data.get("kept", {})
        bad = _bad_kept(kept)
        if bad:
            raise ValueError(bad)
        if "preview_recipe" not in data["form"]:  # (saved before 5.32.0: "" is its own value, not the app's)
            origins = [*origins, "preview_recipe"]
        return {"id": ident, "rev": rev, "form": rules.classic_recipe(upgrade_controls(data["form"])),
                "origins": upgrade_origins(origins),
                "base": data.get("base"),
                "base_source": data.get("base_source"), "engine": data["engine"], "kept": kept,
                "guide": data.get("guide"),  # (absent before 4.88.0: not set up; guide_record reads any shape)
                "run_as": data.get("run_as")}  # (absent before release 3b: one run; clean_run_as reads any shape)

    def _set_aside(self, reason: str) -> None:
        bad = self.path.with_name(self.path.name + ".bad")
        try:
            os.replace(self.path, bad)
            where = f"moved to {bad.name}"
        except OSError as e:
            where = f"could not be moved aside ({e})"
        self.log(f"[new ui] the settings draft {self.path} {reason}: {where}; a fresh draft starts")

    def _changed_from_fresh(self, values: dict) -> list[str]:
        """Rule 8: the keys whose saved value differs from a fresh form's (a version 1 file's owner's values)."""
        fresh = json_safe(self._make_form(lambda *a, **k: None).snapshot())
        return sorted(k for k, v in values.items() if k in fresh and json_safe(v) != fresh[k])

    def _restore(self, form, data: dict) -> None:
        """Put a whole copy back into `form`: whose each value is first (rule 7: the Alpha rule reads it while Rank is
        restored), then the loaded config, the values, the engine's page state (with the Advanced state off) and the
        Identity preset's note, and the datasets picker's history after the values (their ticks are tracked as the
        program's: the saved history replaces what that left). A saved history whose `now` is not the ticks the
        restore left (a row this version could not put back, a file changed by hand) is dropped: the ticks stand."""
        self._origins = set(data.get("origins") or ())
        kept = dict(data.get("kept") or {})
        picks = kept.pop("picks", None)
        self._kept = kept
        self._base_source = data.get("base_source")
        engine = data.get("engine") or {}
        form.restore_base(data.get("base"))
        form.restore(rules.classic_recipe(data["form"]), explicit_arch=engine.get("explicit_arch"))
        page = {k: v for k, v in engine.items() if k != "advanced"}
        page["advanced"] = False
        form.rules.restore_page_state(page)
        note = self._kept.get("preset_note")
        if isinstance(note, str):
            form.rules.label("identity_preset").text = note
        form.rules.settle()
        picker = form.w.get("datasets")
        if isinstance(picks, dict) and isinstance(picker, rules.PickHistory) \
                and set(picks.get("now") or ()) == set(picker._picked()):
            for member, attr in PICK_MEMBERS.items():
                if member in picks:
                    setattr(picker, attr, set(picks[member]))
        self._restore_guide(form, data.get("guide"))  # (last: restore_model_auto reads the family of the form as put back)

    def _load(self, state: dict | None = None, fallback: bool = True) -> tuple[str, str | None] | None:
        """The saved draft, or a fresh form. Given `state` (a whole copy _state() made: a failed change's roll-back,
        Undo, a replacement), that state at the current id and rev instead of the file's: the file can be older (a save
        that failed) or absent. A draft that starts from nothing (no file, a file set aside) gets a new id; a version 1
        file gets one too, and is written as version 2 at once so the id holds.

        A given state that cannot be put back: with `fallback` False, ValueError (why), and the draft is as it was
        (its form, whose values, id and rev untouched); else a fresh draft (a new id, rev + 1 so every page fetches
        it, no Undo, saved so a restart does not bring back an older file), and the answer is (why, the reason the
        fresh draft could not be saved or None). None when nothing failed."""
        self.generation += 1  # (every whole state put in: a check that began before it never pins into it)
        data = None
        if state is not None:
            data = {**state, "id": self.id, "rev": self.rev}
        else:
            try:
                data = self._read_saved()
            except ValueError as e:
                self._set_aside(str(e))
        converted = data is not None and data.get("id") is None
        form = None
        why = None
        if data is not None:
            was = (self._origins, self._kept, self._base_source)
            try:
                if data.get("origins") is None:  # (a version 1 file: rule 8, before restore as rule 7 asks)
                    data["origins"] = self._changed_from_fresh(data["form"])
                form = self._new_form()
                self._restore(form, data)
                if converted:  # (rule 8 after the restore too: a value restore could not put back is not the owner's)
                    snap, saved = json_safe(form.snapshot()), data["form"]

                    def holds(k):
                        ctl = form.w.get(k, form.extras.get(k))
                        if isinstance(ctl, rules.DatasetsControl):
                            return self._holds(ctl, saved[k])
                        return snap.get(k) == json_safe(saved[k])

                    self._origins = {k for k in self._origins if k in saved and holds(k)}
                # (inside the try: a rule that raises here must leave whose values and the kept record as they were)
                self._sync_notes(form)
                form.rules.settle()
            except Exception as e:  # noqa: BLE001 - a file this version cannot take: aside, and a fresh draft
                why = f"{type(e).__name__}: {e}"
                if state is not None and not fallback:
                    self._origins, self._kept, self._base_source = was
                    raise ValueError(why) from e
                if state is None:
                    self._set_aside(f"cannot be restored ({why})")
                form, data, converted = None, None, False
        if form is None:
            self._origins, self._kept, self._base_source = set(), {}, None
            form = self._new_form()
            self._sync_notes(form)
            form.rules.settle()
        self.form = form
        self._values = {}
        self._app_cache = {}
        self._run_as = S.clean_run_as(data.get("run_as")) if data is not None else dict(S.ONE)
        if data is not None:
            self.id = data["id"] or new_id()
            self.rev = data["rev"]
        else:
            self.id = new_id()
            self.rev = self.rev + 1 if state is not None else 0
        if converted:
            failed = self._save(self._state())
            if failed:
                self.log(f"[new ui] the settings draft could not be saved as version {VERSION}: {failed}")
        if state is not None and data is None:  # (a state that could not be put back: a fresh draft)
            self._undo = None
            failed = self._save(self._state())
            if failed:
                self.log(f"[new ui] the settings draft could not be saved: {failed}")
            self.log(f"[new ui] the settings draft was reset to a fresh draft: the state before could not be put "
                     f"back ({why})")
            return why or "", failed
        return None

    def _flags(self, form) -> dict:
        engine = form.rules
        return {k: bool(getattr(engine, flag, False)) for k, flag in FLAG_KEYS.items()}

    def _state(self) -> dict:
        """A whole copy of the draft, as the file keeps it: the form's snapshot, whose each value is, the loaded config
        and where it came from, the engine's page state without the Advanced state (the settings from before the
        Identity preset, the values prodigyplus holds while it locks their boxes, the wizard's Save as path, what the
        model rules set by themselves: FAMILY_FLAGS), and what the draft keeps of whose values the engine took
        (`kept`, with the Identity preset's note)."""
        values = self.form.snapshot(self._values)
        self._values = values
        engine = {k: v for k, v in self.form.rules.page_state().items() if k != "advanced"}
        note = str(getattr(self.form.rules.labels.get("identity_preset"), "text", "") or "")
        kept = {**{k: v for k, v in self._kept.items() if k != "preset_note"}, **({"preset_note": note} if note else {})}
        picker = self.form.w.get("datasets")
        if isinstance(picker, rules.PickHistory):  # (the draft's own: the classic page's saved state has none)
            kept["picks"] = {member: sorted(getattr(picker, attr)) for member, attr in PICK_MEMBERS.items()}
        return json_safe({"form": values, "origins": sorted(self._origins), "base": self.form.base_state(),
                          "base_source": self._base_source, "engine": engine, "kept": kept,
                          "guide": self._guide_state(), "run_as": dict(self._run_as)})

    def _save(self, state: dict) -> str | None:
        """Write the file whole or not at all; the reason when it could not be written."""
        if self.path is None:
            return None
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps({"version": VERSION, "id": self.id, "rev": self.rev, **state}, indent=1,
                                      ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
            return None
        except (OSError, ValueError) as e:  # (ValueError: UnicodeEncodeError, text UTF-8 cannot hold)
            with contextlib.suppress(OSError):
                tmp.unlink()
            return f"{type(e).__name__}: {e}"

    # ---- the body GET answers
    def keys(self) -> list[str]:
        return list(self.form.w) + list(self.form.extras)

    def control(self, key: str):
        return self.form.w[key] if key in self.form.w else self.form.extras[key]

    def _block_count(self) -> int | None:
        """How many blocks the model the form names has (rules.family_blocks through the engine's n_blocks: the
        preset, a custom path's name and the effective family), None when it cannot be told now."""
        try:
            return int(self.form.rules.n_blocks())
        except Exception:  # noqa: BLE001 - a half-filled form: the page shows the text box alone
            return None

    def _notes(self) -> dict[str, str]:
        """The reason texts the engine holds: the picked model's note under a setting it does not take, the greying
        rules' labels, the prodigyplus locks (the classic page's note under Optimizer, on the three boxes it locks
        while it holds them), Split the region sweeps while Region sweeps on the second GPU is off, and the Identity
        preset's status note (on preset_toggle)."""
        out: dict[str, list[str]] = {}

        def add(key: str, text: str) -> None:
            if text and text not in out.setdefault(key, []):
                out[key].append(text)

        for key, labels in self.form.family_notes.items():
            for label in labels:
                add(key, str(getattr(label, "text", "") or ""))
        for role, keys in NOTE_ROLES.items():
            label = self.form.rules.labels.get(role)
            text = str(getattr(label, "text", "") or "") if label is not None else ""
            for key in keys if text else ():
                add(key, text)
        if self.form.rules.prodigyplus_held:
            for key in rules.PRODIGYPLUS_LOCKS:
                add(key, rules.PRODIGYPLUS_NOTE)
        sweep = self.form.w.get("sweep_async")
        if sweep is not None and "sweep_split" in self.form.w and not sweep.value:
            add("sweep_split", rules.SWEEP_SPLIT_NOTE)
        preset = self.form.rules.labels.get("identity_preset")
        add("preset_toggle", str(getattr(preset, "text", "") or "") if preset is not None else "")
        if self.link_clash is not None and "transformer_link" in self.form.w and "transformer_file" in self.form.w:
            try:
                add("transformer_link", self.link_clash(str(self.form.w["transformer_link"].value or ""),
                                                        str(self.form.w["transformer_file"].value or "")) or "")
            except Exception as e:  # noqa: BLE001 - only a note: a hook that broke is reported with the request
                self._errors.append(f"The link note could not be worked out: {type(e).__name__}: {e}")
        return {k: "\n".join(v) for k, v in out.items() if v}

    @staticmethod
    def _issue(cfg, message: str) -> dict:
        """An issue, with the setting it is about when the check that raised it was a model's table (capabilities.py:
        the run-start check names the field). Never raises: the address is only a help (a family that cannot be
        worked out, say from a file name the disk refuses, leaves the message alone)."""
        try:
            for family, keys in ((cfg.arch_name, capabilities.FRAME_KEYS), (cfg.family, None)):
                try:
                    found = capabilities.violations(family(), cfg, keys=keys)
                except Exception:  # noqa: BLE001 - only a better address for the message
                    continue
                for field, text in found.items():
                    if text == message:
                        from . import schema

                        key = schema.form_key_of(field)
                        return {"field": field, **({"key": key} if key else {}), "message": message}
        except Exception:  # noqa: BLE001 - (as above)
            pass
        return {"message": message}

    def _read_config(self) -> tuple[dict | None, Any]:
        """Under the lock: (the config, then either the issues already known or a copy of the config for the run's own
        check). What the classic page refuses on Save and Start (to_config: "A setting is invalid") is the one issue."""
        self._cfg_read = None
        try:
            cfg = self.form.to_config()
        except Exception as e:  # noqa: BLE001 - the form holds what to_config refuses: an issue
            text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
            return None, [{"message": f"A setting is invalid: {text}"}]
        self._cfg_read = cfg  # (the answer's Guide part reads it: _guide_answer)
        try:
            config = json_safe(cfg.to_dict())
            check = copy.deepcopy(cfg)
        except Exception as e:  # noqa: BLE001 - (a config that cannot be read back is still an answer)
            return None, [{"message": f"The settings could not be read ({type(e).__name__}: {e})"}]
        return config, check

    @classmethod
    def _issues(cls, pending) -> list[dict]:
        """After the lock is released: the trainer's own first checks (runplan.first_checks: an edit run's and Wan 2.2
        A14B's settings and refusals, then TrainConfig.validate, which includes a race's and resolves the dataset
        paths) on the copy _read_config made. Never raises: whatever goes wrong while checking is an issue, so an
        answer always comes."""
        if isinstance(pending, list):
            return pending
        from rulztrainer import runplan

        _QUIET.threads.add(threading.get_ident())
        try:
            runplan.first_checks(pending, wait=False)  # (a page event waits: no model build is waited for)
        except (TypeError, ValueError) as e:
            return [cls._issue(pending, str(e))]
        except Exception as e:  # noqa: BLE001 - a check that broke is still a reason the run would not start
            return [{"message": f"{type(e).__name__}: {e}"}]
        finally:
            _QUIET.threads.discard(threading.get_ident())
        return []

    def _check(self) -> tuple[dict | None, list[dict]]:
        """(the config, the issues) in one go (a caller that holds the lock anyway)."""
        config, pending = self._read_config()
        return config, self._issues(pending)

    def _body(self) -> tuple[dict, Any]:
        """Under the lock: the answer without its issues, and what _issues() works them out from once the lock is
        released (_finish)."""
        config, pending = self._read_config()  # (first: to_config may notify)
        values = self.form.snapshot(self._values)
        self._values = values
        notes = self._notes()
        if self.hidden == self._table_hidden:  # (the table on the values just read, its family worked out once)
            effective = self.form.rules.effective_family()
            family = rules.visibility_family(values, effective)

            def shown(k):
                return rules.visible(k, values, effective, family)
        else:
            def shown(k):
                return not self.hidden(k)
        fields = {}
        for key in self.keys():
            ctl = self.control(key)
            item: dict = {"enabled": bool(getattr(ctl, "enabled", True)), "visible": shown(key),
                          "yours": key in self._origins}
            if isinstance(ctl, rules.DatasetsControl):  # which of each row's fields the page's picker shows
                item["shows"] = {"edit": bool(ctl.edit_visible), "probe": bool(ctl.probe_visible)}
            elif isinstance(ctl, rules.MergeRowsControl):  # the expert choice: Wan 2.2 A14B's only (set_family)
                item["shows"] = {"expert": bool(ctl.a14b)}
            elif isinstance(ctl, rules.RaceRowsControl):  # each row's check, the classic editor's text under it
                item["checks"] = ctl.checks
            if key in STATE_LABELS:  # a label that follows the form's state, where it differs from the schema's
                label = STATE_LABELS[key](self.form.rules.effective_family())
                if label != spec_labels().get(key):
                    item["label"] = label
            options = getattr(ctl, "options", None)
            if options is not None and getattr(ctl, "kind", None) in rules.CHOICE_KINDS:
                pairs = options.items() if isinstance(options, dict) else ((o, o) for o in options)
                item["options"] = [[json_safe(v), str(label)] for v, label in pairs]
            if key == "lora_blocks":  # the block boxes' count: the model's blocks (the classic page's n_blocks)
                count = self._block_count()
                if count:
                    item["blocks"] = count
            if key in FOLLOWS:
                item["follows"] = FOLLOWS[key]
            if key in notes:
                item["note"] = notes[key]
            fields[key] = item
        undo = {"what": self._undo["what"], "rev": self._undo["rev"]} if self._undo is not None else None
        guide, offers = self._guide_answer(getattr(self, "_cfg_read", None), shown)
        # (release 3b: the run_as keys beside the form's, on a copy: self._values stays the form's own snapshot)
        side_values, side_fields = self._run_as_fields()
        fields.update(side_fields)
        body = {"version": VERSION, "id": self.id, "rev": self.rev, "values": {**json_safe(values), **side_values},
                "fields": fields,
                "config": config, "issues": [], "base": json_safe(self._base_source), "undo": undo,
                "guide": guide, "offers": offers, "notices": list(self._notices), "errors": list(self._errors),
                "run_as": dict(self._run_as), "run_set": {"count": 0, "runs": []}}
        return body, pending

    def _guide_answer(self, cfg, shown: Callable[[str], bool]) -> tuple[dict, list]:
        """The answer's `guide` and `offers` (release 3a): the Guide's state, each extra's place on the page, and the
        recommendations for the draft as it is (guide.wizard_recommendations with the Guide's goal, GPU rows, scan and
        focus; worked out here, so they are current on every answer without changing anything). An offer is
        {"key", "value", "text", "reason", "applied", "auto", "visible"}: `applied` when the control holds the value
        (guide._same, the classic row's test), `auto` when the Guide writes that key by itself (AUTO_KEYS: Use then
        makes it the app's), `text` the classic row's words for the value. No offers while the form gives no config."""
        g = self.guide
        offers: list[dict] = []
        focus = g.focus
        family = g.family
        if cfg is not None:
            try:
                family = g.family_of(cfg)
            except Exception:  # noqa: BLE001 - the Guide's last family
                pass
            if cfg.preset == "identity":
                focus = G.character_focus(cfg)
            try:
                recs = G.wizard_recommendations(cfg, g.goal, g.smi, g.data, focus)
            except Exception as e:  # noqa: BLE001 - only the offers: the draft answers without them
                self._errors.append(f"The recommendations could not be worked out: {type(e).__name__}: {e}")
                recs = {}
            keys = set(self.keys())
            for key, (value, reason) in recs.items():
                if key not in keys:
                    continue
                ctl = self.control(key)
                offers.append({"key": key, "value": json_safe(value), "text": G._show(ctl, value),
                               "now": _now_text(ctl),
                               "reason": f"{reason[:1].upper()}{reason[1:]}." if reason else "",
                               "applied": G._same(ctl.value, value), "auto": key in AUTO_KEYS,
                               "visible": shown(key)})
        extras = {}
        for ex in G.EXPERIMENTS:
            key = ex["key"]
            if key not in self.form.w:
                continue
            try:
                when = ex.get("when")
                ok = when is None or bool(when(g))
                if ex["group"] in G.LIKENESS_GROUPS:
                    ok = ok and g.is_character()
                on = g.experiment_on(ex)
            except Exception:  # noqa: BLE001 - a predicate that cannot read the form now: shown, off
                ok, on = True, False
            extras[key] = {"shown": ok and shown(key), "on": bool(on), "off": json_safe(g.experiment_off(ex))}
        yes = getattr(g, "extras_yes", None)
        model_auto = g.model_auto_state()
        guide = {"goal": g.goal, "focus": focus, "set_up": bool(g.set_up), "extras_yes": yes,
                 # (not answered yet: the classic Extras page shows Yes when an extra is already on, a loaded config)
                 "extras_open": yes if yes is not None else any(e["on"] for e in extras.values()),
                 # (the family of the config served, not the Guide's last refresh: a fresh draft and one brought in
                 # answer alike)
                 "family": family,
                 "model_auto": json_safe(model_auto), "extras": extras,
                 "gpus": [json_safe({k: r.get(k) for k in ("index", "name", "total")}) for r in g.smi],
                 "scan": None if g.data is None else json_safe({k: g.data.get(k) for k in
                                                               ("images", "captioned", "median_mp", "outliers",
                                                                "missing")})}
        return guide, offers

    def _finish(self, body: dict, pending) -> dict:
        body["issues"] = self._issues(pending)
        # (after the lock: the names read the queue; never raises)
        body["run_set"] = S.run_set_view(body.get("config"), body.get("run_as") or S.ONE, self.run_names)
        return body

    def get(self) -> dict:
        with self._request():
            body, pending = self._body()
        return self._finish(body, pending)

    # ---- the app's value of a key
    def app_values(self, keys) -> dict:
        """The app's value of each key (what `reset` puts back; stage 2's summary shows it as "the app would use"):
        the value it holds on a second form that never reaches the draft, a fresh one with this machine's devices and
        the draft's loaded model type (explicit_arch: in force there exactly when it is in the draft), onto which the
        owner's values are replayed: first those of the rules' inputs (INPUT_KEYS in the page's order, then
        GUIDE_INPUTS), then the Identity preset (its recipe would replace what the owner set after it), then the other
        driver keys (driver_keys: the engine's wiring) in the PATCH order. One such form serves every key that is
        neither; a driver or an input gets its own without that key. Cached by what is replayed and the model type (so
        per rev and over revs that leave them alone). Notices and handler errors of these forms never reach the
        request."""
        keys = list(keys)
        with self._request():
            drivers = driver_keys(self.form)
            values = self.form.snapshot(self._values)
            page = {k: i for i, k in enumerate(spec_order())}
            inputs = sorted((k for k in INPUT_KEYS if k in self._origins and k not in drivers),
                            key=lambda k: (page.get(k, len(page)), k))
            preset = ["preset_toggle"] if "preset_toggle" in drivers and "preset_toggle" in self._origins else []
            rest = self._order({k: None for k in drivers if k in self._origins and k != "preset_toggle"})
            replay = [(k, json_safe(values.get(k))) for k in inputs]
            g = self.guide
            if g.set_up:  # (plan A5: the app's value of a set-up draft is the Guide's set-up for its goal and focus,
                # on the owner's model; the model-selecting drivers first, then the set-up, then the preset and the rest)
                # (and what else the set-up reads of the owner's: the datasets, a driver, for the references it fills
                # and the goal's Kinds)
                selecting = [k for k in rest if k in G.Guide.MODEL_SELECTING or k in FIRST_KEYS[:4]
                             or k in GUIDE_INPUTS]
                rest = [k for k in rest if k not in selecting]
                selecting += [k for k in GUIDE_INPUTS if k in self._origins and k not in drivers]
                replay += [(k, json_safe(values.get(k))) for k in selecting]
                replay.append((GUIDE_MARK, [g.goal, g.focus, list(gpu_totals(self._smi)),
                                            json.dumps(scan_key(self._data))]))
            else:  # (the Identity preset reads the datasets too: a trigger word of their own, in its probe prompts)
                replay += [(k, json_safe(values.get(k))) for k in rest if k in GUIDE_INPUTS]
                rest = [k for k in rest if k not in GUIDE_INPUTS]
            replay += [(k, json_safe(values.get(k))) for k in preset + rest]
            arch = self.form.rules.explicit_arch
            out = {}
            for key in keys:
                skip = key if key in drivers or key in INPUT_KEYS or key in GUIDE_INPUTS else None
                snap = self._shadow(replay, values, skip, arch)
                out[key] = snap.get(key)
            return out

    def _shadow(self, replay: list, values: dict, skip: str | None, arch=None) -> dict:
        fingerprint = (json.dumps(replay, sort_keys=True), skip, json.dumps(json_safe(arch)))
        found = self._app_cache.get(fingerprint)
        if found is not None:
            return found
        self._shadowing = True
        try:
            form = self._make_form(lambda *a, **k: None)
            form.rules.explicit_arch = tuple(arch) if arch else None
            done: set[str] = set()
            form.rules.alpha_follows_rank = lambda: "lora_alpha" not in done
            for key, _plain in replay:
                if key == skip:
                    continue
                if key == GUIDE_MARK:
                    self._shadow_guide(form, _plain[0], _plain[1], done)
                    continue
                ctl = form.w[key] if key in form.w else form.extras[key]
                try:
                    ctl.value = copy.deepcopy(values.get(key))
                except Exception:  # noqa: BLE001 - a value this form cannot take now: the app's stays
                    continue
                done.add(key)
            form.rules.settle()
            snap = json_safe(form.snapshot())
        finally:
            self._shadowing = False
        if len(self._app_cache) > 64:
            self._app_cache.clear()
        self._app_cache[fingerprint] = snap
        return snap

    def _shadow_guide(self, form, goal: str, focus: str, done: set) -> None:
        """A5 on a form for the app's values: the Guide's first set-up for `goal` (the classic Guide, writing every
        key), with this process's GPU rows and scan, then `focus` for a character; the keys it wrote count as set for
        the Alpha rule as the owner's do not (Alpha follows Rank there as in the set-up)."""
        sg = G.Guide(form.w, form)
        sg.smi, sg.data = list(self._smi), self._data
        form.load_end_listeners.append(sg.after_load)
        sg.goal = goal if goal in GOALS else "character"
        sg.set_up_identity()
        if sg.goal == "character" and focus in FOCUSES and focus != sg.focus:
            sg.set_focus(focus)
        form.load_end_listeners.remove(sg.after_load)

    # ---- PATCH
    def _parse(self, body) -> tuple[str, int, dict, list, dict, list]:
        shape = 'The body is {"id": <the draft\'s id>, "rev": <its rev>, "set"?: {<key>: <value>, ...}, "reset"?: [<key>, ...]}.'
        if not isinstance(body, dict) or set(body) - {"id", "rev", "set", "reset"}:
            raise BadPatch(shape)
        ident, rev = body.get("id"), body.get("rev")
        changes, resets = body.get("set", {}), body.get("reset", [])
        if not isinstance(ident, str):
            raise BadPatch("id is the id of the draft the change was made on (text).")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise BadPatch("rev is the rev of the draft the change was made on (a whole number, 0 or more).")
        if not isinstance(changes, dict):
            raise BadPatch('set is an object: {<key>: <value>, ...}.')
        if not isinstance(resets, list) or not all(isinstance(k, str) for k in resets):
            raise BadPatch("reset is a list of keys.")
        both = sorted(set(changes) & set(resets))
        if both:
            raise BadPatch(f"Nothing was changed: a key is in both set and reset: {', '.join(both)}.", both)
        # (release 3b: the run_as keys go their own way, before the form's keys are checked)
        side_set = {k: changes[k] for k in RUN_AS_KEYS if k in changes}
        side_reset = [k for k in RUN_AS_KEYS if k in resets]
        changes = {k: v for k, v in changes.items() if k not in RUN_AS_KEYS}
        resets = [k for k in resets if k not in RUN_AS_KEYS]
        known = set(self.keys())
        asked = list(changes) + [k for k in resets if k not in changes]
        unknown = sorted({k for k in asked if k not in known})
        refused = sorted({k for k in asked if k in NOT_TAKEN})
        if unknown or refused:
            parts = ([f"not settings of the draft: {', '.join(unknown)}"] if unknown else []) + (
                [f"not taken by a PATCH: {', '.join(refused)} (see the contract)"] if refused else [])
            raise BadPatch("Nothing was changed: " + "; ".join(parts) + ".", unknown + refused)
        return ident, rev, changes, list(dict.fromkeys(resets)), side_set, side_reset

    @staticmethod
    def _run_as_refusal(key: str, value) -> str | None:
        """Why a run_as key cannot hold this value (as _refusal says it for a control), or None. The seeds text is
        never refused for what it says (a text box holds any text: the field's note and the summary's issue say
        whether it parses), only for what the draft could not keep: not text, a control character, too long."""
        if key == "run_as_mode":
            return None if isinstance(value, str) and value in S.MODES else "not one of its choices"
        if not isinstance(value, str):
            return "not text"
        if not typed_text(value):
            return "holds a control character a text box cannot take"
        if len(value) > S.SEEDS_TEXT_MAX:
            return f"longer than {S.SEEDS_TEXT_MAX} characters"
        return None

    def _apply_run_as(self, side_set: dict, side_reset: list, skipped: list) -> None:
        """The run_as keys of a PATCH, onto the draft's run_as (_commit then makes the rev: one with the rest)."""
        run_as = dict(self._run_as)
        for key in RUN_AS_KEYS:
            if key in side_reset:
                value = RUN_AS_KEYS[key][0]
            elif key in side_set:
                value = side_set[key]
                why = self._run_as_refusal(key, value)
                if why is not None:
                    skipped.append({"key": key, "reason": why})
                    continue
            else:
                continue
            run_as["mode" if key == "run_as_mode" else "seeds"] = value
        self._run_as = S.clean_run_as(run_as)

    def _run_as_fields(self) -> tuple[dict, dict]:
        """(values, fields) of the run_as keys for the answer: bound by the page like any control. The seeds box's
        note is the parser's message while Several seeds holds text that does not parse."""
        mode, text = self._run_as["mode"], self._run_as["seeds"]
        values = {"run_as_mode": mode, "run_as_seeds": text}
        fields = {}
        for key, (default, label) in RUN_AS_KEYS.items():
            fields[key] = {"enabled": True, "visible": True, "yours": values[key] != default, "label": label}
        fields["run_as_mode"]["options"] = [["one", "One run"], ["seeds", "Several seeds"]]
        if mode == "seeds":
            try:
                S.parse_again_seeds(text)
            except ValueError as e:
                fields["run_as_seeds"]["note"] = str(e)
        return values, fields

    def _order(self, changes: dict) -> list[str]:
        page = {k: i for i, k in enumerate(spec_order())}
        first = [k for k in FIRST_KEYS if k in changes]
        rest = sorted((k for k in changes if k not in FIRST_KEYS), key=lambda k: (page.get(k, len(page)), k))
        return first + rest

    def _refusal(self, key: str, ctl, value) -> tuple[str | None, Any]:
        """(why a person could not give this value on the page right now, or None; the value as the page would set
        it). Checked before the value is set: a number box stores text before it refuses it."""
        if not getattr(ctl, "enabled", True):
            return "greyed out", None
        if isinstance(ctl, rules.DatasetsControl):
            if not isinstance(value, list) or not all(
                    isinstance(d, dict) and isinstance(d.get("path"), str) and d["path"].strip() for d in value):
                return "not a list of datasets (each an object with a path)", None
            bad = dataset_rows_problem(value)  # (text first: the picker turns what it is given into text)
            if bad is None:
                scratch = rules.DatasetsControl()
                try:
                    scratch.value = value
                except (TypeError, ValueError, OverflowError) as e:  # (OverflowError: int() of an infinite number)
                    return f"not a dataset list the picker holds: {e}", None
                bad = dataset_rows_problem(scratch.value)  # (numbers as it parsed them: "inf" text is a float now)
            if bad is not None:
                return f"not a dataset list the picker holds: {bad}", None
            return None, scratch.value  # (as the picker keeps it: the value to compare with afterwards)
        if isinstance(ctl, (rules.RaceRowsControl, rules.MergeRowsControl)):
            return self._rows_refusal(ctl, value)
        kind = getattr(ctl, "kind", None)
        if kind in ("checkbox", "switch"):
            if not isinstance(value, bool):
                return "not on or off (true or false)", None
        elif kind == "number":
            if value is None:  # an emptied box
                return None, None
            if not finite_number(value):
                return "not a number", None
            value = float(value)  # what the browser sends
        elif kind == "input":
            if not isinstance(value, str):
                return "not text", None
            if not typed_text(value):
                return "holds a control character a text box cannot take", None
        if kind in rules.CHOICE_KINDS:
            options = choices(ctl)
            if ctl.multiple or isinstance(ctl.value, list):
                if not isinstance(value, list) or not all(among(v, options) for v in value):
                    return "not among its choices", None
            elif not among(value, options):
                return "not one of its choices", None
        if key == "model_source" and value == rules.FILE_SOURCE \
                and not rules.single_file_source_allowed(self.form.rules.effective_family()):
            return "hidden for this model: it reads Hugging Face only", None
        return None, value

    @staticmethod
    def _rows_refusal(ctl, value) -> tuple[str | None, Any]:
        """A row editor's rows (ROW_KEYS): refused only when the editor could not hold them: not a list of objects; a
        text a text box cannot take (rows_typed: a race row's name, setting names and texts, a Merge LoRAs row's
        path); rows the editor's setter refuses or whose read-back raises (a race row's setting name holding ","
        cannot be read back: the reason is the editor's own check, "Cannot read this: ..."). Tried on a copy of the
        editor, so the draft's never holds rows it cannot read. Anything else is taken as the setter takes it (as a
        Load sets the rows), and what the editor gives back otherwise is `overridden`."""
        race_rows = isinstance(ctl, rules.RaceRowsControl)
        if not isinstance(value, list) or not all(isinstance(r, dict) for r in value):
            return "not a list of rows (each an object)", None
        if not rows_typed(value, None if race_rows else ("path",)):
            return "holds a control character a text box cannot take", None
        scratch = type(ctl)()
        try:
            scratch.value = copy.deepcopy(value)
            scratch.value  # noqa: B018 - the read-back, which raises for a row the editor cannot read
        except Exception as e:  # noqa: BLE001 - whatever the editor's setter or read-back raises refuses the rows
            if race_rows:
                from rulztrainer import race

                for _name, text in scratch.rows:
                    check, readable = race.row_check(text)
                    if not readable:
                        return check, None
            return f"not rows the editor holds: {type(e).__name__}: {e}", None
        return None, value

    @staticmethod
    def _apply(ctl, value) -> None:
        """A person's change: the datasets list as a person's clicks (a dataset ticked that starts a new training
        clears the last run's subject settings), any other control's value set (its rules run)."""
        if isinstance(ctl, rules.DatasetsControl):
            ctl.person_set(value)
        else:
            ctl.value = value

    def _reset_value(self, key: str) -> tuple[bool, Any]:
        """(found, the value a reset of `key` puts back): the followed key's value for a key with `follows` (Alpha:
        Rank's), else the app's value."""
        follows = FOLLOWS.get(key)
        if follows is not None:
            value = self.control(follows).value
            if finite_number(value) and value:
                return True, float(value)
        return True, self.app_values([key])[key]

    @staticmethod
    def _holds(ctl, asked) -> bool:
        """Whether a `set` key's control holds what was asked, as the control keeps it: the datasets picker the same
        rows (its own order and spelling of the same folders, which `overridden` lists, count as what was asked)."""
        if isinstance(ctl, rules.DatasetsControl) and isinstance(asked, list):
            def rows(entries):
                return sorted((ctl.key(d["path"]), json.dumps({k: v for k, v in d.items() if k != "path"},
                                                              sort_keys=True, default=str))
                              for d in entries if isinstance(d, dict) and d.get("path"))
            return rows(ctl.value) == rows(asked)
        return Draft._as_asked(ctl, asked)

    @staticmethod
    def _as_asked(ctl, asked) -> bool:
        """Whether a control holds exactly what was asked (`overridden` lists a `set` key that does not): a row
        editor's rows judged as the draft serves them (rows_same: GET's own value PATCHed back is a no-op), any other
        control's value as it is."""
        if isinstance(ctl, (rules.RaceRowsControl, rules.MergeRowsControl)):
            return rows_same(json_safe(ctl.value), json_safe(asked))
        return same(ctl.value, asked)

    def _judge(self, before: dict, judging: dict, asked: dict, resets: set) -> None:
        """Rule 3, after the request has applied and settled: a key a rule changed without being asked becomes the
        app's; a `set` key that holds what was asked (as its control keeps it) stays the owner's, one that does not is
        the app's; a reset key is the app's. Not judged by a change: a box prodigyplus locks while the engine still
        holds the owner's value for it, or that ends at the value the engine held for it (the owner's given back); and
        a value a model rule gives back on leaving a model (whose it was before the rule took it comes back: the
        owner's only when the owner's value was the one the rule took, and not after a reset)."""
        baseline = judging["baseline"]
        after = json_safe(self.form.snapshot(self._values))
        flags_before, flags_after = judging["flags"], self._flags(self.form)
        held_before, held_after = judging["held"], self.form.rules.prodigyplus_held
        for key in self.keys():
            if key in resets:
                self._origins.discard(key)
                if key in FLAG_KEYS and flags_after[key]:
                    self._kept[key] = False  # (what a model rule gives back after a reset is the app's)
                continue
            if key in asked:
                if self._holds(self.control(key), asked[key]):
                    self._origins.add(key)
                else:
                    self._origins.discard(key)
                continue
            if after.get(key) == baseline.get(key):
                continue
            if key == "merge_loras" and experts_only(after.get(key), baseline.get(key)):
                continue  # (a family change put the experts to "both": whose the rows are does not move)
            if key == "datasets" and kinds_only(after.get(key), baseline.get(key)):
                continue  # (the Guide's goal Kinds: whose the list is does not move; its own record keeps the Kinds)
            if key in rules.PRODIGYPLUS_LOCKS and (
                    key in held_after or (key in held_before and after.get(key) == json_safe(held_before[key]))):
                continue
            if key in FLAG_KEYS and flags_before[key] and not flags_after[key] and self._kept.get(key) is not None:
                (self._origins.add if self._kept[key] else self._origins.discard)(key)
                continue
            if key in FLAG_KEYS and not flags_before[key] and flags_after[key]:
                # whose it was before the rule took it: the owner's only when the value the rule took was the owner's
                # (another rule in the same change may have moved it first: a foreign turbo file set back to auto)
                self._kept[key] = key in self._origins and baseline.get(key) == GIVE_BACK[key]
            self._origins.discard(key)
        for key in FLAG_KEYS:
            if not flags_after[key]:
                self._kept.pop(key, None)

    def _checkpoint(self, judging: dict, asked: dict, resets: set) -> None:
        """Rule 3 for what a PATCH applied so far, before the Identity preset is switched on in it: the record of
        whose each value is that the preset keeps (and gives back when it goes off) is the record as rule 3 leaves
        it; from here the rest of the PATCH is judged against the values now."""
        self.form.rules.settle()
        self._judge(None, judging, asked, resets)
        judging["baseline"] = json_safe(self.form.snapshot(self._values))
        judging["flags"] = self._flags(self.form)
        judging["held"] = dict(self.form.rules.prodigyplus_held)

    def patch(self, body) -> tuple[int, dict]:
        """(HTTP status, body): 200 with the draft, "skipped" and "overridden"; 400 for a body or key it does not
        take (nothing applied); 409 with the current draft when `id` or `rev` is not the draft's."""
        prescan = self._prescan(body)  # (outside the lock: a new dataset list's scan, for the Guide)
        with self._request():
            status, out, pending = self._patch(body, prescan)
        if pending is not None:  # (after the lock: the answer's issues, or the 409's draft's)
            self._finish(out["draft"] if status == 409 else out, pending)
        return status, out

    # ---- the Guide's inputs: the dataset scan and the GPU rows, read outside the lock
    def _prescan(self, body) -> tuple | None:
        """A PATCH that sets the datasets: (the ticked folders it asks for, the scan of them) when there is a scan hook,
        read before the lock is taken (it reads the folders); used only when the PATCH leaves exactly those folders
        ticked. None otherwise."""
        if self.scan is None or not isinstance(body, dict) or not isinstance(body.get("set"), dict):
            return None
        rows = body["set"].get("datasets")
        if not isinstance(rows, list):
            return None
        paths = tuple(str(d.get("path") or "").strip() for d in rows if isinstance(d, dict)
                      and str(d.get("path") or "").strip())
        # the same ticked folders as the scan held (a change of a row's repeats, weight, resolutions, Kind ...): no new
        # scan, as the classic page rescans only on a change of the ticks (the scan lists the folders and opens up to
        # 300 image headers: typing in Repeats must not wait for it). The scan reads only the paths (no control dirs).
        known = self._data_paths
        if known is not None and same_folders(paths, known):
            return None
        return paths, self._read_scan(paths)

    def _read_scan(self, paths: tuple) -> dict | None:
        if self.scan is None or not paths:
            return None
        try:
            data = self.scan(list(paths))
        except Exception as e:  # noqa: BLE001 - no scan: the recommendations assume none (as without photos)
            self.log(f"[new ui] the dataset scan for the guide failed: {type(e).__name__}: {e}")
            return None
        return copy.deepcopy(data) if isinstance(data, dict) else None

    def _read_gpus(self) -> list[dict] | None:
        """This machine's GPU rows (Hooks.gpu_stats), None when there is no hook or it failed (the rows held stay)."""
        if self.gpu_stats is None:
            return None
        try:
            rows = self.gpu_stats()
        except Exception as e:  # noqa: BLE001 - the rows held stay
            self.log(f"[new ui] the GPU rows for the guide could not be read: {type(e).__name__}: {e}")
            return None
        self._smi_read = True
        return [dict(r) for r in rows or [] if isinstance(r, dict)]

    def _ticked(self) -> tuple:
        picker = self.form.w.get("datasets")
        return tuple(getattr(picker, "selected", None) or ())

    def _take_inputs(self, smi: list[dict] | None = None, scan: tuple | None = None) -> dict:
        """Under the lock: GPU rows and a scan read outside it put in (a scan only when it was made for the folders
        ticked now; a dataset list that changed since forgets the last scan). {"gpus": changed, "scan": changed}."""
        g = self.guide
        out = {"gpus": False, "scan": False}
        if smi is not None:
            # (news only when a reading was applied before, even an empty one: the first reading after start is not)
            if gpu_totals(smi) != gpu_totals(self._smi):
                out["gpus"] = self._smi_applied
                self._smi = list(smi)
            self._smi_applied = True
        g.smi = list(self._smi)
        ticked = self._ticked()
        if scan is not None and same_folders(scan[0], ticked):
            # (the folders it was made for are noted even when nothing new came: the next PATCH of the same ticks
            # does not scan again, _prescan)
            changed = scan_key(scan[1]) != scan_key(self._data)
            self._data, self._data_paths = scan[1], ticked
            out["scan"] = changed and scan[1] is not None
        elif self._data_paths is not None and not same_folders(self._data_paths, ticked):
            self._data, self._data_paths = None, None  # (the classic forget_scan: not the folders ticked now)
        g.data = self._data
        return out

    def _late_scan(self) -> None:
        """A scan that arrived after the set-up (plan A7, the classic Wizard's scanned() with Advanced off, the draft
        having no Advanced switch): the steps, resolutions and look warm-up it recommends go in, over the app's values
        only; save every, sample every and keep checkpoints stay offers. Says what was set and what is offered."""
        g = self.guide
        if not g.set_up:
            return
        g.refresh()
        keys = [k for k in LATE_SCAN_KEYS if k in g.recs]
        was = {k: copy.deepcopy(self.form.w[k].value) for k in keys}
        g.apply(keys)
        done = [k for k in keys if not G._same(self.form.w[k].value, was[k])]
        if done:
            self._notify("The photo scan set " + ", ".join(
                f"{spec_labels().get(k, k)} to {G._show(self.form.w[k], self.form.w[k].value)}" for k in done),
                type="info")
        offered = [k for k in ("save_every", "sample_every", "keep_checkpoints")
                   if k in g.recs and not G._same(self.form.w[k].value, g.recs[k][0])]
        if offered:
            self._notify("New suggestions after the photo scan (Use takes them): "
                         + ", ".join(spec_labels().get(k, k) for k in offered), type="info")

    def _guide_after(self, asked: dict, resets: set, prescan: tuple | None) -> None:
        """After a PATCH applied its keys (inside its roll-back, before rule 3 judges): what the classic Wizard does on
        the same change, by itself, so only over the app's values (_guide_may): the prompts the app wrote follow the
        run's trigger word (typed, or a dataset's own); a dataset change gives the goal's Kinds, forgets or takes the
        scan, and fills empty references; then the recommendations (and a model switch's family values and their
        give-back: Guide.refresh); a scan that arrived after the set-up applies its values."""
        g = self.guide
        touched = set(asked) | set(resets)
        with self._guiding(False):
            try:
                if touched & {"trigger_word", "datasets"}:
                    g.follow_trigger(None)  # (a key that is the app's holds the app's text: _guide_may)
                if "datasets" in touched:
                    g.apply_kind()
                got = self._take_inputs(scan=prescan if "datasets" in touched else None)
                g.refresh()
                if "datasets" in touched:
                    g.fill_refs()
                if got["scan"]:
                    self._late_scan()
            except (OSError, TypeError, ValueError) as e:  # a form the Guide cannot read (a NUL in a file name:
                # os.stat refuses it): the owner's change still applies, without the Guide's reactions (as the
                # classic page's handlers are reported and the change stays)
                self._errors.append(f"The guide could not follow this change: {type(e).__name__}: {e}")

    def _patch(self, body, prescan: tuple | None = None) -> tuple[int, dict, Any]:
        try:
            ident, rev, changes, resets, side_set, side_reset = self._parse(body)
        except BadPatch as e:
            return 400, {"error": "bad_request", "message": e.message, "keys": e.keys}, None
        refused = self._stale(ident, rev)
        if refused is not None:
            return 409, *refused
        before = self._state()
        skipped, asked, reset_done = [], {}, set()
        self._judging = judging = {"baseline": json_safe(before["form"]), "flags": self._flags(self.form),
                                   "held": dict(self.form.rules.prodigyplus_held)}
        try:
            def set_one(key: str, last: bool) -> bool:
                """A `set` key: refused (_refusal first, then hidden), or applied. Greyed out or hidden on the first
                try is put aside (False) for the second, after the other keys (an earlier key may show or enable it)."""
                ctl = self.control(key)
                why, value = self._refusal(key, ctl, changes[key])
                if why is None and self.hidden(key):
                    why = "hidden"
                if why is not None:
                    if not last and why in AGAIN:
                        return False
                    skipped.append({"key": key, "reason": why})
                    return True
                if key == "preset_toggle" and value is True and not ctl.value:
                    self._checkpoint(judging, asked, reset_done)
                if not (key in ROW_KEYS and rows_unchanged(ctl, value)):
                    # (a row editor's rows equal to what GET serves now are not set again: the editor's text does not
                    # read back every text the same, so the served value set again could change: a race text of four
                    # apostrophes is served as two, which set again read back as ""; rule 2 as for any key)
                    self._apply(ctl, value)
                asked[key] = value
                self._origins.add(key)  # (rule 2 at once: a later key's rule reads it, the Alpha rule above all)
                return True

            def reset_one(key: str, last: bool) -> bool:
                """A `reset` key: greyed out, hidden, then the value's check; the first two put aside as for set."""
                ctl = self.control(key)
                why = "greyed out" if not getattr(ctl, "enabled", True) else "hidden" if self.hidden(key) else None
                if why is not None and not last:
                    return False
                if why is None:
                    _found, value = self._reset_value(key)
                    why, value = self._refusal(key, ctl, copy.deepcopy(value))  # (checked as a set value is)
                if why is not None:
                    skipped.append({"key": key, "reason": why})
                    return True
                if key == "preset_toggle" and value is True and not ctl.value:
                    self._checkpoint(judging, asked, reset_done)
                self._origins.discard(key)
                ctl.value = value  # (the program's, not a person's clicks: a reset of the datasets ticks no one's row)
                reset_done.add(key)
                return True

            self._apply_run_as(side_set, side_reset, skipped)  # (release 3b: no rule of the form reads run_as)
            # a PATCH of the run_as keys alone leaves the form as it is: no rules, no Guide (nothing of it changed)
            if changes or resets or not (side_set or side_reset):
                for one, keys in ((set_one, list(changes)), (reset_one, resets)):
                    aside = [key for key in self._order({k: None for k in keys}) if not one(key, last=False)]
                    self.form.rules.settle()
                    if aside:  # the second try, in the same order: refused again, skipped with the reason it has now
                        for key in aside:
                            one(key, last=True)
                        self.form.rules.settle()
                if any(k in ROW_KEYS for k in asked):
                    # the engine's family support after the rows, as a Load runs it: off Wan 2.2 A14B a Merge LoRAs
                    # row's expert goes to "both" for good (the family callback); on it the race rows go back to the
                    # capability's [] (what a restart from the file would do too); either is `overridden`
                    self.form.rules.apply_family_support()
                    self.form.rules.settle()
                self._guide_after(asked, reset_done, prescan)  # (release 3a: what the Guide does by itself)
                self.form.rules.settle()
                self._judge(before, judging, asked, reset_done)
        except Exception as e:  # noqa: BLE001 - checked before setting: a change that still raises leaves the
            self._judging = None  # form half-changed, so the draft goes back to its state before this PATCH
            why = f"The change could not be applied ({type(e).__name__}: {e})"
            reset = self._load(before)
            if reset is None:
                return 500, {"error": "draft", "message": f"{why}; the draft is as it was."}, None
            # that state could not be put back either: a fresh draft (rev + 1, no Undo), saved by _load so a restart
            # does not bring back an older file
            failed = reset[1]
            unsaved = (f" The fresh draft could not be saved ({failed}): until a change is saved, a restart can "
                       "bring back the older saved draft." if failed else "")
            return 500, {"error": "draft", "message": f"{why}, and the draft could not be put back as it was: it "
                                                      "was reset to a fresh draft (the settings are the defaults)."
                                                      + unsaved}, None
        finally:
            self._judging = None
        self._commit(before)
        overridden = [k for k, v in asked.items() if not self._as_asked(self.control(k), v)]
        out, pending = self._body()
        out["skipped"], out["overridden"] = skipped, overridden
        return 200, out, pending

    def _commit(self, before: dict) -> bool:
        """After a change: a new rev and the file written when the draft differs from `before` (the values, whose they
        are, the engine's state); False when nothing changed."""
        after = self._state()
        if after == before:
            return False
        self.rev += 1
        failed = self._save(after)
        if failed:
            self._errors.append(f"The draft could not be saved: {failed}")
            self.log(f"[new ui] the settings draft could not be saved: {failed}")
        return True

    # ---- the whole draft replaced (stage 2's Load, upload, Run again, Continue, Reset, Bring from the classic page)
    def replace(self, *, config=None, state: dict | None = None, origins=None, source: str | None = None,
                name: str = "", what: str = "") -> dict:
        """Replace the whole draft, keeping the draft before it for one undo(). From `config` (a TrainConfig: the
        classic Load, form.from_config on the draft's form, which becomes the loaded config `base`) or from `state`
        (a whole copy as _state() makes it, or as the classic page's saved state gives it: "form", "base", "engine",
        and "origins" when known). Whose each value is: `origins` when given, else the state's own, else rule 4 (every
        key the owner's but lora_alpha while it equals lora_rank). `source` and `name` are the answer's `base`
        ({"source", "name"}; None: a draft built from the defaults). Answers the draft as GET does; never runs a
        person's rules on its own (a replacement is not a tick of a dataset).

        Raises ValueError for a state that cannot be put back (the draft is as it was), and when what failed could not
        be undone either (the draft was reset to a fresh one, saved, without Undo)."""
        with self._request():
            body, pending = self._replace(config=config, state=state, origins=origins, source=source, name=name,
                                          what=what)
        return self._finish(body, pending)

    def _replace(self, *, config=None, state: dict | None = None, origins=None, source: str | None = None,
                 name: str = "", what: str = "", by_value: bool = False, run_as=None,
                 run_as_notice: str = "") -> tuple[dict, Any]:
        """replace() under the lock: (the answer without its issues, what _finish works them out from). With
        `by_value` (and no `origins`), whose each value is comes from _by_value instead of rule 4. `run_as`: the run
        set the replacement leaves (a Load's run-set file); None: one run (every replacement but a recipe's, which
        passes the draft's own, ends with one), `run_as_notice` a notice for the answer."""
        with self._request():
            if config is None and state is None:
                raise ValueError("replace() needs a config or a state")
            before = self._state()
            undo = {"state": before, "rev": self.rev, "what": what}
            self.generation += 1  # (a replacement from a config does not go through _load)
            if config is None:
                if run_as is not None:
                    state = {**state, "run_as": run_as}
                self._load({"kept": {}, "base": None, "base_source": None, "engine": {}, "guide": None, **state,
                            "origins": state.get("origins") or []}, fallback=False)  # (raises: nothing changed)
            try:
                if config is not None:
                    self.form.from_config(config)
                    self.form.rules.settle()
                    self._kept = {}
                    self._app_cache = {}
                    self._run_as = S.clean_run_as(run_as)
                if origins is not None:
                    self._origins = set(origins)
                elif by_value:
                    self.passes = self._by_value()
                elif config is not None or state.get("origins") is None:
                    self._origins = self.rule_4()
                self._base_source = {"source": source, "name": name} if source is not None else None
                self._sync_notes(self.form)
            except Exception as e:
                reset = self._load(before)  # the draft as it was, at its own id and rev (nothing saved)
                if reset is not None:
                    raise ValueError(f"The settings could not be replaced ({type(e).__name__}: {e}), and the draft "
                                     "could not be put back as it was: it was reset to a fresh draft (the settings "
                                     "are the defaults).") from e
                raise
            self.rev += 1
            failed = self._save(self._state())
            if failed:
                self._errors.append(f"The draft could not be saved: {failed}")
                self.log(f"[new ui] the settings draft could not be saved: {failed}")
            self._undo = undo
            if run_as_notice:
                self._notify(run_as_notice, type="warning")
            return self._body()

    # ---- the stage 3 routes: a whole-draft request asked with {"id", "rev"}
    def _stale(self, ident, rev) -> tuple[dict, Any] | None:
        """Under the lock: None when (ident, rev) is the draft's; else PATCH's 409 `rev` answer with the draft as it
        is now, and what _finish works its issues out from."""
        if ident == self.id and rev == self.rev:
            return None
        what = (f"rev {self.rev}, not {rev}" if ident == self.id else "another draft: its id is not this draft's")
        draft, pending = self._body()
        return {"error": "rev", "message": f"The draft changed ({what}): this is the draft as it is now; "
                                           "apply the change to it again.", "draft": draft}, pending

    def _checked(self, ident, rev, inner: Callable[[], Any], answer: bool = True) -> tuple[int, Any]:
        """(409, the rev answer) when (ident, rev) is not the draft's, else (200, inner()); the check and inner() in
        one request under the draft's lock. With `answer`, inner() gives (body, pending) and the body's issues are
        worked out after the lock is released, as GET and PATCH do. inner() raising leaves its exception (and the
        draft as inner() left it) to the caller."""
        with self._request():
            refused = self._stale(ident, rev)
            if refused is None:
                out = inner()
        if refused is not None:
            body, pending = refused
            self._finish(body["draft"], pending)
            return 409, body
        if answer:
            body, pending = out
            return 200, self._finish(body, pending)
        return 200, out

    def replace_checked(self, ident, rev, **kwargs) -> tuple[int, dict]:
        """replace(**kwargs) when (ident, rev) is the draft's: (200, the draft) or (409, the rev answer)."""
        return self._checked(ident, rev, lambda: self._replace(**kwargs))

    def from_classic_checked(self, ident, rev, state: dict, what: str) -> tuple[int, dict]:
        """from-classic: the classic page's saved state (configfiles.classic_to_draft: no origins, the classic file
        keeps none) in place of the draft, base {"source": "classic", "name": ""}, one Undo. Whose each value is: a
        state that holds a loaded config as a direct Load of that file gives it (rule 4); any other state by value
        (_by_value: a key the owner's only when it is not the app's value on the model the state is on). Loaded:
        `base` an object (the page saves None until a Load, and again after Reset) and no Identity preset record
        (engine `preset_snapshot` empty): before 4.87.0 the preset also set `base` (its recipe went through
        from_config), and the page never clears its snapshot, so a page that used the preset, with or without a Load,
        goes by value (a Load after the preset loses the owner's mark on values equal to the app's: the known limit of
        by value)."""
        loaded = isinstance(state.get("base"), dict) and not (state.get("engine") or {}).get("preset_snapshot")

        def inner():
            body, pending = self._replace(state={**state, "origins": None}, source="classic", name="", what=what,
                                          by_value=not loaded)
            # release 3a: the family values the classic Wizard put in (its wizard_model_auto, as the Guide's record
            # restore_model_auto kept for the form's family) and that still hold them are the app's: they follow the
            # next model switch as they would have there
            g = self.guide
            mapped = {k for k, v in g.model_auto_applied.items()
                      if k in self._origins and k in self.form.w and G._same(self.form.w[k].value, v)}
            if mapped:
                self._origins -= mapped
                failed = self._save(self._state())
                if failed:
                    self._errors.append(f"The draft could not be saved: {failed}")
                body, pending = self._body()
            return body, pending

        return self._checked(ident, rev, inner)

    def reset_checked(self, ident, rev, what: str) -> tuple[int, dict]:
        """Reset of the whole draft: the state of a fresh draft on this machine (fresh_state), every value the app's
        (rule 5), the loaded config forgotten; one Undo."""
        return self._checked(ident, rev, lambda: self._replace(state=self.fresh_state(), origins=[], what=what))

    def undo_checked(self, ident, rev) -> tuple[int, dict | None]:
        """undo() when (ident, rev) is the draft's: (200, the draft, or None when there is nothing to undo) or (409,
        the rev answer)."""
        status, out = self._checked(ident, rev, self._undo_locked, answer=False)
        if status != 200 or out is None:
            return status, out
        body, pending = out
        return 200, self._finish(body, pending)

    def config_checked(self, ident, rev) -> tuple[int, Any]:
        """The draft's settings as a TrainConfig (Form.to_config; raises what it raises) when (ident, rev) is the
        draft's: (200, the config) or (409, the rev answer)."""
        return self._checked(ident, rev, lambda: self.form.to_config(), answer=False)

    def config_value_checked(self, ident, rev, key: str) -> tuple[int, Any]:
        """(200, (the draft's settings as a TrainConfig, the value control `key` holds now, the replace generation))
        when (ident, rev) is the draft's, all read in one hold of the draft's lock; else (409, the rev answer). Raises
        what to_config raises. check-link reads the config it checks, and the link box's value and the generation it
        later compares (set_if_holds), here."""
        return self._checked(ident, rev, lambda: (self.form.to_config(), copy.deepcopy(self.control(key).value),
                                                  self.generation), answer=False)

    def set_if_holds(self, ident, generation: int, key: str, expect, value) -> tuple[bool, dict]:
        """check-link's pin: a PATCH set of `key` to `value` at the draft's current rev (an ordinary change: rev + 1,
        whose it is by rule 2, no Undo of its own), made only while the draft still has the id `ident`, no whole-draft
        replacement happened since `generation` was read (a Load, Reset, Undo ... of settings that hold the same link
        is another draft's settings), and `key` still holds `expect` (compared as text without surrounding spaces, as
        the classic Check compares its box). (applied, the draft as GET answers it); applied is True only when the
        draft serves `value` for `key` afterwards: False when nothing was written (another draft, a replacement, the
        value changed meanwhile, the key skipped as hidden or greyed out, the change failed and was rolled back) or a
        rule changed the value again."""
        def text(v) -> str:
            return str(v if v is not None else "").strip()

        with self._request():
            applied = False
            if (ident == self.id and generation == self.generation and key in self.keys()
                    and text(self.control(key).value) == text(expect)):
                status, out, pending = self._patch({"id": self.id, "rev": self.rev, "set": {key: value}})
                if status == 200:
                    applied = (not any(s.get("key") == key for s in out.get("skipped") or [])
                               and text((out.get("values") or {}).get(key)) == text(value))
                    out.pop("skipped", None)
                    out.pop("overridden", None)
                    body = out
                else:
                    body, pending = self._body()
            else:
                body, pending = self._body()
        return applied, self._finish(body, pending)

    def run_config_checked(self, ident, rev) -> tuple[int, Any]:
        """For Start and Add to queue: (200, (the config, the number boxes to_config read empty)) when (ident, rev) is
        the draft's, else (409, the rev answer). Raises what to_config raises."""
        def inner():
            cfg = self.form.to_config()
            return cfg, list(getattr(self.form, "emptied", None) or [])

        return self._checked(ident, rev, inner, answer=False)

    def run_set_config_checked(self, ident, rev) -> tuple[int, Any]:
        """run_config_checked with the run set the draft holds, read in the same hold of the lock: (200, (the config,
        the emptied boxes, run_as)) or (409, the rev answer). Raises what to_config raises."""
        def inner():
            cfg = self.form.to_config()
            return cfg, list(getattr(self.form, "emptied", None) or []), dict(self._run_as)

        return self._checked(ident, rev, inner, answer=False)

    def config_run_as_checked(self, ident, rev) -> tuple[int, Any]:
        """config_checked with the run set: (200, (the config, run_as)) or (409, the rev answer). Save writes the
        config's run-set file from it."""
        return self._checked(ident, rev, lambda: (self.form.to_config(), dict(self._run_as)), answer=False)

    def estimate_state(self) -> dict:
        """What the estimates are worked out from, in one hold of the lock: {"id", "rev", "config": a TrainConfig or
        None, "invalid": to_config's refusal text or "", "run_as"}."""
        with self._request():
            out: dict = {"id": self.id, "rev": self.rev, "config": None, "invalid": "", "run_as": dict(self._run_as)}
            try:
                out["config"] = self.form.to_config()
            except Exception as e:  # noqa: BLE001 - the page says what the classic Start would
                text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
                out["invalid"] = f"A setting is invalid: {text}"
            return out

    def noise_config_checked(self, ident, rev) -> tuple[int, Any]:
        """The noise check's one-off Start (plan A9): (200, (the config with the noise check on, the emptied boxes))
        when (ident, rev) is the draft's, else (409, the rev answer). The config is read with noise_run switched on
        and the switch put back at once, in the same hold of the lock (no rule is wired to it, nothing is saved, the
        rev stays): the draft never keeps it on. Raises NoiseRefused where the classic page hides the noise check (Wan
        2.2 A14B: two experts) and when no LoRA file is listed; what to_config raises otherwise."""
        def inner():
            if self.hidden("noise_run"):
                raise NoiseRefused("The probe noise check is not available for this model (Wan 2.2 A14B trains two "
                                   "experts).")
            if not str(self.control("noise_files").value or "").strip():
                raise NoiseRefused("List one or more LoRA files for the noise check first (two from one run is best).")
            ctl = self.control("noise_run")
            was = ctl.value
            try:
                ctl.value = True
                cfg = self.form.to_config()
                emptied = list(getattr(self.form, "emptied", None) or [])
            finally:
                ctl.value = was
            return cfg, emptied

        return self._checked(ident, rev, inner, answer=False)

    def trigger(self) -> str:
        """The run's trigger word: its own, else the first one set on a dataset ("" for none)."""
        with self._request():
            return form_trigger(self.form.w)

    # ---- recipes (release 3a, plan A8): the files are recipes.py's; the draft gives its values and takes a recipe's
    def recipe_values(self, ident=None, rev=None) -> tuple[int, Any]:
        """(200, (the draft's values as served, a fresh draft's values on this machine)) for a recipe's differences;
        with (ident, rev) given, (409, the rev answer) when they are not the draft's."""
        def inner():
            return json_safe(self.form.snapshot(self._values)), self.fresh_state()["form"]

        if ident is None:
            with self._request():
                return 200, inner()
        return self._checked(ident, rev, inner, answer=False)

    def apply_recipe_checked(self, ident, rev, settings: dict, keep: set, name: str, what: str,
                             unsure: list[str] = ()) -> tuple[int, dict]:
        """A recipe's values in place of the draft's, as Run again replaces it (one Undo): a fresh draft on this
        machine gets the draft's run-bound values (`keep`: the job, folders, files, references, trigger ...) and then
        the recipe's, set as a PATCH sets them (its order, its refusals: a value refused is left out and said); every
        key the recipe does not hold is the app's value. Whose each value is: the recipe's values the owner's, the
        run-bound keys as they were. The Guide's record stays (goal, focus, set-up, Kinds), its family values' record
        decided again for the new form (restore_model_auto).

        {trigger} in the recipe's prompts is this draft's trigger word. A prompt that is then what the app itself writes
        here is the app's value, so it follows the next trigger word too. In the owner's own sample prompts and crop
        captions {trigger} stays (a run fills it in when it starts); in the others it is filled in now. `unsure`: the
        prompts of an older recipe that may name the subject it was saved with (recipes.for_next_run), said."""
        settings = upgrade_controls(settings)  # (a recipe saved before 4.149.0: its one every_unit, per interval)
        settings = {"preview_recipe": "", **settings}  # (saved before 5.32.0: it renders its previews as it did)

        def inner():
            current = json_safe(self.form.snapshot(self._values))
            known = set(self.keys())
            kept = {k: current[k] for k in keep if k in current}
            mine = {k: v for k, v in settings.items() if k in known and k not in keep}
            word = run_trigger(current)
            filled = {k: mine[k].replace(SLOT, word or "the character") for k in recipes.PROMPTS
                      if isinstance(mine.get(k), str) and SLOT in mine[k]}
            mine.update({k: v for k, v in filled.items() if k in recipes.FILLED_PROMPTS})
            scratch = Draft(self.factory, None, log=lambda _line: None, gpus=self.gpus)
            scratch._smi, scratch._smi_read, scratch._data = list(self._smi), True, copy.deepcopy(self._data)
            g = self.guide
            if g.set_up:
                # a set-up draft's other keys are the app's values with the set-up in (A5): the scratch draft is set
                # up for the same goal and focus first, so the keys the recipe does not hold get them, and the family
                # values (and their record) are the ones the set-up put in on the scratch's model
                both = {**kept, **mine}
                status, out = scratch.patch({"id": scratch.id, "rev": scratch.rev, "set": {
                    k: both[k] for k in (*FIRST_KEYS[:4], *G.Guide.MODEL_SELECTING) if k in both}})
                if status != 200:
                    raise ValueError(out.get("message") or f"the recipe could not be applied ({status})")
                status, out = scratch.guide_setup_checked(scratch.id, scratch.rev, g.goal,
                                                          g.focus if g.goal == "character" else None)
                if status != 200:
                    raise ValueError(out.get("message") or f"the recipe could not be applied ({status})")
            status, out = scratch.patch({"id": scratch.id, "rev": scratch.rev, "set": {**kept, **mine}})
            if status != 200:
                raise ValueError(out.get("message") or f"the recipe could not be applied ({status})")
            skipped = {s["key"]: s["reason"] for s in out.get("skipped") or []}
            with scratch._request():
                state = scratch._state()
                applied = dict(scratch.guide.model_auto_applied)
                prev = dict(scratch.guide.model_auto_prev)
                family = scratch.guide.model_auto_family
            # the run-bound values come over as they were, whatever the scratch form's rules say now (a hidden or
            # greyed-out box keeps what it held: the noise files on Wan 2.2 A14B, as a restart keeps them)
            for k, v in kept.items():
                state["form"][k] = copy.deepcopy(v)
            app = scratch.app_values(filled) if filled else {}
            own = {k for k, v in filled.items() if app[k] == v}
            state["form"].update({k: filled[k] for k in own})
            origins = ({k for k in mine if k not in skipped and k not in own} | {k for k in kept if k in self._origins})
            # the family values' record, decided for the new values as after a Load: kept only for the values the
            # set-up put in that the new draft still holds and that are the app's (a recipe value is the owner's:
            # nothing to give back over it); restore_model_auto then checks it fits the new form's family
            hold = {k: v for k, v in applied.items()
                    if k not in origins and rows_same(json_safe(state["form"].get(k)), json_safe(v))}
            model_auto = ({"family": family, "applied": hold, "prev": {k: v for k, v in prev.items() if k in hold}}
                          if g.set_up and family else None)
            state["guide"] = {**self._guide_state(), "model_auto": model_auto}
            unknown = sorted(k for k in settings if k not in known)
            # (a recipe is settings: the run set is not one, so it stays as it is)
            body, pending = self._replace(state=state, origins=origins, source="recipe", name=name, what=what,
                                          run_as=dict(self._run_as))
            if skipped or unknown:
                text = "; ".join([f"{k} ({why})" for k, why in skipped.items() if k in mine]
                                 + [f"{k} (not a setting of this version)" for k in unknown])
                if text:
                    self._notify(f"Not applied from the recipe: {text}", type="warning")
            nameless = [k for k in filled if k in recipes.FILLED_PROMPTS and k not in own] if not word else []
            if nameless:
                self._notify("No trigger word is set, so these prompts of the recipe say 'the character' in its place. "
                             f"Change them once you have set one: {short_labels(nameless)}.", type="warning")
            if unsure:
                self._notify("This recipe does not say which trigger word it was saved with. These prompts are as they "
                             f"were saved and may still name the last subject: {short_labels(unsure)}.", type="warning")
            body["notices"] = list(self._notices)
            return body, pending

        return self._checked(ident, rev, inner)

    # ---- the Guide's requests (release 3a): each one change with one Undo, decided under the lock with its id and rev
    def _guide_op(self, run: Callable[[set], Any], *, force: bool, what: str, owners: Callable[[set], set] | None = None,
                  undo: bool = True) -> tuple[dict, Any]:
        """Under the lock, the (id, rev) checked: `run(written)` makes the Guide's writes (`force`: whoever set each
        key; else only the app's), the engine settles, then whose each value is: rule 3 for what the rules changed,
        every key the Guide wrote the app's, then the keys `owners(written)` gives the owner's (Use on an offer-only
        key). A change of the values or of the Guide's record is a new rev, saved, with one Undo (`what`) when `undo`.
        Anything that raises puts the draft back as it was (as a PATCH that raises). (the answer, what _finish works its
        issues out from)."""
        before = self._state()
        self._judging = judging = {"baseline": json_safe(before["form"]), "flags": self._flags(self.form),
                                   "held": dict(self.form.rules.prodigyplus_held)}
        try:
            with self._guiding(force) as written:
                run(written)
                self.form.rules.settle()
            self._judge(before, judging, {}, set())
            self._origins -= written
            if owners is not None:
                self._origins |= owners(written)
        except Exception as e:  # noqa: BLE001 - the draft goes back to its state before this request
            self._judging = None
            reset = self._load(before)
            text = f"The guide could not do it ({type(e).__name__}: {e})"
            raise GuideFailed(text + ("; the draft is as it was." if reset is None else
                                      ", and the draft could not be put back as it was: it was reset to a fresh draft."))
        finally:
            self._judging = None
        if self._commit(before) and undo:
            self._undo = {"state": before, "rev": self.rev - 1, "what": what}
        return self._body()

    def guide_setup_checked(self, ident, rev, goal: str, focus: str | None = None,
                            what: str = "Set up for the goal", builtin: bool = False) -> tuple[int, dict]:
        """POST /draft/guide/setup: the set-up for a goal (and a focus) as one change with one Undo; a built-in recipe
        (`builtin`) is Reset for its goal whatever the state. The GPU rows are read first, outside the lock."""
        smi = self._read_gpus()

        def inner():
            self._take_inputs(smi=smi)
            g = self.guide
            if builtin:
                run = self._builtin(goal)
            elif not g.set_up:
                run = self._first_setup(goal, focus)
            else:
                run = self._reset_for(goal, focus)
            return self._guide_op(run, force=True, what=what)

        return self._checked(ident, rev, inner)

    def _first_setup(self, goal: str, focus: str | None) -> Callable[[set], None]:
        def run(_written):
            g = self.guide
            g.set_goal(goal)  # (not set up: only the choice changes)
            g.set_up_identity()  # (a form that already has the Identity preset keeps its values: the classic set-up)
            if focus is not None and goal == "character":
                g.set_focus(focus)
        return run

    def _reset_for(self, goal: str, focus: str | None) -> Callable[[set], None]:
        def run(_written):
            g = self.guide
            if goal != g.goal:
                g.set_goal(goal)  # (set up: the new goal's recommended setup goes in, as Reset)
            else:
                g.reset()
            if focus is not None and goal == "character":
                g.set_focus(focus)
        return run

    def _builtin(self, goal: str) -> Callable[[set], None]:
        def run(_written):
            g = self.guide
            if goal != g.goal:
                g.set_goal(goal)
            if not g.set_up or goal == g.goal:
                g.reset()  # (forced: the goal's setup over whatever the form holds)
        return run

    def guide_focus_checked(self, ident, rev, focus: str) -> tuple[int, dict]:
        """POST /draft/guide/focus: one of the five focuses (the character goal, set up): its probes, references,
        crops and weights written whoever set them, one Undo. GuideRefused when the draft is not set up or the goal
        is not character."""
        def inner():
            g = self.guide
            if not g.set_up:
                raise GuideRefused("not_set_up", "Set the guide up first (pick a goal).")
            if g.goal != "character":
                raise GuideRefused("goal", "A focus is for a character / person LoRA.")
            return self._guide_op(lambda _w: g.set_focus(focus), force=True,
                                  what=f"Focus: {G.CHARACTER_FOCUS[focus][1]}")

        return self._checked(ident, rev, inner)

    def guide_use_checked(self, ident, rev, keys: list[str]) -> tuple[int, dict]:
        """POST /draft/guide/use: each key's recommendation written (in the order given, the recommendations worked
        out again after each, as the classic Use and Apply recommended), one Undo for the batch. A key the Guide writes
        by itself (AUTO_KEYS) is the app's again; any other (an offer only) becomes the owner's. GuideRefused for a key
        that has no recommendation now."""
        smi = self._read_gpus()

        def inner():
            g = self.guide
            # the check first, worked out without changing anything (a refusal changes nothing: not the GPU rows, not
            # the Guide's recommendations or family values); the inputs and the refresh go in inside the guarded op
            try:
                cfg = self.form.to_config()
            except Exception:  # noqa: BLE001 - a form that gives no config: the recommendations the Guide holds
                cfg = None
            if cfg is not None:
                focus = G.character_focus(cfg) if cfg.preset == "identity" else g.focus
                rows = list(smi) if smi is not None else list(self._smi)
                recs = G.wizard_recommendations(cfg, g.goal, rows, g.data, focus)
            else:
                recs = dict(g.recs)
            missing = [k for k in keys if k not in recs or k not in self.form.w]
            if missing:
                raise GuideRefused("no_offer", "No recommendation for: " + ", ".join(missing) + ".", missing)

            def owners(_written):
                return {k for k in keys if k not in AUTO_KEYS}

            def run(written):
                self._take_inputs(smi=smi)
                g.refresh()
                g.apply(list(keys))
                # a key the Guide writes by itself follows again even when it held the value already (nothing written)
                written.update(k for k in keys if k in AUTO_KEYS)

            return self._guide_op(run, force=True, owners=owners,
                                  what="Use " + ", ".join(spec_labels().get(k, k) for k in keys))

        return self._checked(ident, rev, inner)

    def guide_extras_checked(self, ident, rev, yes: bool) -> tuple[int, dict]:
        """POST /draft/guide/extras: the Extras page's answer. No: every extra back to its off value (whoever set it,
        one Undo); Yes: the extras shown, nothing changed but the Guide's record."""
        def inner():
            g = self.guide
            return self._guide_op(lambda _w: g.extras_answer(bool(yes)), force=True,
                                  what="Extras: " + ("yes" if yes else "keep it simple"))

        return self._checked(ident, rev, inner)

    def guide_refresh_checked(self, ident, rev) -> tuple[int, dict]:
        """POST /draft/guide/refresh: this machine's GPU rows and the scan of the ticked folders read again (outside
        the lock); a scan that differs after the set-up applies its values (A7, over the app's values); new GPU rows
        are offers only. No Undo (as a PATCH)."""
        smi = self._read_gpus()
        with self._request():
            paths = self._ticked()
        scan = (paths, self._read_scan(paths)) if self.scan is not None else None

        def inner():
            def run(_written):
                got = self._take_inputs(smi=smi, scan=scan)
                self.guide.refresh()
                if got["scan"]:
                    self._late_scan()
                if got["gpus"]:
                    self._notify("This PC's GPUs changed, so the recommendations changed too. Press Use on one to take it.",
                                 type="info")
            return self._guide_op(run, force=False, what="", undo=False)

        return self._checked(ident, rev, inner)

    def land_scan_checked(self, ident, rev, paths: tuple, data: dict | None) -> tuple[int, dict]:
        """A scan read outside the lock for `paths` landed (guide_refresh_checked's step on its own: tests and a caller
        that read the scan itself). Used only while exactly those folders are ticked."""
        def inner():
            def run(_written):
                got = self._take_inputs(scan=(tuple(paths), copy.deepcopy(data)))
                self.guide.refresh()
                if got["scan"]:
                    self._late_scan()
            return self._guide_op(run, force=False, what="", undo=False)

        return self._checked(ident, rev, inner)

    def summary_state(self) -> dict:
        """What the summary is worked out from, taken in one go under the draft's lock: {"id", "rev", "config": a
        TrainConfig or None, "invalid": to_config's refusal text or "", "changes": the owner's keys whose value differs
        from the app's (app_values), in the page's order, without keys hidden or greyed out now: [{"key", "label",
        "value", "app"}]}."""
        with self._request():
            out: dict = {"id": self.id, "rev": self.rev, "config": None, "invalid": "", "run_as": dict(self._run_as)}
            try:
                out["config"] = self.form.to_config()
            except Exception as e:  # noqa: BLE001 - what the classic page refuses on Start: the summary says it
                text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
                out["invalid"] = f"A setting is invalid: {text}"
            values = self.form.snapshot(self._values)
            self._values = values
            if self.hidden == self._table_hidden:
                effective = self.form.rules.effective_family()
                family = rules.visibility_family(values, effective)

                def shown(k):
                    return rules.visible(k, values, effective, family)
            else:
                def shown(k):
                    return not self.hidden(k)
            order = {k: i for i, k in enumerate(spec_order())}
            owned = sorted((k for k in self.keys() if k in self._origins and shown(k)
                            and getattr(self.control(k), "enabled", True)),
                           key=lambda k: (order.get(k, len(order)), k))
            app = self.app_values(owned)
            labels = spec_labels()
            out["changes"] = [{"key": k, "label": labels.get(k) or k, "value": json_safe(values.get(k)),
                               "app": json_safe(app.get(k))}
                              for k in owned if not same(json_safe(values.get(k)), json_safe(app.get(k)))]
            return out

    def conflicts_for(self, ident: str, rev: int) -> dict | None:
        """The controls and choices the draft cannot take now and why (conflicts.compute: {"conflicts", "option_conflicts"}),
        for the draft as it is at (ident, rev): None when it is not that any more (the page asks again for the new
        one). Worked out on scratch forms outside the draft's lock (it only reads a whole copy of the draft under it, so
        nothing of the draft, its file, rev, undo or notices is touched), once per rev: the answer is kept, and a second
        request for the same rev waits for the first. The work stops between tries once the draft is not at (ident, rev)
        any more (a request for the newer rev is then waiting for the lock: it is freed at once). An answer that is not
        settled (the checks skipped a rule whose model build was not ready, or the work was stopped: "pending": True,
        empty) is not kept: the next ask works it out again. Never raises."""
        from . import conflicts

        with self._conflict_lock:
            kept = self._conflict_kept
            if kept is not None and kept[0] == (ident, rev):
                return copy.deepcopy(kept[1])
            with self._request():
                if (self.id, self.rev) != (ident, rev):
                    return None
                state = self._state()
            thread = threading.get_ident()

            def swallow(error: BaseException) -> None:  # (a rule that raised on a scratch form: not the draft's error)
                if threading.get_ident() != thread:
                    print(f"[rules] a change handler raised {type(error).__name__}: {error}", file=sys.stderr,
                          flush=True)

            _QUIET.threads.add(thread)
            rules.ERROR_SINKS.append(swallow)
            try:
                if self._conflict_defaults is None:
                    self._conflict_defaults = self._make_form(lambda *a, **k: None).snapshot()
                answer = conflicts.compute(state, lambda: self._make_form(lambda *a, **k: None),
                                           self._conflict_defaults, spec_labels(), spec_order(),
                                           stop=lambda: self.ident != (ident, rev))
            finally:
                with contextlib.suppress(ValueError):
                    rules.ERROR_SINKS.remove(swallow)
                _QUIET.threads.discard(thread)
            if not answer.get("pending"):
                self._conflict_kept = ((ident, rev), answer)
            return copy.deepcopy(answer)

    def conflicts_checked(self, ident, rev) -> tuple[int, dict]:
        """GET /train/conflicts: (200, {"id", "rev", "conflicts", "option_conflicts"[, "pending": True]}) when (ident,
        rev) is the draft's (conflicts_for), else (409, the rev answer). A draft that moved on while it was worked out
        is the 409 too. "pending" (only when true): the answer is empty because it could not be settled yet (a model
        build the checks need was still running): the page asks again."""
        status, out = self._checked(ident, rev, lambda: None, answer=False)
        if status != 200:
            return status, out
        found = self.conflicts_for(ident, rev)
        status, out = self._checked(ident, rev, lambda: None, answer=False)  # (moved on meanwhile: the 409)
        if status != 200:
            return status, out
        if found is None:
            found = {"conflicts": {}, "option_conflicts": {}}
        return 200, {"id": ident, "rev": rev, **found}

    def state_checked(self, ident, rev) -> tuple[int, dict]:
        """A whole copy of the draft as its file keeps it (_state(): form, origins, base, base_source, engine, kept)
        when (ident, rev) is the draft's: (200, the state) or (409, the rev answer). to-classic writes it."""
        return self._checked(ident, rev, self._state, answer=False)

    def whole_state(self) -> dict:
        """A whole copy of the draft as its file keeps it, taken under the draft's lock."""
        with self._request():
            return self._state()

    def fresh_state(self) -> dict:
        """The state of a fresh draft on this machine (a new form's values and engine state, nothing loaded, every
        value the app's): what Reset replaces the draft with."""
        with self._request():
            notices, errors = list(self._notices), list(self._errors)
            try:
                form = self._new_form()
                self._sync_notes(form)
                form.rules.settle()
            finally:  # (the fresh form's own notices are not the request's: the replacement makes its own)
                self._notices[:], self._errors[:] = notices, errors
            engine = {k: v for k, v in form.rules.page_state().items() if k != "advanced"}
            return json_safe({"form": form.snapshot(), "origins": [], "base": form.base_state(), "base_source": None,
                              "engine": engine, "kept": {}, "guide": empty_guide(), "run_as": dict(S.ONE)})

    def config(self):
        """The draft's settings as a TrainConfig (Form.to_config, under the lock); raises what to_config raises."""
        with self._request():
            return self.form.to_config()

    def rule_4(self) -> set[str]:
        """Rule 4: after a Load (and the other whole replacements), every key is the owner's except lora_alpha while
        it equals lora_rank (the app's, so it goes on following)."""
        keys = set(self.keys())
        if self._alpha_follows():
            keys.discard("lora_alpha")
        return keys

    def _alpha_follows(self) -> bool:
        """Whether lora_alpha equals lora_rank (both numbers): the app's then, under rule 4 and _by_value alike."""
        alpha, rank = self.form.w.get("lora_alpha"), self.form.w.get("lora_rank")
        return alpha is not None and rank is not None and finite_number(alpha.value) and finite_number(rank.value) \
            and float(alpha.value) == float(rank.value)

    def _by_value(self, limit: int = PASS_LIMIT) -> int:
        """Under the lock, whose each value is when nothing recorded it (from-classic of a page with no loaded config:
        the classic file keeps no origins): a key is the owner's only when its value is not the app's value for it
        (app_values, on the model the draft is on), compared as the draft serves values (rows_same: 16 and 16.0 the
        same, True not 1); lora_alpha by its own rule (the owner's only while it differs from lora_rank). The app's
        value of a key depends on whose the drivers and inputs are, so this is worked out again from the last answer
        until a pass changes nothing: first over the drivers alone (driver_keys: every other key the app's), then over
        every key from there. (In one go from nothing, two inputs that set each other's model defaults, the sample
        steps and CFG, would each be judged against the defaults of no model at all and then hold each other as the
        owner's: on Ideogram 4, its own 20 steps and CFG 7 marked the owner's.) Returns the passes of both stages
        together (each stage's last pass the one that changed nothing); ValueError when a stage has not settled after
        `limit` passes (the caller puts the draft back)."""
        keys = [k for k in self.keys() if k not in FOLLOWS]
        values = json_safe(self.form.snapshot(self._values))
        self._origins = set()
        total = 0
        for scope in (set(driver_keys(self.form)), None):
            for n in range(1, limit + 1):
                app = self.app_values(keys)
                mine = {k for k in keys if not rows_same(values.get(k), app.get(k))}
                if "lora_alpha" in self.form.w and not self._alpha_follows():
                    mine.add("lora_alpha")
                if scope is not None:
                    mine &= scope
                if mine == self._origins:
                    total += n
                    break
                self._origins = mine
            else:
                raise ValueError(f"whose each value is did not settle in {limit} passes")
        return total

    def undo(self) -> dict | None:
        """Put back the draft as it was before the last whole replacement (values, whose they were, the loaded config,
        the engine's state), at a new rev; one step. None when there is nothing to undo. A state that cannot be put back
        raises ValueError ("The settings from before could not be put back: ..."): the draft is as it was, and the
        Undo is forgotten (it would never work)."""
        with self._request():
            out = self._undo_locked()
        return None if out is None else self._finish(*out)

    def _undo_locked(self) -> tuple[dict, Any] | None:
        """undo() under the lock: (the answer without its issues, what _finish works them out from), or None."""
        with self._request():
            if self._undo is None:
                return None
            state = self._undo["state"]
            self._undo = None
            try:
                self._load(state, fallback=False)
            except ValueError as e:
                raise ValueError(f"The settings from before could not be put back: {e}") from e
            self.rev += 1
            failed = self._save(self._state())
            if failed:
                self._errors.append(f"The draft could not be saved: {failed}")
                self.log(f"[new ui] the settings draft could not be saved: {failed}")
            return self._body()


_SPEC_ORDER: list[str] | None = None


def spec_order() -> list[str]:
    """The keys of the classic page's controls in the page's order (rulztrainer/app/form_controls.json)."""
    global _SPEC_ORDER
    if _SPEC_ORDER is None:
        _SPEC_ORDER = [c["key"] for c in rules.load_spec()["controls"]]
    return _SPEC_ORDER


_SPEC_LABELS: dict[str, str] | None = None


def spec_labels() -> dict[str, str]:
    """Each control's label as the schema serves it (the fresh classic page's, rulztrainer/app/form_controls.json)."""
    global _SPEC_LABELS
    if _SPEC_LABELS is None:
        _SPEC_LABELS = {c["key"]: c.get("label", "") for c in rules.load_spec()["controls"]}
    return _SPEC_LABELS


def short_labels(keys) -> str:
    """The controls' names for a sentence: each label without its remark in brackets."""
    return ", ".join(spec_labels().get(k, k).split(" (")[0] for k in keys)


def taken_keys(form) -> list[str]:
    """The keys a PATCH takes, in the page's order."""
    keys = set(form.w) | set(form.extras)
    order = {k: i for i, k in enumerate(spec_order())}
    return sorted((k for k in keys if k not in NOT_TAKEN), key=lambda k: (order.get(k, len(order)), k))
