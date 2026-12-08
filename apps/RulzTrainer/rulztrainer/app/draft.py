"""The new UI's settings draft (docs/new-ui-contract.md: GET and PATCH /api/v1/draft).

One draft per process, held by the server, so a phone and a desktop edit one set of settings. It is the classic Train
form without a page (webui.headless_form, reached only through Hooks.form_factory: importing webui here would load a
second copy) with the classic form's Model rules: a PATCH sets each value as a person's change does, so every rule the
classic form runs on that change runs here too. It is the form with the wizard untouched (the wizard's set-up, which
puts the goal's recipe over a model switch once a person has used it, stays on the classic page), and its engine keeps
the Advanced state off (Alpha follows Rank): one draft has many viewers, each with their own view level.

The draft is kept in .webui_draft.json (Hooks.draft_file), written whole after every PATCH that changed it, and read
back on the first request after a start; a file that cannot be read is moved aside (.webui_draft.json.bad) and a fresh
draft starts. Every read and change holds one lock: FastAPI runs the handlers in its worker threads, never on the event
loop the classic page shares. Notices and handler errors belong to the request that raised them."""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from rulztrainer import capabilities

from . import rules

VERSION = 1
MAX_BODY = 256 * 1024  # the largest PATCH body read
# the order a PATCH applies its keys in: the model first (the model, then a Custom path), then its source (whose
# single-files choice the page offers only for a model that takes it, so it is checked on the model this PATCH
# picks), then the turbo mode and the optimizer, whose rules follow the model, then the rest in the page's order
FIRST_KEYS = ("model_preset", "model_path", "model_source", "turbo_mode", "optimizer")
# keys of the form a PATCH does not take, with the reason (served in values and fields all the same)
NOT_TAKEN = {
    "device": "the training GPU is one of this machine's GPUs: the draft holds the control spec's neutral value (cpu) "
              "until phase 3 fills it from this machine",
    "text_encoder_device": "one of this machine's GPUs: the draft holds the control spec's neutral value (auto) until "
                           "phase 3 fills it from this machine",
    "race_configs": "the race rows: each row's settings text is checked by the page's own row editor, and the key "
                    "sweep that showed the draft's form matches the page left this list out; phase 3 brings an editor",
    "merge_loras": "the Merge LoRAs rows name files the page's own row editor checks, and the key sweep that showed "
                   "the draft's form matches the page left this list out; phase 3 brings an editor",
}
# what the model rules set by themselves (rules.RulesEngine.page_state), kept in the file so a later model or turbo
# change after a restart does what it would have done without one
FAMILY_FLAGS = ("hf_source_by_family", "turbo_none_by_family", "explicit_arch")
# the engine's labels that say why controls are greyed out, and the controls each one is for (the boxes its sync
# method greys out; rules.RulesEngine.sync_alpha_scale, sync_weight_noise, sync_schedule)
NOTE_ROLES = {
    "alpha_scale": ("lr_alpha_scale",),
    "weight_noise": ("weight_noise", "weight_noise_mode", "weight_noise_bound_norm"),
    "schedule": ("lr_scheduler", "warmup_steps", "warmup_fraction", "lr_min_factor", "lr_cycles"),
}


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


class Draft:
    """The settings draft: a headless classic form (`factory(notify=...)`), its rev, kept in `path` (None: memory
    only). get() and patch() return the bodies the API sends."""

    def __init__(self, factory: Callable[..., Any], path=None, log: Callable[[str], None] | None = None):
        self.factory = factory
        self.path = Path(path) if path is not None else None
        self.log = log or (lambda line: print(line, flush=True))
        self.lock = threading.RLock()
        self.rev = 0
        self.form = None
        self._owner: int | None = None  # the thread whose request collects notices and errors now
        self._notices: list[dict] = []
        self._errors: list[str] = []
        self._values: dict = {}  # the last values served (snapshot keeps a value it cannot read right now)
        self._sink = self._on_error
        with self._request():
            self._load()
            if self._errors:
                self.log(f"[new ui] the settings draft: {len(self._errors)} rule errors while loading: "
                         + "; ".join(self._errors))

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

    def _notify(self, message, **kwargs) -> None:
        self._notices.append({"type": kwargs.get("type"), "message": str(message)})

    def _on_error(self, error: BaseException) -> None:
        """rules.ERROR_SINKS: a handler that raised during this draft's request is reported with it; one raised by
        another thread's form meanwhile goes where rules would send it without a sink."""
        text = f"{type(error).__name__}: {error}"
        if threading.get_ident() == self._owner:
            self._errors.append(text)
        else:
            print(f"[rules] a change handler raised {text}", file=sys.stderr, flush=True)

    # ---- the form
    def _new_form(self):
        form = self.factory(notify=self._notify)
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
        return form

    def _sync_notes(self, form) -> None:
        """Run the engine's three greying rules once, as the page does when it is built, so their labels (and the
        controls they grey out) follow the draft's values, not only the last change a handler saw."""
        form.rules.sync_alpha_scale()
        form.rules.sync_weight_noise()
        form.rules.sync_schedule()

    def _read_saved(self) -> dict | None:
        """The saved draft, None when there is none; raises ValueError for a file that cannot be used."""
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
        if not isinstance(data, dict) or data.get("version") != VERSION:
            raise ValueError(f"not a version {VERSION} draft")
        rev = data.get("rev")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise ValueError(f"rev {rev!r} is not a whole number")
        if not isinstance(data.get("form"), dict):
            raise ValueError("no form")
        try:  # (a JSON escape of a lone surrogate reads, but no answer or file could hold it again)
            json.dumps(data, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError as e:
            raise ValueError(f"holds text that is not UTF-8 ({e})") from e
        for key in ("preset_snapshot", "prodigyplus_held"):
            if data.get(key) is not None and not isinstance(data[key], dict):
                raise ValueError(f"{key} is not an object")
        return data

    def _set_aside(self, reason: str) -> None:
        bad = self.path.with_name(self.path.name + ".bad")
        try:
            os.replace(self.path, bad)
            where = f"moved to {bad.name}"
        except OSError as e:
            where = f"could not be moved aside ({e})"
        self.log(f"[new ui] the settings draft {self.path} {reason}: {where}; a fresh draft starts")

    def _load(self, state: dict | None = None) -> None:
        """The saved draft (a new form, restore(), then the engine's page state: the settings from before the Identity
        preset, the values prodigyplus holds and FAMILY_FLAGS, with the Advanced state off), or a fresh form. Given
        `state` (what _state() held before a change that failed), that state at the current rev instead of the file's:
        the file can be older (a save that failed) or absent."""
        data = None
        if state is not None:
            data = {"rev": self.rev, **state}
        else:
            try:
                data = self._read_saved()
            except ValueError as e:
                self._set_aside(str(e))
        form = self._new_form()
        if data is not None:
            try:
                form.restore(data["form"], explicit_arch=data.get("explicit_arch"))
                page = {"advanced": False, "preset_snapshot": data.get("preset_snapshot")}
                # (a file from before 4.74.0's fix has no prodigyplus_held, one from before phase 3 none of what the
                # model rules set by themselves: restore's own then)
                for key in ("prodigyplus_held",) + FAMILY_FLAGS:
                    if key in data:
                        page[key] = data[key]
                form.rules.restore_page_state(page)
                form.rules.settle()
            except Exception as e:  # noqa: BLE001 - a file this version cannot take: aside, and a fresh draft
                if state is None:
                    self._set_aside(f"cannot be restored ({type(e).__name__}: {e})")
                form, data = self._new_form(), None
        self._sync_notes(form)
        form.rules.settle()
        self.form = form
        # (a state that could not be put back gives a fresh draft: a new rev, so every page fetches it)
        self.rev = data["rev"] if data is not None else (self.rev + 1 if state is not None else 0)
        self._values = {}

    def _state(self) -> dict:
        """What the file keeps: the form's snapshot and the engine's page state (the settings from before the Identity
        preset, the values prodigyplus holds while it locks their boxes, what the model rules set by themselves:
        FAMILY_FLAGS; never the Advanced state)."""
        values = self.form.snapshot(self._values)
        self._values = values
        engine = self.form.rules.page_state()
        return json_safe({"form": values, "preset_snapshot": engine["preset_snapshot"],
                          "prodigyplus_held": engine["prodigyplus_held"], **{k: engine[k] for k in FAMILY_FLAGS}})

    def _save(self, state: dict) -> str | None:
        """Write the file whole or not at all; the reason when it could not be written."""
        if self.path is None:
            return None
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps({"version": VERSION, "rev": self.rev, **state}, indent=1, ensure_ascii=False),
                           encoding="utf-8")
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

    def _notes(self) -> dict[str, str]:
        """The reason texts the engine holds: the picked model's note under a setting it does not take, and the
        greying rules' labels."""
        out: dict[str, list[str]] = {}
        for key, labels in self.form.family_notes.items():
            for label in labels:
                text = str(getattr(label, "text", "") or "")
                if text and text not in out.setdefault(key, []):
                    out[key].append(text)
        for role, keys in NOTE_ROLES.items():
            label = self.form.rules.labels.get(role)
            text = str(getattr(label, "text", "") or "") if label is not None else ""
            for key in keys if text else ():
                if text not in out.setdefault(key, []):
                    out[key].append(text)
        return {k: "\n".join(v) for k, v in out.items() if v}

    def _issue(self, cfg, message: str) -> dict:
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

    def _check(self) -> tuple[dict | None, list[dict]]:
        """(the config, the issues): what the classic page refuses on Save and Start (to_config: "A setting is
        invalid"), else the run's own check (TrainConfig.validate, which includes a race's), on a copy. Never raises:
        whatever goes wrong while checking is an issue, so a GET always answers."""
        try:
            cfg = self.form.to_config()
        except Exception as e:  # noqa: BLE001 - the form holds what to_config refuses: an issue
            text = str(e) if isinstance(e, (TypeError, ValueError)) else f"{type(e).__name__}: {e}"
            return None, [{"message": f"A setting is invalid: {text}"}]
        try:
            config = json_safe(cfg.to_dict())
            check = copy.deepcopy(cfg)
        except Exception as e:  # noqa: BLE001 - (a config that cannot be read back is still an answer)
            return None, [{"message": f"The settings could not be read ({type(e).__name__}: {e})"}]
        _QUIET.threads.add(threading.get_ident())
        try:
            check.validate()
        except (TypeError, ValueError) as e:
            return config, [self._issue(check, str(e))]
        except Exception as e:  # noqa: BLE001 - a check that broke is still a reason the run would not start
            return config, [{"message": f"{type(e).__name__}: {e}"}]
        finally:
            _QUIET.threads.discard(threading.get_ident())
        return config, []

    def _body(self) -> dict:
        config, issues = self._check()  # (first: to_config may notify)
        values = self.form.snapshot(self._values)
        self._values = values
        notes = self._notes()
        fields = {}
        for key in self.keys():
            ctl = self.control(key)
            item: dict = {"enabled": bool(getattr(ctl, "enabled", True))}
            options = getattr(ctl, "options", None)
            if options is not None and getattr(ctl, "kind", None) in rules.CHOICE_KINDS:
                pairs = options.items() if isinstance(options, dict) else ((o, o) for o in options)
                item["options"] = [[json_safe(v), str(label)] for v, label in pairs]
            if key in notes:
                item["note"] = notes[key]
            fields[key] = item
        return {"version": VERSION, "rev": self.rev, "values": json_safe(values), "fields": fields,
                "config": config, "issues": issues, "notices": list(self._notices), "errors": list(self._errors)}

    def get(self) -> dict:
        with self._request():
            return self._body()

    # ---- PATCH
    def _parse(self, body) -> tuple[int, dict]:
        if not isinstance(body, dict) or set(body) - {"rev", "set"}:
            raise BadPatch('The body is {"rev": <the draft\'s rev>, "set": {<key>: <value>, ...}}.')
        rev, changes = body.get("rev"), body.get("set")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise BadPatch("rev is the rev of the draft the change was made on (a whole number, 0 or more).")
        if not isinstance(changes, dict):
            raise BadPatch('set is an object: {<key>: <value>, ...}.')
        known = set(self.keys())
        unknown = sorted(k for k in changes if k not in known)
        refused = sorted(k for k in changes if k in NOT_TAKEN)
        if unknown or refused:
            parts = ([f"not settings of the draft: {', '.join(unknown)}"] if unknown else []) + (
                [f"not taken by a PATCH: {', '.join(refused)} (see the contract)"] if refused else [])
            raise BadPatch("Nothing was changed: " + "; ".join(parts) + ".", unknown + refused)
        return rev, changes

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

    def patch(self, body) -> tuple[int, dict]:
        """(HTTP status, body): 200 with the draft, "skipped" and "overridden"; 400 for a body or key it does not
        take (nothing applied); 409 with the current draft when `rev` is not the draft's."""
        with self._request():
            try:
                rev, changes = self._parse(body)
            except BadPatch as e:
                return 400, {"error": "bad_request", "message": e.message, "keys": e.keys}
            if rev != self.rev:
                return 409, {"error": "rev", "message": f"The draft changed (rev {self.rev}, not {rev}): this is the "
                                                        "draft as it is now; apply the change to it again.",
                             "draft": self._body()}
            before = self._state()
            skipped, asked = [], {}
            try:
                for key in self._order(changes):
                    ctl = self.control(key)
                    why, value = self._refusal(key, ctl, changes[key])
                    if why is not None:
                        skipped.append({"key": key, "reason": why})
                        continue
                    ctl.value = value
                    asked[key] = value
                self.form.rules.settle()
            except Exception as e:  # noqa: BLE001 - checked before setting: a change that still raises leaves the
                was = self.rev  # form half-changed, so the draft goes back to its state before this PATCH
                self._load(before)
                why = f"The change could not be applied ({type(e).__name__}: {e})"
                if self.rev == was:
                    return 500, {"error": "draft", "message": f"{why}; the draft is as it was."}
                # that state could not be put back either: a fresh draft (rev + 1), saved, so a restart does not bring
                # back an older file
                failed = self._save(self._state())
                if failed:
                    self.log(f"[new ui] the settings draft could not be saved: {failed}")
                self.log(f"[new ui] the settings draft was reset: {why}, and the state before it could not be put "
                         "back")
                unsaved = (f" The fresh draft could not be saved ({failed}): until a change is saved, a restart can "
                           "bring back the older saved draft." if failed else "")
                return 500, {"error": "draft", "message": f"{why}, and the draft could not be put back as it was: it "
                                                          "was reset to a fresh draft (the settings are the defaults)."
                                                          + unsaved}
            after = self._state()
            if after != before:
                self.rev += 1
                failed = self._save(after)
                if failed:
                    self._errors.append(f"The draft could not be saved: {failed}")
                    self.log(f"[new ui] the settings draft could not be saved: {failed}")
            overridden = [k for k, v in asked.items() if not same(self.control(k).value, v)]
            out = self._body()
            out["skipped"], out["overridden"] = skipped, overridden
            return 200, out


_SPEC_ORDER: list[str] | None = None


def spec_order() -> list[str]:
    """The keys of the classic page's controls in the page's order (rulztrainer/app/form_controls.json)."""
    global _SPEC_ORDER
    if _SPEC_ORDER is None:
        _SPEC_ORDER = [c["key"] for c in rules.load_spec()["controls"]]
    return _SPEC_ORDER


def taken_keys(form) -> list[str]:
    """The keys a PATCH takes, in the page's order."""
    keys = set(form.w) | set(form.extras)
    order = {k: i for i, k in enumerate(spec_order())}
    return sorted((k for k in keys if k not in NOT_TAKEN), key=lambda k: (order.get(k, len(order)), k))
