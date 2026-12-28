"""Which controls and choices of the Train page cannot be picked now, and because of which other setting (the answer's
`conflicts` and `option_conflicts`; docs/new-ui-contract.md, "Settings that do not go together").

Nothing here is a list of pairs. Every candidate (a switch that is off, each other choice of a select or radio) is tried
on a scratch copy of the draft's form: the value is set the way a click sets it, so the form's own rules run first (picking
prodigyplus sets learning_rate 1, the EMA 0 and the clip 0; fine-tune moves the optimizer), then the trainer's own first
checks (runplan.first_checks) run on the config that gives. A candidate they refuse with another text than the draft's
own is a suspect; it is blocked only when one other setting the page can change makes the refusal go away (the cause:
first a setting the check's message names, then the others not at their default), so a refusal that is only a missing
path or word never blocks anything. Whatever is on or chosen now is never blocked, a cause that cannot be changed on the
page (hidden, greyed out, itself blocked) is no cause, and anything that goes wrong inside leaves that candidate open.

The first refusal of the checks hides the later ones, and the dataset folders are checked in the middle of them: a draft
with no dataset yet would hide every refusal after it. So the dataset check is left out of these tries (and of the
draft's own baseline); the summary's issues, which run it, still stop Start.

The checks skip a rule whose model build is not ready (latechecks.Later), so what they refuse can change once the
builds are done. Here a build is waited for up to WAIT seconds (a layout of a model already loaded in this process
takes a few milliseconds, so most asks settle at once); a build still running after that is skipped. An answer worked
out while any rule was skipped that way is not settled: it is given empty (nothing blocked: a block whose cause might
be a skipped rule is not told) with "pending": true, the caller does not keep it, and the page asks again. The work
stops at the first skipped rule (the build is started by then): what follows would be thrown away."""
from __future__ import annotations

import copy
import re
import time
from typing import Any, Callable, NamedTuple

from rulztrainer import latechecks

from . import rules, schema

BUDGET = 8.0  # seconds a whole answer may take: what is not worked out by then stays open (never blocked)
WAIT = 0.3  # seconds the checks may wait, for each model build they need, before the answer is "pending" (see compute)
CAUSE_TRIES = 60  # the most other settings tried as the cause of one refusal
PEEL = 3  # the most refusals of the draft's own taken away for the tries (Finder.peel)
SKIP_CAUSE = frozenset({"datasets", "race_configs", "merge_loras"})  # (rows: no value to give back)
SWITCHES = ("switch", "checkbox")
PLAIN = (str, int, float, bool, type(None))  # value types a copy can share
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _no_datasets() -> None:
    """Stands in for TrainConfig.validate_datasets on a trial (see the module's text)."""


def copied(cfg):
    """copy.deepcopy of a config, made hundreds of times for one answer: the plain values are taken over as they are
    (a config has some 370 fields, nearly all numbers, texts and switches), the rest is copied by deepcopy, with one
    memo for all of them, so what two fields share stays shared."""
    out = copy.copy(cfg)
    memo = {id(cfg): out}
    for key, value in vars(cfg).items():
        if type(value) not in PLAIN:
            out.__dict__[key] = copy.deepcopy(value, memo)
    return out


def _link_families() -> tuple:
    """webui.link_families: the families a linked file could be (read from a single file, not Wan 2.2 A14B)."""
    from rulztrainer.archs import ARCH_NAMES, arch_by_name
    from rulztrainer.config import WAN22_14B_FAMILIES

    return tuple(n for n in ARCH_NAMES if n not in WAN22_14B_FAMILIES
                 and getattr(arch_by_name(n), "supports_single_files", False))


def guessed_family(cfg) -> bool:
    """The run downloads its model from a link (a race row's counts while the race is on) with the model type on auto:
    the family is only guessed (webui.config_has_link and the model type)."""
    rows = cfg.race_configs if cfg.race and isinstance(cfg.race_configs, list) else []
    linked = bool(str(cfg.transformer_link or "").strip()) or any(
        isinstance(r, dict) and str(r.get("transformer_link") or "").strip() for r in rows)
    return linked and (cfg.model_arch or "auto") == "auto"


def _link_later(cfg) -> bool:
    """webui.blocking's carve-out: with the family only guessed (guessed_family), a refusal that some family a linked
    file could be passes is a warning, not one that blocks."""
    from rulztrainer import runplan

    if not guessed_family(cfg):
        return False
    for family in _link_families():
        trial = copied(cfg)
        trial.model_arch = family
        trial.validate_datasets = _no_datasets
        try:
            runplan.first_checks(trial, wait=WAIT)  # (a build still running after that is skipped: latechecks.watch)
        except Exception:  # noqa: BLE001 - this family refuses it: try the next
            continue
        return True
    return False


def refusal(cfg, own: bool = False) -> str | None:
    """The text the trainer's first checks refuse this config with (runplan.first_checks, without the dataset check),
    None when they pass. They run on a copy unless the caller `own`s cfg and has no more use for it, which then gets the
    refusal without the model link's carve-out. A check that broke is no refusal: it never blocks."""
    from rulztrainer import runplan

    trial = cfg if own else copied(cfg)
    trial.validate_datasets = _no_datasets
    try:
        runplan.first_checks(trial, wait=WAIT)  # (a build still running after that is skipped: latechecks.watch)
        return None
    except (TypeError, ValueError) as e:
        text = str(e) or type(e).__name__
    except Exception:  # noqa: BLE001
        return None
    if own:
        return text
    try:
        return None if _link_later(cfg) else text
    except Exception:  # noqa: BLE001
        return None


def lowered(label: str) -> str:
    """A label inside a sentence: "Optimizer" as "optimizer", "LoRA rank" as it is."""
    word = label.split(" ")[0]
    return label if any(c.isupper() for c in word[1:]) else label[:1].lower() + label[1:]


def shown_number(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def shape(text: str | None) -> str:
    """A refusal without its numbers (a refusal that repeats a value the change moved is still the same refusal)."""
    return re.sub(r"[-+]?\d[\d.e+-]*", "#", text or "")


def same(a, b) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def option_pairs(ctl) -> list[tuple[Any, str]]:
    options = getattr(ctl, "options", None)
    if isinstance(options, dict):
        return [(v, str(label)) for v, label in options.items()]
    return [(v, str(v)) for v in (options or [])]


def _remember_family(engine) -> None:
    """The scratch form's engine gives the same family again for the same model fields: effective_family() reads the
    preset, the model path and the loaded model type only, and works the family out from them with regular expressions
    on every call, which the lora_blocks boxes and text ask for ten thousands of times in one answer (each box that
    changes asks n_blocks()). Kept on this form only, keyed on those three inputs."""
    real, kept = engine.effective_family, {}

    def effective_family() -> str:
        try:
            w = engine.w
            key = (w["model_preset"].value, w["model_path"].value if w.get("model_path") is not None else "",
                   getattr(engine, "explicit_arch", None))
            if key not in kept:
                kept[key] = real()
            return kept[key]
        except Exception:  # noqa: BLE001 - an input this does not know (unhashable...): ask the engine
            return real()

    engine.effective_family = effective_family


class Scratch:
    """One scratch form made from a whole copy of the draft (Draft.conflicts_for): its values, the engine's page
    state and the loaded model type put back as the draft's restore puts them, and the greying the draft's load runs
    after them. reset() puts it back after a try; when a try left something a restore does not undo, it is made again."""

    def __init__(self, make_form: Callable[[], Any], state: dict):
        self.make, self.state = make_form, state
        origins = frozenset(state.get("origins") or ())
        self.alpha_follows = lambda: "lora_alpha" not in origins
        self.dirty = False
        self.touched: list = []  # (key, the value it held) of what the last try set
        self.prefix: list = []  # (key, value) set before every try (Finder.peel)
        self.build()

    def put_back(self, form) -> None:
        state = self.state
        engine = state.get("engine") or {}
        form.restore_base(state.get("base"))
        form.restore(state["form"], explicit_arch=engine.get("explicit_arch"))
        page = {k: v for k, v in engine.items() if k != "advanced"}
        page["advanced"] = False
        form.rules.restore_page_state(page)
        form.rules.settle()
        for sync in ("sync_alpha_scale", "sync_weight_noise", "sync_module_dropout", "sync_schedule"):
            getattr(form.rules, sync)()
        form.rules.settle()

    def build(self) -> None:
        form = self.make()
        form.rules.alpha_follows_rank = self.alpha_follows
        _remember_family(form.rules)
        self.put_back(form)
        self.form = form
        self.values = form.snapshot()
        self.enabled = self.flags(form)
        self.page = form.rules.page_state()
        self.dirty, self.touched = False, []

    @staticmethod
    def flags(form) -> dict:
        return {k: bool(getattr(c, "enabled", True)) for k, c in {**form.w, **form.extras}.items()}

    def exact(self) -> bool:
        form = self.form
        return form.snapshot() == self.values and self.flags(form) == self.enabled \
            and form.rules.page_state() == self.page

    def reset(self) -> None:
        """Back to the draft's values: the controls the last try set go back first (most tries leave nothing else
        changed), then, when that is not exact, a whole restore, then, when that is not either, a new form."""
        if not self.dirty:
            return
        try:
            for key, value in reversed(self.touched):
                self.control(key).value = value
                self.form.rules.settle()
            if not self.exact():
                self.put_back(self.form)
            if self.exact():
                self.dirty, self.touched = False, []
                return
        except Exception:  # noqa: BLE001 - made again below
            pass
        self.build()

    def control(self, key: str):
        return self.form.w[key] if key in self.form.w else self.form.extras[key]

    def attempt(self, changes: list, gate: Callable[[], bool] | None = None) -> Any:
        """The form after `changes` (key, value) were set one by one, the form's rules settled after each. `gate()` is
        asked before the last one: False leaves it out and the answer is None."""
        self.reset()
        self.dirty = True
        changes = [*self.prefix, *changes]
        for n, (key, value) in enumerate(changes):
            if gate is not None and n == len(changes) - 1 and not gate():
                return None
            ctl = self.control(key)
            self.touched.append((key, ctl.value))
            ctl.value = value
            self.form.rules.settle()
        return self.form

    def evaluate(self, changes: list, e0: str | None, gate: Callable[[], bool] | None = None) -> tuple[str, str | None]:
        """("refused", the text) when the checks refuse the form after `changes` with another text than the draft's
        own (e0), ("ok", None) when they do not, ("unknown", None) when something went wrong or the gate said no."""
        try:
            form = self.attempt(changes, gate)
            if form is None:
                return "unknown", None
            text = refusal(form.to_config())
        except Exception:  # noqa: BLE001 - never blocks
            self.dirty = True
            return "unknown", None
        if text is None or text == e0:
            return "ok", None
        return "refused", text


class Info(NamedTuple):
    """What a control is in the draft as it stands."""
    kind: str
    value: Any
    default: Any
    open: bool  # the page shows it and a person can change it
    multiple: bool
    options: list


class Candidate:
    """A value a person could pick now: a switch on (value True), or one other choice of a select or radio."""
    __slots__ = ("key", "value", "switch", "text", "causes", "found")

    def __init__(self, key: str, value, switch: bool):
        self.key, self.value, self.switch = key, value, switch
        self.text = ""  # what the checks refuse it with
        self.causes: list[dict] = []  # the settings whose change takes the refusal away: {"kind", "by", "to"}
        self.found = None  # the search for them, one at a time (Finder.causes)


class Finder:
    def __init__(self, scratch: Scratch, defaults: dict, labels: dict, order: list[str], deadline: float,
                 cut: Callable[[], bool] | None = None):
        self.s, self.labels, self.deadline, self.cut = scratch, labels, deadline, cut
        self.order = {k: i for i, k in enumerate(order)}
        form = scratch.form
        values = form.snapshot()
        effective = form.rules.effective_family()
        family = rules.visibility_family(values, effective)
        self.keys = sorted({*form.w, *form.extras}, key=lambda k: (self.order.get(k, len(self.order)), k))
        self.info: dict[str, Info] = {}
        for key in self.keys:
            ctl = scratch.control(key)
            kind = str(getattr(ctl, "kind", "other"))
            shown = rules.visible(key, values, effective, family)
            self.info[key] = Info(kind, ctl.value, defaults.get(key), bool(getattr(ctl, "enabled", True)) and shown,
                                  bool(getattr(ctl, "multiple", False)), option_pairs(ctl))
        self.keyset = set(self.keys)
        self.base = form.to_config()
        self.e0 = refusal(self.base)
        self.peeled: list = []
        # the controls whose value is a config field of the same name and set no rule of the engine (every other control
        # is tried on the form only): quick() sets the field on a copy of the config instead of the control
        wired = {k for _role, keys in form.rules.wired for k in keys}
        names = schema._form_keys()
        self.direct = set() if guessed_family(self.base) or self.e0 is not None else {
            k for k in self.keys if k not in wired and names.get(k) == [k] and hasattr(self.base, k)
            and same(getattr(self.base, k), self.info[k].value)}

    def label(self, key: str) -> str:
        return self.labels.get(key) or key

    def quick(self, changes: list) -> tuple[bool, str | None]:
        """(whether it could be tried, the checks' refusal when it was) of the draft's config with `changes` (key,
        value) set on a copy of it as plain fields, no rule of the form run: not tried when a key is not a direct field.
        A way to leave out most of the slow tries on the form, never to decide: what it cannot rule out is tried there."""
        if not all(key in self.direct for key, _ in changes):
            return False, None
        trial = copied(self.base)
        for key, value in changes:
            setattr(trial, key, value)
        return True, refusal(trial, own=True)

    def went_away(self, cand: Candidate, by: str, text: str | None) -> bool:
        """After the setting `by` was changed, the checks gave `text` for the candidate: its refusal is gone. The draft's
        own refusal, no refusal, or another one that does not name `by` (the setting's change did not make it: a race
        with no rows is refused whatever the optimizer is) all count."""
        if text is None or text == self.e0:
            return True
        return shape(text) != shape(cand.text) and by not in self.named(text, "")

    def late(self) -> bool:
        """No more work: the budget is spent, or `cut()` says the answer is not wanted any more or cannot be settled."""
        return time.monotonic() > self.deadline or (self.cut is not None and self.cut())

    def peel(self) -> None:
        """The checks stop at the first refusal, so one the draft has already hides every later one. Each refusal of the
        draft's own is taken away for the tries by giving back the one setting that makes it (up to PEEL of them, the
        ones the message names first, then the others not at their default, as for a candidate's cause); the tries then
        start from there, and e0 is what is left. Nothing of the draft changes: only the scratch form is."""
        prefix: list = []
        text = self.e0
        for _ in range(PEEL):
            if text is None or self.late():
                break
            order = self.named(text, "")
            order += [k for k in self.cause_order(Candidate("", None, False), text)[1] if k not in order]
            step = None
            for key in order[:CAUSE_TRIES]:
                alt = self.give_back(key, True)
                if alt is None:
                    continue
                self.s.prefix = [*prefix, (key, alt[1])]
                status, after = self.s.evaluate([], None)
                if status == "unknown":
                    continue
                if after is None or shape(after) != shape(text) and key not in self.named(after, ""):
                    step = (key, alt[1], after)
                    break
            if step is None:
                break
            prefix.append(step[:2])
            text = step[2]
        self.s.prefix = prefix
        self.peeled, self.e0 = prefix, text

    # ---- the candidates
    def candidates(self) -> list[Candidate]:
        out: list[Candidate] = []
        for key in self.keys:
            i = self.info[key]
            if not i.open or key in SKIP_CAUSE:
                continue
            if i.kind in SWITCHES:
                if not i.value:
                    out.append(Candidate(key, True, True))
            elif i.kind in rules.CHOICE_KINDS and not i.multiple and not isinstance(i.value, list):
                out += [Candidate(key, v, False) for v, _ in i.options if not same(v, i.value)]
        return out

    # ---- the causes
    def give_back(self, key: str, named: bool) -> tuple[str, Any] | None:
        """(the kind of conflict this setting would be the cause of, the value that gives it back), or None: a switch
        that is on goes off ("not_with"), one that is off goes on ("needs": only one the check's message names); any
        other setting not at its default goes back to it."""
        i = self.info[key]
        if key in SKIP_CAUSE or not i.open:
            return None
        if i.kind in SWITCHES:
            if i.value:
                return "not_with", False
            return ("needs", True) if named else None
        if i.kind in rules.CHOICE_KINDS and (i.multiple or isinstance(i.value, list)):
            return None
        if i.kind in rules.CHOICE_KINDS or i.kind in ("number", "input"):
            if i.default is None or same(i.value, i.default):
                return None
            if i.kind in rules.CHOICE_KINDS and not any(same(v, i.default) for v, _ in i.options):
                return None
            return "not_with", i.default
        return None

    def named(self, text: str, skip: str) -> list[str]:
        """The form keys a check's message names (a setting's own name, or the form key that holds a config field), in
        the order the message says them."""
        out: list[str] = []
        for word in _WORD.findall(text):
            key = word if word in self.keyset else schema.form_key_of(word)
            if key and key in self.keyset and key != skip and key not in out:
                out.append(key)
        return out

    def cause_order(self, cand: Candidate, text: str | None = None) -> tuple[list[str], list[str]]:
        """The settings to try as the cause of a refusal (the candidate's, or `text`): those the message names, then the
        others (not at their default, the switches that are on by their default last), both in the page's order."""
        named = self.named(cand.text if text is None else text, cand.key)
        taken = {*named, cand.key}
        differ, on = [], []
        for key in self.keys:
            if key in taken:
                continue
            i = self.info[key]
            if i.kind in SWITCHES:
                if i.value:
                    (on if same(i.value, i.default) else differ).append(key)
            elif i.kind in ("number", "input", *rules.CHOICE_KINDS) and i.default is not None \
                    and not same(i.value, i.default):
                differ.append(key)
        return named, differ + on

    def causes(self, cand: Candidate):
        """Yields each setting whose change takes the cand's refusal away, with the candidate then still pickable: the
        settings the message names first, one by one; then the others, after one try with all of them given back at once
        (when that does not take the refusal away, none of them does alone, and they are not tried one by one)."""
        named, rest = self.cause_order(cand)
        tries = 0

        def tried(key: str, is_named: bool):
            alt = self.give_back(key, is_named)
            if alt is None:
                return None
            changes = [(key, alt[1]), (cand.key, cand.value)]
            known, text = self.quick(changes)
            if known and not self.went_away(cand, key, text):
                return None
            status, text = self.s.evaluate(changes, self.e0, gate=lambda: self.pickable(cand))
            if status != "unknown" and self.went_away(cand, key, text):
                return {"kind": alt[0], "by": key, "to": alt[1]}
            return None

        for key in named:
            if self.late():
                return
            found = tried(key, True)
            if found:
                yield found
        every = [(k, a[1]) for k in rest if (a := self.give_back(k, False)) is not None]
        if not every or self.late():
            return
        status, text = self.s.evaluate([*every, (cand.key, cand.value)], self.e0, gate=lambda: self.pickable(cand))
        if status == "unknown" or not self.went_away(cand, "", text):
            return
        for key in rest:
            if self.late() or tries >= CAUSE_TRIES:
                return
            if self.give_back(key, False) is None:
                continue
            tries += 1
            found = tried(key, False)
            if found:
                yield found

    def more(self, cand: Candidate) -> bool:
        """Looks for the next cause of the candidate's refusal; False when there is none (or no time left)."""
        if cand.found is None:
            cand.found = self.causes(cand)
        try:
            cand.causes.append(next(cand.found))
        except StopIteration:
            return False
        return True

    def pickable(self, cand: Candidate) -> bool:
        """On the scratch form after a cause was changed: the page still shows the candidate's control, it is enabled,
        and a choice is still among its options."""
        try:
            ctl = self.s.control(cand.key)
            if not (getattr(ctl, "enabled", True) and rules.form_visible(self.s.form, cand.key)):
                return False
            return cand.switch or any(same(v, cand.value) for v, _ in option_pairs(ctl))
        except Exception:  # noqa: BLE001
            return False

    # ---- the answer
    def words(self, cand: Candidate, cause: dict) -> dict:
        key = cause["by"]
        i = self.info[key]
        label = self.label(key)
        full, label = label, re.sub(r"\s*\([^)]*\)\s*$", "", label) or label  # (the hint after a label is not said)
        if cause["kind"] == "needs":
            text = f"Needs {label}. Turn that on first."
        elif i.kind in SWITCHES:
            text = f"Not with {label}. Turn that off first."
        elif i.kind in rules.CHOICE_KINDS:
            shown = next((name for v, name in i.options if same(v, i.value)), str(i.value))
            text = f"Not with {label} {shown}. Pick another {lowered(label)} first."
        elif i.kind == "number":
            text = f"Not with {label} {shown_number(i.value)}. Set that back to {shown_number(i.default)} first."
        else:
            text = f"Not with {label}. {'Clear that' if not i.default else 'Set that back'} first."
        return {"kind": cause["kind"], "by": key, "by_label": full, "text": text, "why": cand.text}

    def answer(self, suspects: list[Candidate]) -> dict:
        """The suspects that have a cause, as the page gets them. A cause counts only while what it gives back is not
        blocked itself (a switch to turn on, a choice to go back to), judged round by round on the whole set, so two
        that wait for each other are both left open; a suspect whose causes are all blocked looks for another."""
        live = suspects
        while True:
            on = {c.key for c in live if c.switch}
            options = {(c.key, c.value) for c in live if not c.switch}

            def usable(cause) -> bool:
                if cause["kind"] == "needs":
                    return cause["by"] not in on
                return not any(k == cause["by"] and same(v, cause["to"]) for k, v in options)

            kept = []
            for c in live:
                while not (c.causes and any(usable(x) for x in c.causes)) and not self.late() and self.more(c):
                    pass
                if any(usable(x) for x in c.causes):
                    kept.append(c)
            if len(kept) == len(live):
                break
            live = kept
        out: dict = {"conflicts": {}, "option_conflicts": {}}
        for c in live:
            words = self.words(c, next(x for x in c.causes if usable(x)))
            if c.switch:
                out["conflicts"][c.key] = words
            else:
                out["option_conflicts"].setdefault(c.key, []).append({"value": c.value, **words})
        return out


def compute(state: dict, make_form: Callable[[], Any], defaults: dict, labels: dict, order: list[str],
            budget: float = BUDGET, stop: Callable[[], bool] | None = None) -> dict:
    """{"conflicts": {key: {...}}, "option_conflicts": {key: [{"value", ...}]}} for the draft `state` (a whole copy of
    the draft, Draft._state); `make_form()` makes a fresh form of the same machine; `defaults` is a fresh form's
    snapshot, `labels` the page's labels (draft.spec_labels), `order` its keys in the page's order. Never raises.
    `stop()` is asked between tries: True when the answer is not wanted any more (the draft moved on). An answer that
    was stopped, or that was worked out while a rule of the checks was skipped for want of a model build
    (latechecks.watch), is not settled: it is empty and has "pending": True (see the module's text)."""
    with latechecks.watch() as seen:
        try:
            deadline = time.monotonic() + budget
            finder = Finder(Scratch(make_form, state), defaults, labels, order, deadline,
                            cut=lambda: seen.pending or (stop is not None and stop()))
            finder.peel()
            suspects: list[Candidate] = []
            for cand in finder.candidates():
                if finder.late():
                    break
                tried, text = finder.quick([(cand.key, cand.value)])
                if tried and (text is None or text == finder.e0):
                    continue
                status, text = finder.s.evaluate([(cand.key, cand.value)], finder.e0)
                if status == "refused":
                    cand.text = text or ""
                    suspects.append(cand)
            found = finder.answer(suspects)
        except Exception:  # noqa: BLE001 - the answer never fails
            found = {"conflicts": {}, "option_conflicts": {}}
        try:
            unsettled = seen.pending or (stop is not None and stop())
        except Exception:  # noqa: BLE001
            unsettled = seen.pending
    if unsettled:
        return {"conflicts": {}, "option_conflicts": {}, "pending": True}
    return found
