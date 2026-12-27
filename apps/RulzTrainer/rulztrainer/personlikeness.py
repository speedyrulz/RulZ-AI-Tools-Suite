"""Per-person likeness checks for a LoRA Isolation run with two or more people (docs/per-person-likeness-plan.md).

Each person (one distinct fused word among the Isolation subjects of kind person) gets its own face and body
references (the run's face_refs / body_refs split by which person's dataset folder holds them), its own probe prompts
(its datasets' probe_face_prompt / probe_body_prompt, else the run's prompt with the person it names swapped for this
one, on the fused form), its own scorers (shallow copies of the run's with that person's references: the models load
once), its own LikenessController (its own floors, ceilings, smoothing, gold, framing and prompt-check baseline) and
its own best checkpoint (<job>_best_<person>.safetensors).

The run's decisions (best checkpoint, early stop, lr control, curriculum, resolution step-up, Keel lookahead) come
from one aggregate LikenessController that is fed, after every probe round, the weakest person's (lowest smoothed
combined score) already smoothed, already normalized face, body and gold face: its combined_ema is the weakest
person's. The person controllers have those run-wide actions turned off; of their actions only the best saves count.

Bleed (a person's face renders scored against another person's face references) is logged and recorded only.

likeness.jsonl keeps one row per probe: the weakest person's record (its raw and normalized scores, seed lists and
scale) with the aggregate's decision fields, plus `people` (every person's own record), `weakest` and `bleed`.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import clarity

log = logging.getLogger("rulztrainer")

MODES = ("auto", "off")
# the aggregate's fields that replace the weakest person's in the flat row and the status: the run's decisions
DECISION_FIELDS = ("best", "best_step", "since_improve", "combined_ema", "lr_factor", "face_bias", "stage",
                   "stage_best", "stage_since_improve", "best_held")
STATE_DECISION_FIELDS = ("best", "best_step", "since_improve", "lr_factor", "face_bias", "stopped", "combined_ema",
                         "stage", "n_stages", "stage_best", "stage_since_improve", "id_loss_vetoed")
RESERVED_KEYS = ("face", "body")  # <job>_best_face / _best_body are the run's face and body bests
OFF_HINT = "or set likeness_per_person off to keep one check over everyone's references"


# ---------------------------------------------------------------- who the people are


def person_key(fused: str) -> str:
    """A person's key in file names and records: the fused word with letters and digits only (no underscores, so
    <job>_best_<person> and step<N>_<person>_face_<K>.png read back unambiguously)."""
    return re.sub(r"[^A-Za-z0-9]", "", str(fused or ""))


def _word(text: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)", re.I)


@dataclass
class Person:
    key: str
    fused: str  # "gweltman"
    subject: str  # what the prompt-check presets call the person ("a man", or its datasets' subject_class)
    roots: list = field(default_factory=list)  # its dataset folders (as the trainer keys them)
    face_prompt: str = ""
    body_prompt: str = ""
    checks: list = field(default_factory=list)  # its probe_checks rows (normalized, fused)
    face_refs: list = field(default_factory=list)
    body_refs: list = field(default_factory=list)


def count_people(by_ds: dict) -> int:
    """How many people the Isolation subjects hold (distinct fused words of kind person), never raising: the mode
    decision uses it, and the keys are checked (group_people) only once per-person mode is on."""
    return len({str(s.fused).lower() for s, _ in by_ds.values() if s.kind == "person"})


def group_people(by_ds: dict) -> list[Person]:
    """The people among the Isolation subjects ({dataset root: (Subject, DatasetSpec)}): one per distinct fused word of
    kind person, in dataset order. Raises ValueError when two people's keys collide."""
    out: dict[str, Person] = {}
    for root, (s, spec) in by_ds.items():
        if s.kind != "person":
            continue
        p = out.get(s.fused.lower())
        if p is None:
            key = person_key(s.fused)
            if not key:
                raise ValueError(f"Per-person likeness: the fused trigger {s.fused!r} has no letters or digits to name "
                                 f"its files by; give its dataset another trigger, {OFF_HINT}")
            if key.lower() in RESERVED_KEYS:
                raise ValueError(f"Per-person likeness: the fused trigger {s.fused!r} would name its files like the "
                                 f"run's {key.lower()} best (<job>_best_{key.lower()}); give its dataset another "
                                 f"trigger, {OFF_HINT}")
            clash = next((q for q in out.values() if q.key.lower() == key.lower()), None)
            if clash is not None:
                raise ValueError(f"Per-person likeness: {clash.fused!r} and {s.fused!r} would share the file name "
                                 f"{key!r}; give one of them another trigger, {OFF_HINT}")
            p = out[s.fused.lower()] = Person(key, s.fused, "")
        p.roots.append(root)
        if not p.subject:
            p.subject = " ".join(str(getattr(spec, "subject_class", "") or "").split())
    for root, (s, _) in by_ds.items():
        p = out.get(s.fused.lower()) if s.kind == "person" else None
        if p is not None and not p.subject:
            p.subject = s.phrase
    return list(out.values())


def mode_on(cfg, n_people: int) -> bool:
    """likeness_per_person auto: on with isolation, two or more people and probes (probe_every, or the reward stage's
    reward_probe_every, with face and/or body references)."""
    if str(getattr(cfg, "likeness_per_person", "auto") or "auto").lower() != "auto":
        return False
    probes = cfg.probe_every > 0 or (cfg.reward_steps > 0 and cfg.reward_probe_every > 0)  # (reward: then refused)
    return bool(cfg.isolation and n_people >= 2 and probes and (cfg.face_refs or cfg.body_refs))


def refusals(cfg, race: bool = False) -> list[str]:
    """What a per-person likeness run does not do yet (v1), as start errors."""
    out = []
    why = f"in a run with per-person likeness checks (two or more people under LoRA Isolation); turn it off, {OFF_HINT}"
    if cfg.id_loss_weight > 0:
        out.append(f"The identity loss (id_loss_weight) is not checked for several people yet {why}")
    if cfg.id_align:
        out.append(f"Identity alignment (id_align) is not checked for several people yet {why}")
    if cfg.reward_steps > 0:
        out.append(f"The reward stage (reward_steps) does not run {why}")
    if cfg.selftrain:
        out.append(f"Self-training (selftrain) does not run {why}")
    if cfg.soup_files:
        out.append(f"The LoRA soup (soup_files) does not run {why}")
    if cfg.noise_files:
        out.append(f"The noise check (noise_files) does not run {why}")
    if cfg.block_audit_every > 0:
        out.append(f"The block audit (block_audit_every) does not run {why}")
    if cfg.probe_async:
        out.append(f"Probes on a second GPU (probe_async) do not run {why}")
    if getattr(cfg, "body_score", "") == "anchored":
        out.append(f"The anchored body score (body_score anchored) does not run {why}; pick another body_score")
    if race or cfg.race:
        out.append(f"An in-process race (race) does not run {why}; Fleet races on vast.ai still work (each instance "
                   "is its own run)")
    return out


# ---------------------------------------------------------------- whose reference is it


def _norm(path) -> str:
    return os.path.normcase(os.path.realpath(str(path))).rstrip("\\/")  # (a symlinked folder: its target)


def owner_of(path, owners: dict) -> tuple[str | None, str | None]:
    """(the deepest dataset folder in `owners` that holds `path`, its owner: a person key or None for a dataset that
    is no person); (None, None) when no dataset folder holds it."""
    p = _norm(path)
    best = None
    for root in owners:
        r = _norm(root)
        if (p == r or p.startswith(r + os.sep)) and (best is None or len(r) > len(_norm(best))):
            best = root
    return (best, owners[best]) if best is not None else (None, None)


def split_refs(refs, owners: dict, kind: str, names: dict) -> dict[str, list[str]]:
    """The run's face or body references (files or folders) split by person: {person key: [image files]}. owners:
    {dataset root: person key, or None for a dataset that is no person}; names: {person key: fused word}. Raises
    ValueError for a reference no person's dataset folder holds."""
    from .facesim import expand_refs

    out: dict[str, list[str]] = {}
    who = ", ".join(sorted(names.values()))
    for p in expand_refs(refs or []):
        root, key = owner_of(p, owners)
        if key is None:
            where = (f"in {root}, a dataset that is not a person (a thing, a style, or one without a trigger)"
                     if root is not None else "outside every dataset folder")
            raise ValueError(f"Per-person likeness: the {kind} reference {p} lies {where}; each {kind} reference must "
                             f"be a photo in its own person's dataset folder ({who}). Untick it in the dataset browser, "
                             f"{OFF_HINT}")
        out.setdefault(key, []).append(str(p))
    return out


# ---------------------------------------------------------------- each person's prompts


def named_people(prompt: str, people) -> list:
    return [q for q in people if prompt and _word(q.fused).search(prompt)]


def swap_person(prompt: str, person: Person, people) -> str:
    """The prompt with the one person it names swapped for `person` (unchanged when it names none or several)."""
    named = named_people(prompt, people)
    if len(named) != 1 or named[0] is person:
        return prompt
    return _word(named[0].fused).sub(lambda _m: person.fused, prompt)


def derive_prompt(run_prompt: str, own: str, person: Person, people, rules, kind: str) -> str:
    """A person's probe prompt of one kind: its own (fused), else the run's (already fused) with the person it names
    swapped for this one; "" when neither exists (no probe of that kind). Raises ValueError when the run's prompt
    names no person or several and this person has none of its own."""
    from .isolation import fuse

    if own:
        prompt = fuse(own, rules)
        named = named_people(prompt, people)
        if named != [person]:  # a prompt that shows someone else would be scored as this person
            what = ("no person" if not named else
                    "several people (" + ", ".join(q.fused for q in named) + ")" if len(named) > 1 else named[0].fused)
            raise ValueError(f"Per-person likeness: the {kind} probe prompt {own!r} set on {person.fused}'s dataset "
                             f"names {what}, not {person.fused} alone (read as {prompt!r}): a person's own probe prompt "
                             f"must name that person and no other, {OFF_HINT}")
        return prompt
    if not run_prompt:
        return ""
    named = named_people(run_prompt, people)
    if len(named) == 1:
        return swap_person(run_prompt, person, people)
    if not named:
        # a preset prompt filled in without a run trigger word (an Isolation run's triggers are per dataset) says
        # "the character" where the trigger goes: that slot becomes this person's fused word
        from .promptcheck import DEFAULT_TRIGGER

        slot = _word(DEFAULT_TRIGGER)
        if slot.search(run_prompt):
            return slot.sub(lambda _m: person.fused, run_prompt)
    what = "no person" if not named else "several people (" + ", ".join(q.fused for q in named) + ")"
    raise ValueError(f"Per-person likeness: the {kind} probe prompt {run_prompt!r} names {what}, and {person.fused} has "
                     f"no {kind} probe prompt of its own: name one person in probe_{kind}_prompt (e.g. "
                     f"{person.fused}), or give {person.fused}'s dataset its own probe_{kind}_prompt, {OFF_HINT}")


def own_prompt(specs, kind: str, person: Person) -> str:
    """The probe prompt of one kind that a person's datasets set ("" for none). Raises ValueError when two of its
    datasets set different ones."""
    found = {" ".join(str(getattr(sp, f"probe_{kind}_prompt", "") or "").split()) for sp in specs} - {""}
    if len(found) > 1:
        raise ValueError(f"Per-person likeness: the datasets of {person.fused} set different {kind} probe prompts "
                         f"({' / '.join(sorted(found))}); set one, or the same in each")
    return next(iter(found), "")


def person_checks(raw_checks, person: Person, people, rules) -> list[dict]:
    """A person's probe_checks rows: the run's entries normalized with this person's fused word and subject (a preset
    names this person), fused, and a prompt of one's own that names one other person swapped to this one."""
    from . import promptcheck
    from .isolation import fuse

    rows = promptcheck.normalize_checks(raw_checks, person.fused, person.subject)
    return [{**row, "prompt": swap_person(fuse(row["prompt"], rules), person, people)} for row in rows]


def plan(cfg, by_ds: dict, rules, raw_checks) -> list[Person]:
    """Every person with its references, prompts and checks, checked: raises ValueError (a start error) for a
    reference outside every person's folder, a person without references, a prompt that cannot be derived."""
    people = group_people(by_ds)
    owners = {root: None for root in by_ds}
    for spec in cfg.dataset_specs():  # datasets without a trigger train as they are: still somebody's folder
        owners.setdefault(str(Path(spec.path)), None)
    for p in people:
        for root in p.roots:
            owners[root] = p.key
    names = {p.key: p.fused for p in people}
    from .dataset import readable_refs

    face = split_refs(readable_refs(cfg.face_refs, cfg), owners, "face", names)
    body = split_refs(readable_refs(cfg.body_refs, cfg), owners, "body", names)
    for p in people:
        p.face_refs, p.body_refs = face.get(p.key, []), body.get(p.key, [])
        if not p.face_refs and not p.body_refs:
            raise ValueError(f"Per-person likeness: {p.fused} has no face reference and no body reference: tick some "
                             f"of its photos (in {', '.join(p.roots)}) as face and/or body references in the dataset "
                             f"browser, {OFF_HINT}")
        specs = [by_ds[r][1] for r in p.roots]
        # a kind the person has no references for gets no probe (nothing could score it), unless its datasets set
        # their own prompt for it, which is still checked
        for kind, refs in (("face", p.face_refs), ("body", p.body_refs)):
            own = own_prompt(specs, kind, p)
            run = getattr(cfg, f"probe_{kind}_prompt") if refs else ""
            setattr(p, f"{kind}_prompt", derive_prompt(run, own, p, people, rules, kind))
        p.checks = person_checks(raw_checks, p, people, rules)
    return people


def sample_person(prompt: str, people) -> str | None:
    """The person a sample prompt names (its key), None with none or several: then the sample stays unscored."""
    named = named_people(prompt, people)
    return named[0].key if len(named) == 1 else None


# ---------------------------------------------------------------- the controllers


def person_config(cfg, person: Person):
    """A person controller's view of the run config: its prompts, subject and checks; the run-wide actions off."""
    return dataclasses.replace(cfg, probe_face_prompt=person.face_prompt, probe_body_prompt=person.body_prompt,
                               probe_subject=person.subject, probe_checks=list(person.checks), likeness_patience=0,
                               resolution_step_up=False, likeness_lr_control=False, likeness_curriculum=False,
                               id_loss_weight=0.0)


def aggregate_config(cfg):
    """The aggregate controller's view: fed scores that are smoothed and normalized already, no framing of its own,
    no face / body best files (they would jump whenever the weakest person changes; the person files cover them)."""
    return dataclasses.replace(cfg, likeness_normalize=False, probe_ema=0.0, likeness_framing=False,
                               likeness_track_best_face=False, likeness_track_best_body=False)


def pick_weakest(recs: dict, order) -> str:
    """The person with the lowest smoothed combined score among those that have one (the flat row's measured fields
    are that person's); the first person when nobody has one. While anybody has no usable score the aggregate does not
    decide at all (PersonLikeness.update), so a person left out here never lets the others drive the run."""
    scored = [k for k in order if recs.get(k) is not None and recs[k].combined_ema is not None]
    if not scored:
        return list(order)[0]
    return min(scored, key=lambda k: recs[k].combined_ema)


@dataclass
class RoundResult:
    flat: object  # the flat ProbeRecord: the weakest's measured fields with the aggregate's decisions (merged_row
    #               adds people / weakest / bleed once the trainer has filled in where and how it was scored)
    records: dict  # {person: ProbeRecord}
    person_actions: dict  # {person: actions}
    actions: dict  # the aggregate's: the run's
    weakest: str
    bleed: dict
    missing: list = field(default_factory=list)  # people without a usable score this probe: the run decided nothing


class PersonLikeness:
    """One LikenessController per person plus the aggregate that decides for the run."""

    def __init__(self, cfg, people: list[Person], ceilings: dict | None = None):
        from .likeness import LikenessController

        self.cfg = cfg
        self.people = {p.key: p for p in people}
        self.order = [p.key for p in people]
        self.controllers = {p.key: LikenessController(person_config(cfg, p), **((ceilings or {}).get(p.key) or {}))
                            for p in people}
        self.aggregate = LikenessController(aggregate_config(cfg))
        self.bleed0: dict[str, float] = {}  # "A>B": the step-0 probe's bleed (the base model)
        self.weakest: str | None = None
        self.last: dict = {}  # {person: its latest ProbeRecord}

    def held(self) -> bool:
        """likeness_best_min_kept: some person's latest prompt check kept less than the limit."""
        limit = float(getattr(self.cfg, "likeness_best_min_kept", 0.0) or 0.0)
        return limit > 0 and any(c.last_kept is not None and c.last_kept < limit for c in self.controllers.values())

    def update(self, step: int, scored: dict, images: list, bleed_raw: dict | None = None) -> RoundResult:
        """One probe round. scored: {person: (face, body, images, seeds)} as _score_probe gives them per person;
        images: every render of the round (the flat row's); bleed_raw: {"A>B": mean raw percent}."""
        recs, acts = {}, {}
        for key in self.order:
            if key not in scored:
                continue
            face, body, imgs, seeds = scored[key]
            recs[key], acts[key] = self.controllers[key].update(step, face, body, imgs, seeds)
        self.last.update(recs)
        weak = pick_weakest(self.last, self.order)
        self.weakest = weak
        w, wc = self.last.get(weak), self.controllers[weak]
        agg = self.aggregate
        bleed = self.bleed(step, bleed_raw or {})
        missing = self.missing(recs)
        if missing:
            # somebody has no usable score (yet, or at this probe): the weakest person is unknown, so the run decides
            # nothing this round (no best, no patience or step-up count, no lr or curriculum move) and the row keeps
            # the aggregate's standing decisions
            log.info("Probe step %d: no usable likeness score for %s, so the run's best, early stop, step-up, lr "
                     "control and curriculum wait for the next probe", step, ", ".join(missing))
            base = w if w is not None else empty_record(step)
            flat = dataclasses.replace(base, step=step, images=list(images or []), **standing(agg),
                                       **clarity.people_fields(recs.values()))
            self._show_clarity(step, flat)
            return RoundResult(flat, recs, acts, {}, weak, bleed, missing)
        # fed the weakest person's smoothed, normalized scores as they are: nothing of an earlier weakest stays
        agg.face_ema = agg.body_ema = agg.gold_ema = None
        agg.has_gold = wc.has_gold
        seeds = {"gold": [w.gold_norm_ema]} if wc.has_gold else None
        agg_rec, actions = agg.update(step, w.face_norm_ema, w.body_norm_ema, images, seeds, hold=self.held())
        flat = dataclasses.replace(w, images=list(images or []),
                                   **{k: getattr(agg_rec, k) for k in DECISION_FIELDS},
                                   **clarity.people_fields(recs.values()))  # (the mean over people, not the weakest's)
        self._show_clarity(step, flat)
        return RoundResult(flat, recs, acts, actions, weak, bleed)

    def _show_clarity(self, step: int, flat) -> None:
        """The aggregate is the run's (and a race row's) controller: its last_clarity, which a race's table reads, is the
        flat row's (the mean over people), not what its own update saw (no pictures)."""
        self.aggregate.last_clarity = {"step": step, **{f: getattr(flat, f, None) for f in clarity.FIELDS}}

    def missing(self, recs: dict) -> list[str]:
        """The people without a usable score: not probed this round, nothing of theirs scored at this probe (every
        render failed), or no smoothed score yet."""
        return [k for k in self.order if k not in recs or recs[k].combined is None or recs[k].combined_ema is None]

    def bleed(self, step: int, raw: dict) -> dict:
        """{"A>B": {"raw": this probe's, "step0": the step-0 probe's}}; the step-0 probe sets the baseline."""
        out = {}
        for pair, v in raw.items():
            if step == 0 and v is not None and pair not in self.bleed0:
                self.bleed0[pair] = v
            out[pair] = {"raw": v, "step0": self.bleed0.get(pair)}
        return out

    def enter_stage(self, stage: int) -> None:
        for c in self.controllers.values():
            c.enter_stage(stage)

    def state(self) -> dict:
        """status["likeness"]: the weakest person's state with the aggregate's decision fields, plus every person's
        own under "people" and "weakest". part_best is empty: the run keeps no face / body best of its own here."""
        key = self.weakest or self.order[0]
        st = dict(self.controllers[key].state())
        agg = self.aggregate.state()
        st.update({k: agg[k] for k in STATE_DECISION_FIELDS if k in agg})
        st["part_best"] = {}
        st["people"] = {k: c.state() for k, c in self.controllers.items()}
        st["weakest"] = self.weakest
        return st

    def resume_state(self) -> dict:
        return {"people": {k: c.resume_state() for k, c in self.controllers.items()}, "bleed0": dict(self.bleed0),
                "weakest": self.weakest}

    def load_resume_state(self, saved: dict | None) -> list[str]:
        """The person controllers, the bleed baselines and the weakest from a training state; returns the people the
        state had nothing for (they start fresh)."""
        saved = saved or {}
        people = saved.get("people") or {}
        fresh = []
        for k, c in self.controllers.items():
            if k in people:
                c.load_resume_state(people[k])
            else:
                fresh.append(k)
        self.bleed0 = dict(saved.get("bleed0") or {})
        if saved.get("weakest") in self.controllers:
            self.weakest = saved["weakest"]
        return fresh


def standing(agg) -> dict:
    """The aggregate's decision fields as they stand (a round it sat out: nothing was held back, nothing decided)."""
    out = {k: getattr(agg, k) for k in DECISION_FIELDS if k != "best_held"}
    out["best_held"] = False
    return out


def empty_record(step: int):
    """A record without scores (a round where nobody was scored)."""
    from .likeness import ProbeRecord

    return ProbeRecord(step, None, None, None, None, None, None, 1.0, 0.0, None, None, 0)


def merged_row(flat, records: dict, weakest: str, bleed: dict) -> dict:
    """The likeness.jsonl row: the flat record (the weakest person's measured fields with the run's decisions) and
    `people` (each person's full record), `weakest` and `bleed`."""
    row = asdict(flat)
    row["people"] = {k: asdict(r) for k, r in records.items()}
    row["weakest"] = weakest
    row["bleed"] = bleed
    return row


def append_row(job_dir: Path, row: dict) -> None:
    with open(Path(job_dir) / "likeness.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- samples

_SAMPLE_INDEX = re.compile(r"step\d{6}_(\d+)\.png$")


def score_samples(paths, step: int, prompts, people, scorers: dict, controllers: dict, face_weight: float,
                  body_weight: float, job_dir: Path | None = None) -> list[dict]:
    """The samples' likeness scores, each against the person its prompt names (prompts: the run's sample prompts, a
    sample's index read from its file name step<N>_<i>.png): one row per sample (facesim.FaceScore's fields plus
    "person", "" when the prompt names no person or several: unscored), on that person's scale. Appended to
    face_scores.jsonl when job_dir is given."""
    from .facesim import FaceScore, combine

    rows = []
    for n, p in enumerate(paths):
        m = _SAMPLE_INDEX.search(Path(p).name)
        i = int(m.group(1)) if m else n
        prompt = prompts[i] if 0 <= i < len(prompts) else ""
        key = sample_person(prompt, people)
        face_sc, body_sc = scorers.get(key, (None, None)) if key else (None, None)
        s = (face_sc.score(p, step, i, qc=True) if face_sc is not None
             else FaceScore(step, str(p), i, 0, None, None, None))
        if not key:
            s.skipped = "its prompt names " + ("several people" if named_people(prompt, people) else "no person")
        if body_sc is not None:
            s.body_percent, s.body_ratios = body_sc.score(p)
        s.combined_percent = combine(s.percent, s.body_percent, face_weight, body_weight)
        ctrl = controllers.get(key) if key else None
        if ctrl is not None and ctrl.normalize:
            s.face_norm, s.body_norm = ctrl.norm("face", s.percent), ctrl.norm("body", s.body_percent)
            s.combined_norm = combine(s.face_norm, s.body_norm, face_weight, body_weight)
        row = {**asdict(s), "person": key or ""}
        rows.append(row)
        fmt = lambda v: "n/a" if v is None else f"{v:.1f}%"  # noqa: E731
        log.info("Similarity step %d sample %d [%s]: face %s | body %s | combined %s%s", step, i, key or "no person",
                 fmt(s.percent), fmt(s.body_percent), fmt(s.combined_percent),
                 f" ({s.skipped})" if s.skipped else "")
    if job_dir is not None:
        with open(Path(job_dir) / "face_scores.jsonl", "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    return rows


# ---------------------------------------------------------------- scorers


def scorer_copy(base, refs):
    """A person's scorer: a shallow copy of the run's (the models are shared, loaded once) with that person's
    references. Every scorer's set_references rebinds its reference attributes (refs, profile, gold refs, ceilings),
    so the run's scorer keeps its own."""
    c = copy.copy(base)
    if hasattr(c, "hold"):  # SMPL-X: keep NLF on the GPU for the whole reference batch
        with c.hold():
            c.set_references(refs)
    else:
        c.set_references(refs)
    return c


def guard_scorer(scorer, kind: str) -> None:
    """In per-person mode the run's own scorer holds everyone's references mixed: its score() raises, so a call site
    that was not converted cannot score against the mixed pool unnoticed. (Its faces() / boxes() / landmarks() stay:
    it is still the dataset's face detector.) Call after the copies are made: copy.copy carries this attribute."""
    def refuse(*_a, **_k):
        raise RuntimeError(f"Per-person likeness: the run's {kind} scorer holds every person's references; score with "
                           "a person's scorer (trainer.person_scorers)")

    scorer.score = refuse


def ceilings_of(face_scorer, body_scorer) -> dict:
    """A person's LikenessController ceilings (raw percent) from its scorers, as trainer._controller_ceilings."""
    out = {}
    for key, scorer in (("face_ceiling", face_scorer), ("body_ceiling", body_scorer)):
        sim = getattr(scorer, "ref_self_similarity", None) if scorer is not None else None
        if sim is not None:
            out[key] = float(sim) * 100.0
    sim = getattr(face_scorer, "gold_self_similarity", None) if face_scorer is not None else None
    if sim is not None:
        out["gold_ceiling"] = float(sim) * 100.0
    return out
