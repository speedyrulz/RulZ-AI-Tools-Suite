"""Hints from your runs of OTHER people: what the runs you marked Good used, against the ones you marked Bad.

Pure: it reads the history answer and the marks Your runs has loaded already (nothing is read from disk here).
Marks only: OK marks, blind votes and scores are not used.

Who is a person: the trigger word with the dataset folder names (a vast.ai "_<8 hex>" ending, a "10_" repeat count
and a "_v2" version are dropped). Two runs are of the same person when they share a folder name that names somebody; or
have the same trigger and it names somebody (not "ohwx", "sks", "woman" and the like, which many people share); or the
triggers are equal and one of them has no folders; or they share a folder name such as "closeups", at least one of them
has no folder that names somebody, and the triggers are equal or one is missing. Every run in the history can link
folders that name somebody to each other, marked or not. Where in doubt they are one person, so people are never counted
twice. A run with neither trigger nor folder cannot be told apart and is only counted. The person on the page is left
out by the same rule.

A setting's value is a hint when Good runs of at least MIN_PEOPLE people used it AND the share of people who used it
in Good runs is higher than the share in Bad runs (share: of the people whose Good, or Bad, runs have that setting).
A person counts once per value however many runs they have. learning_rate is compared only among runs with the page's
optimizer; lora_rank, lora_alpha and the LoKr / OFT settings only among runs with the page's network_type.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import advisor, marks as marks_mod, race, yourruns
from .recommend import coerce
from .trainer_keys import DEFAULTS, KEYS

MIN_PEOPLE = 2  # other people whose Good runs share a value before it is a hint
# the settings that only mean something with these network types (a part of the type's name)
_TYPE_PART = {'lokr_factor': ('lokr',), 'oft_block_size': ('oft',), 'boft_stages': ('boft',)}
_BY_TYPE = ('lora_rank', 'lora_alpha', *_TYPE_PART)
# words that name nobody, besides advisor._NOT_NAMES: placeholder triggers many people share, and subfolder names
_SHARED_WORDS = frozenset((
    "ohwx sks zwx txcl ukj shs xyz tok token trigger subj "
    "closeups up ups portraits headshot half waist fullbody upperbody shot shots front back side profile angle angles "
    "smile outfit outfits casual reg regs regularization regularisation val validation heldout holdout eval control "
    "extra extras more mix mixed original originals edited upscaled").split())


@dataclass
class OtherRun:
    run: yourruns.YourRun  # mark is 'good' or 'bad', config its saved settings
    person: int  # the same number for the same person


@dataclass
class Pool:
    runs: list[OtherRun] = field(default_factory=list)  # marked Good or Bad, of other people, with saved settings
    no_settings: int = 0  # marked Good or Bad without saved settings (not used)
    no_person: int = 0  # marked Good or Bad, neither trigger nor folder (not used)
    page_known: bool = True  # False: the page has neither trigger nor folder, so nothing can be told apart

    def people(self, mark: str) -> int:
        return len({r.person for r in self.runs if r.run.mark == mark})


@dataclass
class Hint:
    key: str
    value: object
    good_people: int
    good_runs: int
    bad_people: int
    bad_runs: int
    current: object  # the recommendation's value (else the trainer default), None without either
    within: str = ''  # which runs were compared, for the settings compared only among some

    @property
    def agrees(self) -> bool:
        return self.current is not None and yourruns.same_value(self.value, self.current)


def _plain(name) -> str:
    return re.sub(r'[\s_.\-]+', '', str(name or '').casefold())


def _names_somebody(text: str) -> bool:
    nobody = advisor._NOT_NAMES | _SHARED_WORDS
    return any(w.lower() not in nobody and not re.fullmatch(r'v?\d+(?:px|x\d+|k|mp)?', w, re.I)
               for w in re.split(r'[\s_.,\-]+', text) if w)


def _identity(trigger, folders) -> tuple[str, frozenset, frozenset, bool]:
    """(trigger, folder names, the folder names that name somebody, whether the trigger names somebody)."""
    names, telling = set(), set()
    for folder in folders or []:
        if not isinstance(folder, str) or not folder.strip():
            continue
        name = re.sub(r'^\d+_', '', race.folder_name(folder))
        name = re.sub(r'(?i)(?<=[^\s_.\-])[\s_.\-]+v\d+$', '', name)
        plain = _plain(name)
        if plain:
            names.add(plain)
            if _names_somebody(name):
                telling.add(plain)
    trigger = trigger if isinstance(trigger, str) else ''
    return _plain(trigger), frozenset(names), frozenset(telling), _names_somebody(trigger)


def _same_person(a: tuple, b: tuple) -> bool:
    same_trigger = bool(a[0]) and a[0] == b[0]
    if a[2] & b[2] or (same_trigger and a[3]):
        return True
    if a[1] & b[1] and not (a[2] and b[2]):
        return a[0] == b[0] or not a[0] or not b[0]
    return same_trigger and not (a[1] and b[1])


def collect(history: dict, marks: dict, model_id: str, trigger: str | None, folders: list) -> Pool:
    """The Good and Bad runs of `model_id` of people other than the one on the page (trigger, folders). Running runs
    and races are left out, as in Your runs. Never raises on odd entries (they are skipped)."""
    page = _identity(trigger, folders)
    if not (page[0] or page[1]):
        return Pool(page_known=False)
    entries = [e for e in ((history or {}).get('runs') or []) if isinstance(e, dict) and e.get('id')]
    marks = marks if isinstance(marks, dict) else {}
    records = yourruns._folder_records(entries)
    run_marks = yourruns._run_marks(marks)
    pool = Pool()
    found: list[tuple[yourruns.YourRun, tuple]] = []
    links: set[tuple] = set()  # every run's folders, of any model and mark: they tie one person's folders together
    for e in entries:
        try:
            config = dict(e['config']) if isinstance(e.get('config'), dict) else {}
            who = _identity(e.get('trigger') or config.get('trigger_word'), list(e.get('datasets') or []))
            if who[2]:
                links.add(who)
            if str(e.get('arch') or '') != model_id or e.get('state') == 'running' or e.get('race'):
                continue
            mark = yourruns._mark_of(e, marks, records, run_marks)
            if mark not in ('good', 'bad'):
                continue
            if not any(config.get(k) is not None for k in yourruns.COPYABLE):
                pool.no_settings += 1
                continue
            if not (who[0] or who[1]):
                pool.no_person += 1
                continue
            found.append((yourruns.YourRun(str(e['id']), str(e.get('job') or ''), yourruns._number(e.get('started')),
                                           mark, None, config=config), who))
        except Exception:  # noqa: BLE001 - an odd entry is skipped
            continue
    groups: list[list[tuple]] = []  # identities, one list per person
    for who in links | {who for _, who in found}:
        hits = [g for g in groups if any(_same_person(who, other) for other in g)]
        merged = [who] + [other for g in hits for other in g]
        groups = [g for g in groups if g not in hits] + [merged]
    for number, group in enumerate(groups):
        if not any(_same_person(page, who) for who in group):
            members = set(group)
            pool.runs += [OtherRun(run, number) for run, who in found if who in members]
    pool.runs.sort(key=lambda r: (-(r.run.started or 0.0), r.run.id))
    return pool


def _value(key: str, value):
    """The value as the trainer types it, None when there is none or it cannot be used."""
    if value is None or key not in KEYS:
        return None
    try:
        typed = coerce(key, value)
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
    return None if isinstance(typed, float) and not math.isfinite(typed) else typed


def hints(pool: Pool, current: dict) -> list[Hint]:
    """The hints for the recommendation `current` (rec.config()), those that differ from it first."""
    optimizer = current.get('optimizer') or DEFAULTS.get('optimizer')
    network = current.get('network_type') or DEFAULTS.get('network_type')
    out = []
    for key in yourruns.COPYABLE:
        runs, within = pool.runs, ''
        if key == 'learning_rate':
            if str(optimizer).lower().startswith('automagic'):
                continue  # it sets the learning rate itself
            runs = [r for r in runs if yourruns.same_value(r.run.config.get('optimizer'), optimizer)]
            within = f'Only runs with optimizer {optimizer}, as recommended.'
        elif key in _BY_TYPE:
            if key in ('lora_rank', 'lora_alpha') and str(network).lower() in ('oft', 'boft'):
                continue  # no rank or alpha there
            if key in _TYPE_PART and not any(p in str(network).lower() for p in _TYPE_PART[key]):
                continue
            runs = [r for r in runs if yourruns.same_value(r.run.config.get('network_type'), network)]
            within = f'Only runs with network_type {network}, as recommended.'
        elif key.startswith('automagic') and not str(optimizer).lower().startswith('automagic'):
            continue
        have = [(r, v) for r in runs if (v := _value(key, r.run.config.get(key))) is not None]
        everyone = {mark: {r.person for r, _ in have if r.run.mark == mark} for mark in ('good', 'bad')}
        values: list = []
        for _, v in have:
            if not any(yourruns.same_value(v, seen) for seen in values):
                values.append(v)
        now = current.get(key, DEFAULTS.get(key))
        for value in values:
            used = [r for r, v in have if yourruns.same_value(v, value)]
            good = [r for r in used if r.run.mark == 'good']
            bad = [r for r in used if r.run.mark == 'bad']
            g, b = {r.person for r in good}, {r.person for r in bad}
            if len(g) < MIN_PEOPLE:
                continue
            if b and len(g) / len(everyone['good']) <= len(b) / len(everyone['bad']):
                continue
            out.append(Hint(key, value, len(g), len(good), len(b), len(bad), now, within))
    return sorted(out, key=lambda h: h.agrees)


def _count(n: int, one: str, many: str) -> str:
    return f'{n} {one if n == 1 else many}'


def line(hint: Hint) -> str:
    bad = 'Bad for none.' if not hint.bad_runs else \
        f'Bad for {hint.bad_people} ({_count(hint.bad_runs, "run", "runs")}).'
    text = (f'{hint.key} {yourruns.fmt_value(hint.value)}: Good for {_count(hint.good_people, "person", "people")} '
            f'({_count(hint.good_runs, "run", "runs")}), {bad}')
    if hint.agrees:
        text += ' The recommendation has the same value.'
    elif hint.current is not None:
        text += f' The recommendation has {yourruns.fmt_value(hint.current)}.'
    return text + (f' {hint.within}' if hint.within else '')


def skipped_text(pool: Pool) -> str:
    """The marked runs that could not be used, in words ('' without any)."""
    parts = []
    if pool.no_settings:
        parts.append(f'{_count(pool.no_settings, "marked run has", "marked runs have")} no saved settings and '
                     f'{"is" if pool.no_settings == 1 else "are"} not counted.')
    if pool.no_person:
        parts.append(f'{_count(pool.no_person, "marked run has", "marked runs have")} no trigger word or dataset '
                     f'folder, so the person cannot be told: not counted.')
    return ' '.join(parts)


def missing_text(pool: Pool) -> str:
    """Why there is no hint."""
    if not pool.page_known:
        return ('No hints from other people: without a trigger word or a dataset folder your runs of this person '
                'cannot be told apart from the others.')
    if pool.people('good') < MIN_PEOPLE:
        text = f'Mark runs of at least {MIN_PEOPLE} other people as Good to see hints here.'
    else:
        text = (f'No hint: no setting is shared by Good runs of {MIN_PEOPLE} other people and more common there than '
                f'in their Bad runs.')
    return f'{text} {skipped_text(pool)}'.strip()


def recipe_runs(pool: Pool) -> list[yourruns.YourRun]:
    """The Good runs of other people a whole recipe can be taken from, newest first."""
    return [r.run for r in pool.runs if r.run.mark == 'good' and yourruns.recipe(None, r.run)]
