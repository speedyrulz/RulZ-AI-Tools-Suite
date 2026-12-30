"""The "Ready to train?" summary: what the page already knows, sorted into what to fix first and what is worth a look.

Pure: it reads no file and starts nothing. It gets the scan, the recommendation and the results of the existing checks
with their state, and it says by name every check that is still running, was not run or is out of date, so that
"Nothing found" is never read as "all is well". Limits are the scan's own and the chosen model's knowledge rules;
nothing is invented here, and nothing here blocks anything.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .dataset_scan import duplicates_line, small_line
from .recommend import CLIP_MODELS, JSON_CAPTION_MODELS, NO_VRAM_WARNING
from .yourruns import GUESS_WARNING

FIX = "Fix first"
LOOK = "Worth a look"
NONE = "Nothing found"

# the state of a check
DONE, RUNNING, NOT_RUN, OUT_OF_DATE = "done", "running", "not run", "out of date"

SCAN_CHECK = "folder scan"
CAPTION_CHECK = "caption check"
TRAINER_CHECK = "trainer's dataset check"
REC_CHECK = "recommendation"
LIMITS_CHECK = "photo count and resolution limits"

FILES_LISTED = 50  # file names an item holds before "and N more"
_REPEAT_PREFIX = re.compile(r"^\d+[_ \-]+(?P<word>[^\W\d_]+)$")  # "10_anna": the repeat count of a kohya folder name
_PLAIN = " -'\u2019"  # besides letters, what a name may hold
TRIGGER_KNOWN = ("The knowledge base advises against digits or symbols in a trigger word: they can print as text on "
                 "signs and logos.")
TRIGGER_UNKNOWN = "Check that it is the word you meant."


@dataclass
class Item:
    level: str                     # FIX or LOOK
    text: str
    files: list = field(default_factory=list)  # file names, at most FILES_LISTED
    more: int = 0                  # file names left out of `files`
    covered: bool = False          # the recommendation card's warnings already say this: the text is not repeated
    short: str = ""                # what the file names are, shown instead of the text when it is covered
    fix: str = ""                  # a cleaned trigger word to offer as a button
    vram: bool = False             # offer the Detect button


@dataclass
class Report:
    level: str
    line: str                      # the overall line, naming what is not finished
    items: list                    # Item, FIX first
    elsewhere: int = 0             # items whose text is only in the recommendation card
    complete: bool = False         # every check ran and is current


def trigger_problem(trigger: str) -> bool:
    """Digits, or characters that are no letter (with its marks), space, hyphen or apostrophe."""
    letter = False  # the last character was a letter, or a mark on one (accents, vowel signs)
    for c in unicodedata.normalize("NFC", trigger):
        if letter and unicodedata.category(c).startswith("M"):
            continue
        letter = c.isalpha()
        if not (letter or c in _PLAIN):
            return True
    return False


def cleaned_trigger(trigger: str) -> str:
    """The word to offer instead, only where it is clear ("10_anna" -> "anna"), else ""."""
    match = _REPEAT_PREFIX.match(trigger.strip())
    return match["word"] if match else ""


def _knows_trigger_advice(knowledge) -> bool:
    general = getattr(knowledge, "general", None)
    facts = general.get("general_facts") if isinstance(general, dict) else None
    return any("digits or symbols" in str(f.get("text", "")) for f in facts or [] if isinstance(f, dict))


def _limits(knowledge, model_id: str) -> dict:
    """{"few": n, "many": n, "low_mp": x} from the model's rules that hang on that one condition."""
    model = knowledge.models.get(model_id) if knowledge is not None else None
    found: dict = {}
    names = {"images_max": "few", "images_min": "many", "median_mp_max": "low_mp"}
    for rule in model.adjust if model is not None else []:
        if len(rule.when) == 1:
            (key, value), = rule.when.items()
            if key in names:
                found[names[key]] = value
    return found


def _names(paths: list, several: bool) -> list:
    return [f"{p.parent.name}/{p.name}" if several else p.name for p in map(Path, paths)]


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def assess(*, knowledge, model_id: str, scan, scan_state: str, trigger: str, vram_gb, rec, rec_state: str,
           caption_state: str, caption_issues: list, caption_warning: str, trainer_checks: list,
           trainer_state: str = NOT_RUN) -> Report:
    """scan_state / rec_state / caption_state: DONE, RUNNING, NOT_RUN or OUT_OF_DATE. trainer_checks: one (folder name,
    state, framing view or None) per dataset folder; trainer_state is used when there is none."""
    items: list[Item] = []
    warned = list(rec.warnings) if rec is not None else []

    def add(level: str, text: str, covers: str = "", **extra) -> None:
        items.append(Item(level, text, covered=bool(covers) and covers in warned, **extra))

    if not vram_gb:
        add(FIX, "GPU memory is empty, so the settings are not fitted to your card.", NO_VRAM_WARNING, vram=True)

    if trigger and trigger_problem(trigger):
        why = TRIGGER_KNOWN if _knows_trigger_advice(knowledge) else TRIGGER_UNKNOWN
        add(LOOK, f'The trigger word "{trigger}" has digits or symbols. {why}', fix=cleaned_trigger(trigger))

    if scan is not None:
        _from_scan(scan, knowledge, model_id, warned, add)

    if scan is not None and caption_state == DONE:
        n = len(caption_issues) + bool(caption_warning)
        if n:
            add(LOOK, f"The caption check found {_count(n, 'problem', 'problems')} (listed below).")

    several = len(trainer_checks) > 1
    for name, state, view in trainer_checks:
        if view is None or state not in (DONE, OUT_OF_DATE):
            continue
        where = f" for {name}" if several else ""
        n = len(view.warnings)
        if n:
            add(LOOK, f"The trainer's dataset check{where} has {_count(n, 'warning', 'warnings')} (listed below).")
        # the knowledge base's rules are not the trainer's words; one the trainer already warns about is not said twice
        warns_closeups = any("close face shot" in w for w in view.warnings)
        n = sum(not (r.id == "few_closeups" and warns_closeups) for r in view.rules)
        if n:
            add(LOOK, f"The knowledge base has {_count(n, 'framing note', 'framing notes')}{where} (listed below).")

    if rec is not None:
        said = {GUESS_WARNING, NO_VRAM_WARNING, caption_warning, *(scan.warnings if scan is not None else [])}
        rest = []
        for w in warned:
            if "will refuse this dataset" in w:
                items.append(Item(FIX, w, covered=True))
            elif w not in said and not (caption_warning and w.startswith("Caption trigger appears")):
                rest.append(w)
        if rest:
            add(LOOK, f"Recommended settings has {_count(len(rest), 'other warning', 'other warnings')}.")

    states = [(SCAN_CHECK, scan_state), (CAPTION_CHECK, caption_state)]
    trainer_states = [s for _n, s, _v in trainer_checks] or [trainer_state]
    states += [(TRAINER_CHECK, s) for s in trainer_states]
    states.append((REC_CHECK, rec_state))
    if knowledge is None or model_id not in knowledge.models:
        states.append((LIMITS_CHECK, NOT_RUN))

    items.sort(key=lambda i: i.level != FIX)
    level = FIX if any(i.level == FIX for i in items) else LOOK if items else NONE
    parts = []
    for state, head in ((RUNNING, "Still running"), (NOT_RUN, "Not run"), (OUT_OF_DATE, "Out of date")):
        names = list(dict.fromkeys(name for name, s in states if s == state))
        if names:
            parts.append(f"{head}: {', '.join(names)}.")
    complete = not parts
    if level == NONE:
        parts.insert(0, "By these checks." if complete else "In the checks that are finished and current.")
    return Report(level, " ".join(parts), items, sum(i.covered and not i.files for i in items), complete)


def _from_scan(scan, knowledge, model_id: str, warned: list, add) -> None:
    if not scan.images and not scan.videos:
        add(FIX, "No images or videos found.", "No images or videos found.")
        return
    standard = re.compile(r"^(No images or videos found\.|\d+ images? ha(?:ve|s) a side below 512 pixels\."
                          r"|\d+ possible duplicate pairs? found\.)$")
    unread = [w for w in scan.warnings if not standard.match(w)]
    if unread:
        add(LOOK, f"The scan could not read {_count(len(unread), 'file or folder', 'files or folders')}.")
    limits = _limits(knowledge, model_id)
    n = scan.image_count
    if n:
        if "few" in limits and n <= limits["few"]:
            add(LOOK, f"Only {_count(n, 'photo', 'photos')}: this model's knowledge treats {limits['few']} or fewer "
                      "as a small set.")
        elif "many" in limits and n >= limits["many"]:
            add(LOOK, f"{n} photos: this model's knowledge treats {limits['many']} or more as a large set.")
        if "low_mp" in limits and 0 < scan.median_mp <= limits["low_mp"]:
            add(LOOK, f"Low resolution: the median photo is {scan.median_mp:.2f} MP (the limit for this model is "
                      f"{limits['low_mp']} MP).")
    total, have = len(scan.images), scan.captioned
    videos = model_id in CLIP_MODELS
    if (total or scan.videos) and not scan.captions_ok(json=model_id in JSON_CAPTION_MODELS, videos=videos):
        json_too = model_id in JSON_CAPTION_MODELS
        if videos or not total:
            total += len(scan.videos)
            have += scan.videos_captioned + (scan.videos_json_only if json_too else 0)
        have += scan.json_only if json_too else 0
        add(LOOK, f"Only {have} of {total} files have a caption.")
    several = len(scan.folders) > 1
    if scan.small:
        names = _names(scan.small[:FILES_LISTED], several)
        line = small_line(len(scan.small))
        add(LOOK, line, line, files=names, more=len(scan.small) - len(names), short="small photos")
    if scan.duplicates:
        names = [" and ".join(_names(pair, several)) for pair in scan.duplicates[:FILES_LISTED]]
        line = duplicates_line(len(scan.duplicates))
        add(LOOK, line, line, files=names, more=len(scan.duplicates) - len(names), short="possible duplicates")
