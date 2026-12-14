"""Warnings about a dataset's caption files, shown before training starts."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from .dataset_scan import DatasetScan

SHORT_WORDS = 3     # a caption with fewer words than this says too little to be useful
LONG_WORDS = 200    # above this, the text encoder may cut the caption off
_HAIR = ('black', 'brown', 'red', 'blonde', 'blond', 'auburn', 'grey', 'gray', 'white', 'silver')
_EYES = ('blue', 'green', 'brown', 'hazel', 'grey', 'gray', 'amber', 'dark')
# Phrases that describe a person's fixed traits (hair and eye colours, freckles), as lower-case words.
TRAIT_WORDS = (tuple(f'{colour} hair' for colour in _HAIR)
               + ('blonde', 'blond', 'brunette', 'redhead', 'ginger')
               + tuple(f'{colour} eyes' for colour in _EYES)
               + ('freckles',))
# Longest phrases first, so "blonde hair" is one phrase and not "blonde" plus "hair".
_TRAIT_RE = re.compile(r'(?<!\w)(' + '|'.join(
    r'\s+'.join(re.escape(word) for word in phrase.split())
    for phrase in sorted(TRAIT_WORDS, key=len, reverse=True)) + r')(?!\w)', re.IGNORECASE)


@dataclass
class CaptionIssue:
    kind: str          # "no_trigger" | "too_short" | "too_long" | "fixed_trait"
    files: list[Path]  # the image files whose caption has the issue, in scan order
    detail: str        # one plain-English line for the UI, with the count


def _words(caption: str) -> list[str]:
    return [piece for piece in re.split(r'[\s,]+', caption) if piece]


def _captions(n: int) -> str:
    return '1 caption' if n == 1 else f'{n} captions'


def check_captions(scan: DatasetScan, trigger: str | None = None) -> list[CaptionIssue]:
    captioned = [image for image in scan.images if image.caption is not None]
    if not captioned:
        return []
    issues = []
    wanted = (trigger if trigger else scan.trigger_found or '').strip()
    if wanted:
        trigger_re = re.compile(r'(?<!\w)' + re.escape(wanted) + r'(?!\w)', re.IGNORECASE)
        missing = [image.path for image in captioned if not trigger_re.search(image.caption)]
        if missing:
            verb = 'does' if len(missing) == 1 else 'do'
            issues.append(CaptionIssue('no_trigger', missing,
                                       f"{_captions(len(missing))} {verb} not contain the trigger word '{wanted}'."))
    short = [image.path for image in captioned if len(_words(image.caption)) < SHORT_WORDS]
    if short:
        verb = 'is' if len(short) == 1 else 'are'
        issues.append(CaptionIssue('too_short', short,
                                   f'{_captions(len(short))} {verb} too short (fewer than {SHORT_WORDS} words).'))
    long = [image.path for image in captioned if len(_words(image.caption)) > LONG_WORDS]
    if long:
        verb = 'is' if len(long) == 1 else 'are'
        issues.append(CaptionIssue('too_long', long,
                                   f'{_captions(len(long))} {verb} too long (more than {LONG_WORDS} words). '
                                   'The text encoder may cut off the end.'))
    traits = Counter()
    files = []
    for image in captioned:
        phrases = list(dict.fromkeys(' '.join(match.lower().split()) for match in _TRAIT_RE.findall(image.caption)))
        if phrases:
            traits.update(phrases)
            files.append(image.path)
    if files:
        top = ', '.join(phrase for phrase, _ in traits.most_common(3))
        verb = 'describes' if len(files) == 1 else 'describe'
        issues.append(CaptionIssue('fixed_trait', files,
                                   f'{_captions(len(files))} {verb} fixed traits ({top}). The LoRA may then need '
                                   'those words in the prompt to show them; leave them out of captions if they '
                                   'never change.'))
    return issues
