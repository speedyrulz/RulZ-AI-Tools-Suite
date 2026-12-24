"""The Check tool's caption findings (docs/new-ui-contract.md, "Phase 5: Datasets"): the same caption on several
pictures, captions that are probably too long for the picked model, and words found in nearly every caption. Pure text
work: no model, no tokenizer (those need the model files), so lengths are an estimate and the page says "probably".
Worked out at every look and never saved: check.json is only marked old when pictures change, so a saved copy would go
stale when a caption is edited."""
from __future__ import annotations

import math
import re

# Models that read a fixed number of tokens whatever max_token_length says (Arch.max_text_tokens and each family's
# text encoding; tests/test_captioncheck.py holds these against them).
FIXED_TOKENS = {"sdxl": 77, "anima": 512, "wan22_5b": 512, "wan22_14b": 512, "wan22_14b_i2v": 512, "ltx2": 1024,
                "ltx25": 1024}
# Models where max_token_length counts, up to a cap of their own.
CAPPED_TOKENS = {"krea2": 512, "zimage": 512, "flux2_klein": 512, "flux2_klein4b": 512, "flux3_klein": 8192,
                 "ideogram4": 2048, "ideogram46": 2048, "ostris_mgit": 256, "pan2": 1536}
DEFAULT_TOKENS = 1024  # TrainConfig.max_token_length
SPECIAL_TOKENS = 2  # the start and end marks an encoder adds (SDXL's 77 include them)

COMMON_SHARE = 0.9  # a word in this share of the captions is "in nearly every caption"
COMMON_MIN_CAPTIONS = 10  # fewer captions say nothing about what is common
SHOWN_CHARS = 160

# Words every caption has: they say nothing about what the LoRA would tie to the subject.
STOPWORDS = frozenset((
    "a an the of in on at to from by for with without and or but is are was were be been being has have had it its this "
    "that these those her his their she he they them as into onto over under near very while who whom which there here "
    "some any one two up down out off not no so than then too also can will would").split())
CLASS_WORDS = frozenset({"woman", "man", "person"})

_WORDS = re.compile(r"[^\W\d_]+")
_PIECES = re.compile(r"[^\W\d_]+|\d|_|[^\w\s]")


def token_limit(family: str, max_token_length=None) -> int | None:
    """How many tokens of a caption the model reads; None when the model is not known."""
    if not family:
        return None
    if family in FIXED_TOKENS:
        return FIXED_TOKENS[family]
    try:
        n = int(max_token_length or DEFAULT_TOKENS)
    except (TypeError, ValueError):
        n = DEFAULT_TOKENS
    if family == "pan2" and n == DEFAULT_TOKENS:  # (PAN 2 reads its own 1536 while the setting is at its default)
        return CAPPED_TOKENS["pan2"]
    return min(n, CAPPED_TOKENS[family]) if family in CAPPED_TOKENS else n


def estimate_tokens(text: str) -> int:
    """A rough token count: a word is one token (a long one more, one per 8 letters), every digit and punctuation
    mark one, a letter of a script written without spaces one; plus the start and end marks."""
    n = SPECIAL_TOKENS
    for piece in _PIECES.findall(text):
        if ord(piece[0]) >= 0x2E80:  # Chinese, Japanese, Korean: a run of letters is many tokens
            n += len(piece)
        else:
            n += math.ceil(len(piece) / 8)
    return n


def words(text: str) -> set[str]:
    return {w for w in _WORDS.findall(text.casefold()) if len(w) > 1}


def fold(text: str) -> str:
    """The text compared for "the same caption": case and runs of spaces and line breaks do not count."""
    return " ".join(text.split()).casefold()


def check(rows, limit: int | None, trigger="", caption_lines: bool = False) -> dict:
    """rows: (picture name, caption text, is_json) per picture. trigger: the trigger word (or a list of them) the run
    adds itself: it counts towards a caption's length and is never reported as common. caption_lines: each line of a
    text caption is a caption of its own at training time, so the longest one is measured.

    {"limit", "repeated": [{"text", "pictures"}], "too_long": [{"name", "tokens"}], "common": [{"word", "count", "of",
    "pictures"}]}. A JSON caption is only checked for repeats: its keys would count as words and tokens."""
    triggers = [str(t).strip() for t in ([trigger] if isinstance(trigger, str) else trigger or []) if str(t).strip()]
    ignored = STOPWORDS | CLASS_WORDS | {w for t in triggers for w in words(t)}
    added = max((estimate_tokens(t + ",") - SPECIAL_TOKENS for t in triggers), default=0)
    same: dict[str, list] = {}
    too_long, plain = [], []
    for name, text, is_json in rows:
        key = fold(text)
        if not key:
            continue
        same.setdefault(key, [text.strip(), []])[1].append(name)
        if is_json:
            continue
        lines = [x for x in text.splitlines() if x.strip()] if caption_lines else [text]
        tokens = max(estimate_tokens(x) for x in lines) + added
        if limit is not None and tokens > limit:
            too_long.append({"name": name, "tokens": tokens})
        plain.append((name, words(text) - ignored))
    repeated = [{"text": text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS] + "...", "pictures": names}
                for text, names in same.values() if len(names) > 1]
    repeated.sort(key=lambda r: -len(r["pictures"]))
    common = []
    if len(plain) >= COMMON_MIN_CAPTIONS:
        found: dict[str, list] = {}
        for name, has in plain:
            for w in has:
                found.setdefault(w, []).append(name)
        need = math.ceil(COMMON_SHARE * len(plain) - 1e-9)
        common = [{"word": w, "count": len(names), "of": len(plain), "pictures": names}
                  for w, names in sorted(found.items(), key=lambda kv: (-len(kv[1]), kv[0])) if len(names) >= need]
    return {"limit": limit, "repeated": repeated, "too_long": too_long, "common": common}
