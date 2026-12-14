"""Tags and words of many captions: counting, finding, renaming and deleting. No Qt and no disk here.

Two ways to read a caption. Tags: the text between commas (also semicolons and line breaks), trimmed, lower
case, inner spaces collapsed. Words: whole words, lower case. A term's count is the number of captions that
contain it, however often it appears in one.
"""
import re
from collections import Counter

from . import check, edits

TAGS, WORDS = "tags", "words"
MODES = [(TAGS, "Tags (comma separated)"), (WORDS, "Words")]

# words left out of the list when "Hide common words" is on
COMMON_WORDS = frozenset(
    "a an the and or of in on with to is are her his its at by for from as this that she he it they their".split())

_SPLIT = re.compile(r"([,;\r\n]+)")  # with the separators kept, so a rewrite keeps them as they were
_WORD = re.compile(r"\w+(?:['\u2019]\w+)*")
_BREAKS = re.compile(r"[,;\r\n]+")


def norm_tag(text):
    """A tag as it is counted: trimmed, lower case, one space between words, no sentence-end punctuation
    ("head and shoulders." is "head and shoulders")."""
    return " ".join(text.lower().split()).rstrip(".!? ")


def tags_of(caption, memo=None):
    """The distinct tags of a caption (empty ones dropped). `memo` (a dict) keeps the cleaned form of each
    raw item between calls, which is most of the time when counting thousands of captions."""
    low = caption.lower()
    if ";" in low or "\n" in low or "\r" in low:
        raw = _BREAKS.split(low)
    else:
        raw = low.split(",")
    if memo is None:
        memo = {}
    found = set()
    for r in raw:
        t = memo.get(r)
        if t is None:
            t = memo[r] = " ".join(r.split()).rstrip(".!? ")
        found.add(t)
    found.discard("")
    return found


def words_of(caption, hide_common=False):
    """The distinct words of a caption."""
    found = set(_WORD.findall(caption.lower()))
    return found - COMMON_WORDS if hide_common else found


def count_terms(captions, mode=TAGS, hide_common=False):
    """([(term, number of captions with it)] most used first, then by name, number of captions that have
    any text). `captions` is a list of strings."""
    counts, filled, memo = Counter(), 0, {}
    for caption in captions:
        if not caption or not caption.strip():
            continue
        filled += 1
        counts.update(tags_of(caption, memo) if mode == TAGS else words_of(caption, hide_common))
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), filled


def _phrase_regex(term):
    parts = term.split()
    if not parts:
        return None
    # the same word boundaries as counting: "can" is not found in "can't", nor "clock" in "o'clock"
    return re.compile(r"(?<!\w)(?<!\w['\u2019])" + r"\s+".join(re.escape(p) for p in parts)
                      + r"(?!\w)(?!['\u2019]\w)", re.I)


def make_matcher(term, mode=TAGS):
    """A function caption -> bool: does the caption contain `term`? Built once for many captions."""
    if mode == TAGS:
        want = norm_tag(term)
        if not want:
            return lambda caption: False
        return lambda caption: want in tags_of(caption)
    rx = _phrase_regex(term)
    if rx is None:
        return lambda caption: False
    return lambda caption: rx.search(caption) is not None


def has_term(caption, term, mode=TAGS):
    return make_matcher(term, mode)(caption)


def _join(items, seps):
    return "".join(i + s for i, s in zip(items, seps))


def _split_items(caption):
    parts = _SPLIT.split(caption)
    items = parts[0::2]
    seps = parts[1::2] + [""]
    return items, seps


def _drop(items, seps, i):
    """Remove item i and the separator after it; the last item takes the one before it along."""
    if i == len(items) - 1 and i > 0:
        seps[i - 1] = ""
    del items[i]
    del seps[i]


def rename_term(caption, old, new, mode=TAGS):
    """`caption` with the tag or word `old` replaced by `new` (as typed, trimmed). A tag that the rename makes
    a second copy of is dropped. The same caption comes back when nothing matches."""
    new = " ".join(new.split()) if mode == WORDS else new.strip()
    if not new:
        return caption
    if mode == WORDS:
        rx = _phrase_regex(old)
        return caption if rx is None else rx.sub(lambda _m: new, caption)
    want, new_key = norm_tag(old), norm_tag(new)
    items, seps = _split_items(caption)
    if not want or not any(norm_tag(i) == want for i in items):
        return caption
    seen_new = False
    i = 0
    while i < len(items):
        key = norm_tag(items[i])
        if key == want:
            raw = items[i]
            lead = raw[:len(raw) - len(raw.lstrip())]
            # the item's own sentence-end mark stays ("blond." -> "blonde."), unless the new text has one
            trail = raw[len(raw.rstrip()):] if new[-1] in ".!?" else raw[len(raw.rstrip(" \t\r\n.!?")):]
            items[i] = lead + new + trail
            key = new_key
        if key and key == new_key:
            if seen_new:
                _drop(items, seps, i)
                continue
            seen_new = True
        i += 1
    return _join(items, seps).strip()


def delete_term(caption, term, mode=TAGS):
    """`caption` without the tag or word `term`. "" when nothing is left; the same caption when nothing
    matches."""
    if mode == WORDS:
        rx = _phrase_regex(term)
        if rx is None:
            return caption
        new, n = rx.subn("", caption)
        if not n:
            return caption
        new = edits.tidy_after_removal(new)
        return new if new.strip(" \t\r\n,;.:!?-") else ""
    want = norm_tag(term)
    items, seps = _split_items(caption)
    if not want or not any(norm_tag(i) == want for i in items):
        return caption
    i = 0
    while i < len(items):
        if norm_tag(items[i]) == want:
            _drop(items, seps, i)
        else:
            i += 1
    out = _join(items, seps).strip()
    return out if any(norm_tag(i) for i in items) else ""


def plan_rename(captions, old, new, mode=TAGS):
    """What renaming `old` to `new` would do to `captions`, a list of (key, caption): ([(key, new caption)],
    [(key, caption, new caption)] for a preview)."""
    changes, preview = [], []
    for key, caption in captions:
        new_caption = rename_term(caption, old, new, mode)
        if new_caption != caption:
            changes.append((key, new_caption))
            preview.append((key, caption, new_caption))
    return changes, preview


def plan_delete(captions, term, mode=TAGS):
    """What deleting `term` would do: (changes, preview, keys of captions that would be left empty and are
    skipped)."""
    changes, preview, empty = [], [], []
    for key, caption in captions:
        new_caption = delete_term(caption, term, mode)
        if new_caption == caption:
            continue
        if not new_caption.strip():
            empty.append(key)
            continue
        changes.append((key, new_caption))
        preview.append((key, caption, new_caption))
    return changes, preview, empty
