"""Tags and words of many captions: counting, finding, renaming and deleting. No Qt and no disk here.

Two ways to read a caption. Tags: the text between commas (also semicolons and line breaks), trimmed, lower
case, inner spaces collapsed. Words: whole words, lower case. A term's count is the number of captions that
contain it, however often it appears in one.
"""
import re
import unicodedata
from collections import Counter

from . import edits

TAGS, WORDS = "tags", "words"
MODES = [(TAGS, "Tags (comma separated)"), (WORDS, "Words")]

# words left out of the list when "Hide common words" is on
COMMON_WORDS = frozenset(
    "a an the and or of in on with to is are her his its at by for from as this that she he it they their".split())

_SPLIT = re.compile(r"([,;\r\n]+)")  # with the separators kept, so a rewrite keeps them as they were
# accents and vowel signs written as characters of their own (Hindi, "e" + accent) belong to the word, but \w
# leaves them out. Not the variation selectors, which follow emoji.
_MARKS = "[" + "".join(c for c in map(chr, range(0x300, 0xFE00)) if unicodedata.category(c) in ("Mn", "Mc")) + "]"
_INNER = "['\u2019\u200c\u200d]"  # joins two parts of one word: an apostrophe, the joiners of Indic text
_PART = rf"\w+(?:{_MARKS}+\w*)*"
_WORD = re.compile(rf"{_PART}(?:{_INNER}{_PART})*")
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


def split_tags(text):
    """The items between the separators, as typed."""
    return _BREAKS.split(text)


def words_of(caption, hide_common=False):
    """The distinct words of a caption."""
    # "\u0130".lower() is two characters that match no caption again; a pattern takes a plain "i" for it
    found = set(_WORD.findall(caption.replace("\u0130", "i").lower()))
    return found - COMMON_WORDS if hide_common else found


def count_terms(captions, mode=TAGS, hide_common=False):
    """([(term, number of captions with it)] most used first, then by name, number of captions that have
    any text). `captions` is a list of strings."""
    counts, filled = _tally(captions, mode, hide_common)
    return _ranked(counts), filled


def _tally(captions, mode, hide_common):
    counts, filled, memo = Counter(), 0, {}
    for caption in captions:
        if not caption or not caption.strip():
            continue
        filled += 1
        counts.update(tags_of(caption, memo) if mode == TAGS else words_of(caption, hide_common))
    return counts, filled


def _ranked(counts):
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


class TermCounter:
    """count_terms() for a list that is counted again and again while a few captions change (the panel during a job):
    only the changed ones are taken out and added. Counting all 20,000 took 0.2 to 0.5 s after every caption."""

    def __init__(self):
        self.clear()

    def clear(self):
        """Forget the last count (and let go of its captions)."""
        self._key, self._captions, self._counts, self._filled = None, [], Counter(), 0

    def count(self, captions, mode=TAGS, hide_common=False):
        key, changed = (mode, bool(hide_common)), None
        if key == self._key and len(captions) == len(self._captions):
            changed = [(a, b) for a, b in zip(self._captions, captions) if a is not b and a != b]
        if changed is None or len(changed) * 4 > len(captions):  # many changes: counting all is less work
            counts, filled = _tally(captions, mode, hide_common)
        else:
            self._key = None  # an error half way must not leave these counts in use
            gone, less = _tally([a for a, _ in changed], mode, hide_common)
            come, more = _tally([b for _, b in changed], mode, hide_common)
            counts, filled = self._counts, self._filled + more - less
            counts.update(come)
            for term, n in gone.items():
                counts[term] -= n
                if not counts[term]:
                    del counts[term]
        self._key, self._captions, self._counts, self._filled = key, list(captions), counts, filled
        return _ranked(counts), filled


def _phrase_regex(term):
    parts = term.split()
    if not parts:
        return None
    # the same word boundaries as counting: "can" is not found in "can't", nor "clock" in "o'clock"
    return re.compile(rf"(?<!\w)(?<!{_MARKS})(?<!\w{_INNER})(?<!{_MARKS}{_INNER})"
                      + r"\s+".join(re.escape(p) for p in parts) + rf"(?!\w)(?!{_MARKS})(?!{_INNER}\w)", re.I)


def make_matcher(term, mode=TAGS):
    """A function caption -> bool: does the caption contain `term`? Built once for many captions."""
    if mode == TAGS:
        want = norm_tag(term)
        if not want:
            return lambda caption: False
        parts = want.split()  # a tag's inner spaces are collapsed, so each word is looked for by itself

        def has_tag(caption):
            low = caption.lower()  # most captions don't hold the text at all: no need to split those into tags
            return all(p in low for p in parts) and want in tags_of(caption)
        return has_tag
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


def _has_break(sep):
    return "\n" in sep or "\r" in sep


def _drop(items, seps, i):
    """Remove item i and the separator after it; the last item takes the one before it along."""
    if i == len(items) - 1 and i > 0:
        seps[i - 1] = ""
    elif i > 0 and _has_break(seps[i]) and not _has_break(seps[i - 1]):
        seps[i - 1] = seps[i]  # the last tag of a line: the line break stays, not the comma before the tag
    del items[i]
    del seps[i]


def rename_term(caption, old, new, mode=TAGS):
    """`caption` with the tag or word `old` replaced by `new` (as typed, trimmed; with commas in it, several
    tags). A tag that the rename makes a second copy of is dropped. The same caption comes back when nothing
    matches."""
    new = " ".join(new.split()) if mode == WORDS else new.strip()
    if not new:
        return caption
    if mode == WORDS:
        rx = _phrase_regex(old)
        return caption if rx is None else rx.sub(lambda _m: new, caption)
    want, new_keys = norm_tag(old), tags_of(new)
    old_items, old_seps = _split_items(caption)
    if not want or not any(norm_tag(i) == want for i in old_items):
        return caption
    items, seps = [], []
    for raw, sep in zip(old_items, old_seps):
        if norm_tag(raw) == want:
            lead = raw[:len(raw) - len(raw.lstrip())]
            # the item's own sentence-end mark stays ("blond." -> "blonde."), unless the new text has one
            trail = raw[len(raw.rstrip()):] if new[-1] in ".!?" else raw[len(raw.rstrip(" \t\r\n.!?")):]
            parts, inner = _split_items(lead + new + trail)
            items += parts
            seps += inner[:-1] + [sep]
        else:
            items.append(raw)
            seps.append(sep)
    seen = set()
    i = 0
    while i < len(items):
        key = norm_tag(items[i])
        if key in new_keys:
            if key in seen:
                _drop(items, seps, i)
                continue
            seen.add(key)
        i += 1
    return _join(items, seps).strip()


def delete_term(caption, term, mode=TAGS):
    """`caption` without the tag or word `term`. "" when nothing is left; the same caption when nothing
    matches."""
    if mode == WORDS:
        rx = _phrase_regex(term)
        if rx is None:
            return caption
        new, n = edits.cut_out(caption, rx)
        if not n:
            return caption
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


def _with_tag(captions, term, mode):
    """The (key, caption) pairs an edit of `term` can change: in Tags mode only captions with the tag, so the others are
    not taken apart. (In Words mode looking for the word is the edit's own search.)"""
    if mode != TAGS:
        return captions
    has = make_matcher(term, mode)
    return [(key, caption) for key, caption in captions if has(caption)]


def plan_rename(captions, old, new, mode=TAGS):
    """What renaming `old` to `new` would do to `captions`, a list of (key, caption): ([(key, new caption)],
    [(key, caption, new caption)] for a preview)."""
    changes, preview = [], []
    for key, caption in _with_tag(captions, old, mode):
        new_caption = rename_term(caption, old, new, mode)
        if new_caption != caption:
            changes.append((key, new_caption))
            preview.append((key, caption, new_caption))
    return changes, preview


def plan_delete(captions, term, mode=TAGS):
    """What deleting `term` would do: (changes, preview, keys of captions that would be left empty and are
    skipped)."""
    changes, preview, empty = [], [], []
    for key, caption in _with_tag(captions, term, mode):
        new_caption = delete_term(caption, term, mode)
        if new_caption == caption:
            continue
        if not new_caption.strip():
            empty.append(key)
            continue
        changes.append((key, new_caption))
        preview.append((key, caption, new_caption))
    return changes, preview, empty
