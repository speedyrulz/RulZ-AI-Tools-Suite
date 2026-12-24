"""Text edits applied to many captions at once: find and replace, and adding text at either end.

make_edit() turns what the dialog holds into a function of one caption, so the dialog's count of what
would change and the change itself can't differ. No Qt and no disk here.
"""
import re

from . import check

REPLACE, START, END = "replace", "start", "end"
ACTIONS = [(REPLACE, "Find and replace"), (START, "Add to the start"), (END, "Add to the end")]


class EditError(ValueError):
    """The edit can't be made as typed (nothing to find, a regular expression that doesn't parse)."""


def make_edit(action, find="", text="", case=False, words=False, regex=False):
    """A function caption -> (new caption, number of places changed). Raises EditError.

    Adding text leaves an empty caption empty (a caption is never just the added text, as with the
    prefix and suffix of generated captions) and skips a caption that already starts or ends with it. A regular
    expression that matches an empty text (^, .*) leaves an empty caption empty too."""
    if action == REPLACE:
        if not find:
            raise EditError("Type the text to find.")
        pattern = find if regex else re.escape(find)
        if words:
            pattern = rf"(?<!\w)(?:{pattern})(?!\w)"
        try:
            rx = re.compile(pattern, 0 if case else re.IGNORECASE)
        except re.error as e:
            raise EditError(f"That regular expression can't be used: {e}")
        if regex:
            try:
                rx.sub(text, "")  # the replacement is parsed even with nothing to replace: \2 with one
            except (re.error, IndexError) as e:  # group is refused here, not part way through a run
                raise EditError(f"The replacement can't be used: {e}")
            return lambda caption: rx.subn(text, caption) if caption.strip() else (caption, 0)
        # as typed: a backslash or \1 in the replacement is not special
        return lambda caption: rx.subn(lambda _m: text, caption)
    if action not in (START, END):
        raise EditError(f"Unknown edit: {action}")
    if not text:
        raise EditError("Type the text to add.")

    def add(caption):
        if not caption.strip():
            return caption, 0
        # "OHWX,a man" already has "ohwx, ": case and spaces don't make it new. But "a " is not found
        # at the start of "apple on table", nor " cat" at the end of "a tomcat": when the added text
        # ends (starts) with a letter and the caption goes on with one, it is the middle of a word.
        want = text.strip().lower()

        def word(c):  # one character (or none) that belongs to a word: letters, digits, "_" ("cat_woman")
            return c.isalnum() or c == "_"
        if action == START:
            head = caption.lstrip().lower()
            have = head.startswith(want)
            if have and word(want[-1:]) and word(head[len(want):len(want) + 1]):
                have = False
            return (caption, 0) if have else (text + caption, 1)
        body = caption.rstrip()
        low = body.lower()
        have = low.endswith(want)
        if have and word(want[:1]) and word(low[:len(low) - len(want)][-1:]):
            have = False
        return (caption, 0) if have else (body + text, 1)
    return add


def plan(captions, edit):
    """What `edit` would do to `captions`, a list of (key, caption): ([(key, new caption)] for the ones
    that change, places changed in all)."""
    changes, places = [], 0
    for key, caption in captions:
        new, n = edit(caption)
        if n and new != caption:
            changes.append((key, new))
            places += n
    return changes, places


# ---- banned words: removing them from captions
_GAP = " \t\r\n\u00a0,;"  # what separates words and tags
# the same after a removed word, but not the ";" that starts a tag of its own: ", ;)" or ", ;d"
_GAP_AFTER = re.compile(r"(?:[ \t\r\n\u00a0,]|;(?![^\s,;])|(?<!,)(?<!,\s);(?![^\w\s,;]))*")
_BREAK = re.compile(r"[\r\n]\s*")
_STOP_AFTER = re.compile(r"[.!?:]+|[ \t]+[.!?:](?=\s|$)")  # the removed word's sentence ends here


def _close_gap(left, right, last):
    """`left` and `right` of a removed word as one text: one separator where there were two, none at the start
    or the end (`last`: nothing was removed after `right`), no space or comma before a sentence's stop."""
    body = left.rstrip(_GAP)
    before = left[len(body):]
    stop = _STOP_AFTER.match(right)
    if stop:
        rest = right[stop.end():]
        # nothing else in that sentence: its stop goes too ("NSFW. A woman" -> "A woman")
        if (not body or _BREAK.search(before) or body[-1] in ".!?:") and (not rest or rest[0] in _GAP):
            return _close_gap(left, rest, last)
        return body + right.lstrip(" \t")
    after = _GAP_AFTER.match(right).group()
    rest = right[len(after):]
    if not body or (last and not rest):
        return body + rest
    breaks = _BREAK.findall(before) + _BREAK.findall(after)
    if breaks:  # a line break stays; so does the comma in front of it, not the one the removed word had
        head = _BREAK.split(before if _BREAK.search(before) else after)[0]
        return body + "".join(c for c in head if c in ",;")[:1] + max(breaks, key=len) + rest
    mark = "".join(c for c in before + after if c in ",;")[:1]
    space = (after or before)[-1:].isspace() if mark else bool(before or after)
    return body + mark + (" " if space else "") + rest


def cut_out(caption, rx):
    """(caption without what `rx` matches, number of matches). Only the commas and spaces around each match are
    tidied: the rest may hold tags like ":d", ";)" or "...", which a tidy of the whole caption broke."""
    kept, at = [], 0
    for m in rx.finditer(caption):
        kept.append(caption[at:m.start()])
        at = m.end()
    if not kept:
        return caption, 0
    kept.append(caption[at:])
    text = kept[0]
    for k, right in enumerate(kept[1:], 2):
        text = _close_gap(text, right, k == len(kept))
    return text, len(kept) - 1


def remove_words(caption, words):
    """(caption without `words`, number removed). Whole words or phrases, any case; just the words go, no
    grammar repair. Without a match the caption is returned as it is. A caption that nothing is left of
    comes back as "" (the caller decides what to do with it)."""
    rx = check.word_regex([w.strip() for w in words if w and w.strip()], possessive=True)
    if rx is None:
        return caption, 0
    new, n = cut_out(caption, rx)
    if not n:
        return caption, 0
    return (new if new.strip(" \t\r\n,;.:!?-") else ""), n


def plan_removal(captions, words):
    """What taking `words` out of `captions`, a list of (key, caption), would do: ([(key, new caption)] for
    the ones that change, [(key, caption, new caption)] for the same with the old text (for a preview),
    words removed in all, keys of captions that would be left empty and are skipped)."""
    changes, preview, removed, empty = [], [], 0, []
    for key, caption in captions:
        new, n = remove_words(caption, words)
        if not n:
            continue
        if not new:
            empty.append(key)
            continue
        if new != caption:
            changes.append((key, new))
            preview.append((key, caption, new))
            removed += n
    return changes, preview, removed, empty
