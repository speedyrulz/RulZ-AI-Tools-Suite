"""Prompt placeholders: {folder}, {filename} and {trigger}, filled in for each image.

Only these three exact, case-sensitive tokens are replaced; any other {text} (a JSON example in a prompt,
say) is left as written. The second prompt of a run with two prompts (2.13.0) also knows {previous}, the first
prompt's answer; in every other prompt it is left as written too. No Qt and no disk here.
"""
import re
from pathlib import PurePath

TOKENS = ("{folder}", "{filename}", "{trigger}")
HINT = "Placeholders: {folder} {filename} {trigger}"
PREVIOUS = "{previous}"  # only in a second prompt
_TOKEN = re.compile(r"\{(folder|filename|trigger)\}")
_TOKEN_SECOND = re.compile(r"\{(folder|filename|trigger|previous)\}")


def has_placeholder(text):
    """True when `text` holds one of the placeholders."""
    return bool(text) and bool(_TOKEN.search(text))


def has_previous(text):
    """True when `text` holds {previous}."""
    return bool(text) and PREVIOUS in text


def fill_previous(text, reply):
    """`text` with {previous} replaced by `reply`, in one pass: a reply that holds "{previous}" stays as written.
    For a text whose other placeholders are still to be filled, use fill(..., previous=reply): filled one after the
    other, a "{trigger}" in the reply or a folder named "{previous}" would be replaced again."""
    return text.replace(PREVIOUS, reply) if text else text


def _words(name):
    """A folder or file name as words: "red_dress" -> "red dress"."""
    return " ".join(name.replace("_", " ").split())


def values(image_path, trigger=""):
    """What each placeholder stands for on one image."""
    p = PurePath(str(image_path))
    return {"folder": _words(p.parent.name), "filename": _words(p.stem), "trigger": trigger or ""}


def fill(template, image_path, trigger="", previous=None):
    """`template` with the placeholders replaced for the image at `image_path`. One pass, so a folder
    named "{trigger}" is not replaced again. `previous` (a second prompt only) is what {previous} stands for,
    replaced in that same pass; None leaves {previous} as written."""
    if not template or "{" not in template:
        return template
    v = values(image_path, trigger)
    if previous is None:
        return _TOKEN.sub(lambda m: v[m.group(1)], template)
    v["previous"] = previous
    return _TOKEN_SECOND.sub(lambda m: v[m.group(1)], template)
