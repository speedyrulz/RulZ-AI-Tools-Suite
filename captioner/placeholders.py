"""Prompt placeholders: {folder}, {filename} and {trigger}, filled in for each image.

Only these three exact, case-sensitive tokens are replaced; any other {text} (a JSON example in a prompt,
say) is left as written. No Qt and no disk here.
"""
import re
from pathlib import PurePath

TOKENS = ("{folder}", "{filename}", "{trigger}")
HINT = "Placeholders: {folder} {filename} {trigger}"
_TOKEN = re.compile(r"\{(folder|filename|trigger)\}")


def has_placeholder(text):
    """True when `text` holds one of the placeholders."""
    return bool(text) and bool(_TOKEN.search(text))


def _words(name):
    """A folder or file name as words: "red_dress" -> "red dress"."""
    return " ".join(name.replace("_", " ").split())


def values(image_path, trigger=""):
    """What each placeholder stands for on one image."""
    p = PurePath(str(image_path))
    return {"folder": _words(p.parent.name), "filename": _words(p.stem), "trigger": trigger or ""}


def fill(template, image_path, trigger=""):
    """`template` with the placeholders replaced for the image at `image_path`. One pass, so a folder
    named "{trigger}" is not replaced again."""
    if not template or "{" not in template:
        return template
    v = values(image_path, trigger)
    return _TOKEN.sub(lambda m: v[m.group(1)], template)
