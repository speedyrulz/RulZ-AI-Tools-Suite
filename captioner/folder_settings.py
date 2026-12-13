"""Per-folder prompts and texts (1.13.0): a folder of the list can have its own system prompt, user message,
caption prefix, suffix and trigger word. Anything it does not set comes from the main settings.

The table is the `folder_settings` setting: {folder key: {field: value, ..., "path": display path}}. Only the
overridden fields are stored: a field that is there is overridden (even when its value is ""), one that is
absent uses the main setting. An image uses the nearest folder that has an entry: its own folder, else its
parent, and so on. No Qt and no disk here.
"""
import os

FIELDS = ("system", "user", "prefix", "suffix", "trigger")
LABELS = {"system": "System prompt", "user": "User message", "prefix": "Caption prefix",
          "suffix": "Caption suffix", "trigger": "Trigger word"}


def key_of(folder):
    """The key of a folder: its absolute path, case folded on Windows, slashes as the OS has them and no
    trailing separator, so "C:\\Data\\Set", "c:/data/set/" and "C:/Data/Set/." are one folder."""
    return os.path.normcase(os.path.abspath(str(folder)))


def new_entry(folder, **fields):
    """A table entry for `folder` holding the given overridden fields (and the folder as the user knows it)."""
    return dict({k: v for k, v in fields.items() if k in FIELDS}, path=os.path.abspath(str(folder)))


def overrides(entry):
    """The overridden fields of one table entry (text values of the five known fields only)."""
    if not isinstance(entry, dict):
        return {}
    return {k: entry[k] for k in FIELDS if isinstance(entry.get(k), str)}


def for_image(path, table, cache=None):
    """The overridden fields {field: value} that apply to the image at `path`: those of the nearest folder with
    an entry, {} when none. `cache` (a dict, kept by the caller for one pass over many images) remembers the
    answer per folder, so 20,000 images in a few folders cost a few lookups, not 20,000 path walks."""
    if not table:
        return {}
    folder = os.path.dirname(str(path))
    if cache is not None and folder in cache:
        return cache[folder]
    found = {}
    here = key_of(folder)
    while True:
        entry = table.get(here)
        if entry is not None:
            found = overrides(entry)
            break
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    if cache is not None:
        cache[folder] = found
    return found


def apply(path, system, user, s, table, prompts=True, cache=None):
    """(system, user, s) for the image at `path` with its folder's overrides applied. `system` and `user` are
    replaced only when `prompts` is true; `s` (the settings) is copied only when it has something to change."""
    ov = for_image(path, table, cache)
    if not ov:
        return system, user, s
    if prompts:
        system, user = ov.get("system", system), ov.get("user", user)
    own = {k: ov[k] for k in ("prefix", "suffix", "trigger") if k in ov}
    if own:
        s = dict(s, **own)
    return system, user, s


def folders_of(paths):
    """[(folder, image count)] of the folders the images are in, sorted by name, each folder once (the first
    spelling of it is the one shown)."""
    counts, shown = {}, {}
    for p in paths:
        folder = os.path.dirname(str(p))
        k = key_of(folder)
        counts[k] = counts.get(k, 0) + 1
        shown.setdefault(k, os.path.abspath(folder))
    return sorted(((shown[k], n) for k, n in counts.items()), key=lambda t: t[0].lower())
