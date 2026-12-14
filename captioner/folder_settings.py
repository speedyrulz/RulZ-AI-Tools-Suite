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
    """The overridden fields of one table entry (text values of the five known fields only). The trigger word
    and the user message are stripped, as the main window strips them."""
    if not isinstance(entry, dict):
        return {}
    out = {k: entry[k] for k in FIELDS if isinstance(entry.get(k), str)}
    for k in ("trigger", "user"):
        if k in out:
            out[k] = out[k].strip()
    return out


def match(path, table, cache=None):
    """(folder key, overridden fields) of the nearest folder whose entry overrides something, for the image at
    `path`; (None, {}) when there is none. An entry with nothing overridden is skipped, so it does not hide
    the settings of a parent. `cache` (a dict, kept by the caller for one pass over many images) remembers the
    answer per folder, so 20,000 images in a few folders cost a few lookups, not 20,000 path walks."""
    if not table:
        return None, {}
    folder = os.path.dirname(str(path))
    if cache is not None and folder in cache:
        return cache[folder]
    found = (None, {})
    here = key_of(folder)
    while True:
        ov = overrides(table.get(here))
        if ov:
            found = (here, ov)
            break
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    if cache is not None:
        cache[folder] = found
    return found


def for_image(path, table, cache=None):
    """The overridden fields {field: value} that apply to the image at `path` (see match()); {} when none."""
    return match(path, table, cache)[1]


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


def parts_of(key):
    """The path parts of a folder key, for ordering and for telling who is inside whom."""
    return tuple(p for p in key.split(os.sep) if p)


def is_inside(key, other):
    """True when folder `key` is `other` or lies below it."""
    a, b = parts_of(key), parts_of(other)
    return a[:len(b)] == b


def common_parents(folders):
    """The parent folders worth offering next to the listed `folders` (paths): each ancestor that holds two or
    more of them, up to their common root (not above it, and never a drive root), without the listed ones."""
    listed = {key_of(f): os.path.abspath(str(f)) for f in folders}
    if len(listed) < 2:
        return []
    found = {}  # key -> [display path, number of listed folders below it]
    for k, shown in listed.items():
        here = shown
        while True:
            up = os.path.dirname(here)
            if up == here or os.path.dirname(up) == up:
                break  # `up` is a drive root (or `here` is)
            here = up
            e = found.setdefault(key_of(here), [here, 0])
            e[1] += 1
    every = [k for k, e in found.items() if e[1] == len(listed)]
    root = max(every, key=len) if every else None
    out = []
    for k, (shown, n) in found.items():
        if n >= 2 and k not in listed and (k not in every or k == root):
            out.append(shown)
    return sorted(out, key=lambda p: parts_of(key_of(p)))
