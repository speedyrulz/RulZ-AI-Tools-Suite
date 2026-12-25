"""Setup kits: saved Send dialogs (sources, layout, filters, destination folder) for a new vast.ai instance.

A kit holds no token, no instance address and no planned commit: it works on any instance and, since a source names a
branch, fetches the files as they are on the day it is sent. It can hold a place for single files (see places.py)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from . import config, hub, places, vast

VERSION = 1
# A kit with a source that has a base (search results: the files keep their folders). 1.18.0 to 1.21.0 would send its
# files to other places, so it has a version that they refuse. All other kits stay readable for them.
WITH_BASE = 2
NAME_LIMIT = 80


TAKEN = 'A kit that this version cannot read has this name. Choose another one.'


@dataclass
class Kit:
    name: str
    sources: list[vast.Source]
    layout: str = 'keep'  # a key of vast.LAYOUTS
    include: str = ''  # the filter boxes' text, as typed (vast.split_patterns reads it)
    exclude: str = ''
    dest: str = ''  # empty: no folder of its own (the cache layout's HF_HOME differs from instance to instance)
    # A place for single files (see places.py). 1.18.0 to 1.24.0 say that a kit with any is of a newer version, and
    # leave it alone; one without stays readable for them.
    overrides: list[dict] = field(default_factory=list)
    v: int = VERSION

    def to_dict(self) -> dict:
        v = WITH_BASE if any(s.base is not None for s in self.sources) else self.v
        return {'v': v, 'name': self.name, 'sources': [s.to_dict() for s in self.sources], 'layout': self.layout,
                'include': self.include, 'exclude': self.exclude, 'dest': self.dest,
                'overrides': copy.deepcopy(self.overrides)}

    @classmethod
    def from_dict(cls, data: object) -> Kit:
        """A stored kit, checked. ValueError when it cannot be read: damaged, or written by a newer version. Missing
        optional entries get their default, but nothing is guessed that would change which files go where."""
        if not isinstance(data, dict):
            raise ValueError('This kit is damaged.')
        v = data.get('v', VERSION)
        if v not in (VERSION, WITH_BASE):
            raise ValueError('This kit was saved by a newer version of the app.')
        name = check_name(data.get('name'))
        sources = data.get('sources')
        if not isinstance(sources, list) or not sources:
            raise ValueError('A kit needs something to send.')
        layout = data.get('layout', 'keep')
        if not isinstance(layout, str) or layout not in vast.LAYOUTS:
            raise ValueError(f'Unknown layout {layout!r}')
        texts = {}
        for key in ('include', 'exclude', 'dest'):
            value = data.get(key)
            if value is None:  # a cleared input gives None
                value = ''
            if not isinstance(value, str):
                raise ValueError(f'This kit is damaged ({key}).')
            texts[key] = value.strip()
        try:
            overrides = places.read(data.get('overrides', []))
        except ValueError as e:  # sent without them, files would land elsewhere than saved
            raise ValueError(f'This kit is damaged (overrides): {e}') from e
        # One bad source fails the whole kit: sending the rest would look like the whole setup.
        kit = cls(name, [_source(s) for s in sources], layout, **texts, overrides=overrides)
        if (v == WITH_BASE) != any(s.base is not None for s in kit.sources):  # not written by this version
            raise ValueError('This kit was saved by a newer version of the app.')
        return kit


def _source(data: object) -> vast.Source:
    if not isinstance(data, dict):
        raise ValueError('This kit is damaged (source).')
    kind, repo_id, revision = data.get('kind'), data.get('repo_id'), data.get('revision')
    paths, dirs, base = data.get('paths', []), data.get('dirs', []), data.get('base')
    if not (isinstance(kind, str) and kind in hub.KIND_LABEL and isinstance(repo_id, str) and repo_id
            and (revision is None or isinstance(revision, str)) and (base is None or isinstance(base, str))
            and all(isinstance(x, list) and all(isinstance(p, str) and p for p in x) for x in (paths, dirs))):
        raise ValueError('This kit is damaged (source).')
    return vast.Source(kind, repo_id, revision, list(paths), list(dirs), base)


def check_name(name: object) -> str:
    """The name as it is stored (trimmed); ValueError with a text for the user when it will not do."""
    text = name.strip() if isinstance(name, str) else ''
    if not text:
        raise ValueError('Give the kit a name.')
    if len(text) > NAME_LIMIT:
        raise ValueError(f'The name can have at most {NAME_LIMIT} characters.')
    if text.splitlines() != [text]:
        raise ValueError('The name must be one line.')
    return text


def _read(data: object) -> Kit | None:
    try:
        return Kit.from_dict(data)
    except ValueError:
        return None


def _is_named(data: object, name: str) -> bool:
    """Whether this stored entry is the readable kit of that name. One that cannot be read never matches: the user does
    not see it, so saving or deleting by name must not take it away."""
    kit = _read(data)
    return kit is not None and kit.name.casefold() == name.strip().casefold()


def is_taken(name: str) -> bool:
    """Whether a stored kit that cannot be read here has this name. Two kits of one name would be mixed up once a newer
    version reads both."""
    with config.lock():
        return any(_read(item) is None and isinstance(item, dict) and isinstance(item.get('name'), str)
                   and item['name'].strip().casefold() == name.strip().casefold() for item in config.get().vast_kits)


def list_kits() -> list[Kit]:
    """The readable kits, in the order they were first saved."""
    with config.lock():
        return [kit for kit in map(_read, config.get().vast_kits) if kit is not None]


def get(name: str) -> Kit | None:
    return next((kit for kit in list_kits() if kit.name.casefold() == name.strip().casefold()), None)


def _store(items: list[dict]) -> None:
    """Put the new list in place and write it; when the write fails, the old list stays."""
    settings = config.get()
    old = settings.vast_kits
    settings.vast_kits = items
    try:
        config.save()
    except BaseException:
        settings.vast_kits = old
        raise


def save(kit: Kit) -> Kit:
    """Add the kit, or replace the one of the same name (any letter case) where it stands. Returns it as stored.
    ValueError when the kit will not do, OSError when the settings file cannot be written."""
    stored = Kit.from_dict(kit.to_dict())  # what is written can be read back
    data = stored.to_dict()
    with config.lock():
        if is_taken(stored.name):
            raise ValueError(TAKEN)
        items: list[dict] = []
        placed = False
        for item in config.get().vast_kits:
            if not _is_named(item, stored.name):
                items.append(item)
            elif not placed:
                items.append(data)
                placed = True
        if not placed:
            items.append(data)
        _store(items)
    return stored


def unreadable() -> int:
    """How many stored kits ``list_kits`` leaves out: the page says that they are there, not what they held."""
    with config.lock():
        return sum(_read(item) is None for item in config.get().vast_kits)


def rename(old: str, new: str) -> bool:
    """Give the kit another name, where it stands; False when there is no kit named ``old``. ValueError when the new
    name will not do or is another kit's (a rename never replaces one), OSError when the file cannot be written."""
    name = check_name(new)
    with config.lock():
        items = config.get().vast_kits
        if not any(_is_named(item, old) for item in items):
            return False
        if is_taken(name):
            raise ValueError(TAKEN)
        if name.casefold() != old.strip().casefold() and any(_is_named(item, name) for item in items):
            raise ValueError('Another kit has this name.')
        # A new dict, never the stored one changed: a failed save puts the old list back.
        _store([{**item, 'name': name} if _is_named(item, old) else item for item in items])
    return True


def delete(name: str) -> bool:
    """Remove the kit of that name; False when there is none. OSError when the settings file cannot be written."""
    with config.lock():
        old = config.get().vast_kits
        items = [item for item in old if not _is_named(item, name)]
        if len(items) == len(old):
            return False
        _store(items)
    return True


def rename_ref(kind: str, old_id: str, new_id: str) -> None:
    """A repo got a new id: the kits that send it follow. OSError when the settings file cannot be written."""
    def renamed(item: dict) -> dict:
        if _read(item) is None:  # a newer version's kit may not mean what these keys mean here
            return item
        out = copy.deepcopy(item)  # the stored dicts are never changed in place: a failed save puts the old list back
        refs = [ref for ref in out['sources'] if ref.get('kind') == kind and ref.get('repo_id') == old_id]
        for ref in refs:
            ref['repo_id'] = new_id
        if refs and out.get('overrides'):
            out['overrides'] = places.renamed(out['overrides'], kind, old_id, new_id)
        return out

    with config.lock():
        old = config.get().vast_kits
        items = [renamed(item) for item in old]
        if items != old:
            _store(items)
