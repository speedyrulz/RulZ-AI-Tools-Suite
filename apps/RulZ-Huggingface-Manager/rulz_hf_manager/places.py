"""Where single files of a send go: a place chosen by hand (an "override") instead of the one the layout gives.

An override is for exactly one file: {kind, repo_id, revision (None: main), path, dest}. ``dest`` is the file's whole
path below the base folder of the send, with forward slashes. The Send dialog makes them, a setup kit keeps them and
``vast.build_plan`` applies them."""

from __future__ import annotations

import posixpath
import re
import unicodedata

from . import hub

Key = tuple[str, str, str, str]  # (kind, repo or bucket, revision or 'main', path): names one file

_FIELDS = {'kind', 'repo_id', 'revision', 'path', 'dest'}
_UNSEEN = {'Cc', 'Cf', 'Cs', 'Zl', 'Zp'}  # characters that show as nothing, or change how the rest is shown
_LIMIT = 4096


def key(kind: str, repo_id: str, revision: str | None, path: str) -> Key:
    return kind, repo_id, revision or 'main', path


def problem(dest: str, path: str = '') -> str:
    """Why nothing can be put at ``dest`` below the base folder ('' when it can): the file would land outside of it,
    or in a place that reads differently from what it is. ``path``: of the file that goes there. A name it has on the
    Hub already may hold characters that are not seen: Persian and Hindi names need them."""
    if '\\' in dest:
        return 'Write / between folders, not \\.'
    parts = dest.split('/')
    if dest.startswith('/') or parts[0] == '~' or re.match('[A-Za-z]:', dest):
        return 'Only a folder below the base folder will do, not a full path.'
    if any(p in ('.', '..') for p in parts):
        return 'A folder cannot be named "." or "..".'
    if '' in parts:
        return 'A folder has no name (look for a / too many).'
    named = bool(path) and parts[-1] == posixpath.basename(path)
    typed = dest[:-len(parts[-1])] if named else dest
    if any(unicodedata.category(c) in _UNSEEN for c in typed) or any(unicodedata.category(c) == 'Cc' for c in dest):
        return 'There is a character in it that cannot be seen.'
    return '' if len(dest) <= _LIMIT else 'This is too long.'


def in_folder(folder: str, path: str) -> str:
    """The place of the file ``path`` in ``folder`` ('': the base folder itself): it keeps its name. ValueError with a
    text for the user when that will not do."""
    folder = folder.strip()
    if folder.endswith('/') and folder.strip('/'):
        folder = folder[:-1]
    if folder and (why := problem(folder)):
        raise ValueError(why)
    if any(part != part.strip() for part in folder.split('/')):
        raise ValueError('A folder name has a space at its start or end.')
    dest = posixpath.join(folder, posixpath.basename(path))
    if why := problem(dest, path):
        raise ValueError(f'{posixpath.basename(path)}: {why}')
    return dest


def read(data: object) -> list[dict]:
    """A list of overrides, checked. ValueError when anything in it is not as expected: a place that is left out or
    guessed would put a file somewhere else than the user chose."""
    if not isinstance(data, list):
        raise ValueError('no list of places')
    out, seen = [], set()
    for o in data:
        if not isinstance(o, dict) or set(o) != _FIELDS:
            raise ValueError('a place is damaged')
        kind, repo_id, revision, path, dest = (o[f] for f in ('kind', 'repo_id', 'revision', 'path', 'dest'))
        if not (isinstance(kind, str) and kind in hub.KIND_LABEL
                and all(isinstance(x, str) and x for x in (repo_id, path, dest))
                and (revision is None or isinstance(revision, str) and revision)):
            raise ValueError('a place is damaged')
        if why := problem(dest, path):
            raise ValueError(f'{dest!r}: {why}')
        if (k := key(kind, repo_id, revision, path)) in seen:
            raise ValueError(f'{path} has two places')
        seen.add(k)
        out.append({'kind': kind, 'repo_id': repo_id, 'revision': None if revision == 'main' else revision,
                    'path': path, 'dest': dest})
    return out


def as_table(overrides: list[dict]) -> dict[Key, str]:
    return {key(o['kind'], o['repo_id'], o['revision'], o['path']): o['dest'] for o in read(overrides)}


def as_list(table: dict[Key, str]) -> list[dict]:
    return [{'kind': kind, 'repo_id': repo_id, 'revision': None if rev == 'main' else rev, 'path': path, 'dest': dest}
            for (kind, repo_id, rev, path), dest in table.items()]


def renamed(overrides: list[dict], kind: str, old_id: str, new_id: str) -> list[dict]:
    """The overrides after a repo got a new id. Places saved for an older repo of that new id go: they were chosen for
    its files, and what has that id now is the renamed repo."""
    return [{**o, 'repo_id': new_id} if (o['kind'], o['repo_id']) == (kind, old_id) else o for o in read(overrides)
            if (o['kind'], o['repo_id']) != (kind, new_id) or new_id == old_id]
