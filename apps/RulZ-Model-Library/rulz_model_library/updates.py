"""0.8.0: "Update available" from Civitai (opt-in). Which versions of a Civitai model exist, and whether the version a
file is has a newer one. Only the Civitai model number is sent; nothing is downloaded and no file is changed.

The numbers come from the stored Civitai answer of a file (model_id and version_id, else the url
https://civitai.com/models/<model_id>?modelVersionId=<version_id>). The module holds the rules and the run; the
Library only starts it, shows its status and puts the result on the records."""
from __future__ import annotations

import logging
import re
import time
import urllib.parse
from typing import Callable

from . import civitai

log = logging.getLogger(__name__)

UPDATE_HOURS = 24  # a model is asked again only when its stored result is older than this
MAX_VERSIONS = 200  # versions kept per model (Civitai's order, newest first)
SLOWDOWN_WAITS = (30.0, 60.0, 120.0)  # waits after 429 / 503 without a usable Retry-After
RETRY_AFTER_MAX = 300.0
FAILURE_STREAK = 5


def _positive_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        n = int(value)
        return n if n > 0 else None
    return None


def ids_from_answer(civ) -> tuple[int, int] | None:
    """(model_id, version_id) of a stored Civitai answer, or None. The fields model_id and version_id win (stored
    since 0.8.0); an older answer is read from its url. Both must be positive whole numbers."""
    if not isinstance(civ, dict) or civ.get('not_found'):
        return None
    model_id, version_id = _positive_int(civ.get('model_id')), _positive_int(civ.get('version_id'))
    if model_id and version_id:
        return model_id, version_id
    url = civ.get('url')
    if not isinstance(url, str) or not url:
        return None
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or '').lower()
        if parts.scheme != 'https' or not (host == 'civitai.com' or host.endswith('.civitai.com')):
            return None
        m = re.fullmatch(r'/models/([0-9]+)/?', parts.path)
        version = urllib.parse.parse_qs(parts.query).get('modelVersionId', [''])[0]
    except ValueError:
        return None
    if not m:
        return None
    model_id = model_id or _positive_int(m.group(1))
    version_id = version_id or _positive_int(version)
    return (model_id, version_id) if model_id and version_id else None


def fresh(entry: dict | None, now: float | None = None) -> bool:
    """A stored result is reused for UPDATE_HOURS hours."""
    if not entry:
        return False
    checked = entry.get('checked_at')
    return isinstance(checked, (int, float)) and (time.time() if now is None else now) - checked < UPDATE_HOURS * 3600


def parse_model(data: dict) -> dict:
    """What is stored for a models answer: {'versions': [{id, name, base_model, date}, ...]}, Civitai's order (newest
    first). A version whose availability is present and not Public, or without a whole-number id, is left out; date is
    publishedAt else createdAt as given."""
    out = []
    raw = data.get('modelVersions') if isinstance(data, dict) else None
    for v in raw if isinstance(raw, list) else []:
        if not isinstance(v, dict):
            continue
        vid = v.get('id')
        if isinstance(vid, bool) or not isinstance(vid, int):
            continue
        availability = v.get('availability')
        if availability is not None and availability != 'Public':
            continue
        date = v.get('publishedAt') or v.get('createdAt')
        out.append({'id': vid, 'name': str(v.get('name') or ''), 'base_model': str(v.get('baseModel') or ''),
                    'date': date if isinstance(date, str) else ''})
        if len(out) >= MAX_VERSIONS:
            break
    return {'versions': out}


def update_for(civ, stored: dict | None) -> dict | None:
    """The update record of a file, or None. civ: the file's stored Civitai answer; stored: the stored result of its
    model (parse_model's answer, or {'not_found': True}). There is an update when the file's version is in the list and
    at least one version stands before it; the update shown is the first (newest). A file whose version is not in the
    list (removed or private) has none."""
    ids = ids_from_answer(civ)
    if ids is None or not isinstance(stored, dict) or stored.get('not_found'):
        return None
    versions = stored.get('versions')
    if not isinstance(versions, list):
        return None
    model_id, version_id = ids
    at = next((i for i, v in enumerate(versions) if isinstance(v, dict) and v.get('id') == version_id), -1)
    if at < 1:
        return None
    new = versions[0]
    base = str(new.get('base_model') or '')
    mine = str(civ.get('base_model') or '')
    return {'version': str(new.get('name') or ''), 'version_id': new['id'], 'date': new.get('date') or '',
            'base_model': base, 'other_base': bool(base and mine and base != mine), 'newer_count': at,
            'url': 'https://civitai.com/models/%d?modelVersionId=%d' % (model_id, new['id'])}


def model_ids(answers) -> list[int]:
    """The distinct Civitai model numbers of stored answers, in the order first seen."""
    seen: dict[int, None] = {}
    for civ in answers:
        ids = ids_from_answer(civ)
        if ids:
            seen.setdefault(ids[0], None)
    return list(seen)


def run(index, ids: list[int], state: dict, lock, is_closed: Callable[[], bool],
        wait: Callable[[float], bool], pause: Callable[[], None] = lambda: None) -> None:
    """Ask Civitai about each model number that has no result under UPDATE_HOURS hours old, and store the answers.
    state: the status dict ({'total', 'done', 'errors', 'stopped'}), changed under `lock`. wait(seconds) returns True
    when the app is closing (the wait ends at once and the run stops). pause() is called before each request (the
    Library holds the run back while a Civitai lookup run is going). Never raises for a model's failure."""
    todo = [m for m in ids if not fresh(index.get_update(m))]
    with lock:
        state['total'] = len(todo)
    streak = 0
    stop = ''
    halted = False  # a wait was ended by the app closing
    for model_id in todo:
        if is_closed():
            break
        slowdowns = 0  # waits for this model after 429 / 503
        while True:
            pause()
            if is_closed():
                break
            try:
                data = civitai.fetch_model(model_id)
                index.put_update(model_id, {'not_found': True} if data.get('not_found') else parse_model(data))
                streak = 0
                break
            except civitai.CivitaiError as e:
                if e.code in (429, 503):
                    if slowdowns >= 3:
                        stop = ('Civitai asked to slow down three times. The check stopped; start it again later.')
                        with lock:  # this model is counted before the run stops
                            state['errors'] += 1
                            state['done'] += 1
                        break
                    seconds = min(e.retry_after, RETRY_AFTER_MAX) if e.retry_after is not None \
                        else SLOWDOWN_WAITS[slowdowns]
                    slowdowns += 1
                    log.warning('civitai updates: %s, waiting %d s (%d of 3)', e, seconds, slowdowns)
                    if wait(seconds):
                        halted = True
                        break
                    continue
                streak += 1
                with lock:
                    state['errors'] += 1
                log.warning('civitai updates: %s', e)
                break
            except Exception:  # not Civitai's fault and not the run's end: this model failed
                streak += 1
                with lock:
                    state['errors'] += 1
                log.exception('civitai updates: check of one model failed')
                break
        if stop or halted or is_closed():
            break
        if streak >= FAILURE_STREAK:
            log.warning('civitai updates: five failures in a row, stopping')
            stop = ('Five checks in a row failed. The check stopped; check the internet connection and start it '
                    'again.')
            with lock:
                state['done'] += 1
            break
        with lock:
            state['done'] += 1
    if stop:
        with lock:
            state['stopped'] = stop
