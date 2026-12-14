"""0.9.0: Batch move to Holding, Keep one copy of each, LoRA run view (see docs/contract.md, "0.9.0").

Only Delete (move to Holding), never removed for good, never a hard link made. Every rule is checked when the batch
is planned and again right before each file: the per-file work is the same body single actions run
(Library._run_one), so each file is its own action with its own start and end lines and its own Holding entry.

The functions take the Library and use its internals; service.py has the thin public methods."""
from __future__ import annotations

import hashlib
import json
import logging
import ntpath
import os
import posixpath
import re
import threading
import time

from . import fsops, previews, verify
from .fileops import OpFailed
from .index import same_stat

log = logging.getLogger(__name__)

PROBLEM_FLAGS = ('damaged?', 'changed on disk', 'hash mismatch', 'unsafe pickle')  # 'duplicate', 'copies differ' are fine
KEEP_RULES = ('folder', 'oldest', 'newest', 'shortest')
SAME_FILE = 'This is the kept file seen through another path.'
KEEPER_GONE = 'The kept copy disappeared when the other was moved: they were the same file. It was put back.'
RUN_SAMPLES_PER_FILE = 8  # sample pictures of one checkpoint's step shown in the run view

_UNC = re.compile(r'^[\\/]{2}(?:wsl\.localhost|wsl\$)[\\/]([^\\/]+)(.*)\Z', re.IGNORECASE)
_MNT = re.compile(r'^/mnt/([A-Za-z])(?:/(.*))?\Z')
# the RulZ Trainer's own names (apps/RulzTrainer, rulztrainer/trainer.py): checkpoints <job>_<step:06d>.safetensors in
# the job folder, sample pictures <job folder>/samples/step<step:06d>_<i>.png (no prefix outside a race)
_SAMPLE = re.compile(r'^step(\d{6})_(\d+)\.png\Z')


# ------------------------------------------------------------------ one physical form for a path

def physical(side: str, path: str, distros=(), windows_host: bool | None = None) -> tuple:
    """(kind, path) that is the same for one physical file seen from Windows or from WSL:
    \\\\wsl.localhost\\<distro>\\x and \\\\wsl$\\<distro>\\x become ('wsl', '/x') for the configured distro only (case of x
    kept; another distro's path stays a Windows path), WSL /mnt/<d>/x becomes ('win', '<d>:\\x'), and Windows paths
    compare case-insensitively. side 'win' on a Linux host is that machine's own file system (kept as it is)."""
    if windows_host is None:
        windows_host = fsops.IS_WINDOWS
    p = path or ''
    if not p:
        return ('', '')
    if side == 'win':
        if not windows_host:
            return ('win', posixpath.normpath(p))
        m = _UNC.match(p)
        if m and m.group(1).lower() in {d.lower() for d in distros if d}:
            rest = (m.group(2) or '').replace('\\', '/')
            return physical('wsl', '/' + rest.lstrip('/'), distros, windows_host)  # ...\mnt\c\x is C:\x
        return ('win', ntpath.normcase(ntpath.normpath(p)))
    q = posixpath.normpath(p.replace('\\', '/'))
    m = _MNT.match(q)
    if m:
        win = m.group(1).upper() + ':\\' + (m.group(2) or '').replace('/', '\\')
        return ('win', ntpath.normcase(ntpath.normpath(win)))
    return ('wsl', q)


def physical_set(row: dict, distros=(), windows_host: bool | None = None) -> set:
    """The physical forms of a row's path and of its real path (links and linked folders resolved by the scan)."""
    out = {physical(row['side'], row.get('path') or '', distros, windows_host),
           physical(row['side'], row.get('real_path') or '', distros, windows_host)}
    out.discard(('', ''))
    return out


def _distros(lib) -> tuple:
    """The distro this process uses and the one in the settings (both count: more aliases are caught)."""
    return tuple(d for d in {lib._active or '', getattr(lib._settings, 'wsl_distro', '') or ''} if d)


# ------------------------------------------------------------------ flags and keeper rules

def problem_flags(lib, row: dict, pickles: dict | None = None) -> list:
    """The problem flags of one index row, by the same rules as Library._assemble (only the ones that stop a keep
    pair: damaged?, changed on disk, hash mismatch, unsafe pickle). pickles: the index's pickle map, when the caller
    has it already."""
    out = []
    sha = row.get('sha256')
    is_done = bool(sha) and row.get('hash_state') == 'done'
    if not row.get('header_ok'):
        out.append('damaged?')
    vres = verify.valid_result(row, lib._index.get_verify(row['side'], row['real_path']))
    if vres and vres.get('state') == 'changed':
        out.append(verify.FLAG)
    hf = row.get('hf')
    if isinstance(hf, dict) and hf.get('expected_sha256') and is_done and sha != hf['expected_sha256']:
        out.append('hash mismatch')
    if pickles is None:
        pickles = lib._index.pickle_map()
    pickle = lib._pickle_record(row, pickles.get(row['key']))
    if pickle and pickle.get('verdict') == 'danger':
        out.append('unsafe pickle')
    return out


def keeper_problem(lib, row: dict, keeper_key: str, delete_set: set, pickles: dict | None = None) -> str:
    """Why keeper_key cannot be the kept copy of row ('' = it can): in the index with a finished, current hash and
    the same SHA-256 as row (whose own hash must be finished and current too), not in the delete set, not a link, in
    a turned-on folder that is not a Hugging Face cache, WSL there when it is a WSL file, no problem flag on either,
    and not the same physical file as row."""
    if keeper_key == row['key']:
        return 'A file cannot be its own kept copy.'
    k = lib._index.get(keeper_key or '')
    if k is None:
        return 'The kept copy is not in the library any more.'
    if keeper_key in delete_set:
        return 'The kept copy is also in the list to move to Holding.'
    if k.get('is_link'):
        return 'The kept copy is a link: keep the file it points to instead.'
    root = lib._root_by_id(k['root_id'])
    if root is None or not root.enabled:
        return 'The kept copy is in a source that is turned off or no longer listed.'
    if root.kind == 'hf_cache':
        return 'The kept copy is in a Hugging Face cache, which can remove it by itself: keep another copy.'
    if k['side'] == 'wsl' and not lib._active:
        return 'WSL is not available, so the kept copy cannot be checked.'
    if not lib._hash_ok(k):
        return 'The kept copy has no finished, current hash.'
    if not lib._hash_ok(row):
        return 'This file has no finished, current hash, so it cannot be matched with the kept copy.'
    if k['sha256'] != row['sha256']:
        return 'The kept copy has other contents (another SHA-256).'
    flags = problem_flags(lib, k, pickles)
    if flags:
        return 'The kept copy has a problem (%s).' % ', '.join(flags)
    own = problem_flags(lib, row, pickles)
    if own:
        return 'This file has a problem (%s), so its match with the kept copy is not trusted.' % ', '.join(own)
    distros = _distros(lib)
    if physical_set(row, distros) & physical_set(k, distros):
        return SAME_FILE
    return ''


def _model_file(info: dict) -> dict:
    return next((f for f in info.get('files') or [] if f.get('model')), (info.get('files') or [{}])[0])


def _same_inode(a, b) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    return all(isinstance(x.get(k), int) and not isinstance(x.get(k), bool) for x in (a, b) for k in ('dev', 'ino')) \
        and a['dev'] == b['dev'] and a['ino'] == b['ino'] and a['ino'] != 0


# ------------------------------------------------------------------ planning

def _wsl_dry_runs(lib, rows: dict, keys: list, keeper_paths: list) -> tuple:
    """One agent run for every WSL file of the batch: (hold_dry for Library._plan, idents of the WSL keeper paths).
    A run that fails as a whole gives each of its files that error."""
    reqs = []
    for k in keys:
        row = rows.get(k)
        if row is not None and row['side'] == 'wsl' and not lib._refusal(row):
            reqs.append((k, lib._hold_request(row)))
    if not reqs and not keeper_paths:
        return {}, {}
    hold_dry: dict = {}
    try:
        res = lib._op('wsl', {'op': 'hold-plan', 'dry_run': True, 'requests': [r for _, r in reqs],
                              'roots': lib._all_roots('wsl'), 'idents': list(keeper_paths)})
        results = res.get('results') if isinstance(res.get('results'), list) else []
        idents = res.get('idents') if isinstance(res.get('idents'), dict) else {}
    except OpFailed as e:
        for k, r in reqs:
            hold_dry[k] = (r, e)
        return hold_dry, {}
    for i, (k, r) in enumerate(reqs):
        a = results[i] if i < len(results) and isinstance(results[i], dict) else None
        if a is None:
            hold_dry[k] = (r, OpFailed('os', 'No answer came back for this file from WSL: try again.'))
        elif a.get('ok') and isinstance(a.get('plan'), dict):
            hold_dry[k] = (r, a['plan'])
        else:
            hold_dry[k] = (r, OpFailed(str(a.get('code') or 'os'), str(a.get('error') or 'refused')))
    return hold_dry, idents


def _keeper_ident(side: str, path: str, wsl_idents: dict):
    if side == 'wsl':
        return wsl_idents.get(path)
    try:
        if os.path.islink(path):
            return None
        return fsops.ident_of(path)
    except OSError:
        return None


def plan(lib, keys, keep=None, include_no_space=()) -> tuple:
    """(answer, entries). answer as plan_batch gives it; entries: one dict per included item, in order:
    {'item', 'info' (the single Delete plan), 'keeper' (the keeper's index row at plan time, or None)}."""
    lib._refuse_if_inert()
    if isinstance(keys, str):
        keys = [keys]
    keys = [k for k in dict.fromkeys(keys or []) if isinstance(k, str) and k]
    keep = dict(keep or {})
    if isinstance(include_no_space, str):
        include_no_space = [include_no_space]
    include = {k for k in (include_no_space or ()) if isinstance(k, str)}
    delete_set = set(keys)
    rows = {k: lib._index.get(k) for k in keys}
    distros = _distros(lib)
    keeper_rows = {}
    for kk in set(v for k, v in keep.items() if k in delete_set and isinstance(v, str) and v):
        r = lib._index.get(kk)
        if r is not None:
            keeper_rows[kk] = r
    wsl_keepers = [r['path'] for r in keeper_rows.values() if r['side'] == 'wsl' and not r.get('is_link')]
    hold_dry, wsl_idents = _wsl_dry_runs(lib, rows, keys, wsl_keepers)
    pickles = lib._index.pickle_map()
    # every kept copy of the batch: no file going to Holding may be one of them seen through another path
    keeper_phys = {}
    for kk, r in keeper_rows.items():
        for p in physical_set(r, distros):
            keeper_phys.setdefault(p, kk)
    items, entries, seen_phys = [], [], {}
    for key in keys:
        row = rows.get(key)
        kk = keep.get(key) if isinstance(keep.get(key), str) and keep.get(key) else None
        item = {'key': key, 'name': row['name'] if row else '', 'path': row['path'] if row else '',
                'side': row['side'] if row else '', 'size': int(row['size'] or 0) if row else 0, 'keeper_key': kk,
                'frees_no_space': False, 'refusal': '', 'warnings': [], 'model_ident': None, 'included': False}
        items.append(item)
        if row is None:
            item['refusal'] = 'That file is not in the library any more.'
            continue
        try:
            info = lib._plan('delete', key=key, hold_dry=hold_dry)
        except (ValueError, OpFailed) as e:
            item['refusal'] = getattr(e, 'message', None) or str(e)
            continue
        except Exception as e:  # never let a dialog crash
            log.exception('planning the batch delete of %s failed', key)
            item['refusal'] = str(e) or 'The file could not be planned.'
            continue
        mf = _model_file(info)
        item.update(size=int(mf.get('size') or 0), warnings=list(info.get('warnings') or []),
                    model_ident=mf.get('ident'))
        mine = physical_set(row, distros)
        if key in keeper_rows:
            item['refusal'] = 'This file is the kept copy of another file in this list.'
            continue
        hit = next((keeper_phys[p] for p in mine if p in keeper_phys), None)
        if hit is not None:
            item['refusal'] = SAME_FILE
            continue
        twin = next((seen_phys[p] for p in mine if p in seen_phys), None)
        if twin is not None:
            item['refusal'] = 'This is the same file as %s, which is already in this list.' % twin
            continue
        keeper = None
        if kk:
            why = keeper_problem(lib, row, kk, delete_set, pickles)
            if why:
                item['refusal'] = why
                continue
            keeper = keeper_rows.get(kk) or lib._index.get(kk)
            if keeper['side'] == row['side'] and _same_inode(item['model_ident'],
                                                              _keeper_ident(keeper['side'], keeper['path'], wsl_idents)):
                item['frees_no_space'] = True  # a hard link of the kept copy: holding it frees nothing
        for p in mine:
            seen_phys.setdefault(p, row['path'])
        if item['frees_no_space'] and key not in include:
            continue
        item['included'] = True
        entries.append({'item': item, 'info': info, 'keeper': keeper})
    answer = {'items': items,
              'total_bytes': sum(e['item']['size'] for e in entries if not e['item']['frees_no_space']),
              'fingerprint': fingerprint(entries)}
    return answer, entries


def fingerprint(entries: list) -> str:
    """SHA-256 over, per included item in order: key, model file path, size and ident, keeper key, and the keeper's
    size and mtime. Side files are not in it (same-stem models share them: they go with whichever is held last)."""
    data = []
    for e in entries:
        it, keeper = e['item'], e['keeper']
        data.append([it['key'], it['path'], it['size'], it['model_ident'], it['keeper_key'],
                     keeper['size'] if keeper else None, keeper['mtime'] if keeper else None])
    raw = json.dumps(data, sort_keys=True, default=str).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def plan_batch(lib, keys, keep=None, include_no_space=()) -> dict:
    answer, _ = plan(lib, keys, keep, include_no_space)
    return answer


# ------------------------------------------------------------------ running

def delete_many(lib, keys, keep=None, include_no_space=(), fingerprint_=None) -> None:
    from .service import PlanChanged
    lib._refuse_if_inert()
    keys = [keys] if isinstance(keys, str) else list(keys or [])
    if not keys:
        raise ValueError('Choose at least one file.')
    lib._check_idle()
    answer, entries = plan(lib, keys, keep, include_no_space)
    if fingerprint_ is not None and answer['fingerprint'] != fingerprint_:
        raise PlanChanged()
    if not entries:
        raise ValueError('None of these files can be moved to the holding folder.')
    bid = os.urandom(6).hex()
    if not lib._take_slot('batch', '%d file%s' % (len(entries), '' if len(entries) == 1 else 's')):
        lib._check_idle()
        raise ValueError('Another file action is running: wait for it to finish.')
    with lib._lock:
        lib._act['total'] = len(entries)
    t = threading.Thread(target=run_batch, args=(lib, bid, entries), name='ml-action', daemon=True)
    lib._act_thread = t
    t.start()


def _disk_state(lib, row: dict) -> tuple:
    """(present, size, mtime) of an index row's file on its own side right now (a WSL file: one agent run).
    present None when it cannot be told."""
    side = row['side']
    try:
        st = lib._op(side, {'op': 'stat', 'path': row['path'], 'roots': lib._all_roots(side)})
    except OpFailed as e:
        log.warning('could not look at the kept copy %s: %s', row['path'], e.message)
        return None, None, None
    if not st.get('exists'):
        return False, None, None
    if st.get('broken') or st.get('is_link') or not st.get('is_file'):
        return None, st.get('size'), st.get('mtime')
    return True, st.get('size'), st.get('mtime')


def recheck_keeper(lib, item: dict, sha: str) -> str:
    """Right before a keep pair's file goes: the keeper is still in the index, its hash finished and current with
    the file's SHA-256, no problem flag, its source still on, and its size and mtime on disk still those of the
    index. '' = fine, else why not."""
    k = lib._index.get(item['keeper_key'] or '')
    if k is None:
        return 'The kept copy is not in the library any more.'
    if lib._refusal(k):
        return 'The kept copy cannot be checked: %s' % lib._refusal(k)
    if not lib._hash_ok(k) or k['sha256'] != sha:
        return 'The kept copy no longer has the same finished hash.'
    flags = problem_flags(lib, k)
    if flags:
        return 'The kept copy has a problem now (%s).' % ', '.join(flags)
    present, size, mtime = _disk_state(lib, k)
    if present is None:
        return 'The kept copy could not be looked at on the disk.'
    if not present:
        return 'The kept copy is not on the disk any more.'
    if not same_stat(size, mtime, k['size'], k['mtime']):
        return 'The kept copy changed on disk since the last scan.'
    return ''


def _put_back(lib, info: dict, res: dict, bid: str) -> tuple:
    """Restore the Holding entry a batch file just went to (its own action in the log, in the batch). Each file is
    bound to the identity it had when it was held and to the place it came from."""
    side, holding, eid = info['side'], res.get('holding'), res.get('id')
    if not holding or not eid:
        return False, 'the holding entry is not known'
    files = [{'path': f['path'], 'from': lib._join(side, holding, eid, (posixpath if side == 'wsl' else ntpath)
                                                   .basename(f['path'])),
              'size': f['size'], 'ident': f.get('ident'), 'model': f.get('model')} for f in info['files']]
    rinfo = {'op': 'restore', 'kind': 'restore', 'side': side, 'cross': False, 'name': info.get('name'),
             'req': {'op': 'restore', 'holding': holding, 'id': eid, 'new_name': '',
                     'roots': lib._action_roots(side)},
             'entry': {'entry': '%s|%s|%s' % (side, holding, eid)}, 'target': info['row']['path'], 'files': files}
    ok, message, _code, _result = lib._run_one(rinfo, batch=bid)
    return ok, message


def run_batch(lib, bid: str, entries: list) -> None:
    """The batch's one worker thread: per file in order, stop on Cancel or closing (between files only), re-check
    the keeper, plan the file again (the model must be the one confirmed), hold it through the single-action body,
    then check that the keeper is still there (else put the file back at once). The first failure stops the batch;
    files already done stay in Holding."""
    total = len(entries)
    done: list = []
    stuck = ''
    ok, message, code = True, '', ''
    lib._current_batch = bid
    lib._log_action({'event': 'start', 'action': bid, 'op': 'batch', 'kind': 'batch', 'side': None,
                     'paths': [e['info']['row']['path'] for e in entries],
                     'sizes': [e['item']['size'] for e in entries], 'target': '', 'partials': [], 'entries': [],
                     'keep': {e['item']['key']: e['item']['keeper_key'] for e in entries if e['item']['keeper_key']}})
    try:
        for i, e in enumerate(entries):
            item = e['item']
            if lib._shutdown.is_set():
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                break
            if lib._act_cancel.is_set():
                ok, code, message = False, 'cancelled', 'Cancelled.'
                break
            with lib._lock:
                lib._act.update(name=item['name'], done=i, total=total, phase='')
            sha = e['info']['row'].get('sha256')
            if item['keeper_key']:
                why = recheck_keeper(lib, item, sha)
                if why:
                    ok, code, message = False, 'changed', '%s was not moved: %s' % (item['name'], why)
                    break
            try:
                info = lib._plan('delete', key=item['key'])
            except (ValueError, OpFailed) as err:
                ok, code = False, getattr(err, 'code', '') or 'changed'
                message = '%s was not moved: %s' % (item['name'], getattr(err, 'message', None) or str(err))
                break
            mf = _model_file(info)
            if mf.get('path') != item['path'] or int(mf.get('size') or 0) != item['size'] \
                    or mf.get('ident') != item['model_ident'] or info['row'].get('sha256') != sha:
                ok, code = False, 'changed'
                message = '%s was not moved: it changed since you looked.' % item['name']
                break
            one_ok, one_msg, one_code, result = lib._run_one(info, batch=bid)
            if not one_ok:
                ok, code, message = False, one_code or 'os', '%s was not moved: %s' % (item['name'], one_msg)
                break
            if item['keeper_key']:
                present, size, mtime = _disk_state(lib, e['keeper'])
                if present is not True or not same_stat(size, mtime, e['keeper']['size'], e['keeper']['mtime']):
                    back, why = _put_back(lib, info, result or {}, bid)
                    code = 'changed'
                    ok = False
                    if present is False:
                        first = KEEPER_GONE[:KEEPER_GONE.index(' It was put back.')]
                    elif present is None:
                        first = 'The kept copy could not be looked at after the other was moved.'
                    else:
                        first = 'The kept copy changed when the other was moved.'
                    if back:
                        message = ('%s It was put back. Rescan to list it again.' % first if present is not False
                                   else KEEPER_GONE + ' Rescan to list it again.')
                    else:
                        message = ('%s Putting %s back failed (%s): it is in Holding (entry %s), use Restore there.'
                                   % (first, item['name'], why, (result or {}).get('id')))
                        stuck = item['name']  # it is in Holding: listed with the files done
                    break
            done.append(item['name'])
            with lib._lock:
                lib._act['done'] = i + 1
        else:
            message = 'Moved %d file%s to the holding folder.' % (len(done), '' if len(done) == 1 else 's')
    except Exception as err:
        log.exception('the batch %s failed', bid)
        ok, code, message = False, 'os', str(err) or 'The batch failed.'
    finally:
        if not ok and done:
            message += ' %d file%s moved before this stay in Holding.' % (len(done), '' if len(done) == 1 else 's')
        if stuck:
            done.append(stuck)
        not_done = [e['item']['name'] for e in entries]
        for n in done:
            if n in not_done:
                not_done.remove(n)
        lib._log_action({'event': 'end', 'action': bid, 'op': 'batch', 'ok': ok, 'code': code, 'message': message,
                         'result': {'done': done, 'not_done': not_done}})
        lib._current_aid = None
        lib._current_batch = None
        (log.info if ok else log.warning)('batch %s %s: %s', bid, 'done' if ok else 'stopped', message)
        with lib._lock:
            lib._act.update(running=False, phase='', done=len(done), message=message if ok else '',
                            error='' if ok else message, error_code=code,
                            last={'op': 'batch', 'ok': ok, 'message': message, 'time': time.time(),
                                  'done': done, 'not_done': not_done, 'key': None, 'from_key': None})
        lib._start_pickle_check()
        lib._release_index()


# ------------------------------------------------------------------ Keep one copy of each

def _member_problem(lib, m: dict, row: dict | None) -> str:
    """Why a duplicate group member is never deleted nor kept ('' = it may be either)."""
    root = lib._root_by_id(m['root_id'])
    if root is not None and root.kind == 'hf_cache':
        return 'Hugging Face cache files are look-only.'
    if m.get('is_link'):
        return 'A link: the file it points to is handled instead.'
    if row is None:
        return 'Not in the library any more.'
    why = lib._refusal(row)
    if why:
        return why
    flags = [f for f in m.get('flags') or [] if f in PROBLEM_FLAGS]
    if flags:
        return 'It has a problem (%s).' % ', '.join(flags)
    if not lib._hash_ok(row):
        return 'Its hash is not current: hash it again first.'
    return ''


def _choose(cands: list, rule: str, root_id: str) -> dict:
    if rule == 'folder':
        order = lambda m: (0 if m['root_id'] == root_id else 1, float(m['mtime'] or 0), m['key'])  # noqa: E731
    elif rule == 'oldest':
        order = lambda m: (float(m['mtime'] or 0), m['key'])  # noqa: E731
    elif rule == 'newest':
        order = lambda m: (-float(m['mtime'] or 0), m['key'])  # noqa: E731
    else:
        order = lambda m: (len(m['path']), m['key'])  # noqa: E731
    return sorted(cands, key=order)[0]


def keep_one_plan(lib, rule: str, root_id: str = '') -> list:
    """One entry per duplicate group: {'sha256', 'size', 'keeper_key', 'delete_keys', 'left_alone': [{'key',
    'name', 'path', 'reason'}], 'skipped': reason or ''}. Nothing is checked on disk here: plan_batch with the keep
    map does that (and marks hard links)."""
    if rule not in KEEP_RULES:
        raise ValueError('Unknown rule: choose folder, oldest, newest or shortest.')
    if rule == 'folder':
        root = lib._root_by_id(root_id or '')
        if root is None or not root.enabled:
            raise ValueError('Choose a folder that is turned on.')
    distros = _distros(lib)
    groups = lib.duplicates()
    enabled = set(lib._enabled_ids())
    off: dict = {}
    for r in lib._index.all_files():
        if r['root_id'] not in enabled and r.get('sha256') and r.get('hash_state') == 'done':
            off.setdefault(r['sha256'], []).append(r)
    out = []
    for g in groups:
        left, cands = [], []
        for m in g['files']:
            why = _member_problem(lib, m, lib._index.get(m['key']))
            if why:
                left.append({'key': m['key'], 'name': m['name'], 'path': m['path'], 'reason': why})
            else:
                cands.append(m)
        for r in off.get(g['sha256'], []):
            left.append({'key': r['key'], 'name': r['name'], 'path': r['path'],
                         'reason': 'That source is turned off or no longer listed.'})
        entry = {'sha256': g['sha256'], 'size': g['size'], 'keeper_key': '', 'delete_keys': [], 'left_alone': left,
                 'skipped': ''}
        out.append(entry)
        if not cands:
            entry['skipped'] = 'No copy here can be kept (each one is left alone for the reason given).'
            continue
        keeper = _choose(cands, rule, root_id)
        entry['keeper_key'] = keeper['key']
        kphys = physical_set(keeper, distros)
        taken: dict = {}
        for m in cands:
            if m is keeper:
                continue
            mp = physical_set(m, distros)
            if mp & kphys:
                left.append({'key': m['key'], 'name': m['name'], 'path': m['path'], 'reason': SAME_FILE})
                continue
            twin = next((taken[p] for p in mp if p in taken), None)
            if twin is not None:
                left.append({'key': m['key'], 'name': m['name'], 'path': m['path'],
                             'reason': 'The same file as %s seen through another path: it goes with that one.' % twin})
                continue
            for p in mp:
                taken[p] = m['path']
            entry['delete_keys'].append(m['key'])
        if not entry['delete_keys']:
            entry['skipped'] = 'Nothing to move: no other copy here may go to Holding.'
    return out


# ------------------------------------------------------------------ LoRA run view

_STEP_WORD = re.compile(r'(?:^|[_\-. ])(?:step|steps|s)[_\-]?(\d+)(?=[_\-. ]|\Z)', re.IGNORECASE)
_EPOCH_WORD = re.compile(r'(?:^|[_\-. ])(?:epoch|ep|e)[_\-]?(\d+)(?=[_\-. ]|\Z)', re.IGNORECASE)
_KOHYA_EPOCH = re.compile(r'-(\d{6})\Z')
_TRAILING = re.compile(r'_(\d{3,})(?:_r\d+)?\Z')
_STATE_DIR = re.compile(r'^state_(\d+)\Z')


def file_number(name: str, folder: str = '', job: str = '') -> dict:
    """{'epoch': n or None, 'step': n or None, 'trainer': True when the name is the Trainer's own
    <job>_<step:06d>.<ext>} from a checkpoint's file name (or its state_<step> folder)."""
    ext = fsops.model_ext(name)
    stem = name[:-len(ext)] if ext else name
    out = {'epoch': None, 'step': None, 'trainer': False}
    if job and re.fullmatch(re.escape(job) + r'_(\d{6})', stem):
        out.update(step=int(stem[len(job) + 1:]), trainer=True)
        return out
    m = _STEP_WORD.search(stem)
    if m:
        out['step'] = int(m.group(1))
        return out
    m = _EPOCH_WORD.search(stem)
    if m:
        out['epoch'] = int(m.group(1))
        return out
    m = _KOHYA_EPOCH.search(stem)
    if m:
        out['epoch'] = int(m.group(1))
        return out
    m = _TRAILING.search(stem)
    if m:
        out['step'] = int(m.group(1))
        return out
    m = _STATE_DIR.match(os.path.basename((folder or '').replace('\\', '/').rstrip('/')) if folder else '')
    if m:
        out['step'] = int(m.group(1))
    return out


def _samples_by_step(job_dir: str) -> dict:
    """step -> sample pictures in <job_dir>/samples named step<step:06d>_<i>.png (the Trainer's layout), in order of
    i; the folder itself must be a plain folder, each picture a plain file the page may show."""
    folder = os.path.join(job_dir, 'samples')
    try:
        if os.path.islink(folder) or not os.path.isdir(folder):
            return {}
        names = os.listdir(folder)
    except OSError:
        return {}
    found: dict = {}
    for n in names:
        m = _SAMPLE.match(n)
        if m:
            found.setdefault(int(m.group(1)), []).append((int(m.group(2)), os.path.join(folder, n)))
    out = {}
    for step, pics in found.items():
        good = []
        for _i, p in sorted(pics):
            if len(good) >= RUN_SAMPLES_PER_FILE:
                break
            try:
                if not os.path.islink(p) and previews.servable(p):
                    good.append(p)
            except OSError:
                continue
        if good:
            out[step] = good
    return out


def _preview_next_to(lib, side: str, path: str) -> str:
    try:
        local = lib._local_path(side, path)
        for p in previews.local_candidates(local) if local else []:
            if previews.servable(p):
                return p
    except Exception:
        log.exception('looking for the preview of %s failed', path)
    return ''


def runs_view(lib) -> list:
    """The RulZ Trainer runs with at least two linked files, newest first: {'run_id', 'job', 'started',
    'trigger_word', 'arch', 'files': [{'key', 'name', 'path', 'side', 'size', 'mtime', 'epoch', 'step', 'how',
    'preview' (a picture next to the file, or ''), 'samples' (the run's sample pictures of that step, only for the
    Trainer's own <job>_<step:06d> names)}]}. Read only."""
    records, _ = lib._assemble()
    by_run: dict = {}
    for r in records:
        run = r.get('run')
        if isinstance(run, dict) and run.get('run_id'):
            by_run.setdefault(run['run_id'], {'run': run, 'files': []})['files'].append(r)
    out = []
    for rid, g in by_run.items():
        if len({f['key'] for f in g['files']}) < 2:
            continue
        run = g['run']
        try:
            jd = lib._run_dir(run)
        except Exception:
            log.exception('finding the job folder of run %s failed', rid)
            jd = ''
        samples = _samples_by_step(jd) if jd else {}
        files = []
        for r in g['files']:
            num = file_number(r['name'], r.get('folder') or '', run.get('job') or '')
            files.append({'key': r['key'], 'name': r['name'], 'path': r['path'], 'side': r['side'],
                          'size': r['size'], 'mtime': r['mtime'], 'epoch': num['epoch'], 'step': num['step'],
                          'how': (r.get('run') or {}).get('how') or '',
                          'preview': _preview_next_to(lib, r['side'], r['path']),
                          'samples': list(samples.get(num['step'], [])) if num['trainer'] else []})
        big = float('inf')
        files.sort(key=lambda f: (f['step'] if f['step'] is not None else (f['epoch'] if f['epoch'] is not None
                                                                           else big), float(f['mtime'] or 0), f['key']))
        out.append({'run_id': rid, 'job': run.get('job') or '', 'started': run.get('started') or 0.0,
                    'trigger_word': run.get('trigger_word') or '', 'arch': run.get('arch') or '', 'files': files})
    out.sort(key=lambda x: (-float(x['started'] or 0), x['run_id']))
    return out
