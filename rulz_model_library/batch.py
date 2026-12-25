"""0.9.0: Batch move to Holding, Keep one copy of each, LoRA run view (see docs/contract.md, "0.9.0").

Only Delete (move to Holding), never removed for good, never a hard link made. Every rule is checked when the batch
is planned and again right before each file: the per-file work is the same body single actions run
(Library._run_one), so each file is its own action with its own start and end lines and its own Holding entry.

The functions take the Library and use its internals; service.py has the thin public methods."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import ntpath
import os
import posixpath
import re
import stat
import threading
import time

from . import fsops, headers, inbox, previews, verify
from .fileops import OpFailed
from .index import same_stat
from .runs import score_value

log = logging.getLogger(__name__)

PROBLEM_FLAGS = ('damaged?', 'changed on disk', 'hash mismatch', 'unsafe pickle')  # 'duplicate', 'copies differ' are fine
KEEP_RULES = ('folder', 'oldest', 'newest', 'shortest')
SAME_FILE = 'This is the kept file seen through another path.'
# 0.21.0: said on a file when no healthy copy of it would be left after the batch. A warning, never a refusal.
ONLY_COPY = 'This is the only copy the app knows.'
ONLY_LINKED = 'This is the only copy the app knows: its other listed paths are links to this file, not copies.'
NO_COPY_LEFT = 'No healthy copy would be left: %s %s.'
NO_COPY_SURE = 'No other healthy copy could be confirmed: %s %s.'  # one could not be looked at: it may be fine
COPY_UNKNOWN = 'This file has no current hash, so the app cannot tell whether another copy of it exists.'
KEPT = 'You chose to keep these copies.'
KEEPER_GONE = 'The kept copy disappeared when the other was moved: they were the same file. It was put back.'
FOUND = {'folder': 'in the run folder', 'hash': 'same file elsewhere'}  # how runs.link found a run's file
RUN_SAMPLES_PER_FILE = 8  # sample pictures of one checkpoint's step shown in the run view

_UNC = re.compile(r'^[\\/]{2}(?:wsl\.localhost|wsl\$)[\\/]([^\\/]+)(.*)\Z', re.IGNORECASE)
_MNT = re.compile(r'^/mnt/([A-Za-z])(?:/(.*))?\Z')
# the RulZ Trainer's own names (apps/RulzTrainer, rulztrainer/trainer.py): checkpoints <job>_<step:06d>.safetensors in
# the job folder, sample pictures <job folder>/samples/step<step:06d>_<i>.png (no prefix outside a race)
_SAMPLE = re.compile(r'^step(\d{6})_(\d+)\.png\Z')


# ------------------------------------------------------------------ one physical form for a path

def _win_prefix(p: str) -> str:
    """Separators as backslashes, and the \\\\?\\ \\\\?\\UNC\\ \\\\.\\ \\\\.\\UNC\\ prefixes taken off (they name the same
    file as the plain path)."""
    p = p.replace('/', '\\')
    low = p.lower()
    for pre, rep in (('\\\\?\\unc\\', '\\\\'), ('\\\\.\\unc\\', '\\\\'), ('\\\\?\\', ''), ('\\\\.\\', '')):
        if low.startswith(pre):
            return rep + p[len(pre):]
    return p


def _strip_segments(p: str) -> str:
    """Trailing dots and spaces of each segment taken off, as Windows does when it opens a path ('.' and '..'
    stay for normpath)."""
    drive, rest = ntpath.splitdrive(p)
    return drive + '\\'.join(s if s in ('.', '..') else s.rstrip(' .') for s in rest.split('\\'))


def _long_name(p: str) -> str:
    """An 8.3 short name (MODELS~1) as its long name, through GetLongPathNameW: only on Windows, only for a path
    with '~' in it, and only when the path exists (otherwise it is kept as it is; the inode and after-move checks
    are the safety net)."""
    if '~' not in p or not fsops.IS_WINDOWS:
        return p
    try:
        import ctypes
        f = ctypes.windll.kernel32.GetLongPathNameW
        f.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        f.restype = ctypes.c_uint32
        n = f(p, None, 0)
        if not n:
            return p
        buf = ctypes.create_unicode_buffer(n + 1)
        got = f(p, buf, n + 1)
        return buf.value if got and buf.value else p
    except Exception:
        return p


def _posix_norm(p: str) -> str:
    """Repeated slashes as one (a doubled leading // too), then normpath."""
    return posixpath.normpath(re.sub(r'/+', '/', p.replace('\\', '/')))


def physical(side: str, path: str, distros=(), windows_host: bool | None = None, long_names: bool = True) -> tuple:
    """(kind, path) that is the same for one physical file however it is spelled, from Windows or from WSL:
    - \\\\wsl.localhost\\<distro>\\x and \\\\wsl$\\<distro>\\x (also behind \\\\?\\UNC\\) become ('wsl', '/x') for the
      distro the WSL rows belong to (distros: the active one), and ('wsl:<distro lowercased>', '/x') for any other
      one (the distro compared
      without case, the case of x kept); /mnt/<d>/... seen from any distro is the Windows drive;
    - WSL /mnt/<d>/x becomes ('win', '<d>:\\x');
    - Windows paths: \\\\?\\ and \\\\.\\ prefixes taken off, / and repeated separators as one \\, trailing dots and
      spaces of each segment dropped, an existing 8.3 short name made long, compared without case.
    side 'win' on a Linux host is that machine's own file system (slashes collapsed, case kept).
    long_names False: no look at the disk for 8.3 names (for listings of every file)."""
    if windows_host is None:
        windows_host = fsops.IS_WINDOWS
    p = path or ''
    if not p:
        return ('', '')
    if side == 'win':
        if not windows_host:
            return ('win', _posix_norm(p))
        p = _win_prefix(p)
        m = _UNC.match(p)
        if m:
            distro = m.group(1)
            q = _posix_norm('/' + (m.group(2) or '').replace('\\', '/').lstrip('/'))
            if distro.lower() in {d.lower() for d in distros if d} or _MNT.match(q):
                return physical('wsl', q, distros, windows_host, long_names)
            return ('wsl:' + distro.lower(), q)
        p = ntpath.normpath(_strip_segments(ntpath.normpath(p)))
        if long_names:
            p = _long_name(p)
        return ('win', ntpath.normcase(ntpath.normpath(_strip_segments(p))))
    q = _posix_norm(p)
    m = _MNT.match(q)
    if m:
        win = m.group(1).upper() + ':\\' + (m.group(2) or '').replace('/', '\\')
        return physical('win', win, distros, True, long_names)
    return ('wsl', q)


def physical_set(row: dict, distros=(), windows_host: bool | None = None) -> set:
    """The physical forms of a row's path and of its real path (links and linked folders resolved by the scan)."""
    out = {physical(row['side'], row.get('path') or '', distros, windows_host),
           physical(row['side'], row.get('real_path') or '', distros, windows_host)}
    out.discard(('', ''))
    return out


def _distros(lib) -> tuple:
    """The distro the WSL rows belong to: the one this process uses. The configured one may differ until a restart
    (then its paths are another distro's files): it is tagged like any other distro."""
    return (lib._active,) if lib._active else ()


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
    pickle = lib._pickle_record(row, lib._index.get_pickle(row['key']) if pickles is None else pickles.get(row['key']))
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
    if root.kind == 'downloads':  # 0.10.0: a file about to be sorted is never the kept copy
        return 'The kept copy is in the Downloads inbox, which is not a place to keep files: keep another copy.'
    if headers.in_backup(k['path']) or headers.in_backup(k['real_path']):  # 0.16.0: listed by an older version
        return 'The kept copy is in a backup folder: keep a copy of the library.'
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

KEEPER_UNCHECKABLE = ('The kept copy cannot be checked (%s), so after the move this file could only stay Not checked '
                      'in Holding: it is left out.')


def _wsl_dry_runs(lib, rows: dict, keys: list, keeper_paths: list) -> tuple:
    """One agent run for every WSL file of the batch: (hold_dry for Library._plan, idents of keeper_paths (the WSL
    kept copies and, 0.21.0, the WSL copies the last-copy warning looks at), the error of a run that failed as a whole
    or ''). A run that fails as a whole gives each of its files that error;
    its keepers have no identity (round 5: plan refuses their pairs with that error, never moves them blind)."""
    reqs = []
    for k in keys:
        row = rows.get(k)
        if row is not None and row['side'] == 'wsl' and not lib._refusal(row):
            reqs.append((k, lib._hold_request(row)))
    if not reqs and not keeper_paths:
        return {}, {}, ''
    hold_dry: dict = {}
    try:
        res = lib._op('wsl', {'op': 'hold-plan', 'dry_run': True, 'requests': [r for _, r in reqs],
                              'roots': lib._all_roots('wsl'), 'idents': list(keeper_paths)})
        results = res.get('results') if isinstance(res.get('results'), list) else []
        idents = res.get('idents') if isinstance(res.get('idents'), dict) else {}
    except OpFailed as e:
        for k, r in reqs:
            hold_dry[k] = (r, e)
        return hold_dry, {}, e.message or e.code or 'the WSL helper failed'
    for i, (k, r) in enumerate(reqs):
        a = results[i] if i < len(results) and isinstance(results[i], dict) else None
        if a is None:
            hold_dry[k] = (r, OpFailed('os', 'No answer came back for this file from WSL: try again.'))
        elif a.get('ok') and isinstance(a.get('plan'), dict):
            hold_dry[k] = (r, a['plan'])
        else:
            hold_dry[k] = (r, OpFailed(str(a.get('code') or 'os'), str(a.get('error') or 'refused')))
    return hold_dry, idents, ''


def _win_dry_runs(lib, rows: dict, keys: list) -> dict:
    """hold_dry for the Windows files of the batch, planned in one go: each folder is listed once for the plan, not
    once per file. Every file is still looked at itself, and planned again on its own right before it moves."""
    reqs = []
    look = inbox.Look()
    for k in keys:
        row = rows.get(k)
        if row is not None and row['side'] == 'win' and not lib._refusal(row, look):
            reqs.append((k, lib._hold_request(row)))
    if len(reqs) < 2:
        return {}
    try:
        results = lib._op('win', {'op': 'hold-plan', 'dry_run': True, 'requests': [r for _, r in reqs]})['results']
    except OpFailed:
        return {}  # each file is planned on its own, with its own error
    hold_dry = {}
    for (k, r), a in zip(reqs, results):
        hold_dry[k] = (r, a['plan'] if a.get('ok') else OpFailed(a['code'], a['error']))
    return hold_dry


def _keeper_ident(side: str, path: str, wsl_idents: dict):
    if side == 'wsl':
        return wsl_idents.get(path)
    try:
        if os.path.islink(path):
            return None
        return fsops.ident_of(path)
    except OSError:
        return None


def _copy_rows(lib, rows: list) -> dict:
    """SHA-256 -> every index row that has it, those in turned-off sources too, for the SHA-256s of `rows` that have
    a current hash."""
    want = {r['sha256'] for r in rows if r is not None and lib._hash_ok(r)}
    out: dict = {}
    if want:
        for r in lib._index.all_files():
            if r.get('sha256') in want:
                out.setdefault(r['sha256'], []).append(r)
    return out


def _on_disk(row: dict, wsl_idents: dict) -> dict | None:
    """{'dev', 'ino'} of the file a row lists (a link: of its target) as it is on disk now; None when it is not there
    with the size and time the index has, or cannot be looked at. A WSL file: from the batch's one agent run."""
    if row['side'] == 'wsl':
        got = wsl_idents.get(row['real_path'])
        if not isinstance(got, dict) or not isinstance(got.get('mtime_ns'), int):
            return None
        size, mtime = got.get('size'), got['mtime_ns'] / 1e9
    else:
        try:
            st = os.stat(row['path'])
        except (OSError, ValueError):
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        got, size, mtime = {'dev': st.st_dev, 'ino': st.st_ino}, st.st_size, st.st_mtime
    return got if same_stat(size, mtime, row['size'], row['mtime']) else None


def _inode(side: str, ident) -> tuple | None:
    """One file on one side, for telling hard links apart; None when the ident does not say."""
    return (side, ident['dev'], ident['ino']) if _same_inode(ident, ident) else None


def _warn_last_copies(lib, rows: dict, entries: list, copies: dict, wsl_idents: dict, pickles: dict) -> None:
    """Set item['last_copy'] and put a warning first on each included file of which no healthy copy would be left
    after the batch: 'only' (the app never knew another one), 'last' (it knows others, but none counts) or 'unknown'
    (no current hash). A copy counts only when it is another physical file (not a link to, a hard link of or another
    path of this one), is not going to Holding itself, is in a turned-on source (a turned-off one is not looked at, so
    it is not known to be there), has a finished, current hash and no problem flag, and is on disk as the index has it.
    Nothing is said on a file whose kept copy stays (Keep one copy of each), nor on a link: only the link moves."""
    distros = _distros(lib)
    going_paths: set = set()
    going_files: set = set()
    for e in entries:
        row = rows[e['item']['key']]
        if row.get('is_link'):
            going_paths.add(physical(row['side'], row['path'], distros))
        else:
            going_paths |= physical_set(row, distros)
            going_files.add(_inode(row['side'], e['item']['model_ident']))
    going_files.discard(None)
    for e in entries:
        item = e['item']
        row = rows[item['key']]
        if e['keeper'] is not None or row.get('is_link'):
            continue
        if not lib._hash_ok(row):
            item['last_copy'] = 'unknown'
            item['warnings'].insert(0, COPY_UNKNOWN)
            continue
        mine, my_file = physical_set(row, distros), _inode(row['side'], item['model_ident'])
        others = []  # (row, its physical paths, its file, its problem flags, why it was not looked at)
        for other in copies.get(row['sha256'], []):
            if other['key'] == row['key']:
                continue
            root = lib._root_by_id(other['root_id'])
            off = root is None or not root.enabled
            ident = None if off else _on_disk(other, wsl_idents)
            others.append((other, physical_set(other, distros), _inode(other['side'], ident),
                           [] if off else problem_flags(lib, other, pickles),
                           'off' if off else 'unchecked' if ident is None or not lib._hash_ok(other) else ''))
        # a problem found under one path of a file is a problem of the file under all of its paths
        bad_paths = {p for _, paths, _, flags, _ in others if flags for p in paths}
        bad_files = {f for _, _, f, flags, _ in others if flags and f is not None}
        why_not, linked, healthy = set(), 0, False
        for other, paths, its_file, flags, state in others:
            if paths & mine or (its_file is not None and its_file == my_file):
                linked += 1
            elif paths & going_paths or its_file in going_files:
                why_not.add((0, other['key'], 'is also in this list'))
            elif state == 'off':
                why_not.add((2, other['key'], 'is in a source that is turned off'))
            elif flags or paths & bad_paths or its_file in bad_files:
                why_not.add((1, other['key'], 'has a problem (%s)' % ', '.join(flags) if flags else 'has a problem'))
            elif state:
                why_not.add((3, other['key'], 'could not be checked'))
            else:
                healthy = True
                break
        if healthy:
            continue
        if why_not:
            item['last_copy'] = 'last'
            phrases = dict.fromkeys(text for _, _, text in sorted(why_not))
            sure = NO_COPY_SURE if any(rank == 3 for rank, _, _ in why_not) else NO_COPY_LEFT
            warning = sure % ('the other copy' if len(why_not) == 1 else 'every other copy',
                              ' or '.join(phrases))
        else:
            item['last_copy'] = 'only'
            warning = ONLY_LINKED if linked else ONLY_COPY
        item['warnings'].insert(0, warning)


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
    copies = _copy_rows(lib, [rows[k] for k in keys if k not in keep])
    wsl_copies = [r['real_path'] for same in copies.values() if len(same) > 1 for r in same
                  if r['side'] == 'wsl' and lib._active]
    hold_dry, wsl_idents, wsl_error = _wsl_dry_runs(lib, rows, keys, list(dict.fromkeys(wsl_keepers + wsl_copies)))
    hold_dry.update(_win_dry_runs(lib, rows, keys))
    pickles = lib._index.pickle_map()
    # every kept copy of the batch: no file going to Holding may be one of them seen through another path
    keeper_phys = {}
    for kk, r in keeper_rows.items():
        for p in physical_set(r, distros):
            keeper_phys.setdefault(p, kk)
    items, entries, seen_phys = [], [], {}
    # a group can be marked after Keep one copy listed it: every plan refuses its pairs, delete_many's own too
    records = lib._assemble()[1] if keep else {}
    for key in keys:
        row = rows.get(key)
        kk = keep.get(key) if isinstance(keep.get(key), str) and keep.get(key) else None
        item = {'key': key, 'name': row['name'] if row else '', 'path': row['path'] if row else '',
                'side': row['side'] if row else '', 'size': int(row['size'] or 0) if row else 0, 'keeper_key': kk,
                'frees_no_space': False, 'refusal': '', 'warnings': [], 'model_ident': None, 'included': False,
                'last_copy': ''}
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
            if (records.get(key) or {}).get('kept_copies'):
                item['refusal'] = KEPT
                continue
            why = keeper_problem(lib, row, kk, delete_set, pickles)
            if why:
                item['refusal'] = why
                continue
            keeper = keeper_rows.get(kk) or lib._index.get(kk)
            keeper_ident = _keeper_ident(keeper['side'], keeper['path'], wsl_idents)
            if not fsops._ident_ok(keeper_ident):  # round 5: the after-move check could never confirm it
                why = wsl_error if keeper['side'] == 'wsl' and wsl_error else 'which file it is could not be read'
                item['refusal'] = KEEPER_UNCHECKABLE % why
                continue
            if keeper['side'] == row['side'] and _same_inode(item['model_ident'], keeper_ident):
                item['frees_no_space'] = True  # a hard link of the kept copy: holding it frees nothing
        for p in mine:
            seen_phys.setdefault(p, row['path'])
        if item['frees_no_space'] and key not in include:
            continue
        item['included'] = True
        entries.append({'item': item, 'info': info, 'keeper': keeper, 'delete_set': delete_set,
                        'keeper_ident': keeper_ident if keeper else None})
    _warn_last_copies(lib, rows, entries, copies, wsl_idents, pickles)
    answer = {'items': items,
              'total_bytes': sum(e['item']['size'] for e in entries if not e['item']['frees_no_space']),
              'fingerprint': fingerprint(entries)}
    return answer, entries


def fingerprint(entries: list) -> str:
    """SHA-256 over, per included item in order: key, model file path, size and ident, keeper key, and the keeper's
    size, mtime and identity (round 5: size, mtime_ns, inode, so a keeper swapped for another file of the same size
    and time after the user confirmed changes the plan). Side files are not in it (same-stem models share them: they go
    with whichever is held last). 0.21.0: an item's last_copy is in it when set, so a copy that stops counting after
    the user confirmed changes the plan."""
    data = []
    for e in entries:
        it, keeper = e['item'], e['keeper']
        data.append([it['key'], it['path'], it['size'], it['model_ident'], it['keeper_key'],
                     keeper['size'] if keeper else None, keeper['mtime'] if keeper else None,
                     {k: (e.get('keeper_ident') or {}).get(k) for k in fsops.HELD_KEYS} if keeper else None]
                    + ([it['last_copy']] if it.get('last_copy') else []))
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
    if fingerprint_ is None and any(isinstance(v, str) and v for v in dict(keep or {}).values()):
        raise ValueError('Keeping one copy needs the plan you confirmed: plan the batch first and pass its '
                         'fingerprint.')
    lib._check_idle()
    marks = lib._keeps.revision
    answer, entries = plan(lib, keys, keep, include_no_space)
    if fingerprint_ is not None and answer['fingerprint'] != fingerprint_:
        raise PlanChanged()
    if not entries:
        raise ValueError('None of these files can be moved to the holding folder.')
    bid = os.urandom(6).hex()
    with lib._lock:  # with keep_copies: a group marked since the plan was made is not moved, a later mark is refused
        if keep and lib._keeps.revision != marks:
            raise PlanChanged()
        started = lib._take_slot('batch', '%d file%s' % (len(entries), '' if len(entries) == 1 else 's'))
    if not started:
        lib._check_idle()
        raise ValueError('Another file action is running: wait for it to finish.')
    with lib._lock:
        lib._act['total'] = len(entries)
    t = threading.Thread(target=run_batch, args=(lib, bid, entries), name='ml-action', daemon=True)
    lib._act_thread = t
    t.start()


@contextlib.contextmanager
def _pinned(lib, distro: str):
    """While the app closes, the distro is no longer handed out (Library._wsl_distro): the batch's own after-move
    steps for the file it just moved (keeper check, look-up, put-back) still use the distro of the batch."""
    lib._op_pin.distro = distro or ''
    try:
        yield
    finally:
        lib._op_pin.distro = ''


def _disk_state(lib, row: dict) -> tuple:
    """(present, size, mtime) of an index row's file on its own side right now (a WSL file: one agent run).
    present None when it cannot be told."""
    side = row['side']
    try:
        st = lib._op(side, {'op': 'stat', 'path': row['path'], 'roots': lib._all_roots(side)})
    except OpFailed as e:
        log.warning('could not look at %s: %s', row['path'], e.message)
        return None, None, None
    if not st.get('exists'):
        return False, None, None
    if st.get('broken') or st.get('is_link') or not st.get('is_file'):
        return None, st.get('size'), st.get('mtime')
    return True, st.get('size'), st.get('mtime')


def recheck_source(lib, e: dict) -> str:
    """Right before a file goes: its index row is still there with the size and mtime of the plan; a file whose
    hash was done when planned (always for a keep pair) still has that SHA-256, done; a keep pair's file still has a
    current hash and no problem flag. '' = fine."""
    item, planned = e['item'], e['info']['row']
    row = lib._index.get(item['key'])
    if row is None:
        return 'This file is not in the library any more.'
    if not same_stat(row['size'], row['mtime'], planned['size'], planned['mtime']):
        return 'This file changed on disk since you looked.'
    if item['keeper_key'] or (planned.get('hash_state') == 'done' and planned.get('sha256')):
        if row.get('hash_state') != 'done' or row.get('sha256') != planned.get('sha256'):
            return 'This file no longer has the hash it had when you looked.'
    if item['keeper_key']:
        if not lib._hash_ok(row):
            return 'This file has no finished, current hash.'
        flags = problem_flags(lib, row)
        if flags:
            return 'This file has a problem now (%s).' % ', '.join(flags)
    return ''


def recheck_keeper(lib, e: dict, sha: str) -> str:
    """Right before a keep pair's file goes, every keeper rule again: the keeper is in the index, not in the delete
    set, not a link, its source on, its hash finished and current with the file's SHA-256, no problem flag, not the
    same physical file as the file, and its size and mtime on disk still those of the index. '' = fine."""
    item = e['item']
    k = lib._index.get(item['keeper_key'] or '')
    if k is None:
        return 'The kept copy is not in the library any more.'
    if item['keeper_key'] in e.get('delete_set', ()):
        return 'The kept copy is also in the list to move to Holding.'
    if k.get('is_link'):
        return 'The kept copy is a link now.'
    if lib._refusal(k):
        return 'The kept copy cannot be checked: %s' % lib._refusal(k)
    if not lib._hash_ok(k) or k['sha256'] != sha:
        return 'The kept copy no longer has the same finished hash.'
    flags = problem_flags(lib, k)
    if flags:
        return 'The kept copy has a problem now (%s).' % ', '.join(flags)
    row = lib._index.get(item['key']) or e['info']['row']
    distros = _distros(lib)
    if physical_set(row, distros) & physical_set(k, distros):
        return SAME_FILE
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


def _where(lib, info: dict) -> tuple:
    """After a hold that did not answer cleanly, find the entry by the hold's own token (its nonce, in the journal):
    ('held', {'id', 'holding'}) when that entry finished (state held, no problem) and holds the model file;
    ('unknown', None) when that entry exists in any other state (nothing is put back from it); ('here', None) when
    there is no such entry and the file is still in its place; ('unknown', None) otherwise."""
    side, path, nonce = info['side'], info['row']['path'], info.get('hold_nonce') or ''
    holding = info.get('holding_planned') or ''
    req = {'op': 'held-list', 'holdings': [holding]} if holding else \
        {'op': 'held-list', 'roots': lib._all_roots(side), 'all_roots': lib._all_roots(side)}
    try:
        mine = [x for x in lib._op(side, req)['entries'] if nonce and x.get('nonce') == nonce]
    except Exception:
        log.exception('looking up the holding entry of %s failed', path)
        mine = []
    for x in mine:
        model = [f for f in x.get('files') or [] if f.get('model')]
        if x.get('state') == 'held' and not x.get('problem') and len(model) == 1 and model[0].get('present') \
                and model[0].get('orig_path') == path:
            return 'held', {'id': x['id'], 'holding': x['holding']}
        return 'unknown', None
    try:
        present, _size, _mtime = _disk_state(lib, info['row'])
    except Exception:
        present = None
    if present is True:
        return 'here', None
    return 'unknown', None


def _confirm(lib, e: dict, info: dict, held: dict) -> dict:
    """The confirm-held answer for the keeper after the move ({'exists', 'confirmed', 'cleared', 'unverifiable',
    'reason'}): fsops judges the keeper and, only when it is the planned file (plain, size, time and identity),
    clears the entry's check_pending in that same run. A keeper on the other side than the entry is looked at on its
    own side first (keeper-look: the same lstat checks, identity included), and that look is judged with the entry.
    Raises OpFailed('unsafe') for a WSL /mnt/<x> holding folder the Windows side finds unsafe (the caller: unchecked)."""
    keeper, side = e['keeper'], info['side']
    if side == 'wsl':  # round 5: WSL's /mnt/<x> holding is checked from the Windows side, as hold/restore/empty do
        problem = lib._win_holding_problem((held or {}).get('holding') or '', create=False)
        if problem:
            raise OpFailed('unsafe', problem)
    base = {'op': 'confirm-held', 'holding': (held or {}).get('holding'), 'id': (held or {}).get('id'),
            'nonce': info.get('hold_nonce'), 'expect_size': keeper['size'], 'expect_mtime': keeper['mtime']}
    ident = e.get('keeper_ident')
    if isinstance(ident, dict):
        base['keeper_ident'] = {k: ident.get(k) for k in fsops.HELD_KEYS}
    if keeper['side'] != side:
        look = lib._op(keeper['side'], {'op': 'keeper-look', 'path': keeper['path'],
                                        'roots': lib._all_roots(keeper['side'])})
        base['keeper_look'] = {k: look.get(k) for k in ('exists', 'plain', 'size', 'mtime', 'ident')}
    else:
        base.update(keeper=keeper['path'], roots=lib._all_roots(side))
    ans = lib._op(side, base)
    if ans.get('confirmed') and not ans.get('cleared'):
        log.warning('the kept copy of %s is there, but its Holding entry %s still says not checked: %s',
                    info['row']['path'], base['id'], ans.get('reason'))
    return ans


NOT_CHECKED = ('%s was moved to the holding folder (entry %s), but its kept copy could not be confirmed (%s). It shows '
               'as Not checked on the Holding tab and is never emptied automatically: check the kept copy %s, then '
               'Restore or Empty that entry.')


def _check_after_move(lib, e: dict, info: dict, held: dict, bid: str) -> tuple:
    """The keeper must still be on disk, unchanged, after its pair's file went to Holding (confirmed, which clears
    the entry's check_pending); a look that positively says the keeper is gone, not a plain file or another file
    puts the file back at once. ('kept' | 'unchecked' | 'back' | 'stuck', message). 'unchecked': the keeper could
    not be confirmed and nothing says it changed (no complete record to compare, a look or a confirm that failed or
    gave no clear answer, such as a WSL helper timeout, an unsafe holding folder, or a journal that could not be
    updated): the file stays in Holding, its entry Not checked, nothing is put back. Never raises. Anything but a
    confirmation that was written leaves the entry pending (never emptied automatically)."""
    item, keeper = e['item'], e['keeper']
    try:
        ans = _confirm(lib, e, info, held)
        if not isinstance(ans, dict):
            raise TypeError('no answer')
    except Exception as err:  # round 5: not knowing is not "gone": no put-back for it
        log.exception('looking at the kept copy %s failed', keeper.get('path'))
        msg = getattr(err, 'message', None) or str(err) or type(err).__name__
        ans = {'unverifiable': True, 'reason': 'the kept copy could not be looked at (%s)' % msg}
    if ans.get('confirmed') is True and ans.get('cleared') is True:
        return 'kept', ''
    gone = ans.get('exists') is False and not ans.get('unverifiable')
    changed = ans.get('exists') is True and ans.get('confirmed') is False and not ans.get('unverifiable')
    if not (gone or changed):
        if ans.get('confirmed') is True:
            why = 'the holding journal could not be updated'
        else:
            why = str(ans.get('reason') or '')
            if why.startswith(fsops.NOT_CONFIRMED):
                why = why[len(fsops.NOT_CONFIRMED):]
        why = why.strip().rstrip('.') or 'no complete record to compare'
        return 'unchecked', NOT_CHECKED % (item['path'], (held or {}).get('id'), why, keeper['path'])
    first = KEEPER_GONE[:KEEPER_GONE.index(' It was put back.')] if gone else \
        'The kept copy changed when the other was moved.'
    try:
        back, why = _put_back(lib, info, held or {}, bid)
    except Exception as err:
        log.exception('putting %s back failed', item['path'])
        back, why = False, str(err) or 'error'
    if back:
        return 'back', (KEEPER_GONE if gone else first + ' It was put back.') + ' Rescan to list it again.'
    return 'stuck', ('%s Putting %s back failed (%s): it is in Holding (entry %s), use Restore there.'
                     % (first, item['path'], why, (held or {}).get('id')))


def _file_ref(item: dict) -> dict:
    return {'name': item['name'], 'path': item['path'], 'key': item['key']}


def run_batch(lib, bid: str, entries: list) -> None:
    """The batch's one worker thread: per file in order, stop on Cancel or closing (between files only), re-check
    the file and its keeper, plan the file again (the model must be the one confirmed), hold it through the
    single-action body (the source's refusal checked again right before the move), then check that the keeper is
    still there (else put the file back at once). A hold that may have moved the file without a clean answer is
    looked up in its holding folder and checked the same way. The first failure stops the batch; files already
    done stay in Holding."""
    total = len(entries)
    done: list = []  # items whose file is in Holding
    not_checked: list = []  # 0.9.0 round 4: of those, the ones whose kept copy could not be confirmed
    ok, message, code = True, '', ''
    distro = lib._active or ''
    lib._current_batch = bid
    lib._log_action({'event': 'start', 'action': bid, 'op': 'batch', 'kind': 'batch', 'side': None,
                     'paths': [e['info']['row']['path'] for e in entries],
                     'sizes': [e['item']['size'] for e in entries], 'target': '', 'partials': [], 'entries': [],
                     'keep': {e['item']['key']: e['item']['keeper_key'] for e in entries if e['item']['keeper_key']}})
    suffix_done = 0  # files moved before the one that stopped the batch
    try:
        for i, e in enumerate(entries):
            item = e['item']
            suffix_done = len(done)
            if lib._shutdown.is_set():
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                break
            if lib._act_cancel.is_set():
                ok, code, message = False, 'cancelled', 'Cancelled.'
                break
            with lib._lock:
                lib._act.update(name=item['name'], done=i, total=total, phase='')
            sha = e['info']['row'].get('sha256')
            why = recheck_source(lib, e)
            if not why and item['keeper_key']:
                why = recheck_keeper(lib, e, sha)
            if why:
                ok, code, message = False, 'changed', '%s was not moved: %s' % (item['path'], why)
                break
            try:
                info = lib._plan('delete', key=item['key'], warnings=False)
            except (ValueError, OpFailed) as err:
                ok, code = False, getattr(err, 'code', '') or 'changed'
                message = '%s was not moved: %s' % (item['path'], getattr(err, 'message', None) or str(err))
                break
            mf = _model_file(info)
            # as in recheck_source: a file not hashed when planned may have got its first hash since
            planned_hashed = item['keeper_key'] or (e['info']['row'].get('hash_state') == 'done' and sha)
            if mf.get('path') != item['path'] or int(mf.get('size') or 0) != item['size'] \
                    or mf.get('ident') != item['model_ident'] or (planned_hashed and info['row'].get('sha256') != sha):
                ok, code = False, 'changed'
                message = '%s was not moved: it changed since you looked.' % item['path']
                break
            if lib._shutdown.is_set():  # no new file once closing has begun
                ok, code, message = False, 'cancelled', 'Stopped: the app is closing.'
                break

            def still_allowed(key=item['key']) -> None:
                if lib._shutdown.is_set():  # closing began during the hash or pickle wait: this file does not start
                    raise OpFailed('cancelled', 'Stopped: the app is closing.')
                row = lib._index.get(key)
                why_now = lib._refusal(row) if row is not None else 'That file is not in the library any more.'
                if why_now:
                    raise OpFailed('changed', why_now)

            info['hold_nonce'] = os.urandom(16).hex()  # in the entry's journal: finds it if the hold gives no answer
            info['check_pending'] = bool(item['keeper_key'])  # the journal says so from before the move
            one_ok, one_msg, one_code, _result = lib._run_one(info, batch=bid, before=still_allowed)
            held = info.get('held_answer')  # set by _do_hold right after the move, before anything else
            if held is None and not one_ok:
                with _pinned(lib, distro):
                    where, found = _where(lib, info)
                if where == 'here':
                    ok, code, message = False, one_code or 'os', '%s was not moved: %s' % (item['path'], one_msg)
                    break
                if where == 'unknown':
                    ok, code = False, one_code or 'os'
                    message = ('%s may have been moved to the holding folder (%s), but this could not be confirmed: '
                               'check the Holding tab, then rescan.' % (item['path'], one_msg))
                    break
                held = found
            # the file is in Holding now
            if item['keeper_key']:
                cid = os.urandom(6).hex()  # a durable mark: an unfinished check shows at the next start and holds
                lib._log_action({'event': 'start', 'action': cid, 'op': 'batch-check', 'kind': 'batch-check',
                                 'side': info['side'], 'paths': [item['path']], 'sizes': [item['size']],
                                 'target': '', 'partials': [], 'entries': [], 'batch': bid, 'held': dict(held or {}),
                                 'keeper': e['keeper']['path']})  # back the auto-empty of that entry
                lib._current_check = cid
                try:
                    with _pinned(lib, distro):
                        state, after = _check_after_move(lib, e, info, held, bid)
                finally:
                    lib._current_check = None
                check_code = {'kept': '', 'unchecked': 'unchecked'}.get(state, 'changed')
                if state != 'stuck':  # a file that could not be put back stays an unfinished check in History
                    lib._log_action({'event': 'end', 'action': cid, 'op': 'batch-check', 'ok': state == 'kept',
                                     'code': check_code, 'message': after, 'result': {'state': state}})
                if state != 'kept':
                    ok, code, message = False, check_code, after
                    if state in ('stuck', 'unchecked'):
                        done.append(item)  # it is in Holding
                    if state == 'unchecked':
                        not_checked.append(item)  # moved, but Not checked: never a silent success
                    break
            done.append(item)
            with lib._lock:
                lib._act['done'] = i + 1
            if not one_ok:
                ok, code = False, one_code or 'os'
                message = '%s was moved to the holding folder, but then: %s' % (item['path'], one_msg)
                suffix_done = len(done) - 1
                break
        else:
            message = 'Moved %d file%s to the holding folder.' % (len(done), '' if len(done) == 1 else 's')
    except Exception as err:
        log.exception('the batch %s failed', bid)
        ok, code, message = False, 'os', str(err) or 'The batch failed.'
        suffix_done = len(done)
    finally:
        if not ok and suffix_done:
            message += ' %d file%s moved before this stay in Holding.' % (suffix_done, '' if suffix_done == 1 else 's')
        done_keys = {x['key'] for x in done}
        done_refs = [_file_ref(x) for x in done]
        not_done_refs = [_file_ref(e['item']) for e in entries if e['item']['key'] not in done_keys]
        not_checked_refs = [_file_ref(x) for x in not_checked]
        lib._log_action({'event': 'end', 'action': bid, 'op': 'batch', 'ok': ok, 'code': code, 'message': message,
                         'result': {'done': done_refs, 'not_done': not_done_refs, 'not_checked': not_checked_refs}})
        lib._current_aid = None
        lib._current_batch = None
        (log.info if ok else log.warning)('batch %s %s: %s', bid, 'done' if ok else 'stopped', message)
        with lib._lock:
            lib._act.update(running=False, phase='', done=len(done), message=message if ok else '',
                            error='' if ok else message, error_code=code,
                            last={'op': 'batch', 'ok': ok, 'message': message, 'code': code, 'time': time.time(),
                                  'done': done_refs, 'not_done': not_done_refs,
                                  'done_names': [x['name'] for x in done_refs],
                                  'not_done_names': [x['name'] for x in not_done_refs],
                                  'not_checked': not_checked_refs,
                                  'key': None, 'from_key': None})
        lib._start_pickle_check()
        lib._release_index()


# ------------------------------------------------------------------ Keep one copy of each

def _member_problem(lib, m: dict, row: dict | None) -> str:
    """Why a duplicate group member is never deleted nor kept ('' = it may be either)."""
    root = lib._root_by_id(m['root_id'])
    if root is not None and root.kind == 'hf_cache':
        return 'Hugging Face cache files are look-only.'
    if root is not None and root.kind == 'downloads':  # 0.10.0: neither kept nor removed by Keep one copy
        return 'In the Downloads inbox: sort it from the Inbox tab.'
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
    'name', 'path', 'reason'}], 'skipped': reason or ''}. A group kept on purpose is skipped, its files left alone.
    Nothing is checked on disk here: plan_batch with the keep map does that (and marks hard links)."""
    if rule not in KEEP_RULES:
        raise ValueError('Unknown rule: choose folder, oldest, newest or shortest.')
    if rule == 'folder':
        root = lib._root_by_id(root_id or '')
        if root is None or not root.enabled or root.kind == 'downloads':
            raise ValueError('Choose a folder that is turned on.')
    distros = _distros(lib)
    groups = lib.duplicates()
    enabled = set(lib._enabled_ids())
    off: dict = {}
    rows = {r['key']: r for r in lib._index.all_files()}
    for r in rows.values():
        if r['root_id'] not in enabled and r.get('sha256') and r.get('hash_state') == 'done':
            off.setdefault(r['sha256'], []).append(r)
    out = []
    for g in groups:
        if g.get('kept'):
            out.append({'sha256': g['sha256'], 'size': g['size'], 'keeper_key': '', 'delete_keys': [],
                        'left_alone': [{'key': m['key'], 'name': m['name'], 'path': m['path'],
                                        'reason': 'Kept on purpose.'} for m in g['files']],
                        'skipped': KEPT})
            continue
        left, cands = [], []
        for m in g['files']:
            why = _member_problem(lib, m, rows.get(m['key']))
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

# Only forms that are surely a number of the training (round 3): the Trainer's <job>_<step:06d> at the very end of
# the stem, kohya's -<epoch:06d>, and an epoch word (e4, ep4, epoch4) at the very end after a separator. Any other
# number in a name (furry_e621_v3, style_s1024_final, char_v1_1024, mylora_v2_000) is not read: no number, and such
# rows sort by modified time.
_TRAINER_STEP = re.compile(r'_(\d{6})\Z')
_KOHYA_EPOCH = re.compile(r'-(\d{6})\Z')
_EPOCH_END = re.compile(r'[_\-. ](?:epoch|ep|e)[_\-]?(\d+)\Z', re.IGNORECASE)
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
    m = _KOHYA_EPOCH.search(stem)
    if m:
        out['epoch'] = int(m.group(1))
        return out
    m = _TRAINER_STEP.search(stem)
    if m:
        out['step'] = int(m.group(1))
        return out
    m = _EPOCH_END.search(stem)
    if m:
        out['epoch'] = int(m.group(1))
        return out
    m = _STATE_DIR.match(os.path.basename((folder or '').replace('\\', '/').rstrip('/')) if folder else '')
    if m:
        out['step'] = int(m.group(1))
    return out


# ------------------------------------------------------------------ likeness scores (0.19.0)

# What the Trainer puts after <job> (and a race configuration's _<name>) in a LoRA's name: ckptnames.py, trainer.py.
_SAVE_TAIL = re.compile(r'(?P<reward>_reward)?'
                        r'(?:_(?:(?P<step>\d{6})'
                        r'|(?P<best>best_face|best_body|best)'
                        r'(?:_(?!r\d+(?:_|\Z))(?!finetune\Z)(?P<person>[A-Za-z0-9]+))?'  # one person's own best
                        r'|(?P<held>holdout_best)'
                        r'|(?P<end>final|dropped)'
                        r'|(?P<switch>switch[12]_[A-Za-z0-9_.+-]+_\d{6})))?'
                        r'(?:_r\d+)?(?:_finetune)?\Z')
_EXPERT = re.compile(r'_(?:high|low)_noise\Z')
_BEST_KEYS = {'best': 'likeness_best', 'best_face': 'likeness_best_face', 'best_body': 'likeness_best_body'}
_SAME_SCORE = 0.06  # a header has two decimals of the value the record keeps with one
NOTE_PEOPLE = "Weakest person's score."
NOTE_HELD = 'Best by the held-out photos, not by likeness. This is the probe score at its step.'
NOTE_ONE_PART = 'Best by the %s score alone. This is the probe score at its step.'


def _header_score(value) -> float | None:
    """A score written as text in a LoRA's header, None when it is not a plain number."""
    try:
        return score_value(float(value) if isinstance(value, str) and len(value) <= 32 else value)
    except ValueError:
        return None


def _save_of(rest: str, names, meta: dict):
    """(race configuration or '', match of _SAVE_TAIL) for the part of a name after the job, or None."""
    plain = _SAVE_TAIL.match(rest)
    if plain and plain['best'] and any(k in meta for k in _BEST_KEYS.values()):
        return '', plain  # a best file carries its score: <job>_best is not the final save of a racer called 'best'
    for name in sorted(names, key=len, reverse=True):
        if rest.startswith('_' + name):
            m = _SAVE_TAIL.match(rest[len(name) + 1:])
            if m:
                return name, m
    return ('', plain) if plain and not plain['end'] else None


def likeness_for(name: str, folder: str, meta: dict, job: str, scores: dict | None) -> tuple[dict | None, bool]:
    """(the likeness score of one file of a run's job folder, whether it may be the run's highest).

    The score is {'combined', 'face', 'body', 'step', 'from', 'person', 'note'} or None: 'from' is 'file' for the value
    the Trainer wrote into a best file's header and 'run' for the record's smoothed probe score at the file's step.
    combined is None for a face-only or body-only value. Nothing is guessed: a name the Trainer does not give, a
    state_<step> folder, weights that may differ from the probed ones and a step without a probe have no score.
    scores: runs._scores of the run's record. Never raises."""
    ext = fsops.model_ext(name)
    stem = _EXPERT.sub('', name[:-len(ext)] if ext else name)
    if not job or not stem.startswith(job) or _STATE_DIR.match(posixpath.basename(folder.replace('\\', '/'))):
        return None, False
    meta = meta if isinstance(meta, dict) else {}
    known = scores or {}
    parsed = _save_of(stem[len(job):], known.get('names') or (), meta)
    if parsed is None or parsed[1]['switch']:  # a switch file holds the pulled weights, not the probed ones
        return None, False
    racer, m = parsed
    text = str(meta.get('ss_steps', ''))
    step = int(text) if text.isascii() and text.isdigit() and len(text) <= 9 else int(m['step']) if m['step'] else None
    race = bool(known.get('race')) or 'rulztrainer_race' in meta
    racers = known.get('racers') or {}
    note = NOTE_PEOPLE if known.get('people') or 'likeness_weakest' in meta else ''

    def entry(combined, face, body, source, person='', why=None):
        return {'combined': combined, 'face': face, 'body': body, 'step': step, 'from': source, 'person': person,
                'note': note if why is None else why}

    def at_step(series):
        return (series or {}).get(step) if step is not None else None

    best = m['best']
    if m['person'] or (best and 'likeness_person' in meta):  # one person's own best: no series belongs to it
        person = ''.join(c for c in str(meta.get('likeness_person') or '') if c.isprintable()).strip()[:40]
        value = _header_score(meta.get(_BEST_KEYS[best]))
        if not m['person'] or not person or value is None:
            return None, False
        return entry(value if best == 'best' else None, value if best == 'best_face' else None,
                     value if best == 'best_body' else None, 'file', person, ''), False
    if best:
        key = _BEST_KEYS[best]
        if key in meta:
            own = _header_score(meta[key])
            if own is None:
                return None, False
            if best != 'best':
                return entry(None, own if best == 'best_face' else None, own if best == 'best_body' else None,
                             'file', why=''), False
            if not race:
                candidates = [known.get('series') or {}]
            else:
                # the last one racing goes on after the race: its later probes are under 'winner'
                candidates = [racers.get(racer) or {}, racers.get('winner') or {}] if racer else list(racers.values())
            matches = []
            for series in candidates:
                found = at_step(series)
                if found and abs(found[0] - own) <= _SAME_SCORE:
                    matches.append(found)
            combined, face, body = matches[0] if len(matches) == 1 else (round(own, 1), None, None)
            # another value at that step in the record: the file was given to the wrong run
            identified = len(matches) == 1 or bool((not race or racer) and candidates[0]
                                                   and not any(at_step(c) for c in candidates))
            return entry(combined, face, body, 'file'), identified
    if race:
        series = racers.get(racer) if racer else racers.get('winner')
        if not racer and not at_step(series):  # the last one racing: its own probes from before the race ended
            series = racers.get(str(meta.get('rulztrainer_race', '')).split(':', 1)[0].strip())
    else:
        series = known.get('series')
    end_of_run = not (best or m['held'] or m['step'])  # a final or dropped save: written after the last probe
    if end_of_run and ((known.get('lookahead') and not m['reward']) or (m['end'] == 'dropped' and known.get('relay'))):
        return None, False  # Keel's lookahead pull, or a relay's hand-over, may have changed the weights since
    if known.get('early_pull') and not best and not m['reward']:
        return None, False  # the pull can come between the save and the probe of the same step
    found = at_step(series)
    if not found:
        return None, False
    if m['held']:
        return entry(*found, 'run', why=f'{NOTE_HELD} {note}'.strip()), False
    if best and best != 'best':  # a fine-tune's face or body best carries no value of its own
        return entry(*found, 'run', why=f'{NOTE_ONE_PART % best[5:]} {note}'.strip()), False
    return entry(*found, 'run'), True


def _likeness_of_files(records: list, job: str, scores: dict | None) -> list:
    """[(score or None, may be the highest)] for the files of one run. A copy linked by its SHA-256 has the score of
    the same content in the run folder."""
    out, by_sha = [], {}
    if scores and any(k in (r.get('meta') or {}) for r in records if (r.get('run') or {}).get('how') == 'folder'
                      for k in ('likeness_weakest', 'likeness_person')):
        scores = {**scores, 'people': True}  # the record alone may not show it
    for r in records:
        found = (None, False)
        if (r.get('run') or {}).get('how') == 'folder':
            try:
                found = likeness_for(r['name'], r.get('folder') or '', r.get('meta'), job, scores)
            except Exception:  # a score never takes the view down
                log.exception('reading the likeness score of %s failed', r.get('path'))
            sha = r.get('sha256')
            if sha and found[0] and (sha not in by_sha or (found[1] and not by_sha[sha][1])):
                by_sha[sha] = found
        out.append(found)
    return [by_sha.get(r.get('sha256'), (None, False)) if (r.get('run') or {}).get('how') == 'hash' else found
            for r, found in zip(records, out)]


def _samples_by_step(job_dir: str, wanted: set) -> dict:
    """step -> sample pictures in <job_dir>/samples named step<step:06d>_<i>.png (the Trainer's layout), in order of
    i; the folder itself must be a plain folder, each picture a plain file the page may show. Only the steps in wanted:
    a long run has pictures of many steps no checkpoint is left of, and each picture is opened to check it."""
    if not wanted:
        return {}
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
        if m and int(m.group(1)) in wanted:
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


def _preview_next_to(lib, side: str, path: str, listed: dict) -> str:
    """listed: folder -> its names, filled here, so one view lists each model folder once."""
    try:
        local = lib._local_path(side, path)
        if not local:
            return ''
        folder = os.path.dirname(local)
        if folder not in listed:
            listed[folder] = previews.folder_names(folder)
        for p in previews.local_candidates(local, listed[folder]):
            if previews.servable(p):
                return p
    except Exception:
        log.exception('looking for the preview of %s failed', path)
    return ''


def _dir_key(folder: str) -> str:
    return ntpath.normcase(ntpath.normpath(folder)) if '\\' in folder or ':' in folder else posixpath.normpath(folder)


def _folder_runs(lib) -> dict:
    """job folder -> how many run records name it (the records _run_dir has read), keyed by the folder as _run_dir
    gives it (translated for this process: a WSL job folder is a \\\\wsl.localhost path on Windows), so runs_view
    looks up the same key."""
    out: dict = {}
    try:
        cache = (getattr(lib, '_runs_cache', None) or (0, {}))[1] or {}
        local = getattr(lib, '_local_dir', None)
        for r in cache.values():
            jd = r.get('job_dir') or ''
            jd = (local(jd) if local is not None else jd) if jd else ''
            if jd:
                out[_dir_key(jd)] = out.get(_dir_key(jd), 0) + 1
    except Exception:
        log.exception('counting the runs of each job folder failed')
    return out


def runs_view(lib) -> list:
    """The RulZ Trainer runs with at least two linked files, newest first: {'run_id', 'job', 'started',
    'trigger_word', 'arch', 'files': [{'key', 'name', 'path', 'side', 'size', 'mtime', 'epoch', 'step', 'how',
    'preview' (a picture next to the file, or ''), 'samples' (the run's sample pictures of that step, only for the
    Trainer's own <job>_<step:06d> names), 'found' ('in the run folder' for how 'folder', 'same file elsewhere' for
    how 'hash': a copy outside the run folder with the same SHA-256), 'shared_folder' (the job folder holds several
    runs: the file was given to this run by its modified time)}]}. A file with a likeness score also has 'likeness'
    (see likeness_for) and 'likeness_top' (it has the highest combined score of the run's files that may have it;
    every file with that value does). Read only."""
    records, _ = lib._assemble()
    by_run: dict = {}
    for r in records:
        run = r.get('run')
        if isinstance(run, dict) and run.get('run_id'):
            by_run.setdefault(run['run_id'], {'run': run, 'files': []})['files'].append(r)
    out = []
    listed: dict = {}
    folder_runs = None  # counted once, after the first _run_dir has (re)read the records
    for rid, g in by_run.items():
        if len({f['key'] for f in g['files']}) < 2:
            continue
        run = g['run']
        try:
            jd = lib._run_dir(run)
        except Exception:
            log.exception('finding the job folder of run %s failed', rid)
            jd = ''
        numbers = [file_number(r['name'], r.get('folder') or '', run.get('job') or '') for r in g['files']]
        samples = _samples_by_step(jd, {n['step'] for n in numbers if n['trainer']}) if jd else {}
        if folder_runs is None and jd:
            folder_runs = _folder_runs(lib)
        shared = bool(jd) and (folder_runs or {}).get(_dir_key(jd), 0) > 1  # runs.link gave files out by mtime
        try:
            scores = lib._run_record(rid).get('scores')
        except Exception:
            log.exception('reading the likeness scores of run %s failed', rid)
            scores = None
        likeness = _likeness_of_files(g['files'], run.get('job') or '', scores)
        top = max((s['combined'] for s, ranked in likeness if ranked), default=None)
        files = []
        for r, num, (score, ranked) in zip(g['files'], numbers, likeness):
            files.append({'key': r['key'], 'name': r['name'], 'path': r['path'], 'side': r['side'],
                          'size': r['size'], 'mtime': r['mtime'], 'epoch': num['epoch'], 'step': num['step'],
                          'how': (r.get('run') or {}).get('how') or '',
                          'found': FOUND.get((r.get('run') or {}).get('how') or '', ''),
                          'shared_folder': shared and (r.get('run') or {}).get('how') == 'folder',
                          'preview': _preview_next_to(lib, r['side'], r['path'], listed),
                          'samples': list(samples.get(num['step'], [])) if num['trainer'] else []})
            if score:
                files[-1].update(likeness=score, likeness_top=ranked and score['combined'] == top)
        big = float('inf')
        files.sort(key=lambda f: (f['step'] if f['step'] is not None else (f['epoch'] if f['epoch'] is not None
                                                                           else big), float(f['mtime'] or 0), f['key']))
        out.append({'run_id': rid, 'job': run.get('job') or '', 'started': run.get('started') or 0.0,
                    'trigger_word': run.get('trigger_word') or '', 'arch': run.get('arch') or '', 'files': files})
    out.sort(key=lambda x: (-float(x['started'] or 0), x['run_id']))
    return out
