"""Every primitive that changes a model file (standard library only, Python 3.8+).

Imported by fileops.py (Windows side, in the app's process) and by wsl_agent.py (inside WSL), so both sides run the
same code. It branches on os.name, never on which side the app thinks it is.

Rules kept here:
- One no-overwrite rename (rename_noreplace). Never shutil.move, never a plain os.rename/os.replace of a model file on
  Linux, never rmtree.
- A copy to another filesystem is verified against an independent hash before its final rename (copy_verify); on any
  failure only the partial file it created is deleted, never the source.
- The holding folder: a journal written before the first file moves; Empty unlinks only the files its journal lists,
  never following a link, and removes the entry folder with os.rmdir.

run_op(request) is the one entry point both sides use; it raises OpError(code, message).
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import time

IS_WINDOWS = os.name == 'nt'

# The same list as headers.FORMATS (a test checks): a renamed file must keep one, so it stays in the index.
MODEL_EXTS = ('.safetensors', '.sft', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.onnx')
SIDE_SUFFIXES = ('.preview.png', '.preview.jpg', '.preview.jpeg', '.preview.webp', '.png', '.jpg', '.jpeg', '.webp',
                 '.json', '.yaml', '.yml', '.txt', '.md', '.civitai.info', '.info', '.metadata.json', '.sha256')
HOLDING_NAME = '.rulz-model-trash'
ENTRY_ID = re.compile(r'^\d{8}T\d{6}Z-[0-9a-f]{8}$')
OP_ID = re.compile(r'^[0-9a-f]{12}$')
PARTIAL = re.compile(r'\.rulz-partial-[0-9a-f]{12}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
CHUNK = 8 * 1024 * 1024
FREE_MARGIN = 1 << 30  # a copy needs its size plus this much free space on the destination
MTIME_TOLERANCE = 0.002  # index mtime vs disk (same as index.MTIME_TOLERANCE)
MAX_NAME_BYTES = 255
JOURNAL_MAX = 4 * 1024 * 1024
RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {'COM%d' % i for i in range(1, 10)} | {'LPT%d' % i for i in range(1, 10)}
BAD_CHARS = set('<>:"|?*/\\\0')

MISMATCH = 'the copy does not match (possible disk or memory damage); the original is kept'
NO_SAFE_RENAME = 'this drive cannot rename without the risk of overwriting'


class OpError(Exception):
    """A refused or failed operation. code: exists, changed, outside, nospace, mismatch, cancelled, unsupported,
    invalid, cross, os."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ------------------------------------------------------------------ names

def model_ext(name: str) -> str:
    """The model extension of a file name as written ('' when it is not a model file)."""
    low = name.lower()
    for ext in MODEL_EXTS:
        if low.endswith(ext) and len(name) > len(ext):
            return name[-len(ext):]
    return ''


def check_segment(name) -> str:
    """A plain file or folder name, valid on Windows and Linux alike. Raises OpError('invalid')."""
    if not isinstance(name, str) or not name:
        raise OpError('invalid', 'Give a name.')
    if name in ('.', '..'):
        raise OpError('invalid', 'That name is not allowed.')
    bad = sorted({c for c in name if c in BAD_CHARS or ord(c) < 32 or ord(c) == 127})
    if bad:
        shown = ' '.join(repr(c)[1:-1] for c in bad)
        raise OpError('invalid', 'A name cannot contain %s.' % shown)
    if name != name.strip(' '):
        raise OpError('invalid', 'A name cannot start or end with a space.')
    if name.endswith('.'):
        raise OpError('invalid', 'A name cannot end with a dot.')
    if len(name.encode('utf-8', errors='surrogateescape')) > MAX_NAME_BYTES:
        raise OpError('invalid', 'That name is too long.')
    if name.split('.')[0].rstrip(' ').upper() in RESERVED:
        raise OpError('invalid', '%s is a reserved name on Windows.' % name.split('.')[0])
    return name


def check_name(name, keep_ext: str) -> str:
    """A new model file name: a plain name that ends with the same model extension (any case) as before."""
    check_segment(name)
    if keep_ext and not (name.lower().endswith(keep_ext.lower()) and len(name) > len(keep_ext)):
        raise OpError('invalid', 'The name must end with %s, so the file stays a model file.' % keep_ext.lower())
    return name


def check_folder(rel) -> list:
    """A folder relative to a root ('' = the root itself): segments checked like names, no '..', not absolute, no
    drive. Returns the segments."""
    if rel is None:
        rel = ''
    if not isinstance(rel, str):
        raise OpError('invalid', 'Give a folder.')
    if rel.startswith(('/', '\\')) or re.match(r'^[A-Za-z]:', rel):
        raise OpError('invalid', 'Give the folder relative to the chosen source, not as a full path.')
    parts = [p for p in re.split(r'[\\/]', rel) if p != '']
    for p in parts:
        if p == '..':
            raise OpError('invalid', 'The folder cannot contain "..".')
        check_segment(p)
    return parts


def _plain(name) -> str:
    """A name read from a journal: no separators, not '.' or '..'."""
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in '/\\\0'):
        raise OpError('invalid', 'the holding entry lists a bad file name')
    return name


# ------------------------------------------------------------------ paths

def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


def is_inside(child: str, parent: str) -> bool:
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


def real_of(path: str) -> str:
    """The real path of the folder that holds path, joined with path's own name: a link is checked where the link
    itself is, not where it points."""
    folder, name = os.path.split(os.path.abspath(path))
    return os.path.join(os.path.realpath(folder), name)


def require_inside(path: str, roots, what: str = 'That file') -> str:
    """The root (as given) whose real path holds path; OpError('outside') when none does."""
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        raise OpError('invalid', 'a full path is needed')
    real = real_of(path)
    for r in roots or []:
        if isinstance(r, str) and r and is_inside(real, os.path.realpath(r)):
            return r
    raise OpError('outside', '%s is not inside a folder the app may change.' % what)


def nearest_existing(path: str) -> str:
    p = os.path.abspath(path)
    while not os.path.lexists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def same_fs(a: str, b: str) -> bool:
    """a's own filesystem (lstat: a link counts where it is) is the one of folder b (or its nearest existing
    parent)."""
    return os.lstat(a).st_dev == os.stat(nearest_existing(b)).st_dev


def free_bytes(path: str) -> int:
    return int(shutil.disk_usage(nearest_existing(path)).free)


def _stat_dict(path: str) -> dict:
    try:
        lst = os.lstat(path)
    except OSError:
        return {'exists': False}
    out = {'exists': True, 'is_link': stat.S_ISLNK(lst.st_mode), 'st_dev': lst.st_dev,
           'is_file': stat.S_ISREG(lst.st_mode)}
    try:
        st = os.stat(path)
        out.update(size=st.st_size, mtime=st.st_mtime, mtime_ns=st.st_mtime_ns, is_file=stat.S_ISREG(st.st_mode))
    except OSError:
        out.update(size=0, mtime=0.0, mtime_ns=0, broken=True)
    return out


def check_expect(path: str, size, mtime) -> os.stat_result:
    """The file is still the one the index knows (size and mtime within the index tolerance)."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise OpError('changed', 'The file is not there any more: rescan first.')
    if not stat.S_ISREG(st.st_mode):
        raise OpError('invalid', 'That is not a regular file.')
    if size is None or mtime is None:
        raise OpError('invalid', 'the expected size and time are missing')
    if int(size) != st.st_size or abs(float(mtime) - st.st_mtime) >= MTIME_TOLERANCE:
        raise OpError('changed', 'The file changed on disk since the last scan: rescan first.')
    return st


# ------------------------------------------------------------------ side files

def side_files(path: str):
    """(side files, shared): the regular files next to the model named <stem> + one of SIDE_SUFFIXES, as
    [(path, suffix as written)]. When another model file in the folder has the same stem the side files are shared:
    then none are returned and shared names that model file."""
    folder, name = os.path.split(path)
    ext = model_ext(name)
    if not ext:
        return [], ''
    stem = name[:-len(ext)]
    low_stem = stem.lower()
    suffixes = {s.lower() for s in SIDE_SUFFIXES}
    found, shared = [], ''
    try:
        with os.scandir(folder) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError:
        return [], ''
    for e in entries:
        if e.name == name or not e.name.lower().startswith(low_stem):
            continue
        rest = e.name[len(stem):]
        other_ext = model_ext(e.name)
        if other_ext and e.name[:-len(other_ext)].lower() == low_stem and e.name.lower() != name.lower():
            shared = e.name
            continue
        if rest.lower() not in suffixes or PARTIAL.search(e.name) or other_ext:
            continue
        try:
            if e.is_symlink() or not e.is_file(follow_symlinks=False):
                continue
        except OSError:
            continue
        found.append((e.path, rest))
    if shared:
        return [], shared
    return found, ''


# ------------------------------------------------------------------ the no-overwrite rename

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_UNSUPPORTED = {errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, getattr(errno, 'ENOTSUP', errno.EOPNOTSUPP)}
_LINK_UNSUPPORTED = {errno.EPERM, errno.EOPNOTSUPP, getattr(errno, 'ENOTSUP', errno.EOPNOTSUPP), errno.ENOSYS,
                     errno.EINVAL, errno.EMLINK}
_renameat2 = None  # None = not looked up yet, False = missing


class _Unsupported(Exception):
    pass


def _load_renameat2():
    global _renameat2
    if _renameat2 is None:
        try:
            fn = ctypes.CDLL(None, use_errno=True).renameat2
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            _renameat2 = fn
        except (OSError, AttributeError, TypeError):
            _renameat2 = False
    return _renameat2


def _renameat2_noreplace(src: str, dst: str) -> None:
    """renameat2(RENAME_NOREPLACE). Raises _Unsupported when the call or the filesystem cannot do it,
    FileExistsError when dst exists."""
    fn = _load_renameat2()
    if not fn:
        raise _Unsupported()
    ctypes.set_errno(0)
    if fn(_AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dst), _RENAME_NOREPLACE) == 0:
        return
    e = ctypes.get_errno()
    if e == errno.EEXIST:
        raise FileExistsError(e, os.strerror(e), dst)
    if e in _UNSUPPORTED:
        raise _Unsupported()
    raise OSError(e, os.strerror(e), src)


def rename_noreplace(src: str, dst: str) -> None:
    """Rename src to dst on one filesystem, never replacing an existing dst (FileExistsError). A link is renamed as
    a link. OpError('unsupported') when the filesystem offers no safe way."""
    if IS_WINDOWS:
        # os.rename refuses an existing target on Windows; a case-only rename of the same file is allowed.
        os.rename(src, dst)
        return
    try:
        _renameat2_noreplace(src, dst)
        return
    except _Unsupported:
        pass
    # renameat2 is not supported here (old kernel, or WSL's drvfs): a hard link refuses an existing name too.
    try:
        os.link(src, dst, follow_symlinks=False)
    except FileExistsError:
        raise
    except OSError as e:
        if e.errno in _LINK_UNSUPPORTED:
            raise OpError('unsupported', NO_SAFE_RENAME)
        raise
    try:
        os.unlink(src)
    except OSError:
        try:  # take the new name away again (it is the same file), so the file keeps exactly one name
            if os.path.samestat(os.lstat(dst), os.lstat(src)):
                os.unlink(dst)
        except OSError:
            pass
        raise


def _rename_err(e: BaseException, dst: str) -> OpError:
    if isinstance(e, OpError):
        return e
    if isinstance(e, FileExistsError):
        return OpError('exists', 'Something already has that name: %s' % os.path.basename(dst))
    if isinstance(e, OSError) and e.errno == errno.EXDEV:
        return OpError('cross', 'The folder is on another drive.')
    return OpError('os', str(e))


def _targets_free(pairs) -> None:
    """Refuse when any target exists (the whole action, before anything changes). A case-only rename of the same
    file on a case-insensitive filesystem is not a clash."""
    clash = []
    seen = set()
    for src, dst in pairs:
        key = _norm(dst)
        if key in seen:
            clash.append(os.path.basename(dst))
            continue
        seen.add(key)
        if os.path.lexists(dst):
            try:
                same = _norm(src) == _norm(dst) and os.path.samestat(os.lstat(src), os.lstat(dst))
            except OSError:
                same = False
            if not same:
                clash.append(os.path.basename(dst))
    if clash:
        raise OpError('exists', 'Already there: %s. Nothing was changed.' % ', '.join(clash))


def _move_all(pairs) -> list:
    """rename_noreplace each (src, dst); on a failure put the ones already moved back and raise."""
    done = []
    try:
        for src, dst in pairs:
            try:
                rename_noreplace(src, dst)
            except Exception as e:
                raise _rename_err(e, dst)
            done.append((src, dst))
    except BaseException as e:
        stuck = []
        for src, dst in reversed(done):
            try:
                rename_noreplace(dst, src)
            except Exception:
                stuck.append(dst)
        if stuck and isinstance(e, OpError):
            e.message += ' Could not put back: %s' % ', '.join(stuck)
            e.args = (e.message,)
        raise
    return done


def makedirs_inside(folder: str, roots) -> list:
    """Create folder (and missing parents) when it lies inside one of roots; after each new folder its real path
    must still be inside that root. Returns the folders created (deepest last)."""
    root = require_inside(folder, roots, 'That folder')
    real_root = os.path.realpath(root)
    missing = []
    p = os.path.abspath(folder)
    while not os.path.lexists(p):
        missing.append(p)
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    created = []
    try:
        for m in reversed(missing):
            os.mkdir(m)
            created.append(m)
            if not is_inside(os.path.realpath(m), real_root):
                raise OpError('outside', 'That folder leads outside the chosen source.')
        if not os.path.isdir(folder) or not is_inside(os.path.realpath(folder), real_root):
            raise OpError('outside', 'That folder leads outside the chosen source.')
    except BaseException:
        remove_dirs(created)
        raise
    return created


def remove_dirs(created) -> None:
    for d in reversed(created or []):
        try:
            os.rmdir(d)
        except OSError:
            pass


# ------------------------------------------------------------------ hashing and verified copies

def _readinto(f, buf, phase: str) -> int:
    """One read (tests replace this to simulate damaged reads)."""
    return f.readinto(buf)


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise OpError('cancelled', 'Cancelled.')


def sha256_file(path: str, cancel=None, progress=None, phase: str = 'hash') -> tuple:
    """(sha256, os.stat before reading). OpError('changed') when the file changed while it was read."""
    st = os.stat(path)
    h = hashlib.sha256()
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    with open(path, 'rb', buffering=0) as f:
        while True:
            _check_cancel(cancel)
            n = _readinto(f, buf, phase)
            if not n:
                break
            h.update(view[:n])
            if progress:
                progress(n, phase)
    st2 = os.stat(path)
    if st2.st_size != st.st_size or st2.st_mtime_ns != st.st_mtime_ns:
        raise OpError('changed', 'The file changed while it was read.')
    return h.hexdigest(), st


def partial_path(dst_dir: str, final_name: str, op_id: str) -> str:
    if not isinstance(op_id, str) or not OP_ID.match(op_id):
        raise OpError('invalid', 'bad operation id')
    return os.path.join(dst_dir, final_name + '.rulz-partial-' + op_id)


def remove_partial(path: str) -> bool:
    """Delete one partial copy: the name must end with .rulz-partial-<12 hex> and it must be a regular file (not a
    link, not a folder). True when it was removed or was not there."""
    if not isinstance(path, str) or not PARTIAL.search(os.path.basename(path)):
        raise OpError('invalid', 'not a partial copy')
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    if not stat.S_ISREG(st.st_mode):
        raise OpError('invalid', 'the partial copy is not a regular file: left alone')
    os.unlink(path)
    return True


def _drop_cache(fd: int) -> None:
    """Ask the kernel to forget the cached pages, so the re-read comes from the disk (Linux; best effort)."""
    fadvise = getattr(os, 'posix_fadvise', None)
    if fadvise is not None:
        try:
            fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def copy_verify(src: str, dst_dir: str, final_name: str, partial: str, expected_sha256: str, expect_size,
                expect_mtime, cancel=None, progress=None, commit: bool = True) -> dict:
    """Copy src to dst_dir/final_name through partial, verified:

    the bytes read are hashed, the partial is fsynced and read back and hashed again, and both hashes must equal the
    independent expected_sha256; the source must be unchanged. Then the partial gets the source's mtime and (commit)
    is renamed to final_name without overwriting. On any failure only the partial is deleted (if this call created
    it); the source is never touched. Progress counts both passes (2 x size)."""
    if not isinstance(expected_sha256, str) or not HEX64.match(expected_sha256):
        raise OpError('invalid', 'a copy needs an independent expected SHA-256')
    final = os.path.join(dst_dir, final_name)
    if os.path.dirname(os.path.abspath(partial)) != os.path.abspath(dst_dir) or \
            not PARTIAL.search(partial) or os.path.basename(partial)[:-len('.rulz-partial-') - 12] != final_name:
        raise OpError('invalid', 'bad partial path')
    if os.path.lexists(final):
        raise OpError('exists', 'Already there: %s. Nothing was changed.' % final_name)
    st0 = check_expect(src, expect_size, expect_mtime)
    if free_bytes(dst_dir) < st0.st_size + FREE_MARGIN:
        raise OpError('nospace', 'Not enough free space on the destination (the file plus 1 GiB is needed).')
    created = False
    try:
        h1 = hashlib.sha256()
        buf = bytearray(CHUNK)
        view = memoryview(buf)
        with open(partial, 'xb', buffering=0) as out:  # never an existing file
            created = True
            with open(src, 'rb', buffering=0) as f:
                while True:
                    _check_cancel(cancel)
                    n = _readinto(f, buf, 'copy')
                    if not n:
                        break
                    h1.update(view[:n])
                    w = 0
                    while w < n:
                        w += out.write(view[w:n])
                    if progress:
                        progress(n, 'copy')
            out.flush()
            os.fsync(out.fileno())
            _drop_cache(out.fileno())
        h2 = hashlib.sha256()
        with open(partial, 'rb', buffering=0) as f:
            _drop_cache(f.fileno())
            got = 0
            while True:
                _check_cancel(cancel)
                n = _readinto(f, buf, 'verify')
                if not n:
                    break
                h2.update(view[:n])
                got += n
                if progress:
                    progress(n, 'verify')
        st1 = os.stat(src)
        if st1.st_size != st0.st_size or st1.st_mtime_ns != st0.st_mtime_ns:
            raise OpError('changed', 'The file changed while it was copied; the original is kept.')
        if got != st0.st_size or h1.hexdigest() != expected_sha256 or h2.hexdigest() != expected_sha256:
            raise OpError('mismatch', MISMATCH)
        os.utime(partial, ns=(st0.st_atime_ns, st0.st_mtime_ns))
        if commit:
            try:
                rename_noreplace(partial, final)
            except Exception as e:
                raise _rename_err(e, final)
    except BaseException:
        if created:
            try:
                remove_partial(partial)
            except (OSError, OpError):
                pass
        raise
    return {'sha256': expected_sha256, 'size': st0.st_size, 'partial': partial, 'final': final}


# ------------------------------------------------------------------ the holding folder

def default_holding(path: str) -> str:
    """The holding folder for a file: <drive>:\\.rulz-model-trash on Windows; on Linux /mnt/<x>/.rulz-model-trash
    for /mnt/<x>/..., else ~/.rulz-model-trash when the file is on the home folder's filesystem."""
    p = os.path.abspath(path)
    if IS_WINDOWS:
        drive = os.path.splitdrive(p)[0]
        if not drive or drive.startswith(('\\\\', '//')) or len(drive) != 2:
            raise OpError('unsupported', 'No holding folder for network paths.')
        try:
            if ctypes.windll.kernel32.GetDriveTypeW(drive + '\\') == 4:  # DRIVE_REMOTE
                raise OpError('unsupported', 'No holding folder for network paths.')
        except (AttributeError, OSError):
            pass
        return drive + '\\' + HOLDING_NAME
    m = re.match(r'^/mnt/([A-Za-z])(/|$)', p)
    if m:
        return '/mnt/%s/%s' % (m.group(1), HOLDING_NAME)
    home = os.path.expanduser('~')
    try:
        if os.lstat(os.path.dirname(p)).st_dev == os.stat(home).st_dev:
            return os.path.join(home, HOLDING_NAME)
    except OSError:
        pass
    raise OpError('unsupported', 'No holding folder on this drive.')


def _holding_ok(holding: str, path: str, all_roots, create: bool) -> str:
    """Check (and with create, make) the holding folder for path: same filesystem, not inside any root, a real
    folder (not a link)."""
    holding = os.path.abspath(holding)
    for r in all_roots or []:
        if isinstance(r, str) and r and is_inside(real_of(holding), os.path.realpath(r)):
            raise OpError('invalid', 'The holding folder would be inside a scanned folder.')
    if create and not os.path.lexists(holding):
        os.makedirs(holding, exist_ok=True)
    if os.path.lexists(holding):
        lst = os.lstat(holding)
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
            raise OpError('invalid', 'The holding folder is not a plain folder.')
        dev = lst.st_dev
    else:
        dev = os.stat(nearest_existing(holding)).st_dev
    if dev != os.lstat(path).st_dev:
        raise OpError('unsupported', 'The holding folder is on another drive than the file.')
    return holding


def new_entry_id() -> str:
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + os.urandom(4).hex()


def _write_journal(holding: str, eid: str, data: dict, create: bool) -> None:
    """Whole file or nothing: a temporary file, fsynced, then renamed into place. A new journal never replaces
    anything; an update replaces the entry's own journal (not a model file)."""
    final = os.path.join(holding, eid + '.json')
    tmp = os.path.join(holding, '.%s.json.tmp-%s' % (eid, os.urandom(4).hex()))
    try:
        with open(tmp, 'xb') as f:
            f.write(json.dumps(data, indent=1).encode('utf-8'))
            f.flush()
            os.fsync(f.fileno())
        if create:
            rename_noreplace(tmp, final)
        else:
            os.replace(tmp, final)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def load_journal(holding: str, eid, side: str) -> dict:
    if not isinstance(eid, str) or not ENTRY_ID.match(eid):
        raise OpError('invalid', 'That is not a holding entry.')
    path = os.path.join(holding, eid + '.json')
    try:
        lst = os.lstat(path)
        if not stat.S_ISREG(lst.st_mode) or lst.st_size > JOURNAL_MAX:
            raise OpError('invalid', 'The holding entry journal is not a plain file.')
        with open(path, 'rb') as f:
            data = json.loads(f.read().decode('utf-8'))
    except FileNotFoundError:
        raise OpError('invalid', 'That holding entry is not there any more.')
    except (OSError, ValueError) as e:
        if isinstance(e, OpError):
            raise
        raise OpError('invalid', 'The holding entry journal cannot be read: %s' % e)
    if not isinstance(data, dict) or data.get('version') != 1 or data.get('id') != eid:
        raise OpError('invalid', 'The holding entry journal is not valid.')
    if data.get('side') != side:
        raise OpError('invalid', 'That holding entry belongs to the other side.')
    files = data.get('files')
    if not isinstance(files, list) or not files or not all(isinstance(f, dict) for f in files):
        raise OpError('invalid', 'The holding entry journal lists no files.')
    for f in files:
        _plain(f.get('name'))
        if not isinstance(f.get('orig_path'), str):
            raise OpError('invalid', 'The holding entry journal is not valid.')
    return data


def _entry_dir(holding: str, eid: str) -> str:
    """<holding>/<eid>, whose real path must be directly inside the real holding folder, as a plain folder."""
    entry = os.path.join(holding, eid)
    real_h = os.path.realpath(holding)
    real_e = os.path.realpath(entry)
    if _norm(os.path.dirname(real_e)) != _norm(real_h) or os.path.basename(real_e) != eid:
        raise OpError('outside', 'The holding entry folder is not inside the holding folder.')
    try:
        lst = os.lstat(entry)
    except FileNotFoundError:
        return entry
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise OpError('invalid', 'The holding entry is not a plain folder.')
    return entry


def hold(path: str, holding, side: str, root_id: str, reason: str, sha256, roots, all_roots, expect_size,
         expect_mtime, dry: bool = False) -> dict:
    """Move a model file and its side files into a new holding entry (journal first, state moving -> held)."""
    require_inside(path, roots)
    if not os.path.lexists(path):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    is_link = os.path.islink(path)
    check_expect(path, expect_size, expect_mtime)
    if reason not in ('delete', 'move-source'):
        raise OpError('invalid', 'bad reason')
    holding = holding or default_holding(path)
    holding = _holding_ok(holding, path, all_roots, create=not dry)
    sides, shared = side_files(path)
    files = []
    for p, is_model in [(path, True)] + [(s, False) for s, _ in sides]:
        st = os.stat(p)  # a link row: the size and time of the file it points to, as the scan reads them
        files.append({'orig_path': p, 'name': os.path.basename(p), 'size': st.st_size, 'mtime': st.st_mtime,
                      'sha256': (sha256 if is_model and isinstance(sha256, str) and HEX64.match(sha256) else None),
                      'is_link': bool(is_model and is_link), 'model': is_model})
    plan = {'holding': holding, 'files': files, 'shared': shared}
    if dry:
        return plan
    while True:
        eid = new_entry_id()
        entry = os.path.join(holding, eid)
        try:
            os.mkdir(entry)
            break
        except FileExistsError:
            time.sleep(0.01)
    journal = {'version': 1, 'id': eid, 'side': side, 'state': 'moving', 'reason': reason, 'held_at': time.time(),
               'root_id': root_id or '', 'files': files}
    try:
        _write_journal(holding, eid, journal, create=True)
    except BaseException:
        remove_dirs([entry])
        raise
    pairs = [(f['orig_path'], os.path.join(entry, f['name'])) for f in files]
    try:
        _move_all(pairs)
    except BaseException:
        # everything was put back: drop the empty entry (journal last, so a crash in between leaves it listed)
        try:
            if not os.listdir(entry):
                os.rmdir(entry)
                os.unlink(os.path.join(holding, eid + '.json'))
        except OSError:
            pass
        raise
    journal['state'] = 'held'
    try:
        _write_journal(holding, eid, journal, create=False)
    except OSError as e:  # the files are in; the entry shows as stuck in 'moving', which is safe
        plan['warning'] = 'the holding journal could not be updated: %s' % e
    plan.update(id=eid, entry=entry, held_at=journal['held_at'])
    return plan


def _candidate_holdings(roots) -> list:
    out = []
    if IS_WINDOWS:
        for r in roots or []:
            drive = os.path.splitdrive(os.path.abspath(r))[0]
            if len(drive) == 2:
                out.append(drive + '\\' + HOLDING_NAME)
    else:
        out.append(os.path.join(os.path.expanduser('~'), HOLDING_NAME))
        for r in roots or []:
            m = re.match(r'^/mnt/([A-Za-z])(/|$)', os.path.abspath(r))
            if m:
                out.append('/mnt/%s/%s' % (m.group(1), HOLDING_NAME))
    seen, uniq = set(), []
    for h in out:
        if _norm(h) not in seen:
            seen.add(_norm(h))
            uniq.append(h)
    return uniq


def held_list(holdings, side: str) -> list:
    """Every valid entry of this side in the given holding folders, with each file present or missing and a problem
    text for entries stuck in 'moving' or with files missing. Nothing is cleaned up."""
    out = []
    for holding in holdings or []:
        try:
            names = sorted(os.listdir(holding))
        except OSError:
            continue
        for n in names:
            if not n.endswith('.json') or not ENTRY_ID.match(n[:-5]):
                continue
            eid = n[:-5]
            try:
                j = load_journal(holding, eid, side)
                entry = _entry_dir(holding, eid)
            except OpError:
                continue
            files, missing = [], []
            for f in j['files']:
                present = os.path.lexists(os.path.join(entry, f['name']))
                if not present:
                    missing.append(f['name'])
                files.append({'name': f['name'], 'orig_path': f['orig_path'], 'size': f.get('size') or 0,
                              'mtime': f.get('mtime'), 'sha256': f.get('sha256'), 'is_link': bool(f.get('is_link')),
                              'model': bool(f.get('model')), 'present': present})
            problem = ''
            if j.get('state') != 'held':
                problem = ('The move into the holding folder did not finish: some files may still be in their '
                           'old place.')
            elif missing:
                problem = 'Files missing from the holding folder: %s' % ', '.join(missing)
            held_at = j.get('held_at')
            out.append({'holding': holding, 'id': eid, 'side': side, 'state': j.get('state'),
                        'reason': j.get('reason') or '', 'root_id': j.get('root_id') or '',
                        'held_at': held_at if isinstance(held_at, (int, float)) and not isinstance(held_at, bool)
                        else None, 'files': files, 'problem': problem})
    return out


def restore(holding: str, side: str, eid, new_name, roots, dry: bool = False) -> dict:
    """Put an entry's files back (or the model under a new checked name, side files following it). Refused as a
    whole when any target exists. A missing parent folder is recreated only inside one of roots."""
    j = load_journal(holding, eid, side)
    entry = _entry_dir(holding, eid)
    models = [f for f in j['files'] if f.get('model')]
    model = models[0] if models else j['files'][0]
    ext = model_ext(model['name'])
    old_stem = model['name'][:-len(ext)] if ext else model['name']
    new_stem = None
    if new_name:
        check_name(new_name, ext)
        new_stem = new_name[:-len(ext)] if ext else new_name
    pairs, skipped = [], []
    for f in j['files']:
        src = os.path.join(entry, f['name'])
        if not os.path.lexists(src):
            skipped.append(f['name'])
            continue
        folder = os.path.dirname(f['orig_path'])
        if new_stem is None:
            dst = f['orig_path']
        elif f is model:
            dst = os.path.join(folder, new_name)
        else:
            suffix = f['name'][len(old_stem):] if f['name'].lower().startswith(old_stem.lower()) else ''
            dst = os.path.join(folder, new_stem + suffix) if suffix else f['orig_path']
        if not os.path.isabs(dst):
            raise OpError('invalid', 'The holding entry journal is not valid.')
        pairs.append((src, dst))
    if not pairs:
        raise OpError('invalid', 'None of the files of that entry are in the holding folder.')
    _targets_free(pairs)
    parents = sorted({os.path.dirname(d) for _, d in pairs})
    need = [p for p in parents if not os.path.isdir(p)]
    for p in need:
        require_inside(p, roots, 'The original folder is gone and')
    sizes = {os.path.join(entry, f['name']): f.get('size') or 0 for f in j['files']}
    plan = {'files': [{'path': d, 'from': s, 'size': sizes.get(s, 0)} for s, d in pairs], 'skipped': skipped,
            'root_id': j.get('root_id') or '', 'recreate': need}
    if dry:
        return plan
    created = []
    try:
        for p in need:
            created += makedirs_inside(p, roots)
        _move_all(pairs)
    except BaseException:
        remove_dirs(created)
        raise
    try:
        os.rmdir(entry)
    except OSError as e:
        plan['warning'] = 'The entry folder holds other files and was left: %s' % e
        return plan
    try:
        os.unlink(os.path.join(holding, eid + '.json'))
    except OSError as e:
        plan['warning'] = 'The entry journal could not be removed: %s' % e
    return plan


def empty(holding: str, side: str, eid) -> dict:
    """The only permanent delete: unlink the files the journal lists (never following a link), then rmdir the entry
    folder and unlink the journal. The whole entry is checked before the first unlink."""
    if not isinstance(eid, str) or not ENTRY_ID.match(eid):
        raise OpError('invalid', 'That is not a holding entry.')
    j = load_journal(holding, eid, side)
    entry = _entry_dir(holding, eid)
    targets = []
    for f in j['files']:
        p = os.path.join(entry, _plain(f['name']))
        try:
            lst = os.lstat(p)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(lst.st_mode):
            raise OpError('invalid', '%s in the holding entry is a folder: left alone.' % f['name'])
        if stat.S_ISLNK(lst.st_mode) and not f.get('is_link'):
            raise OpError('invalid', '%s in the holding entry is a link, not the file that was held: left alone.'
                          % f['name'])
        if not stat.S_ISREG(lst.st_mode) and not stat.S_ISLNK(lst.st_mode):
            raise OpError('invalid', '%s in the holding entry is not a plain file: left alone.' % f['name'])
        targets.append((p, lst.st_size if stat.S_ISREG(lst.st_mode) else 0))
    freed = 0
    for p, size in targets:
        os.unlink(p)  # unlink never follows a link
        freed += size
    out = {'id': eid, 'freed': freed, 'removed': [os.path.basename(p) for p, _ in targets]}
    if os.path.lexists(entry):
        try:
            os.rmdir(entry)
        except OSError as e:
            out['warning'] = 'The entry folder holds other files and was left alone: %s' % e
            return out  # the journal stays, so the entry stays listed
    os.unlink(os.path.join(holding, eid + '.json'))
    return out


# ------------------------------------------------------------------ the operations (one entry point)

def _roots(req, key='roots') -> list:
    r = req.get(key) or []
    if not isinstance(r, list) or not all(isinstance(x, str) for x in r):
        raise OpError('invalid', 'bad %s' % key)
    return r


def _pairs_for(path: str, dest_dir: str, new_name: str):
    """(model and side-file pairs, shared): the model goes to dest_dir/new_name, side files follow its stem."""
    ext = model_ext(os.path.basename(path))
    if not ext:
        raise OpError('invalid', 'That is not a model file.')
    new_stem = new_name[:-len(ext)]
    sides, shared = side_files(path)
    pairs = [(path, os.path.join(dest_dir, new_name))]
    for p, suffix in sides:
        pairs.append((p, os.path.join(dest_dir, new_stem + suffix)))
    return pairs, shared


def _file_list(pairs) -> list:
    out = []
    for i, (src, dst) in enumerate(pairs):
        st = _stat_dict(src)
        out.append({'path': src, 'target': dst, 'size': st.get('size', 0), 'model': i == 0})
    return out


def op_stat(req) -> dict:
    path = req['path']
    out = _stat_dict(path)
    if out['exists']:
        sides, shared = side_files(path)
        out['side_files'] = [{'path': p, 'size': _stat_dict(p).get('size', 0)} for p, _ in sides]
        out['shared'] = shared
    for d in req.get('dev_of') or []:
        try:
            out.setdefault('dev', {})[d] = os.stat(nearest_existing(d)).st_dev
        except OSError:
            pass
    return out


def op_rename(req, dry: bool) -> dict:
    roots = _roots(req)
    path = req['path']
    require_inside(path, roots)
    if not os.path.lexists(path):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    check_expect(path, req.get('expect_size'), req.get('expect_mtime'))
    folder, old = os.path.split(path)
    ext = model_ext(old)
    new = check_name(req.get('new_name'), ext)
    if new == old:
        raise OpError('invalid', 'That is the name it has now.')
    pairs, shared = _pairs_for(path, folder, new)
    _targets_free(pairs)
    plan = {'files': _file_list(pairs), 'target': pairs[0][1], 'shared': shared}
    if dry:
        return plan
    _move_all(pairs)
    st = os.stat(pairs[0][1])
    plan.update(path=pairs[0][1], size=st.st_size, mtime=st.st_mtime)
    return plan


def op_move(req, dry: bool) -> dict:
    """A move on one filesystem (OpError('cross') when the folder is on another one)."""
    roots = _roots(req)
    path, dest_dir = req['path'], req['dest_dir']
    require_inside(path, roots)
    require_inside(dest_dir, roots, 'That folder')
    if not os.path.lexists(path):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    check_expect(path, req.get('expect_size'), req.get('expect_mtime'))
    folder, name = os.path.split(path)
    if _norm(real_of(os.path.join(dest_dir, name))) == _norm(real_of(path)):
        raise OpError('invalid', 'The file is already in that folder.')
    if os.path.lexists(dest_dir) and not os.path.isdir(dest_dir):
        raise OpError('invalid', 'The target is not a folder.')
    if os.path.islink(path) and not os.path.isabs(os.readlink(path)):
        raise OpError('invalid', 'This link names its file relative to its folder and would point to the wrong place '
                                 'from another folder: move the file it points to, or rename the link instead.')
    if not same_fs(path, dest_dir):
        raise OpError('cross', 'The folder is on another drive.')
    pairs, shared = _pairs_for(path, dest_dir, name)
    _targets_free(pairs)
    plan = {'files': _file_list(pairs), 'target': pairs[0][1], 'shared': shared}
    if dry:
        return plan
    created = makedirs_inside(dest_dir, roots)
    try:
        if not same_fs(path, dest_dir):
            raise OpError('cross', 'The folder is on another drive.')
        _targets_free(pairs)
        _move_all(pairs)
    except BaseException:
        remove_dirs(created)
        raise
    st = os.stat(pairs[0][1])
    plan.update(path=pairs[0][1], size=st.st_size, mtime=st.st_mtime)
    return plan


def op_copy(req, dry: bool, progress=None, cancel=None) -> dict:
    """A verified copy of the model and its side files into dest_dir (another filesystem). Every file is copied and
    verified into its partial first; only then are the partials renamed to their final names."""
    roots = _roots(req) + _roots(req, 'dest_roots')
    src, dest_dir = req['src'], req['dest_dir']
    require_inside(src, roots)
    require_inside(dest_dir, roots, 'That folder')
    if os.path.islink(src):
        raise OpError('invalid', 'A link cannot be moved to another drive: move the file it points to.')
    if not os.path.lexists(src):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    check_expect(src, req.get('expect_size'), req.get('expect_mtime'))
    if os.path.lexists(dest_dir) and not os.path.isdir(dest_dir):
        raise OpError('invalid', 'The target is not a folder.')
    name = os.path.basename(src)
    pairs, shared = _pairs_for(src, dest_dir, name)
    _targets_free(pairs)
    files = _file_list(pairs)
    total = sum(f['size'] for f in files)
    if free_bytes(dest_dir) < total + FREE_MARGIN:
        raise OpError('nospace', 'Not enough free space on the destination (the files plus 1 GiB are needed).')
    op_id = req.get('op_id')
    partials = [partial_path(dest_dir, os.path.basename(d), op_id) for _, d in pairs]
    plan = {'files': files, 'target': pairs[0][1], 'shared': shared, 'partials': partials}
    if dry:
        return plan
    expected = req.get('sha256')
    if not isinstance(expected, str) or not HEX64.match(expected):
        raise OpError('invalid', 'a copy needs an independent expected SHA-256')
    created = makedirs_inside(dest_dir, roots)
    staged, committed = [], []
    results = []
    try:
        # side files first (small; each with its own fresh hash pass), then the model
        order = list(range(1, len(pairs))) + [0]
        for i in order:
            s, d = pairs[i]
            if i == 0:
                sha, exp_size, exp_mtime = expected, req.get('expect_size'), req.get('expect_mtime')
            else:
                sha, st = sha256_file(s, cancel, progress, 'hash')
                exp_size, exp_mtime = st.st_size, st.st_mtime
            copy_verify(s, dest_dir, os.path.basename(d), partials[i], sha, exp_size, exp_mtime, cancel, progress,
                        commit=False)
            staged.append(i)
            results.append((i, sha))
        _check_cancel(cancel)
        for i in order:
            try:
                rename_noreplace(partials[i], pairs[i][1])
            except Exception as e:
                raise _rename_err(e, pairs[i][1])
            committed.append(i)
    except BaseException:
        for i in reversed(committed):  # an already renamed copy goes back to its partial name, then away
            try:
                rename_noreplace(pairs[i][1], partials[i])
            except Exception:
                staged.remove(i)  # cannot take it back: a verified copy stays (the source is untouched)
        for i in staged:
            try:
                remove_partial(partials[i])
            except (OSError, OpError):
                pass
        remove_dirs(created)
        raise
    out = []
    shas = dict(results)
    for i, (s, d) in enumerate(pairs):
        st = os.stat(d)
        out.append({'from': s, 'path': d, 'size': st.st_size, 'mtime': st.st_mtime, 'sha256': shas.get(i),
                    'model': i == 0})
    plan.update(path=pairs[0][1], size=out[0]['size'], mtime=out[0]['mtime'], copied=out)
    return plan


def run_op(req: dict, progress=None, cancel=None) -> dict:
    """Run one file operation. req['op'] is one of stat, rename, move, copy, hold, held-list, restore, empty,
    cleanup-partial, free; req['dry_run'] plans it without changing anything. Raises OpError."""
    if not isinstance(req, dict):
        raise OpError('invalid', 'bad request')
    op = req.get('op')
    dry = bool(req.get('dry_run'))
    side = req.get('side')
    if side not in ('win', 'wsl'):
        raise OpError('invalid', 'bad side')
    try:
        if op == 'stat':
            return op_stat(req)
        if op == 'rename':
            return op_rename(req, dry)
        if op == 'move':
            return op_move(req, dry)
        if op == 'copy':
            return op_copy(req, dry, progress, cancel)
        if op == 'hold':
            return hold(req['path'], req.get('holding') or None, side, req.get('root_id') or '',
                        req.get('reason') or 'delete', req.get('sha256'), _roots(req),
                        _roots(req, 'all_roots') or _roots(req), req.get('expect_size'), req.get('expect_mtime'),
                        dry)
        if op == 'held-list':
            holdings = req.get('holdings')
            if not holdings:
                holdings = [req['holding']] if req.get('holding') else \
                    _candidate_holdings(_roots(req) + _roots(req, 'all_roots'))
            return {'entries': held_list(holdings, side)}
        if op == 'restore':
            return restore(req['holding'], side, req.get('id'), req.get('new_name') or '', _roots(req), dry)
        if op == 'empty':
            ids = req.get('ids') or []
            if not isinstance(ids, list):
                raise OpError('invalid', 'bad ids')
            results = []
            for eid in ids:
                try:
                    results.append(dict(empty(req['holding'], side, eid), ok=True))
                except (OpError, OSError) as e:
                    results.append({'id': eid, 'ok': False, 'code': getattr(e, 'code', 'os'),
                                    'error': getattr(e, 'message', None) or str(e)})
            return {'results': results}
        if op == 'cleanup-partial':
            require_inside(req['path'], _roots(req) + _roots(req, 'dest_roots'))
            return {'removed': remove_partial(req['path'])}
        if op == 'free':
            return {'free': free_bytes(req['path'])}
    except KeyError as e:
        raise OpError('invalid', 'missing %s' % e)
    raise OpError('invalid', 'unknown operation %r' % (op,))
