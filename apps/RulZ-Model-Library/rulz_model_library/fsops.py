"""Every primitive that changes a model file (standard library only, Python 3.8+).

Imported by fileops.py (Windows side, in the app's process) and by wsl_agent.py (inside WSL), so both sides run the
same code. It branches on os.name, never on which side the app thinks it is.

Rules kept here:
- One no-overwrite rename (rename_noreplace). Never shutil.move, never a plain os.rename/os.replace of a model file on
  Linux, never rmtree.
- Incoming paths are absolute and have no '..' segment; root checks use real paths, never a lexical shortcut.
- A copy to another filesystem is verified against an independent hash before its final rename (copy_verify); on any
  failure only the partial file this call created is deleted, never the source, never a file that was there before.
- The holding folder is private to the user (Windows: a protected ACL for the user, SYSTEM and Administrators;
  Linux: mode 0700) and is refused when someone else owns it. A journal is written before the first file moves;
  Empty unlinks only the files its journal lists, directly inside the entry folder, never following a link (on Linux
  relative to a directory descriptor opened with O_NOFOLLOW), and removes the entry folder with os.rmdir.

run_op(request) is the one entry point both sides use; it raises OpError(code, message).
"""
from __future__ import annotations

import bisect
import ctypes
import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import time

IS_WINDOWS = os.name == 'nt'
IS_LINUX = sys.platform.startswith('linux')  # the inode generation is read on Linux only

# The same list as headers.FORMATS (a test checks): a renamed file must keep one, so it stays in the index.
MODEL_EXTS = ('.safetensors', '.sft', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.onnx')
SIDE_SUFFIXES = ('.preview.png', '.preview.jpg', '.preview.jpeg', '.preview.webp', '.png', '.jpg', '.jpeg', '.webp',
                 '.json', '.yaml', '.yml', '.txt', '.md', '.civitai.info', '.info', '.metadata.json', '.sha256')
HOLDING_NAME = '.rulz-model-trash'
# all used with fullmatch (or search with \Z): '$' would also match before a trailing newline
ENTRY_ID = re.compile(r'\d{8}T\d{6}Z-[0-9a-f]{8}\Z')
NONCE = re.compile(r'[0-9a-f]{16,64}\Z')  # 0.9.0: a hold's own token in its journal
OP_ID = re.compile(r'[0-9a-f]{12}\Z')
PARTIAL = re.compile(r'\.rulz-partial-[0-9a-f]{12}\Z')
HEX64 = re.compile(r'[0-9a-f]{64}\Z')
CHUNK = 8 * 1024 * 1024
FREE_MARGIN = 1 << 30  # a copy needs its size plus this much free space on the destination
MTIME_TOLERANCE = 0.002  # index mtime vs disk (same as index.MTIME_TOLERANCE)
MAX_NAME_BYTES = 255
JOURNAL_MAX = 4 * 1024 * 1024
RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {'COM%d' % i for i in range(1, 10)} | {'LPT%d' % i for i in range(1, 10)}
BAD_CHARS = set('<>:"|?*/\\\0')
FILE_ATTRIBUTE_REPARSE_POINT = 0x400

MISMATCH = 'the copy does not match (possible disk or memory damage); the original is kept'
NO_SAFE_RENAME = 'this drive cannot rename without the risk of overwriting'
NOT_PRIVATE = ('The holding folder %s was not made by this app for you (someone else owns it, or others may change '
               'it). It is not used: move it away and try again.')


class OpError(Exception):
    """A refused or failed operation. code: exists, changed, outside, nospace, mismatch, cancelled, unsupported,
    invalid, cross, unsafe, os."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _match(rx, s) -> bool:
    return isinstance(s, str) and rx.match(s) is not None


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
    if rel.startswith(('/', '\\')) or re.match(r'[A-Za-z]:', rel):
        raise OpError('invalid', 'Give the folder relative to the chosen source, not as a full path.')
    parts = [p for p in re.split(r'[\\/]', rel) if p != '']
    for p in parts:
        if p == '..':
            raise OpError('invalid', 'The folder cannot contain "..".')
        check_segment(p)
    return parts


def _plain(name) -> str:
    """A file name read from a journal: one plain name. No separators, not '.' or '..', and on Windows no ':' (a
    drive-relative name like 'D:x' or an alternate data stream) and nothing splitdrive would read as a drive."""
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in '/\\\0'):
        raise OpError('invalid', 'the holding entry lists a bad file name')
    if IS_WINDOWS and (':' in name or os.path.splitdrive(name)[0]):
        raise OpError('invalid', 'the holding entry lists a bad file name')
    return name


def _child(folder: str, name: str) -> str:
    """folder/name, which must be directly inside folder (checked on the joined path, after Windows path rules)."""
    _plain(name)
    p = os.path.join(folder, name)
    if _norm(os.path.dirname(os.path.abspath(p))) != _norm(os.path.abspath(folder)) or \
            os.path.basename(os.path.abspath(p)) != name:
        raise OpError('invalid', 'the holding entry lists a bad file name')
    return p


# ------------------------------------------------------------------ paths

def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


def is_inside(child: str, parent: str) -> bool:
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


def check_path(path, what: str = 'That path') -> str:
    """An incoming path: absolute, no NUL, no '..' segment (a lexical '..' after a link would be judged in the wrong
    folder), on Windows no ':' past the drive. Returns it normalised (only '.' and doubled separators go)."""
    if not isinstance(path, str) or not path or '\0' in path or not os.path.isabs(path):
        raise OpError('invalid', '%s must be a full path.' % what)
    if any(seg == '..' for seg in re.split(r'[\\/]', path)):
        raise OpError('invalid', '%s cannot contain "..".' % what)
    if IS_WINDOWS:
        if path.startswith(('\\\\?\\', '\\\\.\\', '//?/', '//./')):
            raise OpError('invalid', '%s is not a plain path.' % what)
        drive, rest = os.path.splitdrive(path)
        if not drive or ':' in rest:  # '\\models\\x' is relative to the current drive on Windows
            raise OpError('invalid', '%s is not a plain path.' % what)
    return os.path.normpath(path)


def real_of(path: str) -> str:
    """The real path of the folder that holds path, joined with path's own name: a link is checked where the link
    itself is, not where it points."""
    p = check_path(path)
    folder, name = os.path.split(p)
    return os.path.join(os.path.realpath(folder), name)


def resolved_path(path: str) -> str:
    """A file's fully resolved path as the scan stores it for a non-link (headers.model_file_item): the real path of
    its folder (links and junctions resolved) + its name; the path itself when the folder cannot be resolved."""
    try:
        return os.path.join(os.path.realpath(os.path.dirname(path) or '.'), os.path.basename(path))
    except (OSError, ValueError):
        return path


def real_folder(folder: str) -> str:
    """The real path of a folder that may not exist yet: its nearest existing part resolved (links and junctions,
    the last part too), the missing rest appended."""
    p = check_path(folder, 'That folder')
    base = nearest_existing(p)
    real = os.path.realpath(base)
    return os.path.join(real, os.path.relpath(p, base)) if _norm(base) != _norm(p) else real


def _root_reals(roots) -> list:
    return [(r, os.path.realpath(r)) for r in roots or [] if isinstance(r, str) and r]


def require_inside(path: str, roots, what: str = 'That file') -> str:
    """The root (as given) whose real path holds path (a link judged where it is); OpError('outside') otherwise."""
    real = real_of(path)
    for r, rr in _root_reals(roots):
        if is_inside(real, rr):
            return r
    raise OpError('outside', '%s is not inside a folder the app may change.' % what)


def require_inside_dir(folder: str, roots, what: str = 'That folder') -> str:
    """Like require_inside for a folder, with the folder itself resolved too (a linked or junctioned folder is
    judged where it leads)."""
    real = real_folder(folder)
    for r, rr in _root_reals(roots):
        if is_inside(real, rr):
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


def _is_reparse(st) -> bool:
    return bool((getattr(st, 'st_file_attributes', 0) or 0) & FILE_ATTRIBUTE_REPARSE_POINT)


def _plain_dir(path: str) -> bool:
    """A real folder: not a link, not a Windows junction or other reparse point."""
    try:
        lst = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(lst.st_mode) and not stat.S_ISLNK(lst.st_mode) and not _is_reparse(lst)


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

def folder_entries(folder: str, start: str = '') -> list:
    """The entries of a folder sorted by name, for side_files. OpError('os') when it cannot be listed. start (lower
    case): only the names that begin with it in any case."""
    try:
        with os.scandir(folder) as it:
            return sorted((e for e in it if e.name.lower().startswith(start)) if start else it, key=lambda e: e.name)
    except OSError as err:
        raise OpError('os', 'The folder of this file cannot be read (%s: %s), so its side files cannot be checked. '
                            'Nothing was changed.' % (folder, err.strerror or err))


class FolderIndex:
    """One listing of a folder that answers side_files for many of its files: folder_entries(), found by the start of
    the name. Only for a list that shows the names, or for the dry runs of one plan."""

    def __init__(self, folder: str) -> None:
        self._names = sorted(((e.name.lower(), e.name, e) for e in folder_entries(folder)), key=lambda n: n[:2])

    def starting(self, start: str) -> list:
        """folder_entries(folder, start) as it was at the listing."""
        out = []
        for i in range(bisect.bisect_left(self._names, (start,)), len(self._names)):
            low, name, e = self._names[i]
            if not low.startswith(start):
                break
            out.append((name, e))
        return [e for _name, e in sorted(out, key=lambda n: n[0])]


def side_files(path: str, entries=None):
    """(side files, shared): the regular files next to the model named <stem> + one of SIDE_SUFFIXES, as
    [(path, suffix as written)]. When another model file in the folder has the same stem in any case (x.safetensors
    and X.safetensors on Linux, or x.gguf) the side files are shared: then none are returned and shared names that
    model file. OpError('os') when the folder cannot be listed: "no side files" would let a rename, move, copy or
    hold go ahead with the model alone and leave its side files behind. entries: folder_entries() of the folder or
    its FolderIndex, only for a list that shows the names or a dry run; a file action always looks at the folder again."""
    folder, name = os.path.split(path)
    ext = model_ext(name)
    if not ext:
        return [], ''
    stem = name[:-len(ext)]
    low_stem = stem.lower()
    suffixes = {s.lower() for s in SIDE_SUFFIXES}
    found, shared = [], ''
    try:
        me = os.lstat(path)
    except OSError:
        me = None
    if entries is None:
        entries = folder_entries(folder, low_stem)
    elif isinstance(entries, FolderIndex):
        entries = entries.starting(low_stem)
    for e in entries:
        if not e.name.lower().startswith(low_stem):
            continue
        try:
            # the model itself, also when the path was given in another case on Windows (os.lstat: DirEntry.stat()
            # reports inode 0 on Windows)
            if e.name == name or (e.name.lower() == name.lower() and me is not None
                                  and os.path.samestat(os.lstat(e.path), me)):
                continue  # (a hard link under another name, x.sft next to x.safetensors, is a sibling model)
        except OSError:
            continue
        rest = e.name[len(stem):]
        other_ext = model_ext(e.name)
        if other_ext and e.name[:-len(other_ext)].lower() == low_stem:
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


def _add_note(e: BaseException, note: str) -> None:
    if isinstance(e, OpError):
        e.message += ' ' + note
        e.args = (e.message,)


def _move_all(pairs, before=None) -> list:
    """rename_noreplace each (src, dst), calling before(src) right before each; on a failure put the ones already
    moved back and raise (naming any that could not be put back)."""
    done = []
    try:
        for src, dst in pairs:
            if before is not None:
                before(src)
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
        if stuck:
            _add_note(e, 'Could not put back (still at): %s' % ', '.join(stuck))
        raise
    return done


def makedirs_inside(folder: str, roots, notify=None) -> list:
    """Create folder (and missing parents) when it lies inside one of roots; after each new folder its real path
    must still be inside that root. Returns the folders created (deepest last); notify('dir-created', path) each."""
    root = require_inside_dir(folder, roots)
    real_root = os.path.realpath(root)
    missing = []
    p = check_path(folder, 'That folder')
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
            if notify:
                notify('dir-created', m)
            if not is_inside(os.path.realpath(m), real_root):
                raise OpError('outside', 'That folder leads outside the chosen source.')
        if not os.path.isdir(folder) or not is_inside(os.path.realpath(folder), real_root):
            raise OpError('outside', 'That folder leads outside the chosen source.')
    except BaseException:
        remove_dirs(created, notify)
        raise
    return created


def remove_dirs(created, notify=None) -> list:
    """os.rmdir the given folders, deepest first (only empty ones go). Returns the ones that could not be removed."""
    left = []
    for d in reversed(created or []):
        try:
            os.rmdir(d)
            if notify:
                notify('dir-removed', d)
        except FileNotFoundError:
            if notify:
                notify('dir-removed', d)
        except OSError:
            left.append(d)
    return left


# ------------------------------------------------------------------ hashing and verified copies

def _readinto(f, buf, phase: str) -> int:
    """One read (tests replace this to simulate damaged reads)."""
    return f.readinto(buf)


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise OpError('cancelled', 'Cancelled.')


def sha256_file(path: str, cancel=None, progress=None, phase: str = 'hash', want=None) -> tuple:
    """(sha256, os.stat before reading). OpError('changed') when the file changed while it was read. want (a
    confirmed identity: 'size', 'mtime_ns', 'ino'?, 'dev'?): the file must be that very file before, during (the
    opened handle) and after the read, else OpError('changed')."""
    st = os.stat(path)
    if want is not None and not _same_file(st, want):
        raise OpError('changed', '%s changed since it was checked: nothing was copied.' % os.path.basename(path))
    h = hashlib.sha256()
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    with open(path, 'rb', buffering=0) as f:
        if want is not None and not _same_file(os.fstat(f.fileno()), want):
            raise OpError('changed', '%s changed since it was checked: nothing was copied.' % os.path.basename(path))
        while True:
            _check_cancel(cancel)
            n = _readinto(f, buf, phase)
            if not n:
                break
            h.update(view[:n])
            if progress:
                progress(n, phase)
    st2 = os.stat(path)
    if st2.st_size != st.st_size or st2.st_mtime_ns != st.st_mtime_ns or (want is not None
                                                                           and not _same_file(st2, want)):
        raise OpError('changed', 'The file changed while it was read.')
    return h.hexdigest(), st


def partial_path(dst_dir: str, final_name: str, op_id: str) -> str:
    if not _match(OP_ID, op_id):
        raise OpError('invalid', 'bad operation id')
    return os.path.join(dst_dir, final_name + '.rulz-partial-' + op_id)


# A partial's identity is (st_dev, st_ino, gen). The only answers of FS_IOC_GETVERSION that mean "this file system
# keeps no generation number" (gen None); any other error leaves a partial alone.
_NO_GENERATION = {errno.ENOTTY, errno.EOPNOTSUPP, getattr(errno, 'ENOTSUP', errno.EOPNOTSUPP), errno.ENOSYS}


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _getversion_request():
    """FS_IOC_GETVERSION = _IOR('v', 1, long): 0x80087601 on 64-bit Linux (checked against linux/fs.h on x86_64),
    for the CPU families with the generic ioctl number layout (read = 2 at bit 30, size at bit 16): x86, ARM,
    RISC-V. None elsewhere: no generation is read there."""
    machine = os.uname().machine.lower() if hasattr(os, 'uname') else ''
    if not machine.startswith(('x86_64', 'amd64', 'i386', 'i486', 'i586', 'i686', 'aarch64', 'arm', 'riscv')):
        return None
    import array
    return (2 << 30) | (array.array('l').itemsize << 16) | (ord('v') << 8) | 1


def _inode_generation(fd: int):
    """The inode generation number of the open file fd (Linux FS_IOC_GETVERSION; ext4, btrfs, xfs, f2fs): a new
    number for every inode made, so a file made at a name right after an unlink differs even where it gets the inode
    number just freed (ext4 does that). None on Windows and where the file system keeps none (the ioctl answers
    ENOTTY, EOPNOTSUPP/ENOTSUP or ENOSYS: tmpfs, WSL's drvfs, ...). Any other error is raised (OSError). None on any
    other system too (macOS, BSD): the request number is Linux's and may mean something else there."""
    if IS_WINDOWS or not IS_LINUX:
        return None
    try:
        import array
        import fcntl
    except ImportError:
        return None
    request = _getversion_request()
    if request is None:
        return None
    buf = array.array('l', [0])
    try:
        fcntl.ioctl(fd, request, buf, True)
    except OSError as e:
        if e.errno in _NO_GENERATION:
            return None
        raise
    return int(buf[0])


def _generation_of(path: str, lst):
    """The generation (see _inode_generation) of the file at path, as its file system reports it now. Linux: read
    through a descriptor of the file itself (O_NOFOLLOW, O_NONBLOCK), which must be the very file lst (its lstat)
    describes. Windows: None, and the file is not opened at all (NTFS file ids carry a sequence number: dev+ino
    decide). Raises OSError when the file cannot be checked."""
    if IS_WINDOWS:
        return None
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino) or not stat.S_ISREG(fst.st_mode):
            raise OSError(errno.ESTALE, 'the file changed while it was checked', path)
        return _inode_generation(fd)
    finally:
        os.close(fd)


def _partial_ident(ident):
    """(st_dev, st_ino, gen) as recorded when a partial was made (gen an int, or None where the file system keeps
    none); a (st_dev, st_ino) pair of an older caller reads as gen None. None when it is not one of those."""
    if not isinstance(ident, (tuple, list)):
        return None
    t = tuple(ident)
    if len(t) == 2:
        t += (None,)
    if len(t) != 3 or not _is_int(t[0]) or not _is_int(t[1]) or not (t[2] is None or _is_int(t[2])):
        return None
    return t


def _made_ident(fd: int) -> tuple:
    """(st_dev, st_ino, gen) of the partial this copy just made, read from its own descriptor. A generation that
    cannot be read is None: the worst case is the partial left behind later (and named in the error)."""
    fst = os.fstat(fd)
    try:
        gen = _inode_generation(fd)
    except Exception:
        gen = None
    return (fst.st_dev, fst.st_ino, gen)


def remove_partial(path: str, ident=None) -> bool:
    """Delete one partial copy: the name must end with .rulz-partial-<12 hex> and it must be a regular file (not a
    link, not a folder). ident = (st_dev, st_ino, gen) recorded when this copy created it (gen: the inode generation,
    None where the file system keeps none; a (st_dev, st_ino) pair reads as gen None). The file there must still be
    that file, all three compared: device and inode by lstat, the generation read through the file itself on Linux.
    A file someone put at that name since is left alone (OpError('changed')), also where it got the same inode
    number (ext4), and so is a file whose generation cannot be read. Without ident nothing is removed unless the
    caller is the copy itself (ident is then always given). True when removed or not there."""
    if not isinstance(path, str) or not PARTIAL.search(os.path.basename(path)):
        raise OpError('invalid', 'not a partial copy')
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    if not stat.S_ISREG(st.st_mode):
        raise OpError('invalid', 'the partial copy is not a regular file: left alone')
    want = _partial_ident(ident)
    if want is None or (st.st_dev, st.st_ino) != want[:2]:
        raise OpError('changed', 'The file at %s is not the partial copy this action made: left alone.' % path)
    try:
        gen = _generation_of(path, st)
    except Exception as e:  # cannot tell it is ours
        raise OpError('changed', 'The file at %s could not be checked to be the partial copy this action made (%s): '
                                 'left alone.' % (path, e))
    if gen != want[2]:  # the file system has a generation and the request another or none, or the other way round
        raise OpError('changed', 'The file at %s is not the partial copy this action made: left alone.' % path)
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


_NOBUF_ALIGN = 4096  # sector multiple for FILE_FLAG_NO_BUFFERING (512- and 4096-byte sectors)


class _UncachedReader:
    """Windows: a file opened with FILE_FLAG_NO_BUFFERING, so every read comes from the disk and not from the file
    cache. Reads go into a page-aligned buffer of whole sectors (the flag's rule) and are copied out. When the drive
    refuses the flag (the open, or the first read with ERROR_INVALID_PARAMETER: odd sector size, some network
    drives), it falls back to a normal read before any byte was returned; self.uncached then says False."""

    def __init__(self, path: str):
        import mmap
        from ctypes import wintypes
        self.name = path
        self.uncached = False
        self._k32 = k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                 ctypes.c_void_p]
        k32.ReadFile.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._h = None
        self._f = None
        self._mm = None
        self._cbuf = None
        self._got = 0
        # GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
        h = k32.CreateFileW(path, 0x80000000, 0x1 | 0x2, None, 3, 0x20000000, None)
        if h is None or h == wintypes.HANDLE(-1).value:
            self._f = open(path, 'rb', buffering=0)  # the drive refused the flag: a normal read
            return
        self._h = h
        self.uncached = True
        try:
            self._mm = mmap.mmap(-1, CHUNK)  # page-aligned, a sector multiple
            self._cbuf = (ctypes.c_char * CHUNK).from_buffer(self._mm)
            self._addr = ctypes.addressof(self._cbuf)
        except BaseException:
            self._close_handle()  # never leave the copy locked by a handle nobody can close
            raise

    def _fallback(self) -> None:
        self._close_handle()
        self.uncached = False
        self._f = open(self.name, 'rb', buffering=0)

    def readinto(self, buf) -> int:
        if self._f is not None:
            return self._f.readinto(buf)
        from ctypes import wintypes
        want = min(len(buf), CHUNK) // _NOBUF_ALIGN * _NOBUF_ALIGN
        if want <= 0:
            raise ValueError('the read buffer must hold at least one sector')
        n = wintypes.DWORD(0)
        if not self._k32.ReadFile(self._h, self._addr, want, ctypes.byref(n), None):
            err = ctypes.get_last_error()
            if err == 87 and self._got == 0:  # ERROR_INVALID_PARAMETER before any byte: the flag's rules fail
                self._fallback()
                return self._f.readinto(buf)
            raise ctypes.WinError(err)
        got = n.value
        with memoryview(self._mm) as mv:
            memoryview(buf)[:got] = mv[:got]
        self._got += got
        return got

    def fileno(self):
        return self._f.fileno() if self._f is not None else -1

    def identity(self):
        """(st_dev, st_ino) of the file this reader has open, as os.stat reports them on Windows (volume serial number
        and 64-bit file index). On the native handle: GetFileInformationByHandle; after a fallback to a normal read:
        os.fstat of that file. None when it cannot be told."""
        if self._f is not None:
            st = os.fstat(self._f.fileno())
            return (st.st_dev, st.st_ino)
        if self._h is None:
            return None
        from ctypes import wintypes

        class _FileId(ctypes.Structure):  # FILE_ID_INFO
            _fields_ = [('volume', ctypes.c_ulonglong), ('file_id', ctypes.c_ubyte * 16)]

        info = _FileId()
        fn = self._k32.GetFileInformationByHandleEx
        fn.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(self._h, 18, ctypes.byref(info), ctypes.sizeof(info)):  # FileIdInfo
            return (info.volume, int.from_bytes(bytes(info.file_id)[:8], 'little'))

        class _ByHandle(ctypes.Structure):  # BY_HANDLE_FILE_INFORMATION (FAT/exFAT and others without FileIdInfo)
            _fields_ = [('attrs', wintypes.DWORD), ('times', wintypes.DWORD * 6), ('serial', wintypes.DWORD),
                        ('size_high', wintypes.DWORD), ('size_low', wintypes.DWORD), ('links', wintypes.DWORD),
                        ('index_high', wintypes.DWORD), ('index_low', wintypes.DWORD)]

        old = _ByHandle()
        gf = self._k32.GetFileInformationByHandle
        gf.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        gf.restype = wintypes.BOOL
        if not gf(self._h, ctypes.byref(old)):
            return None  # cannot be told: the stat checks remain
        return (old.serial, (old.index_high << 32) | old.index_low)  # 32-bit serial: compare with same_identity()

    def _close_handle(self) -> None:
        if self._h is not None:
            self._k32.CloseHandle(self._h)
            self._h = None
        self._cbuf = None  # release the buffer export before the mapping closes
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    def close(self) -> None:
        self._close_handle()
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _open_verify(path: str):
    """The re-read of a copy: from the disk, not the cache. Windows: _UncachedReader; elsewhere a normal file whose
    cached pages are dropped first (posix_fadvise, best effort)."""
    if sys.platform.startswith('win'):
        return _UncachedReader(path)
    f = open(path, 'rb', buffering=0)
    _drop_cache(f.fileno())
    return f


def copy_verify(src: str, dst_dir: str, final_name: str, partial: str, expected_sha256: str, expect_size,
                expect_mtime, cancel=None, progress=None, commit: bool = True, notify=None) -> dict:
    """Copy src to dst_dir/final_name through partial, verified:

    the bytes read are hashed, the partial is fsynced and read back and hashed again, and both hashes must equal the
    independent expected_sha256; the source must be unchanged. Then the partial gets the source's mtime and (commit)
    is renamed to final_name without overwriting. On any failure only the partial is deleted, and only when this call
    created it (an existing file of that name is never touched); the source is never touched. Progress counts both
    passes (2 x size). notify('partial-created', path, (st_dev, st_ino, gen)) / notify('partial-removed', path)
    report the partial's life; the same identity is returned as 'ident'. 'uncached' (0.16.0): the read-back came from
    the disk as far as _open_verify can tell: False on Windows when the drive refused unbuffered reads; elsewhere True
    (a plain read after asking the system to drop the file's cached pages, best effort)."""
    if not _match(HEX64, expected_sha256):
        raise OpError('invalid', 'a copy needs an independent expected SHA-256')
    final = os.path.join(dst_dir, final_name)
    if _norm(os.path.dirname(os.path.abspath(partial))) != _norm(os.path.abspath(dst_dir)) or \
            not PARTIAL.search(partial) or os.path.basename(partial)[:-len('.rulz-partial-') - 12] != final_name:
        raise OpError('invalid', 'bad partial path')
    if os.path.lexists(final):
        raise OpError('exists', 'Already there: %s. Nothing was changed.' % final_name)
    st0 = check_expect(src, expect_size, expect_mtime)
    if free_bytes(dst_dir) < st0.st_size + FREE_MARGIN:
        raise OpError('nospace', 'Not enough free space on the destination (the file plus 1 GiB is needed).')
    created = False
    ident = None  # no identity known: remove_partial leaves the file alone
    try:
        h1 = hashlib.sha256()
        buf = bytearray(CHUNK)
        view = memoryview(buf)
        try:
            out = open(partial, 'xb', buffering=0)  # never an existing file
        except FileExistsError:
            raise OpError('exists', 'A file named like this copy is already there: %s. It was left alone.'
                          % os.path.basename(partial))
        created = True
        ident = _made_ident(out.fileno())  # the file this call made (dev, inode, generation): only that is ever removed
        if notify:
            notify('partial-created', partial, ident)
        with out:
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
        with _open_verify(partial) as f:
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
            uncached = bool(getattr(f, 'uncached', True))  # after the loop: the reader may have fallen back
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
    except BaseException as e:
        if created:
            try:
                remove_partial(partial, ident)
                if notify:
                    notify('partial-removed', partial)
            except (OSError, OpError) as err:
                _add_note(e, 'The partial copy %s could not be removed (%s).' % (partial, err))
        raise
    return {'sha256': expected_sha256, 'size': st0.st_size, 'partial': partial, 'final': final, 'ident': ident,
            'uncached': uncached,
            'src': {'name': os.path.basename(src), 'size': st0.st_size, 'mtime_ns': st0.st_mtime_ns,
                    'ino': st0.st_ino, 'dev': st0.st_dev}}


# ------------------------------------------------------------------ private holding folders

def _win_api():
    from ctypes import wintypes  # noqa: F401  (Windows only)
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    adv = ctypes.WinDLL('advapi32', use_last_error=True)
    return k32, adv


def _win_sid_string(psid) -> str:
    k32, adv = _win_api()
    s = ctypes.c_wchar_p()
    adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]
    if not adv.ConvertSidToStringSidW(psid, ctypes.byref(s)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return s.value
    finally:
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        k32.LocalFree(ctypes.cast(s, ctypes.c_void_p))


_user_sid = None


def win_user_sid() -> str:
    """The SID of the user this process runs as (S-1-5-21-...)."""
    global _user_sid
    if _user_sid is None:
        k32, adv = _win_api()
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        adv.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        adv.GetTokenInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.POINTER(ctypes.c_uint32)]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        token = ctypes.c_void_p()
        if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            size = ctypes.c_uint32()
            adv.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))  # TokenUser
            buf = ctypes.create_string_buffer(size.value)
            if not adv.GetTokenInformation(token, 1, buf, size, ctypes.byref(size)):
                raise ctypes.WinError(ctypes.get_last_error())
            psid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]  # TOKEN_USER.User.Sid
            _user_sid = _win_sid_string(psid)
        finally:
            k32.CloseHandle(token)
    return _user_sid


def _win_mkdir_private(path: str) -> None:
    """CreateDirectoryW with a protected ACL: full control for the user, SYSTEM and Administrators only, inherited
    by everything inside; the user as owner. No window in which the folder has the drive root's open ACL."""
    k32, adv = _win_api()
    sid = win_user_sid()
    adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [('nLength', ctypes.c_uint32), ('lpSecurityDescriptor', ctypes.c_void_p),
                    ('bInheritHandle', ctypes.c_int)]

    k32.CreateDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
    k32.LocalFree.argtypes = [ctypes.c_void_p]
    dacl = 'D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;%s)' % sid
    for sddl in ('O:%s%s' % (sid, dacl), dacl):  # setting the owner can be refused: the DACL is what matters
        psd = ctypes.c_void_p()
        if not adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(psd), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            sa = SecurityAttributes(ctypes.sizeof(SecurityAttributes), psd, 0)
            if k32.CreateDirectoryW(path, ctypes.byref(sa)):
                return
            err = ctypes.get_last_error()
        finally:
            k32.LocalFree(psd)
        if err == 183:  # ERROR_ALREADY_EXISTS
            raise FileExistsError(errno.EEXIST, 'exists', path)
        if err != 1307:  # ERROR_INVALID_OWNER: try again without setting the owner
            raise ctypes.WinError(err)
    raise ctypes.WinError(1307)


SID_SYSTEM = 'S-1-5-18'
SID_ADMINS = 'S-1-5-32-544'
# access bits that let someone change a folder's contents or its protection
WRITE_BITS = (0x2 | 0x4 | 0x10 | 0x40 | 0x100 | 0x10000 | 0x40000 | 0x80000 | 0x02000000 | 0x10000000
              | 0x40000000)  # add file/subdir, write EA/attributes, delete child, DELETE, WRITE_DAC, WRITE_OWNER,
#                              MAXIMUM_ALLOWED, GENERIC_ALL, GENERIC_WRITE


def _win_is_admin() -> bool:
    """The user is a member of the Administrators group (S-1-5-32-544), elevated or not: the token's groups are read, a deny-only
    Administrators entry (a non-elevated admin's filtered token) counts too."""
    try:
        k32, adv = _win_api()
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        adv.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        adv.GetTokenInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.POINTER(ctypes.c_uint32)]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        token = ctypes.c_void_p()
        if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
            return False
        try:
            size = ctypes.c_uint32()
            adv.GetTokenInformation(token, 2, None, 0, ctypes.byref(size))  # TokenGroups
            buf = ctypes.create_string_buffer(size.value)
            if not adv.GetTokenInformation(token, 2, buf, size, ctypes.byref(size)):
                return False
            count = ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint32))[0]
            ptr = ctypes.sizeof(ctypes.c_void_p)  # TOKEN_GROUPS: DWORD GroupCount, then aligned SID_AND_ATTRIBUTES
            base = ctypes.addressof(buf) + ptr
            entry = 2 * ptr  # { PSID Sid; DWORD Attributes } padded to pointer size
            for i in range(count):
                psid = ctypes.c_void_p.from_address(base + i * entry).value
                if psid and _win_sid_string(ctypes.c_void_p(psid)) == SID_ADMINS:
                    return True
            return False
        finally:
            k32.CloseHandle(token)
    except (AttributeError, OSError):
        return False


def _win_security(path: str) -> tuple:
    """(owner SID string, DACL protected?, DACL problem text) of a file or folder. The DACL problem is '' when the DACL
    is present and every allow entry that grants any change right is for the user, SYSTEM or Administrators (deny
    entries are fine); a missing or NULL DACL (everyone may do everything) and any other kind of allow entry are a
    problem."""
    k32, adv = _win_api()
    adv.GetNamedSecurityInfoW.argtypes = [ctypes.c_wchar_p, ctypes.c_int, ctypes.c_uint32,
                                          ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p)]
    adv.GetSecurityDescriptorControl.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
                                                 ctypes.POINTER(ctypes.c_uint32)]
    adv.GetAclInformation.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
    adv.GetAce.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    k32.LocalFree.argtypes = [ctypes.c_void_p]

    class AclSizeInformation(ctypes.Structure):
        _fields_ = [('AceCount', ctypes.c_uint32), ('AclBytesInUse', ctypes.c_uint32),
                    ('AclBytesFree', ctypes.c_uint32)]

    owner = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    psd = ctypes.c_void_p()
    # OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION, SE_FILE_OBJECT
    rc = adv.GetNamedSecurityInfoW(path, 1, 0x1 | 0x4, ctypes.byref(owner), None, ctypes.byref(dacl), None,
                                   ctypes.byref(psd))
    if rc != 0:
        raise ctypes.WinError(rc)
    try:
        control = ctypes.c_uint16()
        rev = ctypes.c_uint32()
        if not adv.GetSecurityDescriptorControl(psd, ctypes.byref(control), ctypes.byref(rev)):
            raise ctypes.WinError(ctypes.get_last_error())
        owner_sid = _win_sid_string(owner)
        protected = bool(control.value & 0x1000)  # SE_DACL_PROTECTED
        if not control.value & 0x4 or not dacl.value:  # SE_DACL_PRESENT; a NULL DACL grants everyone everything
            return owner_sid, protected, 'it has no access list (everyone may change it)'
        info = AclSizeInformation()
        if not adv.GetAclInformation(dacl, ctypes.byref(info), ctypes.sizeof(info), 2):  # AclSizeInformation
            raise ctypes.WinError(ctypes.get_last_error())
        trusted = {win_user_sid(), SID_SYSTEM, SID_ADMINS}
        for i in range(info.AceCount):
            ace = ctypes.c_void_p()
            if not adv.GetAce(dacl, i, ctypes.byref(ace)):
                raise ctypes.WinError(ctypes.get_last_error())
            ace_type = ctypes.cast(ace, ctypes.POINTER(ctypes.c_uint8))[0]
            if ace_type == 1:  # ACCESS_DENIED_ACE_TYPE: takes rights away, never a risk
                continue
            if ace_type != 0:  # object or callback entries are not made by this app: not trusted
                return owner_sid, protected, 'it has an unusual access entry'
            mask = ctypes.cast(ace.value + 4, ctypes.POINTER(ctypes.c_uint32))[0]
            sid = _win_sid_string(ctypes.c_void_p(ace.value + 8))
            if mask & WRITE_BITS and sid not in trusted:
                return owner_sid, protected, 'someone else (%s) may change it' % sid
        return owner_sid, protected, ''
    finally:
        k32.LocalFree(psd)


def _win_owner_ok(owner: str) -> bool:
    """The user, or Administrators when the user is a member of that group (elevated or not). An elevated process's
    new folders are owned by Administrators when Windows refuses the user as owner (_win_mkdir_private falls back to
    exactly that), and the same user running normally later must still be able to use them."""
    return owner == win_user_sid() or (owner == SID_ADMINS and _win_is_admin())


def _mount_fstype(path: str) -> str:
    """The filesystem type of the mount that holds path's real location (Linux, from /proc/self/mountinfo)."""
    real = os.path.realpath(nearest_existing(path))
    best, fstype = '', ''
    try:
        with open('/proc/self/mountinfo', encoding='utf-8', errors='replace') as f:
            for line in f:
                pre, sep, post = line.partition(' - ')
                fields = pre.split()
                if not sep or len(fields) < 5:
                    continue
                mp = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), fields[4])
                if is_inside(real, mp) and len(mp) >= len(best):
                    best, fstype = mp, (post.split() or [''])[0]
    except OSError:
        return ''
    return fstype


def _on_drvfs(path: str) -> bool:
    """path really lies on a Windows drive mounted into WSL (drvfs: fstype 9p, drvfs or v9fs), whatever its name."""
    return not IS_WINDOWS and _mount_fstype(path) in ('9p', 'drvfs', 'v9fs')


def _posix_private(st, strict: bool = True) -> bool:
    """Owned by this user, and no group/other bits at all (strict) or no group/other write."""
    return st.st_uid == os.getuid() and not (st.st_mode & (0o077 if strict else 0o022))


def holding_problem(holding: str) -> str:
    """'' when an existing holding folder is safe to use: a plain folder (no link, no junction) private to this user.
    Windows: owned by the user (or Administrators when running elevated), ACL protected and present, and no allow
    entry gives anyone but the user, SYSTEM and Administrators a right to change it. Linux: owned by the user with no
    group/other bits (0700). On a real drvfs mount (WSL's view of a Windows drive) ownership means nothing: the app
    makes and checks those folders from the Windows side."""
    try:
        lst = os.lstat(holding)
    except OSError as e:
        return 'The holding folder %s cannot be read: %s' % (holding, e)
    if stat.S_ISLNK(lst.st_mode) or _is_reparse(lst) or not stat.S_ISDIR(lst.st_mode):
        return 'The holding folder %s is a link or not a folder: it is not used.' % holding
    if IS_WINDOWS:
        try:
            owner, protected, dacl_problem = _win_security(holding)
        except OSError as e:
            return 'The holding folder %s cannot be checked: %s' % (holding, e)
        if not _win_owner_ok(owner) or not protected or dacl_problem:
            return NOT_PRIVATE % holding + (' (%s)' % dacl_problem if dacl_problem else '')
        return ''
    if _on_drvfs(holding):
        return ''
    if not _posix_private(lst):
        return NOT_PRIVATE % holding
    return ''


NO_ACLS = ('This drive cannot hold deleted files (no file permissions on %s drives); delete is not available here.')


def volume_info(path: str) -> tuple:
    """(filesystem name, keeps file permissions?) of the volume that holds path (Windows: GetVolumeInformationW and
    FILE_PERSISTENT_ACLS). Elsewhere ('', True): Linux folders get mode 0700, and /mnt/<x> is checked from Windows."""
    if not IS_WINDOWS:
        return '', True
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.GetVolumePathNameW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    k32.GetVolumeInformationW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_void_p,
                                          ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_wchar_p,
                                          ctypes.c_uint32]
    root = ctypes.create_unicode_buffer(1024)
    if not k32.GetVolumePathNameW(nearest_existing(path), root, 1024):
        raise ctypes.WinError(ctypes.get_last_error())
    flags = ctypes.c_uint32()
    fs = ctypes.create_unicode_buffer(64)
    if not k32.GetVolumeInformationW(root.value, None, 0, None, None, ctypes.byref(flags), fs, 64):
        raise ctypes.WinError(ctypes.get_last_error())
    return fs.value, bool(flags.value & 0x8)  # FILE_PERSISTENT_ACLS


def holding_volume_problem(holding: str) -> str:
    """'' when a private holding folder can be made at holding (checked before anything is copied or moved)."""
    try:
        fs, acls = volume_info(holding)
    except OSError as e:
        return 'The drive of the holding folder %s cannot be checked: %s' % (holding, e)
    if not acls:
        return NO_ACLS % (fs or 'FAT/exFAT')
    return ''


def make_holding(holding: str) -> None:
    """Create a holding folder private to this user (its parent must exist)."""
    guard_test_path(holding)
    if IS_WINDOWS:
        _win_mkdir_private(holding)
    else:
        os.mkdir(holding, 0o700)
        os.chmod(holding, 0o700)  # the umask may have taken bits away, never added: make it exact


def ensure_holding(holding: str) -> str:
    """Make the holding folder (private) when it is missing; '' when it is usable, else the problem."""
    holding = check_path(holding, 'The holding folder')
    guard_test_path(holding)  # before anything is made (the parent too)
    if not os.path.lexists(holding):
        problem = holding_volume_problem(holding)
        if problem:
            return problem
        parent = os.path.dirname(holding)
        if not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        try:
            make_holding(holding)
        except FileExistsError:
            pass
    return holding_problem(holding)


# ------------------------------------------------------------------ the holding folder

TEST_ROOT_ENV = 'RULZ_ML_TEST_ROOT'  # set by tests/conftest.py at import, never in a normal run


def outside_test_root(path: str) -> bool:
    """While the test suite runs: path is not inside the folder the suite allows (the temp folder its tmp_paths
    are made in). Always False in a normal run."""
    root = os.environ.get(TEST_ROOT_ENV)
    if not root:
        return False
    p = os.path.normcase(os.path.realpath(path))
    r = os.path.normcase(os.path.realpath(root)).rstrip('\\/')
    return p != r and not p.startswith(r + os.sep)


def guard_test_path(path: str) -> None:
    """A hard stop for the test suite (0.9.0 round 3): a holding folder outside the test's temp folders is never
    listed, used or changed, even when a test undid its fixtures (monkeypatch.undo())."""
    if outside_test_root(path):
        raise OpError('unsafe', 'Test run: the holding folder %s is outside the test folders.' % path)


def _linked_drive(path: str, drive: str) -> str:
    """Windows: the drive a file is really on. `drive` (the one in its path), unless the file's volume is another one
    because its folder is a junction or link that leads to another local drive."""
    try:
        dev = os.lstat(path).st_dev
        if dev == os.stat(drive + '\\').st_dev:
            return drive
        real = os.path.splitdrive(os.path.realpath(os.path.dirname(path)))[0]
        if len(real) == 2 and real[1] == ':' and os.stat(real + '\\').st_dev == dev:
            if ctypes.windll.kernel32.GetDriveTypeW(real + '\\') != 4:  # DRIVE_REMOTE
                return real
    except (AttributeError, OSError):
        pass
    return drive


def default_holding(path: str) -> str:
    """The holding folder for a file: <drive>:\\.rulz-model-trash on Windows (the drive a junction leads to); on Linux /mnt/<x>/.rulz-model-trash
    when the file's real folder is under /mnt/<x>, else ~/.rulz-model-trash when it is on the home folder's
    filesystem."""
    p = check_path(path, 'That file')
    if IS_WINDOWS:
        drive = os.path.splitdrive(p)[0]
        if not drive or drive.startswith(('\\\\', '//')) or len(drive) != 2:
            raise OpError('unsupported', 'No holding folder for network paths.')
        try:
            if ctypes.windll.kernel32.GetDriveTypeW(drive + '\\') == 4:  # DRIVE_REMOTE
                raise OpError('unsupported', 'No holding folder for network paths.')
        except (AttributeError, OSError):
            pass
        return _linked_drive(p, drive) + '\\' + HOLDING_NAME
    real_dir = os.path.realpath(os.path.dirname(p))  # a linked parent folder counts where it leads
    m = re.match(r'/mnt/([A-Za-z])(/|\Z)', real_dir)
    if m:
        return '/mnt/%s/%s' % (m.group(1), HOLDING_NAME)
    home = os.path.expanduser('~')
    try:
        if os.stat(real_dir).st_dev == os.stat(home).st_dev:
            return os.path.join(home, HOLDING_NAME)
    except OSError:
        pass
    raise OpError('unsupported', 'No holding folder on this drive.')


def _holding_ok(holding: str, path: str, all_roots, create: bool) -> str:
    """Check (and with create, make privately) the holding folder for path: not inside any root (by real path, the
    folder itself resolved), a private plain folder, on the same filesystem as the file."""
    holding = check_path(holding, 'The holding folder')
    guard_test_path(holding)
    real = real_folder(holding)
    for r, rr in _root_reals(all_roots):
        if is_inside(real, rr):
            raise OpError('invalid', 'The holding folder would be inside a scanned folder.')
    if create and not os.path.lexists(holding):
        problem = ensure_holding(holding)
    elif os.path.lexists(holding):
        problem = holding_problem(holding)
    else:  # a dry run: the folder would be made later; can it be made private on that drive at all?
        problem = holding_volume_problem(holding)
    if problem:
        raise OpError('unsafe', problem)
    if os.path.lexists(holding):
        dev = os.lstat(holding).st_dev
    else:
        dev = os.stat(nearest_existing(holding)).st_dev
    if dev != os.lstat(path).st_dev:
        raise OpError('unsupported', 'The holding folder is on another drive than the file.')
    return holding


def new_entry_id() -> str:
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + os.urandom(4).hex()


JOURNAL_REPLACE_TRIES = 5  # Windows: a virus scanner holding the journal refuses the replace for a moment


def _replace_journal(tmp: str, final: str) -> None:
    """os.replace of an entry's own journal; on Windows a PermissionError (a scanner holding the file) is tried again
    a few times, briefly (as config._replace_retrying). Elsewhere a PermissionError is final at once."""
    for attempt in range(JOURNAL_REPLACE_TRIES):
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if not IS_WINDOWS or attempt == JOURNAL_REPLACE_TRIES - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def _write_journal(holding: str, eid: str, data: dict, create: bool) -> None:
    """Whole file or nothing: a temporary file (made by this call, exclusively), fsynced, then renamed into place.
    A new journal never replaces anything; an update replaces the entry's own journal (not a model file). Only the
    temporary file this call made is ever removed."""
    final = os.path.join(holding, eid + '.json')
    tmp = os.path.join(holding, '.%s.json.tmp-%s' % (eid, os.urandom(4).hex()))
    made = False
    try:
        with open(tmp, 'xb') as f:
            made = True
            f.write(json.dumps(data, indent=1).encode('utf-8'))
            f.flush()
            os.fsync(f.fileno())
        if create:
            rename_noreplace(tmp, final)
        else:
            _replace_journal(tmp, final)
        made = False  # renamed: nothing of ours left at tmp
    finally:
        if made:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load_journal(holding: str, eid, side: str) -> dict:
    if not _match(ENTRY_ID, eid):
        raise OpError('invalid', 'That is not a holding entry.')
    path = os.path.join(holding, eid + '.json')
    try:
        lst = os.lstat(path)
        if not stat.S_ISREG(lst.st_mode) or lst.st_size > JOURNAL_MAX:
            raise OpError('invalid', 'The holding entry journal is not a plain file.')
        with open(path, 'rb') as f:
            data = json.loads(f.read().decode('utf-8'), parse_constant=_no_constant)
    except FileNotFoundError:
        raise OpError('invalid', 'That holding entry is not there any more.')
    except (OSError, ValueError) as e:
        if isinstance(e, OpError):
            raise
        raise OpError('invalid', 'The holding entry journal cannot be read: %s' % e)
    if not isinstance(data, dict) or data.get('version') != 1 or data.get('id') != eid:
        raise OpError('invalid', 'The holding entry journal is not valid.')
    if data.get('side') != side:
        raise OpError('otherside', 'That holding entry belongs to the other side.')
    files = data.get('files')
    if not isinstance(files, list) or not files or not all(isinstance(f, dict) for f in files):
        raise OpError('invalid', 'The holding entry journal lists no files.')
    seen = set()
    for f in files:
        key = _norm(_plain(f.get('name')))
        if key in seen:  # the same name twice (on Windows in any case): the journal is not valid
            raise OpError('invalid', 'The holding entry journal lists a file twice.')
        seen.add(key)
        if not isinstance(f.get('orig_path'), str):
            raise OpError('invalid', 'The holding entry journal is not valid.')
    held_at = data.get('held_at')
    if held_at is not None and not _finite_time(held_at):
        raise OpError('invalid', 'The holding entry journal has no valid time.')
    return data


def _no_constant(name):
    raise ValueError('%s is not allowed in a journal' % name)


def _finite_time(t) -> bool:
    """A real unix time: a finite, non-negative number (not a bool, not NaN or Infinity)."""
    return isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t >= 0


def _entry_dir(holding: str, eid: str) -> str:
    """<holding>/<eid>, whose real path must be directly inside the real holding folder, as a plain folder (no link,
    no junction)."""
    entry = os.path.join(holding, eid)
    real_h = os.path.realpath(holding)
    real_e = os.path.realpath(entry)
    if _norm(os.path.dirname(real_e)) != _norm(real_h) or os.path.basename(real_e) != eid:
        raise OpError('outside', 'The holding entry folder is not inside the holding folder.')
    if os.path.lexists(entry) and not _plain_dir(entry):
        raise OpError('invalid', 'The holding entry is not a plain folder.')
    return entry


def _same_file(st, want: dict) -> bool:
    if st.st_size != want.get('size') or st.st_mtime_ns != want.get('mtime_ns'):
        return False
    if want.get('ino') is not None and (st.st_ino != want['ino'] or st.st_dev != want.get('dev')):
        return False
    return True


def ident_of(path: str) -> dict:
    """What a file is right now, for binding an action to what was shown: lstat size, mtime_ns, inode, device."""
    lst = os.lstat(path)
    return {'size': lst.st_size, 'mtime_ns': lst.st_mtime_ns, 'ino': lst.st_ino, 'dev': lst.st_dev}


# What the auto-empty compares with a journal's identity. Not the device: on WSL2 the distro's disk can come back as
# another device after a restart, so a device number from weeks ago says nothing.
HELD_KEYS = ('size', 'mtime_ns', 'ino')


def _held_ident(f: dict):
    """The identity a journal file had when it was held (ident_of at hold time; a hold is a rename on one
    filesystem, so it stays): size, mtime_ns, ino. None when the journal has none that is complete (an older
    journal)."""
    ident = f.get('ident')
    if not isinstance(ident, dict) or not all(_is_int(ident.get(k)) for k in HELD_KEYS):
        return None
    return {k: ident[k] for k in HELD_KEYS}


def _is_held_file(st, held: dict) -> bool:
    return st.st_size == held['size'] and st.st_mtime_ns == held['mtime_ns'] and st.st_ino == held['ino']


def _verifier(paths, verify):
    """None without verify. Otherwise the files must be exactly the ones in verify ([{'name', 'size', 'mtime_ns',
    'ino'?, 'dev'?}], from the plan the user confirmed or from a verified copy), each unchanged (lstat: a file
    swapped for a link counts as changed); returns check_one(path) to call again right before each file moves.
    OpError('changed') otherwise, before anything moves."""
    if verify is None:
        return None
    want = {}
    for v in verify if isinstance(verify, list) else []:
        if isinstance(v, dict) and isinstance(v.get('name'), str):
            want[v['name']] = v
    now = {os.path.basename(p) for p in paths}
    if set(want) != now:
        raise OpError('changed', 'The files changed since they were checked (%s): nothing was changed.'
                      % ', '.join(sorted(set(want) ^ now)))

    def check_one(p):
        name = os.path.basename(p)
        try:
            lst = os.lstat(p)
        except FileNotFoundError:
            raise OpError('changed', '%s is not there any more: nothing more was changed.' % name)
        if not (stat.S_ISREG(lst.st_mode) or stat.S_ISLNK(lst.st_mode)) or not _same_file(lst, want[name]):
            raise OpError('changed', '%s changed since it was checked: nothing more was changed.' % name)

    for p in paths:
        check_one(p)
    return check_one


def _listed(path: str, listings: dict):
    folder = os.path.dirname(path)
    if folder not in listings:
        listings[folder] = FolderIndex(folder)  # one that fails is not kept: each file gets its own error
    return listings[folder]


def hold(path: str, holding, side: str, root_id: str, reason: str, sha256, roots, all_roots, expect_size,
         expect_mtime, dry: bool = False, verify=None, nonce=None, check_pending=False, listings=None) -> dict:
    """Move a model file and its side files into a new holding entry (journal first, state moving -> held).

    nonce (0.9.0, optional): a token of the caller's, written in the journal and listed by held-list, so the caller
    can tell the entry its own hold made (a batch whose hold gave no answer) from any other.
    check_pending (0.9.0, optional): a Keep one copy hold. The journal says so from its first write, before any file
    moves, and keeps saying so until confirm_held clears it: such an entry is never emptied automatically.

    verify: the exact files a verified copy was made of ([{'name','size','mtime_ns', 'ino'?, 'dev'?}]). Then the
    files found now must be exactly those, each unchanged, checked again right before it moves; anything changed,
    added or missing refuses the hold (code 'changed') and nothing moves.

    listings (a dry run of op_hold_plan only): folder -> its FolderIndex, filled here, so a list of files is planned
    with one listing of each folder. A real hold never uses it."""
    path = check_path(path, 'That file')
    require_inside(path, roots)
    if not os.path.lexists(path):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    is_link = os.path.islink(path)
    check_expect(path, expect_size, expect_mtime)
    if reason not in ('delete', 'move-source'):
        raise OpError('invalid', 'bad reason')
    # before the holding folder may be made: a folder that cannot be listed refuses
    sides, shared = side_files(path, _listed(path, listings) if dry and listings is not None else None)
    holding = holding or default_holding(path)
    holding = _holding_ok(holding, path, all_roots, create=not dry)
    files = []
    for p, is_model in [(path, True)] + [(s, False) for s, _ in sides]:
        st = os.stat(p)  # a link row: the size and time of the file it points to, as the scan reads them
        files.append({'orig_path': p, 'name': os.path.basename(p), 'size': st.st_size, 'mtime': st.st_mtime,
                      'sha256': (sha256 if is_model and _match(HEX64, sha256) else None),
                      'is_link': bool(is_model and is_link), 'model': is_model, 'ident': ident_of(p)})
    check_one = _verifier([f['orig_path'] for f in files], verify)
    plan = {'holding': holding, 'files': files, 'shared': shared}
    if dry:
        return plan
    while True:
        eid = new_entry_id()
        entry = os.path.join(holding, eid)
        try:
            os.mkdir(entry, 0o700)  # private inside a private folder (Windows: the folder's ACL is inherited)
            break
        except FileExistsError:
            time.sleep(0.01)
    journal = {'version': 1, 'id': eid, 'side': side, 'state': 'moving', 'reason': reason, 'held_at': time.time(),
               'root_id': root_id or '', 'files': files}
    if isinstance(nonce, str) and _match(NONCE, nonce):
        journal['nonce'] = nonce
    if check_pending is True:
        journal['check_pending'] = True
    try:
        _write_journal(holding, eid, journal, create=True)
    except BaseException:
        remove_dirs([entry])
        raise
    pairs = [(f['orig_path'], _child(entry, f['name'])) for f in files]
    try:
        _move_all(pairs, before=check_one)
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
            for p in (os.path.abspath(r), os.path.realpath(r)):  # a junction may lead to another drive
                drive = os.path.splitdrive(p)[0]
                if len(drive) == 2:
                    out.append(drive + '\\' + HOLDING_NAME)
    else:
        out.append(os.path.join(os.path.expanduser('~'), HOLDING_NAME))
        for r in roots or []:
            # the real folder too, as default_holding does: ~/ComfyUI/models may be a link to /mnt/d/models
            for p in (os.path.abspath(r), os.path.realpath(r)):
                m = re.match(r'/mnt/([A-Za-z])(/|\Z)', p)
                if m:
                    out.append('/mnt/%s/%s' % (m.group(1), HOLDING_NAME))
    seen, uniq = set(), []
    for h in out:
        if _norm(h) not in seen:
            seen.add(_norm(h))
            uniq.append(h)
    return uniq


def _dir_files(folder: str) -> list:
    out = []
    try:
        with os.scandir(folder) as it:
            for e in sorted(it, key=lambda e: e.name):
                try:
                    size = e.stat(follow_symlinks=False).st_size
                except OSError:
                    size = 0
                out.append({'name': e.name, 'orig_path': '', 'size': size, 'mtime': None, 'sha256': None,
                            'is_link': e.is_symlink(), 'model': bool(model_ext(e.name)), 'present': True})
    except OSError:
        pass
    return out


def held_list(holdings, side: str) -> list:
    """Every entry of this side in the given holding folders, with each file present or missing and a problem text
    for entries stuck in 'moving', with files missing, with a journal that cannot be read, entry folders without a
    journal, and every entry of a holding folder that is not private. Entries of the other side are left out.
    Nothing is cleaned up."""
    out = []
    for holding in holdings or []:
        try:
            holding = check_path(holding, 'The holding folder')  # a bad entry is skipped, as in a normal run
        except OpError:
            continue
        guard_test_path(holding)  # raises: under the test suite a real holding folder is never even listed
        try:
            names = sorted(os.listdir(holding))
        except (OSError, OpError):
            continue
        unsafe = holding_problem(holding)
        journals = set()
        for n in names:
            if not n.endswith('.json') or not _match(ENTRY_ID, n[:-5]):
                continue
            eid = n[:-5]
            journals.add(eid)
            try:
                j = load_journal(holding, eid, side)
                entry = _entry_dir(holding, eid)
            except OpError as e:
                if e.code == 'otherside':
                    continue
                try:
                    files = _dir_files(_entry_dir(holding, eid))
                except OpError:
                    files = []
                out.append({'holding': holding, 'id': eid, 'side': side, 'state': 'damaged', 'reason': '',
                            'root_id': '', 'held_at': None, 'files': files,
                            'problem': unsafe or ('This entry cannot be used: %s Its files are left alone.'
                                                  % e.message)})
                continue
            files, missing, changed, unknown = [], [], [], False
            for f in j['files']:
                ident = None
                try:
                    ident = ident_of(_child(entry, f['name']))  # what is there now (Empty is bound to it)
                except (OpError, OSError):
                    pass
                present = ident is not None
                if not present:
                    missing.append(f['name'])
                held = _held_ident(f)  # what was held (the auto-empty is bound to it)
                if held is None:
                    unknown = True
                elif present and any(ident[k] != held[k] for k in HELD_KEYS):
                    changed.append(f['name'])
                files.append({'name': f['name'], 'orig_path': f['orig_path'], 'size': f.get('size') or 0,
                              'mtime': f.get('mtime'), 'sha256': f.get('sha256'), 'is_link': bool(f.get('is_link')),
                              'model': bool(f.get('model')), 'present': present, 'ident': ident})
            problem = unsafe
            if not problem and j.get('state') == 'moving' and files and len(missing) == len(files):
                problem = ('The move into the holding folder did not finish and none of its files are here: they '
                           'should still be in their old place. Empty only takes this entry off the list.')
            elif not problem and j.get('state') != 'held':
                problem = ('The move into the holding folder did not finish: some files may still be in their '
                           'old place.')
            elif not problem and missing:
                problem = 'Files missing from the holding folder: %s' % ', '.join(missing)
            elif not problem and changed:
                problem = ('Files in this entry changed since they were held: %s. It is not removed automatically; '
                           'check them before you empty it.' % ', '.join(changed))
            elif not problem and unknown:
                problem = ('This entry was held by an older version, which did not record exactly which files were '
                           'held: it is not removed automatically.')
            held_at = j.get('held_at')
            out.append({'holding': holding, 'id': eid, 'side': side, 'state': j.get('state'),
                        'reason': j.get('reason') or '', 'root_id': j.get('root_id') or '',
                        'held_at': held_at if _finite_time(held_at) else None, 'files': files,
                        'problem': problem,
                        'nonce': j['nonce'] if isinstance(j.get('nonce'), str) and _match(NONCE, j['nonce']) else '',
                        'check_pending': _pending(j)})
        for n in names:  # entry folders with no journal: shown, never touched
            if _match(ENTRY_ID, n) and n not in journals and _plain_dir(os.path.join(holding, n)):
                files = _dir_files(os.path.join(holding, n))
                if files:
                    out.append({'holding': holding, 'id': n, 'side': side, 'state': 'orphan', 'reason': '',
                                'root_id': '', 'held_at': None, 'files': files,
                                'problem': unsafe or 'This folder has no journal: its files are left alone (move '
                                                     'them back by hand if you need them).'})
    return out


def restore(holding: str, side: str, eid, new_name, roots, dry: bool = False, verify=None) -> dict:
    """Put an entry's files back (or the model under a new checked name, side files following it). Every target must
    be inside one of roots (its real folder, links and junctions resolved); refused as a whole when any target
    exists. A missing parent folder is recreated inside its root."""
    holding = check_path(holding, 'The holding folder')
    guard_test_path(holding)
    problem = holding_problem(holding)
    if problem:
        raise OpError('unsafe', problem)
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
        src = _child(entry, f['name'])
        if not os.path.lexists(src):
            skipped.append(f['name'])
            continue
        orig = check_path(f['orig_path'], 'The original place')
        folder = os.path.dirname(orig)
        if new_stem is None:
            dst = orig
        elif f is model:
            dst = os.path.join(folder, new_name)
        else:
            suffix = f['name'][len(old_stem):] if f['name'].lower().startswith(old_stem.lower()) else ''
            dst = os.path.join(folder, new_stem + suffix) if suffix else orig
        pairs.append((src, dst))
    if not pairs:
        raise OpError('invalid', 'None of the files of that entry are in the holding folder.')
    for _, d in pairs:  # every target inside an enabled root, its existing folder resolved too
        require_inside_dir(os.path.dirname(d), roots, 'The original folder')
        require_inside(d, roots, 'The original place')
    _targets_free(pairs)
    parents = sorted({os.path.dirname(d) for _, d in pairs})
    blocked = [p for p in parents if os.path.lexists(p) and not os.path.isdir(p)]
    if blocked:
        raise OpError('exists', 'Something that is not a folder has the name of the original folder: %s.'
                      % ', '.join(blocked))
    need = [p for p in parents if not os.path.isdir(p)]
    sizes = {_child(entry, f['name']): f.get('size') or 0 for f in j['files']}
    plan = {'files': [{'path': d, 'from': s, 'size': sizes.get(s, 0), 'ident': ident_of(s)} for s, d in pairs],
            'skipped': skipped,
            'root_id': j.get('root_id') or '', 'recreate': need}
    if dry:
        return plan
    check_one = _verifier([s for s, _ in pairs], verify)  # exactly the files the user confirmed
    if verify is not None:  # ... each to exactly the place the user confirmed (the journal may have changed since)
        dests = {v.get('name'): v.get('dest') for v in verify if isinstance(v, dict)}
        for src, dst in pairs:
            want = dests.get(os.path.basename(src))
            if not isinstance(want, str) or _norm(want) != _norm(dst):
                raise OpError('changed', 'Where %s goes back to changed since you looked: nothing was restored.'
                              % os.path.basename(src))
    created = []
    try:
        for p in need:
            created += makedirs_inside(p, roots)
        _move_all(pairs, before=check_one)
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


def _check_entry_files(j: dict, lstat_name) -> list:
    """Validate every listed file of an entry before anything is removed. lstat_name(name) -> stat or None."""
    targets = []
    for f in j['files']:
        name = _plain(f['name'])
        lst = lstat_name(name)
        if lst is None:
            continue
        if stat.S_ISDIR(lst.st_mode):
            raise OpError('invalid', '%s in the holding entry is a folder: left alone.' % name)
        if stat.S_ISLNK(lst.st_mode) and not f.get('is_link'):
            raise OpError('invalid', '%s in the holding entry is a link, not the file that was held: left alone.'
                          % name)
        if _is_reparse(lst) and not f.get('is_link'):
            raise OpError('invalid', '%s in the holding entry is a link, not the file that was held: left alone.'
                          % name)
        if not stat.S_ISREG(lst.st_mode) and not stat.S_ISLNK(lst.st_mode):
            raise OpError('invalid', '%s in the holding entry is not a plain file: left alone.' % name)
        targets.append((name, lst.st_size if stat.S_ISREG(lst.st_mode) else 0, lst))
    return targets


def _check_expected(targets, expect) -> None:
    """Empty removes only what the user confirmed: the files present must be exactly the confirmed ones ([{'name',
    'size', 'mtime_ns', 'ino', 'dev'}] from the listing the dialog showed), each the very same file."""
    if expect is None:
        return
    want = {}
    for v in expect if isinstance(expect, list) else []:
        if isinstance(v, dict) and isinstance(v.get('name'), str):
            want[v['name']] = v
    have = {name: lst for name, _, lst in targets}
    if set(have) != set(want) or not all(_same_file(have[n], want[n]) for n in have):
        raise OpError('changed', 'The files in this entry changed since you looked: check the new list and confirm '
                                 'again. Nothing was removed.')


def _check_finished(j: dict, older_than, lstat_name) -> None:
    """Empty (by the user or automatic) only for an entry whose move into the holding folder finished (state
    'held'). One stuck in 'moving' can still be restored (Restore puts back what is there). An entry in state 'held'
    with files missing can be emptied by hand: Empty removes what is there, then the journal. So can one in 'moving'
    with none of its files here (the app was stopped before the first file moved): there is nothing to restore, and
    without this the entry would stay listed for good."""
    if j.get('state') == 'moving' and older_than is None and j['files'] \
            and all(lstat_name(_plain(f['name'])) is None for f in j['files']):
        return
    if j.get('state') != 'held':
        raise OpError('incomplete', 'The move into the holding folder did not finish for this entry, so Empty is '
                                    'switched off for it (Restore puts back the files that are there). Nothing was '
                                    'removed.')


def _check_eligible(j: dict, older_than, lstat_name) -> list:
    """For the auto-empty: the entry must still be 'held', older than the cutoff, with every file present and each
    the very file that was held (the journal's identity; a journal without one is left alone). Returns those
    identities ([{'name', 'size', 'mtime_ns', 'ino', 'dev'}]; size, mtime_ns and ino from the journal, the device of
    the file as found now, see HELD_KEYS): each file is checked against them again right before its own delete."""
    t = j.get('held_at')
    if j.get('state') != 'held' or not _finite_time(t) or not _finite_time(older_than) or t > older_than \
            or t > time.time():
        raise OpError('changed', 'The entry changed since it was listed: left alone.')
    if _pending(j):
        raise OpError('pending', 'The kept copy of this file was never confirmed after the move: left alone.')
    held = []
    for f in j['files']:
        name = _plain(f['name'])
        lst = lstat_name(name)
        if lst is None:
            raise OpError('changed', 'Files of the entry are missing: left alone.')
        want = _held_ident(f)
        if want is None:
            raise OpError('changed', 'The journal of this entry does not record which files were held (an older '
                                     'version made it): left alone.')
        if not _is_held_file(lst, want):
            raise OpError('changed', '%s in the holding entry is not the file that was held: left alone.' % name)
        held.append(dict(want, dev=lst.st_dev, name=name))
    return held


def _pending(j: dict) -> bool:
    """0.9.0: the journal of a Keep one copy hold whose kept copy was not confirmed yet. Anything but an explicit
    false counts as pending once the key is there; an older journal without the key is not pending."""
    return 'check_pending' in j and j.get('check_pending') is not False


def keeper_look(path: str) -> dict:
    """0.9.0: the kept copy of a Keep one copy pair as it is now, on its own side (lstat, never following a link).
    {'exists', 'plain' (a regular file: not a link, not a Windows reparse point), 'size', 'mtime', 'ident'
    ({size, mtime_ns, ino} of a plain file, else None)}. Read only: confirm_held judges it."""
    out = {'exists': False, 'plain': False, 'size': None, 'mtime': None, 'ident': None}
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        return out
    out['exists'] = True
    if stat.S_ISLNK(lst.st_mode) or _is_reparse(lst) or not stat.S_ISREG(lst.st_mode):
        return out
    out.update(plain=True, size=lst.st_size, mtime=lst.st_mtime,
               ident={'size': lst.st_size, 'mtime_ns': lst.st_mtime_ns, 'ino': lst.st_ino})
    return out


def _ident_ok(x) -> bool:
    """A complete identity: size, mtime_ns and ino as ints, and ino not 0 (round 5: 0 is what Windows' lstat
    fallback and some network or FUSE mounts give, so it names no file; the same rule as batch._same_inode)."""
    return isinstance(x, dict) and all(_is_int(x.get(k)) for k in HELD_KEYS) and x['ino'] != 0


NOT_CONFIRMED = 'Kept copy not confirmed:'


def _judge_keeper(look: dict, req: dict, out: dict) -> bool:
    """True only when the look shows the planned keeper: there, a plain file, the planned size and mtime and the
    planned identity (size, mtime_ns, inode). A keeper that is gone, not plain or another file: False with a reason
    (the caller puts the file back). A plan or a look without a complete record to compare: False with
    out['unverifiable'] (nothing says the keeper changed; the entry just stays Not checked). A look that is not a
    complete answer (round 5: `exists` or, for a keeper that is there, `plain` missing or not true/false) is
    unverifiable too, never "gone" or "changed"."""
    if not isinstance(look, dict) or not isinstance(look.get('exists'), bool):
        out.update(exists=None, unverifiable=True, reason='%s the look at it gave no clear answer.' % NOT_CONFIRMED)
        return False
    if look['exists'] is False:
        out['reason'] = 'The kept copy is not there.'
        return False
    out['exists'] = True
    if not isinstance(look.get('plain'), bool):
        out.update(unverifiable=True, reason='%s the look at it gave no clear answer.' % NOT_CONFIRMED)
        return False
    if look['plain'] is False:
        out['reason'] = 'The kept copy is not a plain file.'
        return False
    size, mtime, got = look.get('size'), look.get('mtime'), look.get('ident')
    out.update(size=size, mtime=mtime)
    want_size, want_mtime, want = req.get('expect_size'), req.get('expect_mtime'), req.get('keeper_ident')
    if not (_is_int(want_size) and _finite_time(want_mtime)):
        out.update(unverifiable=True, reason='%s its size and time from when you looked are not known.'
                   % NOT_CONFIRMED)
        return False
    if not (_is_int(size) and _finite_time(mtime)):
        out.update(unverifiable=True, reason='%s its size and time could not be read.' % NOT_CONFIRMED)
        return False
    if size != want_size or abs(mtime - want_mtime) >= MTIME_TOLERANCE:
        out['reason'] = 'The kept copy changed.'
        return False
    if not _ident_ok(want):
        out.update(unverifiable=True, reason='%s which file it was when you looked is not known.' % NOT_CONFIRMED)
        return False
    if not _ident_ok(got):
        out.update(unverifiable=True, reason='%s which file it is now could not be read.' % NOT_CONFIRMED)
        return False
    if any(got[k] != want[k] for k in HELD_KEYS):
        out['reason'] = 'The kept copy is not the file that was planned.'
        return False
    return True


def confirm_held(req: dict, side: str) -> dict:
    """0.9.0, after a Keep one copy hold: judge the kept copy (keeper) and, only when it is there as the very file
    that was planned, clear the entry's check_pending in its journal. One run: the look (or the judging of a look
    made on the keeper's side) and the clear.

    req: holding, id, nonce (the entry must be this hold's), expect_size, expect_mtime (the index's), keeper_ident
    ({size, mtime_ns, ino}: the keeper's at plan time; required), and either keeper (path, same side as the entry)
    with roots, or keeper_look (the keeper-look answer from the keeper's own side, for a keeper on the other side).
    Answers {'exists', 'size', 'mtime', 'confirmed', 'cleared', 'unverifiable', 'reason'}: confirmed only when the
    keeper is a plain file with that size, time and identity. unverifiable: the plan or the look has no complete
    record (the flag stays). cleared False with confirmed True: the journal could not be updated (it stays pending,
    which is safe)."""
    holding = check_path(req['holding'], 'The holding folder')
    guard_test_path(holding)
    problem = holding_problem(holding)
    if problem:
        raise OpError('unsafe', problem)
    eid = req.get('id')
    j = load_journal(holding, eid, side)
    nonce = req.get('nonce')
    if not (isinstance(nonce, str) and _match(NONCE, nonce) and j.get('nonce') == nonce):
        raise OpError('changed', 'That holding entry is not the one this move made.')
    if j.get('state') != 'held':
        raise OpError('incomplete', 'The move into the holding folder did not finish for this entry.')
    out = {'exists': False, 'size': None, 'mtime': None, 'confirmed': False, 'cleared': False,
           'unverifiable': False, 'reason': ''}
    if req.get('keeper') is None and isinstance(req.get('keeper_look'), dict):
        look = req['keeper_look']  # a keeper on the other side: its own side looked (keeper-look), identity included
    else:
        keeper = check_path(req['keeper'], 'The kept copy')
        require_inside(keeper, _roots(req) + _roots(req, 'all_roots'))
        look = keeper_look(keeper)
    if not _judge_keeper(look, req, out):
        return out
    # (a hard link of the held file is a real second name: the user may have chosen to hold one, so the inode of
    # the entry's file is not compared; an alias of the held file is gone from its path now, which the look sees)
    out['confirmed'] = True
    return _clear_pending(holding, eid, j, out)


def _clear_pending(holding: str, eid: str, j: dict, out: dict) -> dict:
    if not _pending(j):
        out['cleared'] = True
        return out
    j = dict(j)
    j.pop('check_pending', None)
    try:
        _write_journal(holding, eid, j, create=False)
        out['cleared'] = True
    except OSError as e:
        out['reason'] = 'The holding journal could not be updated: %s' % e
    return out


def empty(holding: str, side: str, eid, older_than=None, expect=None) -> dict:
    """The only permanent delete: unlink the files the journal lists, directly inside the entry folder, never
    following a link; then rmdir the entry folder and unlink the journal. The whole entry is checked before the
    first unlink. An entry whose move into the holding folder did not finish (not 'held') is not emptied while any of
    its files is there (code 'incomplete'); one with files missing is (what is there, then the journal). older_than (the auto-empty): the
    entry must at this moment still be 'held', held before that time and complete, each file the very one that was
    held (journal size, mtime_ns and inode), else it is left alone. expect (Empty by the user): the
    files present must be exactly the ones the user confirmed, unchanged."""
    holding = check_path(holding, 'The holding folder')
    guard_test_path(holding)
    if not _match(ENTRY_ID, eid):
        raise OpError('invalid', 'That is not a holding entry.')
    problem = holding_problem(holding)
    if problem:
        raise OpError('unsafe', problem)
    j = load_journal(holding, eid, side)
    entry = _entry_dir(holding, eid)
    if IS_WINDOWS:
        return _empty_by_path(holding, eid, entry, j, older_than, expect)
    return _empty_by_fd(holding, eid, j, older_than, expect)


def _empty_by_path(holding, eid, entry, j, older_than, expect=None) -> dict:
    def lstat_name(name):
        try:
            return os.lstat(_child(entry, name))
        except FileNotFoundError:
            return None

    _check_finished(j, older_than, lstat_name)
    if older_than is not None:
        held = _check_eligible(j, older_than, lstat_name)
        if expect is None:
            expect = held  # the auto-empty deletes only the very files that were held
    targets = _check_entry_files(j, lstat_name)
    _check_expected(targets, expect)
    freed = 0
    for name, size, checked in targets:
        p = _child(entry, name)
        lst = os.lstat(p)  # once more, right before: still not a folder, not a link that was not held as one
        if stat.S_ISDIR(lst.st_mode) or ((stat.S_ISLNK(lst.st_mode) or _is_reparse(lst))
                                         and not _journal_is_link(j, name)):
            raise OpError('invalid', '%s in the holding entry changed: left alone.' % name)
        _win_delete_if_same(p, _want(checked, expect, name))  # deletes that very file, through its own handle
        freed += size
    out = {'id': eid, 'freed': freed, 'removed': [t[0] for t in targets]}
    if os.path.lexists(entry):
        try:
            os.rmdir(entry)
        except OSError as e:
            out['warning'] = 'The entry folder holds other files and was left alone: %s' % e
            return out  # the journal stays, so the entry stays listed
    os.unlink(os.path.join(holding, eid + '.json'))
    return out


def _want(checked, expect, name: str) -> dict:
    """The identity a file must still have when it is deleted: the confirmed one (expect), else the one checked."""
    for v in expect or []:
        if isinstance(v, dict) and v.get('name') == name:
            return v
    return {'size': checked.st_size, 'mtime_ns': checked.st_mtime_ns, 'ino': checked.st_ino, 'dev': checked.st_dev}


def _win_delete_if_same(path: str, want: dict) -> None:
    """Windows: open the file itself (a link as the link: FILE_FLAG_OPEN_REPARSE_POINT) with DELETE access, check
    through that handle that it is the expected file (size, mtime_ns, inode, device as os.fstat reads them), then
    mark that very handle for deletion (FileDispositionInfo). A file swapped in after the check is never deleted."""
    import msvcrt
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                                ctypes.c_uint32, ctypes.c_void_p]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.SetFileInformationByHandle.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    # DELETE | FILE_READ_ATTRIBUTES; share read/write/delete; OPEN_EXISTING;
    # FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS
    h = k32.CreateFileW(path, 0x00010000 | 0x0080, 0x1 | 0x2 | 0x4, None, 3, 0x00200000 | 0x02000000, None)
    if h in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(h, os.O_RDONLY)
    except OSError:
        k32.CloseHandle(h)
        raise
    try:
        if not _same_file(os.fstat(fd), want):
            raise OpError('changed', '%s in the holding entry changed: it and the rest were left alone.'
                          % os.path.basename(path))
        # FileDispositionInfoEx: DELETE | POSIX_SEMANTICS | IGNORE_READONLY_ATTRIBUTE. The plain form below refuses a
        # read-only file; the new one is missing on old Windows versions and on some file systems (exFAT).
        flags = ctypes.c_uint32(0x1 | 0x2 | 0x10)
        if not k32.SetFileInformationByHandle(ctypes.c_void_p(h), 21, ctypes.byref(flags), 4):
            flag = ctypes.c_ubyte(1)  # FILE_DISPOSITION_INFO.DeleteFile = TRUE
            if not k32.SetFileInformationByHandle(ctypes.c_void_p(h), 4, ctypes.byref(flag), 1):  # FileDispositionInfo
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        os.close(fd)  # closes the handle: the file goes now


def _journal_is_link(j: dict, name: str) -> bool:
    return any(f.get('name') == name and f.get('is_link') for f in j['files'])


def _empty_by_fd(holding, eid, j, older_than, expect=None) -> dict:
    """Linux: every lstat and unlink relative to a descriptor of the entry folder, opened with O_NOFOLLOW (a folder
    swapped for a link after the checks cannot redirect the unlinks). The opened folders themselves are checked
    (fstat): the holding folder private to the user, the entry folder the user's with no group/other write."""
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    drvfs = _on_drvfs(holding)
    hfd = os.open(holding, flags)
    try:
        if not drvfs and not _posix_private(os.fstat(hfd)):
            raise OpError('unsafe', NOT_PRIVATE % holding)
        try:
            efd = os.open(eid, flags, dir_fd=hfd)
        except FileNotFoundError:
            efd = None
        except OSError as e:
            raise OpError('invalid', 'The holding entry is not a plain folder: %s' % e)
        try:
            if efd is not None and not drvfs and not _posix_private(os.fstat(efd), strict=False):
                raise OpError('unsafe', 'The holding entry folder %s is not private to you: left alone.' % eid)
            def lstat_name(name):
                if efd is None:
                    return None
                try:
                    return os.stat(_plain(name), dir_fd=efd, follow_symlinks=False)
                except FileNotFoundError:
                    return None

            _check_finished(j, older_than, lstat_name)
            if older_than is not None:
                held = _check_eligible(j, older_than, lstat_name)
                if expect is None:
                    expect = held  # the auto-empty deletes only the very files that were held
            targets = _check_entry_files(j, lstat_name)
            _check_expected(targets, expect)
            freed = 0
            for name, size, checked in targets:
                # right before its own unlink: still the very file that was checked and confirmed (fstatat with
                # AT_SYMLINK_NOFOLLOW, relative to the entry folder's descriptor)
                now = os.stat(name, dir_fd=efd, follow_symlinks=False)
                if not _same_file(now, _want(checked, expect, name)):
                    raise OpError('changed', '%s in the holding entry changed: it and the rest were left alone.'
                                  % name)
                os.unlink(name, dir_fd=efd)
                freed += size
        finally:
            if efd is not None:
                os.close(efd)
        out = {'id': eid, 'freed': freed, 'removed': [t[0] for t in targets]}
        if efd is not None:
            try:
                os.rmdir(eid, dir_fd=hfd)
            except OSError as e:
                out['warning'] = 'The entry folder holds other files and was left alone: %s' % e
                return out
        os.unlink(eid + '.json', dir_fd=hfd)
        return out
    finally:
        os.close(hfd)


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
        dst = os.path.join(dest_dir, new_stem + suffix)
        if dst != p:  # foo.safetensors -> foo.SAFETENSORS on Linux: foo.png stays foo.png (no rename to itself)
            pairs.append((p, dst))
    return pairs, shared


def _file_list(pairs) -> list:
    out = []
    for i, (src, dst) in enumerate(pairs):
        st = _stat_dict(src)
        try:
            ident = ident_of(src)
        except OSError:
            ident = None
        out.append({'path': src, 'target': dst, 'size': st.get('size', 0), 'model': i == 0, 'ident': ident})
    return out


def op_stat(req) -> dict:
    path = check_path(req['path'])
    allowed = _roots(req) + _roots(req, 'dest_roots') + _roots(req, 'all_roots')
    require_inside(path, allowed)
    out = _stat_dict(path)
    if out['exists']:
        sides, shared = side_files(path)
        out['side_files'] = [{'path': p, 'size': _stat_dict(p).get('size', 0)} for p, _ in sides]
        out['shared'] = shared
    for d in req.get('dev_of') or []:
        try:
            require_inside_dir(d, allowed)
            out.setdefault('dev', {})[d] = os.stat(nearest_existing(d)).st_dev
        except (OSError, OpError):
            pass
    return out


def op_rename(req, dry: bool) -> dict:
    roots = _roots(req)
    path = check_path(req['path'], 'That file')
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
    check_one = _verifier([src for src, _ in pairs], req.get('verify'))  # exactly what the user confirmed
    _move_all(pairs, before=check_one)
    st = os.stat(pairs[0][1])
    plan.update(path=pairs[0][1], size=st.st_size, mtime=st.st_mtime, real_path=resolved_path(pairs[0][1]))
    return plan


def op_move(req, dry: bool) -> dict:
    """A move on one filesystem (OpError('cross') when the folder is on another one)."""
    roots = _roots(req)
    path = check_path(req['path'], 'That file')
    dest_dir = check_path(req['dest_dir'], 'That folder')
    require_inside(path, roots)
    require_inside_dir(dest_dir, roots)
    if not os.path.lexists(path):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    check_expect(path, req.get('expect_size'), req.get('expect_mtime'))
    folder, name = os.path.split(path)
    if _norm(real_folder(dest_dir)) == _norm(os.path.realpath(folder)):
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
    check_one = _verifier([src for src, _ in pairs], req.get('verify'))  # exactly what the user confirmed
    created = makedirs_inside(dest_dir, roots)
    try:
        if not same_fs(path, dest_dir):
            raise OpError('cross', 'The folder is on another drive.')
        _targets_free(pairs)
        _move_all(pairs, before=check_one)
    except BaseException:
        remove_dirs(created)
        raise
    st = os.stat(pairs[0][1])
    plan.update(path=pairs[0][1], size=st.st_size, mtime=st.st_mtime, real_path=resolved_path(pairs[0][1]))
    return plan


def op_copy(req, dry: bool, progress=None, cancel=None, notify=None) -> dict:
    """A verified copy of the model and its side files into dest_dir (another filesystem). Every file is copied and
    verified into its partial first; only then are the partials renamed to their final names. notify(kind, path[,
    ident]) reports partials and folders as this op creates and removes them ('partial-created', 'partial-removed',
    'dir-created', 'dir-removed'), so a caller that has to clean up after a killed helper removes only those.

    0.16.0, optional, nothing changes without them: new_name (the model's name at the destination, same extension; the
    side files follow its stem), skip_existing_sides (a side file whose target name exists is left out and listed in
    'skipped_sides'; the model itself never is), dest_must_exist (no folder is ever made: a destination that is gone is
    OpError('changed')), mtime_ns (the time the copied model gets instead of its source's; one the drive does not take
    is let go). The answer's 'uncached' is True only when every read-back was (see copy_verify)."""
    roots = _roots(req) + _roots(req, 'dest_roots')
    src = check_path(req['src'], 'That file')
    dest_dir = check_path(req['dest_dir'], 'That folder')
    require_inside(src, roots)
    require_inside_dir(dest_dir, roots)
    if os.path.islink(src):
        raise OpError('invalid', 'A link cannot be moved to another drive: move the file it points to.')
    if not os.path.lexists(src):
        raise OpError('changed', 'The file is not there any more: rescan first.')
    check_expect(src, req.get('expect_size'), req.get('expect_mtime'))
    if os.path.lexists(dest_dir) and not os.path.isdir(dest_dir):
        raise OpError('invalid', 'The target is not a folder.')
    if _norm(real_folder(dest_dir)) == _norm(os.path.realpath(os.path.dirname(src))):
        raise OpError('invalid', 'The file is already in that folder.')
    name = os.path.basename(src)
    if req.get('new_name'):
        name = check_name(req['new_name'], model_ext(name))
    mtime_ns = req.get('mtime_ns')
    if mtime_ns is not None and not _is_int(mtime_ns):
        raise OpError('invalid', 'bad file time')
    pairs, shared = _pairs_for(src, dest_dir, name)
    skipped = []
    if req.get('skip_existing_sides'):
        skipped = [os.path.basename(d) for _, d in pairs[1:] if os.path.lexists(d)]
        pairs = pairs[:1] + [(s, d) for s, d in pairs[1:] if os.path.basename(d) not in skipped]
    _targets_free(pairs)
    files = _file_list(pairs)
    total = sum(f['size'] for f in files)
    if free_bytes(dest_dir) < total + FREE_MARGIN:
        raise OpError('nospace', 'Not enough free space on the destination (the files plus 1 GiB are needed).')
    op_id = req.get('op_id')
    partials = [partial_path(dest_dir, os.path.basename(d), op_id) for _, d in pairs]
    taken = [os.path.basename(p) for p in partials if os.path.lexists(p)]
    if taken:
        raise OpError('exists', 'Files named like this copy are already there: %s. They were left alone.'
                      % ', '.join(taken))
    near = nearest_existing(dest_dir)
    for p, (_, d) in zip(partials, pairs):  # the partial's longer name must fit there too: asked of the file system
        try:
            os.lstat(os.path.join(near, os.path.basename(p)))
        except OSError as e:
            # Windows answers 123 (one name over 255), 206 or 3 (the whole path too long): `near` itself is there
            if e.errno == errno.ENAMETOOLONG or getattr(e, 'winerror', None) in (3, 123, 206):
                raise OpError('invalid', 'The name %s is too long to copy to another drive: rename it to something '
                                         'shorter first.' % os.path.basename(d))
    plan = {'files': files, 'target': pairs[0][1], 'shared': shared, 'partials': partials}
    if req.get('skip_existing_sides'):
        plan['skipped_sides'] = skipped
    if dry:
        return plan
    expected = req.get('sha256')
    if not _match(HEX64, expected):
        raise OpError('invalid', 'a copy needs an independent expected SHA-256')
    verify = req.get('verify')
    _verifier([s for s, _ in pairs], verify)  # exactly the files the user confirmed
    # each side file is hashed only while it is still the very file the user confirmed
    confirmed = None if verify is None else {v['name']: v for v in verify
                                             if isinstance(v, dict) and isinstance(v.get('name'), str)}
    if req.get('dest_must_exist'):
        if not _plain_dir(dest_dir):
            raise OpError('changed', 'The folder the copy goes to is not there any more: nothing was copied.')
        created = []
    else:
        created = makedirs_inside(dest_dir, roots, notify)
    staged, committed, results, sources, idents = [], [], {}, [], {}
    uncached = True
    try:
        # side files first (small; each with its own fresh hash pass), then the model
        order = list(range(1, len(pairs))) + [0]
        for i in order:
            s, d = pairs[i]
            if i == 0:
                sha, exp_size, exp_mtime = expected, req.get('expect_size'), req.get('expect_mtime')
            else:
                sha, st = sha256_file(s, cancel, progress, 'hash',
                                      want=None if confirmed is None else confirmed[os.path.basename(s)])
                exp_size, exp_mtime = st.st_size, st.st_mtime
            r = copy_verify(s, dest_dir, os.path.basename(d), partials[i], sha, exp_size, exp_mtime, cancel,
                            progress, commit=False, notify=notify)
            staged.append(i)
            idents[i] = r['ident']
            results[i] = sha
            sources.append(r['src'])
            uncached = uncached and r['uncached']
        if mtime_ns is not None:
            try:
                os.utime(partials[0], ns=(mtime_ns, mtime_ns))
            except (OSError, OverflowError, ValueError):
                pass  # a time this drive cannot hold: the copy keeps its source's
        _check_cancel(cancel)
        for i in order:  # the commit: no cancel from here on
            try:
                rename_noreplace(partials[i], pairs[i][1])
            except Exception as e:
                raise _rename_err(e, pairs[i][1])
            committed.append(i)
            if notify:
                notify('partial-removed', partials[i])
    except BaseException as e:
        notes = []
        for i in reversed(committed):  # an already renamed copy goes back to its partial name, then away
            try:
                rename_noreplace(pairs[i][1], partials[i])
                if notify:
                    notify('partial-created', partials[i], idents.get(i))
            except Exception:
                staged.remove(i)  # cannot take it back: a verified copy stays (the source is untouched)
                notes.append('a verified copy stays at %s' % pairs[i][1])
        for i in staged:
            try:
                remove_partial(partials[i], idents.get(i))  # only the very file this copy made
                if notify:
                    notify('partial-removed', partials[i])
            except (OSError, OpError) as err:
                notes.append('the partial copy %s could not be removed (%s)' % (partials[i], err))
        for d in remove_dirs(created, notify):
            notes.append('the folder %s could not be removed' % d)
        if notes:
            _add_note(e, 'Note: %s.' % '; '.join(notes))
        raise
    out = []
    for i, (s, d) in enumerate(pairs):
        st = os.stat(d)
        out.append({'from': s, 'path': d, 'size': st.st_size, 'mtime': st.st_mtime, 'sha256': results.get(i),
                    'model': i == 0})
    plan.update(path=pairs[0][1], size=out[0]['size'], mtime=out[0]['mtime'], real_path=resolved_path(pairs[0][1]),
                copied=out, sources=sources,
                created_dirs=created, uncached=uncached)
    return plan


def op_cleanup_dirs(req) -> dict:
    """os.rmdir folders a killed copy created (deepest first; only empty ones; each inside the allowed roots)."""
    allowed = _roots(req) + _roots(req, 'dest_roots')
    paths = req.get('paths') or []
    if not isinstance(paths, list):
        raise OpError('invalid', 'bad paths')
    ok = []
    for p in paths:
        p = check_path(p, 'That folder')
        require_inside_dir(os.path.dirname(p), allowed)
        if not _plain_dir(p):
            continue
        ok.append(p)
    ok.sort(key=lambda d: len(_norm(d).rstrip(os.sep).split(os.sep)))  # remove_dirs goes deepest first
    left = remove_dirs(ok)
    return {'left': left}


def op_hold_plan(req, side: str, progress=None) -> dict:
    """0.9.0 batch: the dry runs of many holds in one run (one agent start for a list of WSL files). Never moves
    anything: every request is planned with dry_run forced on, whatever it says. Each request is answered or refused
    on its own ({'ok': True, 'plan'} or {'ok': False, 'code', 'error'}); one refusal never stops the others. idents:
    paths (the kept copies of the batch) whose ident_of is wanted, each inside 'roots' (else None); a link or a path
    that is not there gives None. Progress after each request keeps the app's stall timer per file."""
    reqs = req.get('requests')
    if not isinstance(reqs, list):
        raise OpError('invalid', 'bad requests')
    paths = req.get('idents') or []
    if not isinstance(paths, list):
        raise OpError('invalid', 'bad idents')
    results = []
    listings: dict = {}
    for r in reqs:
        try:
            if not isinstance(r, dict) or r.get('op') != 'hold':
                raise OpError('invalid', 'bad request: not a hold')
            sub = dict(r, side=side, dry_run=True)
            sub.pop('verify', None)
            results.append({'ok': True, 'plan': run_op(sub, listings=listings)})
        except (OpError, OSError) as e:
            results.append({'ok': False, 'code': getattr(e, 'code', 'os'),
                            'error': getattr(e, 'message', None) or str(e)})
        except Exception as e:  # as the agent reports it for a run of its own: a bad request
            results.append({'ok': False, 'code': 'invalid', 'error': 'bad request: %s' % e})
        if progress is not None:
            progress(1, 'hold-plan')
    idents = {}
    allowed = _roots(req)
    for p in paths:
        if not isinstance(p, str):
            continue
        try:
            q = check_path(p, 'That file')
            require_inside(q, allowed)
            lst = os.lstat(q)
            idents[p] = None if stat.S_ISLNK(lst.st_mode) else ident_of(q)
        except (OpError, OSError, ValueError):
            idents[p] = None
    return {'results': results, 'idents': idents}


def run_op(req: dict, progress=None, cancel=None, notify=None, listings=None) -> dict:
    """Run one file operation. req['op'] is one of stat, rename, move, copy, hold, hold-plan, held-list, restore,
    empty, cleanup-partial, cleanup-dirs, free; req['dry_run'] plans it without changing anything (hold-plan is
    always a dry run). Raises OpError. listings: op_hold_plan's, see hold."""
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
            return op_copy(req, dry, progress, cancel, notify)
        if op == 'hold':
            return hold(req['path'], req.get('holding') or None, side, req.get('root_id') or '',
                        req.get('reason') or 'delete', req.get('sha256'), _roots(req),
                        _roots(req, 'all_roots') or _roots(req), req.get('expect_size'), req.get('expect_mtime'),
                        dry, req.get('verify'), req.get('nonce'), req.get('check_pending') is True,
                        listings if dry else None)
        if op == 'confirm-held':
            return confirm_held(req, side)
        if op == 'keeper-look':  # read only: the kept copy on its own side, for confirm-held on the other side
            path = check_path(req['path'], 'The kept copy')
            require_inside(path, _roots(req) + _roots(req, 'all_roots'))
            return keeper_look(path)
        if op == 'held-list':
            holdings = req.get('holdings')
            if not holdings:
                holdings = [req['holding']] if req.get('holding') else \
                    _candidate_holdings(_roots(req) + _roots(req, 'all_roots'))
            seen = {_norm(h) for h in holdings if isinstance(h, str)}
            also = []  # folders used before, whose drive may have no source any more; each folder once
            for h in req.get('also') or []:
                if isinstance(h, str) and _norm(h) not in seen:
                    seen.add(_norm(h))
                    also.append(h)
            return {'entries': held_list(list(holdings) + also, side)}
        if op == 'restore':
            return restore(req['holding'], side, req.get('id'), req.get('new_name') or '', _roots(req), dry,
                           req.get('verify'))
        if op == 'empty':
            ids = req.get('ids') or []
            if not isinstance(ids, list):
                raise OpError('invalid', 'bad ids')
            older = req.get('older_than')
            if older is not None and not _finite_time(older):
                raise OpError('invalid', 'bad older_than')
            holding = req['holding']  # a fault of the request itself refuses the whole operation
            # many ids in one run: each id is emptied and reported on its own, and one id's error (whatever it is)
            # never stops the others; progress after each id keeps the app's stall timer per entry
            results = []
            for eid in ids:
                try:
                    expect = (req.get('expect') or {}).get(eid) if isinstance(req.get('expect'), dict) else None
                    results.append(dict(empty(holding, side, eid, older, expect), ok=True))
                except (OpError, OSError) as e:
                    results.append({'id': eid, 'ok': False, 'code': getattr(e, 'code', 'os'),
                                    'error': getattr(e, 'message', None) or str(e)})
                except Exception as e:  # as the agent reports it for a run of its own: a bad request
                    results.append({'id': eid, 'ok': False, 'code': 'invalid', 'error': 'bad request: %s' % e})
                if progress is not None:
                    progress(1, 'empty')
            return {'results': results}
        if op == 'hold-plan':
            return op_hold_plan(req, side, progress)
        if op == 'cleanup-partial':
            path = check_path(req['path'], 'That file')
            require_inside(path, _roots(req) + _roots(req, 'dest_roots'))
            dev, ino, gen = req.get('dev'), req.get('ino'), req.get('gen')
            ident = None  # no identity (or a malformed one): remove_partial leaves the file alone
            if _is_int(dev) and _is_int(ino) and ('gen' not in req or _is_int(gen)):
                ident = (dev, ino, gen if 'gen' in req else None)  # gen absent: the file system keeps none
            return {'removed': remove_partial(path, ident)}
        if op == 'cleanup-dirs':
            return op_cleanup_dirs(req)
        if op == 'free':
            path = check_path(req['path'])
            require_inside_dir(path, _roots(req) + _roots(req, 'dest_roots') + _roots(req, 'all_roots'))
            return {'free': free_bytes(path)}
    except KeyError as e:
        raise OpError('invalid', 'missing %s' % e)
    raise OpError('invalid', 'unknown operation %r' % (op,))
