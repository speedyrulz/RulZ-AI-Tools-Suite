"""Datasets whose zip is in the user's Google Drive (docs/drive-to-rentals-contract.md, sections 6 and 13): made from a
dataset folder of this PC (save_dataset), or a zip of the user's own (add_zip). A rental downloads the zip from there.

The records are in datasets/.rulz_drive_zips.json, {"version": 1, "sources": {name: entry}}: a file of their own beside
hfzip.py's, so that an older version sees a plain folder. An entry is {"store": "drive", "uid", "path": "<name>.zip",
"size", "sha256", "encrypted", "save_cache", "packed"?: {"digest"}, "unzipped"?, "cache"?}. "packed" says that the zip
was made from the folder here: that folder is the user's own and is never deleted. Changes are made under a lock that
every program shares, and a name is in one of the two files only. The id of the file is in the library alone
(drivelib.py); no text of this module holds one.

The password is in hfzip.py's password file under "drive:<name>:". That of any other zip of the dataset is under
"drive:<name>:<uid>": a new one's until it is recorded, and a replaced one's until its file is gone, because a send may
still download that zip. _forget_left takes away what an ended program left of these.

What an ended program leaves: its zip in the work folder beside the library, deleted by the next save or sweep; and a
library item that is "uploading" or "unrecorded", with all that its record needs. _settle, at the start of every save
and sweep, asks Google about it and records it, or forgets it.

Errors: ValueError with a text that may be shown (hfzip.ZipRefused has a kind: "password", "disk", "zip"), and
rulz_drive.DriveError from Google. A cancel (a threading.Event) is always DriveError "cancelled". progress(text,
fraction) is that of hfzip.fetch_here.

Standard library at import time; pyzipper is needed for a zip with a password."""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import threading
import time
import zipfile
import zlib
from pathlib import Path

from . import drivelib, hfzip
from .hfzip import ZipRefused
from .train_queue import QueueLock, read_object

SOURCES_FILE = ".rulz_drive_zips.json"  # in the datasets folder, beside hfzip.SOURCES_FILE
WORK = "drive_zips"  # beside the library: the zip that is being made; and <WORK>.lock, held by the one save at a time
FOLDER = "Datasets"  # below the app's folder in Drive
KIND = "dataset"  # of the library's items
TEXT = {".txt", ".caption", ".json", ".jsonl", ".csv", ".tsv", ".md", ".toml", ".yaml", ".yml", ".xml"}  # deflated
BLOCK = 1024 * 1024

_UID = re.compile(r"[0-9a-f]{16}")
_locks: dict[str, QueueLock] = {}
_roots: dict[str, Path] = {}  # the datasets folders this program was asked about: uses()
_guard = threading.Lock()


class _Taken(ValueError):
    """The name of a dataset belongs to something else now: a finished upload will never be its zip."""


# ---------------------------------------------------------------- the record file

def _root(root) -> Path:
    root = hfzip._root(root)
    with _guard:
        _roots.setdefault(hfzip._path_key(root), root)
    return root


@contextlib.contextmanager
def _locked(root: Path):
    """The lock of the record file of this datasets folder. Taken before hfzip's locks, and never held during work."""
    path = root / SOURCES_FILE
    with _guard:
        lock = _locks.setdefault(hfzip._path_key(path), QueueLock(path.with_suffix(".lock"), strict=True))
    try:
        lock.__enter__()
    except OSError as e:
        raise ValueError(f"The datasets folder cannot be written ({e.strerror or type(e).__name__}).") from None
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def _usable(entry) -> bool:
    return (isinstance(entry, dict) and entry.get("store") == "drive" and isinstance(entry.get("uid"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256")))) and entry["sha256"][:16] == entry["uid"]
            and type(entry.get("size")) is int and entry["size"] > 0 and isinstance(entry.get("path"), str))


def _all_sources(root: Path) -> dict:
    """Every entry as the file has it. ValueError when that cannot be read: never "none" then."""
    with contextlib.suppress(OSError, ValueError):
        sources = read_object(root / SOURCES_FILE).get("sources") or {}
        if isinstance(sources, dict):
            return sources
    raise ValueError(f"{root / SOURCES_FILE} cannot be read, so it is not known which datasets use a file in Google "
                     "Drive.")


def _sources(root: Path, strict: bool = False) -> dict:
    """{name: entry} of the entries that can be used; {} (strict: ValueError) when the file cannot be read now."""
    data = _all_sources(root) if strict else hfzip._read(root / SOURCES_FILE).get("sources")
    return {n: e for n, e in data.items() if _usable(e)} if isinstance(data, dict) else {}


@contextlib.contextmanager
def _edit(root: Path):
    """All entries, those that cannot be used too, written back when the block ends without an error. The lock is the
    caller's."""
    path = root / SOURCES_FILE
    data = hfzip._for_write(path, tries=4).get("sources")
    sources = data if isinstance(data, dict) else {}
    yield sources
    for entry in sources.values():  # a password can never get in here
        if isinstance(entry, dict):
            entry.pop("password", None)
    try:
        hfzip._write(path, {"version": 1, "sources": sources})
    except OSError as e:
        raise ValueError(f"{path.name} cannot be written ({e.strerror or type(e).__name__}).") from None


def _missing(name: str) -> ValueError:
    return ValueError(f"There is no Google Drive zip called {name}.")


@contextlib.contextmanager
def _entry_of(name: str, root: Path):
    """One entry, to change under the lock."""
    with _locked(root), _edit(root) as sources:
        if not _usable(sources.get(name)):
            raise _missing(name)
        yield sources[name]


def _same_name(name: str, names) -> str | None:
    return next((n for n in names if n.casefold() == name.casefold()), None)


@contextlib.contextmanager
def not_in_drive(name: str, root: Path):
    """For hfzip.add_source: held while it takes a name, which no Google Drive zip can take meanwhile. ValueError when
    one has it."""
    with _locked(root):
        taken = _same_name(name, hfzip._for_write(root / SOURCES_FILE).get("sources") or {})
        if taken:
            raise ValueError(f"There is already a Google Drive zip dataset called {taken}.")
        yield


def _not_on_hugging_face(name: str, root: Path) -> None:
    with hfzip._lock:
        taken = _same_name(name, hfzip._sources_for_write(root))
    if taken:
        raise _Taken(f"The dataset {taken} comes from a Hugging Face zip, which it keeps.")


def _record(name: str, uid: str, item: dict, root: Path) -> None:
    """Make a library item the zip of its dataset, with its password; the zip it replaces keeps its own under its uid.
    _Taken when the name has got another zip since the save began; any other ValueError (a file that cannot be written
    now) may be mended later."""
    with _locked(root), hfzip._lock:
        _not_on_hugging_face(name, root)
        with _edit(root) as sources:
            other = _same_name(name, sources)
            old = sources.get(name) if _usable(sources.get(name)) else {}
            if other not in (None, name) or old.get("uid", "") not in (item.get("before", ""), uid):
                raise _Taken(f"The dataset {name} got another zip meanwhile. The new one stays in the list of "
                                 "Google Drive files.")
            entry = {"store": "drive", "uid": uid, "path": f"{name}.zip", "size": item["size"],
                     "sha256": item["sha256"], "encrypted": bool(item.get("encrypted")),
                     "save_cache": bool(old.get("save_cache"))}
            if item.get("digest"):
                entry["packed"] = {"digest": item["digest"]}
            if old.get("cache") and not item.get("new_key"):  # (a pack has the key of its dataset at that time)
                entry["cache"] = old["cache"]
            if old and old["uid"] != uid:
                _keep_password(name, old)  # (before the record changes: a program may end after any of these steps)
            sources[name] = entry
        with hfzip.edit_passwords() as passwords:
            password = passwords.get(_key(name, uid)) or passwords.get(_key(name))
            _forget_passwords(name, uid, passwords)
            if entry["encrypted"] and password:
                passwords[_key(name)] = password


# ---------------------------------------------------------------- passwords

def _key(name: str, uid: str = "") -> str:
    return hfzip.password_key("drive", name, uid)


def _forget_passwords(name: str, uid: str, passwords: dict) -> None:
    """That of the dataset's zip of now, in both places."""
    for key in (_key(name, uid), _key(name)):
        passwords.pop(key, None)


def _keep_password(name: str, entry: dict) -> None:
    """The password of a zip that is replaced now, under its uid too: a send may still need it."""
    with hfzip.edit_passwords() as passwords:
        password = _password_of(name, entry, passwords)
        if password:
            passwords[_key(name, entry["uid"])] = password


def left_passwords(library) -> list[str]:
    """The keys of passwords whose zip is neither in the library nor a dataset's any more; none while that cannot be
    read. (No name has a colon.)"""
    keys = [(key, key.split(":")) for key in hfzip._passwords()]
    mine = [(key, part[2]) for key, part in keys if len(part) == 3 and part[0] == "drive" and _UID.fullmatch(part[2])]
    if not mine or library.problem():
        return []
    items = library.items()
    try:
        return [key for key, uid in mine
                if uid not in items and not any(_users(uid, r) for r in _known_roots(library))]
    except ValueError:
        return []


def _forget_left(library) -> None:
    """Forget left_passwords. Within _alone, so that none waits for an upload that begins just now."""
    with contextlib.suppress(OSError, ValueError):  # (at the next one)
        left = left_passwords(library)
        if left:
            with hfzip.edit_passwords() as passwords:
                for key in left:
                    passwords.pop(key, None)


def _password_of(name: str, entry: dict, passwords: dict) -> str | None:
    value = passwords.get(_key(name, entry["uid"])) or passwords.get(_key(name))
    return value if entry.get("encrypted") and isinstance(value, str) and value else None


def password_for(name: str, root: Path | None = None, uid: str = "") -> str | None:
    """The saved password of that dataset's zip; None when there is none, or the zip has none. uid: the zip that is
    meant, for whoever knows it: when a newer one took its place, this is still the password of that very zip. Read it
    at the moment it is used; keep it nowhere."""
    entry = _sources(_root(root)).get(name)
    if uid and (entry or {}).get("uid") != uid:
        value = hfzip._passwords().get(_key(name, uid))
        return value if isinstance(value, str) and value else None
    return _password_of(name, entry, hfzip._passwords()) if entry else None


def set_password(name: str, password: str, root: Path | None = None) -> None:
    """Replace the saved password (an empty one forgets it). It does not change the zip."""
    root = _root(root)
    with _locked(root):
        entry = _sources(root).get(name)
        if entry is None:
            raise _missing(name)
        if password and not entry.get("encrypted"):
            raise ValueError(f"The zip of {name} has no password. Save the dataset again to give it one.")
        with hfzip.edit_passwords() as passwords:
            _forget_passwords(name, entry["uid"], passwords)
            if password:
                passwords[_key(name)] = password


def _stage_password(name: str, uid: str, password: str | None) -> None:
    """Keep (None: forget) the password of a zip that is not recorded yet."""
    with hfzip.edit_passwords() as passwords:
        passwords.pop(_key(name, uid), None)
        if password:
            passwords[_key(name, uid)] = password


# ---------------------------------------------------------------- reading

def _cache(info, name: str = "") -> dict | None:
    """A cache record as it may be kept, else None. path: the pack's name, as a send's plan wants one."""
    sha, size = (info.get("sha256"), info.get("size")) if isinstance(info, dict) else (None, None)
    if (not re.fullmatch(r"[0-9a-f]{64}", str(sha)) or info.get("uid") != sha[:16] or type(size) is not int
            or size <= 0):
        return None
    saved = info.get("saved")
    return {"store": "drive", "uid": info["uid"], "path": f"{name}{hfzip.CACHE_SUFFIX}", "sha256": sha, "size": size,
            "saved": saved if type(saved) in (int, float) else None}


def _view(name: str, entry: dict, root: Path, passwords: dict, digests: bool = True) -> dict:
    packed = isinstance(entry.get("packed"), dict)
    came = {"sha256": entry["sha256"], **entry["packed"]} if packed else entry.get("unzipped")
    row = hfzip._view(name, {**entry, "repo_type": "drive", "revision": "", "unzipped": came}, root, {}, digests)
    if digests and not came and (root / name).is_dir():
        # a folder that has nothing to do with the zip: what is trained on here is not what a rental would get
        row["changed_here"] = hfzip.folder_digest(root / name) != hashlib.sha1(b"").hexdigest()[:16]
    has = bool(_password_of(name, entry, passwords))
    encrypted = bool(entry.get("encrypted"))
    row.update(store="drive", uid=entry["uid"], encrypted=encrypted, packed=packed, has_password=has,
               missing_password=encrypted and not has, cache=_cache(entry.get("cache"), name))
    return row


def _row(name: str, root: Path) -> dict:
    entry = _sources(root).get(name)
    if entry is None:
        raise _missing(name)
    return _view(name, entry, root, hfzip._passwords(), digests=False)


def list_sources(root: Path | None = None, digests: bool = True, strict: bool = False) -> list[dict]:
    """Every dataset with a zip in Google Drive: the keys of hfzip.list_sources (repo_type "drive"; repo_id, revision,
    link and commit empty) and store ("drive"), uid, encrypted, packed (the zip was made from the folder here) and
    missing_password. here: the folder is there and is what the zip holds; changed_here: the folder is there and is
    not, so a send takes the folder. digests=False: no folder walk, as there. strict: ValueError when the records cannot
    be read, for a caller that would take "no such dataset" for an answer. No password and no file id."""
    root = _root(root)
    passwords = hfzip._passwords()
    return [_view(n, e, root, passwords, digests)
            for n, e in sorted(_sources(root, strict).items(), key=lambda kv: kv[0].casefold())]


def source_containing(path: str, root: Path | None = None) -> dict | None:
    """hfzip.source_containing for these datasets."""
    root = _root(root)
    name = hfzip.containing(_sources(root), path, root)
    return None if name is None else _row(name, root)


def _users(uid: str, root: Path) -> list[str]:
    """The datasets of one folder that use a file. ValueError when that cannot be read: never "none" then."""
    return [n for n, e in _all_sources(root).items() if isinstance(e, dict)
            and uid in (e.get("uid"), e["cache"].get("uid") if isinstance(e.get("cache"), dict) else None)]


def _known_roots(library) -> list[Path]:
    """The app's datasets folder, those this program was asked about, and those that files in the library were saved
    from (by another program, perhaps)."""
    _root(None)
    with _guard:
        roots = dict(_roots)
    for item in library.items(KIND).values():
        if isinstance(item.get("root"), str):
            roots.setdefault(hfzip._path_key(item["root"]), Path(item["root"]))
    return list(roots.values())


def uses(uid: str) -> list[str]:
    """The names of the datasets that use a file of the library, as their zip or their saved cache: in the app's
    datasets folder and every other one that is known (_known_roots). ValueError when that cannot be read, which does
    not mean that none does."""
    return sorted({name for root in _known_roots(drivelib.Library()) for name in _users(uid, root)})


# ---------------------------------------------------------------- small changes

def remove_source(name: str, root: Path | None = None, delete_folder: bool = False) -> bool:
    """Forget the dataset's zip and its password; a zip that it replaced keeps its own until that file is gone. The file
    in Drive stays, in the library's list. delete_folder: also delete datasets/<name>, only when it came out of the zip;
    never a folder that the zip was made from. Returns whether a folder was deleted."""
    root = _root(root)
    with _locked(root), hfzip._lock, hfzip.password_lock():
        hfzip._passwords_for_write()  # (a refusal leaves both files as they are)
        with _edit(root) as sources:
            if not _usable(sources.get(name)):
                raise _missing(name)
            entry = sources.pop(name)
        with hfzip.edit_passwords() as passwords:
            _forget_passwords(name, entry["uid"], passwords)
    folder = root / name
    if (delete_folder and entry.get("unzipped") and "packed" not in entry and folder.is_dir()
            and not folder.is_symlink()):
        shutil.rmtree(folder)
        return True
    return False


def set_save_cache(name: str, on: bool, root: Path | None = None) -> dict:
    """Turn "Save cache for reuse" on or off. Off keeps a pack that is saved. Returns the row, without a folder walk."""
    root = _root(root)
    with _entry_of(name, root) as entry:
        entry["save_cache"] = bool(on)
    return _row(name, root)


def set_cache(name: str, info: dict | None, root: Path | None = None) -> dict:
    """Record the cache pack in Drive of this dataset ({"uid", "sha256", "size", "saved"}; saved: now when it is not
    given), or forget it (None). Returns the row, without a folder walk."""
    root = _root(root)
    record = None if info is None else _cache(info)
    if info is not None and record is None:
        raise ValueError("That is not a saved cache record.")
    with _entry_of(name, root) as entry:
        entry.pop("cache", None)
        if record:
            del record["path"]
            entry["cache"] = {**record, "saved": record["saved"] or time.time()}
    return _row(name, root)


# ---------------------------------------------------------------- the zip

def _files(folder: Path) -> list[tuple[Path, str, int]]:
    """[(file, posix path below the folder, size)] of what folder_digest covers: hidden files and folders left out,
    linked folders not entered. ValueError for what cannot be read, or has a name the unpacking would refuse."""
    def fail(e):
        raise e

    rows = []
    try:
        for base, dirs, names in os.walk(folder, onerror=fail):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(names):
                if not name.startswith("."):
                    file = Path(base) / name
                    rows.append((file, file.relative_to(folder).as_posix(), file.stat().st_size))
    except OSError as e:
        raise ValueError(f"A file of the dataset cannot be read ({e.strerror or type(e).__name__}): "
                         f"{Path(e.filename or folder).name}") from None
    for _file, rel, _size in rows:
        try:
            ok = "/".join(hfzip.member_parts(rel, windows=False)) == rel and rel.encode("utf-8")
        except (ZipRefused, UnicodeEncodeError):
            ok = False
        if not ok:
            raise ValueError(f"A file's name cannot be used in a zip: {rel[:80]!a}. Rename it first.")
    return rows


def _blocks(file: Path, rel: str):
    """The bytes of a dataset's file. ValueError when it cannot be read: not taken for trouble with the zip."""
    try:
        with open(file, "rb") as f:
            while block := f.read(BLOCK):
                yield block
    except OSError as e:
        raise ValueError(f"A file of the dataset cannot be read ({e.strerror or type(e).__name__}): {rel}") from None


def _pack(files, name: str, password: str, target: Path, tell, stopped) -> dict[str, tuple[int, int]]:
    """Write the files into a new zip below one top folder <name>/; {member: (size, CRC-32)} of the bytes that were
    read. tell(bytes read so far)."""
    if password:
        import pyzipper

        zf = pyzipper.AESZipFile(target, "w", encryption=pyzipper.WZ_AES, encryption_kwargs={"nbits": 256},
                                 strict_timestamps=False)
        zf.setpassword(password.encode("utf-8"))
        info_of = zf.zipinfo_cls.from_file
    else:
        zf, info_of = zipfile.ZipFile(target, "w", strict_timestamps=False), zipfile.ZipInfo.from_file
    out, done = {}, 0
    with zf:
        for file, rel, _size in files:
            stopped()
            member = f"{name}/{rel}"
            try:
                info = info_of(file, member, strict_timestamps=False)
            except OSError as e:
                raise ValueError(f"A file of the dataset cannot be read ({e.strerror or type(e).__name__}): "
                                 f"{rel}") from None
            info.compress_type = zipfile.ZIP_DEFLATED if file.suffix.lower() in TEXT else zipfile.ZIP_STORED
            size = crc = 0
            with zf.open(info, "w", force_zip64=True) as sink:
                for block in _blocks(file, rel):
                    stopped()
                    sink.write(block)
                    size, crc, done = size + len(block), zlib.crc32(block, crc), done + len(block)
                    tell(done)
            out[member] = (size, crc)
    return out


def _read_back(path: Path, password: str, tell, stopped, only=None) -> dict[str, tuple[int, int]]:
    """Read a zip's members (only: these names) to their ends; {member: (size, CRC-32)} of the bytes that came out.
    ZipRefused for what the unpacking on a rental would refuse, a wrong password and damage."""
    pwd, out, done = password.encode("utf-8") if password else None, {}, 0
    try:
        with hfzip.open_zip(path) as zf:
            for info, _parts, is_dir in hfzip.plan_members(zf.infolist(), windows=False):
                if is_dir or only is not None and info.filename not in only:
                    continue
                stopped()
                size = crc = 0
                with zf.open(info, pwd=pwd) as source:
                    while block := source.read(BLOCK):
                        stopped()
                        size, crc, done = size + len(block), zlib.crc32(block, crc), done + len(block)
                        tell(done)
                if size != info.file_size:
                    raise ZipRefused("The zip is damaged (a file came out of another size).")
                out[info.filename] = (size, crc)
        return out
    except (ZipRefused, drivelib._rulz_drive().DriveError):
        raise
    except NotImplementedError:
        raise ZipRefused("The zip uses a compression or encryption this program cannot read.") from None
    except RuntimeError as e:
        if "password" in str(e).lower():
            raise ZipRefused("The password is wrong.", "password") from None
        raise ZipRefused("The zip could not be read.") from None
    except Exception as e:  # noqa: BLE001 - zipfile's and pyzipper's own errors, zlib's, the disk's
        if password and not isinstance(e, OSError):
            raise ZipRefused("The password is wrong, or the zip is damaged (its check failed).", "password") from None
        raise ZipRefused(f"The zip could not be read ({type(e).__name__}).") from None


def _sha256(path: Path, tell, stopped) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    try:
        with open(path, "rb") as f:
            while block := f.read(8 * BLOCK):
                stopped()
                digest.update(block)
                size += len(block)
                tell(size)
    except OSError as e:
        raise ValueError(f"The zip cannot be read ({e.strerror or type(e).__name__}).") from None
    return digest.hexdigest(), size


def _make_zip(name: str, folder: Path, files, password: str, target: Path, step, stopped) -> None:
    """The zip of a dataset folder, read back whole and compared with what was read from the folder."""
    total = sum(size for *_, size in files)
    free = shutil.disk_usage(target.parent).free
    if total + total // 50 + hfzip.DISK_MARGIN > free:
        raise ZipRefused(f"There is not enough disk for the zip in {target.parent}: {total / 1e9:.1f} GB are needed, "
                         f"{free / 1e9:.1f} GB are free.", "disk")
    try:
        wrote = _pack(files, name, password, target, step(f"Zipping {name}", total, 0.0, 0.3), stopped)
    except OSError as e:
        raise ZipRefused(f"The zip could not be written ({e.strerror or type(e).__name__}).", "disk") from None
    kind = hfzip.zip_encryption(target)
    if (_read_back(target, password, step(f"Checking the zip of {name}", total, 0.3, 0.4), stopped) != wrote
            or kind != ("aes" if password else "none")):
        raise ZipRefused("The new zip does not hold what is in the folder: nothing was uploaded. Try again.")


# ---------------------------------------------------------------- one save at a time

def _steps(progress):
    """step(text, total, from, to) -> tell(done): progress as a text with megabytes and a fraction of the whole."""
    def step(text, total, start, end):
        def tell(done, _total=None):
            share = min(1.0, done / total) if total else 1.0
            hfzip._report(progress, f"{text}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", start + (end - start) * share)

        tell(0)
        return tell

    return step


def _stopper(cancel):
    rd = drivelib._rulz_drive()
    return lambda: rd._stopped(cancel)


@contextlib.contextmanager
def _alone(library, progress=None, cancel=None, wait: bool = True):
    """The work folder, empty, for one save (or sweep) on this PC at a time: whoever has it knows that no upload of a
    dataset runs, so every unfinished one was left by a program that ended. wait=False: None when one runs. At the end
    the passwords of the zips that are gone by then are forgotten."""
    rd = drivelib._rulz_drive()
    lock, work = rd._Lock(library.path.with_name(f"{WORK}.lock"), 0.0), library.path.with_name(WORK)
    while True:
        rd._stopped(cancel)
        try:
            lock.__enter__()
            break
        except rd.DriveError as e:
            if e.kind != "rate":
                raise
        if not wait:
            yield None
            return
        hfzip._report(progress, "Waiting for another dataset that is being saved to Google Drive...", 0.0)
        time.sleep(0.2)
    try:
        why = library.problem()
        if why:  # said now, and not after an hour of zipping
            raise drivelib.LibraryError(why)
        if work.exists():
            hfzip._remove(work)
        try:
            work.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as e:
            raise ValueError(f"The zip's folder cannot be made ({e.strerror or type(e).__name__}).") from None
        yield work
    finally:
        try:
            _forget_left(library)
            if work.exists():
                hfzip._remove(work)
        finally:
            lock.__exit__(None, None, None)


def _settle(drive, library) -> None:
    """Finish what ended programs left (see the top). An upload that Google has whole becomes the dataset's zip when the
    name still has the zip it had when the save began, else it stays as a file no dataset uses. DriveError only when
    Google cannot answer now. Within _alone."""
    rd = drivelib._rulz_drive()
    for uid, item in library.items(KIND).items():
        name, root = item.get("dataset"), item.get("root")
        if item["state"] == "ready" and not item.get("unrecorded"):
            continue
        known = isinstance(name, str) and hfzip.name_error(name) is None and isinstance(root, str)
        try:
            found = rd.problem(item, drive.confirm([item["id"]])[item["id"]])
            if found == "unsure":
                continue  # (Google still works on it: at the next one)
            if not found and item.get("cancelled"):
                drive.remove(item["id"], item["name"], item["parent"])
                found = "missing"
            if found:
                library.drop(uid)
                if known and name not in _users(uid, Path(root)):
                    _stage_password(name, uid, None)
                continue
            if known and Path(root).is_dir():
                try:
                    _record(name, uid, item, Path(root))
                except _Taken:
                    _stage_password(name, uid, None)
                    library.update(uid, replaces=[])  # (it took no other's place)
                except ValueError:
                    continue  # (at the next one)
            library.update(uid, state="ready", unrecorded=False)
        except rd.DriveError as e:
            if e.waits:
                raise


def _begin(library, uid: str, about: dict) -> dict:
    """What the item of a new zip says beyond its file: for _record, _settle and _sweep. replaces: the files that this
    one takes the place of, and those that they did."""
    old = library.items()
    replaces = []
    for u in about.pop("old"):
        replaces += [u, *(_replaces(old[u]) if u in old else [])]
    if uid in old:
        replaces += _replaces(old[uid])
    for u, item in old.items():  # (the same bytes again: this one is no longer replaced by another)
        if uid in _replaces(item):
            library.update(u, replaces=[r for r in _replaces(item) if r != uid])
    return {**about, "replaces": [r for r in dict.fromkeys(replaces) if r != uid], "unrecorded": True,
            "cancelled": False}


def _replaces(item: dict) -> list[str]:
    rows = item.get("replaces")
    return [u for u in rows if isinstance(u, str) and _UID.fullmatch(u)] if isinstance(rows, list) else []


def _upload(path: Path, name: str, sha: str, size: int, about: dict, password: str, root: Path, *, drive, library,
            tell, cancel) -> None:
    """The zip into Drive, the library and the record of its dataset. Every state on the way is one that _settle can
    finish. A file that the library has already, and Google still has, is used as it is."""
    rd = drivelib._rulz_drive()
    uid = drivelib.uid_of(sha)
    about = _begin(library, uid, about)
    item = library.get(uid)
    there = False
    if item and item["state"] == "ready" and (item["kind"], item["sha256"]) == (KIND, sha):
        found = rd.problem(item, drive.confirm([item["id"]])[item["id"]])
        if found == "unsure":
            raise rd.DriveError("offline", "Google has not said the zip's checksum yet: try again.")
        there = not found
        if found:  # Google no longer has it so: it is uploaded again
            library.drop(uid)
            item = None
    _stage_password(name, uid, password)
    try:
        if there:
            library.update(uid, **about)
        else:
            entry = drive.put(path, f"{FOLDER}/{name}/{name}.zip", size=size, sha256=sha,
                              marks={"rulz": KIND, "uid": uid},
                              began=item if item and item["state"] == "uploading" else None,
                              pending=lambda record: library.add(KIND, record, "uploading", **about),
                              progress=tell, cancel=cancel)
            library.add(KIND, entry, "ready", **about)
    except BaseException as e:
        item = library.get(uid)
        if item is None and not library.problem():  # nothing was sent
            _stage_password(name, uid, None)
        elif item and item["state"] == "uploading" and isinstance(e, rd.DriveError) and e.kind == "cancelled":
            # its last bytes may have arrived all the same: said first, so that nobody records what was cancelled
            with contextlib.suppress(ValueError, rd.DriveError):
                library.update(uid, cancelled=True)
                _settle(drive, library)
        raise
    item = library.get(uid)
    if item is None:
        raise drivelib.LibraryError(drivelib.NOT_THERE)
    try:
        _record(name, uid, item, root)
    except _Taken:
        _stage_password(name, uid, None)
        library.update(uid, unrecorded=False, replaces=[])  # (it took no other's place)
        raise
    library.update(uid, unrecorded=False)


def save_dataset(name: str, password: str | None, *, drive, library, root: Path | None = None, progress=None,
                 cancel=None, in_use=None) -> dict:
    """Zip the folder datasets/<name>, check the zip, upload it to Google Drive and record it as the dataset's zip; the
    same again for a folder that changed ("Save again"). Returns the row of list_sources.

    password: a text protects the zip with AES-256, "" leaves it open, None keeps what the last zip had. The folder is
    only read. Until the new zip is recorded the old one stays the dataset's, whatever happens; its file in Drive is
    deleted by sweep, or here when in_use (see sweep) is given. The saved cache stays, except when the password
    changes: its pack has the old one."""
    root, name = _root(root), (name or "").strip()
    err = hfzip.name_error(name)
    if err:
        raise ValueError(f"Rename the dataset first. {err}")
    folder, stopped, step = root / name, _stopper(cancel), _steps(progress)

    def look() -> dict:
        """The entry of now ({}: none), after the checks that need no work."""
        if not root.is_dir() or name not in os.listdir(root) or not folder.is_dir():
            raise ValueError(f"There is no dataset folder called {name}.")
        _not_on_hugging_face(name, root)
        sources = hfzip._for_write(root / SOURCES_FILE).get("sources") or {}
        if _same_name(name, sources) not in (None, name):
            raise ValueError(f"There is already a Google Drive zip dataset called {_same_name(name, sources)}.")
        entry = sources.get(name) if _usable(sources.get(name)) else {}
        if entry and not (entry.get("packed") or entry.get("unzipped")):
            raise ValueError(f"{name} is the name of a zip in Google Drive that was not made from this folder. Rename "
                             "the folder, or remove that dataset first.")
        return entry

    with _locked(root):
        look()
    drive.token()  # (not connected: said at once)
    with _alone(library, progress, cancel) as work:
        with _locked(root):
            first = look()
        _settle(drive, library)
        with _locked(root):
            old = look()
        kept = password_for(name, root)
        if (old and old["uid"] != first.get("uid") and password in (None, kept or "")
                and (old.get("packed") or {}).get("digest") == hfzip.folder_digest(folder)):
            return _row(name, root)  # an earlier save of the same folder that only lacked its record
        if password is None:
            if old.get("encrypted") and not kept:
                raise ZipRefused(f"The password of {name} is not saved on this PC: enter it.", "password")
            password = kept or ""
        try:
            password.encode("utf-8")
        except UnicodeEncodeError:
            raise ZipRefused("That password cannot be used.", "password") from None
        if password:
            hfzip.ensure_pyzipper(progress)
        digest, files = hfzip.folder_digest(folder), _files(folder)
        if not files:
            raise ValueError(f"The dataset {name} has no files.")
        drive._need_room(sum(size for file, _, size in files if file.suffix.lower() not in TEXT), "this dataset")
        target = work / f"{name}.zip"
        _make_zip(name, folder, files, password, target, step, stopped)
        if hfzip.folder_digest(folder) != digest:
            raise ValueError(f"Files of {name} changed while it was zipped: nothing was uploaded. Try again.")
        sha, size = _sha256(target, lambda done: None, stopped)
        new_key = bool(old) and (password or None) != kept
        cache = _cache(old.get("cache")) if new_key else None
        about = {"dataset": name, "root": str(root.resolve()), "digest": digest, "encrypted": bool(password),
                 "before": old.get("uid", ""), "new_key": new_key,
                 "old": [u for u in (old.get("uid"), cache and cache["uid"]) if u]}
        _upload(target, name, sha, size, about, password, root, drive=drive, library=library,
                tell=step(f"Uploading {name}", size, 0.4, 1.0), cancel=cancel)
        if in_use is not None:
            with contextlib.suppress(ValueError, drivelib._rulz_drive().DriveError):
                _sweep(drive, library, in_use)
    return _view(name, _sources(root)[name], root, hfzip._passwords())


def add_zip(path, name: str, password: str, *, drive, library, root: Path | None = None, progress=None,
            cancel=None) -> dict:
    """Upload a .zip of this PC to Google Drive as the new dataset <name>, after a check that it can be unpacked with
    that password. The file is only read. The same zip under the same name again only takes the password. Returns the
    row of list_sources."""
    root, name, path, password = _root(root), (name or "").strip(), Path(path), password or ""
    err = hfzip.name_error(name)
    if err:
        raise ValueError(err)
    stopped, step = _stopper(cancel), _steps(progress)

    def look(sha: str = "") -> dict:
        _not_on_hugging_face(name, root)
        sources = hfzip._for_write(root / SOURCES_FILE).get("sources") or {}
        other = _same_name(name, sources)
        if other and (other != name or sha and (not _usable(sources[name]) or sources[name]["sha256"] != sha
                                                or sources[name].get("packed"))):
            raise ValueError(f"There is already a Google Drive zip dataset called {other}.")
        if not other and (root / name).exists():
            raise ValueError(f"There is already a dataset called {name}.")
        return sources[name] if other and sha else {}

    if path.suffix.lower() != ".zip" or not path.is_file():
        raise ValueError("Choose a .zip file of this PC.")
    drive.token()  # (not connected: said at once)
    if hfzip.is_7z(path):
        raise ZipRefused("That is a 7z archive with the name of a zip: only a zip can be used.")
    with _locked(root):
        look()
    kind = hfzip.zip_encryption(path)
    if kind != "none" and not password:
        raise ZipRefused("The zip is password-protected: enter its password.", "password")
    if kind == "none" and password:
        raise ZipRefused("The zip has no password: leave the password empty.", "password")
    if hfzip.needs_aes(path):
        hfzip.ensure_pyzipper(progress)
    with _alone(library, progress, cancel):
        _settle(drive, library)
        sha, size = _sha256(path, step(f"Reading {path.name}", os.path.getsize(path), 0.0, 0.1), stopped)
        with _locked(root):
            old = look(sha)
        _check_zip(path, password, kind, step, stopped)
        about = {"dataset": name, "root": str(root.resolve()), "digest": "", "encrypted": kind != "none",
                 "before": old.get("uid", ""), "new_key": False, "old": []}
        _upload(path, name, sha, size, about, password, root, drive=drive, library=library,
                tell=step(f"Uploading {name}", size, 0.3, 1.0), cancel=cancel)
    return _view(name, _sources(root)[name], root, hfzip._passwords())


def _check_zip(path: Path, password: str, kind: str, step, stopped) -> None:
    """Whether a rental can unpack the user's zip: allowed names, and every file read. Of ZipCrypto, which Python reads
    at 1 MB/s, only the smallest file."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [i for i, _parts, is_dir in hfzip.plan_members(zf.infolist(), windows=False) if not is_dir]
    except (OSError, zipfile.BadZipFile) as e:
        raise ZipRefused(f"The zip could not be read ({type(e).__name__}).") from None
    if not infos:
        raise ZipRefused("The zip has no files.")
    if hfzip.zip_encryption(path) != kind:
        raise ZipRefused("The zip changed while it was read: try again.")
    only = None
    if kind == "zipcrypto":
        locked = [i for i in infos if i.flag_bits & 1]
        smallest = min(locked, key=lambda i: (not i.file_size, i.file_size), default=None)
        only = {smallest.filename} if smallest else set()
    total = sum(i.file_size for i in infos if only is None or i.filename in only)
    _read_back(path, password, step(f"Checking {path.name}", total, 0.1, 0.3), stopped, only)


# ---------------------------------------------------------------- old files

def _sweep(drive, library, in_use) -> int:
    """sweep's second half. Within _alone."""
    rd, count, lent = drivelib._rulz_drive(), 0, None
    for uid, item in library.items(KIND).items():
        if item["state"] != "ready" or item.get("unrecorded") or not _replaces(item):
            continue
        if rd.problem(item, drive.confirm([item["id"]])[item["id"]]):
            continue  # (the new one is not there as it should be: then the old one stays)
        left = []
        for old in _replaces(item):
            row = library.get(old)
            if row is None:
                continue
            if lent is None:
                lent = {r["name"] for r in drive.lent()}
            if row["name"] in lent or any(_users(old, r) for r in _known_roots(library)) or in_use(old):
                left.append(old)
                continue
            try:
                drive.remove(row["id"], row["name"], row["parent"])
            except rd.DriveError as e:
                if e.waits:
                    raise
                left.append(old)  # (renamed or moved by the user: not ours to delete)
                continue
            library.drop(old)
            count += 1
        # what the deleted ones had replaced is in this list already: _begin
        library.update(uid, replaces=left)
    return count


def sweep(*, drive, library, in_use=None) -> int:
    """Finish what ended programs left, and delete the files in Drive that a newer save replaced; says how many.
    For the start of the app and now and then; nothing happens while a save runs.

    ValueError and DriveError as at the top, when a list cannot be read or Google cannot answer now.

    in_use(uid) says whether a send, a queued run or a saved draft may still fetch that file; None: nobody can say it,
    and none is deleted. A file that a dataset uses, or that is lent to a rental now, stays for a later sweep."""
    with _alone(library, wait=False) as work:
        if work is None:
            return 0
        _settle(drive, library)
        return _sweep(drive, library, in_use) if in_use is not None else 0
