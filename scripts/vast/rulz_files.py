#!/usr/bin/env python3
"""Getting one local file or folder onto a vast.ai instance (docs/vast-send-contract.md, section 5).

Three routes, all ending in models/sent/<sha256[:12]>/<name> (a folder: models/sent/<tree digest12>/<name>/) with a
record on the instance, so a file that is already there at its size is skipped:

- Straight upload over ssh, resumable: `file-state` says how many bytes of <name>.part are there, the rest goes in one
  connection (Remote.feed, a shell command: the agent's program already takes stdin), a dropped connection asks again
  and goes on, `file-done` checks size and sha256 and renames. Folders: files of 64 MB or more go the same way one by
  one, the rest by rulz_remote.send (staged), then `file-done --tree`.
- Hugging Face bucket: the PC uploads to the bucket, asks huggingface.co for the signed address WITHOUT following its
  redirect (the token stays on this PC), and gives only that short-lived address to the instance (`file-fetch`, on ssh
  stdin), which downloads it in ranges over 16 connections.
- Google Drive (docs/drive-to-rentals-contract.md, section 3): the same download from the address of a copy that is lent
  while it lasts (fetch_from_drive; rulz_drive.Drive.lend makes and deletes the copy).

Everything that talks to something takes its collaborator as an argument (remote, api, opener, sleep, sender) so the
tests need no ssh and no network. Nothing here puts a token or a signed address in a message, a file or a command
line. Standard library only; huggingface_hub is imported where it is used (a version with buckets is needed there)."""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rulz_remote as rr  # noqa: E402

BLOCK = 1024 * 1024  # bytes read of a file, and handed to ssh, at a time
PIECE = 64 * 1024 * 1024  # bytes of a file that must get through before the count of drops starts again
LARGE = 64 * 1024 * 1024  # files of this size or more of a folder go one by one
SENT = "models/sent"
BUCKET_PREFIX = "rulz-trainer"
FIRST_POLL = 0.5  # seconds before the first look at a download on the instance, doubled each time up to `poll`
MAX_FAILURES = 10  # consecutive dropped connections before a transfer gives up
BATCH_FILES = 20  # small files per staged send
BATCH_NAMES = 5000  # bytes of their names, quoted: they are in its shell command, and ssh cuts one at ~8190 characters
BATCH_BYTES = 64 * 1024 * 1024
BUCKET_BATCH_FILES = 16
HASH_BLOCK = 8 * 1024 * 1024
CACHE_EVERY = 5.0  # seconds between writes of filehash.json while a folder is hashed
CLOCK = time.monotonic  # for the hard end of a download from Google Drive (tests replace it)
HOST_SUFFIXES = (".huggingface.co", ".hf.co")  # and huggingface.co itself: the hosts a signed address may name
# Civitai's download bucket (Cloudflare R2), https only: where a Civitai model link's signed address points
# (rulztrainer.modellink.R2_HOST; the same pattern is in rulz_agent's FETCH_PROGRAM)
R2_HOST = re.compile(r"civitai-delivery-worker-[a-z0-9-]+\.[a-z0-9]+\.r2\.cloudflarestorage\.com")
BUCKET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_cache_lock = threading.Lock()


class FilesError(Exception):
    """A transfer that can't go on; the message is safe to show (no token, no address). kind: cancelled, ssh, checksum,
    local, remote, hf, expired, withheld (Google Drive kept refusing to hand out the file)."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind
        self.message = message  # what vastui.sentence() shows


class Cancelled(FilesError):
    def __init__(self, message: str = "Cancelled."):
        super().__init__(message, "cancelled")


class _Transient(Exception):
    """A call that did not get through (ssh dropped, hung, or an answer that was not one); asked again."""


# ---------------------------------------------------------------- names, digests

def scrub(text) -> str:
    """text without anything shaped like a token or an address."""
    text = re.sub(r"https?://\S+", "<address>", str(text))
    text = re.sub(r"hf_[A-Za-z0-9]{10,}", "<token>", text)
    return re.sub(r"(?i)bearer\s+\S+", "Bearer <token>", text)[:400]


def clean_name(name: str) -> str:
    """A basename safe on the instance: letters, digits and . _ + - only, no leading dot, at most 120 characters."""
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(name)).lstrip(".")[:120]
    return cleaned or "file"


def sent_dest(digest12: str, name: str) -> str:
    return f"{SENT}/{digest12}/{clean_name(name)}"


def check_dest(dest: str) -> str:
    """dest must be a canonical posix path below models/sent/<12 hex>/ (nothing may leave models/sent)."""
    parts = dest.split("/") if isinstance(dest, str) else []
    if (len(parts) < 4 or parts[:2] != ["models", "sent"] or not re.fullmatch(r"[0-9a-f]{12}", parts[2])
            or any(p in ("", ".", "..") for p in parts) or any(c in dest for c in "\\\0\n\r")):
        raise FilesError("Not a path below models/sent.", "local")
    return dest


def cache_path(home=None) -> Path:
    return (Path(home) if home else rr.STATE) / "filehash.json"


def _read_cache(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _check(cancel) -> None:
    if cancel is not None and cancel():
        raise Cancelled()


def _keep_digests(cache: Path, rows: dict) -> None:
    """Add rows to filehash.json."""
    with _cache_lock:
        _write_cache(cache, {**_read_cache(cache), **rows})


def digest(path, *, home=None, progress=None, cancel=None, known: dict | None = None,
           fresh: dict | None = None) -> str:
    """sha256 of a file, cached in filehash.json by (path, size, mtime_ns). progress(bytes done, size). For many files
    (tree_digest): known is filehash.json as read once, and a new row goes into fresh, which the caller writes."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError as e:
        raise FilesError(f"Cannot read {p.name}: {e.strerror or e}", "local") from e
    key = str(p.resolve())
    cache = cache_path(home)
    if known is None:
        with _cache_lock:
            known = _read_cache(cache)
    hit = known.get(key)
    if isinstance(hit, dict) and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns \
            and re.fullmatch(r"[0-9a-f]{64}", str(hit.get("sha256"))):
        if progress:
            progress(st.st_size, st.st_size)
        return hit["sha256"]
    h, done = hashlib.sha256(), 0
    try:
        with open(p, "rb") as f:
            while True:
                _check(cancel)
                block = f.read(HASH_BLOCK)
                if not block:
                    break
                h.update(block)
                done += len(block)
                if progress:
                    progress(done, st.st_size)
    except OSError as e:
        raise FilesError(f"Cannot read {p.name}: {e.strerror or e}", "local") from e
    if done != st.st_size or p.stat().st_mtime_ns != st.st_mtime_ns:
        raise FilesError(f"{p.name} changed while it was read.", "local")
    result = h.hexdigest()
    row = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": result}
    if fresh is None:
        _keep_digests(cache, {key: row})
    else:
        fresh[key] = row
    return result


def tree_files(path) -> list[dict]:
    """The files of a folder, [{"rel" (posix), "path", "size"}] by rel; hidden files and folders are left out."""
    root = Path(path)
    rows = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if name.startswith("."):
                continue
            f = Path(folder) / name
            try:
                rows.append({"rel": f.relative_to(root).as_posix(), "path": f, "size": f.stat().st_size})
            except OSError as e:
                raise FilesError(f"Cannot read {name}: {e.strerror or e}", "local") from e
    return sorted(rows, key=lambda r: r["rel"])


def tree_digest(path, *, home=None, progress=None, cancel=None) -> tuple[str, list[dict]]:
    """(digest of a folder: sha256 over its sorted "rel, size, sha256" lines, its files with "sha256" added).
    progress(bytes hashed so far, total bytes)."""
    files = tree_files(path)
    total, base = sum(f["size"] for f in files), 0
    lines = []
    cache, fresh, kept = cache_path(home), {}, time.monotonic()
    with _cache_lock:
        known = _read_cache(cache)
    try:
        for f in files:
            f["sha256"] = digest(f["path"], home=home, cancel=cancel, known=known, fresh=fresh,
                                 progress=(lambda d, t, b=base: progress(b + d, total)) if progress else None)
            base += f["size"]
            lines.append(f"{f['rel']}\t{f['size']}\t{f['sha256']}")
            if fresh and time.monotonic() - kept >= CACHE_EVERY:
                _keep_digests(cache, fresh)
                fresh, kept = {}, time.monotonic()
    finally:  # (a cancel or an unreadable file too: what was hashed is not hashed again)
        if fresh:
            _keep_digests(cache, fresh)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), files


def target_for(path, *, home=None, progress=None, cancel=None) -> dict:
    """What a file or folder becomes on the instance: {"kind": "file"|"folder", "name", "sha256" (a folder's: its tree
    digest), "d12", "dest", "size", "files": [{"rel", "path", "size", "sha256"}] (folders)}."""
    p = Path(path)
    if p.is_dir():
        sha, files = tree_digest(p, home=home, progress=progress, cancel=cancel)
        name = clean_name(p.name)
        return {"kind": "folder", "name": name, "sha256": sha, "d12": sha[:12], "dest": sent_dest(sha[:12], name),
                "size": sum(f["size"] for f in files), "files": files}
    if not p.is_file():
        raise FilesError(f"{p.name} was not found.", "local")
    sha = digest(p, home=home, progress=progress, cancel=cancel)
    name = clean_name(p.name)
    return {"kind": "file", "name": name, "sha256": sha, "d12": sha[:12], "dest": sent_dest(sha[:12], name),
            "size": p.stat().st_size, "files": []}


# ---------------------------------------------------------------- talking to the agent on the instance

def put_command(dest: str, offset: int) -> str:
    """The shell command for the rest of a file (its stdin): refused (exit 1) unless <dest>.part is exactly `offset`
    bytes long, else appended. In braces, so a failed `cd` of Remote.command never lets it run elsewhere."""
    check_dest(dest)
    return (f"{{ P={shlex.quote(dest + '.part')}; D={shlex.quote(posixpath.dirname(dest))}; "
            f"mkdir -p \"$D\" && {{ [ -e \"$P\" ] || : > \"$P\"; }} && "
            f"[ \"$(stat -c %s \"$P\")\" = {int(offset)} ] && cat >> \"$P\"; }}")


def agent_call(remote, *args: str, config: bytes | None = None, timeout=None) -> tuple[int, dict | list | None]:
    """The agent's command: (exit status, its JSON answer). A dropped or hung ssh and an answer that is no JSON are
    _Transient; a refusal ("[refused] ...") is a FilesError. A command that failed but said something in JSON (a
    checksum mismatch) is returned with its status. timeout (seconds): for a command rulz_remote.SHORT_COMMANDS does
    not name (None: Remote.agent's own rule)."""
    done = remote.agent(*args, config=config) if timeout is None else remote.agent(*args, config=config,
                                                                                    timeout=timeout)
    code = done.returncode
    out = (done.stdout or b"").decode("utf-8", "replace").strip()
    err = (done.stderr or b"").decode("utf-8", "replace").strip()
    if code in (rr.SSH_FAILED, rr.TIMED_OUT):
        raise _Transient(f"ssh to the instance failed ({args[0]})")
    try:
        data = json.loads(out) if out else None
    except ValueError:
        data = None
    if code == 0 and data is not None:
        return code, data
    if code != 0 and data is not None:
        return code, data
    if "[refused]" in err:
        raise FilesError(scrub(err.split("[refused]", 1)[1].strip()), "remote")
    raise _Transient(f"{args[0]} gave no usable answer")


class _Retry:
    """The consecutive-failure budget of one transfer: MAX_FAILURES drops in a row end it; ok() starts it again (a
    file: each PIECE that gets through; a folder: the first answer, then only fewer files missing than ever before,
    upload_tree)."""

    def __init__(self, sleep, cancel):
        self.failures, self.sleep, self.cancel = 0, sleep, cancel

    def failed(self, what: str) -> None:
        self.failures += 1
        if self.failures > MAX_FAILURES:
            raise FilesError(f"The instance could not be reached after {MAX_FAILURES} tries ({what}).", "ssh")
        _check(self.cancel)
        self.sleep(min(60, 2 ** self.failures))
        _check(self.cancel)

    def ok(self) -> None:
        self.failures = 0

    def ask(self, remote, *args: str, config: bytes | None = None, timeout=None):
        """agent_call until it gets through (an answer does not clear the count: the caller's ok() does)."""
        while True:
            _check(self.cancel)
            try:
                result = agent_call(remote, *args, config=config, timeout=timeout)
            except _Transient as e:
                self.failed(str(e))
                continue
            return result


def _answer(data, what: str) -> dict:
    """An agent's JSON answer that must be an object (a hostile or broken instance may send anything)."""
    if not isinstance(data, dict):
        raise FilesError(f"The instance's answer to {what} is not one this computer can use.", "remote")
    return data


def _file_state(data, size: int) -> tuple[bool, int]:
    """file-state's answer for one file of `size` bytes, checked: (done, bytes of the part there). done must be a
    true or false, have a whole number from 0 to size; anything else is the instance's fault (FilesError "remote")."""
    state = _answer(data, "file-state")
    done = state.get("done", False)
    if not isinstance(done, bool):
        raise FilesError("The instance's answer to file-state is not one this computer can use.", "remote")
    if done:
        return True, size
    have = state.get("have", 0)
    if have is None:
        have = 0
    if isinstance(have, bool) or not isinstance(have, int) or not 0 <= have <= size:
        raise FilesError(f"The instance says {scrub(repr(have))[:40]} bytes of a {size}-byte file are there, which "
                         "cannot be.", "remote")
    return False, have


def _tree_state(data, by_rel: dict) -> list[dict]:
    """file-state --tree's answer, checked: the files of the folder still missing there (names the folder does not
    hold are left out). done must be a true or false and missing a list of names."""
    state = _answer(data, "file-state --tree")
    missing = state.get("missing")
    if missing is None:
        missing = []
    if not isinstance(state.get("done", False), bool) or not isinstance(missing, list) or any(
            not isinstance(r, str) for r in missing):
        raise FilesError("The instance's answer to file-state --tree is not one this computer can use.", "remote")
    return [by_rel[r] for r in dict.fromkeys(missing) if r in by_rel]


def _too_much(sent: int, more: int, total: int, piece: int, what: str) -> None:
    """Refused before `more` bytes go up when that would take what went up already (`sent`) past twice the total and a
    piece: the instance keeps asking for the same bytes. Twice, because a copy that arrives changed is sent once more.
    In a file every byte handed to ssh counts, also those of a connection that dropped (a drop costs an honest line
    the 2 MB or so that were on their way). In a folder the copies that got through count; the drops are counted by
    _Retry: the first answer starts that count again, then only fewer files missing than ever before, at most once per
    file. A large file of a folder counts once here per time it is asked for, and upload_file caps its own bytes the
    same way."""
    if sent + more > 2 * total + piece:
        raise FilesError(f"{what}: the instance keeps asking for the same bytes, so the upload stopped "
                         f"({sent} bytes went up for {total}).", "remote")


# ---------------------------------------------------------------- straight upload

def _rest(path: Path, have: int, size: int, taken: list[int]):
    """The bytes of a file from `have` to `size`, a BLOCK at a time; taken[0] is how many of them ssh has taken."""
    try:
        with open(path, "rb") as f:
            f.seek(have)
            while have < size:
                data = f.read(min(BLOCK, size - have))
                if not data:
                    raise FilesError(f"{path.name} got shorter while it was sent.", "local")
                yield data
                have += len(data)
                taken[0] += len(data)
    except OSError as e:
        raise FilesError(f"Cannot read {path.name}: {e.strerror or e}", "local") from e


def upload_file(remote, path, dest: str | None = None, *, sha256: str | None = None, progress=None, cancel=None,
                sleep=time.sleep, home=None, piece: int = PIECE) -> dict:
    """Put one local file at models/sent/<sha12>/<name> (or `dest`, below models/sent) on the instance, resumable: all
    that is missing goes in one connection, and after a drop the instance is asked how much arrived. progress(bytes
    gone up, total) about twice a second (after a drop: the bytes there); cancel() is asked as often. Returns {"kind":
    "file", "dest", "size", "sha256", "skipped"}. FilesError: kind "ssh" after MAX_FAILURES drops without `piece` bytes
    more than ever before there, "checksum" when the copy there differs twice, "local" when the file can't be read or
    changes, "remote" when an answer of the instance can't be used or it keeps asking for the same bytes (about 2 x
    size + a piece go up at most), "cancelled"."""
    p = Path(path)
    if not p.is_file():
        raise FilesError(f"{p.name} was not found.", "local")
    st = p.stat()
    size = st.st_size
    sha = sha256 or digest(p, home=home, cancel=cancel)
    dest = check_dest(dest or sent_dest(sha[:12], p.name))
    retry = _Retry(sleep, cancel)
    sent = 0  # bytes handed to ssh

    def say(done: int) -> None:
        if progress:
            progress(done, size)

    for attempt in range(2):  # a checksum mismatch removes the part there: once more from the start
        _, state = retry.ask(remote, "file-state", dest, "--size", str(size))
        finished, have = _file_state(state, size)
        if finished:
            say(size)
            return {"kind": "file", "dest": dest, "size": size, "sha256": sha, "skipped": True}
        say(have)
        mark = have  # the drops are counted since this many bytes were there
        while have < size:
            _check(cancel)
            _too_much(sent, size - have, size, piece, p.name)
            taken = [0]

            def tick(at=have, taken=taken):
                _check(cancel)
                say(at + taken[0])
            code = remote.feed(put_command(dest, have), _rest(p, have, size, taken), tick)
            sent += taken[0]
            if code == 0 and taken[0] == size - have:
                have = size
                retry.ok()
                say(have)
                continue
            retry.failed("the file did not get through")  # the part there may hold some of it: ask how much
            _, state = retry.ask(remote, "file-state", dest, "--size", str(size))
            finished, have = _file_state(state, size)
            if finished:
                break
            if have >= mark + piece:
                retry.ok()
                mark = have
            say(have)
        while size == 0:  # nothing to send, but file-done needs the (empty) part to exist
            done = remote.run(put_command(dest, 0), data=b"", retry=False, timeout=rr.SHORT_CALL_TIMEOUT)
            if done.returncode == 0:
                break
            retry.failed("the empty part could not be made")
        now = p.stat()
        if now.st_size != size or now.st_mtime_ns != st.st_mtime_ns:
            raise FilesError(f"{p.name} changed while it was sent.", "local")
        code, answer = retry.ask(remote, "file-done", dest, "--size", str(size), "--sha256", sha)
        answer = _answer(answer, "file-done")
        if code == 0 and answer.get("state") == "done":
            say(size)
            return {"kind": "file", "dest": dest, "size": size, "sha256": sha, "skipped": False}
        if answer.get("state") != "mismatch":
            raise FilesError("The instance did not accept the file.", "remote")
    raise FilesError(f"{p.name} arrived changed twice (checksum differs).", "checksum")


def manifest_bytes(files: list[dict]) -> bytes:
    return json.dumps({"files": [[f["rel"], f["size"], f["sha256"]] for f in files]}).encode("utf-8")


def upload_tree(remote, path, *, progress=None, cancel=None, sleep=time.sleep, home=None, piece: int = PIECE,
                sender=None, large: int = LARGE, target: dict | None = None) -> dict:
    """Put a local folder at models/sent/<tree digest12>/<name>/ (hidden files and folders left out). Files of `large`
    bytes or more go through upload_file one by one; the rest through rulz_remote.send (staged, in batches by folder).
    A drop is asked about again (`file-state --tree` says which files are missing) up to MAX_FAILURES in a row: the
    first answer, then only fewer files missing than ever before, starts that count again. progress(bytes there,
    total). Returns {"kind": "folder", "dest", "size", "sha256" (tree digest), "files": count, "skipped"}.
    FilesError "remote" when an answer of the instance can't be used or it keeps asking for the same files (more than
    2 x the folder's size + a piece got through)."""
    sender = sender or rr.send
    plan = target or target_for(path, home=home, cancel=cancel)
    dest, files, total = plan["dest"], plan["files"], plan["size"]
    config = manifest_bytes(files)
    by_rel = {f["rel"]: f for f in files}
    retry = _Retry(sleep, cancel)
    skipped, clean_pass = True, False
    anomalies = 0
    sent = 0  # bytes of the folder that got through (a file asked for again counts again)
    fewest = None  # the fewest files the instance has said were missing

    def say(done: int) -> None:
        if progress:
            progress(min(done, total), total)

    while True:
        _, state = retry.ask(remote, "file-state", dest, "--tree", config=config)
        missing = _tree_state(state, by_rel)
        if fewest is None or len(missing) < fewest:
            # the first answer (the asks before it dropped, not the copies), then only real progress: fewer files
            # missing than ever before, so the drops so far were the connection's. Never a copy that got through: an
            # instance that says the files are missing again after every copy (one small copy through, the next
            # dropped, each pass) runs out of drops
            retry.ok()
        fewest = len(missing) if fewest is None else min(fewest, len(missing))
        there = total - sum(f["size"] for f in missing)
        say(there)
        if not missing:
            break
        skipped = False
        if clean_pass:  # a pass without a drop, and still files missing: something there is not taking them
            anomalies += 1
            if anomalies > 3:
                raise FilesError("The folder keeps coming up incomplete on the instance.", "remote")
        clean_pass = False
        for f in (f for f in missing if f["size"] >= large):
            _too_much(sent, f["size"], total, piece, posixpath.basename(dest))

            def sub(done, _t, base=there):
                say(base + done)
            upload_file(remote, f["path"], f"{dest}/{f['rel']}", sha256=f["sha256"], progress=sub, cancel=cancel,
                        sleep=sleep, home=home, piece=piece)
            sent += f["size"]
            there += f["size"]
            say(there)
        small = [f for f in missing if f["size"] < large]
        by_dir: dict[str, list[dict]] = {}
        for f in small:
            by_dir.setdefault(posixpath.dirname(f["rel"]), []).append(f)
        failed = False
        for folder, group in sorted(by_dir.items()):
            batch, batch_bytes, names = [], 0, 0
            for f in group + [None]:
                own = len(shlex.quote(posixpath.basename(f["rel"])).encode("utf-8")) + 1 if f is not None else 0
                if f is not None and len(batch) < BATCH_FILES and batch_bytes + f["size"] <= BATCH_BYTES \
                        and names + own <= BATCH_NAMES:
                    batch.append(f)
                    batch_bytes += f["size"]
                    names += own
                    continue
                if batch:
                    _check(cancel)
                    _too_much(sent, batch_bytes, total, piece, posixpath.basename(dest))
                    sent_before, counted = there, [0]

                    def sent_bytes(n, _files, before=sent_before, counted=counted, room=batch_bytes):
                        counted[0] += n
                        say(before + min(counted[0], room))

                    try:
                        sender(remote, [(b["path"], posixpath.basename(b["rel"])) for b in batch],
                               posixpath.join(dest, folder) if folder else dest, hidden=True, staged=True,
                               progress=sent_bytes)
                        sent += batch_bytes
                        there += batch_bytes
                        say(there)  # (the drop count is cleared only at the top of the pass: see there)
                    except SystemExit:  # the copy dropped; the next pass asks what arrived
                        retry.failed("a copy of small files did not get through")
                        failed = True
                        break
                batch, batch_bytes, names = ([f], f["size"], own) if f is not None else ([], 0, 0)
            if failed:
                break
        clean_pass = not failed
    _, answer = retry.ask(remote, "file-done", dest, "--tree", "--sha256", plan["sha256"], config=config)
    if _answer(answer, "file-done --tree").get("state") != "done":
        raise FilesError("A file of the folder arrived changed (checksum differs).", "checksum")
    say(total)
    return {"kind": "folder", "dest": dest, "size": total, "sha256": plan["sha256"], "files": len(files),
            "skipped": skipped}


# ---------------------------------------------------------------- Hugging Face

def hf_token() -> str | None:
    """HF_TOKEN, else the token huggingface_hub has saved (None when there is none). Stays on this PC."""
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if token:
        return token
    try:
        from huggingface_hub import get_token

        return get_token() or None
    except Exception:  # noqa: BLE001  (not installed, or no store)
        return None


def hf_api(token: str | None = None):
    """A huggingface_hub.HfApi that has buckets, else a FilesError saying what to install."""
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise FilesError("Buckets need huggingface_hub 1.0 or newer: pip install -U huggingface_hub", "hf") from e
    if not hasattr(HfApi, "create_bucket"):
        raise FilesError("This huggingface_hub has no bucket support: pip install -U 'huggingface_hub>=1.0'", "hf")
    return HfApi(token=token or hf_token())


def hf_login(token: str, *, login=None, api=None) -> dict:
    """Sign in with a token the user typed (huggingface_hub.login, saved by it). The caller clears its field at once;
    nothing here keeps the token. Returns {"ok": True, "user": name}."""
    token = (token or "").strip()
    if not token:
        raise FilesError("Paste a Hugging Face access token.", "hf")
    try:
        if login is None:
            from huggingface_hub import login as hf_login_fn

            login = hf_login_fn
        login(token=token, add_to_git_credential=False)
        who = (api or hf_api(token)).whoami(token=token)
    except FilesError:
        raise
    except Exception as e:  # noqa: BLE001
        raise FilesError("Hugging Face did not accept that token.", "hf") from e
    finally:
        token = ""
    return {"ok": True, "user": (who or {}).get("name") if isinstance(who, dict) else None}


def check_bucket_id(bucket_id: str) -> str:
    bucket_id = (bucket_id or "").strip()
    if not BUCKET_ID.match(bucket_id):
        raise FilesError("A bucket is named owner/name.", "hf")
    return bucket_id


def _not_found(e: Exception) -> bool:
    response = getattr(e, "response", None)
    return getattr(response, "status_code", None) == 404 or "NotFound" in type(e).__name__


def bucket_state(bucket_id: str, *, api=None) -> dict:
    """{"id", "exists", "private", "error"}: whether the bucket is there (error: why it could not be told)."""
    bucket_id = check_bucket_id(bucket_id)
    try:
        info = (api or hf_api()).bucket_info(bucket_id)
    except FilesError:
        raise
    except Exception as e:  # noqa: BLE001
        if _not_found(e):
            return {"id": bucket_id, "exists": False, "private": None, "error": None}
        return {"id": bucket_id, "exists": False, "private": None, "error": scrub(f"{type(e).__name__}: {e}")}
    return {"id": bucket_id, "exists": True, "private": getattr(info, "private", None), "error": None}


def buckets(*, api=None, namespace: str | None = None) -> list[dict]:
    """The account's buckets, [{"id", "private", "size"}]."""
    try:
        rows = list((api or hf_api()).list_buckets(namespace=namespace))
    except FilesError:
        raise
    except Exception as e:  # noqa: BLE001
        raise FilesError(scrub(f"Could not list the buckets ({type(e).__name__})."), "hf") from e
    return [{"id": getattr(r, "id", None) or getattr(r, "bucket_id", None), "private": getattr(r, "private", None),
             "size": getattr(r, "size", None)} for r in rows]


def create_bucket(bucket_id: str, private: bool = True, *, api=None) -> dict:
    bucket_id = check_bucket_id(bucket_id)
    try:
        (api or hf_api()).create_bucket(bucket_id, private=private, exist_ok=True)
    except FilesError:
        raise
    except Exception as e:  # noqa: BLE001
        raise FilesError(scrub(f"Could not create the bucket ({type(e).__name__})."), "hf") from e
    return {"id": bucket_id, "private": private}


def _bucket_sizes(api, bucket_id: str, prefix: str) -> dict[str, int]:
    """{bucket path: size} of what is under prefix there already."""
    try:
        return {getattr(e, "path", ""): getattr(e, "size", None) for e in api.list_bucket_tree(bucket_id, prefix=prefix,
                                                                                               recursive=True)
                if getattr(e, "size", None) is not None}
    except Exception as e:  # noqa: BLE001  (an empty or new bucket may answer 404 for a prefix)
        if _not_found(e):
            return {}
        raise FilesError(scrub(f"Could not look into the bucket ({type(e).__name__})."), "hf") from e


def upload_to_bucket(bucket_id: str, path, *, api=None, progress=None, cancel=None, home=None,
                     target: dict | None = None) -> dict:
    """Upload a file or folder to rulz-trainer/<sha12>/<name> of a bucket, skipping files already there at the same
    size. progress(bytes done, total) after each batch. Returns {"bucket", "kind", "root", "size", "sha256", "files":
    [{"rel", "bucket_path", "size", "sha256"}], "skipped"}: the manager gives these to fetch_from_bucket."""
    bucket_id = check_bucket_id(bucket_id)
    api = api or hf_api()
    plan = target or target_for(path, home=home, cancel=cancel)
    root = f"{BUCKET_PREFIX}/{plan['d12']}/{plan['name']}"
    if plan["kind"] == "file":
        items = [{"rel": "", "path": Path(path), "size": plan["size"], "sha256": plan["sha256"], "bucket_path": root}]
    else:
        items = [{"rel": f["rel"], "path": f["path"], "size": f["size"], "sha256": f["sha256"],
                  "bucket_path": f"{root}/{f['rel']}"} for f in plan["files"]]
    total = plan["size"]
    there = _bucket_sizes(api, bucket_id, f"{BUCKET_PREFIX}/{plan['d12']}/")
    todo = [i for i in items if there.get(i["bucket_path"]) != i["size"]]
    done = total - sum(i["size"] for i in todo)
    if progress:
        progress(done, total)
    batch: list[dict] = []
    for item in todo + [None]:
        if item is not None and len(batch) < BUCKET_BATCH_FILES:
            batch.append(item)
            continue
        if batch:
            _check(cancel)
            try:
                api.batch_bucket_files(bucket_id, add=[(str(b["path"]), b["bucket_path"]) for b in batch])
            except Exception as e:  # noqa: BLE001
                raise FilesError(scrub(f"The bucket upload failed ({type(e).__name__})."), "hf") from e
            done += sum(b["size"] for b in batch)
            if progress:
                progress(done, total)
        batch = [item] if item is not None else []
    return {"bucket": bucket_id, "kind": plan["kind"], "root": root, "size": total, "sha256": plan["sha256"],
            "files": [{k: i[k] for k in ("rel", "bucket_path", "size", "sha256")} for i in items], "skipped": not todo}


def host_allowed(url: str) -> bool:
    """https on huggingface.co, a subdomain of it, *.hf.co, or Civitai's R2 bucket (a model link's file)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host == "huggingface.co" or host.endswith(HOST_SUFFIXES)
                                        or bool(R2_HOST.fullmatch(host)))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _open_no_redirect(request, timeout=30):
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)


def signed_address(bucket_id: str, bucket_path: str, token: str | None, *, opener=None, host_ok=host_allowed) -> str:
    """The short-lived address huggingface.co redirects a bucket file's resolve URL to, asked for with the token and
    WITHOUT following the redirect: only the address is returned (and later sent to the instance), never the token."""
    url = f"https://huggingface.co/buckets/{bucket_id}/resolve/{urllib.parse.quote(bucket_path)}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        response = (opener or _open_no_redirect)(request, timeout=30)
    except urllib.error.HTTPError as e:
        where = e.headers.get("Location") if e.headers else None
        code = e.code
        e.close()
        if code in (301, 302, 303, 307, 308) and where:
            address = urllib.parse.urljoin(url, where)
            if not host_ok(address):
                raise FilesError("Hugging Face sent the file to a host that is not allowed.", "hf") from None
            return address
        if code in (401, 403):
            raise FilesError("Hugging Face refused the token for that bucket.", "hf") from None
        if code == 404:
            raise FilesError("That file is not in the bucket.", "hf") from None
        raise FilesError(f"Hugging Face answered HTTP {code}.", "hf") from None
    except (urllib.error.URLError, OSError) as e:
        raise FilesError(f"Hugging Face could not be reached ({type(e).__name__}).", "hf") from None
    try:
        response.close()
    except Exception:  # noqa: BLE001
        pass
    raise FilesError("Hugging Face answered with the file itself, not an address to fetch it from.", "hf")


def _bytes_there(state: dict, size: int) -> int:
    """The bytes a download's state says are there, for a progress bar: a whole number from 0 to size, whatever the
    instance sent."""
    done = state.get("done")
    return max(0, min(done, size)) if type(done) is int else 0


def fetch_signed(remote, address, dest: str, size: int, sha256: str, *, progress=None, cancel=None,
                 sleep=time.sleep, poll: float = 5.0, max_refresh: int = 8) -> dict:
    """Have the instance download one file into `dest` (below models/sent) from a signed address: address() asks for
    a fresh one (on this PC, with the token), it goes to `file-fetch` on ssh stdin, `fetch-state` is polled; an expired
    address (401/403 there) or an interrupted download gets a fresh address and goes on from the done ranges. A file
    Google Drive did not hand out ("withheld") does too, after a wait of 2, 4, 8 ... 60 s.
    progress(bytes, size). Returns {"dest", "size", "sha256"}. FilesError: kind "hf", "remote" (the download failed
    there: checksum, host), "ssh", "expired" or "withheld" after max_refresh fresh addresses, "cancelled"."""
    check_dest(dest)
    retry = _Retry(sleep, cancel)
    withheld, last = 0, False  # how often so far, and whether the last round ended so
    for _ in range(max_refresh + 1):
        if last:
            _check(cancel)
            sleep(min(60, 2 ** withheld))
            _check(cancel)
        config = json.dumps({"url": address(), "size": size, "sha256": sha256}).encode("utf-8")
        _, state = retry.ask(remote, "file-fetch", dest, config=config)
        config = b""
        pause = min(poll, FIRST_POLL)
        while True:
            state = _answer(state, "file-fetch")
            last = state.get("state") == "withheld"
            if last:
                withheld += 1
                break
            if state.get("state") == "done":
                if progress:
                    progress(size, size)
                return {"dest": dest, "size": size, "sha256": sha256}
            if state.get("state") in ("expired", "interrupted", "none"):
                break  # a fresh address, and the ranges already there are kept
            if state.get("state") == "failed":
                raise FilesError(scrub(state.get("error") or "The download on the instance failed."), "remote")
            retry.ok()  # a good answer: the next drops count from nothing again
            if progress:
                progress(_bytes_there(state, size), size)
            sleep(pause)
            pause = min(poll, pause * 2)
            _check(cancel)
            _, state = retry.ask(remote, "fetch-state", dest)
    if last:
        raise FilesError("Google Drive did not hand out the file. Its daily limit for a shared file is a likely "
                         "reason: try again later.", "withheld")
    raise FilesError("The download kept expiring: try again.", "expired")


def fetch_from_bucket(remote, bucket_id: str, bucket_path: str, dest: str, size: int, sha256: str, *,
                      token: str | None = None, opener=None, progress=None, cancel=None, sleep=time.sleep,
                      poll: float = 5.0, max_refresh: int = 8, host_ok=host_allowed) -> dict:
    """Have the instance download one bucket file into `dest` (below models/sent): fetch_signed with the bucket file's
    signed address."""
    bucket_id = check_bucket_id(bucket_id)
    check_dest(dest)
    token = token if token is not None else hf_token()
    return fetch_signed(remote, lambda: signed_address(bucket_id, bucket_path, token, opener=opener, host_ok=host_ok),
                        dest, size, sha256, progress=progress, cancel=cancel, sleep=sleep, poll=poll,
                        max_refresh=max_refresh)


# ---------------------------------------------------------------- a file of a Hugging Face repository (hf_zip datasets)

REPO_TYPES = ("dataset", "model")


def repo_url(repo_type: str, repo_id: str, revision: str, path: str) -> str:
    """https://huggingface.co/{datasets/}<repo>/resolve/<revision>/<path> (as rulztrainer.hfzip.resolve_url)."""
    if repo_type not in REPO_TYPES or not BUCKET_ID.match(repo_id or "") or not path or not revision:
        raise FilesError("Not a Hugging Face repository file.", "hf")
    prefix = "datasets/" if repo_type == "dataset" else ""
    return (f"https://huggingface.co/{prefix}{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/"
            f"{urllib.parse.quote(path, safe='/')}")


def cdn_allowed(url: str) -> bool:
    """A signed address a repository file may come from: https on *.hf.co or a subdomain of huggingface.co, never
    huggingface.co itself (a file that is not stored with LFS/Xet is served there, behind the token)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and host.endswith(HOST_SUFFIXES)


def repo_signed_address(repo_type: str, repo_id: str, commit: str, path: str, token: str | None, *, opener=None,
                        sha256: str | None = None, refused: bool = False) -> str:
    """The short-lived CDN address huggingface.co redirects a repository file's resolve URL to (HEAD with the token,
    the redirect NOT followed; only the address is returned and later given to the instance, never the token).
    Refused: a relative redirect (a file not on LFS/Xet, or anything else served by huggingface.co itself), a host that
    is not a Hugging Face CDN, and an X-Linked-ETag that is not `sha256` when one is given. A token refused with 401 is
    left out of one more try (`refused`): an expired login is refused for a public repository too."""
    url = repo_url(repo_type, repo_id, commit, path)
    request = urllib.request.Request(url, method="HEAD",
                                     headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        response = (opener or _open_no_redirect)(request, timeout=30)
    except urllib.error.HTTPError as e:
        where = (e.headers.get("Location") if e.headers else None) or ""
        linked = ((e.headers.get("X-Linked-ETag") if e.headers else None) or "").strip().strip('"').lower()
        code = e.code
        e.close()
        if code in (301, 302, 303, 307, 308) and where:
            if not urllib.parse.urlsplit(where).scheme:
                raise FilesError("That zip is not stored with Git LFS/Xet on Hugging Face (or the repository moved): "
                                 "upload it with the Hub's upload and check the dataset again.", "hf") from None
            if not cdn_allowed(where):
                raise FilesError("Hugging Face sent the file to a host that is not allowed.", "hf") from None
            if sha256 and linked and linked != sha256.lower():
                raise FilesError("The zip on Hugging Face is not the one that was checked: check the dataset again.",
                                 "hf") from None
            return where
        if code == 401 and token:
            return repo_signed_address(repo_type, repo_id, commit, path, None, opener=opener, sha256=sha256,
                                       refused=True)
        if code == 401 and refused:
            raise FilesError("Hugging Face refused access to that repository: the saved login is expired, revoked or "
                             "cannot read it. Sign in again with a token that can read it.", "hf") from None
        if code in (401, 403):
            raise FilesError("Hugging Face refused access to that repository: sign in with a token that can read "
                             "it.", "hf") from None
        if code == 404:
            raise FilesError("That zip is no longer in the repository at the checked commit: check the dataset "
                             "again.", "hf") from None
        raise FilesError(f"Hugging Face answered HTTP {code}.", "hf") from None
    except (urllib.error.URLError, OSError) as e:
        raise FilesError(f"Hugging Face could not be reached ({type(e).__name__}).", "hf") from None
    try:
        response.close()
    except Exception:  # noqa: BLE001
        pass
    raise FilesError("Hugging Face answered with the file itself, not an address to fetch it from: the zip is not "
                     "stored with Git LFS/Xet.", "hf")


def zip_dest(source: dict) -> str:
    """Where an hf_zip dataset's zip lands on the instance: models/sent/<sha256[:12]>/<cleaned file name>."""
    sha = str(source.get("sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise FilesError("The zip has no checked sha256: check the dataset again.", "hf")
    return check_dest(sent_dest(sha[:12], posixpath.basename(str(source.get("path") or "")) or "dataset.zip"))


def fetch_from_repo(remote, source: dict, dest: str, *, token: str | None = None, opener=None, progress=None,
                    cancel=None, sleep=time.sleep, poll: float = 5.0, max_refresh: int = 8) -> dict:
    """The instance downloads a repository file (an hf_zip dataset's zip: source = {repo_type, repo_id, path, commit,
    sha256, size}) into dest, pinned to the checked commit: fetch_signed with repo_signed_address. A source in Google
    Drive is refused: fetch_zip is its way."""
    if source.get("store") == "drive":
        raise FilesError("That zip is in Google Drive, not on Hugging Face.", "local")
    check_dest(dest)
    if not re.fullmatch(r"[0-9a-f]{40}", str(source.get("commit") or "")):
        raise FilesError("The zip has no checked commit: check the dataset again.", "hf")
    token = token if token is not None else hf_token()
    sha, size = str(source["sha256"]).lower(), int(source["size"])
    return fetch_signed(remote, lambda: repo_signed_address(source["repo_type"], source["repo_id"], source["commit"],
                                                            source["path"], token, opener=opener, sha256=sha),
                        dest, size, sha, progress=progress, cancel=cancel, sleep=sleep, poll=poll,
                        max_refresh=max_refresh)


# ---------------------------------------------------------------- a file kept in Google Drive

DRIVE_LATE = ("The instance did not finish the download from Google Drive in time, so the file is no longer lent to "
              "it. What has arrived stays there: try again.")
# what the instance's program may say of a failed download, and what this PC says then: its own text is never repeated,
# because it knows the copy's id and may write it into anything
DRIVE_FAILURES = (("No space left", "the instance's disk is full"),
                  ("The checksum differs", "what arrived is not the file (its checksum differs)"),
                  ("The file there is", "the file has another size than it should"),
                  ("HTTP error", "Google kept answering with an error"))


def _drive_failure(message: str) -> str:
    why = next((said for word, said in DRIVE_FAILURES if word in message), "")
    return f"The instance could not download the file from Google Drive{': ' + why if why else ''}."


def _fetched(retry: _Retry, remote, dest: str, size: int) -> bool:
    """The instance says the file is there whole already. A fetch-state of "done" alone may be that of an old download
    whose file was deleted there since: file-state looks at the file, its size and its sent record."""
    _, state = retry.ask(remote, "fetch-state", dest)
    state = _answer(state, "fetch-state")
    if state.get("state") != "done" or state.get("size") != size:
        return False
    _, state = retry.ask(remote, "file-state", dest, "--size", str(size))
    return _answer(state, "file-state").get("done") is True


def fetch_from_drive(remote, drive, entry: dict, dest: str, *, progress=None, cancel=None, sleep=time.sleep,
                     poll: float = 5.0, max_refresh: int = 8) -> dict:
    """The instance downloads a file this app keeps in Google Drive (entry: {"id", "name", "parent", "size", "sha256"})
    into dest: fetch_signed with the addresses of a copy that is lent (drive.lend) until this returns or raises, in any
    way. A file that is there already is not lent at all. It ends at rulz_drive.lend_seconds(size) at the latest,
    whatever the instance says; what has arrived stays there for the next call. cancel() is asked as everywhere here.
    FilesError: kind "withheld" (Google kept refusing), "expired" (the end was reached, or the download kept stopping),
    else as fetch_signed. A rulz_drive.DriveError goes through as it is: the caller asks its `waits`."""
    import rulz_drive

    check_dest(dest)
    size, sha = entry.get("size"), str(entry.get("sha256") or "").lower()
    if type(size) is not int or size < 0 or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise FilesError("The file in Google Drive has no checked size or sha256.", "local")
    seconds = rulz_drive.lend_seconds(size)
    end = CLOCK() + seconds

    def over() -> bool:  # looked at wherever a cancel is: before and after every wait, before every question
        if CLOCK() >= end:
            raise FilesError(DRIVE_LATE, "expired")
        return cancel is not None and cancel()

    def nap(wait: float) -> None:
        sleep(min(wait, max(0.1, end - CLOCK())))

    def address(lent) -> str:
        _check(over)  # (after the end this would lend another copy)
        try:
            url = lent()
        except rulz_drive.DriveError as e:
            if e.kind != "expired":
                raise
            raise FilesError(DRIVE_LATE, "expired") from None  # the end came while Google was asked
        if not rulz_drive.lent_address_ok(url):
            raise FilesError("The address of the file in Google Drive cannot be used.", "local")
        return url

    try:
        if _fetched(_Retry(nap, over), remote, dest, size):
            if progress:
                progress(size, size)
            return {"dest": dest, "size": size, "sha256": sha}
        _check(over)
        with drive.lend(entry, seconds) as lent:
            return fetch_signed(remote, lambda: address(lent), dest, size, sha, progress=progress, cancel=over,
                                sleep=nap, poll=poll, max_refresh=max_refresh)
    except FilesError as e:
        if e.kind != "remote":
            raise
        raise FilesError(_drive_failure(e.message), "remote") from None


def fetch_zip(remote, source: dict, dest: str, *, drive=None, entry_of=None, token: str | None = None, opener=None,
              progress=None, cancel=None, sleep=time.sleep, poll: float = 5.0, max_refresh: int = 8) -> dict:
    """The instance downloads a dataset's zip or its saved cache, from where source["store"] says it is: "drive" with
    fetch_from_drive (drive: the rulz_drive.Drive; entry_of(uid): the library's entry of the file), else Hugging Face
    with fetch_from_repo. The entry must be the file the source names, by size and sha256."""
    ways = {"progress": progress, "cancel": cancel, "sleep": sleep, "poll": poll, "max_refresh": max_refresh}
    if source.get("store") != "drive":
        return fetch_from_repo(remote, source, dest, token=token, opener=opener, **ways)
    if drive is None or entry_of is None:
        raise FilesError("That zip is in Google Drive, which cannot be reached from here.", "local")
    try:
        entry = entry_of(source.get("uid"))
    except ValueError as e:  # drivelib.LibraryError: its text may be shown
        raise FilesError(scrub(e), "local") from None
    if not isinstance(entry, dict):
        raise FilesError("That zip is not in this app's list of Google Drive files any more.", "local")
    if (entry.get("sha256"), entry.get("size")) != (str(source.get("sha256") or "").lower(), source.get("size")):
        raise FilesError("The zip in Google Drive is not the one that was checked: check the dataset again.", "local")
    return fetch_from_drive(remote, drive, entry, dest, **ways)


# ---------------------------------------------------------------- a model link's file

def _link_signed(source: dict) -> str:
    """modellink.signed_address on this PC (with its tokens), its refusals as FilesError kind "hf"."""
    try:
        app = str(HERE.parents[1])
        if app not in sys.path:
            sys.path.insert(0, app)
        from rulztrainer import modellink
    except ImportError as e:
        raise FilesError(f"The model link module could not be loaded ({type(e).__name__}).", "local") from None
    try:
        address = modellink.signed_address(source)
    except ValueError as e:
        raise FilesError(scrub(modellink.scrub(e)), "hf") from None
    if not modellink.host_ok(source, address) or not host_allowed(address):
        raise FilesError("The model's download address is on a host that is not allowed.", "hf")
    return address


def fetch_from_link(remote, source: dict, dest: str, *, signed=None, progress=None, cancel=None, sleep=time.sleep,
                    poll: float = 5.0, max_refresh: int = 8) -> dict:
    """The instance downloads a model link's file (a plan's files entry of kind "link": source = {kind, link, name,
    size, sha256, ...}) into dest: fetch_signed, each address from signed(source) (default: this PC asks Hugging Face
    or Civitai with its token, rulztrainer.modellink.signed_address). Only the short-lived address reaches the
    instance; it never HEADs it (file-fetch reads ranges with GET). A file already there with its record: done at
    once (file-fetch answers so)."""
    check_dest(dest)
    sha = str(source.get("sha256") or "").lower()
    size = source.get("size")
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or not isinstance(size, int) or size <= 0:
        raise FilesError("The model link has no checked size or sha256: check it again.", "hf")
    signed = signed or _link_signed
    return fetch_signed(remote, lambda: signed(source), dest, size, sha, progress=progress, cancel=cancel,
                        sleep=sleep, poll=poll, max_refresh=max_refresh)


def unzip_on_instance(remote, zip_rel: str, name: str, mark: str, password: str | None, *, progress=None,
                      cancel=None, sleep=time.sleep, poll: float = 5.0, restarts: int = 3, note=None) -> dict:
    """The instance unpacks models/sent/<..>/<zip> into datasets/<name> (`dataset-unzip`, detached, its password in
    the sent config on ssh stdin: never on a command line or on disk) and writes the mark there; `unzip-state` is
    polled. An unzip that was interrupted (the instance restarted) is started again. progress(bytes, total).
    note(text): the instance's own word on the unpacking while it runs (an old ZipCrypto zip that Python decrypts at
    about 1 MB/s says so, with an estimate), called when it changes. Returns
    the final state. FilesError: kind "password" (wrong password: asking again will not help), "remote" (a bad zip, no
    disk, a refusal), "ssh", "cancelled". A cancel also stops the unpacking there (stop_unzip, best effort: the zip
    stays for a later Send). The password is dropped here once it was handed over."""
    check_dest(zip_rel)
    retry = _Retry(sleep, cancel)
    told = ""
    try:
        for _ in range(restarts + 1):
            config = json.dumps({"password": password or "", "mark": mark}).encode("utf-8")
            _, state = retry.ask(remote, "dataset-unzip", "--zip", zip_rel, "--name", name, config=config)
            config = b""
            while True:
                st = state.get("state") if isinstance(state, dict) else None
                if st == "done":
                    password = None
                    if progress:
                        total = int(state.get("size") or 0)
                        progress(total, total)
                    return state
                if st == "failed":
                    password = None
                    kind = "password" if state.get("kind") == "password" else "remote"
                    raise FilesError(scrub(state.get("error") or "Unpacking the zip on the instance failed."), kind)
                if st in ("interrupted", "none"):
                    break
                retry.ok()  # a good answer: the next drops count from nothing again
                said = scrub(state.get("note") or "")[:300] if isinstance(state.get("note"), str) else ""
                if note and said != told:
                    told = said
                    note(said)
                if progress:
                    progress(int(state.get("done") or 0), int(state.get("size") or 0))
                sleep(poll)
                _check(cancel)
                _, state = retry.ask(remote, "unzip-state", "--name", name)
        password = None
        raise FilesError("Unpacking the zip on the instance kept stopping: try again.", "remote")
    except Cancelled:
        password = None
        stop_unzip(remote, name)  # the detached child there would go on and publish the dataset after all
        raise


def stop_unzip(remote, name: str) -> dict | None:
    """Best effort, once: `unzip-stop` kills the instance's unpacking of datasets/<name> and removes its stage folders
    (the zip stays there for a later Send). Never raises: a cancel must not end in a second error. Its answer, or None."""
    try:
        return agent_call(remote, "unzip-stop", "--name", name)[1]
    except Exception:  # noqa: BLE001  (ssh down, an older agent without the command)
        return None


def fetch_tree_from_bucket(remote, upload: dict, dest: str, *, token: str | None = None, opener=None, progress=None,
                           cancel=None, sleep=time.sleep, poll: float = 5.0, host_ok=host_allowed) -> dict:
    """The instance downloads a folder uploaded with upload_to_bucket (its result is `upload`) into `dest`: every file
    through fetch_from_bucket, then `file-done --tree`. progress(bytes, total)."""
    check_dest(dest)
    files, total = upload["files"], upload["size"]
    retry = _Retry(sleep, cancel)
    done = 0
    for f in files:
        def sub(d, _s, base=done):
            if progress:
                progress(base + d, total)
        fetch_from_bucket(remote, upload["bucket"], f["bucket_path"], f"{dest}/{f['rel']}", f["size"], f["sha256"],
                          token=token, opener=opener, progress=sub, cancel=cancel, sleep=sleep, poll=poll,
                          host_ok=host_ok)
        done += f["size"]
    manifest = manifest_bytes([{"rel": f["rel"], "size": f["size"], "sha256": f["sha256"]} for f in files])
    _, answer = retry.ask(remote, "file-done", dest, "--tree", "--sha256", upload["sha256"], config=manifest)
    if answer.get("state") != "done":
        raise FilesError("A file of the folder arrived changed (checksum differs).", "checksum")
    if progress:
        progress(total, total)
    return {"dest": dest, "size": total, "sha256": upload["sha256"]}


# ---------------------------------------------------------------- saved dataset caches (contract section 13)

SHORT = rr.SHORT_CALL_TIMEOUT  # cache-pack (only starts its child), cache-pack-state, cache-state: quick answers
PLACE_TIMEOUT = 1800  # cache-place hashes the dataset's pictures in the call (tens of seconds for GBs)
PACK_REL = re.compile(r"output/_cachepack/[A-Za-z0-9][A-Za-z0-9 _.-]{0,120}\.rulzcache\.zip")
PULL_BLOCK = 1024 * 1024


def _hfzip():
    """rulztrainer.hfzip (the app's own folder on the path, as _link_signed)."""
    app = str(HERE.parents[1])
    if app not in sys.path:
        sys.path.insert(0, app)
    from rulztrainer import hfzip
    return hfzip


def _pack_done(state: dict) -> dict:
    """cache-pack-state's done answer, checked: the pack's place (output/_cachepack/<file>.rulzcache.zip, nothing
    else), its size and sha256. A hostile or broken instance cannot name another file."""
    rel, size, sha = state.get("path"), state.get("bytes"), state.get("sha256")
    if (not isinstance(rel, str) or not PACK_REL.fullmatch(rel) or isinstance(size, bool) or not isinstance(size, int)
            or size <= 0 or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha)):
        raise FilesError("The instance's answer about the packed cache is not one this computer can use.", "remote")
    return state


def pack_on_instance(remote, name: str, password: str | None, *, progress=None, cancel=None, sleep=time.sleep,
                     poll: float = 5.0, restarts: int = 2) -> dict:
    """The instance packs datasets/<name>/.rulz_cache into output/_cachepack/<name>.rulzcache.zip (`cache-pack`,
    detached, the password in the sent config on ssh stdin: never on a command line or on disk) and
    `cache-pack-state` is polled. A pack that was interrupted is started again (at most `restarts` times).
    progress(bytes, total). Returns the done state ({"path", "bytes", "sha256", ...}, checked). FilesError: kind
    "empty" (no cache there: nothing to save), "remote" (it failed there, or an answer that is not one), "ssh",
    "cancelled". The password is dropped here once it was handed over."""
    retry = _Retry(sleep, cancel)
    try:
        for _ in range(restarts + 1):
            config = json.dumps({"password": password or ""}).encode("utf-8")
            _, state = retry.ask(remote, "cache-pack", "--name", name, config=config, timeout=SHORT)
            config = b""
            while True:
                state = _answer(state, "cache-pack")
                st = state.get("state")
                if st == "done":
                    password = None
                    done = _pack_done(state)
                    if progress:
                        progress(done["bytes"], done["bytes"])
                    return done
                if st == "failed":
                    password = None
                    kind = "empty" if state.get("kind") == "empty" else "remote"
                    raise FilesError(scrub(state.get("error") or "Packing the cache on the instance failed."), kind)
                if st in ("interrupted", "none"):
                    break
                retry.ok()  # a good answer: the next drops count from nothing again
                if progress:
                    progress(int(state.get("done") or 0), int(state.get("size") or 0))
                sleep(poll)
                _check(cancel)
                _, state = retry.ask(remote, "cache-pack-state", "--name", name, timeout=SHORT)
        raise FilesError("Packing the cache on the instance kept stopping.", "remote")
    finally:
        password = None


def pull_pack(remote, rel: str, dest_dir, *, size: int, sha256: str, progress=None, cancel=None,
              popen=subprocess.Popen, watch_every: float = 1.0) -> Path:
    """Copy the instance's packed cache (rel: output/_cachepack/<file>.rulzcache.zip, as cache-pack-state named it)
    into dest_dir: one `cat` over ssh into <file>.part, then size and sha256 checked and the part renamed. Unlike
    rulz_remote.fetch the ssh process is this function's own, so a cancel (cancel() looked at every `watch_every`
    seconds, also while the stream hangs) kills it at once: a hung copy never keeps the instance running. More bytes
    than `size` stop it too. FilesError: kind "ssh" (the copy broke), "checksum", "remote" (a bad name), "cancelled"."""
    if not isinstance(rel, str) or not PACK_REL.fullmatch(rel):
        raise FilesError("Not the place of a packed cache.", "remote")
    sha256 = str(sha256).lower()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / posixpath.basename(rel)
    part = final.with_name(final.name + ".part")
    proc = popen(remote.command(f"cat -- {shlex.quote(rel)}"), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                 stderr=subprocess.DEVNULL)
    stop, killed = threading.Event(), []

    def watch():
        while not stop.wait(watch_every):
            if cancel is not None and cancel():
                killed.append(True)
                try:
                    proc.kill()
                except OSError:
                    pass
                return

    threading.Thread(target=watch, daemon=True, name="rulz-pull-pack").start()
    digest_, got = hashlib.sha256(), 0
    try:
        with open(part, "wb") as f:
            while True:
                block = proc.stdout.read(PULL_BLOCK)
                if not block:
                    break
                got += len(block)
                if got > size:
                    proc.kill()
                    raise FilesError("The instance sent more of the packed cache than it said it has.", "remote")
                digest_.update(block)
                f.write(block)
                if progress:
                    progress(got, size)
        code = proc.wait()
    except BaseException:
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait()
        _unlink(part)
        raise
    finally:
        stop.set()
        try:
            proc.stdout.close()
        except OSError:
            pass
    if killed:
        _unlink(part)
        raise Cancelled()
    if code != 0 or got != size:
        _unlink(part)
        raise FilesError(f"Copying the packed cache from the instance broke ({got} of {size} bytes).", "ssh")
    if digest_.hexdigest() != sha256:
        _unlink(part)
        raise FilesError("The packed cache arrived changed (checksum differs).", "checksum")
    os.replace(part, final)
    return final


def _unlink(path: Path) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(HASH_BLOCK), b""):
            h.update(block)
    return h.hexdigest()


CHECK_TRIES = 3  # reads of the uploaded pack's HEAD before upload_pack gives up (Hugging Face may lag a moment)
CHECK_PAUSE = 5.0  # seconds between them


def upload_pack(source: dict, local_zip, *, api=None, progress=None, name: str | None = None, check=None,
                sleep=time.sleep) -> dict:
    """Upload a packed cache into the dataset source's own repository (source: {repo_type, repo_id, path, ...}), at
    hfzip.cache_path_for(source), on hfzip.CACHE_REVISION (the default branch), with huggingface_hub's
    HfApi.upload_file and this PC's token (never printed). Then the same HEAD as hfzip.check_remote, at the commit
    made, gives what is recorded: {"path", "sha256", "size", "commit"}; a file there that is not the one sent is
    refused. That read is tried CHECK_TRIES times, CHECK_PAUSE seconds apart. progress(bytes, total). FilesError kind
    "hf" (with a scrubbed message)."""
    hfzip = _hfzip()
    local_zip = Path(local_zip)
    path_in_repo = hfzip.cache_path_for(source)
    size, sha = local_zip.stat().st_size, _file_sha256(local_zip)
    token = hf_token()
    if api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as e:
            raise FilesError("Saving a dataset cache needs huggingface_hub: pip install -U huggingface_hub",
                             "hf") from e
        api = HfApi(token=token)
    label = name or posixpath.basename(str(source.get("path") or "")) or "a dataset"
    if progress:
        progress(0, size)
    try:
        commit = api.upload_file(path_or_fileobj=str(local_zip), path_in_repo=path_in_repo,
                                 repo_id=source["repo_id"], repo_type=source["repo_type"],
                                 revision=hfzip.CACHE_REVISION,
                                 commit_message=f"RulZ AI Trainer: saved cache for {label}")
    except Exception as e:  # noqa: BLE001  (huggingface_hub's errors: their text is scrubbed, the token never in it)
        raise FilesError(f"Hugging Face did not take the saved cache ({type(e).__name__}: {scrub(e)})", "hf") from None
    oid = getattr(commit, "oid", None)
    revision = oid if isinstance(oid, str) and re.fullmatch(r"[0-9a-f]{40}", oid) else hfzip.CACHE_REVISION
    info = {"repo_type": source["repo_type"], "repo_id": source["repo_id"], "path": path_in_repo,
            "revision": revision}
    try:
        for attempt in range(CHECK_TRIES):
            if attempt:
                sleep(CHECK_PAUSE)
            try:
                head = (check or hfzip.check_remote)(info, token)
            except ValueError as e:
                problem = f"The saved cache could not be checked on Hugging Face: {scrub(e)}"
                continue
            if head.get("sha256") == sha and head.get("size") == size:
                break
            problem = "The saved cache on Hugging Face is not the one sent."
        else:
            raise FilesError(problem, "hf")
    finally:
        token = None
    if progress:
        progress(size, size)
    return {"path": path_in_repo, "sha256": sha, "size": size, "commit": head["commit"]}


def place_cache(remote, name: str, pack: str, *, cancel=None, sleep=time.sleep, timeout: float = PLACE_TIMEOUT,
                tries: int = 2) -> dict:
    """`cache-place --name <dataset folder> --pack <unpacked pack folder>` (both in datasets/): the pack's cache goes
    into the dataset's .rulz_cache, its pictures' times put back. It hashes pictures in the call, so it has its own
    timeout and is asked at most `tries` times (it can be repeated: a second call answers the record already there).
    Returns the instance's record. FilesError: kind "remote" (refused, or failed there), "ssh", "cancelled"."""
    for attempt in range(tries):
        _check(cancel)
        try:
            code, data = agent_call(remote, "cache-place", "--name", name, "--pack", pack, timeout=timeout)
            break
        except _Transient as e:
            if attempt + 1 >= tries:
                raise FilesError(f"The instance could not be reached ({e}).", "ssh") from None
            sleep(5)
    data = _answer(data, "cache-place")
    if code != 0:
        raise FilesError(scrub(data.get("error") or "Putting the saved cache in place failed."), "remote")
    return data


def cache_state(remote, name: str, *, cancel=None, sleep=time.sleep) -> dict:
    """`cache-state` of datasets/<name>: {"mark" (of the pack last placed, or ""), "listing" (a digest of what a pack
    would take now), "placed_listing" (the listing right after that pack was placed)}, every value a text ("" when the
    instance did not say)."""
    _, data = _Retry(sleep, cancel).ask(remote, "cache-state", "--name", name, timeout=SHORT)
    data = _answer(data, "cache-state")
    return {k: data[k] if isinstance(data.get(k), str) else "" for k in ("mark", "listing", "placed_listing")}


def cache_mark(remote, name: str, *, cancel=None, sleep=time.sleep) -> str:
    """The mark of the cache last put in place in datasets/<name> (`cache-state`; "" when none)."""
    return cache_state(remote, name, cancel=cancel, sleep=sleep)["mark"]
