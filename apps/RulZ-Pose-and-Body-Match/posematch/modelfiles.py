"""One-time model setup: put the app's model files into the models folder.

Run once by the owner: python -m posematch.modelfiles [--models-dir DIR] [--engine ...]
[--check] [--from DIR] [--yes]. The built app reaches the same code as `posematch.exe
setup-models`. Standard library only; the engine modules are imported just for their constants
(they import no torch, onnxruntime or rtmlib at module level).

Files: the NLF-L TorchScript model, the RTMW3D-x pose model, and the person detector, which is
downloaded as a zip and unpacked (one member, by its exact name). Every file is checked for exact
size and SHA-256 before it is put in place; a file that fails is deleted and an existing file is
kept. Writes happen only inside the models folder.

Exit codes: 0 every wanted file is present and correct, 1 otherwise (including a declined
download, no network, a failed check, Ctrl+C), 2 bad arguments (argparse).
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import http.client
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Optional, Sequence

from posematch.engine import nlf, rtmw3d

ENGINES = ("nlf-l", "rtmw3d-x")

DET_ZIP_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
)
DET_ZIP_SIZE = 94_223_081
DET_ZIP_SHA256 = "a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde"
DET_ZIP_REL = "yolox-m-humanart/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
DET_ZIP_MEMBER = "20230928/yolox_onnx/yolox_m_8xb8-300e_humanart-c2c7a14a/end2end.onnx"

NLF_URL = (
    "https://github.com/isarandi/nlf/releases/download/v0.3.2/"
    "nlf_l_multi_0.3.2.patch6.torchscript"
)
POSE_URL = (
    "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/"
    "rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
)

LICENSE_NOTES = (
    "NLF-L: the model file is released for noncommercial research use only.",
    "RTMW3D-x: the ONNX conversion is labelled Apache 2.0 by its uploader.",
    "Person detector (YOLOX-m): its terms are not confirmed.",
)

_CHUNK = 1 << 20
_TIMEOUT = 30.0
_RETRIES = 3
_RETRY_DELAY = 2.0
_PROGRESS_EVERY = 0.5


@dataclass(frozen=True)
class Item:
    """One final file under the models folder and where it comes from."""

    engine: str
    rel: str  # final file, relative to the models folder
    size: int
    sha256: str
    url: str  # what is downloaded: the file itself, or the zip when zip_* is set
    download_size: int
    download_sha256: str
    zip_rel: Optional[str] = None  # set for a file unpacked from a zip
    zip_member: Optional[str] = None

    @property
    def is_zip_member(self) -> bool:
        return self.zip_member is not None


def manifest() -> tuple[Item, ...]:
    """The real manifest. Sizes and hashes of final files come from the adapters."""
    return (
        Item("nlf-l", nlf.MODEL_REL, nlf.MODEL_SIZE, nlf.MODEL_SHA256,
             NLF_URL, nlf.MODEL_SIZE, nlf.MODEL_SHA256),
        Item("rtmw3d-x", rtmw3d.POSE_MODEL_REL, rtmw3d.POSE_MODEL_SIZE, rtmw3d.POSE_MODEL_SHA256,
             POSE_URL, rtmw3d.POSE_MODEL_SIZE, rtmw3d.POSE_MODEL_SHA256),
        Item("rtmw3d-x", rtmw3d.DET_MODEL_REL, rtmw3d.DET_MODEL_SIZE, rtmw3d.DET_MODEL_SHA256,
             DET_ZIP_URL, DET_ZIP_SIZE, DET_ZIP_SHA256,
             zip_rel=DET_ZIP_REL, zip_member=DET_ZIP_MEMBER),
    )


class SetupError(Exception):
    """A failure with a message that is fit to show the owner."""


class BadFile(SetupError):
    """A file that does not have the expected size or hash."""


def _mb(n: int) -> str:
    return f"{n / 1_000_000:.1f} MB"


def _out(text: str = "") -> None:
    print(text, flush=True)


# ---------------------------------------------------------------------------------- checking


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def inspect_file(path: Path, size: int, sha256: str) -> tuple[str, str]:
    """Returns ("ok" | "missing" | "wrong", detail). Reads the file; writes nothing."""
    try:
        if not path.is_file():
            return "missing", ""
        actual = path.stat().st_size
        if actual != size:
            return "wrong", f"{actual} bytes, expected {size}"
        digest = _sha256_of(path)
    except OSError as exc:
        return "wrong", f"cannot read: {exc}"
    if digest != sha256:
        return "wrong", f"SHA-256 {digest}, expected {sha256}"
    return "ok", ""


# Within one run(...) call: files already verified "ok", keyed by (resolved path, size, mtime_ns,
# expected SHA-256), so the later checks do not read a file again. None outside a run.
_verified: Optional[set] = None


def _stat_key(path: Path, sha256: str) -> Optional[tuple]:
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_size, st.st_mtime_ns, sha256)
    except OSError:
        return None


def _inspect_cached(path: Path, size: int, sha256: str) -> tuple[str, str]:
    """inspect_file, but a file already verified ok in this run (same size and mtime) is not read
    again. Only "ok" is remembered."""
    key = _stat_key(path, sha256) if _verified is not None else None
    if key is not None and key in _verified:
        return "ok", ""
    result = inspect_file(path, size, sha256)
    if result[0] == "ok":
        _mark_ok(path, sha256)
    return result


def _mark_ok(path: Path, sha256: str) -> None:
    """Remember a file that was just verified (checked, or written while streamed and hashed)."""
    if _verified is None:
        return
    key = _stat_key(path, sha256)
    if key is not None:
        _verified.add(key)


# ---------------------------------------------------------------------------------- writing


class _Progress:
    def __init__(self, label: str, total: int) -> None:
        self.label = label
        self.total = total
        self.last = 0.0
        self.shown = False

    def update(self, done: int, final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - self.last < _PROGRESS_EVERY:
            return
        self.last = now
        pct = 100.0 * done / self.total if self.total else 100.0
        sys.stdout.write(f"\r  {self.label}: {pct:5.1f}%  {_mb(done)} of {_mb(self.total)}   ")
        sys.stdout.flush()
        self.shown = True

    def end(self) -> None:
        if self.shown:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _disk_message(exc: OSError, where: Path) -> str:
    if exc.errno == errno.ENOSPC:
        return f"the disk is full while writing {where}"
    if isinstance(exc, PermissionError):
        return f"cannot write {where}: {exc.strerror or exc}"
    return f"cannot write {where}: {exc}"


def _stream_to_part(
    src: BinaryIO, part: Path, size: int, sha256: str, label: str, what: str
) -> None:
    """Copy src to part, hashing as it goes; raise BadFile unless size and hash match.

    The part file is removed on any failure. It is never renamed here.
    """
    h = hashlib.sha256()
    done = 0
    progress = _Progress(label, size)
    try:
        try:
            with open(part, "wb") as out:
                while True:
                    chunk = src.read(_CHUNK)
                    if not chunk:
                        break
                    done += len(chunk)
                    if done > size:
                        raise BadFile(f"{what}: more than the expected {size} bytes")
                    h.update(chunk)
                    out.write(chunk)
                    progress.update(done)
            progress.update(done, final=True)
        finally:
            progress.end()
        if done != size:
            raise BadFile(f"{what}: got {done} bytes, expected {size} (incomplete)")
        if h.hexdigest() != sha256:
            raise BadFile(f"{what}: SHA-256 {h.hexdigest()} does not match the expected {sha256}")
    except BaseException:
        _remove(part)
        raise


def _put_in_place(part: Path, final: Path) -> None:
    try:
        os.replace(part, final)
    except PermissionError as exc:
        _remove(part)
        raise SetupError(
            f"cannot replace {final}: it is probably open in another program; "
            f"close the app and run setup again ({exc.strerror or exc})"
        ) from exc
    except OSError as exc:
        _remove(part)
        raise SetupError(_disk_message(exc, final)) from exc


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but only to https targets (no downgrade to http)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        scheme = urllib.parse.urlparse(newurl).scheme.lower()
        if scheme != "https":
            raise SetupError(
                f"refusing a redirect to a non-https address ({scheme or 'no scheme'}): {newurl}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "posematch-setup"})
    opener = urllib.request.build_opener(_HttpsOnlyRedirects)
    return opener.open(req, timeout=_TIMEOUT)


class _NetworkReader:
    """A reply whose read errors are URLErrors, so that a broken connection (a TLS error, no route
    to the host) is not taken for a disk error of the file being written."""

    def __init__(self, resp) -> None:
        self._resp = resp

    def read(self, n: int) -> bytes:
        try:
            return self._resp.read(n)
        except OSError as exc:
            raise urllib.error.URLError(exc) from exc


def download_to_part(url: str, part: Path, size: int, sha256: str, label: str) -> None:
    """Download url to part and verify it. A few retries for connection errors; each restarts."""
    last = "unknown error"
    for attempt in range(1, _RETRIES + 1):
        try:
            with _open_url(url) as resp:
                _stream_to_part(_NetworkReader(resp), part, size, sha256, label, label)
            return
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                raise SetupError(f"{label}: the server answered HTTP {exc.code} {exc.reason}") from exc
            last = f"the server answered HTTP {exc.code} {exc.reason}"
        except BadFile as exc:
            # Short or long reply: treat a short one as a dropped connection (retry); a reply
            # with the right length but a wrong hash is final.
            if "incomplete" in str(exc):
                last = str(exc)
            else:
                raise
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError,
                http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", exc)
            last = f"connection problem ({reason})"
        except OSError as exc:
            raise SetupError(_disk_message(exc, part)) from exc
        if attempt < _RETRIES:
            _out(f"  {label}: {last}; trying again ({attempt} of {_RETRIES - 1})")
            time.sleep(_RETRY_DELAY)
    raise SetupError(
        f"{label}: failed after {_RETRIES} tries: {last}. Check the internet connection and run "
        f"setup again."
    )


def _extract_member(zip_path: Path, member: str, part: Path, size: int, sha256: str, label: str) -> None:
    """Stream exactly one member, found by its exact name, into part and verify it."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            try:
                info = zf.getinfo(member)
            except KeyError:
                raise BadFile(f"{label}: the zip has no member {member!r}") from None
            if info.is_dir():
                raise BadFile(f"{label}: member {member!r} is a folder")
            with zf.open(info) as src:
                _stream_to_part(src, part, size, sha256, label, label)
    except zipfile.BadZipFile as exc:
        raise BadFile(f"{label}: the zip file is damaged ({exc})") from exc
    except OSError as exc:
        raise SetupError(_disk_message(exc, part)) from exc


# ---------------------------------------------------------------------------------- the run


def _wanted(engine: str) -> list[Item]:
    return [i for i in manifest() if engine == "all" or i.engine == engine]


def _check(models: Path, items: list[Item]) -> dict[str, tuple[str, str]]:
    result = {}
    for it in items:
        result[it.rel] = _inspect_cached(models / it.rel, it.size, it.sha256)
    return result


def _print_status(items: list[Item], status: dict[str, tuple[str, str]]) -> None:
    for it in items:
        state, detail = status[it.rel]
        _out(f"  {state:8s} {it.rel}" + (f"  ({detail})" if detail else ""))


def _final_line(items: list[Item], models: Path) -> int:
    bad = [it for it in items if _inspect_cached(models / it.rel, it.size, it.sha256)[0] != "ok"]
    if bad:
        _out(f"The models folder is NOT ready: {len(bad)} file(s) missing or wrong ({models}).")
        return 1
    _out(f"The models folder is ready: {models}")
    return 0


def _install_from_zip(zip_path: Path, it: Item, models: Path, label: str) -> None:
    final = models / it.rel
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(final.name + ".part")
    _extract_member(zip_path, it.zip_member, part, it.size, it.sha256, label)
    _put_in_place(part, final)
    _mark_ok(final, it.sha256)


def _install_download(it: Item, models: Path) -> None:
    models.mkdir(parents=True, exist_ok=True)
    if not it.is_zip_member:
        final = models / it.rel
        final.parent.mkdir(parents=True, exist_ok=True)
        part = final.with_name(final.name + ".part")
        try:
            download_to_part(it.url, part, it.download_size, it.download_sha256, it.rel)
            _put_in_place(part, final)
            _mark_ok(final, it.sha256)
        finally:
            _remove(part)
        return
    # The zip is only ever a temporary .part: a zip already on disk is never overwritten or deleted.
    # A "<name>.part" is always this tool's own temporary name; one left by an interrupted earlier
    # run is never resumed, so removing it here is intended.
    zpath = models / it.zip_rel
    zpath.parent.mkdir(parents=True, exist_ok=True)
    zpart = zpath.with_name(zpath.name + ".part")
    try:
        download_to_part(it.url, zpart, it.download_size, it.download_sha256, it.zip_rel)
        _out(f"  unpacking {it.zip_member}")
        _install_from_zip(zpart, it, models, it.rel)
    finally:
        _remove(zpart)
        _remove((models / it.rel).with_name(Path(it.rel).name + ".part"))


def _unpack_local_zip(it: Item, models: Path) -> None:
    """Unpack from a zip that already sits at zip_rel and passed its check; the zip is kept."""
    try:
        _install_from_zip(models / it.zip_rel, it, models, it.rel)
    finally:
        _remove((models / it.rel).with_name(Path(it.rel).name + ".part"))


def _install_from_folder(it: Item, src_root: Path, models: Path) -> None:
    final = models / it.rel
    src = src_root / it.rel
    state, detail = _inspect_cached(src, it.size, it.sha256)
    if state == "ok":
        final.parent.mkdir(parents=True, exist_ok=True)
        part = final.with_name(final.name + ".part")
        try:
            with open(src, "rb") as f:
                _stream_to_part(f, part, it.size, it.sha256, it.rel, it.rel)
            _put_in_place(part, final)
            _mark_ok(final, it.sha256)
        except OSError as exc:
            raise SetupError(_disk_message(exc, final)) from exc
        finally:
            _remove(part)
        return
    if it.is_zip_member:
        zsrc = src_root / it.zip_rel
        zstate, zdetail = _inspect_cached(zsrc, it.download_size, it.download_sha256)
        if zstate == "ok":
            try:
                _install_from_zip(zsrc, it, models, it.rel)
            finally:
                _remove((models / it.rel).with_name(Path(it.rel).name + ".part"))
            return
        if state == "missing" and zstate == "missing":
            raise SetupError(f"not in {src_root}: neither {it.rel} nor {it.zip_rel}")
        parts = []
        if state != "missing":
            parts.append(f"{it.rel}: {state} {detail}".strip())
        if zstate != "missing":
            parts.append(f"{it.zip_rel}: {zstate} {zdetail}".strip())
        raise SetupError("; ".join(parts))
    raise SetupError(f"{it.rel} in {src_root}: {state} {detail}".rstrip())


def run(models: Path, engine: str, check: bool, from_dir: Optional[Path], yes: bool) -> int:
    global _verified
    _verified = set()  # files verified ok during this run; see _inspect_cached
    try:
        return _run(models, engine, check, from_dir, yes)
    finally:
        _verified = None


def _run(models: Path, engine: str, check: bool, from_dir: Optional[Path], yes: bool) -> int:
    items = _wanted(engine)
    _out(f"Models folder: {models}")
    status = _check(models, items)
    _out("Files:")
    _print_status(items, status)
    todo = [it for it in items if status[it.rel][0] != "ok"]
    if check:
        return 0 if not todo else 1
    if not todo:
        return _final_line(items, models)

    if from_dir is not None:
        if from_dir.resolve() == models.resolve():
            _out("The source folder is the models folder itself; nothing to copy.")
            return _final_line(items, models)
        failures = 0
        for it in todo:
            _out(f"Taking {it.rel} from {from_dir}")
            try:
                _install_from_folder(it, from_dir, models)
                _out(f"  done: {it.rel}")
            except SetupError as exc:
                failures += 1
                _out(f"  FAILED: {exc}")
        _summary(items, models)
        return _final_line(items, models)

    # Download mode. A detector whose zip is already on disk and correct is unpacked from it.
    need = []
    for it in todo:
        if it.is_zip_member and _inspect_cached(
            models / it.zip_rel, it.download_size, it.download_sha256
        )[0] == "ok":
            _out(f"Unpacking {it.rel} from the zip already in the models folder")
            try:
                _unpack_local_zip(it, models)
                _out(f"  done: {it.rel}")
            except SetupError as exc:
                _out(f"  FAILED: {exc}")
        else:
            need.append(it)
    todo = need
    if not todo:
        _summary(items, models)
        return _final_line(items, models)
    total = sum(it.download_size for it in todo)
    _out("")
    _out("To download:")
    for it in todo:
        host = urllib.parse.urlparse(it.url).netloc
        what = f"{it.rel}" + (f" (unpacked from {it.zip_rel})" if it.is_zip_member else "")
        _out(f"  {what}\n    from {host}, {_mb(it.download_size)}")
    _out("")
    for note in LICENSE_NOTES:
        _out(note)
    _out("")
    if not yes:
        question = f"Download {len(todo)} files, {_mb(total)} in all? [y/N] "
        try:
            answer = input(question).strip().lower()
        except EOFError:
            answer = ""
            _out("")
        if answer not in ("y", "yes"):
            # Not "nothing was changed": a detector may have been unpacked above from a zip that
            # was already in the folder (local, no download).
            _out("Not downloading. Nothing was downloaded.")
            return 1
    for it in todo:
        _out(f"Downloading {it.rel}")
        try:
            _install_download(it, models)
            _out(f"  done: {it.rel}")
        except SetupError as exc:
            _out(f"  FAILED: {exc}")
    _summary(items, models)
    return _final_line(items, models)


def _summary(items: list[Item], models: Path) -> None:
    _out("")
    _out("Summary:")
    for it in items:
        state, detail = _inspect_cached(models / it.rel, it.size, it.sha256)
        _out(f"  {state:8s} {it.rel}" + (f"  ({detail})" if detail else ""))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="posematch.modelfiles",
        description="Download or copy the model files into the models folder and check them.",
    )
    p.add_argument("--models-dir", type=Path, default=None,
                   help="models folder (default: the app's models folder)")
    p.add_argument("--engine", choices=("all",) + ENGINES, default="all")
    p.add_argument("--check", action="store_true",
                   help="only verify; no network, no writes; exit 1 if anything is missing or wrong")
    p.add_argument("--from", dest="from_dir", type=Path, default=None, metavar="DIR",
                   help="copy from an existing models folder with the same layout instead of downloading")
    p.add_argument("--yes", action="store_true", help="download without asking")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    args = _parser().parse_args(argv)
    models = args.models_dir if args.models_dir is not None else rtmw3d._default_models_root()
    models = Path(models)
    try:
        return run(models, args.engine, args.check, args.from_dir, args.yes)
    except KeyboardInterrupt:
        _out("\nInterrupted. Partial files were removed.")
        return 1
    except SetupError as exc:
        _out(f"Error: {exc}")
        return 1
    except OSError as exc:
        _out(f"Error: {_disk_message(exc, models)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
