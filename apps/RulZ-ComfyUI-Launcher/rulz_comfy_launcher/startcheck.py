"""Look at a configuration's drives and folders before it starts.

For each ``Target`` (a folder the start depends on) one record is read: where the path really leads, whether it
is a folder, whether its Windows drive is mounted, and how much room is left. ``read_once`` is the blocking
reading (one ``wsl.exe`` call for all configurations of one distro and user; for Windows configurations no
``wsl.exe`` at all) and ``findings`` is the pure step from its raw output to what the user is told. No Qt.

Whatever goes wrong (no answer, a timeout, a missing distro, junk, half an answer) gives no finding for what
could not be read, and so never a refusal.
"""
from __future__ import annotations

import base64
import binascii
import ntpath
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import folders, wsl
from .command import quote_path
from .model import Profile
from .options import Catalog

DRIVE_NOT_MOUNTED = "DRIVE_NOT_MOUNTED"
FOLDER_MISSING = "FOLDER_MISSING"
LOW_SPACE = "LOW_SPACE"

DEFAULT_LOW_GB = 20
TIMEOUT_SECONDS = 8.0          # one whole reading
PATH_TIMEOUT_SECONDS = 3       # one path inside it

# Kinds ComfyUI makes by itself: not "missing" while the folder above exists. It makes the temp folder (with
# every folder above it, so that one is never missing) and the user folder at each start, and the output folder
# with the first saved file. An input folder given with --input-directory is NOT made (LoadImage fails without
# it), and one given with --user-directory must exist or ComfyUI does not start: only the default ones are
# made, and the caller says so with created.
CREATED_KINDS = frozenset({"output", "temp", "user"})
# Kinds ComfyUI writes into: only these warn about free space.
WRITTEN_KINDS = frozenset({"output", "temp", "input", "user", "comfy"})

_GB = 1024 ** 3
_MAGIC = "RCLSC1"
_RECORD = re.compile(
    r"^" + _MAGIC + r" (\d+) ([01?]) ([01]) ([01]) (-|[A-Za-z]) (-|\?|[01]) (-|\d+) (-|\d+) (-|\d+) "
    r"([A-Za-z0-9+/=]+) END$")


@dataclass(frozen=True)
class Target:
    """One folder to look at. ``label`` is used in the text ("output folder"); ``kind`` decides the rules.
    ``created`` and ``writes`` replace what the kind says (see CREATED_KINDS and WRITTEN_KINDS)."""
    label: str
    path: str
    kind: str
    created: bool | None = None
    writes: bool | None = None

    @property
    def is_created(self) -> bool:
        return self.kind in CREATED_KINDS if self.created is None else self.created

    @property
    def is_written(self) -> bool:
        return self.kind in WRITTEN_KINDS if self.writes is None else self.writes


@dataclass(frozen=True)
class Request:
    """What to look at for one configuration. ``key`` (the profile id) names its findings. A relative
    target path is relative to ``comfy_dir``."""
    key: str
    comfy_dir: str
    targets: tuple[Target, ...]
    distro: str = ""
    user: str = ""
    pre_commands: str = ""
    windows: bool = False


@dataclass(frozen=True)
class Finding:
    key: str            # stable between readings (no numbers that change), for "already said yes"
    kind: str           # DRIVE_NOT_MOUNTED, FOLDER_MISSING or LOW_SPACE
    refusal: bool       # True: the start must not happen
    text: str
    path: str = ""      # where the path really leads


@dataclass(frozen=True)
class _Record:
    exists: str         # "1", "0" or "?" (a folder above may not be looked into)
    is_dir: bool
    parent_is_dir: bool
    drive: str          # the letter, or ""
    mounted: str        # "1", "0", or "?" / "-" (not known, no drive)
    free: int | None
    total: int | None
    device: str
    path: str


_FOLDERS = ((folders.OUTPUT, "output folder"), (folders.INPUT, "input folder"), (folders.TEMP, "temp folder"),
            (folders.USER, "user folder"), (folders.MODELS, "models folder"),
            (folders.CUSTOM_NODES, "custom nodes folder"))


def request_for(profile: Profile, catalog: Catalog) -> Request:
    """What a start of this configuration depends on: its ComfyUI folder, and the folders ComfyUI will use
    by its own rules (``folders.folder_rule``)."""
    join = ntpath.join if profile.is_windows else posixpath.join

    def literal(path: str) -> str:
        # The launcher hands option values over as they are: "~" in one is a folder called "~".
        return "./" + path if path.startswith("~") else path

    targets = [Target("ComfyUI folder", ".", "comfy")]
    base = folders.folder_rule(profile, catalog, "")[0]
    if base:
        targets.append(Target("base folder", literal(base), "base"))
    for kind, label in _FOLDERS:
        path, inside = folders.folder_rule(profile, catalog, kind)
        full = literal(path)
        if inside:
            full = join(full, inside) if full else inside
        # An input or user folder of its own (no "inside") is one ComfyUI does not make.
        created = bool(inside) if kind in (folders.INPUT, folders.USER) else None
        targets.append(Target(label, full, kind, created=created))
    return Request(profile.id, profile.comfy_dir, tuple(targets), profile.distro, profile.user,
                   profile.pre_commands, profile.is_windows)


def group(requests: list[Request]) -> list[list[Request]]:
    """The requests that one ``read_once`` call can take together, in their order: all of one distro and
    user; all Windows ones."""
    groups: dict[tuple, list[Request]] = {}
    for request in requests:
        key = ("windows",) if request.windows else ("wsl", request.distro.strip(), request.user.strip())
        groups.setdefault(key, []).append(request)
    return list(groups.values())


def _targets(requests: list[Request]) -> list[tuple[Request, Target]]:
    """Every target of every request; the position is the record's number."""
    return [(request, target) for request in requests for target in request.targets]


# --------------------------------------------------------------------------
# WSL
# --------------------------------------------------------------------------
# $1 number, $2 path, $3 mounts file. Everything that can hang on a dead mount is in here.
_CHECK = r"""rsc_one() {
  local n=$1 r e=0 d=0 pd=0 par q drive=- mounted=- mp lines=0 s a b free=- total=- dev=- enc
  r=$(realpath -m -- "$2" && printf x) || return 0
  r=${r%??}
  [ -n "$r" ] || return 0
  case $r in
    /mnt/[A-Za-z]|/mnt/[A-Za-z]/*)
      drive=${r:5:1}
      mounted='?'
      if [ -r "$3" ]; then
        mounted=0
        while read -r _ mp _; do
          lines=1
          printf -v mp '%b' "$mp"
          case $mp in
            "/mnt/$drive") mounted=1 ;;
            "/mnt/$drive"/*) [[ $r == "$mp" || $r == "$mp"/* ]] && mounted=1 ;;
          esac
        done < "$3"
        [ $lines = 1 ] || mounted='?'
      fi ;;
  esac
  [ -e "$r" ] && e=1
  [ -d "$r" ] && d=1
  par=${r%/*}
  [ -d "${par:-/}" ] && pd=1
  q=$r
  while [ ! -e "$q" ] && [ "$q" != / ]; do q=${q%/*}; q=${q:-/}; done
  [ $e = 0 ] && [ -d "$q" ] && [ ! -x "$q" ] && e='?'
  if s=$(stat -f -c '%S %a %b' -- "$q" 2>/dev/null); then
    read -r s a b <<<"$s"
    free=$((s * a)) total=$((s * b))
    dev=$(stat -c %d -- "$q" 2>/dev/null) || dev=-
  fi
  enc=$(printf %s "$r" | base64 | tr -d '\n')
  printf 'RCLSC1 %s %s %s %s %s %s %s %s %s %s END\n' "$n" "$e" "$d" "$pd" "$drive" "$mounted" "$free" "$total" "${dev:--}" "$enc"
}
export -f rsc_one
"""


def _script_path(comfy_dir: str, path: str) -> str | None:
    """The bash word for a target path, or None when it cannot be looked at."""
    path, base = path.strip(), comfy_dir.strip()
    if not path or "\0" in path or "\0" in base:
        return None
    if path.startswith("/") or path == "~" or path.startswith("~/"):
        return quote_path(path)
    if not base:
        return None
    # quote_path for the base so "~" works; the rest is literal (a relative "~x" stays "~x").
    return quote_path(base) + "/" + shlex.quote(path)


def build_script(requests: list[Request], path_timeout: int = PATH_TIMEOUT_SECONDS,
                 mounts: str = "/proc/self/mounts") -> str:
    """The script for ``bash -s``. Each path is checked in its own process under ``timeout``, all at once,
    so one that hangs holds no other back."""
    seconds = max(1, int(path_timeout))
    lines = [_CHECK.rstrip("\n"), "rsc_main() {"]
    for number, (request, target) in enumerate(_targets(requests)):
        word = _script_path(request.comfy_dir, target.path)
        if word is not None:
            lines.append(f"  timeout -k 1 {seconds} bash -c 'rsc_one \"$@\"' rsc {number} {word} "
                         f"{shlex.quote(mounts)} &")
    lines += ["  wait", "}", "rsc_main </dev/null"]
    return "\n".join(lines) + "\n"


def _run(command: list[str], script: str, timeout_seconds: float, env: dict | None) -> str:
    """What the program printed until it ended or the time was up. Never raises."""
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, env=env, **kwargs)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    chunks: list[bytes] = []

    def talk():
        try:
            try:
                proc.stdin.write(script.encode("utf-8", errors="replace"))
                proc.stdin.close()
            except (OSError, ValueError):
                pass
            while True:
                data = proc.stdout.read1(65536)
                if not data:
                    break
                chunks.append(data)
            proc.stdout.close()
            proc.wait()
        except (OSError, ValueError):
            pass

    # A thread, not communicate(timeout=): what has arrived is kept, and a process that will not die (or a
    # grandchild stuck on a dead mount, holding the pipe) cannot make this wait past the limit.
    thread = threading.Thread(target=talk, name="rulz-startcheck", daemon=True)
    thread.start()
    thread.join(max(0.0, timeout_seconds))
    if thread.is_alive():
        try:
            proc.kill()
        except OSError:
            pass
    return b"".join(list(chunks)).decode("utf-8", errors="replace")


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowsFs:
    """What is asked of Windows; tests replace it."""
    exists: Callable[[str], bool] = os.path.exists
    isdir: Callable[[str], bool] = os.path.isdir
    realpath: Callable[[str], str] = os.path.realpath
    usage: Callable[[str], tuple] = shutil.disk_usage        # (total, used, free)
    device: Callable[[str], int] = lambda path: os.stat(path).st_dev


def _is_unc(path: str) -> bool:
    return path.replace("/", "\\").startswith("\\\\")


def _windows_path(comfy_dir: str, path: str) -> str | None:
    """The full Windows path of a target, or None when it is not looked at (empty, UNC, or relative to
    nothing known)."""
    path = path.strip().strip('"').strip()
    base = comfy_dir.strip().strip('"').strip()
    if not path or "\0" in path or "\0" in base:
        return None
    full = ntpath.normpath(ntpath.join(base, path))
    if _is_unc(full) or not ntpath.isabs(full) or not ntpath.splitdrive(full)[0]:
        return None
    return full


def _windows_record(number: int, full: str, fs: WindowsFs) -> str:
    def letter_of(text: str) -> str:
        drive = ntpath.splitdrive(text)[0]
        return drive[0] if len(drive) == 2 and drive[1] == ":" and drive[0].isalpha() else ""

    letter = letter_of(full)
    if not letter:
        return ""
    path, mounted = full, "1" if fs.exists(letter + ":\\") else "0"
    exists = is_dir = parent = False
    free = total = device = "-"
    if mounted == "1":
        real = fs.realpath(full)
        if real.startswith("\\\\?\\"):
            # A volume without a letter ("\\\\?\\Volume{...}\\") has no other name: the user's path stays.
            real = real[4:] if letter_of(real[4:]) else ""
        # A mapped network drive resolves to its share: keep the letter the user wrote then.
        if real and not _is_unc(real):
            path = real
            other = letter_of(path)
            if other and other.upper() != letter.upper():
                letter, mounted = other, "1" if fs.exists(other + ":\\") else "0"
    if mounted == "1":
        exists, is_dir = fs.exists(path), fs.isdir(path)
        parent = fs.isdir(ntpath.dirname(path))
        probe = path
        while not fs.exists(probe) and ntpath.dirname(probe) != probe:
            probe = ntpath.dirname(probe)
        try:
            usage = fs.usage(probe)
            total, free = int(usage[0]), int(usage[2])
            device = int(fs.device(probe))
        except (OSError, ValueError):
            pass
    encoded = base64.b64encode(path.encode("utf-8", errors="replace")).decode("ascii")
    return (f"{_MAGIC} {number} {int(exists)} {int(is_dir)} {int(parent)} {letter} {mounted} {free} {total} "
            f"{device} {encoded} END\n")


def _read_windows(requests: list[Request], timeout_seconds: float, fs: WindowsFs) -> str:
    done: list[str] = []
    threads = []
    for number, (request, target) in enumerate(_targets(requests)):
        full = _windows_path(request.comfy_dir, target.path)
        if full is None:
            continue

        def work(number=number, full=full):
            try:
                done.append(_windows_record(number, full, fs))
            except Exception:   # noqa: BLE001 - a path that cannot be read gives no record
                pass

        thread = threading.Thread(target=work, name="rulz-startcheck", daemon=True)
        thread.start()
        threads.append(thread)
    end = time.monotonic() + timeout_seconds
    for thread in threads:
        thread.join(max(0.0, end - time.monotonic()))
    return "".join(list(done))


# --------------------------------------------------------------------------
# the reading and what it means
# --------------------------------------------------------------------------
def read_once(requests: list[Request], timeout_seconds: float = TIMEOUT_SECONDS, *,
              path_timeout: int = PATH_TIMEOUT_SECONDS, command: list[str] | None = None,
              mounts: str = "/proc/self/mounts", windows_fs: WindowsFs | None = None) -> str:
    """One blocking reading for requests of ONE group (see ``group``), back after about
    ``timeout_seconds`` at most, with whatever had arrived. "" when nothing could be read. Never raises.
    Starts WSL if it is not running. ``command``, ``mounts`` and ``windows_fs`` are for tests."""
    if not requests or timeout_seconds <= 0 or len(group(requests)) != 1:
        return ""
    if requests[0].windows:
        return _read_windows(requests, timeout_seconds, windows_fs or WindowsFs())
    if not any(_script_path(r.comfy_dir, t.path) for r, t in _targets(requests)):
        return ""
    env = None
    if command is None:
        command = [wsl.WSL_EXE, *wsl.bash_stdin_args(requests[0].distro, requests[0].user)]
        env = wsl.environment()
    return _run(command, build_script(requests, path_timeout, mounts), timeout_seconds, env)


def _parse(raw: str) -> dict[int, _Record]:
    records: dict[int, _Record] = {}
    # Only lines that ended: a cut-off last line has no newline and no "END".
    for line in (raw or "").split("\n"):
        match = _RECORD.match(line.rstrip("\r"))
        if not match:
            continue
        number, exists, is_dir, parent, drive, mounted, free, total, device, encoded = match.groups()
        try:
            path = base64.b64decode(encoded, validate=True).decode("utf-8", errors="replace")
        except (binascii.Error, ValueError):
            continue
        records.setdefault(int(number), _Record(
            exists, is_dir == "1", parent == "1", "" if drive == "-" else drive, mounted,
            None if free == "-" else int(free), None if total == "-" else int(total),
            "" if device == "-" else device, path))
    return records


_LEADING = {"if", "then", "elif", "else", "while", "until", "do", "!", "{", "time", "nohup", "exec", "command"}
_SUDO_VALUE = {"-u", "-g", "-p", "-h", "-C", "-D", "-r", "-t", "-U"}
_WSL_VALUE = {"-u", "--user", "-d", "--distribution", "--distribution-id", "--cd", "--shell-type"}
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def mounts_a_drive(pre_commands: str) -> bool:
    """True when a configuration's start commands mount something.

    The rule: some command in them, at the start of a line or after ``;``, ``&&``, ``||``, ``|``, ``&`` or
    ``(``, is ``mount``, ``mount.<type>``, ``sshfs`` or ``rclone mount`` (any path to it; ``sudo``, ``timeout``, ``if``, ``!``, variable
    assignments and the like in front are passed over) and it is given something to mount (``-a`` or a
    word that is not an option), not a bare ``mount`` that only lists. What ``wsl.exe`` or ``sh -c`` is told to
    run counts too. Comments and other quoted text do not, nor does a script file that mounts inside itself. Which drive it mounts is not looked at."""
    text = pre_commands.replace("\r\n", "\n").replace("\r", "\n").replace("\\\n", " ")
    for line in text.split("\n"):
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            words = list(lexer)
        except ValueError:
            continue
        command: list[str] = []
        for word in [*words, ";"]:
            if word and not set(word) - set("();|&"):
                if _is_mount(command):
                    return True
                command = []
            else:
                command.append(word)
    return False


def _is_mount(words: list[str]) -> bool:
    i = 0
    while i < len(words):
        word = words[i]
        if word in _LEADING or _ASSIGNMENT.match(word):
            i += 1
        elif word in ("sudo", "timeout"):
            i += 1
            while i < len(words) and words[i].startswith("-"):
                i += 2 if words[i] in (_SUDO_VALUE if word == "sudo" else {"-s", "-k"}) else 1
            if word == "timeout":
                i += 1      # the duration
        else:
            break
    if i >= len(words):
        return False
    name, rest = words[i].rsplit("/", 1)[-1], words[i + 1:]
    if name in ("wsl", "wsl.exe"):        # "wsl.exe -u root mount ...": mounts without a password
        while rest and rest[0].startswith("-"):
            rest = rest[2 if rest[0] in _WSL_VALUE else 1:]
        return _is_mount(rest)
    if name in ("sh", "bash", "dash"):
        for at, word in enumerate(rest[:-1]):
            if not word.startswith("-"):
                break
            if re.fullmatch(r"-[a-z]*c", word):
                return mounts_a_drive(rest[at + 1])
        return False
    if name == "rclone":
        return any(word in ("mount", "nfsmount") for word in rest)
    if name != "mount" and name != "sshfs" and not name.startswith("mount."):
        return False
    j = 0
    while j < len(rest):
        word = rest[j]
        if word in ("-a", "--all"):
            return True
        if word in ("-t", "-o", "-O"):
            j += 2
        elif word.startswith("-"):
            j += 1
        elif word[:1] in "<>" or word.isdigit():
            j += 2 if word[:1] in "<>" else 1     # a redirection ("2>/dev/null")
        else:
            return True
    return False


def _size(count: int) -> str:
    return f"{count / _GB:.1f} GB"


def _drive_text(request: Request, target: Target, letter: str, path: str, mounts: bool) -> str:
    drive = letter.upper() + ":"
    if request.windows:
        return (f"Drive {drive} does not exist, so the {target.label} {path} cannot be used. "
                "Connect the drive, then start again.")
    text = (f"Drive {drive} is not mounted in WSL, so the {target.label} {path} would point into WSL's own "
            f"disk, not to drive {drive}.")
    if mounts:
        return (text + " The start commands of this configuration mount a drive, so it may be mounted by "
                "the time ComfyUI runs.")
    if request.pre_commands.strip():
        text += (" (If a script in the start commands mounts it, the launcher cannot see that: write the mount "
                 "command itself there, or make it `sudo mount -a`.)")
    low = letter.lower()
    return (text + f" Connect the drive. Then run `wsl --shutdown` in Windows (this stops everything running "
            f"in WSL) and start again. WSL mounts only fixed drives by itself; for a USB or network drive run "
            f"this in WSL instead: sudo mkdir -p /mnt/{low} && sudo mount -t drvfs {drive} /mnt/{low}")


def findings(requests: list[Request], raw: str, low_gb: float = DEFAULT_LOW_GB) -> dict[str, list[Finding]]:
    """What the reading says, per request key (every key is there; an empty list means nothing to say).

    ``raw`` is what ``read_once`` returned for the same ``requests``. ``low_gb`` 0 turns the free-space
    warning off. One drive finding per drive, one free-space finding per drive (or per file system) and one
    missing finding per folder for each request."""
    records = _parse(raw)
    result: dict[str, list[Finding]] = {request.key: [] for request in requests}
    seen: set[tuple[str, str]] = set()
    # A missing ComfyUI or base folder is said once, not again for every folder inside it.
    gone: dict[str, list[str]] = {request.key: [] for request in requests}
    mounted_by_command = {request.key: not request.windows and mounts_a_drive(request.pre_commands)
                          for request in requests}

    def add(request: Request, dedup: str, finding: Finding) -> None:
        if (request.key, dedup) not in seen:
            seen.add((request.key, dedup))
            result[request.key].append(finding)

    for number, (request, target) in enumerate(_targets(requests)):
        record = records.get(number)
        if record is None:
            continue
        path, letter = record.path, record.drive.upper()
        if letter and record.mounted == "0":
            warn_only = mounted_by_command[request.key]
            add(request, f"drive:{letter}", Finding(
                f"drive:{letter}", DRIVE_NOT_MOUNTED, not warn_only,
                _drive_text(request, target, letter, path, warn_only), path))
            continue        # nothing else about this path can be known
        if record.exists != "?" and not record.is_dir:
            if record.exists == "1":
                problem = f"The {target.label} {path} is not a folder."
            elif target.is_created and (record.parent_is_dir or target.kind == "temp"):
                problem = ""
            else:
                problem = f"The {target.label} {path} does not exist."
            if problem and not any(path.startswith(folder) for folder in gone[request.key]):
                if target.kind in ("comfy", "base"):
                    gone[request.key].append(path + ("\\" if request.windows else "/"))
                key = f"missing:{target.kind}:{path}"
                add(request, key, Finding(key, FOLDER_MISSING, False, problem, path))
        if (low_gb > 0 and target.is_written and record.free is not None and record.total
                and record.free < low_gb * _GB):
            where = f"drive {letter}:" if letter else "the disk"
            space = letter or record.device or path
            key = f"space:{letter + ':' if letter else path}"
            add(request, f"space:{space}", Finding(
                key, LOW_SPACE, False,
                f"Only {_size(record.free)} of {_size(record.total)} is free on {where} that holds the "
                f"{target.label} {path} (below the {low_gb:g} GB set in Preferences).", path))
    return result
