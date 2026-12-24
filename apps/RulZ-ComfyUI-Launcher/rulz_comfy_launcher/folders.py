"""Where a configuration's Output, Input, Models and Custom nodes folders are, by ComfyUI's own rules.

``--output-directory``, ``--input-directory`` and ``--models-directory`` name their folder. Without them it
is inside ``--base-directory``, and without that inside the ComfyUI folder; custom_nodes has no option of its
own. A relative path starts at the ComfyUI folder, where the launch script starts Python. Option values are
taken as they are (the launch script quotes them), but in WSL one that is ``~`` or begins with ``~/`` is in the
home folder, as ``command.quote_arg`` has it. ``--name=~/x`` is one word, so its ``~`` is a folder's name.

For WSL the folder is found inside WSL by a small script, which also translates it for Windows.

No Qt imports here, so this module can be unit-tested on its own.
"""
from __future__ import annotations

import ntpath
import re
import shlex
from dataclasses import dataclass

from . import winlaunch
from .command import quote_path, tail_args
from .model import Profile
from .options import MANAGED_OPTIONS, Catalog, builtin_catalog

OUTPUT, INPUT, MODELS, CUSTOM_NODES = "output", "input", "models", "custom_nodes"
TEMP, USER = "temp", "user"   # not in the menu; the drive check looks at them
LABELS = {OUTPUT: "Output", INPUT: "Input", MODELS: "Models", CUSTOM_NODES: "Custom nodes"}
_OWN_OPTION = {OUTPUT: "--output-directory", INPUT: "--input-directory", MODELS: "--models-directory",
               TEMP: "--temp-directory", USER: "--user-directory"}
_BASE = "--base-directory"
MARK = "rcl-folder "

_DRIVE = re.compile(r"^[A-Za-z]:\\")
# \\server\share: a share mounted in WSL, or WSL's own \\wsl.localhost\distro. Not \\?\ or \\.\ (devices).
_SHARE = re.compile(r"^\\\\[^\\.][^\\]*\\[^\\]+")


def folder_options(args: list[str], known: set[str]) -> dict[str, str]:
    """The folder options of a command line, the way ComfyUI's argparse reads them: ``--opt value`` and
    ``--opt=value``, a shortened name when only one option starts with it, and the last one wins."""
    wanted = {_BASE, *_OWN_OPTION.values()}
    known = known | wanted
    found: dict[str, str] = {}
    for index, word in enumerate(args):
        if word == "--":
            break
        if not word.startswith("--"):
            continue
        name, joined, value = word.partition("=")
        if name not in known:
            matches = [n for n in known if n.startswith(name)]
            if len(matches) != 1:
                continue
            name = matches[0]
        if name not in wanted:
            continue
        if not joined:
            if index + 1 >= len(args) or args[index + 1].startswith("--"):
                continue
            value = args[index + 1]
        elif value.startswith("~"):
            value = "./" + value    # not the home folder, see above
        found[name] = value
    return found


def folder_rule(profile: Profile, catalog: Catalog, kind: str) -> tuple[str, str]:
    """(path, folder inside it) for one kind of folder. An empty path means the ComfyUI folder. A kind of ""
    gives the base directory itself."""
    known = {spec.name for spec in catalog.options} | {spec.name for spec in builtin_catalog().options}
    options = folder_options(tail_args(profile, catalog), known | set(MANAGED_OPTIONS))
    own = options.get(_OWN_OPTION.get(kind, ""), "")
    if own:
        return own, TEMP if kind == TEMP else ""   # ComfyUI adds "temp" to --temp-directory
    return options.get(_BASE, ""), kind


def windows_path(profile: Profile, catalog: Catalog, kind: str) -> str:
    """The folder of a configuration that runs on Windows; "" when it needs the ComfyUI folder and that is
    empty."""
    path, inside = folder_rule(profile, catalog, kind)
    if not ntpath.isabs(path) or not ntpath.splitdrive(path)[0]:
        folder = winlaunch.windows_folder(profile)
        if not folder:
            return ""
        path = ntpath.join(folder, path)
    return ntpath.normpath(ntpath.join(path, inside) if inside else path)


def wsl_script(profile: Profile, catalog: Catalog, kind: str) -> str:
    """A bash script (sent on stdin) that prints where the folder is, as a Windows path. It only looks:
    nothing is made."""
    path, inside = folder_rule(profile, catalog, kind)
    lines = [f"rcl_say() {{ printf '{MARK}%s %s\\n' \"$1\" \"$2\"; exit 0; }}", "rcl_main() {"]
    if path == "~" or path.startswith("~/"):
        lines.append(f"  rcl_path={quote_path(path)}")
    elif not path.startswith("/"):
        folder = profile.comfy_dir.strip()
        lines.append(f"  cd -- {quote_path(folder)} 2>/dev/null || rcl_say comfy {shlex.quote(folder)}")
        lines.append("  rcl_path=$(pwd -P)" + (f"/{shlex.quote(path)}" if path else ""))
    else:
        lines.append(f"  rcl_path={shlex.quote(path)}")
    if inside:
        lines.append(f"  rcl_path=$rcl_path/{inside}")
    lines += [
        "  rcl_path=$(realpath -sm -- \"$rcl_path\" 2>/dev/null || printf %s \"$rcl_path\")",
        "  cd -- \"$rcl_path\" 2>/dev/null || rcl_say missing \"$rcl_path\"",
        "  rcl_win=$(wslpath -w \"$(pwd -P)\") || rcl_say nowin \"$rcl_path\"",
        "  rcl_say ok \"$rcl_win\"",
        "}",
        "rcl_main </dev/null",
    ]
    return "\n".join(lines) + "\n"


def openable(path: str) -> bool:
    """Whether a path WSL answered with may be given to Windows: a drive path or a share (WSL's own, or
    a network share that is mounted in WSL)."""
    if not path or any(ord(ch) < 32 or ch in '"<>|*?' for ch in path):
        return False
    if ".." in path.split("\\"):
        return False
    return bool(_DRIVE.match(path) or _SHARE.match(path))


@dataclass(frozen=True)
class Answer:
    path: str = ""      # the folder to open
    error: str = ""     # or why not, in plain words


def parse_answer(kind: str, code: int, out: str, err: str = "") -> Answer:
    """What the script printed. ``code`` -1: WSL did not answer in time or could not be run."""
    what = LABELS[kind]
    for line in reversed(out.splitlines()):
        if not line.startswith(MARK):
            continue
        word, _, rest = line[len(MARK):].rstrip("\r").partition(" ")
        if word == "ok":
            if openable(rest):
                return Answer(path=rest)
            return Answer(error=f"Windows cannot open this {what} folder: {rest}")
        if word == "comfy":
            return Answer(error=f"The ComfyUI folder was not found: {rest}")
        if word == "missing":
            return Answer(error=f"The {what} folder does not exist: {rest}")
        if word == "nowin":
            return Answer(error=f"WSL could not turn this into a Windows path: {rest}")
    if code == -1:
        return Answer(error=f"WSL did not answer, so the {what} folder was not opened.")
    said = next((t.strip() for t in (out + "\n" + err).splitlines() if t.strip()), f"exit code {code}")
    return Answer(error=f"WSL could not look for the {what} folder: {said}")


def as_folder(path: str) -> str:
    """With a closing backslash, so Windows can only take it as a folder, never as a program to run."""
    return path if path.endswith("\\") else path + "\\"
