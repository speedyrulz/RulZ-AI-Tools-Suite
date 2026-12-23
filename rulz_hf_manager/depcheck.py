"""Checks that the installed libraries match requirements.txt. Run by the start scripts: python -m rulz_hf_manager.depcheck

Exit 0: every requirement is installed within its bounds and the libraries import. Exit 1: one plain line says what is
missing or too old, and the start script runs pip. Anything this check cannot read counts as "not satisfied" (pip then
runs, which is harmless). Standard library only: it runs before anything is known to be installed.

Importing the libraries takes about half a second, on every start. So a check that passed inside a virtual environment is
remembered there (``STAMP``), and while Python, requirements.txt, this file and everything directly in site-packages are
exactly as they were, the next start does not repeat it."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Callable

STAMP = Path(sys.prefix) / '.rulz-hf-depcheck'
REQUIREMENTS = Path(__file__).resolve().parent.parent / 'requirements.txt'
_NAME = re.compile(r'^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$')
_SPEC = re.compile(r'^(>=|<=|==|!=|>|<)\s*(\d+(?:\.\d+)*)(?:(?:a|b|c|rc|dev|post|\+)\S*)?$')  # 2.5.0rc1 -> 2.5.0: only the leading digits count
_PRE = re.compile(r'[._-]?(?:alpha|beta|preview|pre|rc|dev|a|b|c)', re.IGNORECASE)  # after the numbers: pre-release
_PLATFORM_MARKER = re.compile(r'''sys_platform\s*==\s*["']([A-Za-z0-9]+)["']''')  # the only environment marker used
# The tray icon's packages: wanted on Windows but never a reason to refuse to start (the launcher installs them when it
# can and falls back to a console window when it cannot).
OPTIONAL_PACKAGES = {'pystray', 'pillow'}
_VERSION =re.compile(r'^\s*(\d+(?:\.\d+)*)')


def _parse(version: str) -> tuple[int, ...] | None:
    m = _VERSION.match(version)
    return tuple(int(p) for p in m.group(1).split('.')) if m else None


def _padded(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)), b + (0,) * (n - len(b))


def satisfies(installed: str, spec: str) -> bool:
    """True when the installed version meets one specifier such as '>=2.4'. Unparseable or unsupported: False."""
    have = _parse(installed)
    m = _SPEC.match(spec.strip())
    if have is None or m is None:
        return False
    op, bound = m.group(1), _parse(m.group(2))
    a, b = _padded(have, bound)
    if a == b and _PRE.match(installed[_VERSION.match(installed).end():]):
        return False  # a pre-release of the bound's own number is below that release: let pip decide
    return {'>=': a >= b, '<=': a <= b, '==': a == b, '!=': a != b, '>': a > b, '<': a < b}[op]


def read_requirements(path: Path = REQUIREMENTS) -> list[str]:
    return path.read_text(encoding='utf-8-sig').splitlines()


def applies_here(marker: str) -> bool:
    """False for a requirement whose marker names another platform (pystray; sys_platform == "win32" is skipped on
    Linux). Any marker this check does not understand counts as applying: pip decides."""
    m = _PLATFORM_MARKER.search(marker)
    return m is None or m.group(1) == sys.platform


def installed_version(name: str) -> str | None:
    from importlib import metadata  # here: the quick path does not need it

    for candidate in (name, name.replace('_', '-'), name.replace('-', '_')):
        try:
            return metadata.version(candidate)
        except metadata.PackageNotFoundError:
            continue
    return None


def _imports_work() -> bool:
    try:
        import nicegui, huggingface_hub  # noqa: F401, E401
    except Exception:  # noqa: BLE001
        return False
    return True


def problem(lines: list[str], version_of: Callable[[str], str | None] = installed_version,
            imports_ok: Callable[[], bool] = _imports_work) -> str | None:
    """None when everything is fine, else one line saying what is wrong."""
    for raw in lines:
        line, _, marker = raw.split('#', 1)[0].partition(';')
        line = line.strip()
        if not line or not applies_here(marker):
            continue
        m = _NAME.match(line)
        if m is None:
            return f'cannot read the requirement "{line}"'
        name, rest = m.group(1), m.group(2).strip()
        if name.lower() in OPTIONAL_PACKAGES:
            continue
        have = version_of(name)
        if have is None:
            return f'{name} is not installed'
        for spec in [s for s in rest.split(',') if s.strip()]:
            if not satisfies(have, spec):
                return f'{name} {have} does not meet {spec.strip()} (requirements.txt: {line})'
    if not imports_ok():
        return 'nicegui or huggingface_hub is installed but cannot be imported'
    return None


def fingerprint() -> str | None:
    """Everything a passed check depends on, as text; None when it cannot be told (or outside a virtual environment).
    Installing, upgrading or removing any package changes a name or a time directly in site-packages. Every other folder
    Python looks in counts too (PYTHONPATH, a .pth file), except the app's own."""
    if sys.prefix == sys.base_prefix:
        return None
    try:
        out = [sys.version, sys.prefix, Path(__file__).read_text(encoding='utf-8'),
               REQUIREMENTS.read_text(encoding='utf-8-sig')]
        app = os.path.realpath(REQUIREMENTS.parent)
        for folder in dict.fromkeys(sys.path):
            out.append(folder)
            if os.path.isfile(folder):  # a zip
                out.append(f'{os.stat(folder).st_mtime_ns} {os.stat(folder).st_size}')
            if not os.path.isdir(folder) or os.path.realpath(folder) in (app, os.path.join(app, 'rulz_hf_manager')):
                continue
            for name in sorted(os.listdir(folder)):
                if name != '__pycache__':  # filled while the app runs
                    out.append(f'{name} {os.lstat(os.path.join(folder, name)).st_mtime_ns}')
        return '\n'.join(out)
    except (OSError, ValueError):
        return None


def passed_before(now: str | None) -> bool:
    try:
        return now is not None and STAMP.read_text(encoding='utf-8') == now
    except (OSError, ValueError):
        return False


def remember(now: str | None) -> None:
    if now is None:
        return
    part = STAMP.with_name(f'{STAMP.name}.{os.getpid()}')
    try:
        part.write_text(now, encoding='utf-8', newline='\n')
        os.replace(part, STAMP)
    except (OSError, ValueError):  # a read-only folder: the next start checks again
        try:
            part.unlink()
        except OSError:
            pass


def main() -> int:
    now = fingerprint()  # before the check: a change made while it runs is checked at the next start
    if passed_before(now):
        return 0
    try:
        lines = read_requirements()
    except OSError as e:
        print(f'cannot read requirements.txt: {e}')
        return 1
    message = problem(lines)
    if message:
        print(message)
        return 1
    remember(now)
    return 0


if __name__ == '__main__':
    sys.exit(main())
