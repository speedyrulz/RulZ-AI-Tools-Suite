"""The custom node start-up report, read from what ComfyUI prints while it starts.

ComfyUI ends loading its custom nodes with a table:

    Import times for custom nodes:
       0.0 seconds: /home/you/ComfyUI/custom_nodes/a
       1.2 seconds (IMPORT FAILED): /home/you/ComfyUI/custom_nodes/b

and earlier, why a node failed ("Cannot import <path> module for custom nodes: <error>"). The output is fed
in pieces cut anywhere. Only a table that was read to its end gives a report; the names of each
configuration's last one are kept in a small file next to the config, to say what is new.

No Qt imports here, so this module can be unit-tested on its own.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .command import LOG_PREFIX
from .model import try_again
from .textstream import _ANSI, LineSplitter

SEEN_SUFFIX = ".startreports.json"
SLOWEST = 10
MAX_NODES = 2000             # rows of one table that are kept
MAX_REASONS = 500
MAX_REASON = 200             # characters of one reason
MAX_PARTIAL = 16000          # characters kept of a line that has not ended yet
FOREIGN_LINES = 40           # lines that are not rows, after the last row: the table has ended
LINES_AFTER_READY = 500      # without a table by then, there is none

_HEADER = "Import times for custom nodes:"
_GUI_LINE = "To see the GUI go to:"
_START_LINE = "Starting server"
_ADDRESS = re.compile(re.escape(_GUI_LINE) + r"\s*(\S*)")
_ROW = re.compile(r"^\s*(\d+(?:\.\d+)?) seconds( \(IMPORT FAILED\))?: (.+?)\s*$")
_LEVEL = re.compile(r"^\s*\[(?:DEBUG|DETAIL|INFO|WARNING|ERROR|CRITICAL)\] ?")
_TIME = re.compile(r"^\s*\[?\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?\]?(?: -)? ?")
_REASONS = (
    (re.compile(r"Cannot import (.+) module for custom nodes:(.*)$"), None),
    (re.compile(r"Error while calling comfy_entrypoint in (.+?):(?: |$)(.*)$"), None),
    (re.compile(r"Skip (.+) module for custom nodes due to the lack of NODE_CLASS_MAPPINGS"),
     "It has no NODE_CLASS_MAPPINGS or comfy_entrypoint."),
    (re.compile(r"comfy_entrypoint in (.+) is not callable, skipping"), "Its comfy_entrypoint cannot be called."),
    (re.compile(r"comfy_entrypoint in (.+) did not return a ComfyExtension"),
     "Its comfy_entrypoint did not return a ComfyExtension."),
    (re.compile(r"comfy_entrypoint in (.+) did not return a list of nodes"),
     "Its comfy_entrypoint did not return a list of nodes."),
)


FIRST, ADDRESS, AGAIN = "first", "address", "again"


class StartWatch:
    """Tells the starts of ComfyUI in one run apart: it can restart itself inside its process (ComfyUI-Manager does).

    Each start prints "Starting server" once and then "To see the GUI go to: <address>" for each address it listens
    on ("0.0.0.0,::" has two), and these lines can come in separate pieces. So an address line belongs to another
    start when "Starting server" came since the last one, or when that address was there already."""

    def __init__(self):
        self._lines = LineSplitter()
        self._announced = False
        self._addresses: set[str] = set()

    def feed(self, text: str) -> list[str]:
        """One entry for each address line that is complete now: the FIRST of the run, one more ADDRESS of the same
        start, or the server has started AGAIN."""
        found = []
        for line in self._lines.feed(text):
            line = _ANSI.sub("", line).rstrip()
            match = _ADDRESS.search(line)
            if match is None:
                self._announced = self._announced or line.endswith(_START_LINE)
                continue
            address, known = match.group(1), self._addresses
            if not known:
                kind = FIRST
            elif self._announced or address in known:
                kind = AGAIN
                known.clear()
            else:
                kind = ADDRESS
            known.add(address)
            self._announced = False
            found.append(kind)
        return found


def node_name(path: str) -> str:
    """The last part of a custom node's path (Linux or Windows)."""
    parts = [p for p in re.split(r"[\\/]+", path.strip()) if p]
    return parts[-1] if parts else path.strip()


def _short(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_REASON else text[:MAX_REASON - 3].rstrip() + "..."


@dataclass(frozen=True)
class Node:
    path: str
    seconds: float
    failed: bool = False
    reason: str = ""

    @property
    def name(self) -> str:
        return node_name(self.path)


@dataclass(frozen=True)
class ImportReport:
    nodes: tuple[Node, ...]

    @property
    def failed(self) -> list[Node]:
        return sorted((n for n in self.nodes if n.failed), key=lambda n: n.name.lower())

    @property
    def slowest(self) -> list[Node]:
        return sorted(self.nodes, key=lambda n: -n.seconds)[:SLOWEST]

    @property
    def names(self) -> set[str]:
        return {n.name for n in self.nodes}

    @property
    def total_seconds(self) -> float:
        return sum(n.seconds for n in self.nodes)


class ReportParser:
    """Reads one run's output. ``feed`` returns True when the report has just become complete."""

    def __init__(self):
        self.report: ImportReport | None = None
        self.done = False             # nothing more is read
        self._partial = ""
        self._reasons: dict[str, str] = {}
        self._reason_for = ""         # the node whose reason has not come yet: its error began with an empty line
        self._rows: list[Node] = []
        self._in_table = False
        self._tagged = False          # the rows carried a level tag such as [INFO]
        self._foreign = 0
        self._after_ready: int | None = None

    def feed(self, text: str) -> bool:
        if self.done:
            return False
        lines = (self._partial + text).split("\n")
        self._partial = lines.pop()[-MAX_PARTIAL:]
        for line in lines:
            self._line(line)
            if self.done:
                self._partial = ""
                self._reasons.clear()
                self._rows = []
                return self.report is not None
        return False

    def server_ready(self) -> None:
        """The server answers. The table can still be on its way, so reading goes on for a while."""
        if not self.done and self._after_ready is None:
            self._after_ready = 0

    def _line(self, line: str) -> None:
        # A carriage return rewrites the line (progress bars); CRLF just ends it.
        line = _ANSI.sub("", line.rstrip("\r").rsplit("\r", 1)[-1])
        tagged = False
        while True:
            level = _LEVEL.match(line)
            found = level or _TIME.match(line)
            if not found:
                break
            tagged = tagged or level is not None
            line = line[found.end():]
        text = line.strip()
        if text.startswith(LOG_PREFIX.strip()):
            return
        if not self._in_table:
            self._before_table(text, tagged)
            return
        row = _ROW.match(line)
        if row:
            path, failed = row.group(3), bool(row.group(2))
            if len(self._rows) < MAX_NODES:
                self._rows.append(Node(path, float(row.group(1)), failed,
                                       self._reasons.get(path, "") if failed else ""))
            self._tagged = self._tagged or tagged
            self._foreign = 0
        elif not text:
            # ComfyUI ends the table with an empty log message (tagged like the rows).
            if self._rows and (tagged or not self._tagged):
                self._complete()
        elif _GUI_LINE in text or text.startswith(_START_LINE):
            self._complete()
        else:
            self._foreign += 1
            if self._foreign >= FOREIGN_LINES:
                self._complete()

    def _before_table(self, text: str, tagged: bool) -> None:
        if text == _HEADER:
            self._in_table = True
            return
        if self._reason_for and (text or tagged):
            if not tagged:
                self._reasons[self._reason_for] = _short(text)
            self._reason_for = ""
        if "custom nodes" in text or "comfy_entrypoint" in text:
            for pattern, fixed in _REASONS:
                found = pattern.search(text)
                if found:
                    path = found.group(1)
                    if path in self._reasons or len(self._reasons) < MAX_REASONS:
                        reason = _short(fixed if fixed is not None else found.group(2))
                        self._reasons[path] = reason
                        self._reason_for = "" if reason else path
                    break
        if _GUI_LINE in text:
            self.done = True   # the table comes before this line: this start has none
        elif self._after_ready is not None:
            self._after_ready += 1
            self.done = self._after_ready >= LINES_AFTER_READY

    def _complete(self) -> None:
        if self._rows:
            self.report = ImportReport(tuple(self._rows))
        self.done = True


def new_since(report: ImportReport, previous: set[str] | None) -> list[str] | None:
    """Names that were not there at the last saved start, or None when there is none to compare with."""
    if previous is None:
        return None
    return sorted(report.names - previous, key=str.lower)


def _count(n: int) -> str:
    return f"{n} custom node{'' if n == 1 else 's'}"


def failed_text(report: ImportReport) -> str:
    n = len(report.failed)
    return f"{_count(n)} failed to load" if n else ""


def format_report(name: str, report: ImportReport, new: list[str] | None) -> str:
    failed = report.failed
    lines = [f"Start-up report for '{name}'", "",
             f"{_count(len(report.nodes))}, {report.total_seconds:.1f} seconds of import time. "
             + (f"{len(failed)} failed to load." if failed else "All of them loaded.")]
    if failed:
        lines += ["", "Failed to load"]
        lines += [f"  {n.name}: {n.reason or 'no reason was given, see the log'}" for n in failed]
    lines += ["", "Slowest"]
    lines += [f"  {n.seconds:6.1f} s  {n.name}" for n in report.slowest]
    if new is not None:
        lines += ["", "New since the last start"]
        lines += [f"  {n}" for n in new] or ["  Nothing new."]
    return "\n".join(lines) + "\n"


def seen_path(config_path: Path) -> Path:
    """Next to the config file and named after it, so each ``--config`` has its own."""
    config_path = Path(config_path)
    return config_path.with_name(config_path.stem + SEEN_SUFFIX)


class SeenStore:
    """The custom node names of each configuration's last whole table. A missing or broken file is empty. One
    that cannot be read now (another program holds it) is not written either: it has the other configurations'
    names. A file that cannot be written only means that nothing is called new next time."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def _read(self) -> dict[str, list[str]]:
        """Raises OSError when the file is there but cannot be read now."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, RecursionError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(key): [str(n) for n in value] for key, value in data.items() if isinstance(value, list)}

    def _write(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except (OSError, ValueError):
            pass

    def names(self, profile_id: str) -> set[str] | None:
        try:
            found = try_again(self._read).get(profile_id)
        except OSError:
            return None
        return None if found is None else set(found)

    def save(self, profile_id: str, names: set[str]) -> None:
        try:
            data = self._read()
        except OSError:
            return
        data[profile_id] = sorted(names)
        self._write(data)

    def remove(self, profile_id: str) -> None:
        try:
            data = self._read()
        except OSError:
            return
        if data.pop(profile_id, None) is not None:
            self._write(data)
