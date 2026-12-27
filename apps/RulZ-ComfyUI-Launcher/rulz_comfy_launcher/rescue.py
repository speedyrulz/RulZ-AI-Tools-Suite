"""Queue rescue: the waiting jobs of a server that is restarted are saved, taken off it, and queued again on the
new one. Pure logic, no Qt and no sockets: ``rescuehttp.py`` carries the requests out.

A mistake here loses a job or renders it twice, so whenever something is not certain the old server keeps running,
or the job stays in its file for the user to decide about. Nothing is guessed.

**The steps** are "flows": objects whose ``run()`` is a generator. It yields ``Request`` (answered with an
``Answer``), ``Pause`` and ``Event`` (something to show), and returns an ``Outcome``. A book has one flow at a time:
another one that is started meanwhile returns at once and changes nothing.

- ``LookFirst``  what a restart would mean, for the question before it. Changes nothing.
- ``TakeOff``    save, take off the server, look again until nothing new is there. Only its outcome with
  ``stop_now`` allows the caller to stop the server, and then at once. In every other case the jobs are back.
- ``PutBack``    after ``stop_now``, when the server is not stopped after all.
- ``Send``       queue the jobs again: by itself on the restarted server (``auto``), or because the user said so.

**The old server's output.** Between the last look and the end of the server a job can arrive or the running one can
finish, and only its output shows that. The caller gives ``book.old_server_said`` all of it from the moment it starts
``TakeOff`` until the server has ended, and then calls ``book.old_server_ended`` once and shows the text it returns.
What came before the last look does not count, so nothing needs to be held back. When that call is missing, or
``heard=False``, the job that was rendering is left to the user.

**The file** (one for each rescue, next to the config file, readable by the current user only) is written whole and
flushed once, before anything is taken off; after that each change is one more flushed line with a checksum.
What it says is never more certain than what is true: "sending" is written before a job is sent.

**Never twice.** ComfyUI does not refuse a job it already has. So each job is sent with an id and with a mark in its
``extra_data`` (older versions choose their own id, but always give ``extra_data`` back). When an answer is lost, the
server is asked for them. Found: done. Not found is no proof (the request may still be on its way), so the job is then
left to the user. The other way round an id alone proves nothing either, because a program can use one again: a job
that was not sent from here is the one in the history only with the same number and time as well.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import time
import uuid
import zlib
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Generator, Iterable
from urllib.parse import quote

from .model import READ_TRIES, try_again
from .privatefile import restrict_to_user, write_private_file

# -- limits ------------------------------------------------------------------
MAX_BYTES = 64 * 1024 * 1024       # of one answer, and of one file
MAX_JOBS = 1000                    # in one rescue
MAX_FILES = 20                     # rescues that still have jobs
MAX_CLASSES = 400                  # different node types looked up
READ_SECONDS = 10.0
SEND_SECONDS = 120.0               # the first job may already be loading its model
TAKE_OFF_SECONDS = 45.0
PUT_BACK_SECONDS = 60.0            # and for each job PER_JOB_SECONDS more
PER_JOB_SECONDS = 0.5
LOOK_UP_SECONDS = 20.0             # a server that needs longer to say which jobs have ended is not touched
READY_SECONDS = 60.0               # for the restarted server's first answer
MAX_ROUNDS = 5                     # of taking jobs off: a browser with auto-queue adds one each time
LOOK_PAUSES = (0.5, 2.0, 5.0)      # before each look for a job whose answer was lost
MAX_LOST_ANSWERS = 3               # then sending stops
RETRY_PAUSE = 0.5

FILE_VERSION = 1
FILE_MARK = ".rescue-"
FILE_SUFFIX = ".jobs"
MARK_KEY = "rulz_rescue"           # in extra_data: which saved job(s) this one is
MAX_MARKS = 8
SIGNIN_KEYS = ("auth_token_comfy_org", "api_key_comfy_org")
_SIGNIN_INPUTS = {key.upper() for key in SIGNIN_KEYS}
_RENDER_PREFIX = "RulZ Studio/"    # RulZ Render names its output files so (the app's old name)

# -- why a job cannot be saved ------------------------------------------------
SKIP_RENDER = "render"             # RulZ Render follows its own jobs and marks them as lost
SKIP_SIGNIN = "signin"             # needs the ComfyUI sign-in, which the server does not give back
SKIP_UNKNOWN = "unknown"           # it cannot be told whether it needs the sign-in
SKIP_MERGE = "merge"               # RulZ Model Merger follows its own merges
SKIP_VALUE = "value"               # it cannot be told how to send one of its values so that it stays the same
_OTHER_APPS = (SKIP_RENDER, SKIP_MERGE)   # a new one does not end a restart: its app knows that it is lost

# -- states of a saved job ----------------------------------------------------
SAVED = "saved"                    # in the file; it may still be on the old server
OFF = "off"                        # certainly off the old server, and it never started
RUNNING = "running"                # was rendering when the old server was stopped, and is wanted again
SENDING = "sending"                # sent, or about to be
QUEUED = "queued"                  # a server has it
GONE = "gone"                      # finished or cancelled on the old server
REFUSED = "refused"                # the server said no
UNSURE = "unsure"                  # it may have been rendered or queued already: only the user decides
STATES = (SAVED, OFF, RUNNING, SENDING, QUEUED, GONE, REFUSED, UNSURE)
_DONE = (QUEUED, GONE)

WHY_STARTED = "It had started to render when the server was restarted."
WHY_RAN = "It was rendering when the server was stopped, and it may have finished just before that."
WHY_UNSEEN = ("It was rendering when the server was stopped, and the server's output does not show whether it had "
              "finished.")
WHY_UNCHECKED = "The server did not answer before this job could be checked, so it may have been rendered already."
WHY_CLOSED = "The launcher closed before it could check this job, so it may have been rendered already."
WHY_DAMAGED = "The end of the file of saved jobs is damaged, so this job may have been queued already."
WHY_LOST = "The server did not say whether it took this job, so it may be queued already."

_CONTROL = re.compile(r"[^ -~\u00a0-\ufffd]+")


class Refused(Exception):
    """A step cannot go on. The text is for the user and holds nothing from a job."""


class StoreError(Refused):
    """The file of saved jobs could not be written or read."""


# -- what flows and their driver exchange ---------------------------------------
@dataclass(frozen=True)
class Request:
    method: str
    path: str
    body: dict | None = field(default=None, repr=False)
    seconds: float = READ_SECONDS
    max_bytes: int = MAX_BYTES


UNSENT = "unsent"                  # certain: not one byte of the request left
LOST = "lost"                      # no (complete) answer; the server may have carried it out
TOO_BIG = "too big"


@dataclass(frozen=True)
class Answer:
    """``status`` is None when there was no complete answer; ``error`` says how then. ``data`` is the JSON, or None
    for an answer that is no JSON (ComfyUI answers a delete with an empty body)."""
    status: int | None = None
    data: Any = field(default=None, repr=False)
    error: str = ""


@dataclass(frozen=True)
class Pause:
    seconds: float


@dataclass(frozen=True)
class Event:
    """Progress. ``text`` is ready to show; it has counts, never anything from a job."""
    kind: str                      # "saving", "removing", "putting back", "queueing"
    done: int
    total: int
    text: str


@dataclass(frozen=True)
class Outcome:
    ok: bool
    text: str = ""                 # what to tell the user; "" when there is nothing to say
    stop_now: bool = False         # TakeOff only: stop the server now, without another question
    counts: dict[str, int] = field(default_factory=dict)   # jobs by state
    left: int = 0                  # jobs that stay in the file and are offered
    reasons: tuple[str, ...] = ()  # why they stay, or were queued without all of their outputs, each once
    partial: int = 0               # jobs that were queued without some of their outputs


Flow = Generator[Any, Any, Any]


# -- the server's queue ---------------------------------------------------------
@dataclass(frozen=True)
class Item:
    """One job as ``/queue`` gives it."""
    number: float
    id: str
    prompt: dict = field(repr=False)
    extra: dict = field(repr=False)
    outputs: list = field(repr=False)

    @property
    def order(self) -> tuple[float, str]:
        """ComfyUI's queue is a heap of tuples: the number, then the id, decide."""
        return self.number, self.id

    @property
    def time(self) -> float | None:
        """When the server got it, in the versions that say so. With the number it tells apart two jobs with one id."""
        return _time(self.extra.get("create_time"))

    @property
    def key(self) -> tuple[str, float, float | None]:
        """This job and no other: a program can use an id again."""
        return self.id, self.number, self.time

    @property
    def marks(self) -> list[str]:
        return _marks(self.extra)


@dataclass(frozen=True)
class QueueView:
    running: tuple[Item, ...]
    waiting: tuple[Item, ...]      # in the order in which they would run


_STRANGE = "This version of ComfyUI describes its queue in a way the launcher does not know."


def _number(value) -> bool:
    try:
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:                  # a whole number that no float can hold
        return False


def _time(value) -> float | None:
    return value if _number(value) else None


def _marks(extra) -> list[str]:
    marks = extra.get(MARK_KEY) if isinstance(extra, dict) else None
    return [m for m in marks if isinstance(m, str)] if isinstance(marks, list) else []


def _ended_job(entry) -> tuple[float, float | None, dict, list] | None:
    """Number, time, extra_data and outputs from an entry of ``/history``; None when it is not understood."""
    prompt = entry.get("prompt") if isinstance(entry, dict) else None
    if (not isinstance(prompt, list) or len(prompt) < 5 or not _number(prompt[0]) or not isinstance(prompt[3], dict)
            or not isinstance(prompt[4], list)):
        return None
    return prompt[0], _time(prompt[3].get("create_time")), prompt[3], prompt[4]


def _ended_jobs(data) -> dict[str, tuple[float, float | None]] | None:
    """The same from ``/api/jobs``, by id; None unless it is certainly the whole list."""
    jobs = data.get("jobs") if isinstance(data, dict) else None
    pages = data.get("pagination") if isinstance(data, dict) else None
    if not isinstance(jobs, list) or not isinstance(pages, dict) or pages.get("has_more") is not False:
        return None
    found = {}
    for job in jobs:
        if (not isinstance(job, dict) or not isinstance(job.get("id"), str) or not _number(job.get("priority"))
                or not isinstance(job.get("status"), str)):
            return None
        if job["status"] not in ("pending", "in_progress"):
            found[job["id"]] = job["priority"], _time(job.get("create_time"))
    return found


def _item(raw) -> Item:
    # (number, id, prompt, extra_data, outputs), and in some versions the sign-in as a sixth, which is not kept.
    if not isinstance(raw, list) or len(raw) not in (5, 6):
        raise Refused(_STRANGE)
    number, job_id, prompt, extra, outputs = raw[:5]
    if (not _number(number) or not isinstance(job_id, str) or not 0 < len(job_id) <= 200
            or not isinstance(prompt, dict) or not prompt or not isinstance(extra, dict)
            or not isinstance(outputs, list) or not outputs or not all(isinstance(o, str) for o in outputs)):
        raise Refused(_STRANGE)
    if not all(isinstance(n, dict) and isinstance(n.get("class_type"), str) for n in prompt.values()):
        raise Refused(_STRANGE)
    return Item(number, job_id, prompt, extra, outputs)


def read_queue(data) -> QueueView:
    """The jobs from a ``/queue`` answer. Raises Refused for anything that is not exactly understood."""
    if not isinstance(data, dict):
        raise Refused(_STRANGE)
    running, waiting = data.get("queue_running"), data.get("queue_pending")
    if not isinstance(running, list) or not isinstance(waiting, list):
        raise Refused(_STRANGE)
    view = QueueView(tuple(_item(r) for r in running), tuple(sorted((_item(r) for r in waiting),
                                                                    key=lambda i: i.order)))
    ids = [i.id for i in view.running + view.waiting]
    if len(set(ids)) != len(ids):
        raise Refused("Two jobs in the queue have the same id, so they cannot be told apart.")
    return view


def needs_signin(data, node_class: str) -> bool | None:
    """From ``/object_info/<class>``: does this node get the ComfyUI sign-in? None: the server does not say."""
    info = data.get(node_class) if isinstance(data, dict) else None
    if not isinstance(info, dict):
        return None
    if info.get("api_node") is True:
        return True
    inputs = info.get("input")
    if not isinstance(inputs, dict):
        return None
    hidden = inputs.get("hidden")
    for value in hidden.values() if isinstance(hidden, dict) else ():
        value = value[0] if isinstance(value, (list, tuple)) and value else value
        if isinstance(value, str) and value in _SIGNIN_INPUTS:
            return True
    return False


_DYNAMIC = re.compile(r"COMFY_(?!MATCHTYPE|MULTITYPED)\w+_V\d+")
_WRAP = "__value__"


@dataclass(frozen=True)
class Node:
    """What ``/object_info`` says about a node type, as far as it matters here."""
    signin: bool
    inputs: frozenset[str]         # the inputs that the server checks and may change
    dynamic: frozenset[str]        # those of them that bring other inputs with them, under names not listed here


def read_node(data, node_class: str) -> Node | None:
    """None: the server does not say enough."""
    signin = needs_signin(data, node_class)
    if signin is None:
        return None
    groups = data[node_class].get("input")
    names, dynamic = set(), set()
    for group in ("required", "optional"):
        found = groups.get(group) if isinstance(groups, dict) else None
        for name, kind in found.items() if isinstance(found, dict) else ():
            names.add(name)
            kind = kind[0] if isinstance(kind, list) and kind else None
            if isinstance(kind, str) and _DYNAMIC.fullmatch(kind):
                dynamic.add(name)
    return Node(signin, frozenset(names), frozenset(dynamic))


def _is_link(value) -> bool:
    """ComfyUI's own test (is_link in comfy_execution/graph_utils.py)."""
    return (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
            and isinstance(value[1], (int, float)))


def _inputs(node: dict) -> dict:
    inputs = node.get("inputs")
    return inputs if isinstance(inputs, dict) else {}


def _checked(prompt: dict, outputs: list, nodes: dict[str, Node | None]) -> dict[str, bool]:
    """The nodes that the server has checked for these outputs: all that they are linked to through known inputs.
    False: perhaps, because the link is at an input that ``/object_info`` does not list."""
    found: dict[str, bool] = {}
    todo = [(key, True) for key in outputs]
    while todo:
        key, sure = todo.pop()
        if key not in prompt or key in found and found[key] >= sure:
            continue
        found[key] = sure
        info = nodes[prompt[key]["class_type"]]
        for name, value in _inputs(prompt[key]).items():
            if _is_link(value) and (name in info.inputs or info.dynamic):
                todo.append((value[0], sure and name in info.inputs and name not in info.dynamic))
    return found


def sendable(prompt: dict, outputs: list, nodes: dict[str, Node | None]) -> dict | None:
    """The prompt as it must be sent to become what it is now, or None when that cannot be told.

    A list in a prompt is a link to another node. A client that means a list as a value sends ``{"__value__": [...]}``
    and the server puts the bare list in its place when it checks the prompt (validate_inputs in execution.py). So
    exactly those must be packed again. It does that only at inputs it knows, of nodes that the outputs need. What
    looks like a link to a node that is not there was a value too, but the server would not run it as one."""
    odd = [(key, name, value) for key, node in prompt.items() for name, value in _inputs(node).items()
           if (value[0] not in prompt if _is_link(value) else
               isinstance(value, list) or isinstance(value, dict) and _WRAP in value)]
    if not odd:
        return prompt
    checked, out = _checked(prompt, outputs, nodes), dict(prompt)
    for key, name, value in odd:
        info = nodes[prompt[key]["class_type"]]
        if key not in checked or (name not in info.inputs and not info.dynamic):
            continue                       # the server leaves it alone, so it was sent like this
        if not checked[key] or name not in info.inputs or name in info.dynamic or _is_link(value):
            return None
        out[key] = {**out[key], "inputs": {**out[key]["inputs"], name: {_WRAP: value}}}
    return out


def _bare(prompt: dict) -> dict:
    """For comparing: a prompt with every packed value unpacked."""
    def value_of(value):
        while isinstance(value, dict) and _WRAP in value:
            value = value[_WRAP]
        return value
    return {key: {**node, "inputs": {name: value_of(v) for name, v in _inputs(node).items()}}
            for key, node in prompt.items()}


def log_shows_jobs(argv) -> bool:
    """Whether a ComfyUI started like this prints "got prompt" and "Prompt executed": not when ``--verbose`` asks for
    warnings or errors only. Anything that is not clear counts as no."""
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        return False
    words = iter(argv[1:] + ["--"])
    word = next(words)
    while word != "--":
        name, equals, value = word.partition("=")
        values, word = [value] if equals else [], next(words, "--")
        while not word.startswith("-"):
            values.append(word)
            word = next(words, "--")
        # argparse also takes the start of a name. Two values are a level and a file: not about the output.
        if len(name) > 2 and "--verbose".startswith(name) and len(values) != 2:
            if len(values) > 1 or values and values[0] not in ("DEBUG", "DETAIL", "INFO"):
                return False
    return True


def is_merge_job(item: Item) -> bool:
    """A merge of RulZ Model Merger. The pictures it renders for its grids are ordinary jobs."""
    info = item.extra.get("extra_pnginfo")
    return isinstance(info, dict) and "modelmerger_recipe" in info


def is_render_job(item: Item, client_ids: Iterable[str] = ()) -> bool:
    """A job of RulZ Render: sent under its client id, or saving under the file names it gives its own jobs. Such a
    name together with a workflow is a Render picture that the user opened in the browser: an ordinary job."""
    client = item.extra.get("client_id")
    if isinstance(client, str) and client and client in client_ids:
        return True
    if "extra_pnginfo" in item.extra:
        return False
    return any(isinstance(value, str) and value.startswith(_RENDER_PREFIX)
               for node in item.prompt.values() if isinstance(node.get("inputs"), dict)
               for name, value in node["inputs"].items() if name == "filename_prefix")


def render_client_ids(app_data: str | None = None) -> frozenset[str]:
    """The client id of the RulZ Render on this PC (nothing when it is not installed). Only reads its settings."""
    base = app_data if app_data is not None else os.environ.get("APPDATA")
    if not base:
        return frozenset()
    try:
        with open(Path(base) / "RulZ Studio" / "settings.json", "rb") as f:
            client = json.loads(f.read(4 * 1024 * 1024)).get("clientId")
    except (OSError, ValueError, AttributeError, RecursionError):
        return frozenset()
    return frozenset([client]) if isinstance(client, str) and len(client) >= 8 else frozenset()


def skip_reason(item: Item, nodes: dict[str, Node | None], client_ids: Iterable[str] = ()) -> str:
    """Why this job cannot be saved, or ""."""
    if is_render_job(item, client_ids):
        return SKIP_RENDER
    if is_merge_job(item):
        return SKIP_MERGE
    found = [nodes.get(node["class_type"]) for node in item.prompt.values()]
    if any(node is not None and node.signin for node in found):
        return SKIP_SIGNIN
    if None in found:
        return SKIP_UNKNOWN
    return "" if sendable(item.prompt, item.outputs, nodes) is not None else SKIP_VALUE


# -- the look before the question -------------------------------------------------
@dataclass(frozen=True)
class Look:
    """What "restart, and queue the jobs again" would mean right now. ``refused``: why it cannot be offered."""
    waiting_ids: frozenset[str] = frozenset()          # would be saved
    running_ids: frozenset[str] = frozenset()
    skipped: tuple[tuple[str, str], ...] = ()          # (id, reason) of waiting jobs that would be lost
    running_skipped: tuple[str, ...] = ()              # reasons why a running job could not be queued again
    refused: str = ""
    nodes: dict[str, Node | None] = field(default_factory=dict, repr=False)
    log_shows_jobs: bool = False                       # see ``log_note``
    client_ids: frozenset[str] = frozenset()
    told: frozenset[tuple] = field(default=frozenset(), repr=False)      # ``Item.key`` of ``skipped``
    was_running: frozenset[tuple] = field(default=frozenset(), repr=False)

    @property
    def can_offer(self) -> bool:
        return not self.refused and bool(self.waiting_ids)

    @property
    def can_save_running(self) -> bool:
        return not self.refused and bool(self.running_ids) and not self.running_skipped

    @property
    def log_note(self) -> str:
        """For the question, or "". A running job that is wanted again is then always left to the user."""
        return "" if self.log_shows_jobs else (
            "This server does not print its jobs (see --verbose), so the launcher cannot tell whether a job arrives, "
            "or the running one finishes, while the server is being stopped.")

    def lost_lines(self) -> list[str]:
        """The waiting jobs that a restart loses whatever is chosen, for the question."""
        count = {reason: 0 for reason in (SKIP_RENDER, SKIP_MERGE, SKIP_SIGNIN, SKIP_UNKNOWN, SKIP_VALUE)}
        for _id, reason in self.skipped:
            count[reason] += 1
        lines = []
        if count[SKIP_RENDER]:
            them = "it" if count[SKIP_RENDER] == 1 else "them"
            lines.append(f"{_jobs(count[SKIP_RENDER])} from RulZ Render. Render shows {them} as lost, and you can "
                         f"send {them} again there.")
        if count[SKIP_MERGE]:
            one = count[SKIP_MERGE] == 1
            lines.append(f"{count[SKIP_MERGE]} merge{'' if one else 's'} from RulZ Model Merger. Start "
                         f"{'it' if one else 'them'} again there.")
        if count[SKIP_SIGNIN]:
            lines.append(f"{_jobs(count[SKIP_SIGNIN])} with paid ComfyUI API nodes. ComfyUI does not give the "
                         "sign-in back.")
        if count[SKIP_UNKNOWN]:
            lines.append(f"{_jobs(count[SKIP_UNKNOWN])} with a node that the server gives no details about, so it "
                         "is not known whether a sign-in is needed.")
        if count[SKIP_VALUE]:
            lines.append(f"{_jobs(count[SKIP_VALUE])} with a value that the server does not give back clearly, so it "
                         "could become a different job.")
        return lines


def summarize(view: QueueView, nodes: dict[str, Node | None], client_ids: Iterable[str] = (),
              shows_jobs: bool = False) -> Look:
    """The pure part of the look: sorts the jobs of a queue into what can be saved and what cannot."""
    client_ids = frozenset(client_ids)
    reasons = {i.id: skip_reason(i, nodes, client_ids) for i in view.running + view.waiting}
    return Look(
        waiting_ids=frozenset(i.id for i in view.waiting if not reasons[i.id]),
        running_ids=frozenset(i.id for i in view.running),
        skipped=tuple((i.id, reasons[i.id]) for i in view.waiting if reasons[i.id]),
        running_skipped=tuple(reasons[i.id] for i in view.running if reasons[i.id]),
        nodes=dict(nodes), log_shows_jobs=shows_jobs, client_ids=client_ids,
        told=frozenset(i.key for i in view.waiting if reasons[i.id]),
        was_running=frozenset(i.key for i in view.running))


def _jobs(count: int, kind: str = "") -> str:
    return f"{count} {kind + ' ' if kind else ''}job{'' if count == 1 else 's'}"


# -- the file -------------------------------------------------------------------
@dataclass(eq=False)
class Saved:
    """One job in the file."""
    index: int
    id: str
    number: float
    prompt: dict = field(repr=False)
    extra: dict = field(repr=False)
    outputs: list = field(repr=False)
    time: float | None = None      # when the old server got it
    state: str = SAVED
    why: str = ""
    run: str = ""                  # the server run it was sent to
    sent_id: str = ""              # and the id it was given then

    @property
    def key(self) -> tuple[str, float, float | None]:
        return self.id, self.number, self.time

    @property
    def order(self) -> tuple[float, str]:
        return self.number, self.id


def _keep_extra(extra: dict) -> dict:
    """Without the sign-in (older versions show it) and the time, which the server sets."""
    return {k: v for k, v in extra.items() if k not in SIGNIN_KEYS and k != "create_time"}


def _line(record: dict) -> bytes:
    text = json.dumps(record, separators=(",", ":")).encode("ascii")   # ASCII: any odd character survives
    return b"%08x " % zlib.crc32(text) + text + b"\n"


def _record(line: bytes) -> dict | None:
    if len(line) < 10 or line[8:9] != b" ":
        return None
    try:
        if int(line[:8], 16) != zlib.crc32(line[9:]):
            return None
        record = json.loads(line[9:])
    except (ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


class Book:
    """The saved jobs of one rescue and their file."""

    def __init__(self, path: Path, token: str, profile_id: str, name: str, old_run: str, made: str):
        self.path = path
        self.token = token
        self.profile_id = profile_id
        self.name = name
        self.old_run = old_run
        self.made = made
        self.jobs: list[Saved] = []
        self.ready = False         # taken off in this session, to the last step: what the states say is current
        self.auto = False          # may still be sent by itself, by the restart it was made for
        self.doubt = False         # a delete was sent whose answer never came: it might still be carried out
        self.busy = False          # a flow works on it
        self.arrived_late = 0      # jobs the old server took since the last look was asked for
        self._executed = False     # and whether one has finished since then
        self._listening = False
        self._tail = ""
        self._good = 0             # length of the file that is known to be good
        self._on_disk = False

    # -- reading --------------------------------------------------------------
    @property
    def left(self) -> list[Saved]:
        """Jobs that are not dealt with, in the order in which they would run."""
        return sorted((j for j in self.jobs if j.state not in _DONE), key=lambda j: j.order)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for job in self.jobs:
            out[job.state] = out.get(job.state, 0) + 1
        return out

    def reasons(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(j.why for j in self.left if j.why))

    @property
    def unsure(self) -> int:
        """Jobs of which it is not certain that they were never rendered or queued."""
        return sum(1 for j in self.left if not self._certain(j))

    def _certain(self, job: Saved) -> bool:
        return job.state in (OFF, REFUSED) or (job.state == RUNNING and self.ready)

    @property
    def can_put_back(self) -> bool:
        """After ``stop_now``, until the old server has ended."""
        return self.ready and self._listening

    @property
    def leaving(self) -> bool:
        """The jobs are on their way off the old server, which is going to be stopped. Not any more once they go back
        to it (cancelled, or refused), from the first moment of that."""
        return self._listening

    def by_id(self) -> dict[str, Saved]:
        return {j.id: j for j in self.jobs}

    def mark(self, job: Saved) -> str:
        return f"{self.token}/{job.index}"

    # -- writing --------------------------------------------------------------
    def _header(self) -> dict:
        return {"rescue": FILE_VERSION, "token": self.token, "profile": self.profile_id, "name": self.name,
                "run": self.old_run, "made": self.made}

    def look_begins(self) -> None:
        """The queue is about to be asked for. What the old server prints from now on may be missing in the answer."""
        self._listening, self.arrived_late, self._executed = True, 0, False

    def finished_taking(self) -> None:
        self.ready = self.auto = True
        if self._executed:
            self._running_unsure(WHY_RAN)

    def not_restarting(self) -> None:
        """The old server goes on, or a new one has the jobs: nothing is sent by itself any more."""
        self.ready = self.auto = self._listening = False
        self.arrived_late = 0

    def settle(self, unchecked: str = WHY_UNCHECKED) -> None:
        """Nobody follows these jobs any more, so what was going on with them is not certain."""
        self.not_restarting()
        for job in self.jobs:
            if job.state in (SAVED, SENDING, RUNNING):
                job.why = {SAVED: unchecked, SENDING: WHY_LOST, RUNNING: WHY_RAN}[job.state]
                job.state = UNSURE

    def add(self, items: list[Item]) -> None:
        """Save more jobs. When this returns they are safely on the disk; when it raises, none of them is saved."""
        first = len(self.jobs)
        if first + len(items) > MAX_JOBS:
            raise Refused(f"There are more than {MAX_JOBS} jobs, too many to save.")
        jobs = [Saved(first + n, i.id, i.number, i.prompt, _keep_extra(i.extra), i.outputs, i.time)
                for n, i in enumerate(items)]
        data = b"".join(_line({"job": j.index, "id": j.id, "number": j.number, "prompt": j.prompt,
                               "extra": j.extra, "outputs": j.outputs, "time": j.time}) for j in jobs)
        if self._good + len(data) > MAX_BYTES:
            raise Refused(f"The jobs are larger than {MAX_BYTES // 1024 ** 2} MB together, too much to save.")
        if self._on_disk:
            self._append(data)
        else:
            self._create(_line({**self._header(), "jobs": len(jobs)}) + data)
        self.jobs += jobs

    def set(self, job: Saved, state: str, why: str = "", run: str | None = None, sent_id: str | None = None) -> None:
        self.set_all([job], state, why, run, sent_id)

    def set_all(self, jobs: list[Saved], state: str, why: str = "", run: str | None = None,
                sent_id: str | None = None) -> None:
        """Write a new state, then use it. Raises StoreError when it could not be written; the old one stays."""
        if not jobs:
            return
        self._append(b"".join(_line({"set": j.index, "state": state, "why": why,
                                     "run": j.run if run is None else run,
                                     "sent": j.sent_id if sent_id is None else sent_id}) for j in jobs))
        for job in jobs:
            job.state, job.why = state, why
            job.run = job.run if run is None else run
            job.sent_id = job.sent_id if sent_id is None else sent_id

    def note(self, job: Saved, state: str, why: str = "", run: str | None = None, sent_id: str | None = None) -> None:
        """Like ``set``, for what has happened already: it is used even when it cannot be written. The file then
        says "sending", which is read as unsure."""
        try:
            self.set(job, state, why, run, sent_id)
        except StoreError:
            job.state, job.why = state, why
            job.run = job.run if run is None else run
            job.sent_id = job.sent_id if sent_id is None else sent_id

    def _create(self, data: bytes) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_private_file(self.path, data)
            # Read back: this is the only copy of the jobs in a moment.
            with open(self.path, "r+b") as f:
                ok = f.read() == data
                os.fsync(f.fileno())
            if not ok:
                raise OSError("it is not complete")
        except OSError as exc:
            self._unlink()
            raise StoreError(f"The jobs could not be saved ({_os_text(exc)}).") from None
        self._on_disk, self._good = True, len(data)

    def _append(self, data: bytes) -> None:
        try:
            with open(self.path, "r+b") as f:
                f.truncate(self._good)      # what an interrupted write left behind
                f.seek(self._good)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except OSError as exc:
            raise StoreError(f"The file of saved jobs could not be written ({_os_text(exc)}).") from None
        self._good += len(data)

    def _unlink(self) -> None:
        try:
            self.path.unlink()
            self._on_disk = False
        except FileNotFoundError:
            self._on_disk = False
        except OSError:
            pass

    def discard(self) -> None:
        """Nothing in it is needed any more. A file that cannot be deleted now says so itself."""
        if self._on_disk:
            try:
                self._append(_line({"void": True}))
            except StoreError:
                pass
            self._unlink()
        self.jobs = []
        self.not_restarting()

    def tidy(self) -> None:
        """Delete the file once every job is dealt with."""
        if self._on_disk and not self.left:
            self._unlink()

    # -- the old server's last words -------------------------------------------
    def old_server_said(self, text: str) -> None:
        """Give it everything the old server prints, from the moment ``TakeOff`` starts until the server has ended.
        Any pieces will do. It is ignored when it does not matter."""
        if not self._listening:
            return
        lines = (self._tail + text).split("\n")
        self._tail = lines.pop()[-500:]
        for line in lines:
            if "got prompt" in line:
                self.arrived_late += 1
            elif "Prompt executed in" in line:
                # It can be the line of an earlier job, so the running one is not dropped, only left to the user.
                self._executed = True
                if self.ready:
                    self._running_unsure(WHY_RAN)

    def old_server_ended(self, heard: bool = True) -> str:
        """Call it once when the old server has ended after ``stop_now``, before the new one prints anything, and show
        the text it returns ("" for nothing), also when no job is left to send. ``heard=False``: its output did not
        (all) get here."""
        if self.busy or not self._listening:
            return ""                      # not between ``stop_now`` and the end of the server
        self.old_server_said("\n")
        if not heard:
            self._running_unsure(WHY_UNSEEN)
        late, self.arrived_late, self._listening = self.arrived_late, 0, False
        return (f"{_jobs(late)} may have arrived while the server was stopping and could not be saved." if late
                else "")

    def _running_unsure(self, why: str) -> None:
        for job in self.jobs:
            if job.state == RUNNING:
                self.note(job, UNSURE, why)

    # -- loading --------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> "Book | None":
        """The jobs of a file, None for one that is finished with. Raises ValueError for a damaged file, OSError
        when it cannot be read, StoreError when it must not be used."""
        with open(path, "rb") as f:
            data = f.read(MAX_BYTES * 2 + 1)
        if len(data) > MAX_BYTES * 2:
            raise ValueError("too large")
        lines = data.split(b"\n")
        torn = lines.pop()                 # b"" when the last line is complete
        records = [_record(line) for line in lines]
        good = len(data) - len(torn)
        bad_end = len(records) > 1 and records[-1] is None
        if bad_end:
            good -= len(lines[-1]) + 1
            records.pop()
        if not records or any(r is None for r in records):
            raise ValueError("damaged")
        head = records[0]
        version = head.get("rescue")
        if isinstance(version, int) and version > FILE_VERSION:
            raise StoreError("It was made by a newer version of the launcher.")
        try:
            if version != FILE_VERSION:
                raise ValueError("no header")
            book = cls(path, *(_text(head[k]) for k in ("token", "profile", "name", "run", "made")))
            for r in records[1:]:
                if "job" in r:
                    if r["job"] != len(book.jobs):
                        raise ValueError("order")
                    item = _item([r["number"], r["id"], r["prompt"], r["extra"], r["outputs"]])
                    book.jobs.append(Saved(r["job"], item.id, item.number, item.prompt, item.extra, item.outputs,
                                           _time(r["time"])))
                elif "set" in r:
                    if type(r["set"]) is not int or not 0 <= r["set"] < len(book.jobs) or r["state"] not in STATES:
                        raise ValueError("state")
                    job = book.jobs[r["set"]]
                    job.state, job.why, job.run, job.sent_id = r["state"], *(_text(r[k])
                                                                            for k in ("why", "run", "sent"))
                elif "void" in r:
                    book.jobs = []
                    break
                else:
                    raise ValueError("record")
            else:
                if type(head["jobs"]) is not int or len(book.jobs) < max(1, head["jobs"]):
                    raise ValueError("jobs are missing")
        except (KeyError, TypeError, IndexError, Refused):
            raise ValueError("damaged") from None
        book._on_disk, book._good = True, good
        book.settle(WHY_CLOSED)
        if bad_end:
            # A write that was interrupted has no line end, and its step was never taken. This is something else,
            # and it may hide that a job was sent. Written at once, because the next write replaces the damaged line.
            book.set_all([j for j in book.jobs if j.state in (OFF, REFUSED)], UNSURE, WHY_DAMAGED)
        return book if book.left else None


def _text(value) -> str:
    if not isinstance(value, str):
        raise ValueError("text")
    return value


def _os_text(exc: OSError) -> str:
    return exc.strerror or str(exc) or type(exc).__name__


class RescueStore:
    """The files of saved jobs that belong to one config file."""

    def __init__(self, config_path: Path):
        self._folder = Path(config_path).parent
        self._start = Path(config_path).stem + FILE_MARK
        self.books: list[Book] = []        # with jobs left, oldest first
        self.problems: list[str] = []      # files that could not be used (they are kept)

    def load(self) -> None:
        """Read what earlier sessions left, once at the start. A damaged file is renamed, never deleted."""
        self.books, self.problems = [], []
        try:
            names = sorted(p.name for p in self._folder.iterdir() if p.name.startswith(self._start))
        except OSError:
            return
        tries = READ_TRIES
        for name in names:
            path = self._folder / name
            if name.endswith(FILE_SUFFIX + ".tmp"):
                _quiet_unlink(path)        # never finished, so nothing was taken off a server for it
            if not name.endswith(FILE_SUFFIX):
                continue
            try:
                try_again(lambda: restrict_to_user(path), tries)
                book = try_again(lambda: Book.load(path), tries)
            except ValueError:
                aside = path.with_name(f"{name}.broken-{secrets.token_hex(3)}")
                try:
                    os.rename(path, aside)
                except OSError:
                    aside = path
                self.problems.append(f"The file of saved jobs {aside.name} is damaged. It was kept, but it cannot "
                                     "be used.")
                continue
            except (OSError, StoreError) as exc:
                text = _os_text(exc) if isinstance(exc, OSError) else str(exc)
                self.problems.append(f"The file of saved jobs {name} cannot be used: {text}")
                tries = 1                  # the launcher is starting: not a wait for each of many files
                continue
            if book is None:
                _quiet_unlink(path)
            else:
                self.books.append(book)
        self.books.sort(key=lambda b: b.made)

    def open_books(self, profile_id: str | None = None) -> list[Book]:
        """The rescues that still have jobs (of one configuration, or of all), for the offer. Not one that is being
        worked on."""
        self.books = [b for b in self.books if b.busy or b.left]
        return [b for b in self.books if not b.busy and profile_id in (None, b.profile_id)]

    @property
    def full(self) -> bool:
        return len([b for b in self.books if b.left]) + len(self.problems) >= MAX_FILES

    def new(self, profile_id: str, name: str, old_run: str) -> Book:
        """A rescue of its own file, so it never overwrites the jobs of an earlier one. Nothing is written yet."""
        if self.full:
            raise Refused("There are too many saved jobs of earlier restarts. Queue them again or discard them first.")
        token = secrets.token_hex(8)
        key = hashlib.sha256(profile_id.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        path = self._folder / f"{self._start}{key}-{token}{FILE_SUFFIX}"
        return Book(path, token, profile_id, name, old_run, datetime.now().isoformat(timespec="microseconds"))

    def keep(self, book: Book) -> None:
        if book not in self.books:
            self.books.append(book)


def _quiet_unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


# -- flows ------------------------------------------------------------------------
_BUSY = "The saved jobs are being worked on already."
_SILENT = "The server does not answer now. It may be loading a model."


def _same_id(value: str) -> bool:
    """ComfyUI takes only ids in this form from a client (validate_job_id); older versions had others."""
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _refusal(data) -> str:
    """Why the server refused a job: kinds of error and node types only, never a value from the job."""
    data = data if isinstance(data, dict) else {}
    error = data.get("error") if isinstance(data.get("error"), dict) else {}
    kind = error.get("type")
    extra = error.get("extra_info") if isinstance(error.get("extra_info"), dict) else {}
    if kind == "missing_node_type" and isinstance(extra.get("class_type"), str):
        return f"The node type {_clean(extra['class_type'])} does not exist on the server any more."
    parts = _node_errors(data)
    if parts:
        return f"The server refused it: {parts}"
    return f"The server refused it{f' ({_clean(kind)})' if isinstance(kind, str) and kind else ''}."


def _node_errors(data: dict) -> str:
    """The node types and kinds of error in an answer to ``/prompt``, or ""."""
    parts = []
    nodes = data.get("node_errors")
    for node in nodes.values() if isinstance(nodes, dict) else ():
        if not isinstance(node, dict):
            continue
        errors = node.get("errors")
        kinds = [_clean(e.get("type")) for e in errors if isinstance(e, dict)] if isinstance(errors, list) else []
        parts.append(f"{_clean(node.get('class_type'))} ({', '.join(dict.fromkeys(kinds)) or 'error'})")
    parts = list(dict.fromkeys(parts))
    return "; ".join(parts[:3]) + (" and more." if len(parts) > 3 else ".") if parts else ""


def _outputs_lost(data: dict, outputs: list) -> bool:
    """ComfyUI took a job: did it leave out some of these outputs? Older versions also check, and complain about,
    outputs that the job never had."""
    nodes = data.get("node_errors")
    if not nodes:
        return False
    for node in nodes.values() if isinstance(nodes, dict) else (None,):
        hit = node.get("dependent_outputs") if isinstance(node, dict) else None
        if not isinstance(hit, list) or not hit or any(o in outputs for o in hit):
            return True
    return False


def _clean(value) -> str:
    return _CONTROL.sub(" ", value).strip()[:80] if isinstance(value, str) else "?"


class _Flow:
    """What the flows share. ``cancel`` is looked at between two requests, each of which has a time limit."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._cancelled = False
        self._api = ""                     # "/api" when the short addresses are gone
        self._until = math.inf
        self._patient = False              # ask again when a question to the server is not answered
        self._bulk: bool | None = None     # the server can list all ended jobs at once (None: not tried yet)
        self._cut: list[str] = []          # why outputs were left out, for each job that lost some

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> Flow:
        raise NotImplementedError

    def failed(self, text: str) -> Any:
        """The result when the launcher itself made a mistake."""
        return Outcome(False, f"{text} Jobs that were saved are still in their file.")

    def _nothing(self, book: Book, text: str) -> Outcome:
        """For a flow that must not start. It has changed nothing, also not the flags of the one that is running."""
        return Outcome(False, text, counts=book.counts(), left=len(book.left), reasons=book.reasons())

    # -- requests ----------------------------------------------------------------
    def _ask(self, method: str, path: str, body: dict | None = None, seconds: float = READ_SECONDS,
             short: bool = True) -> Flow:
        return (yield Request(method, (self._api if short else "") + path, body,
                              max(0.1, min(seconds, self._until - self._clock()))))

    def _get(self, path: str, what: str) -> Flow:
        """The answer to a question. ``_patient``: asks again until the time of this step is up."""
        while True:
            answer = yield from self._ask("GET", path)
            if answer.status == 200:
                return answer.data
            if answer.status in (404, 405) and not self._api:
                self._api = "/api"
                continue
            if answer.error == TOO_BIG:
                raise Refused(f"The {what} is larger than {MAX_BYTES // 1024 ** 2} MB, too much to read.")
            if not self._patient or self._clock() + RETRY_PAUSE >= self._until:
                raise Refused(_SILENT if answer.status is None
                              else f"The server did not give its {what} (HTTP {answer.status}).")
            yield Pause(RETRY_PAUSE)

    def _queue(self) -> Flow:
        return read_queue((yield from self._get("/queue", "queue")))

    def _history(self, job_id: str) -> Flow:
        """The entry of one job in the history as (number, time, extra_data, outputs), or None."""
        data = yield from self._get("/history/" + quote(job_id, safe="", errors="replace"), "history")
        if not isinstance(data, dict):
            raise Refused("The server did not give its history.")
        if job_id not in data:
            return None
        entry = _ended_job(data[job_id])
        if entry is None:
            raise Refused("This version of ComfyUI describes its history in a way the launcher does not know.")
        return entry

    def _all_ended(self) -> Flow:
        """Number and time of every job in the history, by id, in one small answer (``/history`` itself can be
        hundreds of MB). None when the server cannot say it: older versions, or an entry that it trips over."""
        tries = 3 if self._bulk else 1     # it could a moment ago
        while self._bulk is not False:
            answer = yield from self._ask("GET", "/api/jobs", short=False)
            found = _ended_jobs(answer.data) if answer.status == 200 else None
            self._bulk = self._bulk or found is not None
            if found is not None:
                return found
            tries -= 1
            if not tries or self._clock() + RETRY_PAUSE >= self._until:
                break
            yield Pause(RETRY_PAUSE)
        return None

    def _index(self, jobs: list[Saved]) -> Flow:
        """``_all_ended`` when that is less work than asking for each of these jobs."""
        if sum(not j.sent_id for j in jobs) < 4:
            return None
        return (yield from self._all_ended())

    def _measure(self, items: list[Item]) -> Flow:
        """Raises Refused when the server is so slow that this many jobs could not be followed or put back in time.
        Better now than after they were taken off."""
        begin = self._clock()
        yield from self._history(items[-1].id)       # also: can it be asked which jobs have ended?
        each, count = self._clock() - begin, len(items)
        yield from self._all_ended()
        if (each * count > (PUT_BACK_SECONDS + PER_JOB_SECONDS * count) / 2
                or not self._bulk and each * count > LOOK_UP_SECONDS):
            raise Refused(f"The server answers too slowly now to save {_jobs(count)}.")

    def _learn(self, nodes: dict[str, Node | None], items: Iterable[Item]) -> Flow:
        """Look up the node types that are not known yet. True when there were any."""
        classes = dict.fromkeys(n["class_type"] for i in items for n in i.prompt.values())
        new = [c for c in classes if c not in nodes]
        if len(new) + len(nodes) > MAX_CLASSES:
            raise Refused("The jobs use too many different node types to check.")
        for node_class in new:
            self._go_on()
            answer = yield from self._ask("GET", "/object_info/" + quote(node_class, safe="", errors="replace"))
            if answer.status is None:
                raise Refused(_SILENT)
            nodes[node_class] = read_node(answer.data, node_class) if answer.status == 200 else None
        return bool(new)

    def _go_on(self) -> None:
        if self._cancelled:
            raise Refused("Cancelled.")
        if self._clock() >= self._until:
            raise Refused("It took too long.")

    # -- one job ------------------------------------------------------------------
    @staticmethod
    def _on_server(book: Book, job: Saved, items: Iterable[Item]) -> Item | None:
        """The job among these: by our mark, or by an id with the same work (an id alone can be another job's)."""
        mark = book.mark(job)
        for item in items:
            if mark in item.marks:
                return item
            if (item.id in (job.id, job.sent_id) and set(item.outputs) == set(job.outputs)
                    and _bare(item.prompt) == _bare(job.prompt)):
                return item
        return None

    def _ended(self, book: Book, job: Saved, index: dict | None = None) -> Flow:
        """The outputs of a job that is neither waiting nor running when it is in the history, else None."""
        if job.sent_id:
            mark = book.mark(job)
            entry = yield from self._history(job.sent_id)
            answer = None if entry else (yield from self._ask("GET", "/history?max_items=20"))   # it chose the id
            newest = answer.data if answer and answer.status == 200 and isinstance(answer.data, dict) else {}
            for found in [entry] if entry else map(_ended_job, newest.values()):
                if found and mark in _marks(found[2]):
                    return found[3]
        if index is not None:
            number, when = index.get(job.id, (None, None))
        else:
            entry = yield from self._history(job.id)
            number, when = entry[:2] if entry else (None, None)
        # The id can have been used before: only with the same number and time it is this job.
        same = number is not None and number == job.number and (None in (when, job.time) or when == job.time)
        return job.outputs if same else None

    def _body(self, book: Book, job: Saved, number: float | None, new_id: bool) -> dict:
        extra = dict(job.extra)
        old = extra.get(MARK_KEY)
        extra[MARK_KEY] = [*(old if isinstance(old, list) else []), book.mark(job)][-MAX_MARKS:]
        body: dict[str, Any] = {"prompt": job.prompt, "extra_data": extra,
                                "partial_execution_targets": job.outputs,
                                "prompt_id": job.id if _same_id(job.id) and not new_id else str(uuid.uuid4())}
        if isinstance(extra.get("client_id"), str):
            body["client_id"] = extra["client_id"]           # the browser that shows its progress
        if isinstance(extra.get("workflow_metadata"), dict):
            body["workflow_metadata"] = extra["workflow_metadata"]   # the server reads it only from here
        if number is not None:
            body["number"] = number
        return body

    def _send(self, book: Book, job: Saved, run: str, number: float | None, new_id: bool = False) -> Flow:
        """Send one job. True when the answer was lost and it is not known where the job is. Raises Refused when
        there is no use in going on; the job's state in the file is right in every case."""
        before = job.state, job.why, job.run, job.sent_id
        body = self._body(book, job, number, new_id)
        book.set(job, SENDING, "", run, body["prompt_id"])   # raises when it cannot be written: nothing is sent
        while True:
            answer = yield from self._ask("POST", "/prompt", body, SEND_SECONDS)
            if answer.error != UNSENT:
                break
            if self._cancelled or self._clock() + RETRY_PAUSE >= self._until:
                book.note(job, *before)
                raise Refused("The server cannot be reached.")
            yield Pause(RETRY_PAUSE)
        status, data = answer.status, answer.data
        if status == 200 and isinstance(data, dict) and isinstance(data.get("prompt_id"), str):
            if _outputs_lost(data, job.outputs):
                self._cut.append(f"The server left out some outputs: {_node_errors(data) or 'it does not say why.'}")
            book.note(job, QUEUED, "", run, data["prompt_id"])
            return False
        if status in (400, 413, 422):
            book.note(job, REFUSED, _refusal(data) if status != 413 else "The server refused it: it is too large.")
            return False
        if status is not None and 300 <= status < 500 and status != 408:
            book.note(job, *before)
            raise Refused(f"The server does not take jobs (HTTP {status}).")
        # No answer, a server error, or an answer that says nothing: the job may be there, or get there yet.
        found = yield from self._find(book, job)
        if found:
            if set(job.outputs) - set(found):
                self._cut.append("The server left out some outputs.")
            book.note(job, QUEUED)
            return False
        book.note(job, UNSURE, WHY_LOST)
        if found is None:
            raise Refused(_SILENT)
        return True

    def _find(self, book: Book, job: Saved) -> Flow:
        """Look a few times for a job whose answer was lost: its outputs, or [] when it is not there. None: the
        server did not answer that either."""
        found, self._patient = None, False
        for seconds in LOOK_PAUSES:
            yield Pause(seconds)
            try:
                view = yield from self._queue()
                item = self._on_server(book, job, view.running + view.waiting)
                found = item.outputs if item else (yield from self._ended(book, job)) or []
            except Refused:
                continue
            if found:
                break
        self._patient = True
        return found

    def _cut_text(self) -> str:
        return f"{_jobs(len(self._cut))} {'was' if len(self._cut) == 1 else 'were'} queued without some outputs."

    # -- taking off and putting back --------------------------------------------------
    def _sort_missing(self, book: Book, missing: list[Saved], index: dict | None) -> Flow:
        """Jobs that are neither waiting nor running: finished, or taken off. Each one is looked up: a short job can
        start and finish between two requests. One that was seen running did start, whatever the history says.
        What was found out is written even when this ends too early."""
        gone, off, ran = [], [], []

        def write():
            book.set_all(gone, GONE)
            book.set_all(off, OFF)
            book.set_all(ran, UNSURE, WHY_RAN)
        try:
            for job in missing:
                if self._clock() >= self._until:
                    raise Refused("It took too long.")
                if (yield from self._ended(book, job, index)) is not None:
                    gone.append(job)
                else:
                    (ran if job.state in (RUNNING, UNSURE) else off).append(job)
        except Refused:
            write()
            raise
        write()

    def _delete(self, jobs: Iterable[Saved]) -> Flow:
        """From the last to the first: a job that starts meanwhile is then the one that was next anyway."""
        ids = [j.id for j in sorted(jobs, key=lambda j: j.order, reverse=True)]
        answer = yield from self._ask("POST", "/queue", {"delete": ids})
        return answer.status == 200

    def _put_back(self, book: Book, why: str) -> Flow:
        """Give the old server its jobs again, with the numbers they had. When a delete is in doubt it could still
        be carried out, and then it must not hit a job that was put back: those get new ids."""
        doubt = book.doubt
        book.not_restarting()                          # from here on, also when this is dropped
        self._until = self._clock() + PUT_BACK_SECONDS + PER_JOB_SECONDS * len(book.left)
        self._cancelled, self._patient = False, True   # this is what a cancel leads to
        problem = ""
        try:
            while True:
                view = yield from self._queue()
                waiting = [j for j in book.left if self._on_server(book, j, view.waiting)]
                if waiting and doubt:
                    done = yield from self._delete(waiting)
                    if self._clock() >= self._until:
                        raise Refused(_SILENT)
                    if not done:
                        yield Pause(RETRY_PAUSE)
                    continue
                there = [j for j in book.left if j in waiting or self._on_server(book, j, view.running)]
                book.set_all(there, QUEUED)
                break
            missing = [j for j in book.left if j.state in (SAVED, RUNNING, UNSURE)]
            index = yield from self._index(missing)
            if index is not None:
                yield from self._sort_missing(book, missing, index)
            todo = [j for j in book.left if j.state == OFF or j.state != REFUSED and index is None]
            until, lost = self._until, 0
            for n, job in enumerate(todo):
                if self._clock() >= until:
                    raise Refused("It took too long.")
                self._until = max(until, self._clock() + READ_SECONDS)   # never sent without time for the answer
                yield Event("putting back", n, len(todo), f"Putting {_jobs(len(todo))} back")
                if job.state != OFF:                   # one by one, so that a slow server has some of them back
                    yield from self._sort_missing(book, [job], None)
                if job.state != OFF:
                    continue                           # it has finished, or that is not certain
                lost += yield from self._send(book, job, book.old_run, job.number, new_id=doubt)
                if lost >= MAX_LOST_ANSWERS:
                    raise Refused(_SILENT)
        except Refused as exc:
            problem = str(exc)
        book.settle()
        book.tidy()
        left = len(book.left)
        text = f"The server was not restarted: {why}"
        if left:
            text += (f" {_jobs(left)} could not be put back and {'is' if left == 1 else 'are'} kept in a file."
                     + (f" {problem}" if problem and problem != why else ""))
        if self._cut:
            text += " " + self._cut_text()
        return Outcome(False, text, counts=book.counts(), left=left, reasons=_once(book.reasons(), self._cut),
                       partial=len(self._cut))


def _once(*reasons: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(text for some in reasons for text in some))


class LookFirst(_Flow):
    """Returns a ``Look``. For the question before a restart; it changes nothing on the server or the disk."""

    def __init__(self, client_ids: Iterable[str] = (), clock: Callable[[], float] = time.monotonic,
                 seconds: float = READ_SECONDS):
        super().__init__(clock)
        self._client_ids = frozenset(client_ids)
        self._until = clock() + seconds

    def run(self) -> Flow:
        try:
            view = yield from self._queue()
            items = view.running + view.waiting
            if len(items) > MAX_JOBS:
                raise Refused(f"There are more than {MAX_JOBS} jobs, too many to save.")
            nodes: dict[str, Node | None] = {}
            yield from self._learn(nodes, items)
            look = summarize(view, nodes, self._client_ids, log_shows_jobs((yield from self._argv())))
            if look.waiting_ids:
                yield from self._measure([i for i in view.waiting if i.id in look.waiting_ids])
        except Refused as exc:
            return Look(refused=str(exc))
        return look

    def _argv(self) -> Flow:
        """How the server was started. Older versions do not say it."""
        answer = yield from self._ask("GET", "/system_stats")
        system = answer.data.get("system") if answer.status == 200 and isinstance(answer.data, dict) else None
        return system.get("argv") if isinstance(system, dict) else None

    def failed(self, text: str) -> Look:
        return Look(refused=text)


class TakeOff(_Flow):
    """Save the waiting jobs and take them off the server. See the module's text for what the outcome means.

    ``asked`` is the look the user's answer was about. Anything that would be lost and was not in it ends this:
    the user must be asked again. A waiting job that has started meanwhile is not lost either: with
    ``with_running`` it goes first in line like the running one, else it stays in the file, for the user."""

    def __init__(self, store: RescueStore, book: Book, asked: Look, with_running: bool,
                 clock: Callable[[], float] = time.monotonic):
        super().__init__(clock)
        self._store = store
        self.book = book
        self._asked = asked
        self._with_running = with_running
        self._nodes = dict(asked.nodes)

    def run(self) -> Flow:
        book = self.book
        if book.busy or book.ready or book.jobs:
            return self._nothing(book, "The server was not restarted: its jobs are being saved already.")
        self._until = self._clock() + TAKE_OFF_SECONDS
        self._deleted = False
        book.busy = True
        self._store.keep(book)
        try:
            try:
                yield from self._take()
            except Refused as exc:
                if not self._deleted:
                    book.discard()             # every job is still on the server
                    return Outcome(False, f"The server was not restarted: {exc}")
                return (yield from self._put_back(book, str(exc)))
            book.finished_taking()
            count = len(book.left)
            book.tidy()
            return Outcome(True, f"Saved {_jobs(count)}." if count else "", stop_now=True, counts=book.counts(),
                           left=count, reasons=book.reasons())
        finally:
            book.busy = False

    def _take(self) -> Flow:
        book = self.book
        state, why = (UNSURE, WHY_STARTED) if not self._with_running else (
            (RUNNING, "") if self._asked.log_shows_jobs else (UNSURE, WHY_UNSEEN))
        rounds, refused, measured = 0, False, False
        while True:
            self._go_on()
            book.look_begins()
            view = yield from self._queue()
            if (yield from self._learn(self._nodes, view.running + view.waiting)):
                continue                   # that took time: the queue may have changed
            waiting, running = self._sort(view)
            known = book.by_id()
            for item in waiting + running:
                job = known.get(item.id)
                if job is not None and (job.key != item.key or job.outputs != item.outputs
                                        or job.prompt != item.prompt):
                    raise Refused("A job on the server has changed.")
            if waiting and not measured:
                yield from self._measure(waiting)
                measured = True
                continue                   # that took time too
            new = [i for i in running + waiting if i.id not in known]
            if new:
                yield Event("saving", 0, len(new), f"Saving {_jobs(len(new), 'waiting' if waiting else '')}")
                book.add(new)
                known = book.by_id()
            back = [known[i.id] for i in waiting if known[i.id].state != SAVED]
            book.set_all(back, SAVED)
            now = {i.id for i in running}
            started = [j for j in book.jobs if j.id in now and j.state != state]
            book.set_all(started, state, why)
            if waiting:
                self._go_on()
                rounds += 1
                if rounds > MAX_ROUNDS:
                    if refused:
                        raise Refused("The server did not take the jobs off its queue.")
                    raise Refused("New jobs keep arriving. Turn auto-queue off in the browser, or wait for the "
                                  "queue.")
                yield Event("removing", 0, len(waiting), f"Taking {_jobs(len(waiting))} off the server")
                self._deleted = self._patient = True
                refused = not (yield from self._delete(known[i.id] for i in waiting))
                book.doubt = book.doubt or refused
                continue
            missing = [j for j in book.left if j.id not in now and j.state != OFF and j.why != WHY_RAN]
            if not started and not missing:
                self._go_on()              # cancelled during that last look
                return                     # it found nothing new, and the file says how things are
            if missing:
                yield from self._sort_missing(book, missing, (yield from self._index(missing)))

    def _sort(self, view: QueueView) -> tuple[list[Item], list[Item]]:
        """The waiting and running jobs to save. Raises Refused for a loss that the user was not told about."""
        waiting, running = [], []
        for item in view.waiting:
            reason = skip_reason(item, self._nodes, self._asked.client_ids)
            if not reason:
                waiting.append(self._to_send(item))
            elif reason not in _OTHER_APPS and item.key not in self._asked.told:
                raise Refused("A new job arrived that cannot be saved.")
        for item in view.running:
            reason = skip_reason(item, self._nodes, self._asked.client_ids)
            if not reason:
                if self._with_running or item.key not in self._asked.was_running:
                    running.append(self._to_send(item))
            elif reason not in _OTHER_APPS and item.key not in self._asked.was_running:
                raise Refused("A job with paid nodes has started." if reason == SKIP_SIGNIN
                              else "A job that cannot be saved has started.")
        return waiting, running

    def _to_send(self, item: Item) -> Item:
        return replace(item, prompt=sendable(item.prompt, item.outputs, self._nodes))


class PutBack(_Flow):
    """The server was not stopped after ``stop_now``: give it its jobs again. This works once, and from its start on
    nothing is sent by itself any more, also when it is dropped. ``why``: for the outcome's text."""

    def __init__(self, book: Book, clock: Callable[[], float] = time.monotonic, why: str = "it was cancelled."):
        super().__init__(clock)
        self.book = book
        self._why = why

    def run(self) -> Flow:
        if self.book.busy:
            return self._nothing(self.book, _BUSY)
        if not self.book.can_put_back:
            return self._nothing(self.book, "There is nothing to put back now.")
        self.book.busy = True
        try:
            return (yield from self._put_back(self.book, self._why))
        finally:
            self.book.busy = False


class Send(_Flow):
    """Queue the saved jobs again on the server run ``run`` (any text that is different for each start).

    ``auto``: only right after ``stop_now`` in this session, for the restart it was made for (``token`` and
    ``profile_id`` must match) and on another run than the old one. They go before everything that is queued on the
    new server by then, except jobs the user puts at the front.

    Otherwise the user asked for it: the jobs go to the end of the queue. ``with_unsure``: also those that may have
    been rendered or queued already, after the user was told so."""

    def __init__(self, book: Book, run: str, auto: bool = False, token: str = "", profile_id: str = "",
                 with_unsure: bool = False, clock: Callable[[], float] = time.monotonic):
        super().__init__(clock)
        self.book = book
        self._run_id = run
        self._auto = auto
        self._match = token == book.token and profile_id == book.profile_id
        self._with_unsure = with_unsure and not auto

    def run(self) -> Flow:
        book = self.book
        same = self._run_id == book.old_run
        if book.busy:
            return self._nothing(book, _BUSY)
        if book.ready and same:            # what it took now would end with it
            return self._nothing(book, "The server is being restarted.")
        if self._auto and not (book.ready and book.auto and self._match):
            return self._nothing(book, "The jobs are not queued again by themselves.")
        self._late = book.old_server_ended(heard=False)    # "" when the caller has called it, as it should
        book.busy = True
        try:
            return (yield from self._go())
        finally:
            book.busy = False

    def _go(self) -> Flow:
        book = self.book
        ready = book.ready                 # a job that was rendering ended with the old run
        book.not_restarting()              # once: whatever happens now, the rest is up to the user
        sent, problem = 0, ""
        self._patient = True
        try:
            self._until = self._clock() + READY_SECONDS
            view = yield from self._queue()
            here = view.running + view.waiting
            self._until = self._clock() + READY_SECONDS + PER_JOB_SECONDS * len(book.left)
            todo, unsure = [], []
            for job in book.left:
                certain = job.state in (OFF, REFUSED) or (job.state == RUNNING and ready)
                if self._on_server(book, job, here):
                    book.set(job, QUEUED)
                elif not certain:
                    unsure.append(job)
                elif job.state != REFUSED or not self._auto:
                    todo.append(job)
            index = yield from self._index(unsure)
            for job in unsure:
                self._go_on()
                if (yield from self._ended(book, job, index)) is not None:
                    book.set(job, QUEUED)
                    continue
                if job.state != UNSURE:
                    book.set(job, UNSURE, {RUNNING: WHY_RAN, SAVED: WHY_UNCHECKED}.get(job.state, WHY_LOST))
                if self._with_unsure:
                    todo.append(job)
            todo.sort(key=lambda j: (j.state != RUNNING, *j.order))
            lost = 0
            for n, job in enumerate(todo):
                yield Event("queueing", n, len(todo), f"Queued {n} of {len(todo)} again")
                if self._cancelled:
                    raise Refused("Cancelled.")
                # Between -1 and 0: the new server numbers its own jobs 0, 1, 2 and those at the front -1, -2.
                number = (n + 1) / (len(todo) + 1) - 1 if self._auto else None
                self._until = self._clock() + SEND_SECONDS + READY_SECONDS
                lost += yield from self._send(book, job, self._run_id, number, new_id=self._run_id == book.old_run)
                sent += job.state == QUEUED
                if lost >= MAX_LOST_ANSWERS:
                    raise Refused(_SILENT)
            if todo:
                yield Event("queueing", len(todo), len(todo), f"Queued {sent} of {len(todo)} again")
        except Refused as exc:
            problem = str(exc)
        book.settle()
        book.tidy()
        return self._end(sent, problem)

    def _end(self, sent: int, problem: str) -> Outcome:
        book = self.book
        left = len(book.left)
        parts = [f"{_jobs(sent)} queued again." if sent else "", self._cut_text() if self._cut else ""]
        if left:
            parts.append(f"{_jobs(left)} {'is' if left == 1 else 'are'} still saved.")
        parts += [problem, self._late]
        return Outcome(not left and not problem and not self._cut, " ".join(p for p in parts if p),
                       counts=book.counts(), left=left, reasons=_once(book.reasons(), self._cut),
                       partial=len(self._cut))
