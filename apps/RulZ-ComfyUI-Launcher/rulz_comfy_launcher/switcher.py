""""Switch to this server": stop the servers in the way of a configuration, wait until they are gone, start it.

Pure logic, no Qt. The window implements ``Host`` with InstanceManager and RenderGuard, calls ``tick`` a few
times a second (and after state changes), and feeds the queue readings to ``reading``.

Call ``tick`` from the event loop, never from inside a manager signal: the manager emits ``state_changed``
before it handles a crash.

Rules:

* **In the way** is what ``validate_together`` calls a clash: the same port, or a shared GPU. Windows and WSL
  configurations share both. A waiting "least used GPU" start counts when it might take one of the target's cards.
* The caller checks the target itself (as if the servers in the way were gone) **before** ``begin``, so a
  target that cannot start stops nothing.
* The servers asked about are fixed at ``begin``. One that turns up later ends the switch; it is never stopped.
* A server that may be rendering goes through one question for all of them: now, when the queue is done, or
  cancel. Starts that have not happened yet are dropped with the answer. Running servers that are not rendering
  are stopped last, once no queue is waited for, so a cancel during a long wait costs nothing.
* An answer about a queue or a drive counts only while nothing has happened since. While a question is open it is
  thrown away and read again. A server whose latest reading
  is busy is never stopped unless the user chose "Switch now" for that very run of it.
* A second switch is refused while one is under way: replacing it would silently drop a wait the user was
  promised, with some servers already stopped for it.
* Nothing is ever force-stopped from here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

from .afterqueue import STOP, AfterQueue
from .command import validate_together
from .model import GPU_AUTO, GPU_CPU, GPU_LEAST, Profile

# What Server.state may be. A restart that waits, and a crash restart, count as QUEUED once the process is gone.
QUEUED = "queued"
STARTING = "starting"
RUNNING = "running"
STOPPING = "stopping"
CHECKING = "checking"

# Answers to the question (the same words as ui/stop_dialogs.py).
NOW = "now"
LATER = "later"
CANCEL = "cancel"

# Status.phase
LOOKING = "looking"
ASKING = "asking"
WAITING_QUEUE = "waiting for queue"
WAITING_STOP = "waiting for stop"
START = "starting"

# Result.kind
STARTED = "started"
CANCELLED = "cancelled"
FAILED = "failed"

# On top of a server's own stop timeout. The manager escalates by itself after that timeout (SIGTERM 5 s,
# SIGKILL 2 s, then wsl.exe; a server that keeps running is looked at again 10 s later).
STOP_MARGIN = 30.0
PORT_WAIT = 10.0     # a port may still be held for a moment after its server has ended
LOOK_LIMIT = 15.0    # a quick look that never answers


@dataclass(frozen=True)
class Server:
    """A server that is not stopped. ``settings``: those of its process, and those a waiting restart will use.
    ``run`` changes each time a new process is started for it, and at no other time."""
    id: str
    name: str
    state: str
    settings: tuple[Profile, ...]
    run: int = 0
    stop_timeout: int = 10
    restart_asked: bool = False   # a restart waits: for the old process, or for the queue

    @property
    def active(self) -> bool:
        return self.state != QUEUED


@dataclass(frozen=True)
class Question:
    target_name: str
    rendering: tuple[Server, ...]   # may be rendering
    idle: tuple[Server, ...]        # running and not rendering: stopped either way
    waiting: tuple[Server, ...]     # not started yet: will not start


@dataclass(frozen=True)
class Status:
    """For the list row, the header and the tray."""
    phase: str
    target_id: str
    target_name: str
    ids: tuple[str, ...]     # the servers waited for
    names: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Result:
    kind: str                # STARTED, CANCELLED or FAILED
    target_id: str
    target_name: str
    message: str
    stopped: tuple[str, ...]   # names of the servers that were stopped, or told to stop, for this switch


class Host(Protocol):
    def servers(self) -> list[Server]:
        """Every server that is running, starting, stopping, being checked, queued or waiting to restart."""

    def exists(self, server_id: str) -> bool:
        """The configuration has not been deleted."""

    def may_act(self) -> bool:
        """Not closing, and no question about a start, stop or exit is open (other than the switch's own)."""

    def look(self, server_ids: list[str], done: Callable[[set[str]], None]) -> None:
        """A fresh reading of these servers, then ``done(ids that may be rendering)`` by step 1's rule. ``done``
        may be called at once."""

    def rendering(self, server_id: str) -> bool:
        """Busy at its latest reading."""

    def ask(self, question: Question) -> str:
        """NOW, LATER or CANCEL. May run its own event loop."""

    def hold(self, server_id: str) -> None:
        """No crash restart for this run (called again at every tick)."""

    def release(self, server_id: str) -> None:
        """Take ``hold`` back, unless the user's own "stop when the queue is done" needs it."""

    def drop_restart(self, server_id: str, reason: str) -> None:
        """Drop a restart that waits for this server's queue."""

    def stop(self, server_id: str) -> None:
        """A clean stop; also drops a queued start, a crash restart and a restart. Must not call ``cancel``."""

    def port_in_use(self, port: int) -> bool:
        """Something accepts connections on this port now."""

    def prepare(self, payload: Any, done: Callable[[Any], None]) -> None:
        """Everything has stopped: read what ``start`` needs and takes a while, then ``done(reading)``. ``done``
        may be called at once."""

    def start(self, payload: Any, reading: Any) -> list[str]:
        """Check and start the target with the settings from the click, without any question. Returns why it
        was not started (empty: started)."""

    def log(self, server_id: str, message: str) -> None: ...

    def ended(self, result: Result) -> None:
        """Called once for each accepted switch."""


# -------------------------------------------------------------------- what is in the way
def might_take(waiting: Profile, target: Profile) -> bool:
    """Whether a "least used GPU" start, whose card is not picked yet, could land on a card of the target."""
    if target.gpu_mode == GPU_CPU:
        return False
    if target.gpu_mode == GPU_AUTO or not waiting.gpus:   # no allowed cards listed: any card
        return True
    return bool({g.uuid for g in waiting.gpus} & {g.uuid for g in target.gpus})


def _clashes(target: Profile, other: Profile) -> bool:
    if other.id == target.id:
        return False
    if validate_together([target], [other]):   # port errors and shared-GPU warnings
        return True
    return other.gpu_mode == GPU_LEAST and might_take(other, target)


def in_the_way(target: Profile, others: Iterable[Server]) -> list[Server]:
    return [s for s in others if s.id != target.id and any(_clashes(target, p) for p in s.settings)]


def refusal(target: Profile, servers: Iterable[Server]) -> str:
    """Why this configuration cannot be switched to ("" when it can). Also for the menus."""
    if target.gpu_mode == GPU_LEAST:
        return ("Switch is not available for \"Least used GPU\", because the card is only picked at the start. "
                "Choose a card to switch to this server.")
    own = next((s for s in servers if s.id == target.id), None)
    if own is None:
        return ""
    how = {QUEUED: "already waiting to start", STARTING: "already starting", RUNNING: "already running",
           STOPPING: "still stopping", CHECKING: "still being checked"}[own.state]
    return f"'{target.name}' is {how}."


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _names(names: Iterable[str]) -> str:
    """For sentences in the log and the messages: quoted."""
    return _join([f"'{n}'" for n in names])


# -------------------------------------------------------------------- the switch
class _Switch:
    def __init__(self, number: int, target: Profile, payload: Any, asked: list[Server], after: AfterQueue):
        self.number = number
        self.target = target
        self.payload = payload
        self.names = {s.id: s.name for s in asked}       # the servers this switch may stop
        self.runs: dict[str, int] = {}                  # their run when the answer was there
        self.phase = LOOKING
        self.after = after
        self.queue: list[str] = []                      # wait for the queue
        self.idle: list[str] = []                       # stopped once no queue is waited for
        self.deadline: dict[str, float] = {}            # stops under way: when they count as failed
        self.limit: dict[str, float] = {}
        self.sent: list[str] = []                       # told to stop by this switch
        self.gone: set[str] = set()
        self.held: set[str] = set()
        self.look: tuple | None = None                  # (serial, ids, since, result or None)
        self.serial = 0
        self.fresh = True                               # nothing has happened since the first look
        self.port_deadline: float | None = None
        self.prepared: bool | None = None               # None: not asked for yet
        self.prepare_since = 0.0
        self.prepare_serial = 0
        self.reading: Any = None                        # what ``prepare`` answered


class Switcher:
    def __init__(self, host: Host, clock: Callable[[], float] = time.monotonic):
        self._host = host
        self._clock = clock
        self._switch: _Switch | None = None
        self._number = 0
        self._inside = False
        self._again = False

    # -- queries ------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._switch is not None

    @property
    def target_id(self) -> str | None:
        return self._switch.target.id if self._switch else None

    def concerns(self, server_id: str) -> bool:
        """The server is the target or one this switch stops."""
        sw = self._switch
        return sw is not None and (server_id == sw.target.id or server_id in sw.names)

    def status(self) -> Status | None:
        sw = self._switch
        if sw is None:
            return None
        if sw.phase == LOOKING:
            ids, text = list(sw.names), "Looking at the servers in the way"
        elif sw.phase == ASKING:
            ids, text = list(sw.names), "Waiting for your answer"
        else:
            queue = [i for i in sw.queue if i not in sw.gone]
            stopping = [i for i in sw.deadline if i not in sw.gone]
            if queue:
                names = [sw.names[i] for i in queue]
                text = (f"Waiting for {names[0]}'s queue" if len(names) == 1
                        else f"Waiting for the queues of {_join(names)}")
                return self._status(sw, WAITING_QUEUE, queue, text)
            if stopping:
                return self._status(sw, WAITING_STOP, stopping,
                                    f"Waiting for {_join([sw.names[i] for i in stopping])} to stop")
            ids, text = [], "Starting"
        return self._status(sw, sw.phase if sw.phase in (LOOKING, ASKING) else START, ids, text)

    @staticmethod
    def _status(sw: _Switch, phase: str, ids: list[str], text: str) -> Status:
        return Status(phase, sw.target.id, sw.target.name, tuple(ids), tuple(sw.names[i] for i in ids), text)

    # -- events -------------------------------------------------------------
    def begin(self, target: Profile, payload: Any) -> str:
        """Start a switch. Returns "" when accepted, else why not (nothing happens then).

        The caller has checked that the target could start with the servers in the way gone. ``payload`` is
        handed back to ``Host.start``."""
        if self._switch is not None:
            return (f"Already switching to '{self._switch.target.name}'. Cancel that switch before you start "
                    "another one.")
        if not self._host.may_act():
            return "The launcher is closing or waiting for an answer."
        servers = self._host.servers()
        why = refusal(target, servers)
        if why:
            return why
        self._number += 1
        asked = in_the_way(target, servers)
        sw = self._switch = _Switch(self._number, target.snapshot(), payload, asked, AfterQueue(self._clock))
        if asked:
            self._host.log(target.id, f"Switching to this server: {_names(sw.names.values())} "
                                      f"{'are' if len(asked) > 1 else 'is'} stopped first.")
        self.tick()
        return ""

    def cancel(self, reason: str = "") -> None:
        """The one way to end a switch from outside. Nothing is started afterwards."""
        if self._switch is not None:
            self._end(self._switch, CANCELLED, reason)

    def reading(self, server_id: str, busy: bool | None) -> None:
        """A regular queue reading (None: it failed)."""
        sw = self._switch
        if sw is not None and server_id in sw.queue:
            sw.after.reading(server_id, busy)
            self.tick()

    def tick(self) -> None:
        if self._inside:   # a host call led back here: go round once more afterwards
            self._again = True
            return
        self._inside = True
        try:
            self._again = True
            while self._again:
                self._again = False
                if self._switch is not None:
                    self._step(self._switch)
        finally:
            self._inside = False

    # -- the steps ----------------------------------------------------------
    @staticmethod
    def _new_text(servers: list[Server]) -> str:
        names = [s.name for s in servers]
        many = len(names) > 1
        if all(s.restart_asked for s in servers):
            return (f"A restart of {_names(names)} was asked for that would use the same GPU or port.")
        return f"{_names(names)} started meanwhile and {'are' if many else 'is'} in the way."

    def _step(self, sw: _Switch) -> None:
        host = self._host
        if not host.exists(sw.target.id):
            self._end(sw, CANCELLED, f"'{sw.target.name}' was deleted.")
            return
        servers = {s.id: s for s in host.servers()}
        if sw.target.id in servers:
            self._end(sw, CANCELLED, f"'{sw.target.name}' was started meanwhile.")
            return
        new = [s for s in in_the_way(sw.target, servers.values()) if s.id not in sw.names]
        if new:
            self._end(sw, FAILED, self._new_text(new))
            return
        if sw.phase == LOOKING:
            self._first_look(sw, servers)
        elif sw.phase != ASKING:
            self._wait(sw, servers)

    def _first_look(self, sw: _Switch, servers: dict[str, Server]) -> None:
        active = [i for i in sw.names if i in servers and servers[i].state in (RUNNING, CHECKING)]
        if sw.look is None:
            if active:
                self._look(sw, active)
                return
            busy: set[str] = set()
        else:
            _serial, _ids, since, result = sw.look
            if result is None:
                if self._clock() - since > LOOK_LIMIT:
                    self._end(sw, FAILED, "The servers in the way could not be read.")
                return
            busy = result
            sw.look = None
        if not self._host.may_act():
            return   # looked at again when the question that is open has been answered
        rendering = [servers[i] for i in sw.names if i in servers and servers[i].state in (RUNNING, CHECKING)
                     and (i in busy or self._host.rendering(i))]
        ids = {s.id for s in rendering}
        answer = NOW
        runs = {s.id: s.run for s in rendering}   # "Switch now" covers these runs and no later one
        if rendering:
            others = [servers[i] for i in sw.names if i in servers and i not in ids]
            sw.phase = ASKING
            sw.fresh = False
            answer = self._host.ask(Question(sw.target.name, tuple(rendering),
                                             tuple(s for s in others if s.active),
                                             tuple(s for s in others if not s.active)))
            if self._switch is not sw:
                return   # ended while the box was open: the answer counts for nothing
            if answer not in (NOW, LATER):
                self._end(sw, CANCELLED, "You chose Cancel.")
                return
            # Everything has gone on while the box was open: check it all again before the first stop.
            self._confirm_after_question(sw, runs, answer)
            return
        self._confirm(sw, servers, runs, answer)

    def _confirm_after_question(self, sw: _Switch, asked: dict[str, int], answer: str) -> None:
        servers = {s.id: s for s in self._host.servers()}
        new = [s for s in in_the_way(sw.target, servers.values()) if s.id not in sw.names]
        if not self._host.exists(sw.target.id):
            self._end(sw, CANCELLED, f"'{sw.target.name}' was deleted.")
        elif sw.target.id in servers:
            self._end(sw, CANCELLED, f"'{sw.target.name}' was started meanwhile.")
        elif new:
            self._end(sw, FAILED, self._new_text(new))
        elif not self._host.may_act():
            self._end(sw, CANCELLED, "The launcher is closing or waiting for another answer.")
        else:
            self._confirm(sw, servers, asked, answer)

    def _confirm(self, sw: _Switch, servers: dict[str, Server], asked: dict[str, int], answer: str) -> None:
        """The answer is there (or none was needed): from here on servers are stopped."""
        sw.phase = WAITING_STOP
        stop_now: list[str] = []
        for server_id in sw.names:
            server = servers.get(server_id)
            if server is None:
                sw.gone.add(server_id)
                continue
            sw.runs[server_id] = server.run
            if server.restart_asked:
                self._host.drop_restart(server_id, f"Switching to '{sw.target.name}', so the restart is dropped.")
            if not server.active or server.state == STOPPING:
                stop_now.append(server_id)
            elif server_id not in asked or (answer == NOW and asked[server_id] != server.run):
                sw.idle.append(server_id)   # looked at again before it is stopped
            elif answer == NOW:
                stop_now.append(server_id)
            else:
                self._wait_for_queue(sw, server_id)
            if server.active:
                sw.held.add(server_id)
                self._host.hold(server_id)
        for server_id in stop_now:
            if self._switch is not sw:
                return
            self._stop(sw, servers[server_id])
        self._again = True

    def _wait_for_queue(self, sw: _Switch, server_id: str) -> None:
        sw.queue.append(server_id)
        sw.after.arm(server_id, STOP)
        self._host.log(server_id, f"Stops when its queue is done: switching to '{sw.target.name}'.")

    def _stop_unasked(self, sw: _Switch, server: Server) -> None:
        """Stop a server the user did not choose "Switch now" for: never one that is busy by now."""
        if server.active and server.state != STOPPING and self._host.rendering(server.id):
            if server.id in sw.queue:
                sw.after.reading(server.id, True)
            else:
                self._wait_for_queue(sw, server.id)
            return
        if server.id in sw.queue:
            sw.queue.remove(server.id)
        self._stop(sw, server)

    def _stop(self, sw: _Switch, server: Server) -> None:
        self._time_limit(sw, server)
        sw.sent.append(server.id)
        self._host.log(server.id, (f"Stopping: switching to '{sw.target.name}'." if server.active
                                   else f"Not started: switching to '{sw.target.name}'."))
        self._host.stop(server.id)
        # A queued start is gone at once. Noted now, so that a new start of it is seen as one.
        if not server.active and all(s.id != server.id for s in self._host.servers()):
            sw.gone.add(server.id)
            sw.deadline.pop(server.id, None)

    def _time_limit(self, sw: _Switch, server: Server) -> None:
        if server.id not in sw.deadline:
            sw.limit[server.id] = server.stop_timeout + STOP_MARGIN
            sw.deadline[server.id] = self._clock() + sw.limit[server.id]

    def _wait(self, sw: _Switch, servers: dict[str, Server]) -> None:
        now = self._clock()
        for server_id, name in sw.names.items():
            server = servers.get(server_id)
            if server is None:
                sw.gone.add(server_id)
                sw.deadline.pop(server_id, None)
                if server_id in sw.queue:
                    sw.queue.remove(server_id)
                if server_id in sw.idle:
                    sw.idle.remove(server_id)
                continue
            if server_id in sw.gone or server.run != sw.runs.get(server_id, server.run):
                self._end(sw, FAILED, f"'{name}' was started again.")
                return
            if server.restart_asked:
                self._end(sw, CANCELLED, f"A restart of '{name}' was asked for.")
                return
            if server.state == STOPPING:   # also one that someone else is stopping: the same limit
                self._time_limit(sw, server)
                for waiting in (sw.queue, sw.idle):
                    if server_id in waiting:
                        waiting.remove(server_id)
            if server_id in sw.deadline and now >= sw.deadline[server_id]:
                self._end(sw, FAILED, f"'{name}' did not stop within {sw.limit[server_id]:.0f} seconds. Use "
                                      "Force stop on it, then switch again.")
                return
            if server.active and server_id in sw.held:
                self._host.hold(server_id)

        if not self._host.may_act():
            # A question is open: what was read before it, or is still on its way, is not used after it.
            sw.look, sw.prepared, sw.port_deadline, sw.fresh = None, None, None, False
            return
        if sw.look is not None:
            _serial, ids, since, result = sw.look
            if result is None:
                if now - since > LOOK_LIMIT:
                    self._end(sw, FAILED, "A server in the way could not be read.")
                return
        if sw.look is not None:
            _serial, ids, _since, result = sw.look
            sw.look = None
            self._looked(sw, servers, ids, result)
            return
        due = [i for i in sw.queue if sw.after.due(i)]
        if due:
            self._look(sw, due)   # the queue counts as done: one more fresh reading
        elif not sw.queue and sw.idle:
            if sw.fresh:
                ids, sw.idle = sw.idle, []
                for server_id in ids:
                    if self._switch is not sw:
                        return
                    self._stop_unasked(sw, servers[server_id])
                self._again = True
            else:
                self._look(sw, list(sw.idle))
        elif not sw.queue and not sw.deadline and not any(i in servers for i in sw.names):
            self._start(sw)

    def _looked(self, sw: _Switch, servers: dict[str, Server], ids: list[str], busy: set[str]) -> None:
        for server_id in ids:
            if self._switch is not sw:
                return
            if server_id not in servers:
                continue
            if server_id in sw.queue:
                if server_id in busy:
                    sw.after.reading(server_id, True)   # a job arrived: the wait starts again
                elif sw.after.due(server_id):           # still idle by the regular readings
                    self._stop_unasked(sw, servers[server_id])
            elif server_id in sw.idle:
                sw.idle.remove(server_id)
                if server_id in busy:
                    self._wait_for_queue(sw, server_id)   # nobody was asked about this render
                else:
                    self._stop_unasked(sw, servers[server_id])
        self._again = True

    def _look(self, sw: _Switch, ids: list[str]) -> None:
        sw.serial += 1
        number, serial = sw.number, sw.serial
        sw.look = (serial, ids, self._clock(), None)

        def done(busy: set[str]) -> None:
            now = self._switch
            if now is None or now.number != number or now.look is None or now.look[0] != serial:
                return   # a late answer
            now.look = (serial, ids, now.look[2], set(busy))
            self.tick()

        self._host.look(list(ids), done)

    def _start(self, sw: _Switch) -> None:
        now = self._clock()
        if self._host.port_in_use(sw.target.port):
            if sw.port_deadline is None:
                sw.port_deadline = now + PORT_WAIT
            if now >= sw.port_deadline:
                self._end(sw, FAILED, f"Port {sw.target.port} is still in use, probably by a program that was "
                                      "not started from this launcher.")
            return
        if sw.prepared is None:
            sw.prepared, sw.prepare_since = False, now
            self._prepare(sw)
            return
        if not sw.prepared:
            if now - sw.prepare_since > LOOK_LIMIT:
                self._end(sw, FAILED, f"'{sw.target.name}' could not be checked.")
            return
        if self._switch is not sw:
            return
        self._switch = None   # before the start: what it sets off must not be taken for someone else's
        stopped = self._stopped(sw)
        problems = self._host.start(sw.payload, sw.reading)
        if problems:
            self._report(sw, FAILED, " ".join(problems), stopped)
            return
        message = f"The switch to '{sw.target.name}' is done. It is starting."
        self._host.log(sw.target.id, message)
        self._host.ended(Result(STARTED, sw.target.id, sw.target.name, message, stopped))

    def _prepare(self, sw: _Switch) -> None:
        sw.prepare_serial += 1
        serial = sw.prepare_serial

        def done(reading: Any) -> None:
            if self._switch is sw and sw.prepare_serial == serial and sw.prepared is False:
                sw.prepared, sw.reading = True, reading
                self.tick()   # everything is checked again before the start

        self._host.prepare(sw.payload, done)

    # -- the end ------------------------------------------------------------
    @staticmethod
    def _stopped(sw: _Switch) -> tuple[str, ...]:
        return tuple(sw.names[i] for i in sw.sent)

    def _end(self, sw: _Switch, kind: str, reason: str) -> None:
        if self._switch is not sw:
            return
        self._switch = None
        for server_id in sw.held:
            if server_id not in sw.sent and server_id not in sw.gone:
                self._host.release(server_id)
                self._host.log(server_id, f"The switch to '{sw.target.name}' has ended. This server is not "
                                          "stopped for it.")
        self._report(sw, kind, reason, self._stopped(sw))

    def _report(self, sw: _Switch, kind: str, reason: str, stopped: tuple[str, ...]) -> None:
        how = "was cancelled" if kind == CANCELLED else "failed"
        parts = [f"The switch to '{sw.target.name}' {how}."]
        if reason:
            parts.append(reason)
        parts.append("Nothing was started.")
        done = [sw.names[i] for i in sw.sent if i in sw.gone]
        underway = [sw.names[i] for i in sw.sent if i not in sw.gone]
        if done:
            parts.append(f"Already stopped for it: {_names(done)}. "
                         f"{'They stay' if len(done) > 1 else 'It stays'} stopped.")
        if underway:
            parts.append(f"{_names(underway)} {'were' if len(underway) > 1 else 'was'} already told to stop; that "
                         "is not undone.")
        message = " ".join(parts)
        self._host.log(sw.target.id, message)
        self._host.ended(Result(kind, sw.target.id, sw.target.name, message, stopped))
