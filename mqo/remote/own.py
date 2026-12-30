"""Run a job on a vast.ai instance the user already has (job target ``instance``).

The instance is the user's. Nothing here rents, stops or removes a machine: vast.ai is only ever read (``_get``), and this
module must not import the ones that do more (tests check it). Everything on the machine goes through
``own_supervisor.py``, which stays inside ``/root/mqo-own/<run id>`` and ends only this run's own processes.

However a run ends (done, failed, limit, Ctrl+C, SIGTERM), the job on the machine is stopped first unless it is complete,
then what explains a failure is copied, and the instance is left running.

Environment: ``MQO_SSH_KEY`` (as for a rental) and ``MQO_OWN_STATE``, the file that records the run, so that
``mqo own-stop --state <file>`` can still end the job after this process was killed.
"""
import contextlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import requests

from mqo.config import secret_sources
from mqo.remote import progress, transfer
from mqo.remote.transfer import (COMPARE_TAG, PACKS_TOTAL_LIMIT, _check_bucket, _check_recipe_model, _check_remote_sources,
                                 _held_note, _hours, _known_size, _last_line, _machine_id, _model_dir, _move_tree,
                                 _no_interrupts, _positive, _rental_tokens, _say_uploads, _send_tokens, _signal_guard,
                                 _ssh_opts, plan_inputs, split_keys)

API = "https://console.vast.ai/api/v0/"
OWN_ROOT = "/root/mqo-own"  # the same as own_supervisor.BASE
SUPERVISOR = Path(__file__).with_name("own_supervisor.py")
JOB_SCRIPT = Path(__file__).with_name("own_job.sh")
FREE_BYTES = 60 * 10 ** 9  # besides the uploads: ComfyUI, its packages, downloads and results
GPU_USED_MB = 1536  # more than this in use on the first GPU: something else works there
CONNECT_S = 30  # the instance runs already, so its ssh answers now or not at all
PROBE_S = 60
ASK_S = 60
STOP_S = 90  # one stop, with everything
STOP_WAIT_S = 40  # of it, how long the supervisor gets to end its job before the machine does it another way
SSH_FAILS = 6  # polls in a row without an answer before vast.ai is asked about the machine
DOWN_CHECKS = 3  # answers in a row that say the machine is down
SSH_DEAD_S = 1800  # no answer over ssh for this long: give up
TAG_TRIES, TAG_COPY_S = 3, 120  # copies of one finished compare model
SALVAGE_S, SALVAGE_COMPARE_S = 120, 300  # everything that is copied after a failure
COLLECT_S = 24 * 3600  # copying the results of a finished job: the job's limits no longer count
STALL_S = 600  # such a copy that brought nothing new for this long is given up
RENTAL_LABEL = "mqo-"  # what mqo.remote.vast calls the machines it rents, and destroys by that name
HOST = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")
RUN_ID = re.compile(r"[0-9a-f]{8}")
LIMIT_LINE = "Remote run reached its time or spend limit"  # the app reads this line, and the ones below, word for word

# ssh runs a command with a short PATH; python3 may only be in the image's own environment.
_PYTHON = 'PATH="$PATH:/usr/local/bin:/opt/conda/bin:/venv/main/bin" python3 -I -B '
_FROM_STDIN = ("-c 'import sys; s = sys.stdin.buffer.read().decode(); "
               "exec(compile(s, \"own_supervisor\", \"exec\"), {\"__name__\": \"__main__\", \"SOURCE\": s})' ")


class OwnError(RuntimeError):
    """Something about the user's instance or the job on it."""


class _NoAnswer(OwnError):
    """ssh itself failed or took too long: nothing is known about what happened there."""


class _CapReached(Exception):
    pass


def left_running(instance):
    return f"Your instance {instance} was left running; it keeps costing money until you stop it on vast.ai"


def unconfirmed(instance):
    return f"Could not confirm that the job on your instance {instance} has stopped"


def _say(text):
    """Print; a closed output must not cut the cleanup short."""
    with contextlib.suppress(OSError, ValueError):
        print(text, flush=True)


def _lf(path):
    """A program file's bytes with Linux line ends: on this PC it may be checked out with Windows ones."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


# ---------- vast.ai: reading only ----------

class _ApiError(OwnError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _get(path, key):
    status = None
    try:
        response = requests.get(API + path, headers={"Authorization": "Bearer " + key}, timeout=30, allow_redirects=False)
        status = response.status_code
        if status == 200:
            return response.json()
    except Exception:  # its text could hold the key
        pass
    raise _ApiError("vast.ai did not answer" + (f" (HTTP {status})" if status else ""), status)


def _lookup(instance, key):
    """What vast.ai says about the instance; None when the account has no such instance."""
    try:
        data = _get(f"instances/{instance}/", key)
    except _ApiError as exc:
        if exc.status == 404:
            return None
        raise
    info = data.get("instances", data.get("instance", data)) if isinstance(data, dict) else {}
    if isinstance(info, list):
        info = info[0] if info else None
    if isinstance(data, dict) and "instances" in data and not info:
        return None
    return info if isinstance(info, dict) else {}


def _port(value):
    try:
        number = int(value) if not isinstance(value, bool) else 0
    except (TypeError, ValueError):
        return None
    return number if 0 < number < 65536 else None


def _routes(info):
    """(host, port) pairs that reach the instance's ssh: the direct one first, then vast.ai's proxy."""
    ports = info.get("ports")
    mapped = ports.get("22/tcp") if isinstance(ports, dict) else None
    found = [(info.get("public_ipaddr"), _port(m.get("HostPort"))) for m in (mapped or [])[:1] if isinstance(m, dict)]
    proxy = _port(info.get("ssh_port"))
    if proxy and "jupyter" in str(info.get("image_runtype") or ""):
        proxy = _port(proxy + 1)  # as vast.ai's own program: the port before it is Jupyter's
    found.append((info.get("ssh_host"), proxy))
    routes = [(str(host).strip(), port) for host, port in found if host and port]
    return list(dict.fromkeys(r for r in routes if HOST.fullmatch(r[0])))


# ---------- ssh ----------

class _Stalled(OwnError):
    """A copy that brought nothing new for a long time."""


def _kill_on_close():
    """A Windows job object: when this process is gone, however it ended, Windows ends every program in it. So an upload
    does not go on after End at once in the app. None where there are none, or when it could not be made."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("times", ctypes.c_longlong * 2), ("flags", wintypes.DWORD), ("sizes", ctypes.c_size_t * 2),
                    ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
                    ("io", ctypes.c_ulonglong * 6), ("memory", ctypes.c_size_t * 4)]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        job = k32.CreateJobObjectW(None, None)  # not inherited: only this process keeps it open
        limits = Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            return lambda process: k32.AssignProcessToJobObject(job, int(process._handle))
    except (OSError, AttributeError):
        pass
    return None


_tie = None  # made at the first ssh; only what this module starts is ever put in it


def _tied(process):
    """Let a program that was just started end together with this one."""
    global _tie
    if _tie is None:
        _tie = _kill_on_close() or (lambda process: None)
    with contextlib.suppress(OSError):
        _tie(process)


def _run(args, data=None, timeout=60, watch=None):
    """Run ssh or scp; its text comes back in a CompletedProcess, whatever its exit code.

    Not subprocess.run: on Windows its wait for the output cannot be interrupted. That is no problem while Ctrl+C also
    ends the program it waits for, but here it does not: the program gets a console of its own, so that a second Ctrl+C
    cannot cut the command that stops the job. ``data`` goes to its stdin as bytes (text would get Windows line ends).
    ``watch(process)`` is called again and again while it runs, and ends it by raising.
    """
    if os.name == "nt":
        apart = {"creationflags": 0x08000000 | 0x00000200}  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    else:
        apart = {"start_new_session": True}
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL if data is None else subprocess.PIPE, stdout=out, stderr=err, **apart)
        try:
            _tied(process)
            if data is not None:
                def feed():
                    with contextlib.suppress(OSError, ValueError), process.stdin as stream:
                        stream.write(data)
                threading.Thread(target=feed, daemon=True).start()
            until, pause = time.monotonic() + timeout, 0.02
            while process.poll() is None:
                if time.monotonic() >= until:
                    raise subprocess.TimeoutExpired(args[0], timeout)
                if watch is not None:
                    watch(process)
                time.sleep(pause)
                pause = min(pause * 1.5, 0.25)
        except BaseException:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(5)
            raise
        texts = []
        for stream in (out, err):
            stream.seek(0)
            texts.append(stream.read().decode("utf-8", "replace"))
    return subprocess.CompletedProcess(args, process.returncode, *texts)


class _Link:
    """ssh and scp to the one machine a run uses."""

    def __init__(self, instance, host, port, known_hosts=None):
        self.instance, self.host, self.port = instance, host, port
        self.options = _ssh_opts(known_hosts)

    def ask(self, command, *words, data=None, timeout=ASK_S, run_id=None):
        """One command of own_supervisor.py; its answer. ``run_id`` with ``data``: the copy in that run's folder does it,
        because stdin holds the data; else the program itself goes over stdin."""
        if data is None:
            program, stdin = _FROM_STDIN, _lf(SUPERVISOR)
        else:
            program, stdin = f"{OWN_ROOT}/{run_id}/own_supervisor.py ", json.dumps(data).encode("utf-8")
        text = _PYTHON + program + " ".join([command, str(self.instance)] + ([run_id] if run_id else []) + [str(w) for w in words])
        try:
            done = _run([transfer.ssh_program("ssh")] + self.options + ["-p", str(self.port), "root@" + self.host, text], stdin, timeout)
        except subprocess.TimeoutExpired:
            raise _NoAnswer(f"no answer over ssh within {timeout:.0f} seconds") from None
        lines = [line[5:] for line in done.stdout.splitlines() if line.startswith("@mqo ")]
        if lines:
            with contextlib.suppress(ValueError):
                answer = json.loads(lines[-1])
                if isinstance(answer, dict):
                    if "error" in answer:
                        raise OwnError(f"Your instance {self.instance}: {answer['error']}")
                    return answer
        if done.returncode == 255:
            raise _NoAnswer(_last_line(done) or "ssh ended with code 255")
        if done.returncode == 127:
            raise OwnError(f"python3 was not found on your instance {self.instance}")
        raise OwnError(f"A command on your instance {self.instance} failed: "
                       + (_last_line(done) or f"ssh ended with code {done.returncode}"))

    def copy(self, source, target, *, recursive=False, timeout=3600, watch=None):
        """scp; the finished process. Raises subprocess.TimeoutExpired."""
        args = [transfer.ssh_program("scp")] + self.options + ["-P", str(self.port)] + (["-r"] if recursive else [])
        return _run(args + ["--", str(source), str(target)], None, timeout, **({"watch": watch} if watch else {}))

    def there(self, path):
        return f"root@{self.host}:{path}"


def _upload_watch(line):
    """For ``_run``: ``line(bytes)`` as a step line every now and then. The machine is not asked: what scp has read of the
    file on this PC says how far it is."""
    last = [time.monotonic()]

    def watch(process):
        now = time.monotonic()
        if now - last[0] >= progress.EVERY_S:
            last[0] = now
            done = progress.read_bytes(process)
            if done is not None:
                progress.step(line(done))
    return watch


def _copy_watch(folder, line):
    """For ``_run``: the same while results come into ``folder``. Raises _Stalled when nothing new came for STALL_S. A
    second try may write over files that are there already, which adds nothing to the folder: what scp has read counts too."""
    last, seen, grew = [time.monotonic()], [None], [time.monotonic()]

    def watch(process):
        now = time.monotonic()
        if now - last[0] < progress.EVERY_S:
            return
        last[0], done = now, progress.folder_bytes(folder)
        state = (done, progress.read_bytes(process))
        if state != seen[0]:
            seen[0], grew[0] = state, now
        elif now - grew[0] >= STALL_S:
            raise _Stalled(f"nothing new arrived for {STALL_S // 60} minutes")
        progress.step(line(done))
    return watch


@contextlib.contextmanager
def _break_guard():
    """Ctrl+Break, and closing the console window, end a run like Ctrl+C, so that the job on the machine is stopped. The
    app's own program for a job (mqo.app.child) does this itself already; its handler stays."""
    number = getattr(signal, "SIGBREAK", None)
    mine = number is not None and threading.current_thread() is threading.main_thread() and signal.getsignal(number) == signal.SIG_DFL

    def handler(*_args):
        raise KeyboardInterrupt
    if mine:
        signal.signal(number, handler)
    try:
        yield
    finally:
        if mine:
            signal.signal(number, signal.SIG_DFL)


def _connect(instance, routes, known_hosts):
    """The first route on which this instance itself answers, with what the first look (which only reads) found."""
    began, denied = time.monotonic(), False
    while True:
        refused, why = None, ""
        for host, port in routes:
            link = _Link(instance, host, port, known_hosts)
            try:
                return link, link.ask("probe", timeout=PROBE_S)
            except _NoAnswer as exc:
                why = str(exc)
                denied = denied or "permission denied" in why.lower()
            except OwnError as exc:
                refused = refused or exc
        if refused:
            raise refused
        if denied:
            raise OwnError(f"Your instance {instance} refused the connection (Permission denied): this PC's ssh key is not on "
                           "that instance. Add it on vast.ai under the instance's ssh keys, then start the job again")
        if time.monotonic() - began >= CONNECT_S:
            raise OwnError(f"Your instance {instance} did not answer over ssh: {why}")
        time.sleep(3)


# ---------- the state file ----------

def _write_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(part, path)
            return
        except PermissionError:  # Windows: the app is reading it right now
            if attempt == 4:
                raise
            time.sleep(0.2)


def _read_state(path):
    """The state file, every field checked: its values become part of an ssh command."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema") != "mqo/1" or data.get("kind") != "own_run":
        raise ValueError("this is not the state file of a run on your own instance")
    checks = {"instance_id": lambda v: type(v) is int and v > 0,
              "host": lambda v: isinstance(v, str) and HOST.fullmatch(v),
              "port": lambda v: type(v) is int and 0 < v < 65536,
              "run_id": lambda v: isinstance(v, str) and RUN_ID.fullmatch(v),
              "state": lambda v: v in ("active", "ended")}
    for name, good in checks.items():
        if not good(data.get(name)):
            raise ValueError(f"the state file has no usable {name}")
    return data


def own_stop(path):
    """``mqo own-stop``: one attempt to end the job a state file names. 0: it has ended; 1: that is not known."""
    try:
        state = _read_state(path)
    except (OSError, ValueError) as exc:
        print(f"mqo: error: {exc}", file=sys.stderr)
        return 1
    instance = state["instance_id"]
    if state["state"] == "ended":
        print(f"The job on your instance {instance} had already ended")
        return 0
    try:
        answer = _Link(instance, state["host"], state["port"]).ask("stop", STOP_WAIT_S, run_id=state["run_id"], timeout=STOP_S)
        stopped, why = answer.get("stopped") is True, "something of it still runs"
    except (OwnError, OSError) as exc:
        stopped, why = False, str(exc)
    if not stopped:
        print(unconfirmed(instance))
        print(f"mqo: error: {why}", file=sys.stderr)
        return 1
    try:
        _write_state(path, dict(state, state="ended"))
    except OSError as exc:
        print(f"mqo: warning: the state file could not be updated: {exc}", file=sys.stderr)
    print(f"The job on your instance {instance} has stopped")
    return 0


# ---------- the run ----------

def instance_id(job):
    value = (job.get("vast") or {}).get("instance_id")
    if type(value) is not int or value <= 0:
        raise ValueError("vast.instance_id must be the id of your instance (a positive whole number)")
    return value


def run_own(job_path, job, out_dir, *, dry_run=False):
    job_path, out_dir = Path(job_path).resolve(), Path(out_dir).resolve()
    v, instance = job.get("vast") or {}, instance_id(job)
    secrets, held = split_keys(secret_sources())  # read once: the checks and the job use the same tokens
    key = secrets["VAST_API_KEY"]
    if not key:
        raise ValueError("VAST_API_KEY is required")
    max_cost, max_hours = float(v.get("max_total_usd", 0)), float(v.get("max_hours", 4))
    if not math.isfinite(max_cost) or not math.isfinite(max_hours) or max_cost <= 0 or max_hours <= 0:
        raise ValueError("Positive finite max_total_usd and max_hours are required")
    run_id = uuid.uuid4().hex[:8]
    root = f"{OWN_ROOT}/{run_id}"
    planned = plan_inputs(job_path, job, root, root + "/ComfyUI")
    tokens = _rental_tokens(secrets, held) if _send_tokens(job) else {"HF_TOKEN": "", "CIVITAI_TOKEN": ""}
    if (job.get("build") or {}).get("upload") and _held_note("HF_TOKEN", tokens, secrets):
        raise ValueError("build.upload needs HF_TOKEN on the instance" + _held_note("HF_TOKEN", tokens, secrets))
    sizes = _check_remote_sources(job, secrets, held)
    info = _lookup(instance, key)
    if info is None or str(info.get("id", instance)) != str(instance):
        raise OwnError(f"Your vast.ai account has no instance {instance}")
    if str(info.get("label") or "").strip().startswith(RENTAL_LABEL):
        raise OwnError(f"Instance {instance} was rented by an optimizer job (its label is {progress.plain(info['label'])}), which "
                       "destroys it when it ends. Choose an instance you rented yourself")
    rate, gpu = _positive(info.get("dph_total")), str(info.get("gpu_name") or "unknown GPU")
    estimate = _hours(job, _known_size(job, planned[1], planned[0], planned[2], sizes))
    if rate is None:
        raise OwnError(f"vast.ai did not say what your instance {instance} costs, so the spend limit cannot be kept")
    print(f"Your instance {instance}: {gpu}, ${rate:.3f}/hour; estimate {estimate:.2f} hours, ${rate * estimate:.2f} (limit ${max_cost:.2f})", flush=True)
    _say_uploads(planned[2], estimate, min(max_hours, max_cost / rate))
    if info.get("actual_status") != "running":
        raise OwnError(f"Your instance {instance} is not running (vast.ai says: {info.get('actual_status') or 'nothing'}). "
                       "Start it on vast.ai first")
    routes = _routes(info)
    if not routes:
        raise OwnError(f"vast.ai gave no ssh address for your instance {instance}")
    if dry_run:
        return out_dir
    if rate * estimate > max_cost:
        raise ValueError("Estimated cost exceeds max_total_usd")
    _check_bucket(planned[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    return _Run(job_path, job, out_dir, instance, run_id, planned, tokens, key, rate, gpu, _machine_id(info),
                max_cost, max_hours).run(routes)


class _Run:
    def __init__(self, job_path, job, out_dir, instance, run_id, planned, tokens, key, rate, gpu, machine_id, max_cost, max_hours):
        self.job_path, self.job, self.out_dir, self.instance, self.run_id = job_path, job, out_dir, instance, run_id
        self.remote_job, self.workflow, self.uploads = planned
        self.tokens, self.key, self.rate, self.gpu, self.machine_id = tokens, key, rate, gpu, machine_id
        self.root = f"{OWN_ROOT}/{run_id}"
        self.started, self.limit_s = time.monotonic(), min(max_hours, max_cost / rate) * 3600
        self.state_file = Path(os.environ.get("MQO_OWN_STATE") or out_dir / f".mqo-{run_id}.own.json")
        self.known_hosts = out_dir / f".mqo-{run_id}.known_hosts"
        self.stage, self.tag_stage = out_dir / f".mqo-{run_id}.part", out_dir / f".mqo-{run_id}.tag"
        self.compare = job.get("compare") is not None
        self.main_result = "compare.json" if self.compare else "report.json"
        self.link = None
        # How far it got. began: something may exist on the machine; released: the job was allowed to start there.
        self.stopped, self.final = False, None
        self.began = self.released = self.complete = self.retrieved = self.capped = self.deleted = False
        self.settled = self.down = False
        self.answers = True  # whether the machine answered the stop
        self.collect_until = math.inf
        self.report_early, self.trouble = False, ""
        self.tag_tries, self.tag_done = {}, set()
        self.failures = self.downs = 0
        self.dead_s, self.last = 0.0, None

    # time
    def used_s(self):
        return time.monotonic() - self.started

    def within(self, seconds=None):
        """``seconds``, but not beyond the time or spend limit (None: only that limit). Raises when it is reached."""
        left = self.limit_s - self.used_s()
        if left <= 0:
            raise _CapReached()
        return left if seconds is None else min(seconds, left)

    def ask(self, command, *words, timeout=ASK_S, **kwargs):
        limit = self.within(timeout)
        try:
            return self.link.ask(command, *words, timeout=limit, run_id=self.run_id, **kwargs)
        except _NoAnswer:
            self.within()  # the limit cut it off
            raise

    def finished(self):
        """At the limit: whether the job was complete by then. It may have ended since the last look."""
        try:
            done = self.link.ask("poll", run_id=self.run_id, timeout=ASK_S).get("status") == "complete"
        except (OwnError, OSError):
            done = False
        if not done:  # it may be ending right now, or that look got no answer: what the stop finds is final
            self.stopped = self.stop()
            done = self.stopped and self.final == "complete"
        if done:
            _say("complete")
        return done

    def send(self, source, name, *, recursive=False, per=3600, watch=None):
        """Copy to the run folder. ``per``: seconds, or None for big files, which only the limits end."""
        what = Path(str(source)).name
        try:
            done = self.link.copy(source, self.link.there(f"{self.root}/{name}"), recursive=recursive, timeout=self.within(per),
                                  watch=watch)
        except subprocess.TimeoutExpired:
            self.within()
            raise OwnError(f"Copying {what} timed out") from None
        if done.returncode:
            raise OwnError(f"Copying {what} failed: {_last_line(done) or f'scp ended with code {done.returncode}'}")

    # state
    def write_state(self, state):
        _write_state(self.state_file, {"schema": "mqo/1", "kind": "own_run", "instance_id": self.instance, "host": self.link.host,
                                       "port": self.link.port, "run_id": self.run_id, "state": state})

    def ended(self):
        """Only once the job on the machine is known to have stopped."""
        try:
            self.write_state("ended")
        except OSError as exc:
            _say(f"The state file could not be updated: {exc}")

    # the way through
    def run(self, routes):
        interrupted = None
        with _signal_guard(), _break_guard():
            try:
                try:
                    self.work(routes)
                except _CapReached:
                    self.capped = True
                    _say(LIMIT_LINE)
            finally:
                if self.began:
                    interrupted = self.finish()
                with contextlib.suppress(OSError):
                    self.known_hosts.unlink()
        if interrupted is not None:
            raise interrupted
        if self.complete and not self.retrieved:
            raise RuntimeError(f"The remote job finished but not all results were copied (see {self.out_dir} and {self.stage})"
                               + (f": {self.trouble}" if self.trouble else ""))
        return self.out_dir

    def work(self, routes):
        progress.step("connecting")
        self.link, found = _connect(self.instance, routes, self.known_hosts)
        self.check_machine(found)
        _check_recipe_model(self.remote_job, self.uploads)  # reads the whole model file
        self.within()
        self.began = True
        try:
            self.write_state("active")
        except OSError:
            self.began = False  # nothing was sent yet
            raise
        _say(f"Run folder on your instance: {self.root}")
        _say(f'To stop this job later, also when this program is gone: python -m mqo own-stop --state "{self.state_file}"')
        self.ask("start", repr(self.within()))
        self.upload()
        self.released = True
        self.ask("go", data=dict(self.tokens, python=found["python"]))
        progress.step("installing")
        try:
            self.follow()
        except _CapReached:
            if not self.finished():
                raise
        self.complete = True
        self.ended()
        self.collect()

    def check_machine(self, found):
        gpus, free = found.get("gpus") or [], found.get("free") or 0
        name = f"your instance {self.instance}"
        if found.get("busy"):
            raise OwnError(f"Another optimizer job (run {found['busy']}) is using {name}")
        if not gpus:
            raise OwnError(f"nvidia-smi shows no GPU on {name}")
        if gpus[0]["used_mb"] > GPU_USED_MB:
            raise OwnError(f"Something else is using the first GPU of {name} ({gpus[0]['used_mb'] / 1024:.1f} GB in use). End it first")
        needed = FREE_BYTES + sum(Path(local).stat().st_size for local, _ in self.uploads)
        if free < needed:
            raise OwnError(f"{name[0].upper()}{name[1:]} has {free / 1e9:.0f} GB of free disk space; this job needs {needed / 1e9:.0f} GB")
        if not found.get("python"):
            raise OwnError(f"No Python 3.10 or newer with PyTorch was found on {name}; the job uses the PyTorch of the image")

    def upload(self):
        from mqo import packs

        # A copy that was cut off may still hold a file for a moment: that must not replace the reason it was cut off.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            package = Path(tmp) / "mqo"
            # Without mqo/app, the web app; and with Linux line ends, whatever this PC's checkout has.
            source = Path(__file__).resolve().parents[1]
            shutil.copytree(source, package, ignore=lambda folder, names: [
                n for n in names if n == "__pycache__" or n.endswith(".pyc") or n.startswith(".env")
                or (n == "app" and Path(folder) == source)])
            for path in package.rglob("*"):
                if path.suffix in (".py", ".sh"):
                    path.write_bytes(_lf(path))
            script = Path(tmp) / "own_job.sh"
            script.write_bytes(_lf(JOB_SCRIPT))
            self.send(package, "", recursive=True)
            self.send(script, "own_job.sh")
            self.send(self.workflow, "workflow.json")
            for n, (local, remote_path) in enumerate(self.uploads):
                size = Path(local).stat().st_size
                if size >= 10 ** 8:
                    _say(f"Copying {Path(local).name} to your instance ({size / 1e9:.1f} GB)")
                # scp may hand the remote path to a shell, so a file name with spaces, quotes or $ would break the copy
                # (or run something): copy to a plain name, then the machine renames it.
                def line(done, n=n, name=Path(local).name, size=size):
                    return progress.upload_line(n + 1, len(self.uploads), name, done, size)
                progress.step(line(0))
                self.send(local, f"inputs/.upload-{n}", per=None, watch=_upload_watch(line))
                progress.step(line(size))
                self.ask("place", data={"from": f"inputs/.upload-{n}", "to": remote_path[len(self.root) + 1:]})
            total = 0
            for entry, remote_pack in zip(self.job.get("custom_node_packs") or [], self.remote_job.get("custom_node_packs") or []):
                path = Path(entry["source"]).resolve()
                single = path.is_file() and path.suffix == ".py"
                if (not (path.is_dir() or single) or single != remote_pack["single_file"]
                        or (path.stem if single else path.name) != remote_pack["name"]):
                    raise ValueError("pack source changed since planning")
                method, files, problem = packs.pack_files(path)
                if problem:
                    raise ValueError(problem)
                base = path.parent if single else path
                total += sum((base / f).stat().st_size for f in files)
                if total > PACKS_TOTAL_LIMIT:
                    raise ValueError("custom node packs exceed the 800 MB total limit")
                archive = Path(tmp) / (remote_pack["name"] + ".tar.gz")
                packs.make_archive(path, method, files, archive)
                self.send(archive, f"packs/{archive.name}")
            job_file = Path(tmp) / "job.json"
            job_file.write_text(json.dumps(self.remote_job), encoding="utf-8")
            self.send(job_file, "job.json")

    def follow(self):
        """Until the job is complete. Raises for every other end."""
        log, odd = progress.Follower(), 0
        while True:
            self.within()
            state = None
            try:
                state = self.ask("poll")
                self.failures = self.downs = odd = 0
                self.dead_s, self.last = 0.0, None
            except _NoAnswer:
                self.no_answer()
            except OwnError:
                odd += 1
                if odd >= SSH_FAILS:
                    raise
            if state is not None:
                status = state.get("status") or ""
                log.show(status, state.get("tail"))
                if status == "complete":
                    return
                if status == "capped":
                    raise _CapReached()
                if status == "stopped":
                    raise OwnError(f"The job on your instance {self.instance} was stopped")
                if status == "failed":
                    raise RuntimeError("Remote job failed")
                if not state.get("alive"):
                    raise OwnError(f"The job on your instance {self.instance} ended without a result (was it closed there, or out of memory?)")
                if status == "running" and self.compare:
                    self.sync_compare(state.get("clips"))  # finished models are copied now: a limit or failure must not lose them
                elif status == "running" and not self.report_early and state.get("report"):
                    self.report_early = self.grab("results/report.json", "report.json")  # must survive a failed build or upload
            time.sleep(min(10, self.within()))

    def no_answer(self):
        """One more poll without an answer. After a few, vast.ai is asked (and only its clear answers count: when it does
        not answer either, this PC may be offline and the job is fine). Raises when the machine is down."""
        self.failures += 1
        if self.failures < SSH_FAILS:
            return
        try:
            info = _lookup(self.instance, self.key)
        except OwnError:
            self.downs, self.dead_s, self.last = 0, 0.0, None
            return
        status = "gone" if info is None else info.get("actual_status")
        self.downs = self.downs + 1 if status in ("exited", "stopped", "gone") else 0
        if self.downs >= DOWN_CHECKS:
            self.down = True
            raise OwnError(f"Your instance {self.instance} stopped during the job (vast.ai says: {status}); its results were not copied")
        now = time.monotonic()  # each step counts for at most one slow poll: a PC that slept must not end a good run
        if self.last is not None:
            self.dead_s += min(now - self.last, 75)
        self.last = now
        if self.dead_s >= SSH_DEAD_S:
            raise OwnError(f"Your instance {self.instance} did not answer over ssh for {SSH_DEAD_S // 60} minutes; its results were not copied")

    # copies back
    def grab(self, name, target, *, until=None):
        """One short copy of a small file, as good as it goes; True when it arrived. ``until`` replaces the job's limits."""
        limit = self.within(60) if until is None else min(60, until - time.monotonic())
        if limit <= 0:
            return False
        try:
            return self.link.copy(self.link.there(f"{self.root}/{name}"), self.out_dir / target, timeout=limit).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def sync_compare(self, clips, *, until=None):
        """Refresh compare.json and copy the models that are finished and not here yet, each whole or not at all."""
        clips = [c for c in clips or [] if isinstance(c, str) and COMPARE_TAG.fullmatch(c)]
        self.grab("results/compare.json", "compare.json", until=until)
        for tag in clips:
            if tag in self.tag_done or self.tag_tries.get(tag, 0) >= TAG_TRIES:
                continue
            limit = self.within(TAG_COPY_S) if until is None else min(TAG_COPY_S, until - time.monotonic())
            if limit <= 0:
                return
            self.tag_tries[tag] = self.tag_tries.get(tag, 0) + 1
            try:
                shutil.rmtree(self.tag_stage, ignore_errors=True)
                self.tag_stage.mkdir(parents=True, exist_ok=True)
                done = self.link.copy(self.link.there(f"{self.root}/results/compare/{tag}"), self.tag_stage, recursive=True, timeout=limit)
                got = self.tag_stage / tag
                if done.returncode == 0 and (got / "result.json").is_file():
                    target = self.out_dir / "compare" / tag
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(got, target, dirs_exist_ok=True)
                    self.tag_done.add(tag)
            except (OSError, shutil.Error, subprocess.SubprocessError):
                pass  # one failed copy never fails the job; it is tried again at a later poll
            finally:
                shutil.rmtree(self.tag_stage, ignore_errors=True)

    def fetch(self, name, target, files):
        """Copy a folder of the run into ``target`` through a staging folder. True when every one of ``files`` arrived."""
        size = sum(files.values())
        progress.step(progress.copy_line(name, 0, size))
        for _ in range(3):
            left = self.collect_until - time.monotonic()
            if left <= 0:
                self.trouble = self.trouble or f"it took more than {COLLECT_S // 3600} hours"
                return False
            self.stage.mkdir(parents=True, exist_ok=True)
            got = self.stage / name
            try:
                done = self.link.copy(self.link.there(f"{self.root}/{name}"), self.stage, recursive=True, timeout=left,
                                      watch=_copy_watch(got, lambda done: progress.copy_line(name, done, size)))
            except _Stalled as exc:
                self.trouble = str(exc)
                continue
            except subprocess.TimeoutExpired:
                self.trouble = f"it took more than {COLLECT_S // 3600} hours"
                return False
            missing = [f for f, size in files.items() if not (got / f).is_file() or (got / f).stat().st_size != size]
            if done.returncode == 0 and not missing:
                _move_tree(got, target)
                return True
            self.trouble = _last_line(done) or (f"{missing[0]} did not arrive whole" if missing else "") or self.trouble
        return False

    def retrieve(self):
        # it matters and it is small, so it comes first
        self.grab(f"results/{self.main_result}", self.main_result, until=self.collect_until)
        calibration = (self.job.get("vast") or {}).get("fetch_calibration", True) is not False
        for attempt in range(3):
            try:
                files = self.link.ask("manifest", "all" if calibration else "small", run_id=self.run_id, timeout=300)
                break
            except _NoAnswer:
                if attempt == 2:
                    raise
                time.sleep(5)
        if self.main_result not in files["results"]:
            self.trouble = f"the job left no {self.main_result}"
            return False
        whole = self.fetch("results", self.out_dir, files["results"])
        if files["models"]:
            whole = self.fetch("models", _model_dir(self.job_path, self.job) or self.out_dir / "models", files["models"]) and whole
        return whole

    def collect(self):
        """The job is complete: copy everything, then remove its folder there, but only when all of it is here. The job's
        limits ended with the job: the machine stays on anyway, and results that are paid for must not be cut off."""
        self.collect_until = time.monotonic() + COLLECT_S
        progress.step("copying results")
        try:
            self.retrieved = self.retrieve()
        except Exception as exc:  # noqa: BLE001 - named below; the files stay on the instance
            self.trouble = str(exc) or type(exc).__name__
        if not self.retrieved:
            _say("Could not retrieve all remote results")
            if self.trouble:
                _say(f"Copying them failed: {self.trouble}")
            return
        shutil.rmtree(self.stage, ignore_errors=True)
        shutil.rmtree(self.tag_stage, ignore_errors=True)
        try:
            self.deleted = self.link.ask("delete", run_id=self.run_id, timeout=300).get("deleted") is True
        except OwnError as exc:
            _say(f"The run folder could not be removed: {exc}")

    # the end
    def finish(self):
        """Whatever happened. Returns an interrupt that came meanwhile, for the caller to raise."""
        interrupted = self.shielded(self.settle)
        if self.released and not self.complete and self.answers and not self.down:
            try:
                self.salvage()
            except Exception:  # noqa: BLE001 - it only explains a failure
                pass
            except BaseException as exc:  # one more Ctrl+C: enough of it
                interrupted = interrupted or exc
        return self.shielded(self.close) or interrupted

    @staticmethod
    def shielded(step):
        """Do one step that Ctrl+C must not cut short; it is begun again when one came just before that took hold."""
        first = None
        for _ in range(5):
            try:
                with _no_interrupts():
                    step()
                break
            except Exception as exc:  # noqa: BLE001
                _say(f"The cleanup had a problem: {type(exc).__name__}: {exc}")
                break
            except BaseException as exc:  # noqa: BLE001
                first = first or exc
        return first

    def settle(self):
        """The job on the machine first: stop it unless it is complete, and record it as ended only when that is known."""
        if self.settled:
            return
        if self.complete or self.down or self.stopped or self.stop():
            self.ended()
        else:
            _say(unconfirmed(self.instance))
        self.settled = True

    def stop(self):
        _say(f"Stopping the job on your instance {self.instance}")
        until = time.monotonic() + STOP_S
        while True:
            left = until - time.monotonic()
            try:
                answer = self.link.ask("stop", max(5, round(min(STOP_WAIT_S, left - 30))), run_id=self.run_id, timeout=max(left, 1))
                self.answers, self.final = True, answer.get("status")
                return answer.get("stopped") is True
            except _NoAnswer:
                self.answers = False
            except (OwnError, OSError):
                return False
            if until - time.monotonic() < 20:
                return False
            time.sleep(3)

    def salvage(self):
        """After a failure: copy what explains it, for a short while."""
        until = time.monotonic() + (SALVAGE_COMPARE_S if self.compare else SALVAGE_S)
        if not self.compare and not self.report_early:
            self.grab("results/report.json", "report.json", until=until)
        self.grab("results/uploads.json", "uploads.json", until=until)
        self.grab("progress.log", "remote_progress.log", until=until)
        if self.compare:
            clips = self.link.ask("poll", run_id=self.run_id, timeout=30).get("clips")
            self.sync_compare(clips, until=until)

    def close(self):
        used = self.used_s() / 3600
        outcome = ("complete" if self.retrieved else "results_missing") if self.complete else "capped" if self.capped else "failed"
        with contextlib.suppress(OSError):
            (self.out_dir / "remote_run.json").write_text(json.dumps({
                "schema": "mqo/1", "kind": "remote_run", "own_instance": True, "gpu": self.gpu, "instance_id": self.instance,
                "machine_id": self.machine_id, "run_id": self.run_id, "remote_folder": None if self.deleted else self.root,
                "hours": used, "cost_usd": used * self.rate, "outcome": outcome}, indent=2) + "\n", encoding="utf-8")
        if not self.deleted:
            _say(f"The files of this run were kept on your instance: {self.root}")
        _say(left_running(self.instance))
