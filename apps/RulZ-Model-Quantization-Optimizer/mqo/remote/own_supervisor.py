"""The part of an own-instance run that works on the instance itself (mqo.remote.own sends it there).

It runs on a machine that belongs to the user, so it is careful about what it touches:

* everything is in ``<base>/<run id>``; the only other things written are ``<base>``, its lock and its guard file;
* the supervisor starts the job as its own child and ends only that child's group and processes whose environment
  holds this run's mark. It never signals a number it read from a file;
* it never ends, changes or calls anything about the instance.

``start`` launches the supervisor before anything is uploaded: it takes the lock, starts the limiter, waits for ``go``,
runs the job, and ends it on a ``stop`` file or at the time limit, also when the PC that started it is off.

The limiter is this program once more, in a session of its own. It ends the run when the supervisor was killed, or is
still there well after the time limit, and it ends together with the run.

Standard library only, and no syntax newer than Python 3.6: the instance's own python3 runs it. The first commands get
this file's text over ssh (``SOURCE``); later ones run the copy in the run folder. Answers are one line: ``@mqo {json}``.
"""
import contextlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

BASE = '/root/mqo-own'
MARK = 'MQO_OWN_RUN'
SENTINEL = '.mqo-own-run'
FINAL = ('complete', 'failed', 'stopped', 'capped')
TERM_S, KILL_S, SWEEP_S = 15, 5, 5  # TERM, wait, KILL, wait; then the same, shorter, for what is left with our mark
GUARD_S = 20
START_S = 35  # taking over the lock of a run that was killed may need a whole sweep first
GONE_S = 20
LIMITER_S = 10  # to start
LIMITERS = 5  # at most this many in one run, should something keep ending them
LATE_S = 60  # after the time limit the supervisor gets this long to end the run before the limiter does it
SIGKILL = getattr(signal, 'SIGKILL', 9)
DIRS = ('inputs', 'packs', 'home', 'tmp', 'cache', 'cache/pip', 'cache/torch', 'cache/huggingface', 'cache/cuda')
PYTHON_DIRS = ('/opt/conda/bin', '/venv/main/bin', '/opt/venv/bin', '/venv/bin', '/usr/local/bin', '/usr/bin')
TAG = re.compile(r'[A-Za-z0-9_-]{1,64}')
# All that our processes get of the environment of the instance. What the image or the user set for their own programs (for
# pip, Python, conda, git, Hugging Face, ...) could lead ours out of the run folder, or to a key.
ALLOWED = re.compile(r'PATH|LD_LIBRARY_PATH|LANG|LC_[A-Z]+|TZ|USER|LOGNAME|SHELL|(NVIDIA|CUDA)_[A-Z0-9_]+')
DROPPED = ('CONTAINER_API_KEY', 'VAST_API_KEY', 'NVIDIA_API_KEY')  # whatever ALLOWED says
NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)


class Problem(Exception):
    """A refusal, in words for the user."""


class Machine:
    """What the logic below needs from the system; tests replace it."""
    proc = '/proc'
    pidfd = False  # only for real processes: a test's made-up number may belong to a real one

    def __init__(self):
        self.pidfd = hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal')  # Python 3.9
        self.env = dict(os.environ)
        self.pid = os.getpid()
        self.sleep, self.clock = time.sleep, time.monotonic

    def home(self):
        return os.path.expanduser('~')

    def _read(self, pid, name):
        with open(os.path.join(self.proc, str(pid), name), 'rb') as stream:
            return stream.read()

    def start_time(self, pid):
        """When the process started, in clock ticks since boot (with its number this names one process); None when it is
        gone or only waits to be collected."""
        try:
            fields = self._read(pid, 'stat').rpartition(b')')[2].split()  # its name may hold spaces and brackets
            return None if fields[0] in (b'Z', b'X') else int(fields[19])
        except (OSError, ValueError, IndexError):
            return None

    def environ(self, pid):
        """The environment the process was started with; {} when it cannot be read."""
        try:
            raw = self._read(pid, 'environ')
        except OSError:
            return {}
        pairs = (entry.partition(b'=') for entry in raw.split(b'\0') if b'=' in entry)
        return {k.decode('utf-8', 'replace'): v.decode('utf-8', 'replace') for k, _, v in pairs}

    def pids(self):
        try:
            return [int(name) for name in os.listdir(self.proc) if name.isdigit()]
        except OSError:
            return []

    def kill(self, pid, signum):
        with contextlib.suppress(OSError):
            os.kill(pid, signum)

    def kill_marked(self, pid, start, run_id, signum):
        """Signal the process that was found with this number, start time and mark, and never one that got the number
        since. An open pidfd stays with one process, so what is checked after opening it is what gets the signal.
        Without pidfds (older Python or kernel, or a container that forbids them) the check comes right before."""
        fd = None
        if self.pidfd:
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                return
            except OSError:
                pass
        try:
            if self.environ(pid).get(MARK) != run_id or self.start_time(pid) != start:
                return
            if fd is not None:
                try:
                    signal.pidfd_send_signal(fd, signum)
                    return
                except ProcessLookupError:
                    return
                except OSError:
                    if self.start_time(pid) != start:
                        return
            self.kill(pid, signum)
        finally:
            if fd is not None:
                os.close(fd)

    def kill_group(self, child, signum):
        """The group of our own child, which has not been waited for yet: its number cannot belong to anyone else."""
        with contextlib.suppress(OSError):
            os.killpg(child.pid, signum)

    def popen(self, command, **kwargs):
        return subprocess.Popen(command, **kwargs)

    def output(self, command, timeout=20):
        """What a command prints, or None when it fails."""
        try:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.decode('utf-8', 'replace') if done.returncode == 0 else None

    def free_bytes(self, path):
        return shutil.disk_usage(path).free


# ---------- files ----------

def write_text(path, text, mode=0o600):
    """The whole text or nothing: written beside the file, then renamed."""
    part = path + '.part'
    with contextlib.suppress(OSError):
        os.unlink(part)
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(text.encode('utf-8'))
    for pause in (0.01, 0.05, 0.2, 0):  # Windows (the tests) refuses while another thread reads the file
        try:
            os.replace(part, path)
            return
        except PermissionError:
            if not pause:
                raise
            time.sleep(pause)


def read_text(path, follow=False):
    """What the file holds, '' when there is none. A link is not followed, unless ``follow``."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | (0 if follow else NOFOLLOW)), 'rb') as stream:
            return stream.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def appending(path):
    """The file, open for adding to it; made when missing. A link is an error."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | NOFOLLOW, 0o600), 'ab')


def read_object(path):
    try:
        data = json.loads(read_text(path))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def real_dir(path):
    """Whether the path is a folder itself, not a link to one."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def run_path(base, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f]{8}', run_id):
        raise Problem('that is not a run id')
    return os.path.join(base, run_id)


def own_folder(base, run_id):
    """The folder of this run, checked: a real folder in a real folder, with our file and this run's id in it."""
    run = run_path(base, run_id)
    mark = os.path.join(run, SENTINEL)
    if not real_dir(base) or not real_dir(run) or os.path.islink(mark) or read_text(mark).strip() != run_id:
        raise Problem('the run folder %s is missing or is not the one of this run' % run)
    return run


def make_base(base):
    with contextlib.suppress(FileExistsError):
        os.mkdir(base, 0o700)
    if not real_dir(base):
        raise Problem('%s exists on the instance but is not a folder' % base)


def make_run(base, run_id):
    run = run_path(base, run_id)
    os.mkdir(run, 0o700)  # fails when it exists: a run id is used once
    write_text(os.path.join(run, SENTINEL), run_id + '\n')
    return run


def status_of(run):
    return read_text(os.path.join(run, 'status')).strip()


def set_status(run, status):
    write_text(os.path.join(run, 'status'), status + '\n')


def note(run, text):
    with contextlib.suppress(OSError):
        with appending(os.path.join(run, 'progress.log')) as stream:
            stream.write((text + '\n').encode('utf-8'))


def drop_tokens(run):
    for name in ('.tokens', '.tokens.part'):
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(run, name))


# ---------- which machine is this ----------

def parse_id(raw):
    match = re.fullmatch(r'(?:C\.)?([1-9][0-9]*)', (raw or '').strip())
    return int(match.group(1)) if match else None


def identity(machine):
    """The instance ids this machine gives itself: a set, normally of one. ssh does not always pass the container's
    variables on, so its first process is asked too, and then the label vast.ai leaves in the home folder."""
    first = machine.environ(1)
    for name in ('CONTAINER_ID', 'VAST_CONTAINERLABEL'):
        found = {parse_id(env.get(name)) for env in (machine.env, first)} - {None}
        if found:
            return found
    return {parse_id(read_text(os.path.join(machine.home(), '.vast_containerlabel'), follow=True))} - {None}


def check_identity(machine, instance):
    found = identity(machine)
    if not found:
        raise Problem('the machine that answered does not say which vast.ai instance it is, so nothing was done there')
    if found != {instance}:
        raise Problem('the machine that answered is instance %s, not %d, so nothing was done there'
                      % (' or '.join(str(i) for i in sorted(found)), instance))


# ---------- processes ----------

def alive(machine, owner):
    """Whether the process a file names (pid and start time) still runs."""
    pid, started = owner.get('pid'), owner.get('start')
    return type(pid) is int and type(started) is int and pid > 0 and machine.start_time(pid) == started


def marked(machine, run_id, spare=None):
    """The live processes that were started with this run's mark, without the one that asks (and ``spare``)."""
    return [pid for pid in machine.pids() if pid not in (machine.pid, spare) and pid > 1
            and machine.environ(pid).get(MARK) == run_id and machine.start_time(pid) is not None]


def sweep(machine, run_id, spare=None):
    """End what still runs with this run's mark. Returns what is left (nothing, normally)."""
    for signum, seconds in ((signal.SIGTERM, SWEEP_S), (SIGKILL, KILL_S)):
        until = machine.clock() + seconds
        told = set()
        while True:
            left = [(pid, machine.start_time(pid)) for pid in marked(machine, run_id, spare)]
            if not left:
                return []
            for one in left:
                if one not in told and one[1] is not None:
                    machine.kill_marked(one[0], one[1], run_id, signum)
                    told.add(one)
            if machine.clock() >= until:
                break
            machine.sleep(0.2)
    return marked(machine, run_id, spare)


def wait_child(machine, child, seconds):
    until = machine.clock() + seconds
    while child.poll() is None:
        if machine.clock() >= until:
            return False
        machine.sleep(0.2)
    return True


def end_child(machine, child):
    for signum, seconds in ((signal.SIGTERM, TERM_S), (SIGKILL, KILL_S)):
        if child.poll() is not None:
            return
        machine.kill_group(child, signum)
        if wait_child(machine, child, seconds):
            return


# ---------- the lock: one run on an instance at a time ----------

@contextlib.contextmanager
def guard(base, machine):
    """Only one process at a time looks at and changes the lock. The system lets go of it when that process ends."""
    try:
        import fcntl
    except ImportError:  # not Linux: the tests
        yield
        return
    try:
        stream = appending(os.path.join(base, '.guard'))
    except OSError as exc:
        raise Problem('the guard file of the lock on the instance cannot be opened (%s)' % exc.strerror)
    with stream:
        until = machine.clock() + GUARD_S
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if machine.clock() >= until:
                    raise Problem('the lock on the instance is busy; try again')
                machine.sleep(0.2)
        yield


def lock_holder(base, machine):
    """The owner of the lock when its supervisor still runs, else None."""
    owner = read_object(os.path.join(base, 'lock', 'owner.json'))
    return owner if owner and alive(machine, owner) else None


def _remove_lock(lock):
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(lock, 'owner.json'))
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(lock, 'owner.json.part'))
    os.rmdir(lock)


def clear_old_run(base, owner, machine):
    """Before the lock of a run whose supervisor is gone is taken over: end what still runs of it, which may be using the
    GPU, without anything that keeps its time limit."""
    old = owner.get('run_id')
    try:
        run_path(base, old)
    except Problem:  # no owner: that process ended before it started anything
        return
    left = sweep(machine, old)
    if left:
        raise Problem('an earlier optimizer job (run %s) was cut off, and process %s of it could not be ended; restart the '
                      'instance to free its GPU' % (old, ', '.join(str(pid) for pid in left)))
    with contextlib.suppress(Problem, OSError):  # its folder may be gone
        run = own_folder(base, old)
        drop_tokens(run)
        if status_of(run) not in FINAL:
            set_status(run, 'failed')


def take_lock(base, run_id, machine):
    """None when the lock is ours now, else its owner. Under the guard, a lock without an owner is what a process left
    that ended between two steps, so it is as stale as one whose supervisor is gone."""
    lock = os.path.join(base, 'lock')
    with guard(base, machine):
        try:
            os.mkdir(lock, 0o700)
        except FileExistsError:
            if not real_dir(lock):
                raise Problem('%s exists on the instance but is not a folder' % lock)
            owner = lock_holder(base, machine)
            if owner:
                return owner
            clear_old_run(base, read_object(os.path.join(lock, 'owner.json')), machine)
            _remove_lock(lock)
            os.mkdir(lock, 0o700)
        write_text(os.path.join(lock, 'owner.json'),
                   json.dumps({'run_id': run_id, 'pid': machine.pid, 'start': machine.start_time(machine.pid)}))
    return None


def _release(base, run_id, machine):
    lock = os.path.join(base, 'lock')
    owner = read_object(os.path.join(lock, 'owner.json')) if real_dir(lock) else {}
    if owner.get('run_id') == run_id and (owner.get('pid') == machine.pid or not alive(machine, owner)):
        with contextlib.suppress(OSError):
            _remove_lock(lock)


def release_lock(base, run_id, machine):
    """Remove the lock when it is this run's and its supervisor is gone or is the one that asks."""
    if real_dir(os.path.join(base, 'lock')):
        with guard(base, machine):
            _release(base, run_id, machine)


def finish(base, run_id, final, machine, left=()):
    """The end of a run: no tokens, a final status (the first one stays) and no lock. While something of the run is
    ``left`` the lock stays, so that the next run tries again to end it, or refuses. ``go`` writes the tokens under the
    same guard, so it either comes before this or sees that the run is over."""
    run = os.path.join(base, run_id)

    def settle():
        if real_dir(run):
            drop_tokens(run)
            with contextlib.suppress(OSError):  # a full disk: the PC then sees that the supervisor is gone
                if status_of(run) not in FINAL:
                    set_status(run, final)
    try:
        with guard(base, machine):
            settle()
            if not left:
                _release(base, run_id, machine)
    except Problem:  # the guard is busy; the lock is then stale once this process has ended
        settle()


# ---------- the supervisor ----------

def clean_env(*environs):
    """What our own processes may have of these environments; a later one goes first."""
    env = {}
    for environ in environs:
        env.update((k, v) for k, v in environ.items() if v and ALLOWED.fullmatch(k) and k not in DROPPED)
    return env


def job_env(environ, run, run_id, tokens):
    """The job's environment: home, caches and settings in the run folder, only the tokens that were sent, no other key."""
    cache = run + '/cache'
    return dict(clean_env(environ), **{
        MARK: run_id, 'MQO_NO_RENT': '1', 'HOME': run + '/home', 'TMPDIR': run + '/tmp', 'XDG_CACHE_HOME': cache,
        'PIP_CACHE_DIR': cache + '/pip', 'TORCH_HOME': cache + '/torch', 'HF_HOME': cache + '/huggingface',
        'CUDA_CACHE_PATH': cache + '/cuda', 'TRITON_CACHE_DIR': cache + '/triton', 'NUMBA_CACHE_DIR': cache + '/numba',
        'MPLCONFIGDIR': cache + '/matplotlib', 'XDG_CONFIG_HOME': run + '/home/.config',
        'XDG_DATA_HOME': run + '/home/.local/share', 'PIP_CONFIG_FILE': '/dev/null', 'PYTHONNOUSERSITE': '1',
        'GIT_CONFIG_GLOBAL': '/dev/null', 'GIT_TERMINAL_PROMPT': '0',
        'HF_TOKEN': tokens.get('HF_TOKEN') or '', 'CIVITAI_TOKEN': tokens.get('CIVITAI_TOKEN') or '',
        'HF_XET_HIGH_PERFORMANCE': '1', 'PYTHONUNBUFFERED': '1',
        # the same first GPU as nvidia-smi's, which is the one that was checked to be free
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '0'})


def read_go(run):
    """What ``go`` left for the job. The file with the tokens is gone before it is read (Windows, in the tests: after)."""
    try:
        with os.fdopen(os.open(os.path.join(run, '.tokens'), os.O_RDONLY | NOFOLLOW), 'rb') as stream:
            drop_tokens(run)
            given = json.loads(stream.read().decode('utf-8'))
    finally:
        drop_tokens(run)
    return given


def launch(machine, run, run_id, words):
    """This program once more, from its copy in the run folder and in a session of its own. ``-I``: nothing in that folder
    or in the user's settings for Python changes what it imports."""
    with appending(os.path.join(run, 'supervisor.log')) as log:
        return machine.popen([sys.executable, '-I', '-B', run + '/own_supervisor.py', 'supervise', run_id] + words, cwd=run,
                             env=dict(clean_env(machine.env), **{MARK: run_id}), stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)


def start_limiter(machine, run, run_id, seconds, me):
    """The limiter, once it says that it runs, else None."""
    path = os.path.join(run, 'limiter.json')
    with contextlib.suppress(OSError):
        os.unlink(path)
    child = launch(machine, run, run_id, [repr(float(seconds)), 'limiter', str(me['pid']), str(me['start'])])
    until = machine.clock() + LIMITER_S
    while machine.clock() < until and child.poll() is None:
        if alive(machine, read_object(path)):
            return child
        machine.sleep(0.1)
    end_child(machine, child)
    return None


def limit(base, run_id, seconds, supervisor, machine):
    """The limiter: does nothing while the supervisor lives, up to the time limit and LATE_S more. Then it ends what is
    left of this run and closes it, as the supervisor would have done."""
    run = own_folder(base, run_id)
    capped = machine.clock() + seconds
    write_text(os.path.join(run, 'limiter.json'), json.dumps({'pid': machine.pid, 'start': machine.start_time(machine.pid)}))
    while alive(machine, supervisor) and machine.clock() < capped + LATE_S:
        machine.sleep(0.5)
    final = ('stopped' if os.path.lexists(os.path.join(run, 'stop')) else
             'capped' if machine.clock() >= capped else 'failed')
    if status_of(run) not in FINAL:
        note(run, 'mqo: the supervisor %s; ending the job' % ('did not end the run in time' if alive(machine, supervisor)
                                                              else 'was ended from outside'))
    left = sweep(machine, run_id)
    if left:
        note(run, 'mqo: could not end process(es) %s' % left)
    finish(base, run_id, final, machine, left)
    return 0


def supervise(base, run_id, seconds, machine):
    run = own_folder(base, run_id)
    deadline = machine.clock() + seconds
    me = {'pid': machine.pid, 'start': machine.start_time(machine.pid), 'run_id': run_id}
    told = []
    for name in ('SIGTERM', 'SIGINT', 'SIGHUP'):
        if hasattr(signal, name):
            with contextlib.suppress(ValueError, OSError):  # not the main thread: the tests
                signal.signal(getattr(signal, name), lambda *_: told.append(1))

    def say(state, **more):
        write_text(os.path.join(run, 'supervisor.json'), json.dumps(dict(me, state=state, **more)))

    try:
        holder = take_lock(base, run_id, machine)
    except Problem as exc:
        set_status(run, 'failed')
        say('refused', why=str(exc))
        return 3
    if holder:
        set_status(run, 'failed')
        say('busy', holder=holder.get('run_id'))
        return 3

    def over():
        """Why the run has to end now, or None."""
        if told or os.path.lexists(os.path.join(run, 'stop')):
            return 'stopped'
        return 'capped' if machine.clock() >= deadline else None

    child, limiter, limiters, holding, final = None, None, 1, False, 'failed'
    try:
        limiter = start_limiter(machine, run, run_id, deadline - machine.clock(), me)
        if limiter is None:
            raise Problem('the process that keeps the time limit did not start on the instance')
        say('holding')
        holding = True
        while not over() and not os.path.lexists(os.path.join(run, 'go')):
            machine.sleep(0.1)  # short: the tokens lie in a file until this sees ``go``
        why = over()
        if why:
            final = why
        else:
            given = read_go(run)
            set_status(run, 'starting')
            env = clean_env(machine.environ(1), machine.env)  # ssh may leave out what the image set for its programs
            with appending(os.path.join(run, 'progress.log')) as log:
                child = machine.popen(['bash', run + '/own_job.sh', run, str(given.get('python') or '')], cwd=run,
                                      env=job_env(env, run, run_id, given), stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            given = env = None
            while child.poll() is None and not over():
                if (limiter is None or limiter.poll() is not None) and limiters < LIMITERS:
                    limiters += 1
                    limiter = start_limiter(machine, run, run_id, max(0, deadline - machine.clock()), me)
                machine.sleep(1)
            code = child.poll()
            final = over() if code is None else ('complete' if code == 0 else 'failed')
    except Exception as exc:  # noqa: BLE001 - whatever it is, the job below must be ended and the lock released
        text = str(exc) if isinstance(exc, Problem) else '%s: %s' % (type(exc).__name__, exc)
        note(run, 'mqo: the supervisor failed: ' + text)
        if not holding:
            with contextlib.suppress(OSError):
                say('refused', why=text)
    finally:
        left = ()
        try:
            if child is not None:
                end_child(machine, child)
            left = sweep(machine, run_id, limiter.pid if limiter else None)
            if left:
                final = 'failed'
                note(run, 'mqo: could not end process(es) %s' % left)
        finally:
            finish(base, run_id, final, machine, left)
            if limiter is not None:  # last: until here it would have done the rest
                end_child(machine, limiter)
    return 0


# ---------- the commands ----------

def pythons(machine):
    """The Python with the newest PyTorch: the job keeps the image's own. ``{"python", "torch"}`` or {}."""
    dirs = []
    for env in (machine.env, machine.environ(1)):
        dirs += [d for d in (env.get('PATH') or '').split(':') if d.startswith('/')]
    best, seen = {}, set()
    code = ('import sys, importlib.util as u\n'
            'from importlib import metadata as m\n'
            'print("ok", m.version("torch") if sys.version_info >= (3, 10) and u.find_spec("torch") else "")')
    for folder in dirs + list(PYTHON_DIRS):
        for name in ('python3', 'python'):
            path = folder.rstrip('/') + '/' + name
            if path in seen or not os.path.exists(path) or not os.access(path, os.X_OK):
                continue
            seen.add(path)
            words = (machine.output([path, '-I', '-B', '-c', code]) or '').split()
            if len(words) == 2 and words[0] == 'ok':
                version = [int(n) for n in re.findall(r'\d+', words[1].split('+')[0])[:3]]
                if not best or version > best['version']:
                    best = {'python': path, 'torch': words[1], 'version': version}
    best.pop('version', None)
    return best


def gpus(machine):
    text = machine.output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total', '--format=csv,noheader,nounits'])
    found = []
    for line in (text or '').splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 4 and parts[0].isdigit() and parts[2].isdigit() and parts[3].isdigit():
            found.append({'index': int(parts[0]), 'name': parts[1], 'used_mb': int(parts[2]), 'total_mb': int(parts[3])})
    return found


def probe(base, instance, machine):
    """Only reads."""
    check_identity(machine, instance)
    there = base
    while not os.path.isdir(there):
        there = os.path.dirname(there)
    holder = lock_holder(base, machine)
    return dict(pythons(machine), gpus=gpus(machine), free=machine.free_bytes(there),
                busy=holder.get('run_id') if holder else None)


def start(base, instance, run_id, seconds, machine, source):
    """The first write on the machine: the run folder, then the supervisor, which takes the lock."""
    check_identity(machine, instance)
    if not (0 < seconds < 1e8):
        raise Problem('the time limit is not usable')
    make_base(base)
    try:
        run = make_run(base, run_id)
    except FileExistsError:
        raise Problem('the run was stopped before it started')
    for name in DIRS:
        os.mkdir(os.path.join(run, name), 0o700)
    write_text(run + '/own_supervisor.py', source)
    set_status(run, 'waiting')
    child = launch(machine, run, run_id, [repr(float(seconds))])
    until = machine.clock() + START_S
    while machine.clock() < until:
        said = read_object(os.path.join(run, 'supervisor.json'))
        if said.get('state') == 'holding':
            return {'run': run}
        if said.get('state') == 'busy':
            raise Problem(busy_text(said.get('holder')))
        if said.get('state') == 'refused':
            raise Problem(str(said.get('why')))
        if child.poll() is not None:
            break
        machine.sleep(0.1)
    raise Problem('the supervisor did not start on the instance: '
                  + (read_text(os.path.join(run, 'supervisor.log')).strip().splitlines() or ['no reason given'])[-1][:300])


def busy_text(holder):
    return 'another optimizer job (run %s) is using this instance' % (holder or 'unknown')


def inside(run, relative):
    """A path in the run folder, from a relative one with plain parts. None of the folders on the way that exist may be a
    link (or a file): it could lead out of the run folder."""
    parts = relative.split('/') if isinstance(relative, str) else ['']
    if any(p in ('', '.', '..') or '\0' in p for p in parts):
        raise Problem('that path is not inside the run folder')
    folder = run
    for part in parts[:-1]:
        folder = os.path.join(folder, part)
        if os.path.lexists(folder) and not real_dir(folder):
            raise Problem('that path is not inside the run folder: %s is not a folder' % folder)
    return os.path.join(run, *parts)


def place(base, instance, run_id, machine, request):
    """Give an uploaded file its real name (it was copied under a plain one)."""
    check_identity(machine, instance)
    run = own_folder(base, run_id)
    source, target = inside(run, request.get('from')), inside(run, request.get('to'))
    if os.path.islink(source) or not os.path.isfile(source):
        raise Problem('the uploaded file is not there')
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.replace(source, target)  # a link with the target's name is replaced itself, not followed
    return {}


def go(base, instance, run_id, machine, request):
    """Everything is there: hand the tokens over (a file only root can read) and let the job start. Only while both the
    supervisor, which reads that file, and the limiter, which removes it when the supervisor cannot, are there."""
    check_identity(machine, instance)
    run = own_folder(base, run_id)
    given = {k: v for k, v in request.items() if k in ('HF_TOKEN', 'CIVITAI_TOKEN', 'python') and isinstance(v, str)}
    with guard(base, machine):
        if os.path.lexists(os.path.join(run, 'go')):  # asked again after an answer that got lost
            return {}
        if (status_of(run) != 'waiting' or os.path.lexists(os.path.join(run, 'stop'))
                or not all(alive(machine, read_object(os.path.join(run, name))) for name in ('supervisor.json', 'limiter.json'))):
            raise Problem('the supervisor on the instance has ended before the job could start')
        try:
            write_text(os.path.join(run, '.tokens'), json.dumps(given), 0o600)
            write_text(os.path.join(run, 'go'), '')
        except BaseException:
            drop_tokens(run)
            raise
    return {}


def poll(base, instance, run_id, machine):
    check_identity(machine, instance)
    run = own_folder(base, run_id)
    running = alive(machine, read_object(os.path.join(run, 'supervisor.json')))  # before the status: it writes it, then ends
    tail = b''
    with contextlib.suppress(OSError):
        with os.fdopen(os.open(os.path.join(run, 'progress.log'), os.O_RDONLY | NOFOLLOW), 'rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 65536))
            tail = b'\n'.join(stream.read().split(b'\n')[-201:])
    clips = os.path.join(run, 'results', 'compare')
    names = sorted(os.listdir(clips)) if os.path.isdir(clips) else []
    status = status_of(run)
    if status == 'waiting' and os.path.lexists(os.path.join(run, 'go')):
        status = 'starting'  # the supervisor sees it within a second
    return {'status': status, 'alive': running, 'tail': tail.decode('utf-8', 'replace'),
            'report': os.path.isfile(os.path.join(run, 'results', 'report.json')),
            'clips': [n for n in names if TAG.fullmatch(n) and os.path.isfile(os.path.join(clips, n, 'result.json'))]}


def files_in(folder):
    found = {}
    for parent, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(parent, name)
            found[os.path.relpath(path, folder).replace(os.sep, '/')] = os.path.getsize(path)
    return found


def manifest(base, instance, run_id, machine, calibration):
    """Every file there is to copy, with its size. Without ``calibration`` its large captures are moved out of the
    results first (nothing is deleted)."""
    check_identity(machine, instance)
    run = own_folder(base, run_id)
    captures = os.path.join(run, 'results', 'calibration')
    if not calibration and real_dir(os.path.dirname(captures)) and real_dir(captures):
        os.rename(captures, os.path.join(run, 'calibration-not-copied'))
    return {name: files_in(os.path.join(run, name)) for name in ('results', 'models')}


def stop(base, instance, run_id, machine, wait):
    """End this run's job and its supervisor. ``stopped`` is only true when nothing of it runs any more."""
    check_identity(machine, instance)
    run = run_path(base, run_id)
    if not os.path.lexists(base) or (real_dir(base) and not os.path.lexists(run)):
        # Not there: a start that is still on its way finds the folder taken, or the stop file, and starts nothing.
        make_base(base)
        with contextlib.suppress(FileExistsError):
            make_run(base, run_id)
    supervisor = {}
    if real_dir(base) and real_dir(run):
        write_text(os.path.join(run, 'stop'), '')
        until = machine.clock() + wait
        early = machine.clock() + min(3, wait)  # a supervisor that has only just been started writes its file soon
        while machine.clock() < until:
            supervisor = read_object(os.path.join(run, 'supervisor.json'))
            if supervisor and not alive(machine, supervisor):
                break
            if not supervisor and machine.clock() >= early:
                break
            if not supervisor and not marked(machine, run_id):
                break
            machine.sleep(0.2)
    left = sweep(machine, run_id)
    stopped = not left and not alive(machine, supervisor)
    if stopped and real_dir(base):
        finish(base, run_id, 'stopped', machine)
    elif real_dir(base) and real_dir(run):
        drop_tokens(run)
    return {'stopped': stopped, 'status': status_of(run)}


def delete(base, instance, run_id, machine):
    """Remove this run's folder and nothing else. The PC asks for it only after it has every result."""
    check_identity(machine, instance)
    run = own_folder(base, run_id)
    if status_of(run) != 'complete':
        raise Problem('the job is not complete, so its folder was kept')
    until = machine.clock() + GONE_S
    while alive(machine, read_object(os.path.join(run, 'supervisor.json'))) or marked(machine, run_id):
        if machine.clock() >= until:
            raise Problem('something of the job still runs, so its folder was kept')
        machine.sleep(0.2)
    shutil.rmtree(own_folder(base, run_id))
    return {'deleted': True}


def main(argv, base, machine=None, source=None, stdin=None):
    machine = machine or Machine()
    try:
        command, args = argv[0], argv[1:]
        if command == 'supervise':  # <run id> <seconds> [limiter <pid> <start time> of the supervisor]
            if args[2:3] == ['limiter']:
                return limit(base, args[0], float(args[1]), {'pid': int(args[3]), 'start': int(args[4])}, machine)
            return supervise(base, args[0], float(args[1]), machine)
        instance = int(args[0])

        def request():
            data = json.loads((stdin or sys.stdin.buffer).read().decode('utf-8'))
            return data if isinstance(data, dict) else {}
        answer = {
            'probe': lambda: probe(base, instance, machine),
            'start': lambda: start(base, instance, args[1], float(args[2]), machine, source),
            'place': lambda: place(base, instance, args[1], machine, request()),
            'go': lambda: go(base, instance, args[1], machine, request()),
            'poll': lambda: poll(base, instance, args[1], machine),
            'manifest': lambda: manifest(base, instance, args[1], machine, args[2] == 'all'),
            'stop': lambda: stop(base, instance, args[1], machine, float(args[2])),
            'delete': lambda: delete(base, instance, args[1], machine),
        }[command]()
        code = 0
    except Problem as exc:
        answer, code = {'error': str(exc)}, 3
    except Exception as exc:  # noqa: BLE001 - the PC shows it
        answer, code = {'error': '%s: %s' % (type(exc).__name__, exc)}, 4
    print('@mqo ' + json.dumps(answer), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:], BASE, source=globals().get('SOURCE')))
