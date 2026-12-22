"""Compare prompts (1.13.0): caption a few images with 2-3 prompts and hand the texts back, nothing is written here.

The runner has no widgets. Its signals are emitted from worker threads, so connect them to methods of a
QObject that lives in the GUI thread (the default AutoConnection then queues them)."""
import queue
import threading

from PySide6.QtCore import QObject, Signal

from . import backend

MAX_WORKERS = 12  # 3 prompts x 4 images; more would only queue behind the servers anyway


class CompareRunner(QObject):
    # Every signal starts with the run id start() returned: signals are queued across threads, so one of a
    # stopped run can land after the next run began. The receiver ignores ids that are not its current run.
    started = Signal(int, int, int)      # run id, image index, variant index: the request is going out
    result = Signal(int, int, int, str)  # run id, image index, variant index, caption (prefix, suffix included)
    cut = Signal(int, int, int)          # run id, image index, variant index: the next result hit Max new tokens
    failed = Signal(int, int, int, str)  # run id, image index, variant index, message
    finished = Signal(int)               # run id; once per run, after the last result; nothing follows it

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._closed = True              # no run is going (or finished has been emitted)
        self._threads = []
        self._run_id = 0

    @property
    def active(self):
        return not self._closed

    def start(self, paths, variants, endpoints, s):
        """paths: image files; variants: [(system, user)]; endpoints: dicts with url/model/slots/name.
        Returns the run id that every signal of this run carries."""
        if not self._closed:
            raise RuntimeError("A comparison is already running")
        tasks = queue.Queue()
        for i in range(len(paths)):
            for v in range(len(variants)):
                tasks.put((i, v))
        total = tasks.qsize()
        self._cancel = threading.Event()  # a fresh flag: a worker of an older run can't see this one
        self._run_id += 1
        run_id = self._run_id
        self._closed = False
        if not total or not endpoints:
            self._close(self._cancel)
            return run_id
        # one worker per slot, dealt out over the endpoints in turns, at most MAX_WORKERS
        slots = {ep["name"]: max(1, int(ep.get("slots", 1))) for ep in endpoints}
        plan = []
        while len(plan) < min(MAX_WORKERS, total) and any(slots.values()):
            for ep in endpoints:
                if slots[ep["name"]] > 0 and len(plan) < min(MAX_WORKERS, total):
                    slots[ep["name"]] -= 1
                    plan.append(ep)
        planned = {ep["name"] for ep in plan}
        run = {"id": run_id, "spare": [ep for ep in endpoints if ep["name"] not in planned], "error": "",
               "tasks": tasks, "cancel": self._cancel, "paths": list(paths), "variants": list(variants),
               "s": dict(s), "b64": {}, "b64_lock": threading.Lock(), "running": len(plan), "by_ep": {},
               "down": set(), "flying": 0, "names": {ep["name"] for ep in endpoints}}
        for ep in plan:
            run["by_ep"][ep["name"]] = run["by_ep"].get(ep["name"], 0) + 1
        self._threads = [threading.Thread(target=self._worker, args=(ep, run), daemon=True) for ep in plan]
        for t in self._threads:
            t.start()
        return run_id

    def cancel(self):
        """Stop at once: requests already sent are abandoned, and finished is emitted now."""
        self._cancel.set()
        self._close(None)

    # ------------------------------------------------------------------ internals

    def _close(self, token):
        """Emit finished once. Under the lock, so a result can't slip in behind it. `token` is the
        run's cancel flag: a worker of an older run closes nothing of a newer one (None = the current run)."""
        with self._lock:
            if token is not None and token is not self._cancel:
                return
            was_open = not self._closed
            self._closed = True
            run_id = self._run_id
        if was_open:
            try:
                self.finished.emit(run_id)
            except RuntimeError:  # the window is gone
                pass

    def _emit(self, cancel, signal, *args):
        """Emit unless this run was cancelled or already finished."""
        with self._lock:
            if cancel.is_set() or self._closed or cancel is not self._cancel:
                return
            try:
                signal.emit(self._run_id, *args)
            except RuntimeError:  # the window (our parent) was deleted
                cancel.set()

    @staticmethod
    def _leave(run, ep):
        """Take a worker off the running counts (the lock is held). Returns True."""
        run["running"] -= 1
        run["by_ep"][ep["name"]] -= 1
        return True

    def _landed(self, run):
        with self._lock:
            run["flying"] -= 1

    def _image(self, run, i):
        with run["b64_lock"]:
            if i not in run["b64"]:
                try:
                    run["b64"][i] = backend.encode_image(run["paths"][i], int(run["s"]["max_image_side"]))
                except Exception as e:  # noqa: BLE001
                    run["b64"][i] = e
            got = run["b64"][i]
        if isinstance(got, Exception):
            raise RuntimeError(f"Could not read the image: {got}")
        return got

    def _worker(self, ep, run):
        cancel, tasks, s = run["cancel"], run["tasks"], run["s"]
        session = backend.local_session(ep["url"])
        left = False  # this worker already took itself off the running count
        try:
            while not cancel.is_set():
                wait = False
                with self._lock:
                    # looking and leaving are one step, so a worker retiring with a cell (below) can't
                    # put it back after the last one that could take it has gone
                    if ep["name"] in run["down"]:  # known down: no more cells go there
                        left = self._leave(run, ep)
                        return
                    try:
                        i, v = tasks.get_nowait()
                        run["flying"] += 1
                    except queue.Empty:
                        if run["flying"] > 0:
                            wait = True  # a cell in flight may come back (its server fails): stay for it
                        else:
                            left = self._leave(run, ep)
                            return
                if wait:
                    cancel.wait(0.02)
                    continue
                self._emit(cancel, self.started, i, v)
                try:
                    b64 = self._image(run, i)
                    system, user = run["variants"][v]
                    sys_p, user_p, s_p = backend.fill_for_image(run["paths"][i], system, user, s,
                                                                folder_prompts=False)
                    raw, finish = backend.request_with_retry(ep, b64, sys_p, user_p, s_p, session,
                                                             wait=cancel.wait)
                    text = backend.clean_caption(raw, s_p)
                except backend.Stopped:
                    self._landed(run)
                    return
                except backend.EndpointDown as e:
                    if cancel.is_set():
                        self._landed(run)
                        return
                    with self._lock:
                        run["flying"] -= 1
                        run["down"].add(ep["name"])
                        run["error"] = str(e)
                        # the cell goes back, and this worker leaves; a listed server that had no worker
                        # yet gets one. When no worker is left the last one out fails every waiting cell
                        # with this error at once (no more retries on a server known to be down).
                        tasks.put((i, v))
                        while run["spare"]:
                            nxt = run["spare"].pop(0)
                            if nxt["name"] in run["down"]:
                                continue
                            run["running"] += 1
                            run["by_ep"][nxt["name"]] = run["by_ep"].get(nxt["name"], 0) + 1
                            threading.Thread(target=self._worker, args=(nxt, run), daemon=True).start()
                            break
                        left = self._leave(run, ep)
                        return
                except Exception as e:  # noqa: BLE001
                    self._emit(cancel, self.failed, i, v, str(e))
                    self._landed(run)
                    continue
                if finish == "length":
                    self._emit(cancel, self.cut, i, v)
                self._emit(cancel, self.result, i, v, text)
                self._landed(run)
        finally:
            session.close()
            with self._lock:
                if not left:
                    self._leave(run, ep)
                last = run["running"] == 0
            if last:
                if not cancel.is_set() and not tasks.empty():
                    # every worker left (their servers went down) with cells still waiting
                    while True:
                        try:
                            i, v = tasks.get_nowait()
                        except queue.Empty:
                            break
                        self._emit(cancel, self.failed, i, v, run["error"] or "No server is responding")
                self._close(cancel)
