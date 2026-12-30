"""Caption on vast.ai, the PC side: rent, upload, pull the captions back, then destroy or stop the instance.

The worker thread:
  1. writes the run to vast_runs.json before the create call (so a crash can't hide a rental),
  2. creates the instance (an unclear answer stays an open run: recovery looks the label up) and starts a detached
     local reaper that destroys it if the app dies before the instance's own watchdog is confirmed running,
  3. waits for ssh and the watchdog, starts setup.sh (llama.cpp, the model, llama-server), encodes the images here
     (backend.encode_image) and uploads them with the runner. The run is saved as "started" before the runner may
     start, so from then on nothing is destroyed unless every caption is safely on this PC,
  4. every ~20 s touches the instance's heartbeat and pulls new lines of results.jsonl into a local journal
     (fsynced), then hands them to the window one by one (`item`); the window writes the caption and acknowledges
     it, and the acknowledged ids are journalled too (applied.txt), so a replay never repeats one,
  5. at the end: destroy only when every uploaded image has a good caption on this PC and the window has handled
     all of them; otherwise stop, and the run stays open for Server > vast.ai runs.
Any unexpected error after the create call stops the instance (or destroys it when nothing was started on it)
and keeps the run open.
"""
import base64
import copy
import json
import os
import tarfile
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from PySide6.QtCore import QObject, Signal

from . import backend, folder_settings, placeholders, vast, vast_reaper, video

POLL_S = 20
READY_TIMEOUT_S = 25 * 60
ARM_TIMEOUT_S = 6 * 60   # the watchdog's kill-switch check retries for up to ~3.5 minutes
SSH_TRIES = 30
# Unpack the upload. Safe to send again after a dropped connection: one unpack at a time, and none once it is done.
UNPACK = (f"cd {vast.REMOTE}&&{{ [ -f ready ]||flock -w 240 unpack.lock sh -c "
          "'[ -f ready ]||{ tar -xf upload.tar&&touch hb ready&&rm -f upload.tar; }'; }")
CAP_MARGIN_S = 90        # the last pull starts this long before the hour cap
NO_CONTACT_CHECK_S = 300  # without ssh this long, ask vast.ai whether the instance still runs
REAPER_START_S = 30     # the detached reaper must say "watching" within this
REAPER_DISARM_S = 30    # and answer "armed" with "disarmed" within this (it looks every 5 s)
HANDSHAKE_STEP_S = 0.1
ENCODE_WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))  # images encoded at once: the instance bills meanwhile
TOUCH_S = 60             # heartbeat during long steps on this PC
FIND_TRIES = 5           # an unresolved create: look for its label this often before giving up for now


class Cancelled(Exception):
    pass


class VastEngine(QObject):
    item = Signal(object)          # one result for the window: {run, id, path, kind ("caption"/"failed"), text, cut}
    progress = Signal(int, int)
    finished = Signal()
    status = Signal(str)           # a short line for the status bar
    log = Signal(str)

    ACK_TIMEOUT_S = 120
    MAX_RESULT_BYTES = 256_000  # per image: a result line is a caption of a few KB (retries append no more lines)

    def __init__(self, api_factory=vast.VastApi, remote_factory=vast.Remote, sleep=time.sleep, clock=time.time,
                 reaper_starter=vast_reaper.start):
        super().__init__()
        self.api_factory, self.remote_factory = api_factory, remote_factory
        self.sleep, self.clock, self.reaper_starter = sleep, clock, reaper_starter
        self.active = False
        self.recovering = False
        self.stop_reason = ""
        self.run = None
        self.run_id = None
        self._action = None     # "destroy" / "stop": the user ended the run and chose this
        self._abandon = False   # the app is closing: leave the instance to its watchdog
        self._ended = False     # the run's end is decided: a cancel comes too late (set under _lock)
        self._api = None
        self._destroy_tried = False  # a destroy of this run was asked of vast.ai already
        self._run_lock = None   # vast.lock_run: held while this window works on the run
        self._lock = threading.Lock()
        self._acks = threading.Condition(self._lock)
        self._dropped = set()
        self._emitted, self._acked, self._unwritten = set(), set(), set()
        self._hashes = {}
        self._marker = None
        self._reaper = None
        self._thread = None

    # ------------------------------------------------------------------ UI thread
    def start(self, job):
        """job: run_id, key, offer (a vast.offer_row), model, slots, ctx, after ("destroy"/"stop"), cap_hours,
        paths, system, user, s (settings), hf_token. False when a run is already going."""
        if self.active or not self._take_run(job["run_id"]):
            return False
        self._begin(job["run_id"], False)
        self._thread = threading.Thread(target=self._guard, args=(self.run_new, job), daemon=True)
        self._thread.start()
        return True

    def recover(self, run, key, action="download"):
        """action: "download" (start the instance if stopped, pull what is left, then finish as chosen at the
        start) or "destroy". False when a run is already going, or another window works on this one."""
        if self.active or not self._take_run(run["run_id"]):
            return False
        self._begin(run["run_id"], True)
        self._thread = threading.Thread(target=self._guard, args=(self.run_recover, run, key, action), daemon=True)
        self._thread.start()
        return True

    def _take_run(self, run_id):
        try:
            self._run_lock = vast.lock_run(run_id)
        except vast.RunInUse:
            return False
        return True

    def _begin(self, run_id, recovering):
        self.active, self.recovering, self.stop_reason, self.run_id = True, recovering, "", run_id
        self._action, self._abandon, self._marker, self._reaper = None, False, None, None
        self.run, self._api, self._destroy_tried = None, None, False
        with self._lock:
            self._ended = False
            self._dropped, self._emitted, self._acked, self._unwritten = set(), set(), set(), set()
        self._hashes = {}

    @property
    def stopping(self):
        """True while a run the user ended still destroys or stops its instance."""
        return self.active and self._action is not None

    def cancel(self, action):
        """Stop pulling and destroy or stop the instance now (action "destroy" or "stop"). False when the run has
        ended already, so nothing will act on it."""
        with self._acks:
            if self._ended:
                return False
            self._action = action
            self._acks.notify_all()
        return True

    def abandon(self):
        """The app closes: stop pulling and leave the instance; it stops itself 30 minutes later."""
        self._abandon = True
        with self._acks:
            self._acks.notify_all()

    def drop(self, paths):
        with self._lock:
            self._dropped.update(paths)

    def is_dropped(self, path):
        with self._lock:
            return path in self._dropped

    def hash_of(self, path):
        """The caption file's hash when the run started (None = there was none); KeyError when not in the run."""
        return self._hashes[path]

    def ack(self, run_id, ident):
        """The window has handled this result for good (written, kept the user's edit, or logged a failed image).
        It counts only once it is journalled (applied.txt, fsynced), so a later replay skips it; when the journal
        can't be written it counts as not written (nack): the run then ends with a stop and stays open."""
        if run_id != self.run_id:
            return
        try:
            path = vast.run_dir(run_id) / "applied.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="ascii") as f:
                f.write(f"{ident}\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            self.log.emit(f"vast.ai: could not note a written caption ({e}); the run stays open")
            return self.nack(run_id, ident)
        with self._acks:
            self._acked.add(ident)
            self._unwritten.discard(ident)
            self._acks.notify_all()

    def nack(self, run_id, ident):
        """The window could not write this caption (the caption file could not be read or written). It stays
        replayable and the instance is not destroyed automatically."""
        if run_id != self.run_id:
            return
        with self._acks:
            self._unwritten.add(ident)
            self._acks.notify_all()

    # ------------------------------------------------------------------ worker thread
    def _guard(self, fn, *args):
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            self.stop_reason = self.stop_reason or f"Caption on vast.ai stopped: {e}"
        finally:
            try:
                self._late_destroy()
            except Exception as e:  # noqa: BLE001
                self.stop_reason = f"Destroying the instance failed: {e}. Destroy it on vast.ai now."
            with self._lock:
                self._ended = True
            vast.unlock_run(self._run_lock)
            self._run_lock = None
            self.active = False
            self.finished.emit()

    def _late_destroy(self):
        """Destroy picked while the run was ending by itself (a failed start, an error, lost contact) still counts."""
        run = self.run
        with self._lock:  # decided together with _ended: a later pick is refused by cancel()
            late = (self._action == "destroy" and not self._destroy_tried and not self._abandon and self._api
                    and run and run.get("instance_id") and run.get("state") != "closed")
            self._ended = not late
        if late:
            self.stop_reason = ""  # it told how to destroy the instance by hand
            self._end(self._api, run, "destroy", forced=True)

    def _say(self, text):
        self.status.emit(text)
        self.log.emit("vast.ai: " + text)

    def _save(self, run):
        vast.save_run(run)

    def run_new(self, job):
        model, s = job["model"], job["s"]
        run_id = job["run_id"]
        label = vast.new_label()
        ids = {}
        paths, clips = video.split_clips(job["paths"])  # vast.ai captions images only
        if clips:
            self._say(f"vast.ai captions images only: {clips} video clip(s) left out.")
        for n, path in enumerate(paths):
            if self._cancelled_before_renting():  # thousands of captions on a slow drive take a while
                return
            try:
                h = vast.caption_fingerprint(path)
            except OSError as e:
                self._emit(run_id, f"x{n:06d}", path, "failed",
                           f"couldn't read the caption file already there, so it is left alone ({e})")
                continue
            ids[f"{n:06d}"] = {"path": path, "hash": h}
        self._hashes = {v["path"]: v["hash"] for v in ids.values()}
        if not ids:
            self.stop_reason = "No image could be prepared, so nothing was rented."
            return
        offer = job["offer"]
        cap_s = int(float(job["cap_hours"]) * 3600)
        deadline = int(self.clock() + cap_s)  # this PC's last pull; the instance counts its own cap from its boot
        api = self._api = self.api_factory(job["key"])
        disk = vast.disk_gb(model, len(ids), s["max_image_side"])
        try:  # every check before the run is recorded: a bad value rents nothing and leaves no record
            payload = vast.create_payload(model, cap_s, label, disk, job.get("hf_token") or "")
            setup = vast.setup_script(model, offer["n"], job["slots"], job["ctx"], s)
        except ValueError as e:
            self.stop_reason = str(e)
            return
        record_s = dict({k: s[k] for k in ("prefix", "suffix", "single_line")}, trigger=s.get("trigger", ""))
        if s.get("folder_settings"):  # a result read after a restart must use the folder values of this run
            record_s["folder_settings"] = copy.deepcopy(s["folder_settings"])
        run = {"run_id": run_id, "label": label, "instance_id": None, "state": "creating", "after": job["after"],
               "created": int(self.clock()), "deadline": deadline, "model": {k: model[k] for k in (
                   "key", "repo", "file", "mmproj", "size", "mmproj_size")},
               "offer": {k: offer[k] for k in ("id", "gpu", "n", "dph", "machine_id", "host_id") if k in offer}, "ids": ids, "manifest": [],
               "settings": record_s,
               "started": False,
               "uploaded": False}
        if self._cancelled_before_renting():
            return
        self.run = run
        try:
            self._save(run)  # before the create call: a crash after it still leaves the label to look up
        except OSError as e:
            self.stop_reason = f"The run could not be recorded ({e}), so nothing was rented."
            return
        if self._cancelled_before_renting():  # the last moment: nothing rented, so the record is closed
            run["state"] = "closed"
            self._save_quietly(run)
            return
        self._say(f"Renting {offer['n']}x {offer['gpu']} at ${offer['dph']:.3f}/h…")
        try:
            iid = api.create(offer["id"], payload, label)
        except vast.UnclearCreate as e:
            # an instance may exist after all: the run stays open, so Server > vast.ai runs looks the label up
            self.stop_reason = f"Renting may have failed: {e}. Server > vast.ai runs can look for it again."
            return
        except Exception as e:  # noqa: BLE001
            run["state"] = "closed"
            self._save_quietly(run)
            self.stop_reason = f"Renting failed: {e}"
            return
        run.update(instance_id=iid, state="active")
        self._say(f"Instance {iid} rented ({label}); waiting for it to start")
        self._session(api, run, job=job, deadline=deadline, setup=setup)

    def _cancelled_before_renting(self):
        if not (self._abandon or self._action):
            return False
        self.stop_reason = "Caption on vast.ai was cancelled before renting, so nothing was rented."
        return True

    def run_recover(self, run, key, action):
        self.run = run
        self._hashes = {v["path"]: v["hash"] for v in run.get("ids", {}).values()}
        self._load_applied(run)
        api = self._api = self.api_factory(key)
        iid = run.get("instance_id")
        if iid is None:  # the app went away during the create call, or its answer was unclear
            found, listed = None, False
            for n in range(FIND_TRIES):
                if self._abandon or self._action:  # the run stays unresolved, as when nothing is found
                    self.stop_reason = (f"The look-up of instance {run['label']} was cancelled. The run stays listed "
                                        "under Server > vast.ai runs: look again later or check the vast.ai console.")
                    return
                found = api.find_by_label(run["label"])
                listed = listed or found is not None
                if found:
                    break
                if n + 1 < FIND_TRIES:
                    self.sleep(10)
            if not found:  # never closed from here: a late rental could still appear (Forget is the user's call)
                if not listed:
                    self.stop_reason = ("vast.ai's list of instances could not be read (no internet, or a wrong key?), "
                                        f"so it is not known whether instance {run['label']} exists. It may still be "
                                        "billing. The run stays listed under Server > vast.ai runs: look again.")
                    return
                self.stop_reason = (f"No instance labelled {run['label']} was found on vast.ai. The run stays listed "
                                    "under Server > vast.ai runs: check the vast.ai console for that label, then look "
                                    "again or forget the run.")
                return
            iid = run["instance_id"] = found[0]
            run["state"] = "active"
            self._save(run)
        if action == "destroy":
            self._say(f"Destroying instance {iid}")
            self._destroy_tried = True
            if api.destroy(iid):
                run["state"] = "closed"
                self._save(run)
                self.log.emit(f"vast.ai: instance {iid} destroyed")
            else:
                self.stop_reason = f"Destroying instance {iid} could not be confirmed. Destroy it on vast.ai now."
            return
        self._trim_local(run)
        if not self._replay(run):  # captions pulled before the app closed, not yet written
            self.stop_reason = (f"The captions already downloaded for this run can't be read right now (see the "
                                f"log), so instance {iid} was left as it is. The run stays listed under Server > "
                                "vast.ai runs: try again in a moment.")
            return
        if not run.get("started"):  # the app went away before the runner could start: nothing to download
            self._say(f"Instance {iid} never got the images; destroying it")
            return self._end(api, run, "destroy")
        info = api.instance(iid)
        if info is None:
            # close only once the window has written every replayed caption: a closed run is never replayed again
            if not self._wait_acks():
                why = ("could not be written" if self._unwritten else "were not all written yet")
                self.stop_reason = (f"Instance {iid} no longer exists on vast.ai (nothing is billing), but captions "
                                    f"downloaded before {why} (see the log). The run stays listed under Server > "
                                    "vast.ai runs so they are offered again; Destroy there closes it.")
                return
            run["state"] = "closed"
            self._save(run)
            self.stop_reason = (f"Instance {iid} no longer exists on vast.ai, so captions that were not downloaded "
                                "before are lost. Nothing is billing.")
            return
        good, bad = self._success_and_failed(run)
        if run.get("manifest") and set(run["manifest"]) <= good | bad:
            # every image has its result here (the instance never retries a failed one): nothing left to download, so
            # don't start (and pay for) the instance
            return self._end(api, run, run["after"])
        deadline = run["deadline"]
        if str(info.get("actual_status") or "") != "running":
            self._say(f"Starting instance {iid} to download its captions")
            if not api.start(iid):
                self.stop_reason = (f"Instance {iid} could not be started; its GPU may be rented by someone else. "
                                    "Try again later, or destroy it (its disk keeps billing while it is stopped).")
                try:  # vast.ai may have queued the start: take it back, or the GPU bills later with nobody using it
                    stopped = api.stop(iid)
                except Exception:  # noqa: BLE001
                    stopped = False
                if not stopped:
                    self.stop_reason += (" Taking the start back could not be confirmed, so vast.ai may still start "
                                         "it later: check it on vast.ai.")
                return
            deadline = int(self.clock() + vast.RECOVERY_HOURS * 3600)  # the watchdog's window after a restart
            run.update(deadline=deadline, state="active")  # for the next recovery, should this one be cut off
            self._save_quietly(run)
        self._session(api, run, job=None, deadline=deadline)

    # ------------------------------------------------------------------ one instance
    def _session(self, api, run, job, deadline, setup=None):
        try:
            folder = vast.run_dir(run["run_id"])
            folder.mkdir(parents=True, exist_ok=True)
            if job is not None:
                self._save(run)  # the instance id
                self._start_reaper(run["instance_id"], job["key"], folder)
            self._trim_local(run)
            remote = self._wait_ready(api, run["instance_id"], folder / "known_hosts", deadline)
            self._touch(remote)
            if job is not None:
                self._arm(remote)
                self._disarm_reaper()  # only then may anything of the user's go onto the instance
                self._start_setup(remote, setup, folder)
                self._upload(remote, run, job)
            self._poll(api, run, remote, deadline)
        except Cancelled:
            if not self._abandon:
                self._user_action(api, run)
        except Exception as e:  # noqa: BLE001
            if not self._abandon:
                self._fail_safe(api, run, e)

    def _fail_safe(self, api, run, err):
        """Something unexpected after the create call: stop the GPU billing, keep the run open (or destroy the
        instance when the runner can't have started on it). Never raises."""
        iid = run.get("instance_id")
        started = run.get("started")
        self.stop_reason = f"Caption on vast.ai stopped: {err}"
        try:
            ok = api.stop(iid) if started else api.destroy(iid)
        except Exception:  # noqa: BLE001
            ok = False
        if ok and not started:
            run["state"] = "closed"
            self._mark_reaper("done")
            self.stop_reason += f" Instance {iid} was destroyed (nothing had started on it)."
        elif ok:
            run["state"] = "stopped"
            self.stop_reason += (f" Instance {iid} was stopped; its disk (with any captions) keeps billing. Use "
                                 "Server > vast.ai runs to download them or destroy it.")
        else:
            run["state"] = "active"
            self.stop_reason += (f" Ending instance {iid} could not be confirmed: check it on vast.ai now. It stops "
                                 "itself 30 minutes after the last contact.")
        self._save_quietly(run)

    def _save_quietly(self, run):
        try:
            self._save(run)
        except OSError as e:
            self.log.emit(f"vast.ai: could not save the run state ({e})")

    def _start_reaper(self, iid, key, folder):
        """Start the detached reaper and wait for it to say it is watching. If it doesn't, the run stops here
        (fail closed: the instance is destroyed, nothing of the user's is on it)."""
        self._marker = folder / "reaper.marker"
        if not vast_reaper.write(self._marker, "active"):
            raise RuntimeError("the reaper's marker file could not be written")
        deadline = time.time() + READY_TIMEOUT_S + ARM_TIMEOUT_S + 600
        try:
            self._reaper = self.reaper_starter(iid, key, self._marker, deadline, folder / "reaper.log")
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"the local reaper did not start ({e})") from None
        if not self._marker_becomes(("watching",), REAPER_START_S):
            raise RuntimeError("the local reaper did not start watching")

    def _reaper_gone(self):
        try:
            return self._reaper is not None and self._reaper.poll() is not None
        except Exception:  # noqa: BLE001
            return True

    def _marker_becomes(self, states, seconds):
        """Wait (real time, short) for the marker to show one of `states`; False when the reaper is gone or the
        time runs out first."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            st = vast_reaper.state(self._marker)
            if st in states:
                return True
            if st in ("destroying", "destroyed") or self._reaper_gone():
                return vast_reaper.state(self._marker) in states
            time.sleep(HANDSHAKE_STEP_S)
        return False

    def _disarm_reaper(self):
        """Arming is a handshake: "armed" is written atomically, and only when the reaper answers "disarmed" (so it
        will never destroy) does the run go on. If it is destroying already, or doesn't answer, the run stops here
        (the instance is then destroyed: nothing of the user's is on it yet)."""
        if not vast_reaper.write(self._marker, "armed"):
            raise RuntimeError("the reaper could not be told to stand down (marker not written)")
        if not self._marker_becomes(("disarmed",), REAPER_DISARM_S):
            raise RuntimeError("the local reaper did not stand down ("
                               + (vast_reaper.state(self._marker) or "no answer") + ")")
        self._reaper = None

    def _mark_reaper(self, text):
        if self._marker is not None:
            vast_reaper.write(self._marker, text)

    def _touch(self, remote):
        remote.ssh(f"mkdir -p {vast.REMOTE}&&touch {vast.REMOTE}/hb", 60, cancel=self._cancel_asked)

    def _cancel_asked(self):
        """For ssh/scp: a running command is killed when the user ends the run or the app closes."""
        return bool(self._abandon or self._action)

    def _wait_ready(self, api, iid, known_hosts, deadline):
        end = self.clock() + READY_TIMEOUT_S  # (the hour cap is the instance's to enforce; this is the start)
        errors = 0
        down_since = None
        while True:
            self._check_stop()
            if self.clock() > end:
                raise RuntimeError("the instance did not start within 25 minutes")
            try:
                info = api.instance(iid)
                errors = 0
            except vast.VastError:
                errors += 1
                if errors >= 5:
                    raise
                self.sleep(10)
                continue
            if info is None:
                raise RuntimeError("the instance disappeared from vast.ai")
            state = str(info.get("actual_status") or "")
            if state in ("exited", "offline"):  # also seen for a while right after a start: give it 3 minutes
                down_since = down_since or self.clock()
                if self.clock() - down_since > 180:
                    raise RuntimeError(f"vast.ai reports the instance as {state}: {info.get('status_msg') or ''}")
            else:
                down_since = None
            host, port = info.get("ssh_host"), info.get("ssh_port")
            if state == "running" and host and port:
                remote = self.remote_factory(host, port, known_hosts)  # checks host and port
                last = ""
                for _ in range(SSH_TRIES):
                    self._check_stop()
                    rc, _, err = remote.ssh("true", timeout=40, cancel=self._cancel_asked)
                    self._check_stop()
                    if rc == 0:
                        self._say("Connected over ssh")
                        return remote
                    if rc == 127:  # ssh itself could not be started: it won't be there in 10 seconds either
                        raise RuntimeError("ssh could not be started on this PC: "
                                           + (err or b"").decode("utf-8", "replace").strip()[:300])
                    msg = (err or b"").decode("utf-8", "replace").strip().splitlines()
                    msg = msg[-1][:300] if msg else f"exit code {rc}"
                    if msg != last:  # say each new ssh error once, so a wrong key or address shows in the log
                        self.log.emit(f"vast.ai: ssh {host}:{port} not ready yet: {msg}")
                        last = msg
                    if self.clock() > end:  # the start deadline holds for the ssh tries too
                        break
                    self.sleep(10)
                raise RuntimeError(f"ssh to the instance never worked ({last}). Is your ssh key on your vast.ai "
                                   "account?")
            self.status.emit(f"Waiting for the instance to start ({state or 'pending'})…")
            self.sleep(10)

    def _check_stop(self):
        if self._abandon or self._action:
            raise Cancelled()

    def _arm(self, remote):
        """Wait until the instance's watchdog runs (its kill-switch check passed). A failed status ends here."""
        end = self.clock() + ARM_TIMEOUT_S
        while True:
            self._check_stop()
            rc, out, _ = remote.ssh(vast.poll_command(), 60, cancel=self._cancel_asked)
            self._check_stop()
            fields, _ = vast.parse_poll(out) if rc == 0 else (None, b"")
            if fields is not None:
                if fields["status"] == "failed":
                    raise RuntimeError("the instance could not start: " + (fields["message"] or "unknown reason"))
                if fields["watchdog"]:
                    self._say("The instance's watchdog runs")
                    return
            if self.clock() > end:
                raise RuntimeError("the instance's watchdog did not start")
            self.status.emit("Waiting for the instance's watchdog…")
            self.sleep(10)

    def _start_setup(self, remote, setup, folder):
        path = folder / "setup.sh"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(setup)
        rc = remote.put(path, f"{vast.REMOTE}/setup.sh", 300, cancel=self._cancel_asked)[0]
        self._check_stop()  # a cancelled copy is the user's choice, not an error
        if rc != 0:
            raise RuntimeError("copying setup.sh to the instance failed")
        rc, _, err = remote.ssh(f"cd {vast.REMOTE}&&touch hb&&(setsid nohup bash setup.sh>setup.out 2>&1 "
                                "</dev/null &)", 60, cancel=self._cancel_asked)
        self._check_stop()
        if rc != 0:
            raise RuntimeError("starting setup on the instance failed: " + err.decode("utf-8", "replace")[-200:])
        self._say("Setup started on the instance (llama.cpp and the model download)")

    def _encoded(self, items, max_side):
        """(n, id, item, future of the base64 JPEG) for each image, in order. A few are encoded ahead on other threads
        (the decoding and scaling run outside Python's lock); at most 2 per thread wait in memory."""
        pool = ThreadPoolExecutor(max_workers=ENCODE_WORKERS)
        todo, ahead = iter(enumerate(items, 1)), deque()
        try:
            while True:
                while len(ahead) < 2 * ENCODE_WORKERS:
                    n, (ident, item) = next(todo, (0, (None, None)))
                    if item is None:
                        break
                    if not self.is_dropped(item["path"]):
                        ahead.append((n, ident, item, pool.submit(backend.encode_image, item["path"], max_side)))
                if not ahead:
                    return
                yield ahead.popleft()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _upload(self, remote, run, job):
        s = job["s"]
        max_side = int(s["max_image_side"])
        manifest_ids = []
        last_touch = self.clock()
        # cleanup errors (a file a virus scanner still holds) must not fail an upload that worked
        with tempfile.TemporaryDirectory(prefix="rulz-vast-", ignore_cleanup_errors=True) as tmp:
            img_dir = os.path.join(tmp, "images")
            os.mkdir(img_dir)
            items = list(run["ids"].items())
            with closing(self._encoded(items, max_side)) as encoded:
                for n, ident, item, future in encoded:
                    self._check_stop()
                    if self.is_dropped(item["path"]):
                        continue
                    try:
                        data = base64.b64decode(future.result())
                    except Exception as e:  # noqa: BLE001
                        self._emit(run["run_id"], ident, item["path"], "failed", str(e))
                        continue
                    with open(os.path.join(img_dir, ident + ".jpg"), "wb") as f:
                        f.write(data)
                    manifest_ids.append(ident)
                    if self.clock() - last_touch >= TOUCH_S:  # contact for the watchdog during a long encode
                        self._touch(remote)
                        last_touch = self.clock()
                    if n % 25 == 0 or n == len(items):
                        self.status.emit(f"Preparing images {n}/{len(items)}…")
            if not manifest_ids:
                raise RuntimeError("no image could be prepared")
            manifest = {"ids": manifest_ids, "system": job["system"], "user": job["user"], "slots": int(job["slots"]),
                        "settings": {k: s[k] for k in ("temperature", "max_tokens", "disable_thinking",
                                                       "thinking_budget")}}
            table, seen = s.get("folder_settings"), {}
            if (s.get("revise_from") or placeholders.has_placeholder(job["system"])
                    or placeholders.has_placeholder(job["user"])
                    or any(folder_settings.for_image(run["ids"][i]["path"], table, seen) for i in manifest_ids)):
                # each image's own text, by id (the folder's prompts and trigger word included, exactly as
                # the local engine builds them): the runner falls back to the global system and user
                manifest["prompts"] = {i: list(backend.fill_for_image(run["ids"][i]["path"], job["system"],
                                                                      job["user"], s)[:2])
                                       for i in manifest_ids}
            with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            with open(os.path.join(tmp, "runner.py"), "w", encoding="utf-8", newline="\n") as f:
                f.write(vast.runner_source())
            self._touch(remote)
            tar = os.path.join(tmp, "upload.tar")
            with tarfile.open(tar, "w") as t:
                for name in ("manifest.json", "runner.py", "images"):
                    t.add(os.path.join(tmp, name), arcname=name)
            self._touch(remote)
            run["manifest"] = manifest_ids
            self._save(run)
            size_mb = os.path.getsize(tar) / 1e6
            for _ in range(3):
                self._check_stop()
                self._say(f"Uploading {len(manifest_ids)} images ({size_mb:,.0f} MB)…")
                ok = remote.ssh(f"mkdir -p {vast.REMOTE}", cancel=self._cancel_asked)[0] == 0 and \
                    remote.put(tar, f"{vast.REMOTE}/upload.tar", cancel=self._cancel_asked)[0] == 0
                self._check_stop()  # Stop / Cancel / app close end a running scp at once
                if ok:
                    break
            else:
                raise RuntimeError("uploading the images failed three times")
        self._check_stop()
        # the boundary: from here the runner may caption, so the run must never be destroyed unchecked
        run["started"] = True
        self._save(run)
        for left in (2, 1, 0):  # a dropped connection must not cost the whole upload
            rc, _, err = remote.ssh(UNPACK, 300, cancel=self._cancel_asked)
            if rc == 0:
                break
            self._check_stop()  # cancelled: the user's choice, not an error (a finished unpack is still saved)
            if left:
                self.sleep(5)
                self._check_stop()
        else:
            raise RuntimeError("unpacking the images on the instance failed: "
                               + err.decode("utf-8", "replace")[-200:])
        run["uploaded"] = True
        self._save(run)
        self.progress.emit(0, len(manifest_ids))
        self._say("Images uploaded; captioning starts when the model has loaded")

    # ------------------------------------------------------------------ results
    def _results_path(self, run):
        return vast.run_dir(run["run_id"]) / "results.jsonl"

    def _local(self, run):
        try:
            with open(self._results_path(run), "rb") as f:
                return f.read()
        except OSError:
            return b""

    def _read_local(self, run):
        """The journal's bytes; b"" when there is none yet; None when it can't be read now (a virus scanner or a
        backup tool holds it). Where "empty" would mean "start again from byte 0" or "nothing was captioned"."""
        try:
            with open(self._results_path(run), "rb") as f:
                return f.read()
        except FileNotFoundError:
            return b""
        except OSError as e:
            self.log.emit(f"vast.ai: the downloaded captions (results.jsonl) can't be read right now ({e})")
            return None

    def _trim_local(self, run):
        """Cut a half-written last line (a crash while appending), so the next pull starts at a line."""
        path = self._results_path(run)
        data = self._local(run)
        end = data.rfind(b"\n") + 1
        if end < len(data):
            with open(path, "r+b") as f:
                f.truncate(end)

    def _load_applied(self, run):
        try:
            with open(vast.run_dir(run["run_id"]) / "applied.txt", encoding="ascii", errors="replace") as f:
                done = {line.strip() for line in f if line.strip()}
        except OSError:
            done = set()
        with self._lock:
            self._acked |= done

    def _replay(self, run):
        """Hand on the journalled lines not yet written. False when the journal can't be read now."""
        data = self._read_local(run)
        if data is None:
            return False
        self._emit_lines(run, vast.complete_lines(data))
        return True

    def _append(self, run, data):
        """Keep the pulled lines on this PC (fsynced) before anything is done with them."""
        path = self._results_path(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

    def _emit(self, run_id, ident, path, kind, text, cut=False):
        with self._lock:
            self._emitted.add(ident)
        self.item.emit({"run": run_id, "id": ident, "path": path, "kind": kind, "text": text, "cut": cut})

    def _emit_lines(self, run, data):
        s = run["settings"]
        for rec in vast.records(data):
            ident = str(rec["id"])
            entry = run["ids"].get(ident)
            if entry is None:
                continue
            with self._lock:
                if ident in self._acked or ident in self._emitted:
                    continue
                if entry["path"] in self._dropped:
                    self._acked.add(ident)  # off the list: nothing to write, nothing to wait for
                    continue
            kind, text, cut = self.result(rec, s, entry["path"])
            self._emit(run["run_id"], ident, entry["path"], kind, text, cut)

    @staticmethod
    def result(rec, s, path=None):
        """(kind, text, cut): one result line read as the local engine reads a reply. With the image's `path`,
        the placeholders in the run's prefix and suffix are filled for that image (a record from before the
        Trigger word setting has no "trigger": that is empty)."""
        if path is not None:
            s = backend.fill_for_image(path, "", "", s, folder_prompts=False)[2]
        err = rec.get("error")
        if err:
            return "failed", backend.OUT_OF_TOKENS if err == "OUT_OF_TOKENS" else str(err), False
        try:
            content = rec.get("content") or ""
            if not isinstance(content, str):  # one odd line must not stop the ones after it, now and in a recovery
                raise RuntimeError("the instance sent a result that is not text")
            text = backend.clean_caption(content, s)
        except RuntimeError as e:
            return "failed", str(e), False
        return "caption", text, rec.get("finish_reason") == "length"

    def _success_and_failed(self, run):
        s = run["settings"]
        good, bad = set(), set()
        for rec in vast.records(self._local(run)):
            ident = str(rec["id"])
            entry = run["ids"].get(ident)
            path = entry["path"] if entry else None
            (good if self.result(rec, s, path)[0] == "caption" else bad).add(ident)
        return good, bad - good

    def count_ok(self, run):
        """Every uploaded image has a good caption (not an error) in the journal on this PC."""
        wanted = set(run.get("manifest") or [])
        return bool(wanted) and wanted <= self._success_and_failed(run)[0]

    def _wait_acks(self):
        """Wait (bounded) until the window has answered every result handed to it. True only when each one was
        handled for good (none unwritten). Ends early on a cancel or when the app closes."""
        end = time.monotonic() + self.ACK_TIMEOUT_S
        with self._acks:
            while not self._emitted <= (self._acked | self._unwritten):
                left = end - time.monotonic()
                if left <= 0 or self._abandon or self._action:
                    return False
                self._acks.wait(min(left, 1.0))
            return not self._unwritten

    def _pull(self, remote, run):
        """One poll: heartbeat, status and new result lines. Returns the status fields, None (no contact), or
        "cancel" when the user ended the run or the app is closing meanwhile (nothing is handed on then)."""
        local = self._read_local(run)
        if local is None:  # not "nothing yet": offset 0 would fetch and append the whole file again
            return None
        offset = len(local)
        rc, out, _ = remote.ssh(vast.poll_command(offset), timeout=180, cancel=self._cancel_asked)
        if self._abandon or self._action:
            return "cancel"
        fields, chunk = vast.parse_poll(out) if rc == 0 else (None, b"")
        if fields is None:
            return None
        data = vast.complete_lines(chunk)
        if data and offset + len(data) > max(1, len(run.get("manifest") or ())) * self.MAX_RESULT_BYTES:
            # the instance is someone else's machine: a results file far bigger than any set of captions is
            # not kept on this PC (the run ends with a stop and stays open)
            raise RuntimeError("the instance sent far more results than there are images")
        if data:
            self._append(run, data)
            self._emit_lines(run, data)
        # more to pull now; a cut-off last line with nothing whole before it is not "more" (it would spin)
        fields["more"] = bool(data) and offset + len(data) < fields["size"]
        return fields

    def _poll(self, api, run, remote, deadline):
        manifest = set(run.get("manifest") or [])
        lost_since = None
        last_check = 0
        last_line = ""
        while True:
            if self._abandon:
                self.log.emit("vast.ai: the app closed during the run; the instance finishes captioning and then "
                              "stops itself after 30 minutes without contact")
                return
            if self._action:
                return self._user_action(api, run)
            if self.clock() >= deadline - CAP_MARGIN_S:
                self._pull_rest(remote, run)
                if self._abandon or self._action:
                    continue
                return self._end(api, run, run["after"], reason="The hour cap was reached.")
            fields = self._pull(remote, run)
            if fields == "cancel":
                continue
            now = self.clock()
            if fields is None:
                lost_since = lost_since or now
                mins = int((now - lost_since) / 60)
                self.status.emit(f"No contact with the instance for {mins} min; trying again…")
                if now - lost_since >= NO_CONTACT_CHECK_S and now - last_check >= NO_CONTACT_CHECK_S:
                    last_check = now
                    try:
                        info = api.instance(run["instance_id"])
                    except vast.VastError:
                        info = {}
                    if info is None or str(info.get("actual_status") or "running") not in ("running", "loading"):
                        self.stop_reason = (f"Instance {run['instance_id']} is no longer running (it may have "
                                            "stopped itself). Use Server > vast.ai runs to download what is left.")
                        return
                self.sleep(POLL_S)
                continue
            lost_since = None
            good, bad = self._success_and_failed(run)
            done = len((good | bad) & manifest)
            if manifest:
                self.progress.emit(done, len(manifest))
            line = self._describe(fields, done, len(manifest))
            self.status.emit(line)
            if line != last_line:
                self.log.emit("vast.ai: " + line)
                last_line = line
            if fields["status"] in ("done", "failed") and not fields["more"]:
                note = "" if fields["status"] == "done" else f"The run on vast.ai failed: {fields['message']}"
                # a run that failed before any result (no kill switch, a failed download, the model did not fit)
                # has nothing on its disk worth keeping
                empty = fields["status"] == "failed" and fields["size"] == 0 and self._read_local(run) == b""
                return self._end(api, run, run["after"], reason=note, empty=empty)
            if not fields["more"]:
                self.sleep(POLL_S)

    @staticmethod
    def _describe(fields, done, total):
        st, msg = fields["status"] or "starting", fields["message"]
        if st == "running":
            return f"Captioning on vast.ai {done}/{total}"
        return f"vast.ai: {st}" + (f" ({msg})" if msg else "")

    def _pull_rest(self, remote, run):
        """Pull until nothing new is left (the hour cap). Stops at once on a cancel or when the app closes."""
        for _ in range(20):
            fields = self._pull(remote, run)
            if fields is None or fields == "cancel" or not fields["more"]:
                return

    # ------------------------------------------------------------------ the end of a run
    def _user_action(self, api, run):
        self._end(api, run, self._action or run["after"], forced=True)

    def _end(self, api, run, action, reason="", forced=False, empty=False):
        """Destroy or stop. An automatic destroy needs every image's good caption on this PC and handled by the
        window (or nothing started, or a failed run with no result at all); a destroy the user picked on Cancel is
        done as asked."""
        handled = self._wait_acks()
        if self._abandon and not forced:
            return
        if self._action and not forced:  # the user ended the run while it was finishing
            action, forced = self._action, True
        iid = run["instance_id"]
        ok = self.count_ok(run)
        if action == "destroy" and ((ok and handled) or forced or empty or not run.get("started")):
            self._say(f"Destroying instance {iid}")
            self._destroy_tried = True
            if api.destroy(iid):
                run["state"] = "closed"
                self._save_quietly(run)
                self._mark_reaper("done")
                self.log.emit(f"vast.ai: instance {iid} destroyed")
                if reason:
                    self.stop_reason = self.stop_reason or reason
            else:
                self.stop_reason = (f"{reason} Destroying instance {iid} could not be confirmed. Destroy it on "
                                    "vast.ai now, or it keeps billing.").strip()
            return
        stopped = api.stop(iid)
        with self._lock:  # stopping takes a while: a Destroy picked meanwhile still counts, a later one is refused
            late = self._action == "destroy"
            self._ended = not late
        if late:
            return self._end(api, run, "destroy", reason=reason, forced=True)
        good, bad = self._success_and_failed(run)
        manifest = set(run.get("manifest") or [])
        failed = sorted(bad & manifest)
        missing = sorted(manifest - good - bad)
        for ident in failed[:50]:
            self.log.emit(f"vast.ai: no caption for {run['ids'][ident]['path']}")
        why = []
        if failed:
            why.append(f"{len(failed)} image{'' if len(failed) == 1 else 's'} got no caption (see the log)")
        if missing:
            why.append(f"{len(missing)} image{' has' if len(missing) == 1 else 's have'} no result on this PC yet")
        if self._unwritten:
            why.append(f"{len(self._unwritten)} caption{'' if len(self._unwritten) == 1 else 's'} could not be written on this PC (see the log)")
        elif not handled:
            why.append("not every caption was written yet")
        detail = ("; ".join(why) + ". ") if why else ""
        if ok and handled and action == "stop":
            msg = (f"Instance {iid} was stopped as you chose. It keeps billing for its disk until you destroy it on "
                   "vast.ai, and may not start again if its GPU gets rented.")
            run["state"] = "kept"
        elif action == "destroy":
            rest = "download the rest or destroy it" if missing or self._unwritten or not handled else "destroy it"
            msg = (f"{detail}So instance {iid} was stopped instead of destroyed. A stopped instance keeps billing "
                   f"for its disk. Use Server > vast.ai runs to {rest}.")
            run["state"] = "stopped"
        else:
            msg = (f"{detail}Instance {iid} was stopped. Use Server > vast.ai runs to download the rest or destroy "
                   "it (its disk keeps billing).")
            run["state"] = "stopped"
        if not stopped:
            msg = (f"{detail}Stopping instance {iid} could not be confirmed; check it on vast.ai now. "
                   "It stops itself 30 minutes after the last contact.")
            run["state"] = "active"
        else:
            self._mark_reaper("done")
        self._save_quietly(run)
        self.log.emit("vast.ai: " + msg)
        if run["state"] != "kept" or reason:
            self.stop_reason = (reason + " " + msg).strip()
