"""GET /api/v1/runs (the Runs list) and the queue object (docs/new-ui-contract.md, "Phase 2: Runs"). Everything here
reads files: call it off the event loop. Costly readings (the records' adapter text, which folder holds which run, a
failed run's error line) are kept for a few seconds, so the `runs` topic can ask every 2 s."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from . import jobs
from .common import num as _num
from .runs import Resolver, fleet_settled, state_of, status_run_id
from .runview import file_stamp, history_state
from .state import Hooks

HOLD_SECONDS = 5.0  # which folders hold which records: looked at again after this long
STATE_SECONDS = 30.0  # a vast.ai run's downloaded training state (Continue): checked again after this long at most
VAST_ID = "vast-"  # (history.VAST_PREFIX: a downloaded vast.ai run's record id)
LOCAL_ROWS_KEEP = 5000  # rows of job folders without a record kept at once (a few hundred bytes each)
FLEET_ROWS_MAX = 500  # Fleet runs listed at most (the newest)
STOP_GRACE_NOTE = "minutes after the last run ends with nothing left in the queue, the instance stops itself"


def _int(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):  # (OverflowError: Infinity)
        return None


def _slash(p) -> str:
    return str(p).replace("\\", "/")


def _last(pts):
    try:
        return _num(pts[-1][1]) if pts else None
    except (IndexError, TypeError):
        return None


def config_keys():
    from rulztrainer import history as H

    return H.CONFIG_KEYS


def model_label(arch: str) -> str:
    if not arch:
        return ""
    try:
        from rulztrainer import capabilities

        return capabilities.display_name(arch)
    except Exception:  # noqa: BLE001
        return arch


class RunLister:
    """Builds the list and the queue object. One per mounted UI: it keeps the short-lived caches."""

    def __init__(self, res: Resolver, hooks: Hooks, relay=None, salad=None):
        self.res, self.hooks = res, hooks
        self.salad = salad  # saladruns.SaladRelay: the same for SaladCloud's runs (None: it is off)
        self.relay = relay  # remoterun.Relay: the live Fleet rows (None: no Fleet here, or an instance)
        self._fleet_texts: dict = {}  # (fleet key, modified) -> (model, adapter)
        self._lock = threading.Lock()
        self._adapters: tuple = (None, {})  # (key, id -> adapter text)
        self._held: tuple = (0.0, None, {})  # (when, key, {id: folder} of the records whose folder holds them)
        # fleet key -> (when looked at, its downloaded training state is complete, its record file's stamp, when the
        # state was checked, the newest state folder, that folder's stamp): _can_continue
        self._pulled: dict = {}
        # (record id, folder) -> (when looked at, may be continued, the run can continue at all, when the state was read,
        # the record's `updated`, job folder stamp, newest state folder, its stamp): _can_continue_local
        self._local: dict = {}
        self._errors: dict = {}  # (id, updated) -> (the error line, when to look again or None)
        self._cfg: dict = {}  # (file, mtime) -> config.yaml's keys
        self._local_rows: OrderedDict = OrderedDict()  # job folder -> (its files' stamps, its row): local_row
        self._whole: dict = {}  # (file, mtime) -> config.yaml has settings: _has_config
        self._queue_rows: dict = {}  # entry id -> (model, adapter)

    # -- pieces

    def adapter_text(self, cfg: dict) -> str:
        if self.hooks.history_rows is None or not cfg:
            return ""
        try:
            keep = {k: cfg[k] for k in config_keys() if k in cfg}
            return self.hooks.history_rows([{"id": "x", "config": keep, "probes": {}}])[0].get("adapter", "")
        except Exception:  # noqa: BLE001
            return ""

    def _adapter_map(self, records: list[dict]) -> dict[str, str]:
        key = tuple((r.get("id"), r.get("updated")) for r in records)
        with self._lock:
            if self._adapters[0] == key:
                return self._adapters[1]
        out: dict[str, str] = {}
        if self.hooks.history_rows is not None and records:
            try:
                out = {row["id"]: row.get("adapter", "") for row in self.hooks.history_rows(records)}
            except Exception:  # noqa: BLE001  (an odd record: no adapter texts is better than no list)
                out = {}
        with self._lock:
            self._adapters = (key, out)
        return out

    def _held_ids(self, records: list[dict]) -> dict:
        """{id: job folder} of the records whose job folder still holds their run (webui.history_job_dir)."""
        key = tuple((r.get("id"), r.get("updated")) for r in records)
        now = time.monotonic()
        with self._lock:
            when, k, ids = self._held
        if k == key and now - when < HOLD_SECONDS:
            return ids
        ids = {}
        if self.res.history_job_dir is not None:
            for r in records:
                try:
                    found = self.res.history_job_dir(r, records)
                except Exception:  # noqa: BLE001
                    continue
                if found:
                    ids[r.get("id")] = Path(found)
        with self._lock:
            self._held = (now, key, ids)
        return ids

    def _label(self, rec: dict) -> str:
        if self.hooks.history_label is not None:
            try:
                return self.hooks.history_label(rec)
            except Exception:  # noqa: BLE001
                pass
        try:
            started = datetime.fromtimestamp(_num(rec.get("started")) or 0)
        except (OSError, OverflowError, ValueError):  # no date: a record made from an odd answer of an instance
            started = datetime.fromtimestamp(0)
        return rec.get("label") or f"{rec.get('job') or 'run'} {started:%b %d %H:%M}"

    @staticmethod
    def _where(rec: dict, costs: dict) -> dict:
        src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        if src.get("kind") != "vast":
            return {"place": "this PC", "detail": ""}
        parts = [str(src["gpu"])] if src.get("gpu") else []
        if costs.get(src.get("key")):
            parts.append(str(costs[src["key"]]))
        from rulztrainer.history import cloud_of

        return {"place": cloud_of(src), "detail": " · ".join(parts)}

    def _failed_line(self, rec: dict) -> str | None:
        key = (rec.get("id"), rec.get("updated"))
        with self._lock:
            line, again = self._errors.get(key, (None, 0.0))
        if again is None or time.monotonic() < again:
            return line
        line, again = None, None
        if self.res.history_job_dir is not None:
            d = st = None
            try:
                d = self.res.history_job_dir(rec, self.res.history_index().records)
                st = jobs.read_status(d) if d else None
                line = str((st or {}).get("error") or "") or None
            except Exception:  # noqa: BLE001
                line = None
            if d and st is None:  # (locked or half written for a moment: the next list reads it again)
                return None
            if st is None:  # (its folder is gone, or only away with its drive)
                again = time.monotonic() + STATE_SECONDS
        with self._lock:
            if len(self._errors) > 500:
                self._errors.clear()
            self._errors[key] = (line, again)
        return line

    def _config_yaml(self, folder: Path) -> dict:
        p = Path(folder) / "config.yaml"
        try:
            st = p.stat()
        except OSError:
            return {}
        key = (str(p), st.st_mtime_ns)
        with self._lock:
            if key in self._cfg:
                return self._cfg[key]
        try:
            from rulztrainer.config import quick_yaml

            data = quick_yaml(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            data = None
        data = data if isinstance(data, dict) else {}
        with self._lock:
            if len(self._cfg) > 200:
                self._cfg.clear()
            self._cfg[key] = data
        return data

    def _has_config(self, folder: Path) -> bool:
        """bool(_config_yaml(folder)), kept for far more folders than whole settings are."""
        p = Path(folder) / "config.yaml"
        try:
            key = (str(p), p.stat().st_mtime_ns)
        except OSError:
            return False
        with self._lock:
            if key in self._whole:
                return self._whole[key]
        found = bool(self._config_yaml(folder))
        with self._lock:
            if len(self._whole) > 5000:
                self._whole.clear()
            self._whole[key] = found
        return found

    # -- what can be done from a run (stage 3c: Run again, Continue, Queue again)

    def on_instance(self) -> bool:
        try:
            return (self.hooks.instance() if self.hooks.instance else None) is not None
        except Exception:  # noqa: BLE001
            return False

    def fleet_record(self, key: str) -> dict | None:
        """The fleet's record of a vast.ai run (None on an instance, without a fleet, or when it cannot be read)."""
        if not key or self.hooks.fleet is None or self.on_instance():
            return None
        try:
            rec = self.hooks.fleet().load_run(key)
        except Exception:  # noqa: BLE001  (no fleet module, an unreadable record)
            return None
        return rec if isinstance(rec, dict) else None

    def state_complete(self, fleet_rec: dict | None) -> bool:
        """Is this fleet record's newest downloaded training state complete (webui._pulled_state_complete)?"""
        if not isinstance(fleet_rec, dict) or self.hooks.pulled_state_complete is None or self.on_instance():
            return False
        try:
            return bool(self.hooks.pulled_state_complete(fleet_rec))
        except Exception:  # noqa: BLE001
            return False

    def _record_stamp(self, key: str):
        """(size, change time) of the fleet's record file of `key` (rulz_fleet.Fleet.run_path), None when unknown: a
        stat, never an open (opening 50 records every few seconds is what the list must not do)."""
        try:
            path = self.hooks.fleet().run_path(key)
            st = os.stat(path)
        except Exception:  # noqa: BLE001  (no run_path, no file)
            return None
        return (st.st_size, st.st_mtime_ns)

    @staticmethod
    def _state_folder(fleet_rec: dict | None) -> str | None:
        """The newest downloaded training state's folder of a fleet record (webui._newest_pulled), None without one."""
        pulled = fleet_rec.get("states_pulled") if isinstance(fleet_rec, dict) else None
        pulled = [p for p in pulled if isinstance(p, dict) and p.get("path")] if isinstance(pulled, list) else []
        return str(pulled[-1]["path"]) if pulled else None

    @staticmethod
    def _folder_stamp(folder: str | None):
        """A state folder's change time (deleting or adding a file in it changes it), None when there is none."""
        if not folder:
            return None
        try:
            return os.stat(folder).st_mtime_ns
        except Exception:  # noqa: BLE001  (gone, unreadable)
            return None

    def _can_continue(self, key: str) -> bool:
        """state_complete of the fleet record `key` for the list (which asks every 2 s): its record file and its newest
        state folder are looked at (a stat each) after HOLD_SECONDS, and the record read and the folder checked again
        when either changed (a download adds to states_pulled; a file deleted from or added to the folder) or after
        STATE_SECONDS (the backstop). Continue itself checks again (webui.continue_here_config)."""
        now = time.monotonic()
        with self._lock:
            kept = self._pulled.get(key)
        if kept is not None and now - kept[0] < HOLD_SECONDS:
            return kept[1]
        stamp = self._record_stamp(key) if not self.on_instance() and self.hooks.fleet is not None else None
        folder = kept[4] if kept is not None else None
        folder_stamp = self._folder_stamp(folder)
        if (kept is not None and stamp is not None and kept[2] == stamp and kept[5] == folder_stamp
                and now - kept[3] < STATE_SECONDS):
            ok, checked = kept[1], kept[3]
        else:
            rec = self.fleet_record(key)
            folder = self._state_folder(rec)
            folder_stamp = self._folder_stamp(folder)  # (before the check: a change during it is seen next time)
            ok, checked = self.state_complete(rec), now
        with self._lock:
            if len(self._pulled) > 1000:
                self._pulled.clear()
            self._pulled[key] = (now, ok, stamp, checked, folder, folder_stamp)
        return ok

    def busy_names(self) -> set:
        """The job names a running or waiting run uses (webui.busy_job_names), {} when unknown."""
        try:
            return set(self.hooks.busy_job_names()) if self.hooks.busy_job_names is not None else set()
        except Exception:  # noqa: BLE001
            return set()

    def _abs(self, folder) -> str:
        """A job folder as the trainer sees it: a relative one is from the app's folder (the job runs there)."""
        root = self.hooks.app_root
        return str(Path(root) / Path(folder)) if root is not None else str(folder)

    def _can_continue_local(self, rec: dict, folder) -> bool:
        """Continue for a run trained on this PC (webui.local_continue): its job folder holds a complete saved training
        state. Kept like _can_continue: after HOLD_SECONDS only the job folder's and the highest-numbered state
        folder's change times are looked at (a state_* folder added, a file added to or removed from the newest one,
        even an incomplete one whose last file has not arrived), and the state read again when either changed, the
        record was written again, or after STATE_SECONDS (the backstop). A run that cannot continue (no whole
        settings, network path, another folder, fine-tune, race) is looked at again only after STATE_SECONDS and
        touches no folder. Continue itself checks again (webui.continue_local_config)."""
        now = time.monotonic()
        key = (str(rec.get("id")), str(folder))
        with self._lock:
            kept = self._local.get(key)
        if kept is not None and now - kept[0] < HOLD_SECONDS:
            return kept[1]
        stamp = rec.get("updated")
        if kept is not None and kept[4] == stamp and now - kept[3] < STATE_SECONDS:
            if not kept[2]:  # (cannot continue: nothing on disk is looked at)
                with self._lock:
                    self._local[key] = (now, False, False, kept[3], stamp, None, kept[6], None)
                return False
            folder_stamp, top_stamp = self._folder_stamp(self._abs(folder)), self._folder_stamp(kept[6])
            if kept[5] == folder_stamp and kept[7] == top_stamp:
                with self._lock:
                    self._local[key] = (now, kept[1], True, kept[3], stamp, folder_stamp, kept[6], top_stamp)
                return kept[1]
        try:
            newest, top, eligible = self.hooks.local_continue(rec, folder)
        except Exception:  # noqa: BLE001
            newest, top, eligible = None, None, False
        top = str(top) if top is not None else None
        folder_stamp = self._folder_stamp(self._abs(folder)) if eligible else None  # (before the check: a change during it
        top_stamp = self._folder_stamp(top) if eligible else None  # is seen next time)
        ok = newest is not None
        with self._lock:
            if len(self._local) > 1000:  # (the oldest half goes: clearing all would defeat the cache for a long list)
                for k, _ in sorted(self._local.items(), key=lambda kv: kv[1][0])[:len(self._local) // 2]:
                    del self._local[k]
            self._local[key] = (now, ok, bool(eligible), now, stamp, folder_stamp, top, top_stamp)
        return ok

    def actions(self, rec: dict | None, folder=None, live: bool = False, busy=None) -> dict:
        """{"again", "continue", "queue_again"} of a Previous Runs record (folder: its job folder while it still holds
        the run, else None): Run again when it has settings (webui.record_config: config_all, the folder's
        config.yaml, else the kept subset), Queue again when they are all recorded (config_all or the folder's
        config.yaml), Continue for a vast.ai run whose downloaded training state on this PC is complete (not on an
        instance), and for a run trained here (or on the instance this is) whose job folder holds a complete saved
        training state (_can_continue_local), unless that run is live (`live`) or its job name is running or waiting
        (busy: those names, webui.busy_job_names when None). No record: nothing (a job folder Previous Runs does not
        list, a queue entry)."""
        if not isinstance(rec, dict):
            return {"again": False, "continue": False, "queue_again": False}
        full = rec.get("config_all")
        whole = (isinstance(full, dict) and bool(full)) or (folder is not None and self._has_config(folder))
        subset = rec.get("config")
        src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        vast = src.get("kind") == "vast"
        key = str(src.get("key") or "") if vast else ""
        if key:
            can = self._can_continue(key)
        elif vast or folder is None or live or self.hooks.local_continue is None:
            can = False
        else:
            names = self.busy_names() if busy is None else busy
            job = str(rec.get("job") or "")
            can = not (job and any(os.path.normcase(job) == os.path.normcase(str(n)) for n in names)) \
                and self._can_continue_local(rec, folder)
        return {"again": whole or (isinstance(subset, dict) and bool(subset)), "continue": can, "queue_again": whole}

    def run_actions(self, run) -> dict:
        """actions() of any run (GET /runs/{id}): a record's (a `local:` run with one too), a fleet run's Continue,
        nothing for a queue entry or a job folder without a record."""
        if run.kind == "fleet":
            return {"again": False, "continue": self.state_complete(run.fleet_record()), "queue_again": False}
        if run.kind in ("history", "local") and run.record is not None:
            return self.actions(run.record, run.disk_folder(), live=run.live())
        return self.actions(None)

    # -- rows

    def record_row(self, rec: dict, live_id: str | None, adapters: dict, costs: dict, held: dict, busy=None) -> dict:
        cfg = rec.get("config") if isinstance(rec.get("config"), dict) else {}
        probes = rec.get("probes") if isinstance(rec.get("probes"), dict) else {}
        comb = probes.get("combined") or []
        state, interrupted = history_state(rec, f"history:{rec.get('id')}" == live_id)
        best = None
        try:
            top = max(comb, key=lambda p: p[1]) if comb else None
            best = {"score": _num(top[1]), "step": int(top[0])} if top else None
        except (TypeError, ValueError, IndexError, OverflowError):
            best = None
        from rulztrainer import history as H

        exp, arm = H.experiment_of(rec)
        return {"id": f"history:{rec['id']}", "kind": "history", "job": str(rec.get("job") or ""),
                "label": str(rec.get("label") or ""), "name": self._label(rec), "state": state,
                "interrupted": interrupted, "step": _int(rec.get("step")), "total": _int(rec.get("total")) or None,
                "where": self._where(rec, costs), "adapter": adapters.get(rec.get("id"), ""),
                "lr": _num(cfg.get("learning_rate")), "model": model_label(str(rec.get("arch") or "")),
                "best": best, "last": {"face": _last(probes.get("face")), "body": _last(probes.get("body")),
                                       "combined": _last(comb)},
                "started": _num(rec.get("started")), "updated": _num(rec.get("updated")),
                "error": self._failed_line(rec) if state == "failed" else None,
                "experiment": {"name": exp, "arm": arm} if exp or arm else None,
                "files": rec.get("id") in held, "race": bool(cfg.get("race")),
                "actions": self.actions(rec, held.get(rec.get("id")), live=f"history:{rec.get('id')}" == live_id,
                                        busy=busy)}

    def local_row(self, folder: Path, live_folder, alive: bool) -> dict | None:
        """The row of a job folder Previous Runs does not list. One that is not running is made again only when its
        status.json or config.yaml changed (every page asks for the list every 2 s, whatever it holds)."""
        if alive and live_folder is not None and self.res.plain_local_id(live_folder) == self.res.plain_local_id(folder):
            return self._local_row(folder, live_folder, alive)
        # (taken before the files are read: a change meanwhile is seen next time)
        stamps = (file_stamp(Path(folder) / "status.json"), file_stamp(Path(folder) / "config.yaml"))
        key = str(folder)
        with self._lock:
            kept = self._local_rows.get(key)
            if kept is not None and kept[0] == stamps:
                self._local_rows.move_to_end(key)
                return dict(kept[1])
        row = self._local_row(folder, live_folder, alive)
        if row is not None and stamps[0] is not None:
            with self._lock:
                self._local_rows[key] = (stamps, dict(row))
                while len(self._local_rows) > LOCAL_ROWS_KEEP:
                    self._local_rows.popitem(last=False)
        return row

    def _local_row(self, folder: Path, live_folder, alive: bool) -> dict | None:
        status = jobs.read_status(folder)
        if not isinstance(status, dict):
            return None
        plain = self.res.plain_local_id(folder)
        is_live = bool(alive and live_folder is not None and self.res.plain_local_id(live_folder) == plain)
        state = state_of(status, is_live)
        interrupted = bool(not is_live and not status.get("done") and not status.get("error"))
        cfg = self._config_yaml(folder)
        started = updated = None
        try:
            updated = (Path(folder) / "status.json").stat().st_mtime
            started = (Path(folder) / "config.yaml").stat().st_mtime if cfg else \
                (Path(folder) / "status.json").stat().st_ctime
        except OSError:
            pass
        job = str(cfg.get("job_name") or Path(folder).name)
        arch = ""
        if cfg:
            try:
                from rulztrainer.config import TrainConfig

                arch = TrainConfig.from_dict(cfg).arch_name()
            except Exception:  # noqa: BLE001
                arch = ""
        started_text = datetime.fromtimestamp(started or 0).strftime("%b %d %H:%M")
        return {"id": plain, "kind": "local", "job": job, "label": "", "name": f"{job} {started_text}",
                "state": "stopped" if state == "idle" else state, "interrupted": interrupted,
                "step": _int(status.get("step")), "total": _int(status.get("total")) or None,
                "where": {"place": "this PC", "detail": ""}, "adapter": self.adapter_text(cfg),
                "lr": _num(cfg.get("learning_rate")), "model": model_label(arch), "best": None,
                "last": {"face": None, "body": None, "combined": None}, "started": started, "updated": updated,
                "error": str(status.get("error") or "") or None,
                "experiment": ({"name": str(cfg.get("experiment") or ""), "arm": str(cfg.get("experiment_arm") or "")}
                               if cfg.get("experiment") or cfg.get("experiment_arm") else None),
                "files": True, "race": bool(cfg.get("race")), "actions": self.actions(None)}

    # -- live Fleet rows (phase 6)

    def fleet_texts(self, key: str, rec: dict, cfg: dict) -> tuple[str, str]:
        """(model, adapter) of a Fleet run's settings, kept until its record changes."""
        k = (key, rec.get("modified"), rec.get("step"), bool(cfg))
        with self._lock:
            if k in self._fleet_texts:
                return self._fleet_texts[k]
        model = ""
        if cfg:
            try:
                from rulztrainer.config import TrainConfig

                model = model_label(TrainConfig.from_dict(cfg).arch_name())
            except Exception:  # noqa: BLE001
                model = ""
        texts = (model, self.adapter_text(cfg))
        with self._lock:
            if len(self._fleet_texts) > 1000:
                self._fleet_texts.clear()
            self._fleet_texts[k] = texts
        return texts

    def fleet_rows(self, index, costs: dict) -> tuple[list[dict], set]:
        """The Fleet's runs as rows, and the ids of the Previous Runs records they stand for. The canonical id rule
        (runs.py): a running Fleet run is its `fleet:` row (an imported record of it is left out of the list); an ended
        one is its record's row when a record was imported from it, else its `fleet:` row."""
        if self.on_instance():
            return [], set()
        rows, replaced = [], set()
        for relay in (self.relay, self.salad):
            if relay is not None:
                more, instead = self._rows_of(relay, index, costs)
                rows += more
                replaced |= instead
        return rows, replaced

    def _rows_of(self, relay, index, costs: dict) -> tuple[list[dict], set]:
        """fleet_rows() of one cloud."""
        from . import remoterun

        rows, replaced = [], set()
        try:
            ov = relay.overview()
        except Exception:  # noqa: BLE001  (a broken Fleet file: the list without its rows)
            return rows, replaced
        removed = self.hidden_vast()
        for rec in ov["records"][:FLEET_ROWS_MAX]:
            key = str(rec.get("key") or "")
            held = index.by_vast_key.get(key)
            # a run the user removed from the list (its downloaded record went with Remove): its Fleet record does not
            # bring it back (since 4.149.0), unless it runs again
            if held is None and rec.get("state") != "running" and VAST_ID + re.sub(r"[^A-Za-z0-9._-]+", "_", key) in removed:
                continue
            if held is not None and fleet_settled(rec, held):
                continue
            try:
                row = remoterun.fleet_row(self, rec, ov["instances"], relay, costs)
            except Exception:  # noqa: BLE001  (an odd record: left out)
                row = None
            if row is None:
                continue
            if held is not None:
                replaced.add(f"history:{held['id']}")
            rows.append(row)
        return rows, replaced

    # -- the list

    def build(self, local: bool = True) -> dict:
        res, hooks = self.res, self.hooks
        index = res.history_index()
        live_folder, alive = jobs.current(hooks.job)
        live_id = res.local_id(live_folder, index) if alive and live_folder is not None else None
        adapters = self._adapter_map(index.records)
        costs: dict = {}
        if hooks.vast_run_costs is not None and (self.relay is not None or any(
                (r.get("source") or {}).get("kind") == "vast" for r in index.records)):
            try:
                costs = hooks.vast_run_costs() or {}
            except Exception:  # noqa: BLE001
                costs = {}
        if self.salad is not None:
            try:
                costs = {**costs, **self.salad.costs()}
            except Exception:  # noqa: BLE001  (never the whole list for that)
                pass
        held = self._held_ids(index.records)
        busy = self.busy_names()  # (once for the list: Continue is not offered for a run that is running or waiting)
        fleet_rows, replaced = self.fleet_rows(index, costs)
        rows = [self.record_row(r, live_id, adapters, costs, held, busy) for r in index.records
                if r.get("id") and f"history:{r.get('id')}" not in replaced]
        rows += fleet_rows
        seen = {r["id"] for r in rows}
        folders: dict[str, Path] = dict(res.scan())
        live_token = res.plain_local_id(live_folder).partition(":")[2] if live_folder is not None else None
        if live_token is not None:
            folders.setdefault(live_token, Path(live_folder))
        hidden = self.hidden_folders()
        for token, folder in folders.items():
            try:
                rec = res.holder(folder, index)
            except Exception:  # noqa: BLE001
                rec = None
            if rec is not None:
                continue  # it is the record's row
            mark = hidden.get(token)
            if mark is not None and not (alive and token == live_token):
                from rulztrainer import history as H

                read, rid = status_run_id(folder)  # (read again only when the file changed)
                if mark == H.folder_mark(folder, {"run_id": rid} if read else jobs.read_status(folder)):
                    continue  # removed from the list by the user (actions.remove); a new run in it shows again
            row = self.local_row(folder, live_folder, alive)
            if row is not None and row["id"] not in seen:
                rows.append(row)
                seen.add(row["id"])
        rows.sort(key=lambda r: r.get("started") or 0, reverse=True)
        queue = self.queue_view(local)
        history = self.history_info()
        return {"rev": self.rev(rows, queue, history), "runs": rows, "queue": queue, "history": history}

    def hidden_vast(self) -> set[str]:
        """history.hidden_vast of this server's records folder: the ids of the vast.ai runs removed from the list."""
        from rulztrainer import history as H

        try:
            return H.hidden_vast(Path(self.res.history_root())) if self.res.history_root else set()
        except OSError:
            return set()

    def hidden_folders(self) -> dict[str, str]:
        """history.hidden_folders of this server's records folder: {`local:` token: the mark it was hidden with}."""
        from rulztrainer import history as H

        try:
            return H.hidden_folders(Path(self.res.history_root())) if self.res.history_root else {}
        except OSError:
            return {}

    @staticmethod
    def rev(rows, queue, history) -> str:
        """Changes with anything but the live job's progress (which the `current` topic carries) and the after-queue
        countdown (which the `queue` topic carries)."""
        flat = []
        for r in rows:
            if r["state"] == "running" and r.get("where", {}).get("place") == "this PC":
                r = {**r, "step": None, "updated": None, "last": None, "best": None, "error": None}
            elif r["state"] == "running" and r.get("kind") == "fleet":  # (its progress: the `fleet` topic)
                r = {**r, "step": None, "updated": None, "last": None, "best": None, "error": None, "remote": None,
                     "where": None}
            flat.append(r)
        q = dict(queue or {})
        q["after"] = None
        q["autostop"] = None
        text = json.dumps([flat, q, history], sort_keys=True, default=str)
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

    def history_info(self) -> dict:
        from rulztrainer import storage

        try:
            root = self.res.history_root() if self.res.history_root else None
        except OSError:
            root = None
        try:
            chosen = storage.history_dir_setting()
            missing = chosen is not None and not chosen.is_dir()
        except Exception:  # noqa: BLE001
            missing = False
        try:
            moving = bool(storage.history_move_active())
        except Exception:  # noqa: BLE001
            moving = False
        return {"folder": _slash(root) if root is not None else "", "missing": bool(missing), "moving": moving}

    # -- the queue

    def _entry_texts(self, entry: dict) -> tuple[str, str]:
        key = entry.get("id")
        with self._lock:
            if key in self._queue_rows:
                return self._queue_rows[key]
        cfg = entry.get("config") if isinstance(entry.get("config"), dict) else {}
        model = ""
        try:
            from rulztrainer.config import TrainConfig

            model = model_label(TrainConfig.from_dict(cfg).arch_name())
        except Exception:  # noqa: BLE001
            model = ""
        texts = (model, self.adapter_text(cfg))
        with self._lock:
            if len(self._queue_rows) > 200:
                self._queue_rows.clear()
            self._queue_rows[key] = texts
        return texts

    def queue_snapshot(self) -> dict | None:
        hooks = self.hooks
        snap = hooks.queue().snapshot() if hooks.queue is not None else \
            hooks.queue_snapshot() if hooks.queue_snapshot is not None else None
        return snap if isinstance(snap, dict) else None

    def queue_view(self, local: bool = True) -> dict | None:
        snap = self.queue_snapshot()
        if snap is None:
            return None
        from rulztrainer.train_queue import start_errors

        waiting, failed = [], start_errors(snap)
        for i, e in enumerate(snap.get("waiting") or []):
            cfg = e.get("config") if isinstance(e.get("config"), dict) else {}
            model, adapter = self._entry_texts(e)
            waiting.append({"id": f"queue:{e.get('id')}", "entry": e.get("id"), "job": str(e.get("job") or ""),
                            "label": str(e.get("label") or ""), "added": _num(e.get("added")), "position": i,
                            "steps": _int(cfg.get("steps")), "model": model, "adapter": adapter,
                            "race": bool(cfg.get("race")), "error": failed.get(str(e.get("id"))) or None})
        recent = []
        for r in (snap.get("recent") or [])[:5]:
            item = {"job": str(r.get("job") or "")}
            if r.get("started"):
                item["started"] = _num(r["started"])
            if r.get("error"):
                item["error"] = str(r["error"])
            recent.append(item)
        paused = bool(snap.get("paused"))
        # (the queue file was damaged or cannot be read: without this the page would show an empty queue)
        problem = getattr(self.hooks.queue(), "problem", None) if self.hooks.queue is not None else None
        return {"paused": paused, "problem": str(problem() or "") if problem is not None else "",
                "waiting": waiting, "recent": recent, "hold": self.hold_text() if waiting and not paused else "",
                "after": self.after_view() if local else None, "autostop": self.autostop_view()}

    def hold_text(self) -> str:
        """What the next queued run waits for besides the run going now: the automatic test of the last one ("": none)."""
        view = self.hooks.auto_test() if self.hooks.auto_test is not None else None
        return view["note"] if isinstance(view, dict) and view.get("state") in ("waiting", "testing") else ""

    def after_view(self) -> dict | None:
        hooks = self.hooks
        if hooks.after_queue is None or (hooks.instance() if hooks.instance else None) is not None:
            return None
        after = hooks.after_queue()
        left = after.seconds_left()
        return {"action": after.action, "command": after.command, "counting": after.counting(), "held": after.held(),
                "seconds_left": left, "notice": str(getattr(after, "_notice", "") or "")}

    def autostop_view(self) -> dict | None:
        hooks = self.hooks
        inst = hooks.instance() if hooks.instance else None
        if not isinstance(inst, dict) or hooks.autostop is None:
            return None
        stop = hooks.autostop()
        if stop is None:
            return None
        left = _num(stop.seconds_left())
        st = getattr(stop, "state", None)
        return {"armed": bool(getattr(stop, "armed", False)),
                "seconds_left": round(left, 1) if left is not None else None, "can_stop": bool(inst.get("can_stop")),
                "text": STOP_GRACE_NOTE, "note": str(st.get("last", "")) if isinstance(st, dict) else ""}
