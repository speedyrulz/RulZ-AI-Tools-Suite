"""SaladCloud in the WebUI: the switch, the objects behind the pages and the loops that move them on (docs/saladcloud-plan.md,
"Phase 3 in detail", part 3). The pages' own routes are rulztrainer/app/saladroutes.py.

Hidden until a paid test has shown that a run survives the loss of its machine (phase 4): nothing here is made and no loop runs unless RULZ_SALADCLOUD=1
is set, or a machine or a send of an earlier start is still open, because somebody has to look after that."""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from pathlib import Path

SWITCH = "RULZ_SALADCLOUD"
LASTS = 60.0  # seconds without an error after which it counts as a new one
GONE_FOR = 600.0  # seconds out of SaladCloud's list after which a machine that this app did not order is gone
KEEP_EVERY = 60.0  # seconds after which ended runs are looked at again though nothing changed: one could not be saved, say
VAST_DIR = Path(__file__).resolve().parents[1] / "scripts" / "vast"


def _module(name: str):
    if str(VAST_DIR) not in sys.path:
        sys.path.insert(0, str(VAST_DIR))
    return importlib.import_module(name)


def rulz_salad():
    return _module("rulz_salad")


def wanted(env=None, home=None) -> bool:
    """Whether SaladCloud is part of this start of the app."""
    env = os.environ if env is None else env
    return str(env.get(SWITCH) or "").strip() == "1" or left(home)


def left(home=None) -> bool:
    """Whether a machine or a send there still needs this app, and with it the key. What cannot be read counts as one."""
    home = Path(home or rulz_salad().HOME)
    try:
        if (home / "rentals.json").exists() and _module("rulz_salad_market").SaladMarket(home).needed():
            return True
        if not (home / "sends.json").exists():
            return False
        final = _module("rulz_send").FINAL
        sends = json.loads((home / "sends.json").read_text(encoding="utf-8"))["sends"]
        return any(s["state"] not in final or s.get("unended") for s in sends)
    except Exception as e:  # noqa: BLE001
        print(f"[saladcloud] {type(e).__name__} in {home}: there may be a machine to look after", flush=True)
        return True


def closed(repo: str) -> bool:
    """Whether a model on Hugging Face takes a login. Without an answer: no."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError  # (a gated one is one of these too)

    try:
        HfApi(token=False).auth_check(repo, token=False)
    except RepositoryNotFoundError:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def login_needed(cfg, closed=closed, wait: float = 10.0) -> list[str]:
    """The Hugging Face repos that this run downloads and that take a login: a SaladCloud machine belongs to somebody else, so
    it never gets one."""
    from .comfy_files import planned_downloads
    from .modelstore import REPO_RE

    try:
        repos = {repo for _, repo, _ in planned_downloads(cfg)}
    except ValueError:  # (nobody publishes single files of it)
        repos = set()
    for name in (cfg.model_path if cfg.model_source == "hf" else "", "" if cfg.finetune else cfg.sample_model_path):
        name = str(name or "").strip().split("#", 1)[0]
        if REPO_RE.match(name) and not Path(name).exists():
            repos.add(name)
    pool = ThreadPoolExecutor(8, thread_name_prefix="rulz-salad-hf")
    asked = {repo: pool.submit(closed, repo) for repo in sorted(repos)}
    futures_wait(asked.values(), timeout=wait)
    pool.shutdown(wait=False, cancel_futures=True)
    return [repo for repo, future in asked.items() if future.done() and not future.cancelled() and future.result()]


class Services:
    """The sends to SaladCloud with their Fleet and market, made at the first use. `notify`: gets each event of them, for the
    user's notification channels."""

    def __init__(self, home=None, manager=None, notify=None):
        self.home, self.notify = home, notify
        self._manager, self._lock = manager, threading.Lock()
        self._reader = None
        self._said: dict[str, float] = {}  # when an error was there last
        self._kept: tuple = (None, 0.0)  # the runs as they were at the last look for ended ones, and when that was
        self.clock = time.monotonic

    def manager(self):
        with self._lock:
            if self._manager is None:
                self._manager = _module("rulz_salad_send").SaladSends(self.home)
            return self._manager

    def fleet(self):
        return self.manager().fleet

    def market(self):
        return self.manager().market

    def key_store(self):
        from .app.keystores import SaladStore

        return SaladStore(rulz_salad().key_file(self.home), lambda: left(self.home))

    @staticmethod
    def say(text: str) -> None:
        print(f"[saladcloud] {text}", flush=True)

    # -------- the loops

    def look(self) -> None:
        """The Fleet: what runs on the machines, and the files that come from there."""
        fleet = self.fleet()
        try:
            fleet.step()
        finally:
            if self._reader is None:
                from .notify import FleetEventReader

                self._reader = FleetEventReader(fleet.home)
            for event in self._reader.poll():
                if self.notify is not None:
                    self.notify(event)
        self.keep_ended()

    def keep_ended(self, now: float | None = None) -> None:
        """Every run that has ended becomes a saved run in the Runs list by itself: its machine is gone, so that is the way to
        its files. Not yet while a machine that this app did not order still runs: its page is the way to the files there."""
        from . import history

        fleet, now = self.fleet(), self.clock() if now is None else now
        runs = fleet.runs_signature()
        if runs != self._kept[0] or now - self._kept[1] >= KEEP_EVERY:
            self._kept = (runs, now)
            history.import_fleet_runs(fleet.runs_dir, ended=True, later=self._others() | self._between())

    def _between(self) -> set[str]:
        """The runs that go on on another machine soon: each is saved when it has ended there."""
        manager = self.manager()
        try:
            runs = [manager.run_of(s) for s in manager.sends() if s["between"]]
        except Exception:  # noqa: BLE001  (as in _others)
            return set()
        return {rec["key"] for rec in runs if rec}

    def _others(self) -> set[str]:
        """The machines that run and that this app did not order. One that is not in the list any more may be back at the next look."""
        fleet = self.fleet()
        try:
            own = {r["id"] for r in self.manager().market.rentals() if r["ours"]}
        except Exception:  # noqa: BLE001  (not known: every ended run is saved)
            return set()
        seen = fleet.read()["instances"].items()
        return {rid for rid, i in seen if rid not in own and not (i.get("gone") and fleet.now() - i["gone"] >= GONE_FOR)}

    def sends(self) -> None:
        """The sends' steps. What they and the money caught themselves is said, but not again while it lasts."""
        manager = self.manager()
        try:
            manager.step(money=False)
        finally:
            now = self.clock()
            self._said = {text: at for text, at in self._said.items() if now - at < LASTS}
            while manager.errors:
                text = str(manager.errors.pop(0))
                if text not in self._said:
                    self.say(text)
                self._said[text] = now

    def money(self) -> None:
        """The rentals, in a thread of their own: a machine that is silent, or a slow upload, must not keep a spending limit
        waiting. Only where the sends run."""
        manager = self.manager()
        if manager.holder is not None:
            manager.money()

    def loop(self, step, every: float, sleep=time.sleep) -> None:
        while True:
            try:
                step()
            except Exception as e:  # noqa: BLE001  (the loop must outlive one bad turn)
                self.say(f"{type(e).__name__}: {e}")
            sleep(every)

    def start(self) -> None:
        for name, step, every in (("fleet", self.look, 2.0), ("sends", self.sends, 3.0), ("money", self.money, 10.0)):
            threading.Thread(target=self.loop, args=(step, every), name=f"rulz-salad-{name}", daemon=True).start()
