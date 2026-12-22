"""The search queue (1.12.0): several searches added now, run one after another, never two at once.

`QueueStore` keeps the list (in memory, written through to queue.json after every change, atomically):

    {"version": 1, "items": [{"id", "request", "scheme_guessed", "label", "state", "run_id", "folder",
                              "error", "added_at"}, ...]}

`request` is the search as the start request model (server.RunIn) took it. `state` is waiting, running, done,
failed or skipped. The queue is only ever *paused* in memory: a store that loads with waiting items starts
paused, and an item that was running when the app stopped goes back to waiting.

`QueueRunner` is the background task that starts the next waiting item when nothing at all is running.
Both are free of FastAPI: the server gives the runner the function that starts a search.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from image_detection import ModelServerDown

from .storage import REPLACE_TRIES, _unlink_quietly, json_bytes

log = logging.getLogger("crawler_app.queue")

VERSION = 1
MAX_ITEMS = 100
STATES = ("waiting", "running", "done", "failed", "skipped")
FINISHED = ("done", "failed", "skipped")
LABEL_MAX = 300
ERROR_MAX = 500
MODEL_DOWN_NOTE = "The model isn't running; the queue is waiting for it."


class QueueNotNow(Exception):
    """Raised by the start function when, at the moment the search would be registered, the queue may not start
    it after all (it was paused, or another search is running): the item goes back to waiting."""


class QueueError(Exception):
    """A request that cannot be done; `status` is the HTTP status the route answers with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _item_ok(e: Any) -> bool:
    return (
        isinstance(e, dict)
        and isinstance(e.get("id"), str) and bool(e["id"])
        and isinstance(e.get("request"), dict)
        and isinstance(e.get("label"), str)
        and e.get("state") in STATES
        and isinstance(e.get("scheme_guessed", False), bool)
        and all(isinstance(e.get(k), (str, type(None))) for k in ("run_id", "folder", "error", "added_at"))
    )


def _is_other_version(doc: dict) -> bool:
    v = doc.get("version")
    return type(v) is int and v != VERSION


class QueueStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.items: list[dict[str, Any]] = []
        self.readonly = False  # written by a newer version: shown, never changed
        self.paused = False
        self._load()
        self.paused = any(i["state"] == "waiting" for i in self.items)  # a restart never starts by itself

    # ---- file ------------------------------------------------------------------------

    def _load(self) -> None:
        """No file = empty. A version 1 file that cannot be read as a queue (damaged, or with an invalid item) is
        moved aside (never deleted or overwritten) and the queue starts empty. A file of another version is
        kept as it is: its valid items are shown and every change is refused (409)."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return
        except OSError as e:
            log.warning("could not read %s: %s", self.path, e)
            self.readonly = True
            return
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get("items"), list):
            if _is_other_version(doc):
                self.readonly = True
                self.items = [self._fresh(e) for e in doc["items"] if _item_ok(e)]
                return
            if all(_item_ok(e) for e in doc["items"]):
                self.items = [self._fresh(e) for e in doc["items"]]
                return
        aside = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
        n = 2
        while aside.exists():
            aside = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}-{n}")
            n += 1
        try:
            os.replace(self.path, aside)
        except OSError as e:
            log.warning("%s is damaged and could not be moved aside: %s", self.path, e)
            self.readonly = True  # never overwritten
            return
        log.warning("%s could not be read as a queue file; moved to %s and starting empty", self.path, aside.name)

    @staticmethod
    def _fresh(e: dict[str, Any]) -> dict[str, Any]:
        """An item as loaded: one that was running at shutdown is waiting again."""
        item = {
            "id": e["id"], "request": e["request"], "scheme_guessed": bool(e.get("scheme_guessed", False)),
            "label": e["label"], "state": e["state"], "run_id": e.get("run_id"), "folder": e.get("folder"),
            "error": e.get("error"), "added_at": e.get("added_at"),
        }
        if item["state"] == "running":
            item.update(state="waiting", run_id=None, folder=None, error=None)
        return item

    def _write(self) -> None:
        """Atomic: beside the file, then put in place (retried while a reader holds it)."""
        if self.readonly:
            raise QueueError(409, "The queue was saved by a newer version of the app, or could not be read; "
                                  "update the app to change it.")
        tmp = self.path.with_name(self.path.name + ".part")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(json_bytes({"version": VERSION, "items": self.items}, indent=2))
            for attempt in range(REPLACE_TRIES):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    if attempt == REPLACE_TRIES - 1:
                        raise
                    time.sleep(0.05)
        except OSError as e:
            _unlink_quietly(tmp)
            raise QueueError(500, f"Could not save the queue: {e}")
        except BaseException:
            _unlink_quietly(tmp)
            raise

    def _find(self, item_id: str) -> int:
        return next((i for i, it in enumerate(self.items) if it["id"] == item_id), -1)

    # ---- the calls -------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "items": [{k: v for k, v in it.items() if k != "request"} for it in self.items],
                "paused": self.paused,
                "readonly": self.readonly,
            }

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            i = self._find(item_id)
            return dict(self.items[i]) if i >= 0 else None

    def add(self, request: dict[str, Any], scheme_guessed: bool, label: str) -> dict[str, Any]:
        with self._lock:
            if self.readonly:
                raise QueueError(409, "The queue was saved by a newer version of the app; update the app to change it.")
            if len(self.items) >= MAX_ITEMS:
                done = sum(1 for it in self.items if it["state"] in FINISHED)
                raise QueueError(409, f"The queue can hold at most {MAX_ITEMS} searches."
                                      + (" Use Clear finished to make room." if done else ""))
            item = {
                "id": uuid.uuid4().hex[:12], "request": request, "scheme_guessed": scheme_guessed,
                "label": label[:LABEL_MAX], "state": "waiting", "run_id": None, "folder": None, "error": None,
                "added_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.items.append(item)
            try:
                self._write()
            except QueueError:
                self.items.pop()
                raise
            return dict(item)

    def _changed(self, fn: Callable[[], None]) -> None:
        """Runs `fn` (a change to self.items) and writes the file; the change is undone if writing fails."""
        before = [dict(it) for it in self.items]
        try:
            fn()
            self._write()
        except BaseException:
            self.items = before
            raise

    def move(self, item_id: str, direction: str) -> None:
        """A waiting item one place up or down among the waiting ones."""
        with self._lock:
            i = self._find(item_id)
            if i < 0:
                raise QueueError(404, "No such search in the queue.")
            if self.items[i]["state"] != "waiting":
                raise QueueError(409, "Only a search that is still waiting can be moved.")
            step = -1 if direction == "up" else 1
            j = i + step
            while 0 <= j < len(self.items) and self.items[j]["state"] != "waiting":
                j += step
            if not 0 <= j < len(self.items):
                return  # already first or last

            def swap() -> None:
                self.items[i], self.items[j] = self.items[j], self.items[i]

            self._changed(swap)

    def remove(self, item_id: str) -> None:
        with self._lock:
            i = self._find(item_id)
            if i < 0:
                raise QueueError(404, "No such search in the queue.")
            if self.items[i]["state"] != "waiting":
                raise QueueError(409, "Only a search that is still waiting can be removed.")
            self._changed(lambda: self.items.pop(i))

    def clear_finished(self) -> int:
        with self._lock:
            n = sum(1 for it in self.items if it["state"] in FINISHED)
            if n:
                self._changed(lambda: setattr(self, "items", [it for it in self.items if it["state"] not in FINISHED]))
            return n

    def running(self) -> dict[str, Any] | None:
        with self._lock:
            return next((dict(it) for it in self.items if it["state"] == "running"), None)

    def claim_next(self) -> dict[str, Any] | None:
        """The first waiting item, now marked running (before its search is started: nobody can remove, move or
        start it meanwhile)."""
        with self._lock:
            if self.readonly:
                return None
            i = next((k for k, it in enumerate(self.items) if it["state"] == "waiting"), -1)
            if i < 0:
                return None
            self._changed(lambda: self.items[i].update(state="running", error=None))
            return dict(self.items[i])

    def update(self, item_id: str, if_state: str | None = None, **values: Any) -> dict[str, Any] | None:
        """Changes fields of an item (state, run_id, folder, error); None if it is gone, or if `if_state` is
        given and the item is not in that state any more (the user skipped it meanwhile). A write failure is
        logged, not raised: the in-memory state still drives the queue."""
        with self._lock:
            i = self._find(item_id)
            if i < 0 or (if_state is not None and self.items[i]["state"] != if_state):
                return None
            if "error" in values and isinstance(values["error"], str):
                values["error"] = values["error"][:ERROR_MAX]
            try:
                self._changed(lambda: self.items[i].update(values))
            except QueueError as e:
                log.warning("queue: %s", e.message)
                self.items[i].update(values)
            return dict(self.items[i])


class QueueRunner:
    """Starts the queue's items one at a time. `start(item)` starts a search for an item and returns its Run
    (raising ModelServerDown when the model is not up: the item then waits; any other exception fails the item
    with its text). `runs()` gives the app's runs, to see whether anything is going. `ready()`, if given, says whether
    the model is up: it is asked before an item is taken, so an item stays waiting (and can be moved or removed) while
    the model is down."""

    def __init__(
        self, store: QueueStore, start: Callable[[dict[str, Any]], Awaitable[Any]], runs: Callable[[], dict[str, Any]],
        tick_s: float = 1.0, ready: Callable[[], Awaitable[bool]] | None = None,
    ):
        self.store = store
        self._start = start
        self._runs = runs
        self._ready = ready
        self.tick_s = tick_s
        self.note = ""  # why the queue is waiting, if it is
        self._task: asyncio.Task | None = None

    def start_task(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="search-queue")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the queue must outlive any one failure
                log.exception("queue tick failed")
            await asyncio.sleep(self.tick_s)

    def _active(self) -> bool:
        return any(not r.finished for r in self._runs().values())

    async def tick(self) -> None:
        """One look: finish the running item if its search ended, else start the next one if nothing runs."""
        store = self.store
        item = await asyncio.to_thread(store.running)
        if item is not None:
            run = self._runs().get(item["run_id"]) if item["run_id"] else None
            if item["run_id"] is None:
                return  # being started
            if run is None:
                await asyncio.to_thread(store.update, item["id"], "running", state="done")  # pruned: it did end
            else:
                if run.storage is not None and not item["folder"]:
                    await asyncio.to_thread(store.update, item["id"], "running", folder=run.storage.folder.name)
                if run.finished:
                    state = "done" if run.status == "done" else "failed"
                    error = None if run.status == "done" else (run.message or run.status.capitalize() + ".")
                    await asyncio.to_thread(
                        store.update, item["id"], "running", state=state, error=error,
                        folder=run.storage.folder.name if run.storage is not None else item["folder"],
                    )
            return
        if store.paused or store.readonly or self._active():
            return
        if not any(it["state"] == "waiting" for it in list(store.items)):
            self.note = ""
            return
        if self._ready is not None and not await self._ready():
            self.note = MODEL_DOWN_NOTE
            return
        try:
            claimed = await asyncio.to_thread(store.claim_next)
        except QueueError as e:  # queue.json cannot be written: nothing starts, and the page says why
            self.note = e.message
            return
        if claimed is None:
            self.note = ""
            return
        try:
            run = await self._start(claimed)
        except ModelServerDown:
            await asyncio.to_thread(store.update, claimed["id"], "running", state="waiting")
            self.note = MODEL_DOWN_NOTE
            return
        except QueueNotNow:
            await asyncio.to_thread(store.update, claimed["id"], "running", state="waiting")
            return
        except asyncio.CancelledError:
            store.update(claimed["id"], "running", state="waiting")
            raise
        except Exception as e:  # noqa: BLE001 - an HTTPException's text, or whatever else went wrong
            text = getattr(e, "detail", None) or f"{type(e).__name__}: {e}"
            await asyncio.to_thread(store.update, claimed["id"], "running", state="failed", error=str(text))
            self.note = ""
            return
        self.note = ""
        # Stored only while the item is still running; the answer says whether it was (a Skip that came in
        # between has nothing to cancel yet, so the run is cancelled here, never left going under a "skipped" row).
        stored = await asyncio.to_thread(store.update, claimed["id"], "running", run_id=run.id)
        if stored is None:
            run.cancel()

    async def skip_current(self) -> bool:
        """Cancels the running queue item and marks it skipped; the next one starts once nothing runs."""
        item = await asyncio.to_thread(self.store.running)
        if item is None:
            return False
        after = await asyncio.to_thread(self.store.update, item["id"], "running", state="skipped", error=None)
        if after is None:
            return False  # it ended (or was skipped) in the meantime
        run_id = after["run_id"]  # as stored at the moment it was skipped, which may be later than `item`
        run = self._runs().get(run_id) if run_id else None
        if run is not None:
            run.cancel()
        return True
