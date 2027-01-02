"""Remove from the list **with the files** (docs/new-ui-contract.md, "Removing runs with their files"; since 4.137.0):
`POST /runs/remove-plan` says, per ticked run, whether its job folder would be deleted, how large it is and why not
when not; `POST /runs/remove {"files": true, "plan": {id: token}}` then deletes exactly those folders and removes the
runs. A plan changes nothing.

Which folder is a run's: only the one the resolver answers (`Run.disk_folder`): for a record, the folder that still
holds that very run (webui.history_job_dir: its status.json names the run, or no later run of the job was saved); for
a `local:` row, the job folder itself. A record's `job_dir` is text from a JSON file, so before any folder is deleted it
must also pass `folder_refusal`: really inside one of the runs folders, never one of them, no link, nothing else of the
trainer's inside it. Deleting goes through `Hooks.dispose_folder` (the Recycle Bin where there is one), which the tests
and the demo replace with a delete that stays inside their own folder."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .runs import SALAD_KEY, Resolver, Run, record_folder_unsafe
from .security import ApiError
from .state import Hooks

GONE = "It is not in the list any more."
RUNNING = "It is running now."
CHANGED = "It changed since you looked: nothing of it was removed."
VAST = "A vast.ai run's downloaded files are removed on the GPUs page (Remove with downloaded files)."
SALAD = "The files that came from SaladCloud stay on this PC."
SAVED_SOON = "It has just ended: it can be removed in a minute."
OUTSIDE = "Its folder is not inside the runs folders (output, and the folder Train saves to)."
LINK = "Its folder is a link to another folder."
HOLDS = "Its folder holds other job folders."
PROTECTED = "Its folder holds a folder RulZ AI Trainer itself uses."
IN_USE = "A run that is running or waiting in the queue uses this folder."
QUEUE_UNREAD = ("The run queue cannot be read, so a waiting run may use this folder. Try again in a minute to delete "
                "its files too.")


def _real(path) -> Path:
    return Path(os.path.realpath(str(path)))


def _is_link(path: Path) -> bool:
    try:
        if os.path.islink(path):
            return True
        junction = getattr(path, "is_junction", None)  # (Python 3.12+; a Windows junction is no symlink)
        return bool(junction and junction())
    except OSError:
        return True


def _inside(inner: Path, outer: Path) -> bool:
    """inner is outer or lies in it (both real paths; case folded where the file system folds it)."""
    a, b = os.path.normcase(str(inner)), os.path.normcase(str(outer))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def folder_refusal(folder: Path, roots: list, protected: list, busy: set | None) -> str:
    """Why this job folder is never deleted, or "". roots: the runs folders (a job folder is somewhere inside one);
    protected: folders that must survive (the app's folder, the run records folder, the runs folders themselves);
    busy: the job names a running or waiting run uses, None when they are not known."""
    from rulztrainer import history as H

    if _is_link(Path(folder)):
        return LINK
    real = _real(folder)
    real_roots = [_real(r) for r in roots or []]
    if not any(_inside(real, r) and os.path.normcase(str(real)) != os.path.normcase(str(r)) for r in real_roots):
        return OUTSIDE
    for keep in [*real_roots, *(_real(p) for p in protected or [] if p is not None)]:
        if _inside(keep, real):
            return PROTECTED
    if busy is None:
        return QUEUE_UNREAD
    if real.name in busy or Path(folder).name in busy:
        return IN_USE
    try:
        nested = [p for p in H.status_files(real) if p.parent != real]
    except OSError:
        nested = []
    return HOLDS if nested else ""


def folder_bytes(folder: Path) -> int:
    """The size of everything in the folder (links are not followed; a file that cannot be read counts as nothing)."""
    total = 0
    for here, _dirs, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(here, name)).st_size
            except OSError:
                pass
    return total


def _recycles(folder: Path) -> bool:
    """Does deleting this folder go to a Recycle Bin (Windows, not a network drive)?"""
    from rulztrainer import storage

    return os.name == "nt" and not storage.is_network_path(folder)


class Planner:
    """One look at the ticked runs: what Remove would do to each. Used for the plan and, again, right before the
    delete (a run whose answer changed in between is left alone)."""

    def __init__(self, res: Resolver, hooks: Hooks):
        self.res = res
        try:
            self.roots = [Path(p) for p in (hooks.runs_folders() if hooks.runs_folders is not None else [])]
        except Exception:  # noqa: BLE001
            self.roots = []
        try:
            history_root = Path(res.history_root()) if res.history_root is not None else None
        except OSError:
            history_root = None
        self.protected = [hooks.app_root, history_root]
        from .actions import names_in_use

        try:
            self.busy = names_in_use(hooks)
        except Exception:  # noqa: BLE001  (not known: no folder is deleted)
            self.busy = None
        self.taken: set[str] = set()  # the folders an earlier id of this request already stands for

    def row(self, run_id: str, sizes: bool) -> tuple[dict, Run | None, Path | None]:
        """({"id", "files": delete | keep | none | skip, "why", "bytes", "recycle", "token"}, the run, the folder to
        delete). `skip`: the run stays in the list (running, gone). `none`: it has no folder of its own here. `keep`:
        it has one that is not deleted, with the reason."""
        from rulztrainer import history as H

        res = self.res
        run = res.resolve(run_id)
        if run is None:
            if res.refuses(run_id):
                from .subruns import REFUSAL

                raise ApiError(409, "race_config", f"{run_id}: {REFUSAL}")
            return self._view(run_id, "skip", GONE), None, None
        if run.kind == "fleet" and run.id.startswith("fleet:" + SALAD_KEY):
            from .saladruns import ON_THEIR_WAY

            going = run.relay() is not None and run.relay().going(run.fleet_record()["key"])
            why = RUNNING if run.summary()["state"] == "running" else ON_THEIR_WAY if going else SAVED_SOON
            return self._view(run_id, "skip", why), run, None
        if run.kind not in ("history", "local"):
            raise ApiError(409, "state", "A vast.ai run is removed from its own menu (Forget, or Remove with downloaded "
                                         "files), and a waiting run from the queue.")
        if run.live():
            return self._view(run_id, "skip", RUNNING), run, None
        rec, folder = run.record, run.disk_folder()
        if rec is None and folder is None:
            return self._view(run_id, "skip", GONE), None, None
        src = rec.get("source") if rec is not None and isinstance(rec.get("source"), dict) else {}
        if src.get("kind") == "vast":
            why = SALAD if H.cloud_of(src) == "SaladCloud" else VAST
            return self._view(run_id, "keep" if folder is not None else "none", why if folder is not None else ""), run, None
        if folder is None or (rec is not None and record_folder_unsafe(rec)) or not Path(folder).is_dir():
            return self._view(run_id, "none", ""), run, None
        real = _real(folder)
        key = os.path.normcase(str(real))
        if key in self.taken:
            return self._view(run_id, "none", "", mark=key), run, None  # (two ids of one run: its folder counts once)
        why = folder_refusal(Path(folder), self.roots, self.protected, self.busy)
        mark = [key, H.folder_mark(real)]
        if why:
            return self._view(run_id, "keep", why, mark=mark), run, None
        self.taken.add(key)
        return self._view(run_id, "delete", "", size=folder_bytes(real) if sizes else 0, recycle=_recycles(real),
                          mark=mark), run, real

    @staticmethod
    def _view(run_id: str, files: str, why: str, size: int = 0, recycle: bool = False, mark=None) -> dict:
        token = hashlib.sha256(json.dumps([run_id, files, why, mark]).encode("utf-8", "replace")).hexdigest()[:32]
        return {"id": run_id, "files": files, "why": why, "bytes": int(size), "recycle": bool(recycle), "token": token}


def check_ids(ids, limit: int) -> list[str]:
    if not isinstance(ids, list) or not ids or len(ids) > limit or not all(isinstance(i, str) for i in ids):
        raise ApiError(400, "bad_request", f"ids: a list of 1 to {limit} run ids.")
    return list(dict.fromkeys(ids))


def plan(res: Resolver, hooks: Hooks, ids, limit: int) -> dict:
    """POST /runs/remove-plan {"ids"} -> {"runs": [row], "folders", "bytes", "disposal": recycle | permanent | mixed |
    none}. Nothing is changed. `disposal` says where the deleted folders go on the machine running the trainer."""
    planner = Planner(res, hooks)
    rows = [planner.row(i, sizes=True)[0] for i in check_ids(ids, limit)]
    deleted = [r for r in rows if r["files"] == "delete"]
    kinds = {r["recycle"] for r in deleted}
    disposal = "none" if not deleted else "mixed" if len(kinds) > 1 else "recycle" if kinds == {True} else "permanent"
    return {"runs": rows, "folders": len(deleted), "bytes": sum(r["bytes"] for r in deleted), "disposal": disposal}


def remove_with_files(res: Resolver, hooks: Hooks, ids, tokens, limit: int) -> dict:
    """POST /runs/remove {"ids", "files": true, "plan": {id: token}}: each run as its plan row said, if that row is
    still the same now. A folder is deleted first and its run removed only when that worked; a run whose folder could
    not be deleted stays in the list and is named under `failed`. {"ok", "removed", "skipped", "failed", "deleted":
    {"folders", "bytes", "recycled"}}."""
    from rulztrainer import history as H

    from .actions import _history_root, state_error

    wanted = check_ids(ids, limit)
    if not isinstance(tokens, dict) or not all(isinstance(tokens.get(i), str) for i in wanted):
        raise ApiError(400, "bad_request", "plan: the token of each id, from POST /runs/remove-plan.")
    if hooks.dispose_folder is None:
        raise ApiError(503, "unavailable", "Deleting a run's files is not available in this server.")
    root = _history_root(res)
    if not H._can_write(root):
        raise state_error("The save folder is missing or being moved: nothing was removed.")
    try:
        H.check_hidden_lists(root)  # (before any folder is deleted)
    except H.HiddenHeld as e:
        raise state_error(str(e)) from None
    planner = Planner(res, hooks)
    looked = [planner.row(i, sizes=False) for i in wanted]  # (every id is looked at before anything is deleted)
    removed, folders, size, recycled = 0, 0, 0, 0
    skipped: list[dict] = []
    failed: list[dict] = []
    for row, run, real in looked:
        i = row["id"]
        if row["files"] == "skip":
            skipped.append({"id": i, "why": row["why"]})
            continue
        if row["token"] != tokens[i]:
            failed.append({"id": i, "why": CHANGED})
            continue
        rec = run.record if run is not None else None
        hide: list[Path] = []
        if row["files"] == "delete" and real is not None:
            try:
                took = folder_bytes(real)
                binned = bool(hooks.dispose_folder(real))
            except Exception as e:  # noqa: BLE001 (whatever the delete raised: this run stays, the others go on)
                failed.append({"id": i, "why": f"Its files could not be deleted ({_plain(e)}). The run stays listed; "
                                              "some of its files may already be gone."})
                continue
            folders, size, recycled = folders + 1, size + took, recycled + int(binned)
        elif run is not None and run.disk_folder() is not None and row["files"] == "keep" and row["why"] not in (VAST, SALAD):
            hide.append(run.disk_folder())  # (kept on disk: off the list like a Remove without the files)
        if rec is not None:
            src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
            if src.get("kind") != "vast" and not record_folder_unsafe(rec):
                made_from = H.imported_from(rec)
                if made_from is not None and made_from.is_dir():
                    hide.append(made_from)
        try:
            H.hide_folders(hide, root)
            removed += H.delete_runs([rec["id"]], root) if rec is not None else 1
        except H.HiddenHeld:  # (held since the look above)
            failed.append({"id": i, "why": "The list of removed runs cannot be read now (another program holds it), so "
                                           "the run stays listed. Remove it again."})
    with res._lock:  # (the folders are gone: the next list reads the runs folders again)
        res._scan = (0.0, {})
    return {"ok": True, "removed": removed, "skipped": skipped, "failed": failed,
            "deleted": {"folders": folders, "bytes": size, "recycled": recycled}}


def _plain(err: Exception) -> str:
    """An error's words without a path of this machine (the file name stays)."""
    if not isinstance(err, OSError):  # (its text is anything, a path too: the kind of error says enough)
        return type(err).__name__
    text = str(getattr(err, "strerror", None) or err)
    name = getattr(err, "filename", None)
    return f"{text}: {Path(str(name)).name}" if name else text[:200]
