"""SaladCloud's runs in the Runs list and on the run page: vast.ai's relay (remoterun.py) over SaladCloud's Fleet. A run's key
says which of the two it belongs to, so neither is ever asked about a run of the other (runs.Resolver)."""

from __future__ import annotations

import re
import time

from . import remoterun
from . import sendroutes as S
from . import vastmodel as V
from .security import ApiError

LATER = "Not available while a run is on SaladCloud. Once it has ended it is saved on this PC with its files."
NO_STATE_YET = "no complete training state is available"  # (Fleet.pull_states)
NOT_READ = ("This app's list of SaladCloud machines cannot be read now, so nobody knows what this one costs and when it ends. Look at it "
            "in the SaladCloud Portal (portal.salad.com).")
BY_ITSELF = "The files of this run come to this PC by themselves, while it goes on and after it."
NO_MACHINE = "SaladCloud took the machine away, so nothing can be asked of the run now. The GPUs page shows what becomes of it."
ON_THEIR_WAY = "Its files are still on their way to this PC."
_INSTANCE = re.compile(r"\b(the|this|that|its|your|an?) instance\b", re.I)


def worded(said):
    """vast.ai has instances and SaladCloud has machines: the same text, or an answer with such texts, in its words."""
    if isinstance(said, str):
        return _INSTANCE.sub(lambda m: f"{m[1][:1] if m[1].lower() == 'an' else m[1]} machine", said)
    if isinstance(said, dict):
        return {k: worded(v) for k, v in said.items()}
    return [worded(v) for v in said] if isinstance(said, list) else said


def machine_of(rental: dict) -> str:
    """What becomes of a machine. "ours": this app ordered it, brings its files here and ends it after the run. "ending": it is being
    ended now, and no more files come by themselves. "ended". "other": this app does not look after it (made by hand or on another PC,
    or taken off the list), so it goes on until somebody stops it."""
    if rental.get("open") and rental["want"] != "run":
        return "ending"
    if not rental.get("ours") or not rental["open"] and not rental["stopped_at"]:
        return "other"
    return "ours" if rental["open"] else "ended"


class SaladRelay(remoterun.Relay):
    """hooks: saladroutes.SaladHooks."""

    PLACE = "SaladCloud"
    DOWNLOADS = False
    ident = staticmethod(str)  # `salad:<group name>`

    def __init__(self, hooks, **kwargs):
        self.hooks, self._rented, self._sent = hooks, (0.0, None), (0.0, {})
        super().__init__(lambda: hooks.manager().fleet, **kwargs)

    def forget_read(self) -> None:
        super().forget_read()
        self._rented, self._sent = (0.0, None), (0.0, {})

    def _rentals(self) -> dict[str, dict] | None:
        """{machine id: its newest record here}, read at most once a second. None when that cannot be read."""
        at, kept = self._rented
        if not at or time.monotonic() - at >= 1.0:
            try:
                kept = {r["id"]: r for r in self.hooks.manager().market.rentals()}
            except Exception:  # noqa: BLE001  (a page without what the machines cost is better than none)
                kept = None
            self._rented = (time.monotonic(), kept)
        return kept

    # -------- a run whose machine was taken away: its send has it brought to another one, where it is a new run for the Fleet

    def _going(self) -> dict[str, dict]:
        """{run key: its send} of the sends that go on, read at most once a second."""
        at, sends = self._sent
        if not at or time.monotonic() - at >= 1.0:
            try:
                manager = self.hooks.manager()
                live = [(manager.run_of(s), s) for s in manager.sends() if s["state"] not in S.ENDED]
                sends = {rec["key"]: s for rec, s in live if rec}
            except Exception:  # noqa: BLE001
                sends = {}
            self._sent = (time.monotonic(), sends)
        return sends

    def going(self, key: str) -> bool:
        """Whether the send of a run goes on, whatever one look at its machine said about the run."""
        return key in self._going()

    def _between(self, rec: dict) -> str | None:
        """What to say of a run that no machine has now."""
        send = self._going().get(str(rec.get("key")))
        return send["moved"] if send and send["between"] else None

    def _as_it_goes(self, rec: dict) -> dict:
        """Between two machines a run goes on, though the Fleet closed its record with the first one."""
        return {**rec, "state": "running", "ended": None, "error": None} if rec.get("moved") and self._between(rec) else rec

    def record(self, key: str) -> dict | None:
        rec = super().record(key)
        return rec and self._as_it_goes(rec)

    def newest(self, key: str) -> dict | None:
        """The record of a run on the machine that has it now."""
        rec = self.record(key)
        for _ in range(100):  # (a run moves 20 times at most)
            if not rec or not rec.get("moved_to"):
                break
            rec = self.record(str(rec["moved_to"])) or {**rec, "moved_to": None}
        return rec

    def overview(self) -> dict:
        seen = super().overview()
        return {**seen, "records": [self._as_it_goes(rec) for rec in seen["records"] if not rec.get("moved_to")]}

    def usable(self, rec: dict, inst: dict | None, snap: dict | None) -> bool:
        return not rec.get("moved") and super().usable(rec, inst, snap)

    def row_remote(self, rec: dict, instances: dict) -> dict:
        row = super().row_remote(rec, instances)
        if self._between(rec):
            return {**row, "connection": "moving"}
        return {**row, "connection": "instance_gone"} if rec.get("moved") else row

    # -------- what the pages show

    def view(self, rec: dict, kick: bool = True) -> dict:
        view = self._view_there(rec, kick)
        between = self._between(rec)
        if between:  # (what was seen of it stays on its page)
            seen = "full" if view["identity"] == "ok" else view["capability"]
            view.update(connection="moving", stale_since=view["checked_at"], capability=seen, note=between, error=None)
        elif rec.get("moved"):  # (it does not go on. What the Fleet saw of the machine says nothing about one that is gone)
            view.update(connection="instance_gone", note=worded(remoterun.GONE_NOTE), error=None)
        return view

    def _view_there(self, rec: dict, kick: bool) -> dict:
        """`machine`: what becomes of it (machine_of), None when that is not known. `alert`: what the user must know about it now."""
        view, rentals = worded(super().view(rec, kick)), self._rentals()
        if rentals is None:
            return {**view, "machine": None, "alert": NOT_READ}
        rental = rentals.get(rec.get("instance")) or {}
        return {**view, "machine": machine_of(rental), "alert": V.safe_text(rental.get("alert"), 600) or None}

    def entry(self, key: str) -> dict:
        got = super().entry(key)
        return {**got, **{k: worded(got[k]) for k in ("error", "log_error")}}

    def stop_view(self, key: str) -> dict | None:
        return worded(super().stop_view(key))

    def ask_view(self, key: str) -> dict | None:
        return worded(super().ask_view(key))

    def request_file(self, rec: dict, path: str):
        state, got = super().request_file(rec, path)
        return state, worded(got)

    def stop(self, rec_seen: dict, body) -> dict:
        """The wish is noted first (see SaladFleet.note_stop), and taken back when nothing was sent."""
        fleet, key = self.fleet(), str(rec_seen["key"])
        before = fleet.note_stop(key, fleet.now()) if fleet is not None else None
        try:
            return self._in_words(super().stop, rec_seen, body)
        except ApiError:
            if fleet is not None:
                fleet.note_stop(key, before)
            raise

    def ask(self, rec_seen: dict, body) -> dict:
        return self._in_words(super().ask, rec_seen, body)

    @staticmethod
    def _in_words(act, *args) -> dict:
        try:
            return worded(act(*args))
        except ApiError as e:
            raise ApiError(e.status, e.code, worded(e.message), e.plain) from None

    def _one_running(self, fl, st: dict, rec: dict, inst, instead: str) -> None:
        """Its machine has no other run, and what is asked goes to that machine only: another run may have its name."""
        if self._between(rec):
            raise ApiError(409, "state", NO_MACHINE)
        if rec.get("state") != "running":
            raise ApiError(409, "state", "This run is not running now.")
        if not isinstance(inst, dict) or inst.get("gone"):
            raise ApiError(409, "state", remoterun.GONE_NOTE)

    def download(self, rec_seen: dict, body) -> dict:
        raise ApiError(409, "state", BY_ITSELF)

    def download_view(self, key: str) -> dict | None:
        """Only one that failed: they come and go by themselves every few minutes. That there is no training state before the
        run's first save is no failure."""
        view = super().download_view(key)
        return worded(view) if view and view["error"] and NO_STATE_YET not in view["error"] else None

    def costs(self) -> dict[str, str]:
        """{run key: "$0.32"}: what the machine of each run was billed, as far as this app has its record. (When a run began again
        on another machine, that is said with the newest one: it is one order.)"""
        rented, records = self._rentals() or {}, self.overview()["records"]
        newest = {r.get("instance"): r.get("key") for r in sorted(records, key=lambda r: V.num(r.get("first_seen")) or 0)}
        paid = [r for r in records if not r.get("moved") or newest[r.get("instance")] == r.get("key")]
        runs = [(str(r.get("key")), V.num((rented.get(r.get("instance")) or {}).get("spent"))) for r in paid]
        return {key: f"${cost:.2f}" for key, cost in runs if cost}
