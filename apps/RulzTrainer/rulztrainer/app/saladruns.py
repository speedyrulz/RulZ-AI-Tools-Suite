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
        self.hooks, self._rented = hooks, (0.0, None)
        super().__init__(lambda: hooks.manager().fleet, **kwargs)

    def forget_read(self) -> None:
        super().forget_read()
        self._rented = (0.0, None)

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

    def view(self, rec: dict, kick: bool = True) -> dict:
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
        return self._in_words(super().stop, rec_seen, body)

    def ask(self, rec_seen: dict, body) -> dict:
        return self._in_words(super().ask, rec_seen, body)

    @staticmethod
    def _in_words(act, *args) -> dict:
        try:
            return worded(act(*args))
        except ApiError as e:
            raise ApiError(e.status, e.code, worded(e.message), e.plain) from None

    def going(self, key: str) -> bool:
        """Whether the send of a run goes on, whatever one look at its machine said about the run."""
        try:
            manager = self.hooks.manager()
            live = [s for s in manager.sends() if s["state"] not in S.ENDED]
            return any((manager.run_of(s) or {}).get("key") == key for s in live)
        except Exception:  # noqa: BLE001
            return False

    def _one_running(self, fl, st: dict, rec: dict, inst, instead: str) -> None:
        """Its machine has no other run, and what is asked goes to that machine only: another run may have its name."""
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
        """{run key: "$0.32"}: what the machine of each run was billed, as far as this app has its record."""
        rented = self._rentals() or {}
        runs = [(str(r.get("key")), V.num((rented.get(r.get("instance")) or {}).get("spent"))) for r in self.overview()["records"]]
        return {key: f"${cost:.2f}" for key, cost in runs if cost}
