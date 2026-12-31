"""SaladCloud's runs in the Runs list and on the run page: vast.ai's relay (remoterun.py) over SaladCloud's Fleet. A run's key
says which of the two it belongs to, so neither is ever asked about a run of the other (runs.Resolver)."""

from __future__ import annotations

from . import remoterun
from .security import ApiError

LATER = "Not available while a run is on SaladCloud. Once it has ended it is saved on this PC with its files."
NO_STATE_YET = "no complete training state is available"  # (Fleet.pull_states)
BY_ITSELF = "The files of this run come to this PC by themselves, while it goes on and after it."


class SaladRelay(remoterun.Relay):
    """hooks: saladroutes.SaladHooks."""

    PLACE = "SaladCloud"
    DOWNLOADS = False
    ident = staticmethod(str)  # `salad:<group name>`

    def __init__(self, hooks, **kwargs):
        self.hooks = hooks
        super().__init__(lambda: hooks.manager().fleet, **kwargs)

    def _one_running(self, fl, st: dict, rec: dict, inst, instead: str) -> None:
        """Its machine has no other run, and what is asked goes to that machine only: another run may have its name."""
        if rec.get("state") != "running":
            raise ApiError(409, "state", "This run is not running now.")
        if not isinstance(inst, dict) or inst.get("gone"):
            raise ApiError(409, "state", remoterun.GONE_NOTE)

    def download(self, rec_seen: dict, body) -> dict:
        raise ApiError(409, "state", BY_ITSELF)

    def download_view(self, key: str) -> dict | None:
        """Without the note that there is no training state yet: that is so before the run's first save, and not a failure."""
        view = super().download_view(key)
        return None if view and NO_STATE_YET in (view["error"] or "") else view

    def costs(self) -> dict[str, str]:
        """{run key: "$0.32"}: what the machine of each run was billed, as far as this app has its record."""
        try:
            manager = self.hooks.manager()
            spent = {r["id"]: r.get("spent") for r in manager.market.rentals()}
            runs = [(str(r.get("key")), spent.get(r.get("instance"))) for r in manager.fleet.runs()]
            return {key: f"${cost:.2f}" for key, cost in runs if cost}
        except Exception:  # noqa: BLE001  (a list without the prices is better than none)
            return {}
