"""The demo's pretend SaladCloud (`demo_runs.py serve DIR --salad`): the app's own SaladMarket, SaladFleet and SaladSends over the
cloud that the tests use. Nothing is contacted and nothing can cost money. A second of the demo is a quarter of a minute there, so a
send takes about a minute from the order to the training."""

from __future__ import annotations

import shutil
import sys
import threading
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FASTER = 15


class DemoSalad:
    """`old`: begin with a machine that trains, and one whose end SaladCloud does not carry out."""

    def __init__(self, root: Path, old: bool = True):
        if str(APP / "tests") not in sys.path:
            sys.path.insert(0, str(APP / "tests"))
        import test_rulz_salad_market as tm
        from test_rulz_salad_send import SaladWorld

        folder = Path(root).resolve() / "salad"
        shutil.rmtree(folder, ignore_errors=True)  # (the pretend cloud begins empty at every start)
        self.world = SaladWorld(folder)
        self.world.cloud.t = time.time() - 7200
        self.world.cloud.classes = {
            tm.G3090: {"gpu_class_type": "community", "max_vcpu": 16, "max_storage": 250 * 1024**3},
            tm.G4090: {"gpu_class_type": "community", "is_high_demand": True},
        }
        from rulztrainer.salad import Services, rulz_salad

        self.salad = rulz_salad()
        self.salad.save_account("my-organization", "training", home=self.world.home)
        self.salad.key_file(self.world.home).write_text("made-up", encoding="utf-8")
        self.services = Services(self.world.home, manager=self.world.mgr)
        if old:
            self.begin()

    def begin(self) -> None:
        w = self.world
        stuck = w.training(job="fox_v1")
        machine = w.view(stuck)["instance"]
        w.cloud.stuck.add(machine.partition(":")[2])
        w.market.stop(machine)
        w.pass_time(900, errors=True)
        w.training(job="lighthouse_v2", dollars=5.0)
        w.pass_time(max(0.0, time.time() - w.cloud.t), every=60, errors=True)

    def hooks(self, **more):
        from rulztrainer.app import saladroutes
        from rulztrainer.app.keystores import SaladStore

        self.key_store = SaladStore(self.salad.key_file(self.world.home), lambda: True, {})
        return saladroutes.SaladHooks(
            lambda: self.world.mgr, home=self.world.home, env={}, warnings=lambda cfg: [], bucket=lambda: "my-name/models", **more
        )

    def turn(self) -> None:
        """Two seconds: a send that is on its way moves on faster, and a run makes a step, or ends after its Stop."""
        going = [s for s in self.world.mgr.sends() if s["state"] in ("going", "waiting")]
        for box in self.world.boxes.values():
            if box.running in box.jobs:
                job = box.jobs[box.running]
                job["step"] = min(job["step"] + 1, job["total"] - 1)
                if any(call[:3] == ("stop", "--job", box.running) for call in box.calls):
                    box.finish()
        self.world.tick(2 * FASTER if going else 2, errors=True)
        self.services.keep_ended()

    def start(self) -> None:
        def loop():
            while True:
                time.sleep(2)
                try:
                    self.turn()
                except Exception as e:  # noqa: BLE001  (the next turn tries again)
                    print(f"[demo] SaladCloud: {e!r}", file=sys.stderr, flush=True)

        threading.Thread(target=loop, name="rulz-demo-salad", daemon=True).start()
