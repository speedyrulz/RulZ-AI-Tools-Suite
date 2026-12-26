"""For the tests of the Trainer's job command only (tests/test_trainer_jobs_*.py): the tests put this folder on
PYTHONPATH and give the command RTJ_TEST, a JSON object of what to change. Without RTJ_TEST nothing happens. It is
taken out of the environment at once, so the programs the command starts (the pretend trainer and LoRA test, see
fake_app) run without it.

What it changes in the command: the Trainer's folder (a temporary one with the pretend programs), the waits, the
cards of this PC (one pretend card: nothing runs on it), the trainer's first checks (they load PyTorch: 10 s), the
dataset check's detectors (fakes, the pose model fails as a missing one would), and, when asked, it ends the command by
force at one step of a training's start, or writes STOP after a number of finished pictures. With `vast` it works on
the pretend vast.ai of vast_world.py (vast_client.py). It can never reach anything but this PC."""
import json
import os

_cfg = os.environ.pop("RTJ_TEST", None)


def _die():
    os.kill(os.getpid(), 9)  # (Windows: TerminateProcess, exit status 9)


def _install(cfg: dict) -> None:
    from pathlib import Path

    from rulztrainer import jobs_common as jc
    from rulztrainer import jobs_train as jt
    from rulztrainer import rulz_job as rj
    from rulztrainer import runplan

    jc.ROOT = Path(cfg["root"])
    jc.QUIET, jc.LOOK, jc.CLEAR = cfg.get("quiet", 2.0), cfg.get("look", 0.2), cfg.get("clear", 0.2)
    rj.POLL = 0.05
    rj.LOCK_SECONDS = cfg.get("lock_seconds", rj.LOCK_SECONDS)
    for name in ("FIRST_STEP_WAIT", "SAVE_WAIT", "FOLLOW", "CHILD_WAIT"):
        setattr(jt, name, cfg.get(name.lower(), {"FIRST_STEP_WAIT": 2.0, "SAVE_WAIT": 3.0, "FOLLOW": 0.2,
                                                 "CHILD_WAIT": 5.0}[name]))
    card = cfg.get("card", "GPU-00000000-0000-0000-0000-000000000001")
    rj.cards = lambda: {card: rj.Card("Pretend card", 24576, 24000)}
    kill = cfg.get("kill_at")
    counter = cfg.get("counter")

    def first_checks(c, say=None, wait=None):
        if kill == "first_checks":
            _die()
        if cfg.get("refuse"):
            raise ValueError(cfg["refuse"])
        return []

    runplan.first_checks = first_checks

    if kill == "wait":
        reason = jc.Waiting.reason
        jc.Waiting.reason = lambda self: _die() or reason(self)
    if kill == "lock":
        start_locked = jt.Train.start_locked
        jt.Train.start_locked = lambda self, *a: _die() or start_locked(self, *a)
    for at, owner, name in (("ask", rj.Long, "ask"), ("spawn", rj, "spawn_detached"), ("record", jc, "record_run")):
        if kill == at:
            real = getattr(owner, name)

            def wrapped(*a, _real=real, **k):
                out = _real(*a, **k)
                _die()
                return out

            setattr(owner, name, wrapped)

    if counter or cfg.get("stop_after") is not None:
        place, done = rj.Job.place, rj.Job.done
        made = {"n": 0}

        def placing(self, name, data):
            if counter:
                with open(counter, "a", encoding="utf-8") as f:
                    f.write(name + "\n")
            return place(self, name, data)

        def finishing(self, id, *a, **k):
            done(self, id, *a, **k)
            made["n"] += 1
            if made["n"] == cfg.get("stop_after"):
                (self.out / "STOP").touch()

        rj.Job.place, rj.Job.done = placing, finishing

    from rulztrainer import datacheck

    class Checker:  # a picture's bytes say what it is: equal sizes are near-identical copies
        def embed(self, p):
            import numpy as np

            n = Path(p).stat().st_size
            v = np.zeros(64, dtype=np.float32)
            v[n % 64] = 1.0
            return v

    class Faces:
        def faces(self, p):
            from types import SimpleNamespace

            if "noface" in Path(p).read_bytes()[-16:].decode("latin-1"):
                return []
            return [SimpleNamespace(bbox=[8.0, 8.0, 56.0, 56.0], kps=None, det_score=0.9)]

    def no_pose(models_dir):
        raise FileNotFoundError("the pose model is not in this folder")

    datacheck._make_checker = lambda models_dir, device: Checker()
    datacheck._make_face_scorer = lambda device: Faces()
    datacheck._make_body_scorer = no_pose


if _cfg:
    import vast_client

    _cfg = json.loads(_cfg)
    vast_client.guard()
    _install(_cfg)
    if _cfg.get("vast"):
        vast_client.install(_cfg, _die)
