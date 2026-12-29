"""What the tests of the Captioner's rented machines share: a `caption` step whose place is a rented machine, the command
`rental-end`, and the pretend world they work in (caption_world.py)."""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import caption_world as cw  # noqa: E402
import test_jobs as tj  # noqa: E402

from captioner import jobs_vast as jv  # noqa: E402

APPROVAL = {"gpus": ["RTX 4090"], "pricePerHour": 0.8, "hours": 2, "diskGb": 100, "mostTraffic": 0.5, "lookHours": 0.5,
            "mostCost": 5, "then": "delete"}


class Rented(tj.Run):
    def __init__(self, tmp: Path, n=3, kinds=None, *, world=None, approval=None, **kw):
        self.w = world or cw.World(tmp)
        self.approval = {**APPROVAL, "model": jv.model_options()[0], **(approval or {})}
        kinds = kinds or [(f"{i:04d}", ("png", "jpg", "webp")[i % 3]) for i in range(1, n + 1)]
        super().__init__(tmp, tj.make_pictures(tmp, kinds), where={"place": "vast", "rental": self.approval}, **kw)
        (self.data / "settings.json").write_text(json.dumps({"hf_token": "SECRET-HF-3"}), encoding="utf-8")
        home = tmp / "home"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh" / "id_ed25519.pub").write_text(cw.PUBKEY + " me\n", encoding="utf-8")
        for name in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "HOME", "USERPROFILE"):
            self.env[name] = str(home)
        self.env.update(VAST_API_KEY=cw.KEY, RULZ_VAST_MACHINES_FILE=str(tmp / "machines.json"), RULZ_EVENTS_DIR="", RULZ_SEND_DIR="",
                        PYTHONPATH=os.pathsep.join((str(HERE), str(tj.APP))), QT_QPA_PLATFORM="minimal")
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            self.env.pop(name, None)
        self.cfg = {"port": self.w.port, "go": str(tmp / "go-on")}
        self.codes: list = []

    def start(self, verb="run", **kw):
        self.env["CAPTIONER_VAST_TEST"] = json.dumps(self.cfg)
        return super().start(verb, **kw)

    def go(self, *at, verb="run", seconds=120) -> int:
        """Starts the command once and waits for its end. `at`: see point() in sitecustomize.py."""
        self.cfg["at"] = list(at)
        self.out_lines.clear()
        code = self.wait(self.start(verb), seconds)
        assert not self.w.broken, self.w.broken
        assert not self.events("invalid"), self.events("invalid")
        self.codes.append(code)
        return code

    def job(self) -> dict:
        return json.loads((self.out / "job.json").read_text(encoding="utf-8"))

    def rental(self, n=-1) -> dict:
        return self.job()["rentals"][n]

    def folder(self, n=-1) -> Path:
        return self.data / "workflow_rentals" / self.rental(n)["key"]

    def folders(self) -> list[str]:
        root = self.data / "workflow_rentals"
        return sorted(p.name for p in root.iterdir()) if root.is_dir() else []

    def error(self) -> str | None:
        e = self.events("error")
        return e[-1]["code"] if e else None

    def message(self) -> str:
        return self.events("error")[-1]["message"]

    def notes(self) -> str:
        return "\n".join(e["message"] for e in self.events("note"))

    def why(self) -> str:
        """For a failed assert."""
        return f"{self.codes} {self.out_lines[-6:]}\n{self.stderr()[-3000:]}"


class End(Rented):
    """The command `rental-end` for the rentals of a step, in a folder of its own."""

    def __init__(self, step: Rented, then="delete", name="end", keys=None, steps=None):
        self.__dict__.update(step.__dict__)
        self.out, self.out_lines, self.codes = step.tmp / name, [], []
        self.stderr_path, self.req, self.cfg = step.tmp / f"{name}.txt", step.tmp / f"{name}.json", dict(step.cfg)
        self.env = dict(step.env)
        keys = keys or [r["key"] for r in step.job()["rentals"]]
        self.request = {"contract": 1, "kind": "rental-end", "workflow": tj.WORKFLOW, "input": None,
                        "where": {"place": "this-pc", "gpu": None},
                        "settings": {"rentals": [{"key": k, "steps": [str(s) for s in steps or [step.out]]} for k in keys], "then": then}}

    def args(self, verb, kind="rental-end", watch=True):
        return super().args(verb, kind, watch)


def side_by_side(scenarios: dict, tmp_path_factory, workers=8) -> dict:
    """{name: function(folder)}: each once, side by side. Answers {name: a future}: a test asks for its own scenario, and
    fails with that one's error only."""
    with cf.ThreadPoolExecutor(workers) as pool:
        made = {name: pool.submit(f, tmp_path_factory.mktemp(name)) for name, f in scenarios.items()}
    for f in made.values():
        if f.exception() is None:
            f.result().w.close()
    return made


# ---- machines whose download is slow


def with_rates(tmp, *rates, offers=4, **approval):
    """The machines get these rates in the order they are rented; None, and those after them, are fast."""
    r = Rented(tmp, 3, approval=approval)
    r.w.offers = [cw.offer(100 + i, 0.5 + i / 100) for i in range(offers)]
    left = list(rates)

    def set_up(m):
        rate = left.pop(0) if left else None
        m.rate = m.rate if rate is None else rate
    r.w.setup_machine = set_up
    return r


def states(r):
    return [x["state"] for x in r.job()["rentals"]]


def made(r):
    """The machines that were rented, oldest first."""
    return sorted([*r.w.machines.values(), *r.w.gone.values()], key=lambda m: m.id)


def get(ran, name):
    """The scenario, with what is true of each: never two machines at once, no rent sent twice, the user's list as it was."""
    r = ran[name].result()
    assert r.w.together <= 1, "two machines at once"
    assert r.w.rents == len(made(r)), "a rent was sent twice"
    assert not (r.tmp / "machines.json").exists(), "the user's list of ignored machines was changed"
    return r


def all_there(r):
    assert sorted(x["id"] for x in r.result()["items"]) == ["0001", "0002", "0003"], r.why()
    assert set(r.w.asked.values()) == {1}, "a picture was captioned twice"
