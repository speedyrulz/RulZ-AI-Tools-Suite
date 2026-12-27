"""`lora-test`: the saves of a workflow's training, tested side by side (docs/workflow-steps.md in the suite repository,
"Test"; docs/lora-test-contract.md).

Writes a spec for rulztrainer.loratest into output/_tests/<id>, so the test is listed with the Trainer's own, and runs
it as a part of the command (it ends with it). It waits, as `train` does, while a training or another test runs; the
test's folder is made under the queue's lock, and its queued status.json holds the WebUI's queue from then on. Strength
0, without the LoRA, is always added and rendered once (the spec's without_once). Resume runs the same test again with
--keep-done: what it finished stays."""
from __future__ import annotations

import json
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

from . import jobs_common as jc
from . import rulz_job as rj
from . import sampleprompts
from .triggers import run_trigger

KINDS = ("face", "body", "both")
STOP_WAIT = 45.0  # seconds the test gets after STOP to finish its picture and write what it has
MAX_CELLS = 2000  # loratest.MAX_CELLS
RUN_SEEDS = [1, 2]  # offered with a run's sample prompts when none of them has a seed of its own
OWN_SEEDS = 4  # and at most this many of theirs: a test renders every prompt on every seed


def prompts_of(value) -> tuple[list[dict], list[int]]:
    """The prompts and seeds of `prompts.value`; JobError bad-request when it is not {"prompts": [{"text", "kind"}],
    "seeds": [whole numbers]}."""
    def bad():
        return rj.JobError("bad-request", "The test prompts are not a list of prompts with seeds.")

    if not isinstance(value, dict) or set(value) != {"prompts", "seeds"}:
        raise bad()
    prompts, seeds = value["prompts"], value["seeds"]
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 100 or not all(
            isinstance(p, dict) and set(p) == {"text", "kind"} and isinstance(p["text"], str) and p["text"].strip()
            and p["kind"] in KINDS for p in prompts):
        raise bad()
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 100 or len(set(seeds)) != len(seeds) or not all(
            type(s) is int and 0 <= s < 2 ** 31 for s in seeds):
        raise bad()
    return prompts, seeds


def prompt_of(text: str, trigger: str) -> str:
    """A prompt as the test renders it: the trigger word filled in, and without the flags of a sample prompt line
    (--seed 77), which only the trainer reads: a step approved before `options` left them out still holds them."""
    line = sampleprompts.fill_trigger(text, trigger)
    return sampleprompts.prompt_text(line) or line


def pictures(folders: list[str]) -> list[str]:
    from .pictures import IMAGE_EXTS, without_originals

    out = []
    for f in folders:
        found = [p for p in Path(f).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        out += sorted(str(p) for p in without_originals(found))
    return out


def problems(request: dict, source) -> list[tuple[str, str]]:
    s = request["settings"]
    try:
        prompts, seeds = prompts_of(s["prompts"]["value"])
    except rj.JobError as e:
        return [(e.code, e.message)]
    out = []
    names = [f"{float(x):.2f}" for x in s["strengths"]]
    if len(set(names)) != len(names) or "0.00" in names:  # (0: "without", which is always tested)
        out.append(("bad-request", "Two strengths of the test are the same at two decimals, or one is 0."))
    if any(rj._units(prompt_of(p["text"], s["trigger"])) > 2000 for p in prompts):
        out.append(("bad-request", "A test prompt is longer than 2000 characters."))
    for f in s["references"]:
        try:
            if not pictures([f]):
                out.append(("missing", f"The folder of reference photos {f} holds no picture."))
        except OSError:
            out.append(("missing", f"The folder of reference photos {f} cannot be read."))
    if source is not None:
        if source.kind != "train" or not isinstance(source.summary.get("config"), dict):
            out.append(("bad-request", "The step before is not a training with its settings."))
        elif len(source.items) * len(s["strengths"]) * len(prompts) * len(seeds) + len(prompts) * len(seeds) > MAX_CELLS:
            out.append(("bad-request", f"The test would make more than {MAX_CELLS} pictures."))
    return out


def check(request: dict, source) -> rj.Check:
    s = request["settings"]
    found = problems(request, source)
    n = 0
    if not found and source is not None:
        prompts, seeds = prompts_of(s["prompts"]["value"])
        n = (len(source.items) * len(s["strengths"]) + 1) * len(prompts) * len(seeds)
    return rj.Check(found, vram_mb=0, disk_mb=2 * n + 1)


def options() -> dict:
    """Prompts of earlier tests and the sample prompts of earlier runs (without their flags, on the seeds those set), the
    old trigger word as {trigger}."""
    from .jobs_train import TRIGGER, _swap

    out, seen = [], set()

    def add(name, prompts, seeds, trigger):
        prompts = [{"text": _swap(p["text"], trigger, TRIGGER) if trigger else p["text"], "kind": p["kind"]}
                   for p in prompts if p["text"].strip()]
        value = {"prompts": prompts[:100], "seeds": seeds}
        key = json.dumps(value, sort_keys=True)
        if prompts and key not in seen:
            seen.add(key)
            out.append({"name": name, "value": value})

    def trigger_of(config) -> str:
        cfg = jc.read_yaml(config) if config else None
        return run_trigger(cfg or {})

    try:
        tests = sorted((d for d in jc.tests_root().iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)
    except OSError:
        tests = []
    for d in tests[:200]:
        spec = jc.read_json(d / "spec.json")
        try:
            kinds = spec.get("prompt_kinds") or ["both"] * len(spec["prompts"])
            seeds = [s for s in spec["seeds"] if type(s) is int and 0 <= s < 2 ** 31][:100]
            first = (spec.get("contestants") or [{}])[0].get("config")
            path = Path(first) if first and Path(first).is_absolute() else jc.ROOT / str(first or "")
            add(str(spec.get("name") or d.name)[:200],
                [{"text": t, "kind": k if k in KINDS else "both"} for t, k in zip(spec["prompts"], kinds) if isinstance(t, str)],
                seeds or [1], trigger_of(path if first else None))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    try:
        runs = sorted((d for d in jc.output().iterdir() if d.is_dir() and not d.name.startswith("_")
                       and (d / "config.yaml").is_file()), key=lambda d: (d / "config.yaml").stat().st_mtime, reverse=True)
    except OSError:
        runs = []
    for d in runs[:200]:
        cfg = jc.read_yaml(d / "config.yaml") or {}
        texts = cfg.get("sample_prompts")
        if isinstance(texts, list):
            lines = [sampleprompts.split_line(t) for t in texts if isinstance(t, str)]
            own = [seed for _, seed in lines if seed is not None and seed < 2 ** 31]  # (what prompts_of takes)
            add(f"{d.name} sample prompts", [{"text": t, "kind": "both"} for t in dict.fromkeys(t for t, _ in lines)],
                list(dict.fromkeys(own))[:OWN_SEEDS] or RUN_SEEDS, run_trigger(cfg))
    return {"prompts": out}


def queued(folder: Path) -> Path:
    """A queued status.json without a pid (loratest cmd_new's), under the queue's lock: from now until the test's own
    program writes its state, the WebUI's queue sees a test that is about to run and starts no training."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    jc.write_json(folder / "status.json", {"state": "queued", "test_id": folder.name, "pid": None, "started": now,
                                           "updated": now, "done": 0, "total": 0, "current": None, "eta_s": None,
                                           "reason": None, "error": None})
    return folder


def item_id(save: str, strength: float, prompt: int, seed: int) -> str:
    return f"{save}-s{int(round(strength * 100)):03d}-p{prompt}-{seed}"


class Test:
    def __init__(self, job: rj.Job):
        self.job = job
        self.s = job.settings

    def spec(self, test_id: str = "") -> dict:
        src, s = self.job.source, self.s
        prompts, seeds = prompts_of(s["prompts"]["value"])
        c = src.summary["config"]
        config = src.file(c["file"], c["sha256"])
        refs = pictures(s["references"])
        return {
            "version": 1, "test_id": test_id, "name": f"Workflow {self.job.request['workflow']}",
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "contestants": [{"id": f"c{n + 1}", "label": item.id, "lora": str(src.path(item)), "config": str(config),
                             "run_id": None} for n, item in enumerate(src.items)],
            "soups": [], "prompts": [prompt_of(p["text"], s["trigger"]) for p in prompts],
            "prompt_kinds": [p["kind"] for p in prompts], "seeds": seeds, "strengths": [0.0] + [float(x) for x in s["strengths"]],
            "render": {"width": None, "height": None, "steps": None, "cfg": None, "negative": None},
            "scoring": {"face_refs": refs, "body_refs": refs, "from_contestant": "c1"},
            "devices": ["cuda:0"], "without_once": True}

    def make(self, spec: dict) -> Path:
        """Under the queue's lock: the test's folder with spec.json (made before: it reads every save) and a queued
        status.json (loratest cmd_new's)."""
        while True:
            test_id = f"t{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
            folder = jc.tests_root() / test_id
            if not folder.exists():
                break
        folder.mkdir(parents=True)
        jc.write_json(self.job.work / "test.json", {"test": test_id})
        jc.write_json(folder / "spec.json", {**spec, "test_id": test_id})
        return queued(folder)

    def run(self) -> dict:
        job = self.problems_first()
        mine = jc.read_json(job.work / "test.json") or {}
        folder = jc.tests_root() / str(mine.get("test") or "-")
        if mine.get("test") and (folder / "spec.json").is_file():
            (folder / "STOP").unlink(missing_ok=True)  # (a Stop of an earlier start)
            job.note("The test goes on: the pictures it finished are kept.", "info")
            folder = jc.take_card(job, lambda q: queued(folder), mine=folder.name)
        else:
            spec = self.spec()
            job.progress("Waiting for the card")
            folder = jc.take_card(job, lambda q: self.make(spec))
        return self.test(folder)

    def problems_first(self) -> rj.Job:
        for code, message in problems(self.job.request, self.job.source):
            raise rj.JobError(code, message)
        return self.job

    def test(self, folder: Path) -> dict:
        job = self.job
        p = rj.spawn([jc.python(), "-m", "rulztrainer.loratest", "run", str(folder), "--keep-done"], cwd=str(jc.ROOT))
        try:
            while p.poll() is None:
                job.check_stop()
                st = jc.read_json(folder / "status.json") or {}
                if st.get("state") == "rendering" and st.get("total"):
                    job.progress(f"Testing: {st.get('current') or 'rendering'}", done=int(st.get("done") or 0),
                                 total=int(st["total"]), seconds_left=st.get("eta_s"))
                elif st.get("state") == "scoring":
                    job.progress("Testing: scoring the pictures")
                else:
                    job.progress("Testing: loading the model")
                time.sleep(1.0)
        except rj.Stopped:  # the picture in hand is finished, what is done is kept for Resume
            (folder / "STOP").touch()
            try:
                p.wait(STOP_WAIT)
            except Exception:  # noqa: BLE001 - (it ends with the command all the same)
                p.kill()
            raise
        st = jc.read_json(folder / "status.json") or {}
        if st.get("state") == "refused":
            print(f"lora-test refused: {st.get('reason')}", flush=True)
            raise rj.JobError("failed", "The LoRA test refused these saves; its reason is in the log.")
        if st.get("state") != "done":
            print(f"lora-test ended {st.get('state')} (exit code {p.returncode}): {st.get('error')}", flush=True)
            raise rj.JobError("failed", "The LoRA test failed; the log says why.", retry=True)
        return self.results(folder)

    def results(self, folder: Path) -> dict:
        job, src = self.job, self.job.source
        r = jc.read_json(folder / "results.json")
        if r is None or not r.get("complete"):
            raise rj.JobError("failed", "The LoRA test left no complete results.", retry=True)
        save = {f"c{n + 1}": item.id for n, item in enumerate(src.items)}
        prompts = (jc.read_json(folder / "spec.json") or {}).get("prompts") or []
        cells = r["cells"]
        for n, c in enumerate(cells):
            job.check_stop()
            job.progress("Copying the test pictures", done=n, total=len(cells))
            iid = item_id(save[c["contestant"]], c["strength"], c["prompt"], c["seed"])
            name = f"{iid}.png"
            if iid not in job.finished:
                job.place(name, folder.joinpath(*c["image"].split("/")))
                scores = {k: float(c[k]) for k in ("face", "body", "combined") if c.get(k) is not None}
                job.done(iid, name, save=save[c["contestant"]], strength=float(c["strength"]),
                         prompt=prompts[c["prompt"]], **scores)
        job.progress("Copying the test pictures", done=len(cells), total=len(cells))  # the last line a finished step shows
        w = r.get("winner")
        if not w or w.get("combined") is None:
            job.note("No reference photos were given, so the pictures are not scored and there is no best save.", "info")
            return {"best": None}
        if float(w["strength"]) <= 0:
            job.note("No save made the pictures more alike than the model without a LoRA.", "warning")
            return {"best": None}
        return {"best": {"save": save[w["contestant"]], "strength": float(w["strength"]),
                         "score": max(0.0, min(100.0, float(w["combined"])))}}

