"""Remote render, the instance side (rulzmusic.remoterender + the train.py hook), with fakes only: a fake stage that
writes tiny WAVs and a fake helper that moves round folders the way the PC helper does. No GPU, no network, no ssh."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from fakes import FakeFlowStage  # noqa: F401  (sets up sys.path)
from rulzmusic import probes
from rulzmusic import remoterender as rr
from rulzmusic import train as cli
from test_probes import CLAP_FUNCS, Fakes, ProbeStage, _probe_run, fake_models, songs  # noqa: F401  (fixtures)

RATE = 8000


def write_wav(path: Path, seconds: float = 1.0, rate: int = RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros((int(seconds * rate), 2), dtype=np.float32), rate)


def fingerprint(tensors) -> float:
    return float(sum(float(t.double().sum()) for t in tensors))


class WavStage(ProbeStage):
    """The probe fake stage writing real (tiny) WAVs and recording the adapter it rendered with."""

    sample_rate = RATE

    def render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        out = super().render(nets, prompts, seconds, seed, steps, guidance, out_dir, step)
        self.calls[-1]["weights"] = fingerprint(nets["net"].parameters())
        for r in out:
            write_wav(Path(r["path"]), seconds)
        return out


class FakeHelper:
    """Plays the PC helper inside the instance's job folder: heartbeat, ready.json after prepare/, and for each open
    round what `policy(round_json) -> "done" | "fail" | "hold" | "wait"` says (wait: leave it unclaimed)."""

    def __init__(self, scores=("clap", "memorization", "lyrics", "aesthetics"), policy=None, host="pc", gpu="gpu0",
                 set_seconds=None):
        self.scores = list(scores)
        self.policy = policy or (lambda rj: "done")
        self.host, self.gpu = host, gpu
        self.alive = True
        self.stale = False
        self.set_seconds = set_seconds
        self.root: Path | None = None
        self.seen: list[str] = []
        self.draining = False
        self.ticks = 0

    def tick(self, remote: rr.RemoteRenderer) -> None:
        self.ticks += 1
        root = self.root = remote.root
        if not self.alive or not (root / "run.json").is_file():
            return
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        t = remote.clock() - (100 if self.stale else 0)
        rr.write_json(root / "helper.json", {"run_token": run["run_token"], "host": self.host, "gpu": self.gpu,
                                             "time": t})
        prep = root / "prepare" / "prepare.json"
        if prep.is_file() and not (root / "prepare" / "ready.json").is_file():
            p = json.loads(prep.read_text(encoding="utf-8"))
            ready = {"run_token": p["run_token"], "recipe_hash": p["recipe_hash"], "render_hash": p["render_hash"],
                     "host": self.host, "gpu": self.gpu, "vram_gb": 16, "scores": self.scores, "time": t}
            if self.set_seconds is not None:
                ready["set_seconds"] = self.set_seconds
            rr.write_json(root / "prepare" / "ready.json", ready)
        for state in ("rounds", "claimed"):
            folder = root / state
            for d in sorted(folder.iterdir()) if folder.is_dir() else []:
                if d.name.startswith("."):
                    continue
                rj = json.loads((d / "round.json").read_text(encoding="utf-8"))
                what = self.policy(rj)
                if what == "wait":
                    continue
                if state == "rounds":
                    assert rr.atomic_rename(d, root / "claimed" / d.name)
                    d = root / "claimed" / d.name
                    self.seen.append(d.name)
                if what == "done":
                    self.finish(d, rj)
                elif what == "fail":
                    rr.write_json(d / "error.json", {"error": "CUDA out of memory"})
                    assert rr.atomic_rename(d, root / "failed" / d.name)

    def finish(self, d: Path, rj: dict, rows=None) -> None:
        for p in rj["prompts"]:
            write_wav(d / "out" / f"{p['name']}.wav", rj["seconds"])
        if rj["kind"] == "probe" and self.scores:
            rows = rows if rows is not None else [pc_row(p) for p in rj["prompts"]]
            rr.write_json(d / "out" / "scores.json", rows)
        rr.write_json(d / "done.json", {"seconds": 3.0, "files": [], "host": self.host, "gpu": self.gpu})
        assert rr.atomic_rename(d, d.parent.parent / "done" / d.name)


def pc_row(p: dict, **kw) -> dict:
    row = {"step": 999, "probe": p["probe"], "probe_id": "evil", "seed": p["seed"], "path": "C:/Windows/evil.wav",
           "style_train": 0.5, "style_held_out": None, "prompt_match": 0.25, "from_start": 0.9, "melody": 0.1,
           "melody_track": None, "lyrics": None, "lyrics_track": None, "flagged": False, "wer": None,
           "aesthetics": {"CE": 5.0, "PQ": 7.0}, "transcript": "la", "rendered_on": "pc gpu0"}
    row.update(kw)
    return row


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(rr, "supported_host", lambda: True)
    monkeypatch.setattr(rr, "SERVICE_SECONDS", 0.0)
    monkeypatch.setattr(rr, "POLL_SECONDS", 0.01)


@pytest.fixture
def helper(monkeypatch, linux):
    h = FakeHelper()
    real = rr.RemoteRenderer.poll

    def poll(self):
        h.tick(self)
        return real(self)

    real_wait = rr.RemoteRenderer.wait_for

    def wait_for(self, r, should_stop=lambda: False):
        h.draining = True
        return real_wait(self, r, should_stop)

    monkeypatch.setattr(rr.RemoteRenderer, "poll", poll)
    monkeypatch.setattr(rr.RemoteRenderer, "wait_for", wait_for)
    return h


@pytest.fixture
def submitted(monkeypatch):
    """The adapter fingerprint of every round submitted, by step."""
    seen: dict[int, float] = {}
    real = rr.RemoteRenderer.submit

    def submit(self, kind, step, prompts, state, **kw):
        seen[step] = fingerprint(state.values())
        return real(self, kind, step, prompts, state, **kw)

    monkeypatch.setattr(rr.RemoteRenderer, "submit", submit)
    return seen


def steps_rendered(stage):
    return sorted({c["step"] for c in stage.calls})


def check_sorted(status):
    assert [s["step"] for s in status["probe_summary"]] == sorted(s["step"] for s in status["probe_summary"])
    assert [r["step"] for r in status["scores"]] == sorted(r["step"] for r in status["scores"])
    assert [s["step"] for s in status["samples"]] == sorted(s["step"] for s in status["samples"])


# ---------------------------------------------------------------------------------------------------- whole runs

def test_a_ready_helper_gets_the_middle_sets_and_their_rows_come_back(songs, fake_models, helper, caplog):
    stage = WavStage()
    job = songs / "job"
    (job / "remote_render" / "rounds" / "000001_probe_2").mkdir(parents=True)  # an earlier run's leftovers
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        written, job, status = _probe_run(songs, stage, steps=6)
    assert steps_rendered(stage) == [0, 6]  # step 0 and the final set here, 2 and 4 on the "PC"
    assert sorted(helper.seen) == ["000001_probe_2", "000002_probe_4"]  # the old folder was cleared at the start
    assert status["state"] == "done"
    by = {(r["step"], r["probe"], r["seed"]): r for r in status["scores"]}
    assert len(by) == 4 * 4 * 2 == len(status["scores"])
    assert {r["rendered_on"] for r in status["scores"] if r["step"] in (0, 6)} == {"instance"}
    assert {r["rendered_on"] for r in status["scores"] if r["step"] in (2, 4)} == {"pc gpu0"}
    row = by[(4, "neutral", 42)]
    # the row's step, probe_id and path come from the round, never from the PC
    assert row["path"] == "samples/step-000004/neutral_s42.wav" and row["probe_id"] == "neutral" and row["step"] == 4
    assert (job / row["path"]).is_file()
    assert [s["step"] for s in status["probe_summary"]] == [0, 2, 4, 6]
    assert status["probe_summary"][2]["checkpoint"] == "checkpoints/checkpoint-000004"
    assert len(status["samples"]) == 4 * 8 and written["samples"] and len(written["samples"]) == 32
    check_sorted(status)
    assert not (job / "remote_render").exists()  # deleted after the final drain
    assert "probes now render on pc gpu0" in caplog.text and "probes now render on instance" in caplog.text


def test_prepare_is_written_after_the_first_set_with_the_references(songs, fake_models, helper, monkeypatch):
    seen = {}
    real = rr.RemoteRenderer.write_prepare

    def spy(self, fields, scorer=None):
        real(self, fields, scorer)
        root = self.root / "prepare"
        seen["prepare"] = json.loads((root / "prepare.json").read_text(encoding="utf-8"))
        seen["run"] = json.loads((self.root / "run.json").read_text(encoding="utf-8"))
        seen["refs"] = sorted(p.name for p in root.iterdir())
        seen["calls"] = len(stage.calls)

    monkeypatch.setattr(rr.RemoteRenderer, "write_prepare", spy)
    stage = WavStage()
    _probe_run(songs, stage, steps=4)
    p = seen["prepare"]
    assert seen["calls"] == 2  # after the step-0 set (two seeds), not before
    assert {"refs.npz", "refs.json", "prepare.json"} <= set(seen["refs"])
    assert p["protocol"] == rr.PROTOCOL and p["run_token"] == seen["run"]["run_token"]
    assert p["recipe_hash"] == seen["run"]["recipe_hash"] == rr.recipe_hash(p["model"], p["samples"], p["probes"])
    assert p["env"] == {"gpu": "", "torch": str(torch.__version__)}
    without_env = {k: v for k, v in p.items() if k != "env"}
    assert rr.recipe_hash(without_env["model"], without_env["samples"], without_env["probes"]) == p["recipe_hash"]
    assert p["render_hash"] == rr.render_hash("fake") and p["sample_rate"] == RATE
    assert p["model"]["variant"] == "v1" and "files" not in p
    assert p["samples"] == {"seconds": 1.0, "steps": 50, "guidance": 7.0, "seed": 42}
    assert p["probes"]["seeds"] == [42, 7] and p["probes"]["held_out"] == ["s2.wav"]
    assert [q["name"] for q in p["probes"]["prompts"]] == ["in_style", "instrumental", "neutral", "held_out_1"]


def test_plain_sample_sets_are_delegated_too(songs, fake_models, helper):
    stage = WavStage()
    job = songs / "job"
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(songs / "data"), "output_dir": str(job), "name": "t",
        "train": {"steps": 6, "lr": 3e-3, "seed": 1, "timestep_mode": "uniform"},
        "samples": {"every": 2, "seconds": 1.0, "prompts": [{"name": "my song", "caption": "c", "lyrics": "l"}]}})
    import types
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    status = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert steps_rendered(stage) == [0, 6]
    assert [s["step"] for s in status["samples"]] == [0, 2, 4, 6]
    assert status["samples"][1]["path"] == "samples/step-000002/my_song.wav"  # the stage's own file-name rule
    assert (job / "samples" / "step-000002" / "my_song.wav").is_file() and "scores" not in status


def test_without_a_helper_nothing_changes_and_the_folder_goes(songs, fake_models, linux):
    stage = WavStage()
    _, job, status = _probe_run(songs, stage, steps=4)
    assert steps_rendered(stage) == [0, 2, 4] and status["state"] == "done"
    assert {r["rendered_on"] for r in status["scores"]} == {"instance"}
    assert not (job / "remote_render").exists()


def test_remote_render_off_or_a_windows_host_publishes_nothing(songs, fake_models, monkeypatch):
    created = []
    monkeypatch.setattr(rr.RemoteRenderer, "start_run", lambda self, *a: created.append(1))
    monkeypatch.setattr(rr, "supported_host", lambda: False)  # as on the user's own Windows PC
    _probe_run(songs, WavStage(), steps=2)
    assert not created and not (songs / "job" / "remote_render").exists()
    monkeypatch.setattr(rr, "supported_host", lambda: True)
    job = songs / "job2"
    (job / "remote_render").mkdir(parents=True)
    _probe_run(songs, WavStage(), steps=2, name="job2", extra={"remote_render": "off"})
    assert not created and not (job / "remote_render").exists()
    with pytest.raises(ValueError, match="remote_render"):
        cli.RunConfig.from_dict({"family": "f", "dataset": "d", "output_dir": "o", "remote_render": "yes"})


def test_a_run_on_its_own_model_files_keeps_every_set_here(songs, fake_models, linux, monkeypatch, caplog):
    # the PC loads the model from family and variant only, so it would render a different model
    created = []
    monkeypatch.setattr(rr.RemoteRenderer, "start_run", lambda self, *a: created.append(1))
    job = songs / "job"
    (job / "remote_render").mkdir(parents=True)  # a leftover from an earlier run goes too
    with caplog.at_level("INFO"):
        _probe_run(songs, WavStage(), steps=2, extra={"model": {"dit_dir": "/workspace/my_dit"}})
    assert not created and not (job / "remote_render").exists()
    assert "own model files (dit_dir)" in caplog.text


def test_a_helper_that_cannot_score_gets_its_songs_scored_here(songs, fake_models, helper):
    helper.scores = []
    stage = WavStage()
    _, job, status = _probe_run(songs, stage, steps=4)
    assert steps_rendered(stage) == [0, 4]
    rows = [r for r in status["scores"] if r["step"] == 2]
    assert len(rows) == 8 and {r["rendered_on"] for r in rows} == {"pc gpu0"}
    assert all(r["style_train"] is not None for r in rows)  # scored by the instance's own scorer
    assert [s["step"] for s in status["probe_summary"]] == [0, 2, 4]


def test_scores_arriving_out_of_order_keep_the_summaries_sorted(songs, fake_models, helper):
    helper.policy = lambda rj: "done" if rj["step"] == 4 or helper.draining else "hold"
    stage = WavStage()
    _, job, status = _probe_run(songs, stage, steps=6)
    assert steps_rendered(stage) == [0, 6]
    assert [s["step"] for s in status["probe_summary"]] == [0, 2, 4, 6]
    check_sorted(status)
    assert {r["rendered_on"] for r in status["scores"] if r["step"] == 2} == {"pc gpu0"}


def test_a_failed_round_renders_here_from_its_own_weights_and_two_misses_end_delegation(songs, fake_models, helper,
                                                                                        submitted, caplog):
    helper.policy = lambda rj: "fail"
    stage = WavStage()
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        _, job, status = _probe_run(songs, stage, steps=10)
    assert sorted(submitted) == [2, 4]  # two misses: 6 and 8 never go
    assert steps_rendered(stage) == [0, 2, 4, 6, 8, 10]
    for step in (2, 4):  # the fallback rendered the weights the round was sent with, not the live ones
        calls = [c for c in stage.calls if c["step"] == step]
        assert calls and all(c["weights"] == pytest.approx(submitted[step], abs=1e-6) for c in calls)
    assert {r["rendered_on"] for r in status["scores"]} == {"instance"}
    assert caplog.text.count("every set renders on the instance for the rest of the run") == 1
    assert "CUDA out of memory" in caplog.text
    check_sorted(status)
    assert not (job / "remote_render").exists()


def test_a_stale_helper_round_is_taken_back_and_rendered_in_eval_mode(songs, fake_models, helper, submitted):
    def policy(rj):
        helper.stale = True  # the PC went to sleep right after claiming
        return "hold"

    helper.policy = policy
    stage = WavStage()
    _, job, status = _probe_run(songs, stage, steps=6)
    assert sorted(submitted) == [2]
    calls = [c for c in stage.calls if c["step"] == 2]
    assert calls and all(c["weights"] == pytest.approx(submitted[2], abs=1e-6) for c in calls)
    renders = [r for r in stage.renders if r[0] == 2]
    assert renders and all(training is False and grad is False for _, training, grad, *_ in renders)
    later = [c for c in stage.calls if c["step"] == 4][0]["weights"]
    assert later != pytest.approx(submitted[2], abs=1e-9)  # training went on from the live weights
    assert steps_rendered(stage) == [0, 2, 4, 6] and status["state"] == "done"


def test_two_rounds_out_and_a_new_set_due_take_the_oldest_back(songs, fake_models, helper, submitted, monkeypatch,
                                                               caplog):
    monkeypatch.setattr(rr, "MIN_WAIT", 0.3)
    helper.policy = lambda rj: "hold"  # a fresh helper that never finishes
    stage = WavStage()
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        _, job, status = _probe_run(songs, stage, steps=8)
    assert sorted(submitted) == [2, 4, 6]  # 6 went after 2 was taken back
    assert "a new set was due with 2 rounds still out" in caplog.text
    order = [c["step"] for c in stage.calls]
    assert order.index(2) < order.index(4) < order.index(6) < order.index(8)  # 2 at step 6, then the drain
    assert steps_rendered(stage) == [0, 2, 4, 6, 8]
    for step in (2, 4, 6):
        assert all(c["weights"] == pytest.approx(submitted[step], abs=1e-6) for c in stage.calls if c["step"] == step)
    assert "within" in caplog.text  # the drain gave up waiting
    check_sorted(status)


def test_stop_abandons_rounds_without_rendering_them(songs, fake_models, helper, submitted):
    def policy(rj):
        if rj["step"] == 4:
            (songs / "job" / "STOP").write_text("", encoding="utf-8")
        return "hold"

    helper.policy = policy
    stage = WavStage()
    _, job, status = _probe_run(songs, stage, steps=8)
    assert sorted(submitted) == [2, 4]
    assert steps_rendered(stage) == [0] and status["state"] == "stopped"
    assert not (job / "remote_render").exists()
    assert {r["step"] for r in status["scores"]} == {0}


def test_a_pc_slower_than_the_sets_keeps_them_here(songs, fake_models, helper, submitted):
    helper.set_seconds = {"probe": 1e6, "sample": 1e6}
    stage = WavStage()
    _probe_run(songs, stage, steps=6)
    assert submitted == {} and steps_rendered(stage) == [0, 2, 4, 6]


def test_races_are_not_excluded(songs, fake_models, helper, submitted):
    # a race runs ordinary rulzmusic.train processes: a run config with nothing special delegates
    _probe_run(songs, WavStage(), steps=4, extra={"name": "race_a"})
    assert sorted(submitted) == [2]


# ---------------------------------------------------------------------------------------------------- the round folder

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def make_remote(tmp_path, clock=None, scores=True):
    clock = clock or Clock()
    remote = rr.RemoteRenderer(tmp_path / "job", "fake", sample_rate=RATE, clock=clock, sleep=clock.sleep)
    remote.start_run("job", {"variant": "v1"}, {"seconds": 1.0, "steps": 4, "guidance": 1.0, "seed": 1}, None)
    remote.write_prepare({"model": {"variant": "v1"}})
    remote.wanted_scores = ["clap"]
    remote.tracks = ["s0.wav"]
    ready = {"run_token": remote.run_token, "recipe_hash": remote.recipe, "render_hash": remote.render,
             "host": "pc", "gpu": "g", "scores": ["clap"] if scores else [], "time": clock()}
    rr.write_json(remote.root / "prepare" / "ready.json", ready)
    beat(remote)
    return remote, clock


def beat(remote, age=0.0):
    rr.write_json(remote.root / "helper.json", {"run_token": remote.run_token, "time": remote.clock() - age})


PROMPTS = [{"name": "neutral_s1", "caption": "c", "lyrics": "", "probe": "neutral", "id": "neutral", "seed": 1,
            "own": None},
           {"name": "in_style_s1", "caption": "c", "lyrics": "", "probe": "in_style", "id": "in_style", "seed": 1,
            "own": None}]


def submit(remote, step=2, kind="probe", state=None):
    remote.note_own(kind, 5.0)
    return remote.submit(kind, step, [dict(p) for p in PROMPTS], state or {"net.w": torch.ones(2)}, seconds=1.0,
                         steps=4, guidance=1.0, seed=1)


def claim_and_upload(remote, r, rows=None, wav=None):
    root = remote.root
    assert rr.atomic_rename(root / "rounds" / r.name, root / "claimed" / r.name)
    d = root / "claimed" / r.name
    for p in r.prompts:
        (wav or write_wav)(d / "out" / f"{p['name']}.wav")
    rr.write_json(d / "out" / "scores.json", rows if rows is not None else [pc_row(p) for p in r.prompts])
    rr.write_json(d / "done.json", {"seconds": 2.0, "host": "pc", "gpu": "g"})
    return d


def test_delegation_needs_prepare_ready_fresh_and_a_timed_kind(tmp_path):
    clock = Clock()
    remote = rr.RemoteRenderer(tmp_path / "job", "fake", sample_rate=RATE, clock=clock, sleep=clock.sleep)
    remote.start_run("job", {}, {"seconds": 1.0}, None)
    assert not remote.can_delegate("probe")  # no prepare/
    remote.write_prepare({})
    assert not remote.can_delegate("probe")  # no ready.json
    ready = {"run_token": remote.run_token, "recipe_hash": remote.recipe, "render_hash": remote.render, "time": 1}
    rr.write_json(remote.root / "prepare" / "ready.json", {**ready, "run_token": "other"})
    beat(remote)
    assert not remote.can_delegate("probe")  # another run's ready file
    rr.write_json(remote.root / "prepare" / "ready.json", {**ready, "time": 2})
    assert not remote.can_delegate("probe")  # the instance has not timed a probe set yet
    remote.note_own("probe", 30.0)
    assert remote.can_delegate("probe")
    beat(remote, age=31)
    assert not remote.can_delegate("probe")  # stale heartbeat
    beat(remote)
    rr.write_json(remote.root / "prepare" / "ready.json", {**ready, "time": 3, "kinds": ["sample"]})
    assert not remote.can_delegate("probe")
    rr.write_json(remote.root / "prepare" / "ready.json", {**ready, "time": 4, "set_seconds": {"probe": 100}})
    remote.note_set("probe")
    clock.t += 60
    remote.note_set("probe")
    assert not remote.can_delegate("probe")  # the PC needs 100 s, sets come every 60 s
    beat(remote)
    rr.write_json(remote.root / "helper.json", {"run_token": remote.run_token, "time": clock(),
                                                "set_seconds": {"probe": 50}})
    assert remote.can_delegate("probe")  # helper.json's measured seconds win over the self-check's
    remote.off_reason = "two misses"
    assert not remote.can_delegate("probe")


def test_round_is_published_whole_with_its_state_and_names(tmp_path):
    remote, _ = make_remote(tmp_path)
    state = {"net.0.weight": torch.arange(6.0).view(2, 3)}
    r = submit(remote, state=state)
    d = remote.root / "rounds" / r.name
    assert r.name == "000001_probe_2" and rr.parse_round_name(r.name) == (1, "probe", 2)
    rj = json.loads((d / "round.json").read_text(encoding="utf-8"))
    assert rj["prompts"][0]["name"] == "neutral_s1" and rj["kind"] == "probe" and rj["step"] == 2
    assert rj["run_token"] == remote.run_token and rj["deadline_s"] >= rr.MIN_WAIT
    back = rr.state_from_bytes((d / rr.LORA_NAME).read_bytes())
    assert torch.equal(back["net.0.weight"], state["net.0.weight"])
    assert not [p for p in (remote.root / "rounds").iterdir() if p.name.startswith(".tmp")]
    with pytest.raises(rr.RemoteRenderError):
        remote.submit("probe", 4, [{**PROMPTS[0], "name": "CON"}], state, seconds=1, steps=1, guidance=1, seed=1)


def test_done_round_is_taken_with_checked_rows_and_paths_from_the_round(tmp_path):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    d = claim_and_upload(remote, r)
    assert rr.atomic_rename(d, remote.root / "done" / r.name)
    assert remote.due(force=True) == [(r, "done")]
    got = remote.settle(r, "done")
    assert got is not None and got.label == "pc g" and remote.misses == 0
    assert [s["name"] for s in got.samples] == ["neutral_s1", "in_style_s1"]
    assert Path(got.samples[0]["path"]) == tmp_path / "job" / "samples" / "step-000002" / "neutral_s1.wav"
    assert Path(got.samples[0]["path"]).is_file() and got.samples[0]["seconds"] == 1.0
    assert [x["path"] for x in got.rows] == ["samples/step-000002/neutral_s1.wav", "samples/step-000002/in_style_s1.wav"]
    assert all(x["step"] == 2 and x["probe_id"] == x["probe"] for x in got.rows)
    assert not (remote.root / "done" / r.name).exists() and remote.rounds == []


@pytest.mark.parametrize("bad", [
    lambda rows: rows[:1],  # a song without its row
    lambda rows: [rows[0], rows[0]],  # two rows for one song
    lambda rows: [{**rows[0], "probe": "custom_x"}, rows[1]],  # a probe that is not in the round
    lambda rows: [{**rows[0], "seed": 99}, rows[1]],  # a seed that is not in the round
    lambda rows: [{**rows[0], "style_train": float("nan")}, rows[1]],
    lambda rows: [{**rows[0], "wer": float("inf")}, rows[1]],
    lambda rows: [{**rows[0], "melody": "0.5"}, rows[1]],
    lambda rows: [{**rows[0], "melody_track": "../../secret.wav"}, rows[1]],
    lambda rows: [{**rows[0], "aesthetics": {"PQ": float("nan")}}, rows[1]],
    lambda rows: [{**rows[0], "flagged": "yes"}, rows[1]],
    lambda rows: {"rows": rows},
])
def test_bad_score_rows_make_the_round_a_miss(tmp_path, bad):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    d = claim_and_upload(remote, r, rows=bad([pc_row(p) for p in PROMPTS]))
    assert rr.atomic_rename(d, remote.root / "done" / r.name)
    assert remote.settle(r, "done") is None and remote.misses == 1
    assert not (tmp_path / "job" / "samples").exists()  # nothing was moved
    assert not (remote.root / "done" / r.name).exists()


def test_rows_drop_unknown_fields_and_keep_a_short_label():
    rows = rr.check_rows([pc_row(PROMPTS[1], extra="x", transcript="t" * 1000, rendered_on="\x00bad"),
                          pc_row(PROMPTS[0], melody_track="s0.wav")], PROMPTS, 2,
                         {"neutral_s1": "a.wav", "in_style_s1": "b.wav"}, ["s0.wav"], "pc g")
    assert [r["probe"] for r in rows] == ["neutral", "in_style"]  # the round's order
    assert "extra" not in rows[1] and len(rows[1]["transcript"]) == rr.MAX_TRANSCRIPT
    assert rows[1]["rendered_on"] == "pc g" and rows[0]["melody_track"] == "s0.wav"
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows


@pytest.mark.parametrize("wav", [
    lambda p: write_wav(p, rate=RATE * 2),  # wrong rate
    lambda p: write_wav(p, seconds=1.5),  # 50% too long
    lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"RIFF fake")),  # not a WAV
    lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"\0" * (2 * 1024 * 1024))),  # too large
    lambda p: p.mkdir(parents=True),  # a folder
])
def test_bad_wavs_make_the_round_a_miss(tmp_path, wav):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    d = claim_and_upload(remote, r)
    target = d / "out" / "in_style_s1.wav"
    if target.is_file():
        target.unlink()
    wav(target)
    assert rr.atomic_rename(d, remote.root / "done" / r.name)
    assert remote.settle(r, "done") is None and remote.misses == 1
    assert not (tmp_path / "job" / "samples").exists()


def test_failed_round_is_a_miss_with_the_reason(tmp_path, caplog):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    assert rr.atomic_rename(remote.root / "rounds" / r.name, remote.root / "claimed" / r.name)
    rr.write_json(remote.root / "claimed" / r.name / "error.json", {"error": "Traceback\nRuntimeError: boom"})
    assert rr.atomic_rename(remote.root / "claimed" / r.name, remote.root / "failed" / r.name)
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        assert remote.due(force=True) == [(r, "failed")]
        assert remote.settle(r, "failed") is None
    assert "RuntimeError: boom" in caplog.text and not (remote.root / "failed" / r.name).exists()


def test_late_done_after_abandon_is_ignored(tmp_path):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    d = claim_and_upload(remote, r)
    assert remote.reclaim(r) == "abandoned"  # the trainer's rename won
    assert not rr.atomic_rename(d, remote.root / "done" / r.name)  # the helper's late done fails
    assert remote.settle(r, "abandoned") is None and remote.misses == 1
    assert not (tmp_path / "job" / "samples").exists() and not (remote.root / "abandoned" / r.name).exists()


def test_done_winning_over_abandon_is_taken(tmp_path, monkeypatch):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    d = claim_and_upload(remote, r)
    real = rr.atomic_rename

    def racing(src, dst):
        if Path(src) == d and Path(dst).parent.name == "abandoned":
            assert real(d, remote.root / "done" / r.name)  # the helper's rename lands first
        return real(src, dst)

    monkeypatch.setattr(rr, "atomic_rename", racing)
    assert remote.reclaim(r) == "done"
    got = remote.settle(r, "done")
    assert got is not None and len(got.rows) == 2 and remote.misses == 0


def test_an_unclaimed_round_is_taken_back_from_rounds(tmp_path):
    remote, _ = make_remote(tmp_path)
    r = submit(remote)
    beat(remote, age=60)
    assert remote.due(force=True) == [(r, "abandoned")]
    assert (remote.root / "abandoned" / r.name).is_dir()  # until settle
    remote.settle(r, "abandoned")
    assert not (remote.root / "abandoned" / r.name).exists()


def test_service_is_throttled(tmp_path, monkeypatch):
    remote, clock = make_remote(tmp_path)
    r = submit(remote)
    calls = []
    real = remote.check
    monkeypatch.setattr(remote, "check", lambda x: calls.append(1) or real(x))
    remote.due()
    remote.due()
    clock.t += rr.SERVICE_SECONDS
    remote.due()
    assert len(calls) == 2 and remote.rounds == [r]


def test_drain_waits_while_fresh_then_takes_back(tmp_path):
    remote, clock = make_remote(tmp_path)
    r = submit(remote)

    def sleep(s):
        clock.t += s
        beat(remote)  # the helper stays fresh but never finishes

    remote.sleep = sleep
    assert remote.wait_for(r) == "abandoned"
    assert clock.t - 1000 >= rr.MIN_WAIT and "at the end of the run" in r.why
    # a round that comes in during the drain is taken
    r2 = submit(remote, step=4)
    d = claim_and_upload(remote, r2)
    assert rr.atomic_rename(d, remote.root / "done" / r2.name)
    assert remote.wait_for(r2) == "done" and remote.settle(r2, "done") is not None
    # STOP during the drain: the round is left for abandon_all, not rendered
    r3 = submit(remote, step=6)
    assert remote.wait_for(r3, lambda: True) == "stopped"
    assert remote.abandon_all() == [] and not (remote.root / "abandoned" / r3.name).exists()


def test_abandon_all_takes_a_finished_round_as_it_is(tmp_path):
    remote, _ = make_remote(tmp_path)
    r1 = submit(remote, step=2)
    r2 = submit(remote, step=4)
    d = claim_and_upload(remote, r1)
    assert rr.atomic_rename(d, remote.root / "done" / r1.name)
    got = remote.abandon_all()
    assert [x[0] for x in got] == [r1] and remote.rounds == []
    assert not any((remote.root / s / r2.name).exists() for s in rr.SUBDIRS)


def test_two_misses_end_delegation(tmp_path, caplog):
    remote, _ = make_remote(tmp_path)
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        for step in (2, 4):
            r = submit(remote, step=step)
            remote.settle(r, remote.reclaim(r))
    assert remote.off_reason and not remote.can_delegate("probe")
    assert caplog.text.count("for the rest of the run") == 1


def test_a_success_resets_the_miss_count(tmp_path):
    remote, _ = make_remote(tmp_path)
    r = submit(remote, step=2)
    remote.settle(r, remote.reclaim(r))
    r = submit(remote, step=4)
    assert rr.atomic_rename(claim_and_upload(remote, r), remote.root / "done" / r.name)
    assert remote.settle(r, "done") is not None and remote.misses == 0


def test_start_clears_the_folder_and_close_deletes_it(tmp_path):
    clock = Clock()
    remote = rr.RemoteRenderer(tmp_path / "job", "fake", clock=clock)
    (remote.root / "done" / "000009_probe_9").mkdir(parents=True)
    token = remote.start_run("job", {}, {}, None)
    assert not (remote.root / "done" / "000009_probe_9").exists()
    run = json.loads((remote.root / "run.json").read_text(encoding="utf-8"))
    assert run["run_token"] == token and run["job"] == "job" and run["family"] == "fake"
    remote.close()
    assert not remote.root.exists()


def test_the_instance_tree_listing_skips_remote_render(tmp_path):
    import rulz_agent

    job = tmp_path / "output" / "job"
    (job / "remote_render" / "rounds" / "x").mkdir(parents=True)
    (job / "remote_render" / "rounds" / "x" / "lora.pt").write_bytes(b"x" * 10)
    (job / "status.json").write_text("{}", encoding="utf-8")
    assert [e["path"] for e in rulz_agent.tree_listing(job)] == ["job/status.json"]


# ---------------------------------------------------------------------------------------------------- the adapter swap

def test_swap_renders_saved_weights_and_restores_bit_exact_without_touching_the_optimizer():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    net[0].requires_grad_(False)  # a frozen base: not part of the adapter state
    nets = {"net": net}
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.1)
    net(torch.randn(3, 4)).sum().backward()
    opt.step()
    saved = rr.adapter_state(nets)
    assert set(saved) == {"net.1.weight", "net.1.bias"} and all(t.device.type == "cpu" for t in saved.values())
    net(torch.randn(3, 4)).sum().backward()
    opt.step()  # training moved on
    live = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt_before = {k: {n: t.clone() if torch.is_tensor(t) else t for n, t in s.items()}
                  for k, s in opt.state_dict()["state"].items()}
    ids = [id(p) for p in net.parameters()]
    with rr.swapped_adapter(nets, saved):
        assert torch.equal(net[1].weight, saved["net.1.weight"]) and torch.equal(net[1].bias, saved["net.1.bias"])
        assert torch.equal(net[0].weight, live["0.weight"])
    for k, v in net.state_dict().items():
        assert torch.equal(v, live[k])  # bit for bit
    assert [id(p) for p in net.parameters()] == ids  # the same tensors the optimizer holds
    after = opt.state_dict()["state"]
    for k, s in opt_before.items():
        for n, t in s.items():
            assert torch.equal(after[k][n], t) if torch.is_tensor(t) else after[k][n] == t
    with pytest.raises(RuntimeError):  # restored even when the render fails
        with rr.swapped_adapter(nets, saved):
            raise RuntimeError("render failed")
    assert torch.equal(net[1].weight, live["1.weight"])
    with pytest.raises(ValueError):
        rr.load_adapter_state(nets, {"net.1.weight": saved["net.1.weight"]})


@pytest.mark.parametrize("adapter,dora", [("lora", True), ("lokr", True)])
def test_adapter_state_is_every_acestep_adapter_tensor(adapter, dora):
    from test_acestep15_adapters import make_stage

    stage = make_stage(adapter, dora)
    nets = stage.load_trainable(None)
    state = rr.adapter_state(nets)
    want = {id(p) for m in stage.injected.values() for p in m.adapter_params().values() if p.numel()}
    from rulzmusic.core.loop import trainable_parameters

    assert {id(p) for p in trainable_parameters(nets).values()} == want
    assert any(k.endswith("dora_scale") for k in state)
    assert state_bytes_round_trip(state)


def test_adapter_state_is_every_stable_audio_adapter_tensor():
    from test_stableaudio3 import make_stage

    stage, _, _ = make_stage("dora-rows", medium=True)
    nets = stage.load_trainable({})
    state = rr.adapter_state(nets)
    assert state and {k.rsplit(".", 1)[-1] for k in state} <= {"lora_A", "lora_B", "magnitude"}
    assert any(k.endswith("magnitude") for k in state)
    assert state_bytes_round_trip(state)


def state_bytes_round_trip(state) -> bool:
    back = rr.state_from_bytes(rr.state_to_bytes(state))
    return set(back) == set(state) and all(torch.equal(back[k], state[k]) for k in state)


def test_state_from_bytes_refuses_pickled_objects():
    import pickle

    with pytest.raises(Exception):
        rr.state_from_bytes(pickle.dumps({"x": object()}))
    with pytest.raises(ValueError):
        rr.state_from_bytes(rr.state_to_bytes({"x": 1}))


# ---------------------------------------------------------------------------------------------------- shared pieces

def test_stage_names_follow_the_stage_rule_and_names_are_checked():
    assert rr.stage_names(["my song", "my song", "a/b", "..", "ok_s1"]) == ["my_song", "my_song_2", "a_b", "prompt",
                                                                            "ok_s1"]
    assert rr.safe_name("neutral_s42") and not rr.safe_name("CON") and not rr.safe_name("a:b")
    assert not rr.safe_name("../x") and not rr.safe_name("") and not rr.safe_name("x" * 121)


def test_recipe_hash_ignores_this_machines_folders():
    a = rr.recipe_hash({"variant": "base", "rank": 8, "dit_dir": "/workspace/x", "hf_cache_dir": "/h"},
                       {"seconds": 30, "steps": 50, "guidance": 7, "seed": 42}, None)
    b = rr.recipe_hash({"rank": 8, "variant": "base"}, {"seconds": 30, "steps": 50, "guidance": 7, "seed": 42,
                                                        "prompts": []}, None)
    assert a == b and len(a) == 16
    assert a != rr.recipe_hash({"rank": 16, "variant": "base"}, {"seconds": 30, "steps": 50, "guidance": 7, "seed": 42},
                               None)
    assert a != rr.recipe_hash({"rank": 8, "variant": "base"}, {"seconds": 30, "steps": 50, "guidance": 7, "seed": 42},
                               {"seeds": [1], "scores": [], "neutral": "n", "held_out": []})


def test_render_hash_covers_the_family_scores_and_skips_caches(tmp_path, monkeypatch):
    names = [p.relative_to(rr.PACKAGE).as_posix() for p in rr.render_sources("acestep15")]
    assert "families/acestep15/stage.py" in names and "common/lora.py" in names and "probes.py" in names
    assert any(n.startswith("families/acestep15/vendor/") for n in names)
    assert any(n.startswith("scores/") for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert not any(n.startswith("families/stableaudio3") for n in names)
    assert names == sorted(names)
    assert rr.render_hash("acestep15") != rr.render_hash("stableaudio3")
    with pytest.raises(ValueError):
        rr.render_sources("../x")
    # CRLF and LF checkouts hash the same
    hashes = {}
    for eol, name in ((b"\n", "lf"), (b"\r\n", "crlf")):
        pkg = tmp_path / name
        (pkg / "common").mkdir(parents=True)
        (pkg / "common" / "lora.py").write_bytes(b"a = 1" + eol + b"b = 2" + eol)
        monkeypatch.setattr(rr, "PACKAGE", pkg)
        hashes[name] = rr.render_hash("fake")
    assert hashes["lf"] == hashes["crlf"]


def test_check_wav_accepts_a_good_song(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(p, seconds=1.05)
    assert rr.check_wav(p, RATE, 1.0) == 1.05
    with pytest.raises(rr.RemoteRenderError):
        rr.check_wav(tmp_path / "missing.wav", RATE, 1.0)


# ---------------------------------------------------------------------------------------------------- references

def test_references_round_trip_without_the_dataset(tmp_path):
    fakes = Fakes()
    scorer = fakes.scorer(tmp_path)
    scorer.prompts = [{"name": "neutral", "id": "neutral", "caption": "c", "lyrics": "[Instrumental]", "own": None}]
    scorer.baseline = {"neutral": {"1": {"vector": [1.0, 0.0, 0.0, 0.0], "wer": None, "style_train": 0.5}}}
    out = tmp_path / "refs"
    meta = scorer.export_references(out)
    assert scorer.refs_ready and meta["held"] == ["s2.wav"] and meta["train_vectors"] == 3
    with np.load(out / "refs.npz", allow_pickle=False) as z:
        assert sorted(z.files) == ["held_0", "track_0", "track_1", "track_2", "train_vectors"]
    other = probes.Scorer.from_references(out, scorer.settings, factories=fakes.factories,
                                          memorization=fakes.memorization, clap_module=CLAP_FUNCS,
                                          load_audio=fakes.world.load_audio)
    assert other.refs_ready and other.train_rels == scorer.train_rels and other.held_out == scorer.held_out
    assert all(np.array_equal(a, b) for a, b in zip(other.train_vectors, scorer.train_vectors))
    assert other.held_vectors.keys() == scorer.held_vectors.keys()
    assert all(np.array_equal(other.tracks[k], v) for k, v in scorer.tracks.items())
    assert other.lyrics == scorer.lyrics and other.baseline == scorer.baseline and other.prompts == scorer.prompts
    # the dataset is gone: the copy scores the same as the original
    import shutil

    renders = [{"probe": "neutral", "id": "neutral", "seed": 1,
                "path": str(tmp_path / "run" / "samples" / "step-000002" / "neutral_s1.wav"), "caption": "c",
                "lyrics": "[Instrumental]", "own": None}]
    want = scorer.score_set(2, renders)
    shutil.rmtree(tmp_path / "data")
    got = other.score_set(2, renders)
    assert got == want and math.isfinite(got[0]["style_train"])


def test_references_keep_broken_scores_and_refuse_bad_files(tmp_path):
    fakes = Fakes()
    scorer = fakes.scorer(tmp_path)
    scorer.broken.add("aesthetics")
    out = tmp_path / "refs"
    scorer.export_references(out)
    other = probes.Scorer.from_references(out, scorer.settings, factories=fakes.factories)
    assert other.broken == {"aesthetics"}
    meta = json.loads((out / "refs.json").read_text(encoding="utf-8"))
    (out / "refs.json").write_text(json.dumps({**meta, "held": ["a", "b"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        probes.Scorer.from_references(out, scorer.settings)
    (out / "refs.json").write_text(json.dumps(meta), encoding="utf-8")
    with open(out / "refs.npz", "wb") as f:  # an object array is refused (allow_pickle=False)
        np.savez(f, train_vectors=np.array([[object()]], dtype=object), held_0=np.zeros(4), track_0=np.zeros(4),
                 track_1=np.zeros(4), track_2=np.zeros(4))
    with pytest.raises(ValueError):
        probes.Scorer.from_references(out, scorer.settings)


# ---------------------------------------------------------------------------------------------------- review fixes

def test_a_score_too_large_for_a_float_is_refused_not_raised():
    assert rr._number(10 ** 400) is None and rr._number(2.5) == 2.5 and rr._number(True) is None


def test_an_error_in_the_remote_part_never_ends_the_run(songs, fake_models, helper, monkeypatch, caplog):
    def full_disk(self, *a, **kw):
        raise RuntimeError("No space left on device")

    monkeypatch.setattr(rr.RemoteRenderer, "submit", full_disk)
    stage = WavStage()
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        _, job, status = _probe_run(songs, stage, steps=6)
    assert status["state"] == "done" and steps_rendered(stage) == [0, 2, 4, 6]  # every set rendered here
    assert "handing a set to the helper failed; every set renders here" in caplog.text
    assert not (job / "remote_render").exists()


def test_refs_npz_must_be_stored_and_honest(tmp_path):
    import zipfile

    good = tmp_path / "good.npz"
    np.savez(good, a=np.zeros((4, 3), np.float32))
    probes._check_npz(good)  # what export_references writes passes
    packed = tmp_path / "packed.npz"
    np.savez_compressed(packed, a=np.zeros((4, 3), np.float32))
    with pytest.raises(ValueError, match="compressed"):
        probes._check_npz(packed)
    # a header that claims a huge shape over a few bytes of data
    lying = tmp_path / "lying.npz"
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': (100000, 100000), }"
    header += " " * (63 - (len(header) + 10) % 64) + "\n"
    blob = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode("latin1") + b"\x00" * 16
    with zipfile.ZipFile(lying, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("a.npy", blob)
    with pytest.raises(ValueError, match="claims more"):
        probes._check_npz(lying)


def test_a_failed_restore_ends_the_run_instead_of_training_on(monkeypatch):
    # review fix: half-restored live weights must never train on; no `except Exception` may swallow it
    net = torch.nn.Linear(2, 2)
    nets = {"net": net}
    saved = rr.adapter_state(nets)
    real_copy = torch.Tensor.copy_
    calls = []

    def flaky_copy(self, src, *a, **kw):
        calls.append(1)
        if len(calls) > len(saved):  # the swap-in works, the restore fails
            raise RuntimeError("CUDA error: an illegal memory access")
        return real_copy(self, src, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "copy_", flaky_copy)
    with pytest.raises(rr.AdapterRestoreError):
        try:
            with rr.swapped_adapter(nets, saved):
                pass
        except Exception:  # what remote render's guard does
            pytest.fail("the restore failure was an ordinary Exception")
    assert not issubclass(rr.AdapterRestoreError, Exception)


def test_a_stop_inside_the_remote_part_is_not_swallowed(songs, fake_models, helper, monkeypatch, caplog):
    # review fix: the guard re-raises a STOP; the run's own handler ends it as stopped, training does not go on
    def stop(self, *a, **kw):
        raise cli.StopRequested("stopped while handing a set over")

    monkeypatch.setattr(rr.RemoteRenderer, "submit", stop)
    stage = WavStage()
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        _, job, status = _probe_run(songs, stage, steps=6)
    assert status["state"] == "stopped" and steps_rendered(stage) == [0]
    assert "failed; every set renders here" not in caplog.text
