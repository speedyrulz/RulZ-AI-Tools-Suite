"""The seam of remote render (M7 part 3): the REAL instance side (rulzmusic/remoterender.py RemoteRenderer), the REAL
bridge (scripts/vast/rulz_render_bridge.py, in a subprocess started with the helper's own bootstrap) and the REAL PC
helper (rulzmusic/renderhelper.py Helper), wired together in a tmp install folder. Only the GPU work is faked: the
Renderer (it writes real WAV files and score rows shaped like the real Renderer.score output), the PC settings, the GPU
release and the heartbeat interval, and the scorer RemoteRenderer.write_prepare exports references from.
Nothing here patches rh.remote(): the PC computes render_hash from the same real files as the instance. No GPU, no
network, no ssh."""
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from rulzmusic import remoterender as rem
from rulzmusic import renderhelper as rh

FAMILY = "acestep15"
RATE = rem.FAMILY_RATES[FAMILY]
SEEDS = [42, 7]
PROBES = [{"name": "in_style", "id": "in_style", "caption": "warm synth pop", "lyrics": "[Instrumental]", "own": None},
          {"name": "neutral", "id": "neutral", "caption": "plain", "lyrics": "[Instrumental]", "own": None}]
MODEL = {"variant": "base", "adapter": "lora", "rank": 8, "alpha": 16.0, "base_precision": "bf16",
         "dit_dir": "/workspace/instance/dit", "device": "cuda:0"}
SAMPLES = {"seconds": 1.0, "steps": 50, "guidance": 7.0, "seed": 42}
PROBE_SECTION = {"seeds": SEEDS, "scores": ["clap"], "neutral": "plain", "prompts": PROBES, "held_out": []}
SECONDS = 1.0
GPU = "Fake 4090"


class FakeScorer:
    """What write_prepare takes: export_references(folder) writes refs.npz + refs.json (the names the helper reads)."""

    def __init__(self):
        self.tracks = {}
        self.settings = SimpleNamespace(scores=["clap"])

    def export_references(self, folder):
        folder = Path(folder)
        np.savez(folder / "refs.npz", train_vectors=np.zeros((1, 4), dtype=np.float32))
        meta = {"tracks": {}, "broken": [], "supports_lyrics": True, "instrumental": False}
        (folder / "refs.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta


class FakeRenderer:
    """load_renderer's Renderer: real WAV files of the round's seconds, rows shaped like Renderer.score's records."""

    def __init__(self):
        self.rounds = []
        self.channels = 2
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.host = socket.gethostname()

    def render(self, rnd, prompts, state=None):
        self.rounds.append((dict(rnd), [dict(p) for p in prompts], state))
        self.started.set()
        assert self.release.wait(30), "the test never released the render"
        out = Path(rnd["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        done = []
        for p in prompts:
            f = out / f"{p['name']}.wav"
            sf.write(str(f), np.zeros((int(RATE * rnd["seconds"]), self.channels), dtype="float32"), RATE, format="WAV")
            done.append({**p, "path": str(f), "seconds": rnd["seconds"], "render_seconds": 0.1})
        return done

    def score(self, rnd, renders):
        return [{"step": int(rnd["step"]), "probe": r["probe"], "probe_id": r["id"], "seed": r["seed"],
                 "path": f"{r['name']}.wav", "style_train": 0.5, "prompt_match": 0.3, "from_start": 1.0,
                 "rendered_on": f"{self.host} {GPU}"} for r in renders]

    def close(self):
        pass


@pytest.fixture
def seam(tmp_path, monkeypatch):
    tmp = tmp_path.resolve()
    install = tmp / "install"
    job = install / "output" / "job"
    job.mkdir(parents=True)
    (install / ".webui_job.json").write_text(json.dumps({"pid": os.getpid(), "job_dir": str(job)}))
    offset = [0.0]
    s = SimpleNamespace(tmp=tmp, install=install, job=job, renderer=FakeRenderer(), offset=offset, conns=[], helper=None,
                        settings=SimpleNamespace(sa3_license_accepted=False, hf_cache_dir=""))
    s.rr = rem.RemoteRenderer(job, FAMILY, clock=lambda: time.time() + offset[0], sleep=lambda secs: s.pump())
    s.base = job / "remote_render"

    monkeypatch.setattr(rh, "pc_settings", lambda: s.settings)
    monkeypatch.setattr(rh, "release_gpu", lambda: None)
    monkeypatch.setattr(rh, "HEARTBEAT_EVERY", 0.0)
    monkeypatch.setattr(rh, "load_renderer", lambda local, device: (s.renderer, {"gpu": GPU, "vram_gb": 24.0, "uuid": "GPU-aaaa"}))

    def connect():  # exactly the `real` fixture of tests/test_render_helper.py
        proc = subprocess.Popen([sys.executable, "-c", rh.BOOTSTRAP], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=install)
        bridge = rh.Bridge(proc)
        script = rh.BRIDGE_FILE.read_bytes()
        proc.stdin.write(struct.pack(">I", len(script)) + script)
        proc.stdin.flush()
        bridge.call("hello", protocol=1)
        s.conns.append(bridge)
        return bridge

    s.helper = rh.Helper(rh.Options(instance="42", device="cuda:1", status_file=tmp / "status.json", work_dir=tmp / "work"), connect)

    def pump():
        s.helper.tick()
        if s.helper.worker is not None:
            s.helper.worker.join(30)

    s.pump = pump

    def drive(until, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end:
            pump()
            if until():
                return
            time.sleep(0.02)
        raise AssertionError(f"not reached; helper status {s.helper.status.data}")

    s.drive = drive

    def start(prepare=True):
        s.rr.start_run("job", MODEL, SAMPLES, PROBE_SECTION)
        if prepare:
            s.rr.write_prepare({"model": MODEL, "samples": SAMPLES, "probes": PROBE_SECTION, "audio_source": "mix",
                                "supports_lyrics": True}, FakeScorer())

    s.start = start

    def ready():
        start()
        drive(lambda: (s.base / "prepare" / "ready.json").exists())
        pump()  # a heartbeat after ready
        s.rr.note_own("probe", 5.0)
        s.rr.note_own("sample", 5.0)

    s.ready = ready

    def probe_prompts():
        return [{"name": f"{p['name']}_s{seed}", "caption": p["caption"], "lyrics": p["lyrics"], "probe": p["name"],
                 "id": p["id"], "seed": seed, "own": None} for seed in SEEDS for p in PROBES]

    s.probe_prompts = probe_prompts

    def submit(kind, step, prompts=None):
        return s.rr.submit(kind, step, prompts or probe_prompts(), {"adapter.w": torch.zeros(3)}, seconds=SECONDS,
                           steps=50, guidance=7.0, seed=42)

    s.submit = submit
    yield s
    h = s.helper
    h.stop.set()
    s.renderer.release.set()
    if h.worker is not None:
        h.worker.join(10)
    h._drop_hb()
    h._drop_wb()
    for b in s.conns:
        b.close()


def test_probe_round_end_to_end(seam):
    s = seam
    s.ready()
    ready = json.loads((s.base / "prepare" / "ready.json").read_text())
    assert (ready["run_token"], ready["recipe_hash"], ready["render_hash"]) == (s.rr.run_token, s.rr.recipe, s.rr.render)
    assert ready["scores"] == ["clap"] and ready["kinds"] == ["probe", "sample"]
    assert s.rr.can_delegate("probe") and s.rr.ready["gpu"] == GPU and s.rr.pc_scores()
    r = s.submit("probe", 100)
    assert r.name == "000001_probe_100" and (s.base / "rounds" / r.name / "lora.pt").is_file()
    state = s.rr.wait_for(r)
    assert state == "done"
    taken = s.rr.settle(r, state)
    assert taken is not None and taken.rows is not None and len(taken.rows) == 4
    assert taken.label == f"{s.helper.host} {GPU}"
    # the state the helper rendered with is the instance's adapter state, byte for byte
    sent = s.renderer.rounds[-1][2]
    assert sent is not None and torch.equal(rem.state_from_bytes(sent)["adapter.w"], torch.zeros(3))
    names = [p["name"] for p in r.prompts]
    assert [x["name"] for x in taken.samples] == names
    for row, p in zip(taken.rows, r.prompts):
        assert (row["step"], row["probe"], row["probe_id"], row["seed"]) == (100, p["probe"], p["id"], p["seed"])
        assert row["path"] == f"samples/step-000100/{p['name']}.wav"
        assert row["rendered_on"] == f"{s.renderer.host} {GPU}" and row["style_train"] == 0.5 and row["flagged"] is False
    # check_rows and check_wav, run again on what was moved into the run's folder
    again = rem.check_rows([{"probe": p["probe"], "seed": p["seed"], "style_train": 0.1} for p in r.prompts],
                           r.prompts, 100, {p["name"]: f"samples/step-000100/{p['name']}.wav" for p in r.prompts}, [], "x")
    assert len(again) == 4
    for x in taken.samples:
        assert Path(x["path"]).parent == s.job / "samples" / "step-000100" and Path(x["path"]).is_file()
        assert rem.check_wav(x["path"], RATE, SECONDS) == x["seconds"] == 1.0
    assert not any((s.base / sub / r.name).exists() for sub in rem.SUBDIRS)
    assert s.rr.stats["rounds"] == 1 and s.rr.misses == 0


def test_sample_round_has_no_scores_and_mono_is_accepted(seam):
    s = seam
    s.renderer.channels = 1
    s.ready()
    assert s.rr.can_delegate("sample")
    prompts = [{"name": f"sample_{i}", "caption": "warm", "lyrics": "[Instrumental]", "seed": 42 + i} for i in range(2)]
    r = s.submit("sample", 50, prompts)
    state = s.rr.wait_for(r)
    assert state == "done"
    out = s.base / "done" / r.name / "out"
    assert sorted(p.name for p in out.iterdir()) == ["sample_0.wav", "sample_1.wav"]  # no scores.json for a sample set
    taken = s.rr.settle(r, state)
    assert taken is not None and taken.rows is None
    assert [Path(x["path"]).name for x in taken.samples] == ["sample_0.wav", "sample_1.wav"]
    assert all(Path(x["path"]).parent == s.job / "samples" / "step-000050" for x in taken.samples)
    assert taken.host == s.helper.host and taken.gpu == GPU


def test_heartbeat_carries_set_seconds_to_the_instance(seam):
    s = seam
    s.ready()
    s.helper.set_seconds = {"probe": 12.5, "sample": 3.5}
    s.pump()
    beat = json.loads((s.base / "helper.json").read_text())
    assert beat["set_seconds"] == {"probe": 12.5, "sample": 3.5} and beat["run_token"] == s.rr.run_token
    s.rr.poll()
    assert s.rr.helper["set_seconds"] == {"probe": 12.5, "sample": 3.5}
    assert s.rr.pc_seconds("probe") == 12.5 and s.rr.pc_seconds("sample") == 3.5
    # a PC slower than the gap between two sets makes the instance keep that kind at home (the point of the numbers)
    s.rr.set_times["probe"] = [0.0, 5.0]
    assert not s.rr.can_delegate("probe")
    s.rr.set_times["probe"] = [0.0, 50.0]
    assert s.rr.can_delegate("probe")


@pytest.mark.parametrize("how", ["stale heartbeat", "oldest"])
def test_take_back_while_the_helper_renders_drops_its_late_songs(seam, how):
    s = seam
    s.ready()
    s.renderer.release.clear()
    s.renderer.started.clear()
    r = s.submit("probe", 100)
    s.helper.tick()  # claims it and starts rendering in the worker thread, which waits for the release
    assert s.renderer.started.wait(30)
    assert (s.base / "claimed" / r.name).is_dir()
    if how == "stale heartbeat":
        s.offset[0] = 1000.0  # the instance's clock: the helper's last heartbeat is long ago
        due = s.rr.due(force=True)
        assert [(x.name, st) for x, st in due] == [(r.name, "abandoned")]
        state = due[0][1]
    else:
        got, state = s.rr.take_back_oldest()
        assert got is r and state == "abandoned"
    assert (s.base / "abandoned" / r.name).is_dir() and not (s.base / "claimed" / r.name).exists()
    assert s.rr.settle(r, state) is None
    assert s.rr.stats["taken_back"] == 1 and s.rr.misses == 1 and r not in s.rr.rounds
    s.offset[0] = 0.0
    s.renderer.release.set()  # the helper's render finishes and it uploads into a round that is gone
    s.helper.worker.join(30)
    assert not s.helper.worker.is_alive()
    assert "taken back" in s.helper.status.data["message"] and s.helper.rounds_done == 0
    for sub in ("claimed", "done", "failed", "abandoned", "rounds"):
        assert not (s.base / sub / r.name).exists()  # the late upload brought nothing back to life
    assert not (s.job / "samples" / "step-000100").exists()
    # and the pair goes on: the next round is rendered, taken and counted
    s.helper.worker = None
    s.pump()
    r2 = s.submit("probe", 200)
    state = s.rr.wait_for(r2)
    assert state == "done"
    taken = s.rr.settle(r2, state)
    assert taken is not None and taken.rows is not None and s.rr.misses == 0
    assert (s.job / "samples" / "step-000200" / "in_style_s42.wav").is_file()


def test_render_hash_mismatch_gives_not_ready_and_no_delegation(seam, monkeypatch):
    s = seam
    real = rem.render_hash
    monkeypatch.setattr(rem, "render_hash", lambda family: "0123456789abcdef")  # the instance's code differs
    s.start()
    monkeypatch.setattr(rem, "render_hash", real)  # the PC computes its own from the real files
    s.rr.note_own("probe", 5.0)
    s.drive(lambda: (s.base / "prepare" / "not_ready.json").exists())
    nr = json.loads((s.base / "prepare" / "not_ready.json").read_text())
    assert nr["run_token"] == s.rr.run_token and nr["reason"] == rh.VERSION_MISMATCH
    assert not (s.base / "prepare" / "ready.json").exists() and not s.renderer.rounds
    s.pump()
    assert s.rr.prepared and not s.rr.can_delegate("probe") and s.rr.ready is None
    assert s.helper.next_prepare == float("inf")  # a mismatch is not retried


def test_close_removes_the_run_and_the_helper_goes_back_to_waiting(seam):
    s = seam
    s.ready()
    token = s.rr.run_token
    assert s.helper.prepared and s.helper.token == token
    r = s.submit("sample", 10, [{"name": "sample_0", "caption": "c", "lyrics": "", "seed": 1}])
    s.rr.close()
    assert not s.base.exists() and not s.rr.rounds and r.name
    s.pump()  # no run.json: the bridge lists no run, the helper resets
    assert s.helper.token is None and not s.helper.prepared and s.helper.status.data["state"] == "idle"
    s.pump()
    assert s.helper.status.data["state"] == "idle"
    # a new run (a new token) is picked up and prepared again
    s.rr.close()
    s.start()
    s.drive(lambda: (s.base / "prepare" / "ready.json").exists())
    assert s.helper.token == s.rr.run_token != token
    assert json.loads((s.base / "prepare" / "ready.json").read_text())["run_token"] == s.rr.run_token
