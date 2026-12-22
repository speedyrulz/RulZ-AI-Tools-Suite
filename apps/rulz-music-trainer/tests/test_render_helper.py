"""The PC helper (rulzmusic/renderhelper.py and renderhelper_ctl.py): its state machine against a fake bridge (an
in-memory-folder stand-in for the instance), with fake stages, scorers and Renderers in place of the GPU models, and a
fake rulzmusic.remoterender (only PROTOCOL and render_hash are used). No GPU, no network, no ssh.
Ported from RulZ AI Trainer's tests/test_renderhelper.py and test_renderhelper_ctl.py (what applies to songs)."""
import json
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rulzmusic import renderhelper as rh
from rulzmusic import renderhelper_ctl as ctl

TOKEN = "tok123"
SEEDS = [42, 7]
PROBES = [{"name": "in_style", "id": "in_style", "caption": "warm synth pop", "lyrics": "[Instrumental]", "own": None},
          {"name": "neutral", "id": "neutral", "caption": "plain", "lyrics": "[Instrumental]", "own": None}]


# ---------------------------------------------------------------- a fake instance and its bridge


class FakeBridge:
    """The bridge's methods over a tmp folder (the instance's output root); each connect() makes a new one."""

    def __init__(self, root: Path, world):
        self.root, self.world, self.lock = Path(root), world, threading.Lock()
        self.puts: list[str] = []
        self.closed = False
        self.drop_on_put = False

    def _p(self, rel: str) -> Path:
        return self.root / rel

    def call(self, op, body=b"", **kw):
        if self.closed:
            raise rh.Disconnected("closed")
        if op == "hello":
            return {"ok": True}, b""
        if op == "heartbeat":
            self.world.beats.append(kw)
            (self._p(f"{kw['job']}/remote_render") / "helper.json").write_text(json.dumps(kw), encoding="utf-8")
            return {"ok": True}, b""
        if op == "runs":
            base = self.root / "job" / "remote_render"
            if not (base / "run.json").exists():
                return {"ok": True, "runs": []}, b""
            rounds = sorted(p.name for p in (base / "rounds").iterdir()) if (base / "rounds").is_dir() else []
            return {"ok": True, "runs": [{"job": "job", "run": json.loads((base / "run.json").read_text()),
                                          "rounds": rounds, "has_prepare": (base / "prepare" / "prepare.json").exists()}]}, b""
        raise AssertionError(op)

    def _alive(self):
        if self.closed:
            raise rh.Disconnected("closed")

    def get(self, path, offset=None, length=None, limit=None):
        self._alive()
        try:
            data = self._p(path).read_bytes()
        except FileNotFoundError as e:
            raise rh.BridgeError(f"FileNotFoundError: {path}") from e
        return data if offset is None else data[offset:offset + length]

    def size(self, path):
        self._alive()
        return self._p(path).stat().st_size

    def get_json(self, path):
        return json.loads(self.get(path).decode("utf-8"))

    def _round_here(self, path: str) -> None:
        parts = path.split("/")
        if "claimed" in parts:
            i = parts.index("claimed")
            if not self._p("/".join(parts[:i + 2])).is_dir():
                raise rh.BridgeError("round is gone: taken back")

    def put(self, path, data):
        self._alive()
        if self.drop_on_put:
            raise rh.Disconnected("dropped")
        self._round_here(path)
        self._p(path).parent.mkdir(parents=True, exist_ok=True)
        self._p(path).write_bytes(data)
        self.puts.append(path)

    def write_json(self, path, data):
        self._alive()
        self._round_here(path)
        self._p(path).parent.mkdir(parents=True, exist_ok=True)
        self._p(path).write_text(json.dumps(data), encoding="utf-8")

    def rename(self, src, dst):
        self._alive()
        if not self._p(src).exists():
            return False
        self._p(dst).parent.mkdir(parents=True, exist_ok=True)
        self._p(src).rename(self._p(dst))
        return True

    def close(self):
        self.closed = True


class FakeRenderer:
    """What load_renderer returns: renders by writing a file per prompt, scores with a settable CLAP cosine."""

    def __init__(self):
        self.rounds, self.states, self.scored = [], [], []
        self.from_start = 1.0
        self.fail_next = None
        self.closed = False

    def render(self, rnd, prompts, state=None):
        self.rounds.append((rnd, [dict(p) for p in prompts]))
        self.states.append(state)
        if self.fail_next:
            e, self.fail_next = self.fail_next, None
            raise e
        out = Path(rnd["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        done = []
        for p in prompts:
            f = out / f"{p['name']}.wav"
            f.write_bytes(b"RIFF" + p["name"].encode())
            done.append({**p, "path": str(f), "seconds": rnd["seconds"], "render_seconds": 0.5})
        return done

    def score(self, rnd, renders):
        self.scored.append((rnd, renders))
        return [{"step": rnd["step"], "probe": r["probe"], "probe_id": r["id"], "seed": r["seed"], "path": f"{r['name']}.wav",
                 "style_train": 0.5, "prompt_match": 0.3, "from_start": self.from_start, "rendered_on": "Fake box Fake 4090"}
                for r in renders]

    def close(self):
        self.closed = True


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "instance"
    base = root / "job" / "remote_render"
    (base / "prepare").mkdir(parents=True)
    (base / "run.json").write_text(json.dumps({"protocol": 1, "run_token": TOKEN, "job": "job", "family": "acestep15"}))
    w = SimpleNamespace(root=root, base=base, tmp=tmp_path, renderer=FakeRenderer(), loads=[], conns=[], beats=[],
                        settings=SimpleNamespace(sa3_license_accepted=False, hf_cache_dir=""), freed=[])
    w.prep = {"protocol": 1, "run_token": TOKEN, "recipe_hash": "rec", "render_hash": "h-acestep15", "family": "acestep15",
              "model": {"variant": "base", "adapter": "lora", "rank": 8, "alpha": 16.0, "base_precision": "bf16",
                        "dit_dir": "/workspace/instance/dit", "device": "cuda:0"},
              "samples": {"seconds": 30.0, "steps": 50, "guidance": 7.0, "seed": 42},
              "probes": {"seeds": SEEDS, "scores": ["clap", "memorization", "lyrics", "aesthetics"], "neutral": "plain",
                         "prompts": PROBES, "held_out": []},
              "audio_source": "mix", "supports_lyrics": True, "refs": "refs.npz", "refs_meta": "refs.json",
              "files": {"dit": {"repo": "evil/repo"}}}
    w.write_prepare = lambda: (base / "prepare" / "prepare.json").write_text(json.dumps(w.prep))
    (base / "prepare" / "refs.npz").write_bytes(b"NPZ")
    (base / "prepare" / "refs.json").write_text(json.dumps({"tracks": {}}))

    monkeypatch.setattr(rh, "remote", lambda: SimpleNamespace(PROTOCOL=1, render_hash=lambda family: "h-" + family))
    monkeypatch.setattr(rh, "pc_settings", lambda: w.settings)
    monkeypatch.setattr(rh, "release_gpu", lambda: w.freed.append(1))
    monkeypatch.setattr(rh, "HEARTBEAT_EVERY", 0.0)
    w.info = {"gpu": "Fake 4090", "vram_gb": 24.0, "uuid": "GPU-aaaa"}

    def load_renderer(local, device):
        w.loads.append((local, device))
        if getattr(w, "load_error", None):
            raise w.load_error
        return w.renderer, dict(w.info)

    monkeypatch.setattr(rh, "load_renderer", load_renderer)

    def connect():
        b = FakeBridge(root, w)
        w.conns.append(b)
        return b

    w.connect = connect

    def make(**kw):
        opts = rh.Options(instance="42", device=kw.pop("device", "cuda:1"), status_file=tmp_path / "status.json",
                          work_dir=tmp_path / "work", **kw)
        h = rh.Helper(opts, connect)
        w.helper = h
        return h

    w.make = make

    def add_round(name, kind, step, prompts=None, token=TOKEN, lora=b"lora", **extra):
        d = base / "rounds" / name
        d.mkdir(parents=True)
        prompts = prompts if prompts is not None else [
            {"name": f"{p['name']}_s{s}", "caption": p["caption"], "lyrics": p["lyrics"], "probe": p["name"], "id": p["id"],
             "seed": s, "own": None} for s in SEEDS for p in PROBES]
        rnd = {"protocol": 1, "run_token": token, "seq": 1, "kind": kind, "step": step, "prompts": prompts, "seconds": 30.0,
               "steps": 50, "guidance": 7.0, "seed": 42, **extra}
        (d / "round.json").write_text(json.dumps(rnd))
        (d / "lora.pt").write_bytes(lora)

    w.add_round = add_round
    yield w
    h = getattr(w, "helper", None)
    if h:
        h.stop.set()
        h._drop_hb()
        h._drop_wb()


def drive(h, until, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        h.tick()
        if h.worker is not None:
            h.worker.join(10)
        if until():
            return
        time.sleep(0.02)
    raise AssertionError(f"not reached; status {h.status.data}")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lora_bytes(state) -> bytes:
    import io

    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def ready_state(w, **kw):
    w.write_prepare()
    h = w.make(**kw)
    drive(h, lambda: (w.base / "prepare/ready.json").exists())
    return h


# ---------------------------------------------------------------- preparing


def test_prepare_writes_ready_json_with_gpu_identity_scores_and_seconds(world):
    w = world
    h = ready_state(w)
    ready = read_json(w.base / "prepare/ready.json")
    assert ready["run_token"] == TOKEN and ready["recipe_hash"] == "rec" and ready["render_hash"] == "h-acestep15"
    assert ready["gpu"] == "Fake 4090" and ready["vram_gb"] == 24.0 and ready["uuid"] == "GPU-aaaa"
    assert ready["host"] == h.host and ready["kinds"] == ["probe", "sample"]
    assert ready["scores"] == ["clap"]  # only what produced values in the self-check
    assert set(ready["set_seconds"]) == {"probe", "sample"} and ready["set_seconds"]["probe"] >= 0
    assert ready["selfcheck"]["status"] == "ok" and ready["selfcheck"]["songs"] == 4
    local, device = w.loads[0]
    assert device == "cuda:1"
    assert h.status.data["state"] == "ready" and h.status.data["gpu"] == "Fake 4090"
    # the self-check rendered the step-0 probe set (every probe at every seed) with the untrained adapter
    rnd, prompts = w.renderer.rounds[0]
    assert rnd["step"] == rh.SELFCHECK_STEP and w.renderer.states[0] is None
    assert [p["name"] for p in prompts] == ["in_style_s42", "neutral_s42", "in_style_s7", "neutral_s7"]
    assert [p["seed"] for p in prompts] == [42, 42, 7, 7]
    assert not (Path(local["refs_dir"]).parent / "selfcheck").exists()  # cleaned up
    assert (Path(local["refs_dir"]) / "refs.npz").read_bytes() == b"NPZ"
    assert json.loads((Path(local["refs_dir"]) / "refs.json").read_text()) == {"tracks": {}}


def test_the_model_comes_from_this_pcs_table_not_from_prepare_json(world):
    w = world
    w.settings.hf_cache_dir = "D:/hf-cache"
    ready_state(w)
    local, _ = w.loads[0]
    assert local["family"] == "acestep15"
    assert local["model"]["variant"] == "base" and local["model"]["hf_cache_dir"] == "D:/hf-cache"
    assert "dit_dir" not in local["model"] and "device" not in local["model"]  # the instance's folder and device are dropped
    assert "files" not in local  # prepare.json's repo ids are never read


def test_unknown_model_key_and_bad_variant_are_refused(world):
    w = world
    w.prep["model"]["surprise"] = 1
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    reason = read_json(w.base / "prepare/not_ready.json")["reason"]
    assert "surprise" in reason and not w.loads
    assert h.next_prepare == float("inf")


def test_variant_outside_the_family_is_refused(world):
    w = world
    w.prep["model"]["variant"] = "bigger"
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "variant" in read_json(w.base / "prepare/not_ready.json")["reason"] and not w.loads


def test_versions_differ_is_not_ready_and_not_retried(world):
    w = world
    w.prep["render_hash"] = "other"
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    nr = read_json(w.base / "prepare/not_ready.json")
    assert nr["reason"] == "versions differ: update RulZ Music Trainer on the instance or this PC" and nr["run_token"] == TOKEN
    assert not w.loads and not (w.base / "prepare/ready.json").exists()
    assert h.status.data["state"] == "not_ready" and "versions differ" in h.status.data["message"]
    assert h.next_prepare == float("inf")


def test_protocol_mismatch_is_not_ready(world):
    w = world
    w.prep["protocol"] = 2
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "versions differ" in read_json(w.base / "prepare/not_ready.json")["reason"]


def test_stable_audio_without_the_licence_is_not_ready_and_looked_at_again(world):
    w = world
    w.prep.update(family="stableaudio3", render_hash="h-stableaudio3",
                  model={"variant": "small-music-base", "adapter": "lora", "rank": 16, "license_accepted": True})
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    reason = read_json(w.base / "prepare/not_ready.json")["reason"]
    assert "Stable Audio 3" in reason and "licence" in reason and not w.loads  # the instance's own flag does not count
    assert h.next_prepare != float("inf") and h.next_prepare - time.time() <= rh.LICENSE_RETRY + 1


def test_stable_audio_with_the_licence_loads_with_this_pcs_acceptance(world):
    w = world
    w.settings.sa3_license_accepted = True
    w.prep.update(family="stableaudio3", render_hash="h-stableaudio3", supports_lyrics=False,
                  model={"variant": "small-music-base", "adapter": "lora", "rank": 16})
    ready_state(w)
    local, _ = w.loads[0]
    assert local["family"] == "stableaudio3" and local["model"]["license_accepted"] is True
    assert local["max_seconds"] == pytest.approx(5324800 / 44100, rel=0.01)


def test_self_check_mismatch_is_not_ready_and_frees_the_model(world):
    w = world
    w.renderer.from_start = 0.9  # a cosine distance of 0.1, over the 0.02 tolerance
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    reason = read_json(w.base / "prepare/not_ready.json")["reason"]
    assert "renders here do not match the instance's" in reason
    assert not (w.base / "prepare/ready.json").exists() and not h.prepared
    assert w.renderer.closed and h.renderer is None


def test_self_check_inside_the_tolerance_passes(world):
    w = world
    w.renderer.from_start = 1.0 - rh.SELFCHECK_MEDIAN / 2
    ready_state(w)
    assert read_json(w.base / "prepare/ready.json")["selfcheck"]["status"] == "ok"


@pytest.mark.parametrize("values,passes", [
    ([0.0010, 0.0012, 0.0014, 0.0016, 0.0018, 0.002, 0.01, 0.0203], True),
    ([0.031] * 8, False),
    ([0.001] * 7 + [0.081], False),
])
def test_self_check_distribution_and_diagnostics(world, values, passes):
    w = world
    w.prep["probes"]["seeds"] = [1, 2, 3, 4]
    w.prep["env"] = {"gpu": "instance GPU", "torch": "instance torch"}
    baseline = {p["id"]: {str(seed): {"style_train": 0.2, "wer": 0.4} for seed in [1, 2, 3, 4]}
                for p in PROBES}
    (w.base / "prepare/refs.json").write_text(json.dumps({"baseline": baseline}), encoding="utf-8")
    score = w.renderer.score

    def scores(rnd, renders):
        rows = score(rnd, renders)
        for row, distance in zip(rows, values):
            row.update(from_start=1.0 - distance, wer=0.3)
        return rows

    w.renderer.score = scores
    w.write_prepare()
    h = w.make()
    path = w.base / ("prepare/ready.json" if passes else "prepare/not_ready.json")
    drive(h, path.exists)
    data = read_json(path)
    check = data["selfcheck"]
    assert check["status"] == ("ok" if passes else "failed")
    assert check["songs"] == 8 and check["limits"] == {"median": 0.02, "max": 0.08}
    assert [d["distance"] for d in check["distances"]] == values
    assert check["median_distance"] == pytest.approx((sorted(values)[3] + sorted(values)[4]) / 2, abs=0.00005)
    assert check["max_distance"] == max(values)
    assert check["offsets"][0] == {"probe": "in_style", "seed": 1, "style_train": 0.3, "wer": -0.1}
    assert check["pc"] == {"gpu": "Fake 4090", "torch": str(torch.__version__)}
    assert check["instance"] == w.prep["env"]
    if not passes:
        assert "median" in data["reason"] and "worst" in data["reason"]
        assert "0.02 and 0.08" in data["reason"] and h.next_prepare == float("inf")


def test_self_check_counts_identical_renders_once(world):
    w = world
    original = w.prep["probes"]["prompts"][0]
    duplicate = {**original, "name": "duplicate", "id": "duplicate"}
    w.prep["probes"]["prompts"] = [original, duplicate, PROBES[1]]
    w.prep["probes"]["seeds"] = [42]
    score = w.renderer.score

    def scores(rnd, renders):
        rows = score(rnd, renders)
        for row, distance in zip(rows, [0.01, 0.01, 0.04]):
            row["from_start"] = 1.0 - distance
        return rows

    w.renderer.score = scores
    w.write_prepare()
    h = w.make()
    path = w.base / "prepare/not_ready.json"
    drive(h, path.exists)
    check = read_json(path)["selfcheck"]
    assert check["songs"] == 2 and check["median_distance"] == 0.025
    assert [d["probe"] for d in check["distances"]] == ["in_style", "neutral"]


def test_self_check_without_a_clap_score_is_skipped_and_says_so(world):
    w = world
    w.renderer.score = lambda rnd, renders: [{"step": -1, "probe": r["probe"], "seed": r["seed"]} for r in renders]
    ready_state(w)
    ready = read_json(w.base / "prepare/ready.json")
    assert ready["selfcheck"]["status"] == "skipped" and ready["scores"] == []


def test_load_failure_and_oom_are_not_ready(world):
    w = world
    w.load_error = RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    reason = read_json(w.base / "prepare/not_ready.json")["reason"]
    assert "Out of GPU memory" in reason and "cuda:1" in reason
    assert h.next_prepare > time.time()  # tried again later
    assert not (w.base / "prepare/ready.json").exists()


def test_probe_set_over_the_bound_is_refused(world):
    w = world
    w.prep["probes"]["prompts"] = [{"name": f"p{i}", "caption": "c", "lyrics": ""} for i in range(40)]
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "64" in read_json(w.base / "prepare/not_ready.json")["reason"]


def test_refs_with_a_path_name_are_refused(world):
    w = world
    w.prep["refs"] = "../secret.npz"
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "plain file name" in read_json(w.base / "prepare/not_ready.json")["reason"]


def test_waits_for_prepare_json_but_beats_already(world):
    w = world
    h = w.make()
    for _ in range(3):
        h.tick()
    assert h.status.data["state"] == "preparing" and h.worker is None
    assert read_json(w.base / "helper.json")["run_token"] == TOKEN


def test_heartbeat_carries_the_measured_set_seconds(world):
    w = world
    h = ready_state(w)
    h.tick()
    assert w.beats[-1]["set_seconds"] == h.set_seconds and "probe" in w.beats[-1]["set_seconds"]


# ---------------------------------------------------------------- rounds


def test_probe_round_renders_scores_and_uploads_wavs_and_scores(world):
    w = world
    h = ready_state(w)
    w.add_round("000001_probe_100", "probe", 100,
                lora=lora_bytes({"dit.layers.0.lora_up.weight": torch.ones(2, 2)}))
    drive(h, lambda: (w.base / "done/000001_probe_100").exists())
    done = w.base / "done/000001_probe_100"
    names = sorted(p.name for p in (done / "out").iterdir())
    assert names == ["in_style_s42.wav", "in_style_s7.wav", "neutral_s42.wav", "neutral_s7.wav", "scores.json"]
    records = read_json(done / "out/scores.json")
    assert len(records) == 4 and all(r["rendered_on"] == "Fake box Fake 4090" for r in records)
    assert read_json(done / "done.json")["files"][-1] == "scores.json"
    rnd, prompts = w.renderer.rounds[-1]
    assert rnd["kind"] == "probe" and rnd["step"] == 100 and rnd["name"] == "000001_probe_100"
    assert isinstance(w.renderer.states[-1], bytes)  # the raw lora.pt goes to the renderer (and a pool worker)
    assert torch.equal(rh.load_adapter_file(w.renderer.states[-1])["dit.layers.0.lora_up.weight"], torch.ones(2, 2))
    assert h.rounds_done == 1 and h.status.data["last_round"] == "000001_probe_100"
    assert h.set_seconds["probe"] >= 0
    assert not list((w.tmp / "work").rglob("*.wav"))  # the helper's own copies are gone


def test_sample_round_uploads_wavs_only(world):
    w = world
    h = ready_state(w)
    w.add_round("000002_sample_200", "sample", 200, prompts=[{"name": "a_song", "caption": "c", "lyrics": ""}], lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000002_sample_200").exists())
    names = sorted(p.name for p in (w.base / "done/000002_sample_200/out").iterdir())
    assert names == ["a_song.wav"]
    assert not w.renderer.scored[1:] and h.rounds_done == 1  # (the one scored call was the self-check)
    rnd, prompts = w.renderer.rounds[-1]
    assert prompts[0]["seed"] == 42  # the round's seed for a song that names none


def test_probes_first_then_oldest(world):
    w = world
    h = ready_state(w)
    for n, kind in (("000001_sample_10", "sample"), ("000002_probe_10", "probe"), ("000003_sample_20", "sample")):
        w.add_round(n, kind, 10, lora=lora_bytes({"x": torch.zeros(1)}), prompts=[{"name": "s", "caption": "", "lyrics": "", "probe": "s", "id": "s", "seed": 1}])
    order = []
    orig = h._render
    h._render = lambda entry, name: (order.append(name), orig(entry, name))[1]
    drive(h, lambda: len(order) == 3 and not h._busy())
    assert order == ["000002_probe_10", "000001_sample_10", "000003_sample_20"]


def test_scores_empty_means_no_scores_json(world):
    w = world
    w.renderer.score = lambda rnd, renders: [{"step": rnd["step"], "probe": r["probe"], "seed": r["seed"]} for r in renders]
    h = ready_state(w)
    assert h.scores == []
    w.add_round("000001_probe_50", "probe", 50, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000001_probe_50").exists())
    assert not (w.base / "done/000001_probe_50/out/scores.json").exists()
    assert len(list((w.base / "done/000001_probe_50/out").glob("*.wav"))) == 4


def test_render_exception_makes_the_round_failed_with_the_reason(world):
    w = world
    h = ready_state(w)
    w.renderer.fail_next = RuntimeError("CUDA out of memory")
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "failed/000001_probe_100").exists())
    err = read_json(w.base / "failed/000001_probe_100/error.json")
    assert "out of memory" in err["error"]
    assert w.freed  # an OOM leaves cached blocks: given back
    assert h.status.data["state"] == "ready" and h.rounds_done == 0
    w.add_round("000002_probe_200", "probe", 200, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000002_probe_200").exists())  # and the helper goes on


@pytest.mark.parametrize("change, why", [
    ({"steps": 500}, "steps"),
    ({"seconds": 99999.0}, "seconds"),
    ({"seconds": -1}, "seconds"),
    ({"guidance": float("inf")}, "guidance"),
    ({"seed": "x"}, "seed"),
    ({"name_kind": "sample"}, "kind"),
    ({"token": "other"}, "another run"),
    ({"prompts": []}, "no songs"),
    ({"prompts": [{"name": "../evil", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": "a/b", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": "C:evil", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": "CON", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": "nul.wav", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": ".hidden", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": "dot.", "caption": "", "lyrics": ""}]}, "plain name"),
    ({"prompts": [{"name": "a", "caption": "", "lyrics": ""}, {"name": "A", "caption": "", "lyrics": ""}]}, "twice"),
    ({"prompts": [{"name": "a", "caption": 5, "lyrics": ""}]}, "caption"),
    ({"prompts": [{"name": f"s{i}", "caption": "", "lyrics": ""} for i in range(65)]}, "64"),
    ({"prompts": [{"name": "a", "caption": "x" * 30000, "lyrics": ""}]}, "characters"),
])
def test_round_refusals_are_failed_with_the_rule_and_render_nothing(world, change, why):
    w = world
    h = ready_state(w)
    before = len(w.renderer.rounds)
    token = change.pop("token", TOKEN)
    name = f"000001_{change.pop('name_kind', 'probe')}_100"  # a name whose kind is not the round.json's
    w.add_round(name, "probe", 100, token=token, lora=lora_bytes({"x": torch.zeros(1)}), **change)
    drive(h, lambda: (w.base / "failed" / name).exists())
    assert why in read_json(w.base / "failed" / name / "error.json")["error"]
    assert len(w.renderer.rounds) == before  # nothing was rendered


def test_pickled_weights_are_refused(world):
    w = world
    h = ready_state(w)
    import io
    import pickle

    class Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    buf = io.BytesIO()
    torch.save({"x": Evil()}, buf, pickle_protocol=pickle.DEFAULT_PROTOCOL)
    w.add_round("000001_probe_100", "probe", 100, lora=buf.getvalue())
    drive(h, lambda: (w.base / "failed/000001_probe_100").exists())
    assert read_json(w.base / "failed/000001_probe_100/error.json")["error"]
    assert len(w.renderer.rounds) == 1  # the self-check only


def test_a_round_taken_back_first_is_not_rendered(world):
    w = world
    h = ready_state(w)
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    bridge = h._bridge()
    orig = bridge.rename
    bridge.rename = lambda src, dst: False if "claimed" in dst else orig(src, dst)
    before = len(w.renderer.rounds)
    h._render({"job": "job"}, "000001_probe_100")
    assert len(w.renderer.rounds) == before and h.rounds_done == 0


def test_round_taken_back_while_uploading_drops_the_songs(world):
    w = world
    h = ready_state(w)
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    orig = w.renderer.render

    def render(rnd, prompts, state=None):
        out = orig(rnd, prompts, state)
        (w.base / "claimed/000001_probe_100").rename(w.base / "abandoned_x")  # the instance took it back
        return out

    w.renderer.render = render
    drive(h, lambda: h.status.data["message"].endswith("taken back by the instance.") and not h._busy())
    assert not (w.base / "done/000001_probe_100").exists() and h.rounds_done == 0


def test_round_name_must_match_the_pattern(world):
    w = world
    h = ready_state(w)
    with pytest.raises(RuntimeError):
        h._render({"job": "job"}, "../escape_probe_1")


def test_other_run_token_is_prepared_again_after_the_round_ends(world):
    w = world
    h = ready_state(w)
    (w.base / "run.json").write_text(json.dumps({"protocol": 1, "run_token": "second", "job": "job", "family": "acestep15"}))
    w.prep["run_token"] = "second"
    w.write_prepare()
    (w.base / "prepare" / "ready.json").unlink()
    drive(h, lambda: (w.base / "prepare/ready.json").exists())
    assert len(w.loads) == 2 and h.token == "second" and w.renderer.closed


# ---------------------------------------------------------------- uploads over several connections (amendment 1)


def test_uploads_spread_over_several_connections(world):
    w = world
    h = ready_state(w)
    prompts = [{"name": f"song{i}", "caption": "", "lyrics": "", "probe": f"song{i}", "id": f"song{i}", "seed": 1} for i in range(8)]
    w.add_round("000001_sample_10", "sample", 10, prompts=prompts, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000001_sample_10").exists())
    used = [c for c in w.conns if any("/out/" in p for p in c.puts)]
    assert len(used) == rh.UPLOAD_STREAMS and sum(len(c.puts) for c in used) == 8
    assert len(list((w.base / "done/000001_sample_10/out").glob("*.wav"))) == 8


def test_an_extra_connection_that_drops_has_its_files_sent_over_the_main_one(world):
    w = world
    h = ready_state(w)
    prompts = [{"name": f"song{i}", "caption": "", "lyrics": "", "probe": f"song{i}", "id": f"song{i}", "seed": 1} for i in range(8)]
    w.add_round("000001_sample_10", "sample", 10, prompts=prompts, lora=lora_bytes({"x": torch.zeros(1)}))
    orig = h._more_bridges

    def more(n):
        bridges = orig(n)
        bridges[0].drop_on_put = True
        return bridges

    h._more_bridges = more
    drive(h, lambda: (w.base / "done/000001_sample_10").exists())
    assert len(list((w.base / "done/000001_sample_10/out").glob("*.wav"))) == 8


def test_parallel_weights_and_connection_reuse(world):
    w = world
    h = w.make()
    payload = bytes(range(251)) * 34000  # over LORA_PARALLEL_MIN
    (w.base / "lora.bin").write_bytes(payload)
    worker = h._bridge()
    assert h._fetch_lora(worker, "job/remote_render/lora.bin") == (payload, 4)
    assert len(h.range_bridges) == 3
    assert h._fetch_lora(worker, "job/remote_render/lora.bin") == (payload, 4)
    assert len(w.conns) == 4  # the connections were reused


def test_weights_over_the_size_limit_are_refused(world, monkeypatch):
    w = world
    h = w.make()
    (w.base / "big.bin").write_bytes(b"x" * 64)
    monkeypatch.setattr(rh, "MAX_LORA_BYTES", 32)
    with pytest.raises(rh.RoundRefused):
        h._fetch_lora(h._bridge(), "job/remote_render/big.bin")


# ---------------------------------------------------------------- GPU identity (amendment 3)


SMI = ("0, NVIDIA GeForce RTX 5090, GPU-1111-aaaa, 00000000:01:00.0, 32607, 30000\n"
       "1, NVIDIA GeForce RTX 5060 Ti, GPU-2222-bbbb, 00000000:06:00.0, 16311, 15500\n")


def test_cuda_device_order_is_pinned_before_torch():
    import os

    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_list_gpus_reads_nvidia_smi_without_torch(monkeypatch):
    seen = []
    monkeypatch.setattr(rh.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or SimpleNamespace(returncode=0, stdout=SMI, stderr=""))
    monkeypatch.setattr(rh, "_torch_gpus", lambda: (_ for _ in ()).throw(AssertionError("torch must not be asked")))
    gpus = rh.list_gpus()
    assert gpus[0] == {"index": 0, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-1111-aaaa", "pci_bus_id": "00000000:01:00.0",
                       "total_gb": 31.8, "free_gb": 29.3}
    assert "index,name,uuid,pci.bus_id,memory.total,memory.free" in seen[0][1]
    assert [g["index"] for g in gpus] == [0, 1]


def test_list_gpus_falls_back_to_torch_properties(monkeypatch):
    def boom(*a, **k):
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(rh.subprocess, "run", boom)
    monkeypatch.setattr(rh, "_torch_gpus", lambda: [{"index": 0, "name": "X", "uuid": "", "pci_bus_id": "", "total_gb": 8.0, "free_gb": 0.0}])
    assert rh.list_gpus()[0]["name"] == "X"


GPUS = [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-1111-aaaa"},
        {"index": 1, "name": "NVIDIA GeForce RTX 5060 Ti", "uuid": "GPU-2222-bbbb"}]


def test_uuids_map_to_this_boots_indices_and_set_the_expected_cards(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices, expected = rh.resolve_devices("cuda:0", ["gpu-2222-BBBB", "GPU-1111-aaaa"], GPUS)
    assert devices == ["cuda:1", "cuda:0"]  # the UUID wins over --device
    assert expected["cuda:1"] == {"uuid": "GPU-2222-bbbb", "name": "NVIDIA GeForce RTX 5060 Ti"}


def test_a_uuid_that_is_gone_is_an_error():
    with pytest.raises(rh.GpuNotFound, match="GPU-9999"):
        rh.resolve_devices("cuda:0", ["GPU-9999"], GPUS)


def test_device_numbers_expect_the_listed_card_unless_cuda_visible_devices_remaps(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert rh.resolve_devices("cuda:1", [], GPUS)[1]["cuda:1"]["uuid"] == "GPU-2222-bbbb"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert rh.resolve_devices("cuda:0", [], GPUS)[1] == {}


def test_check_identity_by_uuid_then_name():
    exp = {"cuda:0": {"uuid": "GPU-1111-aaaa", "name": "A"}}
    assert rh.check_identity(exp, [{"device": "cuda:0", "name": "A", "uuid": "gpu-1111-AAAA"}]) == ""
    assert "not the chosen" in rh.check_identity(exp, [{"device": "cuda:0", "name": "A", "uuid": "GPU-3333-cccc"}])
    assert "not the chosen" in rh.check_identity({"cuda:0": {"uuid": "", "name": "A"}}, [{"device": "cuda:0", "name": "B", "uuid": ""}])
    assert rh.check_identity(exp, [{"device": "cuda:5", "name": "Z", "uuid": "GPU-x"}]) == ""  # not a card we expect anything of


def test_loaded_card_that_is_not_the_chosen_one_is_not_ready(world):
    w = world
    w.info["uuid"] = "GPU-9999-zzzz"
    w.write_prepare()
    h = w.make(expected={"cuda:1": {"uuid": "GPU-2222-bbbb", "name": "Fake 4090"}})
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "not the chosen" in read_json(w.base / "prepare/not_ready.json")["reason"]
    assert not (w.base / "prepare/ready.json").exists() and w.renderer.closed


def test_loaded_card_that_matches_is_ready(world):
    w = world
    ready_state(w, expected={"cuda:1": {"uuid": "GPU-AAAA", "name": "Fake 4090"}})


# ---------------------------------------------------------------- several GPUs: the pool path


class FakePool:
    instances = []

    def __init__(self, devices, log_dir, prefix, stop, stage_factory, scorer_factory=None, renderer=None, on_change=None):
        self.devices, self.stop, self.on_change = devices, stop, on_change
        self.stage_factory, self.scorer_factory = stage_factory, scorer_factory
        self.slots = [SimpleNamespace(device=d, error="") for d in devices]
        self.rounds, self.live, self.closed, self.killed = [], True, False, False
        FakePool.instances.append(self)

    ready = property(lambda self: bool(self.devices))

    def load_all(self, prepare):
        self.prepare = prepare
        return self.slots

    def gpus(self):
        return [{"device": d, "name": f"GPU {d}", "uuid": f"GPU-{i}", "vram_gb": 16.0 + i} for i, d in enumerate(self.devices)]

    def snapshot(self):
        return [{"device": d, "name": f"GPU {d}", "state": "ready"} for d in self.devices]

    def note(self):
        return ""

    def run_round(self, rnd, prompts, state, kind, deadline_s=None, claim=None):
        self.rounds.append((rnd, kind, deadline_s))
        self.claims = getattr(self, "claims", []) + [claim]
        out = Path(rnd["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        renders = []
        for p in prompts:
            f = out / f"{p['name']}.wav"
            f.write_bytes(b"w")
            renders.append({**p, "path": str(f), "seconds": 1.0})
        records = ([{"step": rnd["step"], "probe": p["probe"], "seed": p["seed"], "from_start": 1.0, "style_train": 0.4,
                     "rendered_on": f"box GPU {i % 2}"} for i, p in enumerate(prompts)] if kind == "probe" else [])
        return SimpleNamespace(renders=renders, records=records, seconds=2.0)

    def close(self, wait=None):
        self.closed = True

    def kill_all(self):
        self.killed = True


def test_several_devices_use_the_pool_with_the_shared_factories(world, monkeypatch):
    w = world
    FakePool.instances.clear()
    monkeypatch.setattr(rh.renderpool, "RenderPool", FakePool)
    h = ready_state(w, device="cuda:0,cuda:2")
    ready = read_json(w.base / "prepare/ready.json")
    assert not w.loads  # no in-process Renderer
    pool = FakePool.instances[0]
    assert pool.stage_factory == "rulzmusic.renderhelper:default_stage_factory"
    assert pool.scorer_factory == "rulzmusic.renderhelper:default_scorer_factory"
    assert ready["gpu"] == "GPU cuda:0 + GPU cuda:2" and ready["vram_gb"] == 16.0 and len(ready["gpus"]) == 2
    assert ready["uuid"] == "GPU-0,GPU-1"
    assert h.status.data["gpus"][0]["device"] == "cuda:0"
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}), deadline_s=300)
    drive(h, lambda: (w.base / "done/000001_probe_100").exists())
    assert pool.rounds[-1][1:] == ("probe", 300.0)
    records = read_json(w.base / "done/000001_probe_100/out/scores.json")
    assert {r["rendered_on"] for r in records} == {"box GPU 0", "box GPU 1"}  # each record says which card made it


def test_the_round_clock_starts_after_the_weights_download(world, monkeypatch):
    # review fix: a slow link fetching lora.pt must not use up the round's stall cap
    w = world
    FakePool.instances.clear()
    monkeypatch.setattr(rh.renderpool, "RenderPool", FakePool)
    h = ready_state(w, device="cuda:0,cuda:2")
    orig = h._fetch_lora
    fetched = []

    def slow_fetch(bridge, path):
        got = orig(bridge, path)
        time.sleep(0.2)
        fetched.append(time.monotonic())
        return got

    h._fetch_lora = slow_fetch
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}), deadline_s=300)
    drive(h, lambda: (w.base / "done/000001_probe_100").exists())
    assert FakePool.instances[0].claims[-1] >= fetched[-1]


def test_a_pool_card_that_is_not_the_chosen_one_is_not_ready(world, monkeypatch):
    w = world
    FakePool.instances.clear()
    monkeypatch.setattr(rh.renderpool, "RenderPool", FakePool)
    w.write_prepare()
    h = w.make(device="cuda:0,cuda:2", expected={"cuda:2": {"uuid": "GPU-1234", "name": "x"}})
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "not the chosen" in read_json(w.base / "prepare/not_ready.json")["reason"]
    assert FakePool.instances[0].closed


# ---------------------------------------------------------------- the adapter state


def tiny_nets():
    net = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 2))
    net.requires_grad_(False)
    net[0].weight.requires_grad_(True)
    net[1].bias.requires_grad_(True)
    return {"dit": net}


def test_apply_adapter_state_copies_in_place_and_keeps_the_parameter_objects():
    nets = tiny_nets()
    w0, b1 = nets["dit"][0].weight, nets["dit"][1].bias
    state = {"dit.0.weight": torch.full((3, 2), 2.0), "dit.1.bias": torch.full((2,), -1.0)}
    assert rh.apply_adapter_state(nets, state) == 2
    assert nets["dit"][0].weight is w0 and torch.equal(w0.data, torch.full((3, 2), 2.0))  # the optimizer's objects
    assert torch.equal(b1.data, torch.full((2,), -1.0))
    short = {"0.weight": torch.zeros(3, 2), "1.bias": torch.zeros(2)}  # the net's own names work for one net
    assert rh.apply_adapter_state(nets, short) == 2


@pytest.mark.parametrize("state, why", [
    ({"dit.0.weight": torch.zeros(3, 2)}, "cover 1 of the model's 2"),
    ({"dit.0.weight": torch.zeros(3, 2), "dit.1.bias": torch.zeros(2), "dit.1.weight": torch.zeros(2, 3)}, "no place"),
    ({"dit.0.weight": torch.zeros(4, 2), "dit.1.bias": torch.zeros(2)}, "shape"),
    ({"dit.0.weight": torch.full((3, 2), float("nan")), "dit.1.bias": torch.zeros(2)}, "finite"),
    ({"dit.0.weight": torch.zeros(3, 2, dtype=torch.long), "dit.1.bias": torch.zeros(2)}, "floating"),
    ({"dit.0.weight": "tensor", "dit.1.bias": torch.zeros(2)}, "floating"),
    ({}, "empty"),
])
def test_apply_adapter_state_refusals_leave_the_weights_untouched(state, why):
    nets = tiny_nets()
    before = [p.detach().clone() for p in nets["dit"].parameters()]
    with pytest.raises(rh.RoundRefused, match=why):
        rh.apply_adapter_state(nets, state)
    assert all(torch.equal(a, b) for a, b in zip(before, nets["dit"].parameters()))


def test_load_adapter_file_is_weights_only():
    state = rh.load_adapter_file(lora_bytes({"a": torch.ones(2)}))
    assert torch.equal(state["a"], torch.ones(2))


# ---------------------------------------------------------------- the Renderer class (amendment 11)


class FakeStage:
    """Writes a WAV per prompt under out_dir/step-NNNNNN/ like the families' stage.render; records every call."""

    def __init__(self):
        self.calls = []
        self.injected = {}

    def render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        self.calls.append({"names": [p["name"] for p in prompts], "seed": seed, "seconds": seconds, "steps": steps,
                           "guidance": guidance, "step": step, "training": nets["dit"].training})
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        for p in prompts:
            f = folder / f"{p['name']}.wav"
            f.write_bytes(f"{p['name']}@{seed}".encode())
            yield {"step": step, "name": p["name"], "path": str(f), "seconds": float(seconds)}


class FakeScorer:
    def __init__(self):
        self.calls, self.closed = [], False

    def score_set(self, step, renders):
        self.calls.append((step, renders))
        return [{"step": step, "probe": r["probe"], "probe_id": r["id"], "seed": r["seed"], "path": r["path_out"]} for r in renders]

    def close(self):
        self.closed = True


def make_renderer(monkeypatch, tmp_path, scorer=True):
    stage, sc = FakeStage(), FakeScorer()
    nets = tiny_nets()
    monkeypatch.setattr(rh, "device_info", lambda device: {"gpu": "Fake 5090", "vram_gb": 32.0, "uuid": "GPU-abc"})
    monkeypatch.setattr(rh, "release_gpu", lambda: None)
    r = rh.Renderer(lambda prepare, device: (stage, nets), (lambda prepare, device: sc) if scorer else None, "cuda:0", host="box")
    return r, stage, sc, nets


def rnd_for(tmp_path, **kw):
    return {"kind": "probe", "step": 100, "seconds": 20.0, "steps": 30, "guidance": 5.0, "seed": 42,
            "out_dir": str(tmp_path / "out"), **kw}


def test_renderer_load_reports_the_card_and_remembers_where_it_renders(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    assert r.load({}) == {"gpu": "Fake 5090", "vram_gb": 32.0, "uuid": "GPU-abc"}
    assert r.rendered_on == "box Fake 5090"


def test_renderer_renders_each_seed_with_its_own_call_and_names_the_files_by_prompt(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    r.load({})
    prompts = [{"name": "a_s1", "caption": "A", "lyrics": "l", "seed": 1, "probe": "a", "id": "a"},
               {"name": "b_s2", "caption": "B", "lyrics": "", "seed": 2, "probe": "b", "id": "b"},
               {"name": "c_s1", "caption": "C", "lyrics": "", "seed": 1, "probe": "c", "id": "c"}]
    out = r.render(rnd_for(tmp_path), prompts, None)
    assert [x["name"] for x in out] == ["a_s1", "b_s2", "c_s1"]  # prompt order whatever the grouping
    assert [c["seed"] for c in stage.calls] == [1, 2] and stage.calls[0]["names"] == ["a_s1", "c_s1"]
    assert all(c["steps"] == 30 and c["guidance"] == 5.0 and c["seconds"] == 20.0 and not c["training"] for c in stage.calls)
    assert [Path(x["path"]).name for x in out] == ["a_s1.wav", "b_s2.wav", "c_s1.wav"]
    assert Path(out[1]["path"]).read_bytes() == b"b_s2@2"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a_s1.wav", "b_s2.wav", "c_s1.wav"]  # no step folders left
    assert r.nets["dit"].training is True  # the mode it had is back (eval_mode)


def test_a_split_round_gives_the_same_song_seeds_as_an_unsplit_one(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    r.load({})
    prompts = [{"name": f"p{i}_s{s}", "caption": "", "lyrics": "", "seed": s, "probe": f"p{i}", "id": f"p{i}"}
               for s in (42, 7) for i in range(3)]
    whole = r.render(rnd_for(tmp_path), prompts, None)
    seen_whole = {x["name"]: Path(x["path"]).read_bytes() for x in whole}
    r2, stage2, _, _ = make_renderer(monkeypatch, tmp_path)
    r2.load({})
    chunks = [prompts[:2], prompts[2:5], prompts[5:]]  # what a pool deals to its GPUs
    seen_split = {}
    for n, chunk in enumerate(chunks):
        for x in r2.render(rnd_for(tmp_path, out_dir=str(tmp_path / f"o{n}")), chunk, None):
            seen_split[x["name"]] = Path(x["path"]).read_bytes()
    assert seen_split == seen_whole


def test_renderer_loads_state_in_place_before_rendering(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    r.load({})
    state = {"dit.0.weight": torch.full((3, 2), 3.0), "dit.1.bias": torch.full((2,), 4.0)}
    r.render(rnd_for(tmp_path), [{"name": "a", "caption": "", "lyrics": "", "seed": 1, "probe": "a", "id": "a"}], state)
    assert torch.equal(nets["dit"][0].weight.data, torch.full((3, 2), 3.0))
    with pytest.raises(rh.RoundRefused):  # a state that does not fit is refused before anything renders
        r.render(rnd_for(tmp_path), [{"name": "a", "caption": "", "lyrics": "", "seed": 1, "probe": "a", "id": "a"}],
                 {"dit.0.weight": torch.zeros(3, 2)})
    assert len(stage.calls) == 1


def test_renderer_negative_step_renders_as_step_zero_and_scores_as_given(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    r.load({})
    rnd = rnd_for(tmp_path, step=rh.SELFCHECK_STEP)
    renders = r.render(rnd, [{"name": "a", "caption": "c", "lyrics": "[Instrumental]", "seed": 1, "probe": "a", "id": "a", "own": None}], None)
    assert stage.calls[0]["step"] == 0
    records = r.score(rnd, renders)
    assert sc.calls[0][0] == rh.SELFCHECK_STEP
    item = sc.calls[0][1][0]
    assert item["probe"] == "a" and item["seed"] == 1 and item["caption"] == "c" and item["path_out"] == "a.wav"
    assert records[0]["rendered_on"] == "box Fake 5090"


def test_renderer_without_a_scorer_gives_bare_records(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path, scorer=False)
    r.load({})
    renders = r.render(rnd_for(tmp_path), [{"name": "a", "caption": "", "lyrics": "", "seed": 1, "probe": "a", "id": "a"}], None)
    records = r.score(rnd_for(tmp_path), renders)
    assert len(records) == 1 and records[0]["rendered_on"] == "box Fake 5090" and "style_train" not in records[0]


def test_renderer_fails_when_the_stage_makes_fewer_songs_and_close_releases(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    r.load({})
    stage.render = lambda *a, **k: iter([])
    with pytest.raises(RuntimeError, match="0 songs for 1"):
        r.render(rnd_for(tmp_path), [{"name": "a", "caption": "", "lyrics": "", "seed": 1}], None)
    r.close()
    assert sc.closed and r.stage is None and r.scorer is None


def test_scores_seen_names_what_produced_values():
    recs = [{"style_train": 0.2, "wer": None, "aesthetics": None, "melody": None, "lyrics": None}]
    assert rh.scores_seen(recs, ["clap", "lyrics", "aesthetics", "memorization"]) == ["clap"]
    silent = [{"style_train": 0.2, "wer": None, "transcript": ""}]  # Whisper ran on instrumental songs and heard nothing
    assert rh.scores_seen(silent, ["clap", "lyrics"]) == ["clap", "lyrics"]
    recs = [{"aesthetics": {"a": 1.0}, "melody": 0.1, "wer": 0.2}]
    assert rh.scores_seen(recs, ["clap", "lyrics", "aesthetics", "memorization"]) == ["lyrics", "aesthetics", "memorization"]


# ---------------------------------------------------------------- the status file and the command line


def test_status_file_is_rewritten_and_closes_with_stopped(tmp_path):
    s = rh.Status(tmp_path / "x" / "42.json", "42", "cuda:0")
    s.update(state="ready", message="hi")
    assert read_json(tmp_path / "x/42.json")["state"] == "ready"
    with pytest.raises(ValueError):
        s.update(state="bogus")
    s.close(state="stopped", message="Stopped.")
    s.update(state="ready")
    assert read_json(tmp_path / "x/42.json")["state"] == "stopped"


def test_state_dir_is_under_the_music_state_home(monkeypatch, tmp_path):
    monkeypatch.setenv("RULZMUSIC_VAST_HOME", str(tmp_path / "home"))
    assert rh.state_dir() == tmp_path / "home" / "render_helper"
    assert ctl.status_dir() == tmp_path / "home" / "render_helper"


def test_parse_args_and_defaults():
    a = rh.parse_args(["--instance", "7", "--gpu-uuid", "GPU-a, GPU-b", "--device", "cuda:3"])
    assert a.instance == "7" and a.gpu_uuid == "GPU-a, GPU-b" and a.device == "cuda:3"
    assert rh.split_devices("cuda:1, cuda:1,cuda:3") == ["cuda:1", "cuda:3"]


def test_main_list_gpus_prints_json_and_loads_nothing(monkeypatch, capsys):
    monkeypatch.setattr(rh, "list_gpus", lambda: [{"index": 0, "name": "X", "uuid": "GPU-1"}])
    assert rh.main(["--list-gpus"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["uuid"] == "GPU-1"


def test_main_with_a_vanished_uuid_writes_an_error_status_and_exits(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rh, "list_gpus", lambda: GPUS)
    code = rh.main(["--instance", "5", "--gpu-uuid", "GPU-9999", "--status-file", str(tmp_path / "s.json")])
    assert code == 2 and "not in this PC any more" in read_json(tmp_path / "s.json")["message"]


# ---------------------------------------------------------------- the control for the WebUI (ported from RT's tests)


CTL_GPUS = [{"index": 0, "name": "RTX 5090", "uuid": "GPU-1111-aaaa", "total_gb": 32.0, "free_gb": 30.0},
            {"index": 1, "name": "RTX 5060 Ti", "uuid": "GPU-2222-bbbb", "total_gb": 16.0, "free_gb": 15.0}]


class FakeIO:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.code = cmd, kw, None
        self.stdin = FakeIO()
        self.terminated = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = 0

    def kill(self):
        self.code = -9

    def wait(self, timeout=None):
        if self.code is None:
            self.code = 0
        return self.code


@pytest.fixture
def helpers(tmp_path):
    procs = []

    def popen(cmd, **kw):
        p = FakeProc(cmd, **kw)
        procs.append(p)
        return p

    h = ctl.RenderHelpers(tmp_path / "status", popen=popen)
    h.procs = procs
    yield h
    for e in h._procs.values():
        ctl._close(e["proc"].stdin, e.get("log"))


def test_parse_gpus_keeps_uuid_and_skips_log_lines():
    text = "INFO loading\n" + json.dumps(CTL_GPUS) + "\n"
    gpus = ctl.parse_gpus(text)
    assert gpus[1]["uuid"] == "GPU-2222-bbbb" and gpus[0]["total_gb"] == 32.0
    assert ctl.gpu_label(gpus[0]) == "0: RTX 5090 (32 GB)"
    with pytest.raises(ValueError):
        ctl.parse_gpus("no json here")


def test_command_line_uses_uuids_else_device_numbers(tmp_path):
    cmd = ctl.helper_command(7, CTL_GPUS, tmp_path / "7.json")
    assert cmd[1:5] == ["-m", "rulzmusic.renderhelper", "--instance", "7"]
    assert cmd[cmd.index("--gpu-uuid") + 1] == "GPU-1111-aaaa,GPU-2222-bbbb" and "--device" not in cmd
    bare = ctl.helper_command(7, [{"index": 1}, {"index": 3}], tmp_path / "7.json")
    assert bare[bare.index("--device") + 1] == "cuda:1,cuda:3" and "--gpu-uuid" not in bare
    assert bare[-2:] == ["--status-file", str(tmp_path / "7.json")]


def test_start_refuses_a_gpu_another_helper_uses_by_uuid_and_stop_ends_it(helpers):
    helpers.start(1, [CTL_GPUS[0]])
    assert helpers.running(1) and helpers.gpu_of(1) == ["1111-aaaa"]
    with pytest.raises(ctl.Refused, match="already rendering for instance 1"):
        helpers.start(2, [CTL_GPUS[1], CTL_GPUS[0]])  # one shared GPU refuses the whole start
    assert not helpers.running(2)
    # the same card under another index number (the numbering changed) is still the same card
    with pytest.raises(ctl.Refused):
        helpers.start(2, [{**CTL_GPUS[0], "index": 3}])
    assert helpers.gpu_user(CTL_GPUS[0]) == "1" and helpers.gpu_user(CTL_GPUS[0], except_instance=1) is None
    helpers.start(2, [CTL_GPUS[1]])
    with pytest.raises(ctl.Refused, match="already running"):
        helpers.start(2, [CTL_GPUS[1]])
    helpers.stop(1)
    assert not helpers.running(1) and helpers.procs[0].stdin.closed
    helpers.start(3, [CTL_GPUS[0]])  # free again


def test_gpus_without_a_uuid_are_told_apart_by_index(helpers):
    helpers.start(1, [{"index": 0, "name": "A", "uuid": ""}])
    with pytest.raises(ctl.Refused):
        helpers.start(2, [{"index": 0, "name": "A", "uuid": ""}])
    helpers.start(2, [{"index": 1, "name": "B", "uuid": ""}])


def test_nothing_picked_is_refused(helpers):
    with pytest.raises(ctl.Refused, match="Pick a GPU"):
        helpers.start(1, [])


def test_start_runs_in_the_app_folder_with_a_stdin_pipe_and_clears_an_old_status(helpers, tmp_path):
    (tmp_path / "status").mkdir()
    (tmp_path / "status" / "1.json").write_text('{"state": "ready"}')
    helpers.start(1, [CTL_GPUS[0]])
    p = helpers.procs[0]
    assert p.kw["cwd"] == str(ctl.ROOT) and p.kw["stdin"] == subprocess.PIPE
    assert not (tmp_path / "status" / "1.json").exists()


def test_stop_is_not_an_error_and_a_crash_is(helpers):
    helpers.start(1, [CTL_GPUS[0]])
    helpers.stop(1)
    v = helpers.view(1)
    assert v["word"] == "Stopped" and v["running"] is False
    helpers.start(2, [CTL_GPUS[1]])
    helpers.procs[-1].code = 3
    assert helpers.view(2)["word"] == "Error"


def test_list_gpus_runs_the_cli_once_and_caches(tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps(CTL_GPUS), stderr="")

    h = ctl.RenderHelpers(tmp_path, run=run)
    assert h.list_gpus()[0][0]["uuid"] == "GPU-1111-aaaa"
    h.list_gpus()
    assert len(calls) == 1 and calls[0][1:] == ["-m", "rulzmusic.renderhelper", "--list-gpus"]
    h.list_gpus(force=True)
    assert len(calls) == 2


def test_list_gpus_failures_are_plain(tmp_path):
    h = ctl.RenderHelpers(tmp_path, run=lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="boom\nnvidia-smi missing"))
    gpus, err = h.list_gpus()
    assert gpus == [] and err == "nvidia-smi missing"
    h = ctl.RenderHelpers(tmp_path, run=lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="[]", stderr=""))
    assert h.list_gpus()[1] == "No GPU was found on this PC."


def test_status_words_icons_and_text():
    v = ctl.status_view({"state": "rendering", "job": "run1", "rounds_done": 3, "last_seconds": 41.2, "behind": 1,
                         "message": "Rendering x", "time": time.time()}, True)
    assert v["word"] == "Rendering" and "3 rounds done" in v["text"] and "last 41.2 s" in v["text"] and "1 behind" in v["text"]
    stale = ctl.status_view({"state": "ready", "time": time.time() - 100}, True)
    assert stale["level"] == "warn" and "no news" in stale["text"]
    pool = ctl.status_view({"state": "ready", "time": time.time(),
                            "gpus": [{"device": "cuda:0", "state": "ready"}, {"device": "cuda:1", "state": "dropped"}]}, True)
    assert "1 of 2 GPUs" in pool["text"] and pool["gpus"][1]["word"] == "Dropped"
    assert ctl.status_view(None, False)["word"] == "Stopped"


def test_starts_at_once_do_not_both_pass_the_checks(tmp_path):
    gate = threading.Event()

    def popen(cmd, **kw):
        gate.wait(1)  # a slow start: the other thread's checks run meanwhile
        return FakeProc(cmd, **kw)

    h = ctl.RenderHelpers(tmp_path, popen=popen)
    results = []

    def go(iid):
        try:
            h.start(iid, [CTL_GPUS[0]])
            results.append("ok")
        except ctl.Refused:
            results.append("refused")

    threads = [threading.Thread(target=go, args=(i,)) for i in (1, 2)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(5)
    assert sorted(results) == ["ok", "refused"]
    for e in h._procs.values():
        ctl._close(e["proc"].stdin, e.get("log"))


def test_main_module_runs_without_torch_for_list_gpus_only_in_a_child(tmp_path):
    """python -m rulzmusic.renderhelper --list-gpus starts (no instance needed); here with nvidia-smi absent from PATH
    the torch fallback may find no GPU: either way it prints a JSON list and loads no model."""
    app = Path(rh.__file__).resolve().parent.parent
    env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1"}
    r = subprocess.run([sys.executable, "-m", "rulzmusic.renderhelper", "--list-gpus"], cwd=app, capture_output=True,
                       text=True, timeout=120, env=env)
    assert r.returncode == 0 and isinstance(json.loads(r.stdout[r.stdout.index("["):]), list)


# ---------------------------------------------------------------- against the trainer's side (the real remoterender and Scorer)


def test_the_real_remoterender_state_round_trips_into_the_renderer_nets():
    from rulzmusic import remoterender

    live, other = tiny_nets(), tiny_nets()
    torch.nn.init.constant_(live["dit"][0].weight, 0.25)
    torch.nn.init.constant_(live["dit"][1].bias, -0.5)
    payload = remoterender.state_to_bytes(remoterender.adapter_state(live))  # what the trainer writes as lora.pt
    state = rh.load_adapter_file(payload)
    assert rh.apply_adapter_state(other, state) == 2
    assert torch.equal(other["dit"][0].weight, live["dit"][0].weight) and torch.equal(other["dit"][1].bias, live["dit"][1].bias)


def test_the_real_remoterender_names_agree_with_the_helpers():
    from rulzmusic import remoterender

    assert rh.remote() is remoterender and remoterender.PROTOCOL == 1
    assert remoterender.render_hash("acestep15") == remoterender.render_hash("acestep15")
    for name in ("in_style_s42", "held_out_1_s7", "custom_my.song-2_s1", "a" * 120):
        assert remoterender.safe_name(name) and rh.safe_name(name)
    for name in ("", "a/b", "..", "CON", "nul.x", "x:y", "a b", "dot.", "a" * 121):
        assert not rh.safe_name(name)


def test_default_scorer_factory_builds_a_scorer_from_exported_references(tmp_path):
    import numpy as np

    from rulzmusic.probes import ProbeSettings, Scorer

    settings = ProbeSettings.from_dict({"seeds": [1], "scores": ["clap"]})
    src = Scorer(tmp_path, settings, train_rels=["a.wav"], held_out=[], baseline={"p": {"1": {"vector": [1.0, 0.0]}}},
                 factories={})
    src.train_vectors = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    src.refs_ready = True
    src.prompts = [{"name": "p", "id": "p", "caption": "c", "lyrics": "", "own": None}]
    refs = tmp_path / "refs"
    src.export_references(refs)
    prepare = {"refs_dir": str(refs), "hf_cache_dir": "",
               "probes": {"seeds": [1], "neutral": "n", "scores": ["clap"], "held_out": []}}
    scorer = rh.default_scorer_factory(prepare, "cpu")
    assert scorer.refs_ready and len(scorer.train_vectors) == 2 and scorer.baseline["p"]["1"]["vector"] == [1.0, 0.0]
    assert rh.default_scorer_factory({**prepare, "refs_dir": None}, "cpu") is None  # a run that exported nothing


def test_a_run_without_references_is_ready(world):
    w = world
    w.prep.update(refs=None, refs_meta=None)
    ready_state(w)
    local, _ = w.loads[0]
    assert local["refs_dir"] is None and (w.base / "prepare/ready.json").exists()


def test_scores_the_instance_cannot_make_either_count_as_covered(world):
    w = world
    (w.base / "prepare" / "refs.json").write_text(json.dumps({"broken": ["memorization", "aesthetics"], "instrumental": True}))
    ready_state(w)
    ready = read_json(w.base / "prepare/ready.json")
    # clap was seen; memorization and aesthetics are broken on the instance too, lyrics is never scored for an instrumental run
    assert ready["scores"] == ["clap", "memorization", "lyrics", "aesthetics"]


def test_a_score_this_pc_cannot_make_is_left_out_so_the_instance_scores_it(world):
    w = world
    ready_state(w)
    assert read_json(w.base / "prepare/ready.json")["scores"] == ["clap"]  # the fake scorer only made CLAP values


def test_a_run_without_probes_is_ready_and_sample_rounds_go(world):
    w = world
    w.prep["probes"] = None  # a run with no probes section: A's prepare.json says so
    w.prep["refs"] = w.prep["refs_meta"] = None
    h = ready_state(w)
    ready = read_json(w.base / "prepare/ready.json")
    assert ready["selfcheck"]["status"] == "skipped" and ready["scores"] == [] and ready["set_seconds"] == {}
    assert ready["kinds"] == ["probe", "sample"]
    w.add_round("000001_sample_100", "sample", 100, prompts=[{"name": "a_song", "caption": "c", "lyrics": "", "probe": None,
                                                              "id": None, "seed": 42, "own": None}],
                lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000001_sample_100").exists())
    assert (w.base / "done/000001_sample_100/out/a_song.wav").exists()


def test_a_job_name_with_a_leading_dash_or_underscore_is_looked_after(world):
    assert rh.job_ok("-run") and rh.job_ok("_run") and rh.job_ok("my-song.v2")
    assert not rh.job_ok("") and not rh.job_ok("..") and not rh.job_ok("a/b") and not rh.job_ok("CON") and not rh.job_ok("x:y")


# ---------------------------------------------------------------- reconnecting


def test_connect_failures_back_off_and_a_good_connection_resets(world):
    w = world
    fails = {"n": 3}

    def connect():
        if fails["n"]:
            fails["n"] -= 1
            raise rh.Disconnected("no route")
        return w.connect_ok()

    w.connect_ok = w.connect
    opts = rh.Options(instance="42", device="cuda:1", status_file=w.tmp / "status.json", work_dir=w.tmp / "work")
    h = rh.Helper(opts, connect)
    w.helper = h
    waits, now = [], 1000.0
    for _ in range(3):
        h.tick(now=now)
        waits.append(round(h.next_connect - now))
        now = h.next_connect
    assert waits == [2, 5, 10]  # the backoff steps
    assert h.status.data["state"] == "connecting" and "no route" in h.status.data["message"]
    h.tick(now=h.next_connect - 1)  # too early: no new try
    assert fails["n"] == 0 and h.hb is None
    h.tick(now=h.next_connect + 1)
    assert h.hb is not None and h.tries == 0
    assert h.status.data["state"] == "idle" or h.status.data["state"] == "preparing"


def test_the_main_connection_dropping_reconnects(world):
    w = world
    h = w.make()
    h.tick()
    first = h.hb
    first.closed = True  # the line went
    h.tick()
    assert h.hb is None and h.status.data["state"] == "connecting"
    h.tick()
    assert h.hb is not None and h.hb is not first


def test_the_workers_connection_dropping_mid_round_is_reported_and_recovers(world):
    w = world
    h = ready_state(w)
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    orig = w.renderer.render

    def render(rnd, prompts, state=None):
        out = orig(rnd, prompts, state)
        h.wb.closed = True  # the worker's line dies before the upload
        return out

    w.renderer.render = render
    drive(h, lambda: h.status.data["state"] == "connecting" and not h._busy())
    assert h.wb is None and h.rounds_done == 0
    assert (w.base / "claimed/000001_probe_100").exists()  # until the next look finds it (test_audit2_render.py)
    assert not (w.base / "done/000001_probe_100").exists()


def test_shutdown_writes_stopped_and_closes_both_connections(world):
    w = world
    h = ready_state(w)
    hb, wb = h.hb, h.wb
    h.shutdown()
    assert read_json(w.tmp / "status.json")["state"] == "stopped"
    assert hb.closed and wb.closed and h.hb is None and h.wb is None


def test_spawn_prefers_cipher(monkeypatch):
    commands = []

    class Proc:
        stdin = SimpleNamespace(write=lambda data: None, flush=lambda: None)
        stdout = None
        stderr = None

    monkeypatch.setattr(rh.subprocess, "Popen", lambda command, **kwargs: commands.append(command) or Proc())
    monkeypatch.setattr(rh.Bridge, "call", lambda *args, **kwargs: ({}, b""))
    connector = rh.SshConnector(None)
    monkeypatch.setattr(connector.remote, "ssh_command", lambda conn, key: ["ssh", "host"])
    connector._spawn({"host": "host", "port": 22})
    assert commands[0][:4] == ["ssh", "-c", "^aes128-gcm@openssh.com", "host"]  # options before the host
    assert "RulzMusicTrainer" in commands[0][-1]  # MT's install folder on the instance


# ---------------------------------------------------------------- against B's real bridge, over a subprocess pipe


@pytest.fixture
def real(world):
    """The same world, but the helper talks to scripts/vast/rulz_render_bridge.py in a subprocess (started with the
    helper's own bootstrap) in a tmp install folder with an output/ and the .webui_job.json of a running job."""
    import os
    import shutil

    install = world.tmp / "install"
    shutil.copytree(world.root, install / "output")
    job = install / "output" / "job"
    (install / ".webui_job.json").write_text(json.dumps({"pid": os.getpid(), "job_dir": str(job)}))
    world.root, world.base = install / "output", job / "remote_render"
    conns = []

    def connect():
        proc = subprocess.Popen([sys.executable, "-c", rh.BOOTSTRAP], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=install)
        bridge = rh.Bridge(proc)
        script = rh.BRIDGE_FILE.read_bytes()
        proc.stdin.write(struct.pack(">I", len(script)) + script)
        proc.stdin.flush()
        bridge.call("hello", protocol=1)
        conns.append(bridge)
        return bridge

    world.connect = connect
    world.write_prepare = lambda: (world.base / "prepare" / "prepare.json").write_text(json.dumps(world.prep))

    def add_round(name, kind, step, prompts=None, lora=b"lora", **extra):
        d = world.base / "rounds" / name
        d.mkdir(parents=True)
        prompts = prompts or [{"name": f"{p['name']}_s42", "caption": p["caption"], "lyrics": p["lyrics"], "probe": p["name"],
                               "id": p["id"], "seed": 42, "own": None} for p in PROBES]
        (d / "round.json").write_text(json.dumps({"protocol": 1, "run_token": TOKEN, "seq": 1, "kind": kind, "step": step,
                                                  "prompts": prompts, "seconds": 30.0, "steps": 50, "guidance": 7.0,
                                                  "seed": 42, **extra}))
        (d / "lora.pt").write_bytes(lora)

    world.add_round = add_round
    world.make_real = lambda **kw: rh.Helper(rh.Options(instance="42", device="cuda:1", status_file=world.tmp / "status.json",
                                                         work_dir=world.tmp / "work", **kw), connect)
    yield world
    for b in conns:
        b.close()


def real_ready(w):
    w.write_prepare()
    h = w.make_real()
    w.helper = h
    h._drop_hb = h._drop_hb  # (the fixture's teardown closes whatever is open)
    drive(h, lambda: (w.base / "prepare/ready.json").exists())
    return h


def test_real_bridge_prepare_round_done_and_heartbeat(real):
    w = real
    h = real_ready(w)
    assert read_json(w.base / "prepare/ready.json")["scores"] == ["clap"]
    h.tick()
    beat = read_json(w.base / "helper.json")
    assert beat["run_token"] == TOKEN and beat["host"] == h.host and beat["gpu"] == "Fake 4090" and beat["time"] > 0
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000001_probe_100").exists())
    out = w.base / "done/000001_probe_100/out"
    assert sorted(p.name for p in out.iterdir()) == ["in_style_s42.wav", "neutral_s42.wav", "scores.json"]
    assert len(read_json(out / "scores.json")) == 2 and h.rounds_done == 1


def test_real_bridge_refuses_a_name_that_is_not_plain_and_the_helper_never_sends_one(real):
    w = real
    h = real_ready(w)
    bridge = h._bridge()
    with pytest.raises(rh.BridgeError):
        bridge.put("job/remote_render/claimed/x/out/C:evil.wav", b"x")  # B refuses colons and device names
    w.add_round("000001_probe_100", "probe", 100, prompts=[{"name": "CON", "caption": "", "lyrics": "", "probe": "p", "id": "p", "seed": 1}],
                lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "failed/000001_probe_100").exists())
    assert "plain name" in read_json(w.base / "failed/000001_probe_100/error.json")["error"]


def test_real_bridge_take_back_while_rendering_drops_the_songs(real):
    w = real
    h = real_ready(w)
    w.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    orig = w.renderer.render

    def render(rnd, prompts, state=None):
        out = orig(rnd, prompts, state)
        (w.base / "claimed/000001_probe_100").rename(w.base / "abandoned/000001_probe_100")  # the trainer's take-back
        return out

    (w.base / "abandoned").mkdir(exist_ok=True)
    w.renderer.render = render
    drive(h, lambda: "taken back" in h.status.data["message"] and not h._busy())  # B's own "the round is gone" text
    assert not (w.base / "done/000001_probe_100").exists() and h.rounds_done == 0
    assert not (w.base / "failed/000001_probe_100").exists()  # not a failure: the trainer already has it
    w.renderer.render = orig
    w.add_round("000002_probe_200", "probe", 200, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000002_probe_200").exists())  # and the helper goes on


def test_real_bridge_uploads_over_several_connections(real):
    w = real
    h = real_ready(w)
    prompts = [{"name": f"song{i}", "caption": "", "lyrics": "", "probe": f"song{i}", "id": f"song{i}", "seed": 1} for i in range(8)]
    w.add_round("000001_sample_10", "sample", 10, prompts=prompts, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: (w.base / "done/000001_sample_10").exists())
    assert len(list((w.base / "done/000001_sample_10/out").glob("*.wav"))) == 8 and len(h.range_bridges) == rh.UPLOAD_STREAMS - 1


def test_renderer_loads_raw_lora_bytes_weights_only(monkeypatch, tmp_path):
    r, stage, sc, nets = make_renderer(monkeypatch, tmp_path)
    r.load({})
    state = {"dit.0.weight": torch.full((3, 2), 5.0), "dit.1.bias": torch.full((2,), 6.0)}
    r.render(rnd_for(tmp_path), [{"name": "a", "caption": "", "lyrics": "", "seed": 1, "probe": "a", "id": "a"}], lora_bytes(state))
    assert torch.equal(nets["dit"][0].weight.data, torch.full((3, 2), 5.0))


# ---------------------------------------------------------------- review fix: reply sizes from the instance are capped


class _Pipe:
    def __init__(self, data):
        import io

        self.stdin, self.stdout, self.stderr = io.BytesIO(), io.BytesIO(data), None

    def poll(self):
        return None


def _bridge_with(data):
    b = rh.Bridge.__new__(rh.Bridge)
    b.proc, b.lock, b.errors = _Pipe(data), threading.Lock(), []
    return b


def test_a_reply_header_or_body_over_the_cap_ends_the_connection():
    huge_header = rh.MAGIC + struct.pack(">I", rh.MAX_REPLY_HEADER + 1)
    with pytest.raises(rh.Disconnected, match="reply header"):
        _bridge_with(huge_header).call("size", path="x")
    head = json.dumps({"ok": True}).encode()
    long_body = rh.MAGIC + struct.pack(">I", len(head)) + head + struct.pack(">Q", 10)
    with pytest.raises(rh.Disconnected, match="over the 4 asked for"):
        _bridge_with(long_body).get("x", offset=0, length=4)
    ok = rh.MAGIC + struct.pack(">I", len(head)) + head + struct.pack(">Q", 4) + b"abcd"
    assert _bridge_with(ok).get("x", offset=0, length=4) == b"abcd"
