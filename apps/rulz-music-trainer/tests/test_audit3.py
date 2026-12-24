"""Fixes of the third audit (2026-12) outside the WebUI's pages. Each test fails on the code before its fix. No network,
no vast.ai, no GPU."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from test_bucket_sync import needs_bash, BASH
from test_cli import CliFakeStage, _song
from test_render_helper import FakeBridge, TOKEN, drive, read_json, ready_state, world  # noqa: F401
from test_vast_remote import PipeRemote

from rulzmusic import comfy_workflow, extract_finetune, notify, publish
from rulzmusic import renderhelper as rh
from rulzmusic import train as cli
from rulzmusic.core import loop as L
from rulzmusic.core.config import LoopConfig
from rulzmusic.families.acestep15.settings import AceStepSettings
from rulzmusic.families.heartmula.settings import HeartMuLaSettings
from rulzmusic.families.yue2.settings import YuE2Settings
from rulzmusic.prep import analysis, duplicates, omni, store
from rulzmusic.runsettings import RunConfig, SampleSettings, check_resume
from rulzmusic.webui import audio, jobs, tryit_page
from rulzmusic.webui import runconfig as rc

import rulz_fleet
import rulz_market
import rulz_remote

APP = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- a training run

class RenderStage(CliFakeStage):
    """Renders a file per prompt; `hook(step)` runs after each set."""
    hook = None

    def render(self, nets, prompts, seconds, seed, steps, guidance, out, step):
        folder = Path(out) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        for p in prompts:
            f = folder / f"{p['name']}.wav"
            f.write_bytes(b"x")
            yield {"step": step, "name": p["name"], "path": str(f), "seconds": 1}
        if self.hook:
            self.hook(step)


def go(tmp_path, stage=None, **extra):
    for i in range(2):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))
    stage = stage or RenderStage()
    cfg = {"family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "job"), "name": "t",
           "train": {"steps": 4, "timestep_mode": "uniform"}, **extra}
    return cli.run(cli.RunConfig.from_dict(cfg), job_dir=tmp_path / "job",
                   family_factory=lambda c: (SimpleNamespace(settings=SimpleNamespace(variant="v")), stage))


def test_a_cache_folder_with_other_pt_files_keeps_them(tmp_path):
    cache = tmp_path / "models"
    cache.mkdir()
    (cache / "my-model.pt").write_bytes(b"precious")
    (cache / "old.wav-0123456789.pt").write_bytes(b"a cache entry of an older version")
    go(tmp_path, cache_dir=str(cache))
    assert (cache / "my-model.pt").read_bytes() == b"precious"
    assert not (cache / "old.wav-0123456789.pt").exists()


@pytest.mark.parametrize("what", ["sidecar", "folder"])
def test_the_dataset_may_break_or_go_while_the_run_trains(tmp_path, what):
    stage = RenderStage()

    def hook(step):
        if step == 0 and what == "sidecar":
            (tmp_path / "data" / "s0.json").write_text('{ "caption": ')
        elif step == 0:
            (tmp_path / "data").rename(tmp_path / "moved")

    stage.hook = hook
    go(tmp_path, stage, samples={"every": 2, "at_start": True})
    status = json.loads((tmp_path / "job" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done" and {s["step"] for s in status["samples"]} == {0, 2, 4}


@pytest.mark.parametrize("name", ["a/b", "../b", "My song: v2", "CON"])
def test_a_name_that_is_no_file_name_is_refused_before_anything_starts(tmp_path, name):
    stage = RenderStage()
    with pytest.raises(ValueError, match="plain file name"):
        go(tmp_path, stage, name=name)
    assert not (tmp_path / "job" / "run_config.json").exists()


def test_a_blank_name_is_the_default_and_a_number_is_text():
    base = {"family": "fake", "dataset": "d", "output_dir": "o"}
    assert [RunConfig.from_dict({**base, "name": n}).name for n in (None, " ", 2024, "x")] == ["lora", "lora", "2024", "x"]


@pytest.mark.parametrize("bad, text", [({"seed": -1}, "seed"), ({"lr": -1e-4}, "lr"), ({"timestep_shift": 0}, "timestep_shift")])
def test_loop_settings_that_fail_late_are_refused_early(bad, text):
    with pytest.raises(ValueError, match=text):
        LoopConfig.from_dict(bad)
    LoopConfig(seed=0, lr=0)


def test_a_missing_delta_to_continue_from_is_refused_at_the_start(tmp_path):
    cfg = RunConfig.from_dict({"family": "acestep15", "dataset": "d", "output_dir": "o",
                               "finetune": {"enabled": True, "resume": str(tmp_path / "gone.safetensors")}})
    with pytest.raises(ValueError, match="no such fine-tune delta"):
        check_resume(cfg)
    (tmp_path / "gone.safetensors").write_bytes(b"x")
    check_resume(cfg)


@pytest.mark.parametrize("bad", [{"rank": 8.5}, {"rank": None}, {"alpha": 0}, {"alpha": None}, {"alpha": "16"},
                                 {"dropout": 1.5}, {"max_seconds": float("nan")}, {"cache_max_seconds": 0}])
def test_acestep_settings_are_checked(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        AceStepSettings(**bad)


@pytest.mark.parametrize("cls", [YuE2Settings, HeartMuLaSettings])
@pytest.mark.parametrize("bad", [{"dropout": 1.5}, {"alpha": float("nan")}, {"max_seconds": float("inf")}])
def test_yue2_and_heartmula_refuse_the_same_numbers(cls, bad):
    with pytest.raises(ValueError):
        cls(**bad)


def test_sample_settings_name_the_bad_value_and_take_blanks_as_defaults():
    s = SampleSettings.from_dict({"every": None, "steps": "20", "seed": ""})
    assert (s.every, s.steps, s.seed) == (250, 20, 42)
    for bad, text in (({"every": "often"}, "samples.every"), ({"seconds": float("nan")}, "samples.seconds")):
        with pytest.raises(ValueError, match=text):
            SampleSettings.from_dict(bad)


@pytest.mark.parametrize("raw, text", [(b"family: x\n\tdataset: y\n", "not valid YAML"), ("name: é".encode("cp1252"), "UTF-8"),
                                       (b"- a\n- b\n", "mapping")])
def test_a_config_that_cannot_be_read_says_so(tmp_path, raw, text, capsys):
    path = tmp_path / "my-config.yaml"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=text):
        RunConfig.from_yaml(path)
    assert cli.check_run_config(path)["ok"] is False


# ---------------------------------------------------------------- checkpoints

def checkpoint(tmp_path, rank):
    torch.manual_seed(0)
    params = {"lora_A": torch.nn.Parameter(torch.randn(rank, 4))}
    opt = torch.optim.AdamW(params.values())
    params["lora_A"].sum().backward()
    opt.step()
    gen, rng = torch.Generator().manual_seed(1), np.random.default_rng(1)
    return params, opt, gen, rng


def test_a_checkpoint_of_another_rank_is_refused_and_a_damaged_file_is_named(tmp_path):
    params, opt, gen, rng = checkpoint(tmp_path, 1)
    path = L.save_checkpoint(tmp_path, 1, params, opt, gen, rng)
    other, opt4, gen4, rng4 = checkpoint(tmp_path, 4)
    before = other["lora_A"].detach().clone()
    with pytest.raises(ValueError, match="another rank"):
        L.load_checkpoint(path, other, opt4, gen4, rng4)
    assert torch.equal(other["lora_A"], before)
    assert L.load_checkpoint(path, params, opt, gen, rng) == 1
    for name in ("trainable.safetensors", "optimizer.safetensors", "rng.safetensors", "state.json"):
        # in a copy: Windows does not let a file be written over that the optimizer's CPU tensors are still mapped from
        damaged = tmp_path / f"damaged-{name}"
        shutil.copytree(path, damaged)
        good = (path / name).read_bytes()
        (damaged / name).write_bytes(good[:len(good) // 2])
        with pytest.raises(ValueError, match=name):
            L.load_checkpoint(damaged, params, opt, gen, rng)


def test_extract_from_a_truncated_delta_is_a_sentence(tmp_path):
    delta = tmp_path / "finetune-delta.safetensors"
    save_file({"w": torch.zeros(64)}, str(delta))
    delta.write_bytes(delta.read_bytes()[:20])
    assert extract_finetune.main([str(delta)]) == 1


# ---------------------------------------------------------------- publish

def real_workflow(family: str, path: Path) -> None:
    if family == "acestep15":
        graph = comfy_workflow.ace_workflow("base", "x.safetensors", "private caption", "private lyric")
    else:
        graph = comfy_workflow.sa3_workflow("small-music-base", "x.safetensors", "private caption")
    path.write_text(json.dumps(graph), encoding="utf-8")


@pytest.mark.parametrize("family", ["acestep15", "stableaudio3"])
def test_the_published_workflow_has_no_caption_or_lyrics(tmp_path, family):
    from test_publish import make_run

    run = make_run(tmp_path, family)
    local = run / "my-style.workflow.json"
    real_workflow(family, local)
    assert "private caption" in local.read_text(encoding="utf-8")
    files = publish.stage(run, "my-style.safetensors", "someone/x", tmp_path / "out")
    sent = (tmp_path / "out" / local.name).read_text(encoding="utf-8")
    assert local.name in files and "private" not in sent and "private caption" in local.read_text(encoding="utf-8")
    before, after = json.loads(local.read_text(encoding="utf-8")), json.loads(sent)
    assert [len(n.get("widgets_values") or []) for n in before["nodes"]] == [len(n.get("widgets_values") or []) for n in after["nodes"]]
    local.write_text("{ broken: private", encoding="utf-8")
    assert local.name not in publish.stage(run, "my-style.safetensors", "someone/x", tmp_path / "out2")
    assert not (tmp_path / "out2" / local.name).exists()
    assert "ready workflow" in (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "ready workflow" not in (tmp_path / "out2" / "README.md").read_text(encoding="utf-8")


def test_publish_on_the_command_line_says_what_went_wrong(tmp_path, monkeypatch, caplog):
    def refuse(*a, **k):
        raise ConnectionError("no route")

    monkeypatch.setattr(publish, "publish", refuse)
    caplog.set_level(logging.INFO)
    assert publish.main(["run", "x.safetensors", "me/x"]) == 1
    assert "Not published: ConnectionError: no route" in caplog.text


# ---------------------------------------------------------------- notifications

def test_a_url_with_a_password_is_refused_without_showing_it():
    url = "https://bob:S3cretPass@ntfy.example.com/topic"
    ok, err = notify.send({"kind": "ntfy", "url": url}, "t", "x", sleep=lambda s: None)
    assert not ok and err == notify.url_problem(url) and err and "S3cret" not in err and "bob" not in err


@pytest.fixture
def moved():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(("POST", self.path))
            code, to = {"/old": (301, "/new"), "/form": (302, "/form/"), "/script": (302, "/result"),
                        "/other": (303, "/result")}.get(self.path, (200, "/new"))
            self.send_response(code)
            self.send_header("Location", to)
            self.end_headers()

        def do_GET(self):
            seen.append(("GET", self.path))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def test_a_redirect_is_not_taken_for_a_message_sent(moved, monkeypatch):
    base, seen = moved
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    ok, err = notify.send({"kind": "ntfy", "url": base + "/old"}, "t", "x", sleep=lambda s: None)
    assert not ok and "301" in err and seen == [("POST", "/old")]
    ok, err = notify.send({"kind": "ntfy", "url": base + "/form"}, "t", "x", sleep=lambda s: None)
    assert not ok and "302" in err
    # a webhook that took the message and then points to its result page
    for path in ("/new", "/script", "/other"):
        assert notify.send({"kind": "ntfy", "url": base + path}, "t", "x", sleep=lambda s: None) == (True, "")


# ---------------------------------------------------------------- preparing songs

@pytest.mark.parametrize("text", ["This song is a slow ballad with warm strings.", "The audio opens with a piano.",
                                  "I hear a choir over drums.\n\nThen a solo.", "This song has:\n- drums\n- bass"])
def test_a_caption_that_begins_like_chatter_is_kept(text):
    assert omni.clean_caption(text) == text


def test_an_introduction_is_still_dropped():
    assert omni.clean_caption("Here is the description:\n\nA slow ballad.") == "A slow ballad."
    assert omni.clean_caption("Sure! Here is a detailed description of the song.\n\nA ballad.") == "A ballad."
    assert omni.clean_caption("Here is a slow ballad with strings.") == "Here is a slow ballad with strings."


@pytest.fixture
def piped_flac(tmp_path):
    """A 2 s FLAC whose header does not say how long it is (total samples 0), as an encoder writes to a pipe."""
    import soundfile as sf

    path = tmp_path / "song.flac"
    sf.write(str(path), 0.3 * np.sin(np.arange(16000) / 20), 8000)
    raw = bytearray(path.read_bytes())
    assert raw[:4] == b"fLaC" and raw[4] & 0x7F == 0  # STREAMINFO: total samples are the low 36 bits at 13..17 of it
    raw[8 + 13] &= 0xF0
    raw[8 + 14:8 + 18] = b"\0\0\0\0"
    path.write_bytes(bytes(raw))
    return path


def test_a_flac_without_a_stored_length_is_measured(piped_flac):
    assert analysis.duration(piped_flac) == pytest.approx(2.0, abs=0.01)
    assert audio.duration_seconds(piped_flac) == pytest.approx(2.0, abs=0.01)
    peaks = audio.compute_peaks(piped_flac)
    assert peaks["duration"] == pytest.approx(2.0, abs=0.01) and len(peaks["peaks"]) > 1


@pytest.mark.parametrize("damage", ["empty", "half"])
def test_a_damaged_embedding_is_made_again(tmp_path, damage):
    song = _song(tmp_path, "a")
    duplicates.save_embedding(tmp_path, song, np.eye(3, dtype=np.float32))
    assert duplicates.cached_embedding(tmp_path, song) is not None
    [file] = (tmp_path / ".rulz_prep").rglob("*.npz")
    data = file.read_bytes()
    file.write_bytes(b"" if damage == "empty" else data[:len(data) // 2])
    with pytest.raises((EOFError, zipfile.BadZipFile)):
        np.load(file)
    assert duplicates.cached_embedding(tmp_path, song) is None


def test_an_old_lock_goes_even_when_its_number_belongs_to_another_program(tmp_path, monkeypatch):
    lock = tmp_path / ".lock"
    lock.write_text("4242", encoding="ascii")
    monkeypatch.setattr(store, "_pid_alive", lambda pid: True)
    with pytest.raises(TimeoutError, match="or delete"):
        store._acquire(lock, 0.05)
    os.utime(lock, (time.time() - 3600,) * 2)
    with monkeypatch.context() as m:  # a network drive whose clock is an hour behind: the lock is new there
        m.setattr(store, "_folder_clock", lambda folder: time.time() - 3600)
        with pytest.raises(TimeoutError):
            store._acquire(lock, 0.05)
    store._acquire(lock, 0.05)
    assert [p.name for p in tmp_path.iterdir()] == [".lock"]
    assert lock.read_text(encoding="ascii") == str(os.getpid())


def test_stems_of_a_song_with_nan_samples_are_refused(monkeypatch):
    from rulzmusic.prep import stems

    sep = stems.Separator.__new__(stems.Separator)
    monkeypatch.setattr(sep, "_ensure_models", lambda: None)
    wave = np.zeros((2, 44100), dtype=np.float32)
    assert not sep.separate(wave, 44100)["vocals"].any()  # silence stays silence
    wave[0, 5] = np.nan
    with pytest.raises(ValueError, match="not numbers"):
        sep.separate(wave, 44100)


# ---------------------------------------------------------------- files the WebUI reads

def test_one_run_with_odd_values_does_not_hide_the_others(tmp_path):
    for name, updated in (("good", 5.0), ("text", "yesterday"), ("nan", float("nan"))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "status.json").write_text(json.dumps({"state": "done", "updated": updated, "step": updated,
                                                                 "started": updated}), encoding="utf-8")
    runs = {r["name"]: r for r in jobs.list_runs(tmp_path)}
    assert set(runs) == {"good", "text", "nan"} and runs["good"]["updated"] == 5.0
    assert runs["text"]["step"] == 0 and runs["nan"]["started"] == 0.0 and runs["text"]["updated"] > 5


@pytest.mark.parametrize("rel", ["../../other/x.safetensors", "ABS", "//server/share/x.safetensors"])
def test_try_it_takes_no_lora_outside_the_run(tmp_path, monkeypatch, rel):
    run, other = tmp_path / "out" / "run", tmp_path / "other"
    run.mkdir(parents=True)
    other.mkdir()
    (other / "x.safetensors").write_bytes(b"x")
    monkeypatch.setattr(tryit_page.publish, "lora_step", lambda header: 5)
    rel = str(other / "x.safetensors") if rel == "ABS" else rel
    (run / "status.json").write_text(json.dumps({"exports": {"lora": rel}}), encoding="utf-8")
    assert tryit_page.final_export(run, 5) is None  # status.json may come from a rented machine
    (run / "n.safetensors").write_bytes(b"x")
    (run / "status.json").write_text(json.dumps({"exports": {"lora": "n.safetensors"}}), encoding="utf-8")
    assert tryit_page.final_export(run, 5) == run / "n.safetensors"


def test_a_seed_in_the_seeds_field_is_refused_at_once():
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="at most 64"):
        rc.seeds_of({"probes_seeds": 123456789})
    assert time.perf_counter() - t0 < 1 and len(set(rc.seeds_of({"probes_seeds": 64}))) == 64
    assert rc.seeds_of({"probes_seeds": "123456789, 5"}) == [123456789, 5]  # a list of seeds is that


# ---------------------------------------------------------------- the render helper

def test_a_restarted_helper_takes_back_the_ready_file_of_the_one_before(world, monkeypatch):  # noqa: F811
    w = world
    plain = FakeBridge.call

    def call(self, op, body=b"", **kw):  # the real bridge's `runs` also gives ready.json
        reply, data = plain(self, op, body, **kw)
        for r in reply.get("runs") or []:
            ready = w.base / "prepare" / "ready.json"
            r["ready"] = read_json(ready) if ready.exists() else None
        return reply, data

    monkeypatch.setattr(FakeBridge, "call", call)
    ready = w.base / "prepare" / "ready.json"
    first = ready_state(w)
    for _ in range(3):
        first.tick()
    assert read_json(ready)["run_token"] == TOKEN  # its own file stays
    first.stop.set()
    first._drop_hb()
    first._drop_wb()
    beats = len(w.beats)
    second = w.make()
    second.next_prepare = float("inf")
    seen = []
    beat = FakeBridge.call

    def watch(self, op, body=b"", **kw):
        if op == "heartbeat":
            seen.append(read_json(ready))
        return beat(self, op, body, **kw)

    monkeypatch.setattr(FakeBridge, "call", watch)
    monkeypatch.setattr(second, "_start", lambda *a: None)
    second.tick()
    assert len(w.beats) > beats and seen[0] == {}  # gone before its first heartbeat
    ready.write_text(json.dumps({"host": "another PC", "run_token": TOKEN}), encoding="utf-8")
    third = w.make()
    monkeypatch.setattr(third, "_start", lambda *a: None)
    third.tick()
    assert read_json(ready)["host"] == "another PC"


def test_closing_a_bridge_does_not_wait_for_a_stalled_upload():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    bridge = rh.Bridge(proc)

    def upload():
        try:
            bridge.put("x", b"0" * 20_000_000)
        except rh.Disconnected:
            pass

    worker = threading.Thread(target=upload, daemon=True)
    worker.start()
    time.sleep(0.7)
    t0 = time.monotonic()
    bridge.close()
    assert time.monotonic() - t0 < 10 and proc.poll() is not None
    worker.join(10)
    assert not worker.is_alive()


# ---------------------------------------------------------------- vast.ai tools

def link(path: Path, target, folder: bool = False) -> None:
    try:
        path.symlink_to(target, target_is_directory=folder)
    except OSError:
        pytest.skip("this account may not make links")


def test_linked_songs_arrive_as_files_and_linked_folders_stay_here(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "song.wav").write_bytes(b"music")
    folder = tmp_path / "set"
    folder.mkdir()
    link(folder / "song.wav", tmp_path / "real" / "song.wav")
    link(folder / "loop", folder, True)
    link(folder / ".lock", tmp_path / "gone")
    target = PipeRemote(tmp_path / "archive.tar")
    rulz_remote.send(target, [(folder, "set")], "datasets")
    with tarfile.open(tmp_path / "archive.tar") as tar:
        assert tar.getnames() == ["set", "set/song.wav"]
        assert tar.extractfile("set/song.wav").read() == b"music"
    link(folder / "lost.wav", tmp_path / "gone")  # a song that is not there is no whole dataset
    with pytest.raises(SystemExit, match="Could not read"):
        rulz_remote.send(target, [(folder, "set")], "datasets")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_keys_saved_by_windows_tools_are_read(tmp_path, monkeypatch, encoding):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".vast_api_key").write_text("abc123\r\n", encoding=encoding)
    assert rulz_market.api_key() == "abc123"
    ssh = tmp_path / "ssh"
    ssh.mkdir()
    name = rulz_market.SSH_KEY_NAMES[0]
    (ssh / name).write_text("ssh-ed25519 AAAA me\r\n", encoding=encoding)
    assert rulz_market.local_public_keys(ssh) == ["ssh-ed25519 AAAA me"]


def test_command_line_mistakes_are_sentences(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1", encoding="utf-8")
    for path in (tmp_path / "gone.yaml", bad):
        with pytest.raises(rulz_fleet.Refused, match=path.name):
            rulz_fleet.load_config(str(path))
    with pytest.raises(rulz_fleet.Refused, match="abc"):
        rulz_fleet.Fleet.add_instance(SimpleNamespace(), "abc")
    for words in (["start", "--config"], ["start", "--config", str(tmp_path / "gone.yaml")]):
        with pytest.raises(SystemExit) as e:
            rulz_remote.agent_args(words)
        assert "config" in str(e.value)


# ---------------------------------------------------------------- YuE2's downloads

def test_merts_code_is_only_taken_at_the_revision_that_was_read(tmp_path, monkeypatch):
    import huggingface_hub

    from rulzmusic.families.yue2 import family, stage

    asked = {}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, **k: str(tmp_path / name))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: asked.update({repo: k}) or str(tmp_path))
    files = family.YuE2Family().resolve({"license_accepted": True})
    assert asked[family.MERT_REPO]["revision"] == stage.MERT_REVISION and len(stage.MERT_REVISION) == 40

    from rulzmusic.families.yue2.vendor import tokenizer

    got = []

    class Stop(Exception):
        pass

    def fake(path, **kw):
        got.append((path, kw["revision"]))
        raise Stop

    import transformers

    monkeypatch.setattr(transformers.AutoFeatureExtractor, "from_pretrained", fake)
    for mert in (files.mert, family.MERT_REPO):
        with pytest.raises(Stop):
            stage.YuE2Stage(YuE2Settings(), stage.YuE2Files(tmp_path, tmp_path, mert)).semantic()
    assert got == [(str(tmp_path), None), (family.MERT_REPO, stage.MERT_REVISION)]

    class Evil:
        def __reduce__(self):
            return (os.mkdir, (str(tmp_path / "ran"),))

    torch.save({"model": Evil()}, tmp_path / "head.pt")
    with pytest.raises(Exception, match="(?i)weights.only"):
        tokenizer.load_head_state_dict(str(tmp_path / "head.pt"))
    assert not (tmp_path / "ran").exists()
    torch.save({"model": {"w": torch.zeros(1)}, "cfg": {"a": 1}}, tmp_path / "head.pt")
    assert list(tokenizer.load_head_state_dict(str(tmp_path / "head.pt"))) == ["w"]


# ---------------------------------------------------------------- the installers

@pytest.mark.parametrize("script", [
    pytest.param("install.sh", marks=[needs_bash, pytest.mark.skipif(sys.platform == "win32", reason="Linux installer")]),
    pytest.param("install.bat", marks=pytest.mark.skipif(sys.platform != "win32", reason="install.bat runs on Windows only"))])
def test_an_install_repairs_an_environment_without_pip(tmp_path, script):
    import venv

    shutil.copy(APP / script, tmp_path / script)
    venv.create(tmp_path / "venv", with_pip=False)
    python = tmp_path / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    has_pip = lambda: subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True).returncode == 0  # noqa: E731
    assert not has_pip()
    # no index: the first download fails and ends the script, after the environment was made again
    cmd = ["cmd", "/c", script] if sys.platform == "win32" else [BASH, script]
    done = subprocess.run(cmd, cwd=tmp_path, stdin=subprocess.DEVNULL, capture_output=True, timeout=240,
                          env={**os.environ, "PIP_NO_INDEX": "1"})
    assert has_pip(), done.stdout + done.stderr


def test_a_mert_that_computes_its_rotary_frequencies_itself_is_left_alone():
    """MERT's code since 2026-12-08: inv_freq is a property without a setter, and setting it ended every YuE2 encode."""
    from rulzmusic.families.yue2.vendor.tokenizer import _rebuild_rotary

    class Own(torch.nn.Module):
        head_dim, base = 8, 10000.0
        inv_freq = property(lambda self: torch.ones(4))

    class Buffer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim, self.base, self._cos = 8, 10000.0, torch.zeros(1)
            self.register_buffer("inv_freq", torch.zeros(4), persistent=False)

    buffer = Buffer()
    assert _rebuild_rotary(torch.nn.Sequential(Own(), buffer)) == 1
    assert buffer.inv_freq[0] == 1.0 and buffer._cos is None
