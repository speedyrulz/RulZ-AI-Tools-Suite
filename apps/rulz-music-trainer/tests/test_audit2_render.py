"""Fixes of the second audit (2026-12) in Render on this PC, publishing, the installers, the tray, the spend ledger, the
notifications and the job notes. No network, no GPU: the fakes of test_render_helper.py and test_publish.py."""
from __future__ import annotations

import http.server
import json
import shutil
import socket
import sys
import threading
import time
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

APP = Path(__file__).resolve().parents[1]
for p in (Path(__file__).parent, APP, APP / "scripts" / "vast"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rulz_fleet  # noqa: E402
import rulz_tray  # noqa: E402
from rulzmusic import jobnotes, ledger, notify, probes, publish  # noqa: E402
from rulzmusic import renderhelper as rh  # noqa: E402
from test_bucket_sync import BASH, needs_bash  # noqa: E402
from test_publish import make_run  # noqa: E402
from test_render_helper import FakeBridge, drive, lora_bytes, read_json, ready_state, world  # noqa: E402,F401

NAME = "000001_probe_100"


# ---------------------------------------------------------------- publish: what the exporters really write

class Factor:  # a LoraFactors of one layer, as extracted from a fine-tune
    def __init__(self, rank=2):
        self.down, self.up, self.rank, self.alpha = torch.ones(rank, 4), torch.ones(4, rank), rank, float(rank)


def real_lora(run: Path, name: str, step: int, rank: int = 2) -> str:
    """A LoRA written by ACE-Step's own exporter; its file name."""
    from rulzmusic.families.acestep15 import export

    export.finetune_export({rank: {("decoder", "layers.0.q"): Factor(rank)}}, run, name, variant="base", step=step,
                           final=True, partial=False,
                           meta={"steps": step, "rights_source": "own", "rights_note": "my band"})
    return f"{name}-ft-r{rank}.safetensors"


def set_config(run: Path, **changes) -> None:
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    cfg.update(changes)
    (run / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_the_rights_and_step_the_exporters_write_are_read(tmp_path):
    run = make_run(tmp_path)
    lora = real_lora(run, "real", 150)
    files = publish.stage(run, lora, "me/x", tmp_path / "out", include_samples=True, rights_note=True)
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "**own**" in card and "> my band" in card and "| Steps | 150 |" in card
    assert "samples/in_style.wav" in files and "at the step of this LoRA:" in card


def test_a_lora_extracted_from_a_fine_tune_has_its_own_rank_on_the_card(tmp_path):
    run = make_run(tmp_path)
    publish.stage(run, real_lora(run, "real", 150, rank=3), "me/x", tmp_path / "out")
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "| Rank / alpha | 3 / 3.0 |" in card and "extracted from a full fine-tune" in card


def test_the_fine_tune_delta_is_not_offered_as_a_lora(tmp_path):
    from rulzmusic.core.loop import DELTA_FILE

    run = make_run(tmp_path)
    save_file({"w": torch.zeros(2)}, str(run / DELTA_FILE), metadata={"rights_source": "own"})
    assert DELTA_FILE not in publish.lora_files(run)
    with pytest.raises(publish.PublishError, match="not a LoRA"):
        publish.stage(run, DELTA_FILE, "me/x", tmp_path / "out")


def test_the_card_names_the_step_of_samples_from_another_step(tmp_path):
    run = make_run(tmp_path)
    lora = real_lora(run, "real", 200)  # samples were made at 150 and 300
    publish.stage(run, lora, "me/x", tmp_path / "out", include_samples=True)
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "at step 300:" in card and "at the step of this LoRA" not in card


def test_yue2_and_heartmula_cards_say_their_licence_and_how_to_load(tmp_path):
    from rulzmusic.families import heartmula
    from rulzmusic.families.heartmula import export as heart_export
    from rulzmusic.families.yue2 import export as yue2_export

    run = make_run(tmp_path)
    set_config(run, model={"rank": 2, "alpha": 2.0})
    meta = {"steps": 300, "rights_source": "own", "rights_note": ""}
    pair = (torch.ones(2, 4), torch.ones(4, 2))

    heart_export.write_lora(run, "heart", {"backbone.layers.0.attn.q_proj": pair},
                            heartmula.HeartMuLaSettings(rank=2, alpha=2.0), meta)
    set_config(run, family="heartmula")
    publish.stage(run, "heart.safetensors", "me/x", tmp_path / "h")
    card = (tmp_path / "h" / "README.md").read_text(encoding="utf-8")
    assert "library_name: comfyui" not in card and "LoraLoader" not in card and "models/loras" not in card
    assert "for HeartMuLa (3b)" in card and "Apache-2.0" in card

    save_file({"w": torch.zeros(2)}, str(run / "yue.safetensors"),
              metadata={**{k: str(v) for k, v in meta.items()}, "family": "yue2", "license": yue2_export.LICENSE_NOTE})
    set_config(run, family="yue2")
    publish.stage(run, "yue.safetensors", "me/x", tmp_path / "y")
    card = (tmp_path / "y" / "README.md").read_text(encoding="utf-8")
    assert "license: cc-by-nc-4.0\n" in card and "non-commercial" in card and "for YuE2 (3b)" in card
    assert "*LoraLoader* (model and CLIP)" in card


# ---------------------------------------------------------------- the installers

@needs_bash
def test_install_sh_reinstalls_torch_only_when_given_an_index_url(tmp_path):
    import subprocess

    shutil.copy(APP / "install.sh", tmp_path / "install.sh")
    py = tmp_path / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    # answers as a venv that has a CUDA PyTorch, and writes down what pip is asked for
    py.write_bytes(b'#!/usr/bin/env bash\ncase "$*" in *torchaudio*--index-url*) echo "$*" >> pip.log;; esac\n')
    py.chmod(0o755)
    run = lambda *a: subprocess.run([BASH, "install.sh", *a], cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    run()
    assert not (tmp_path / "pip.log").exists()  # the installed build is kept
    run("https://example.invalid/whl/cu126")
    [line] = (tmp_path / "pip.log").read_text(encoding="utf-8").splitlines()
    assert "--force-reinstall" in line and line.endswith("--index-url https://example.invalid/whl/cu126")


def test_install_bat_reinstalls_torch_when_given_an_index_url():
    """The text only; the next test runs it on Windows."""
    lines = (APP / "install.bat").read_text(encoding="utf-8").splitlines()
    at = lines.index(":install_torch")
    flag = lines.index('if not "%~1"=="" set "FORCE=--force-reinstall"')
    [pip] = [i for i, line in enumerate(lines) if "torchaudio --index-url" in line]
    assert at < lines.index('set "FORCE="') < flag < pip and "%FORCE%" in lines[pip]


@pytest.mark.skipif(sys.platform != "win32", reason="install.bat runs on Windows only")
def test_install_bat_runs_and_asks_pip_for_the_given_index(tmp_path):
    import os
    import subprocess
    import venv

    shutil.copy(APP / "install.bat", tmp_path / "install.bat")
    venv.create(tmp_path / "venv", with_pip=False)
    stubs = tmp_path / "stubs"  # a CUDA PyTorch that is installed, and a pip that writes down what it is asked for
    for name, text in {
        "pip/__init__.py": "", "pip/__main__.py": "import sys; open('pip.log', 'a').write(' '.join(sys.argv[1:]) + '\\n')",
        "torchaudio.py": "",
        "torch.py": "from types import SimpleNamespace as N\n__version__ = '2.9.1+cu130'\nversion = N(cuda='13.0')\n"
                    "cuda = N(is_available=lambda: True, device_count=lambda: 1)\n"}.items():
        (stubs / name).parent.mkdir(parents=True, exist_ok=True)
        (stubs / name).write_text(text, encoding="utf-8")

    def asked(*args):
        (tmp_path / "pip.log").unlink(missing_ok=True)
        done = subprocess.run(["cmd", "/c", "install.bat", *args], cwd=tmp_path, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(stubs)})
        assert done.returncode == 0, done.stdout + done.stderr
        return (tmp_path / "pip.log").read_text(encoding="utf-8").splitlines()

    assert not [line for line in asked() if "torchaudio" in line]  # the installed build is kept
    [line] = [line for line in asked("https://example.invalid/whl/cu126") if "torchaudio" in line]
    assert line == ("install --upgrade --force-reinstall torch>=2.9 torchaudio "
                    "--index-url https://example.invalid/whl/cu126")


# ---------------------------------------------------------------- the tray behind a proxy

def test_the_tray_never_asks_a_proxy_about_this_pc(monkeypatch):
    asked = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(502)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{server.server_port}")
        with socket.socket() as s:  # a port nothing listens on
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            assert rulz_tray.http_answers(rulz_tray.local_url(port), timeout=3) is False
            assert rulz_tray.is_our_app(port) is False
            rulz_tray.fetch_status(port)
        assert asked == []
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- the ledger after the clock was ahead

def test_the_ledger_goes_on_after_the_pc_clock_was_set_back(tmp_path):
    t0 = 1_700_000_000.0
    path = tmp_path / "ledger.jsonl"
    account = {"credit": 50.0, "instances": [{"id": 1, "billing": True, "per_hour": 1.0, "status": "running"}]}
    ledger.sample(account, t0 + 8 * 3600, path)  # one read while the clock was 8 h ahead
    for minute in range(0, 121, 5):
        ledger.sample(account, t0 + minute * 60, path)
    rows = ledger.read_rows(path)
    assert [r["t"] - t0 for r in rows] == [m * 60 for m in range(0, 121, 10)] + [8 * 3600]
    assert ledger.spend(rows, t0, t0 + 7200)["total"] == pytest.approx(2.0)


@pytest.mark.parametrize("fast_reads", [1, 30])
def test_the_credit_check_is_right_after_the_pc_clock_was_set_back(tmp_path, fast_reads):
    """$1 an hour for 10 h from $50, the first reads with the clock 8 h ahead; then a real top-up is still seen."""
    t0 = 1_700_000_000.0
    path = tmp_path / "ledger.jsonl"

    def read(minute, credit, ahead=0.0):
        ledger.sample({"credit": credit, "instances": [{"id": 1, "billing": True, "per_hour": 1.0, "status": "running"}]},
                      t0 + minute * 60 + ahead, path)

    for minute in range(601):
        read(minute, 50 - minute / 60, 8 * 3600 if minute < fast_reads else 0.0)
    check = ledger.credit_check(ledger.read_rows(path), t0, t0 + 36000)
    assert check["topups"] == 0 and check["spent"] == pytest.approx(10.0, abs=0.7)  # (the reads around the change)
    read(601, 60.0)
    check = ledger.credit_check(ledger.read_rows(path), t0, t0 + 601 * 60)
    assert check["topups"] == pytest.approx(20.0, abs=0.2)


def test_two_writers_at_the_same_moment_still_keep_their_order(tmp_path):
    path = tmp_path / "ledger.jsonl"
    one = {"instances": [{"id": 1, "billing": True, "per_hour": 1.0}]}
    ledger.sample(one, 1000.0, path)
    assert not ledger.sample(one, 995.0, path)
    assert ledger.sample({"instances": []}, 995.0, path)
    assert [r["t"] for r in ledger.read_rows(path)] == [1000.0, 1000.001]


# ---------------------------------------------------------------- notifications

@pytest.mark.parametrize("kind", ["ntfy", "discord", "webhook"])
def test_every_channel_kind_names_the_app_as_user_agent(kind):
    seen = []

    def opener(req, timeout):
        seen.append(req.get_header("User-agent"))
        return types.SimpleNamespace(status=200, close=lambda: None)

    assert notify.send({"kind": kind, "url": "https://example.invalid/x"}, "t", "x", opener=opener) == (True, "")
    assert seen == ["RulZ-Music-Trainer"]


def test_a_url_with_a_space_is_refused_and_errors_hide_the_path():
    url = "https://discord.example/api/webhooks/123/SECRET-TOKEN"
    assert notify.url_problem(url) == ""
    for bad in (url + " my server", url + "\nx", url + "\x01"):
        assert "spaces" in notify.url_problem(bad)
    ok, error = notify.send({"kind": "discord", "url": url + " my server"}, "t", "x", sleep=lambda s: None)
    assert not ok and "SECRET" not in error

    def opener(req, timeout):
        raise ValueError("bad request line '/api/webhooks/123/SECRET-TOKEN?wait=1'")

    ok, error = notify.send({"kind": "discord", "url": url + "?wait=1"}, "t", "x", opener=opener, sleep=lambda s: None)
    assert not ok and "SECRET" not in error


@pytest.mark.parametrize("text, plain", [
    (r"cannot read C:\Users\John Smith\My Music\set\a.wav", "cannot read a.wav"),
    ("cannot read C:/Users/John Smith/My Music/a.wav: 1/2", "cannot read a.wav: 1/2"),
    (r"No such file: 'C:\\Users\\John Smith\\a.wav'", "No such file: 'a.wav'"),
    (r"\\nas\my share\runs\r1 failed", "r1 failed"),
    ("open /home/john smith/my music/a.wav", "open a.wav"),
    (r"C:\in\a.wav and D:\out dir\b.wav", "a.wav and b.wav"),
    ("loss 1/2 and 3/4, step 1 / 2 of 3/4", "loss 1/2 and 3/4, step 1 / 2 of 3/4"),
    ("https://ntfy.sh is down", "https://ntfy.sh is down"),
])
def test_paths_with_spaces_are_cut_to_their_last_name(text, plain):
    assert notify._plain(text) == plain


# ---------------------------------------------------------------- job notes: a race read while the Fleet writes

def test_a_race_read_is_tried_again_while_windows_refuses_it(tmp_path, monkeypatch):
    """The Fleet replaces state.json at that moment: Windows refuses the read, and the race's note was lost."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"seq": 3, "races": {"r": {"name": "r"}}}), encoding="utf-8")
    real, refused = Path.read_text, []

    def read_text(self, *a, **k):
        if self == state and len(refused) < 2:
            refused.append(1)
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert jobnotes.FleetNotes(tmp_path)._races(3) == {"r": {"name": "r"}} and len(refused) == 2


def test_a_race_note_waits_for_the_state_its_event_belongs_to(tmp_path, monkeypatch):
    events = tmp_path / "events"
    events.mkdir()
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(events))
    fleet = rulz_fleet.Fleet(tmp_path / "fleet")
    now = time.time()
    with fleet.edit() as st:
        fleet.event(st, "instance_added", instance=1)
        st["races"]["r"] = {"name": "r", "split": True, "state": "running", "dispatched": now - 7200, "entries": [],
                            "runs": [{"name": "a", "state": "done", "instance": 1},
                                     {"name": "b", "state": "running", "instance": 1}]}
    reader = jobnotes.FleetNotes(fleet.home)
    assert reader.poll() == 0
    got = []
    with fleet.edit() as st:
        st["races"]["r"]["runs"][1]["state"] = "error"
        fleet._settle_split(st, st["races"]["r"])  # race_ended is in events.jsonl, state.json not written yet
        poll = threading.Thread(target=lambda: got.append(reader.poll()))
        poll.start()
        poll.join(0.3)
    poll.join(10)
    assert got == [1]
    [note] = [json.loads(p.read_text(encoding="utf-8")) for p in events.glob("*.json")]
    assert (note["result"], note["done"], note["failed"]) == ("failed", 1, 1) and note["seconds"] > 7000


def test_a_state_that_is_never_written_does_not_hold_the_notes_up(tmp_path, monkeypatch):
    monkeypatch.setattr(jobnotes, "STATE_WAIT", 0.1)
    (tmp_path / "state.json").write_text(json.dumps({"seq": 1, "races": {"r": {"runs": []}}}), encoding="utf-8")
    t0 = time.monotonic()
    assert list(jobnotes.FleetNotes(tmp_path)._races(5)) == ["r"]
    assert time.monotonic() - t0 < 5


# ---------------------------------------------------------------- Render on this PC

def make_scorer(built, **kw):
    class Model:
        def to(self, device):
            built.append(("to", device))

    def factory(name):
        return lambda device: built.append(name) or Model()

    settings = probes.ProbeSettings.from_dict({"seeds": [42], "scores": ["clap", "lyrics", "aesthetics"]})
    return probes.Scorer("-", settings, train_rels=[], held_out=[], device="cuda:0",
                         factories={n: factory(n) for n in ("clap", "lyrics", "aesthetics")}, **kw)


@pytest.mark.parametrize("kw, wanted", [({}, ["clap", "lyrics", "aesthetics"]),
                                        ({"audio_source": "instrumental"}, ["clap", "aesthetics"]),
                                        ({"supports_lyrics": False}, ["clap", "aesthetics"])])
def test_the_scoring_models_load_with_the_model_not_inside_the_timed_self_check(monkeypatch, kw, wanted):
    monkeypatch.setattr(rh, "device_info", lambda device: {"gpu": "Fake", "vram_gb": 16, "uuid": "GPU-1"})
    built = []
    renderer = rh.Renderer(lambda prep, dev: (None, {}), lambda prep, dev: make_scorer(built, **kw), "cuda:0")
    renderer.load({})
    assert [b for b in built if isinstance(b, str)] == wanted
    assert built[-1] == ("to", "cpu")  # the GPU is free for rendering again


def list_claimed(monkeypatch):
    """The real bridge's `runs` names the claimed rounds; the fake one does not."""
    call = FakeBridge.call

    def with_claimed(self, op, body=b"", **kw):
        head, data = call(self, op, body, **kw)
        for run in head.get("runs") or []:
            folder = self.root / "job" / "remote_render" / "claimed"
            run["claimed"] = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
        return head, data

    monkeypatch.setattr(FakeBridge, "call", with_claimed)


def drop_lines(w, h, times):
    """The worker's connection dies after the next `times` renders, before the upload."""
    render, left = w.renderer.render, [times]

    def dropping(rnd, prompts, state=None):
        out = render(rnd, prompts, state)
        if left[0]:
            left[0] -= 1
            h.wb.closed = True
        return out

    w.renderer.render = dropping


def test_a_round_whose_connection_dropped_is_rendered_again(world, monkeypatch):  # noqa: F811
    list_claimed(monkeypatch)
    h = ready_state(world)
    world.add_round(NAME, "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drop_lines(world, h, 1)
    drive(h, lambda: (world.base / "done" / NAME).exists())
    assert not (world.base / "claimed" / NAME).exists() and h.rounds_done == 1


def test_a_round_that_drops_twice_goes_to_the_instance(world, monkeypatch):  # noqa: F811
    list_claimed(monkeypatch)
    h = ready_state(world)
    world.add_round(NAME, "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drop_lines(world, h, 2)
    drive(h, lambda: (world.base / "failed" / NAME).exists())
    assert "dropped twice" in read_json(world.base / "failed" / NAME / "error.json")["error"]
    drive(h, lambda: h.status.data["state"] == "ready")


def test_a_round_being_rendered_is_not_given_back(world, monkeypatch):  # noqa: F811
    list_claimed(monkeypatch)
    h = ready_state(world)
    world.add_round(NAME, "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    render, going, go = world.renderer.render, threading.Event(), threading.Event()

    def waiting(*args):
        going.set()
        go.wait(20)
        return render(*args)

    world.renderer.render = waiting
    h.tick()
    assert going.wait(20)
    h.tick()
    assert (world.base / "claimed" / NAME).exists()
    go.set()
    drive(h, lambda: (world.base / "done" / NAME).exists())
    assert len(world.renderer.rounds) == 2  # the self-check and this one


def second_helper(w):
    """Render on this PC for the same instance in another WebUI (another PC, or another process)."""
    b = rh.Helper(rh.Options(instance="42", device="cuda:1", status_file=w.tmp / "status2.json",
                             work_dir=w.tmp / "work2"), w.connect)
    drive(b, lambda: b.prepared and not b._busy())
    return b


def test_a_round_another_helper_is_rendering_is_left_alone(world, monkeypatch):  # noqa: F811
    list_claimed(monkeypatch)
    a = ready_state(world)
    b = second_helper(world)
    render, going, go = world.renderer.render, threading.Event(), threading.Event()

    def waiting(*args):
        going.set()
        go.wait(20)
        return render(*args)

    world.renderer.render = waiting
    world.add_round(NAME, "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    try:
        a.tick()
        assert going.wait(20)
        for _ in range(3):
            b.tick()
            assert (world.base / "claimed" / NAME).exists() and not b._busy()
        go.set()
        drive(a, lambda: (world.base / "done" / NAME).exists())
        assert a.rounds_done == 1 and b.rounds_done == 0
    finally:
        go.set()
        b._drop_hb()
        b._drop_wb()


@pytest.mark.parametrize("reply_lost", [False, True])
def test_a_round_given_back_and_claimed_by_another_helper_is_left_alone(world, monkeypatch, reply_lost):  # noqa: F811
    list_claimed(monkeypatch)
    a = ready_state(world)
    world.add_round(NAME, "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drop_lines(world, a, 1)
    a.tick()
    a.worker.join(20)
    claimed, rounds = world.base / "claimed" / NAME, world.base / "rounds" / NAME
    assert claimed.exists()
    if reply_lost:  # the instance moves the round, then the connection dies
        rename = a.hb.rename

        def dropping(src, dst):
            rename(src, dst)
            raise rh.Disconnected("dropped")

        a.hb.rename = dropping
    a.tick()
    assert rounds.exists()
    rounds.rename(claimed)  # the other helper is faster
    for _ in range(3):
        a.tick()
        assert claimed.exists() and not a._busy()


def test_a_lost_round_comes_back_after_the_run_was_not_seen_for_a_moment(world, monkeypatch):  # noqa: F811
    list_claimed(monkeypatch)
    h = ready_state(world)
    world.add_round(NAME, "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drop_lines(world, h, 1)
    h.tick()
    h.worker.join(20)
    h._reset(None)  # what _look does when the instance lists no run
    drive(h, lambda: (world.base / "done" / NAME).exists())


def test_the_credit_spent_while_the_clock_was_set_back_is_counted(tmp_path):
    """The clock 8 h ahead for 2 h, then the app closed for 7 h, then the right clock: nothing of the $20 is lost."""
    t0 = 1_700_000_000.0
    path = tmp_path / "ledger.jsonl"
    for minute in [*range(0, 120, 10), *range(540, 1201, 10)]:
        ledger.sample({"credit": 50 - minute / 60, "instances": [{"id": 1, "billing": True, "per_hour": 1.0}]},
                      t0 + minute * 60 + (8 * 3600 if minute < 120 else 0), path)
    check = ledger.credit_check(ledger.read_rows(path), t0, t0 + 20 * 3600)
    assert check["spent"] == pytest.approx(20.0, abs=0.2) and check["topups"] == 0
