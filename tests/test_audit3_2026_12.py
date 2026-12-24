"""Regression tests for the third audit (2.8.4). Fakes only: no network but this PC's own test server, no vast.ai."""
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QWheelEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from captioner import backend, compare_dialog, config, edits, export, jobs, vast
from captioner import folder_settings as fs
from captioner.export_dialog import ExportDialog
from captioner.prompt_dialogs import SaveAsDialog
from captioner.vast_engine import UNPACK, VastEngine

APP = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(vast.requests, "request", refuse)
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    shutil.rmtree(vast.run_dir("x").parent, ignore_errors=True)
    vast.runs_file().unlink(missing_ok=True)


@pytest.fixture
def answers(monkeypatch):
    """Questions are answered with .reply; every box is kept as (title, text)."""
    class Box(list):
        reply = QMessageBox.Yes
    shown = Box()
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda p, t, text, *a: shown.append((t, text))))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda p, t, text, *a: shown.append((t, text)) or shown.reply))
    return shown


def _fill(win, folder, captions):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, caption in enumerate(captions):
        img = QImage(16, 16, QImage.Format_RGB32)
        img.fill(QColor("green"))
        p = folder / f"{i:02}.png"
        assert img.save(str(p))
        if caption is not None:
            p.with_suffix(".txt").write_text(caption, encoding="utf-8")
        paths.append(str(p))
    win.model.add_paths(paths)
    QApplication.processEvents()
    return paths


def _lock(monkeypatch):
    def locked(*a, **k):
        raise PermissionError(13, "locked")
    monkeypatch.setattr("captioner.model.write_caption", locked)


def _type_and_fail(win, row, text):
    """A caption typed in a box whose save failed: the box said the text is kept."""
    with pytest.raises(RuntimeError):
        win.model.setData(win.model.index(row), text)
    assert win.model.items[row]["unsaved"] == text


def _wheel(widget):
    QApplication.sendEvent(widget, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120),
                                               Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))


# ------------------------------------------------------------------ captions and endpoints
@pytest.mark.parametrize("find", ["^", "$", ".*", "x*"])
def test_a_regular_expression_leaves_an_empty_caption_empty(find):
    edit = edits.make_edit(edits.REPLACE, find, "ohwx, ", regex=True)
    assert edit("") == ("", 0) and edit("  ") == ("  ", 0)
    assert edit("a cat")[1] >= 1


@pytest.mark.parametrize("typed, url", [
    ("openrouter.ai/api/v1", "https://openrouter.ai/api/v1"),
    ("api.example.com", "https://api.example.com/v1"),
    ("api.example.com:443/v1", "https://api.example.com:443/v1"),
    ("8.8.8.8/v1", "https://8.8.8.8/v1"),
    ("localhost:1234", "http://localhost:1234/v1"),
    ("127.0.0.1", "http://127.0.0.1/v1"),
    ("[::1]:8080", "http://[::1]:8080/v1"),
    ("192.168.1.5/v1", "http://192.168.1.5/v1"),
    ("gpu-box", "http://gpu-box/v1"),
    ("gpu.lan/v1", "http://gpu.lan/v1"),
    ("example.com:8000", "http://example.com:8000/v1"),
    ("http://api.example.com/v1", "http://api.example.com/v1"),  # typed: kept
    ("https://g.example.com/v1beta/openai/", "https://g.example.com/v1beta/openai"),
    ("https://g.example.com/v1beta/openai/chat/completions", "https://g.example.com/v1beta/openai"),
    ("https://a.example.com/api/v3", "https://a.example.com/api/v3"),
    ("https://v2.example.com", "https://v2.example.com/v1"),
    ("https://a.example.com/v2/abc123/openai", "https://a.example.com/v2/abc123/openai/v1"),  # not its own version
    ("https://a.example.com/client/v4/accounts/id/ai", "https://a.example.com/client/v4/accounts/id/ai/v1"),
])
def test_endpoint_addresses(typed, url):
    s = dict(config.DEFAULT_SETTINGS, external_urls=typed)
    assert [e["url"] for e in backend.external_endpoints(s)] == [url]


class _Reply:
    status_code, headers = 200, {}

    def __init__(self, text):
        self.text = text

    def json(self):
        return json.loads(self.text)


@pytest.mark.parametrize("body, shown", [("<html>web  ui</html>", "<html>web ui</html>"), ("", "(nothing)")])
def test_a_web_page_instead_of_a_reply_names_the_address_setting(body, shown):
    asked = []

    class Session:
        def post(self, *a, **k):
            asked.append(1)
            return _Reply(body)
    ep = {"url": "http://x/v1", "model": "m", "name": "x"}
    with pytest.raises(Exception, match="Endpoint URLs") as e:
        backend.request_with_retry(ep, "QUJD", "", "hi", dict(config.DEFAULT_SETTINGS), Session(), wait=lambda s: None)
    assert shown in str(e.value) and len(asked) == 1


def test_a_shortened_api_key_is_named_and_not_sent_or_shown():
    s = dict(config.DEFAULT_SETTINGS, api_key="sk-1234\u20265678")
    with pytest.raises(RuntimeError, match="API key") as e:
        backend.request_caption({"url": "http://x/v1", "model": "m"}, "QUJD", "", "hi", s, None)
    assert "1234" not in str(e.value)


def test_secrets_in_the_extra_arguments_are_not_logged(capsys, monkeypatch, tmp_path):
    line = "llama-server -m m --api-key SECRET1 --hf-token SECRET2 -hft SECRET3 --port 8090 -hf repo"
    jobs._log(line)
    out = capsys.readouterr().err
    assert "SECRET" not in out and out.count("***") == 3 and "--port 8090 -hf repo" in out
    # the window's server start, up to the launch
    for name in ("srv.exe", "m.gguf"):
        (tmp_path / name).write_bytes(b"x")
    s = dict(config.DEFAULT_SETTINGS, llama_server=str(tmp_path / "srv.exe"), model=str(tmp_path / "m.gguf"), mmproj="",
             gpus=[], extra_args="--api-key SECRET1")
    monkeypatch.setattr(backend, "port_in_use", lambda *a, **k: False)

    def no_start(*a, **k):
        raise OSError("not started in a test")
    monkeypatch.setattr(backend.subprocess, "Popen", no_start)
    lines = []
    with pytest.raises(Exception):
        backend.ServerManager().start(s, lines.append)
    assert any("launching" in x and "--api-key ***" in x for x in lines) and "SECRET" not in "".join(lines)


# ------------------------------------------------------------------ typed captions and prompts are not lost
def test_quitting_saves_text_kept_after_a_failed_save(win, tmp_path, monkeypatch, answers):
    paths = _fill(win, tmp_path / "s", [None, "old"])
    with monkeypatch.context() as m:
        _lock(m)
        _type_and_fail(win, 0, "a long careful caption")
    win.close()
    assert Path(paths[0]).with_suffix(".txt").read_text(encoding="utf-8") == "a long careful caption"
    assert not [t for t, _ in answers if t == "Quit"]


def test_quitting_asks_when_typed_text_cannot_be_saved(win, tmp_path, monkeypatch, answers):
    _fill(win, tmp_path / "s", [None])
    _lock(monkeypatch)
    _type_and_fail(win, 0, "text")
    answers.reply = QMessageBox.No
    stopped = []
    monkeypatch.setattr(win.servers, "stop", lambda: stopped.append(1))
    assert not win.close() and not stopped and not win._closing
    assert win.model.items[0]["unsaved"] == "text"
    answers.reply = QMessageBox.Yes
    assert win.close() and stopped


def test_quitting_with_an_open_preview_that_cannot_be_saved_asks_once(win, tmp_path, monkeypatch, answers):
    _fill(win, tmp_path / "s", [None])
    win._open_preview(win.proxy.index(0, 0))
    win._preview.edit.setPlainText("typed")
    win._preview.edit.document().setModified(True)
    _lock(monkeypatch)
    assert win.close()
    assert [t for t, _ in answers].count("Quit") == 1
    assert not win._preview.edit.document().isModified()


def test_quitting_saves_the_other_box_when_the_preview_cannot_be_saved(win, tmp_path, monkeypatch, answers):
    from captioner import model
    from captioner.gridview import CaptionEditor
    paths = _fill(win, tmp_path / "s", [None, None])
    win.show()
    win._open_preview(win.proxy.index(0, 0))
    win._preview.edit.setPlainText("in the preview")
    win._preview.edit.document().setModified(True)
    win.grid.edit(win.proxy.index(1, 0))
    box = [e for e in win.grid.viewport().findChildren(CaptionEditor) if not e.isHidden()][0]
    box.setPlainText("in the box")
    box.document().setModified(True)
    shown = win._preview.path
    real = model.write_caption

    def write(path, *a, **k):
        if str(path) == shown:
            raise PermissionError(13, "locked")
        return real(path, *a, **k)
    monkeypatch.setattr(model, "write_caption", write)
    assert win.close()
    other = [p for p in paths if p != shown][0]
    assert Path(other).with_suffix(".txt").read_text(encoding="utf-8") == "in the box"
    asked = [t for title, t in answers if title == "Quit"]
    assert len(asked) == 1 and os.path.basename(shown) in asked[0] and os.path.basename(other) not in asked[0]


def test_typed_text_stays_when_the_file_turns_out_to_hold_a_caption(win, tmp_path, monkeypatch, answers):
    from captioner import model
    with monkeypatch.context() as m:
        def locked(*a, **k):
            raise PermissionError(13, "locked")
        m.setattr(model, "read_caption", locked)
        paths = _fill(win, tmp_path / "s", ["on the disk"])
        _type_and_fail(win, 0, "typed")
    answers.reply = QMessageBox.No
    for _ in range(2):  # it asks each time, and never writes over the caption by itself
        assert not win.close()
        assert win.model.items[0]["unsaved"] == "typed" and win.model.items[0]["caption"] == "on the disk"
        assert Path(paths[0]).with_suffix(".txt").read_text(encoding="utf-8") == "on the disk"
    answers.reply = QMessageBox.Yes
    assert win.close()


def test_quitting_while_the_model_loads_for_a_job_asks(win, answers):
    win.pending_job = (["a.png"], {})
    answers.reply = QMessageBox.No
    assert not win.close() and answers[-1][0] == "Quit"
    win.pending_job = None


@pytest.mark.parametrize("what", ["remove", "clear"])
def test_removing_images_saves_or_asks_about_kept_text(win, tmp_path, monkeypatch, answers, what):
    paths = _fill(win, tmp_path / "s", [None, "b"])

    def go():
        if what == "clear":
            return win.clear_list()
        win.grid.setCurrentIndex(win.proxy.index(win.proxy.mapFromSource(win.model.index(0)).row(), 0))
        win.remove_selected()
    with monkeypatch.context() as m:
        _lock(m)
        _type_and_fail(win, 0, "kept text")
        seen = []

        def ask(parent, title, text, *a):
            seen.append(text)
            return QMessageBox.No if "you typed" in text else QMessageBox.Yes
        m.setattr(QMessageBox, "question", staticmethod(ask))
        go()
        assert len(win.model.items) == 2 and any("00.png" in t for t in seen)
    go()  # the file is free again
    assert len(win.model.items) == (0 if what == "clear" else 1)
    assert Path(paths[0]).with_suffix(".txt").read_text(encoding="utf-8") == "kept text"


def test_the_wheel_never_changes_the_prompt_being_typed(win):
    win.sys_edit.setPlainText("MY UNSAVED PROMPT")
    before = win.prompt_combo.currentIndex()
    win.prompt_combo.setFocus()
    _wheel(win.prompt_combo)
    assert win.prompt_combo.currentIndex() == before and win.sys_edit.toPlainText() == "MY UNSAVED PROMPT"
    box = compare_dialog._PromptBox("A", [{"name": "x", "system": "s", "user": "u"}], ("mine", "too"))
    box.system.setPlainText("EDITED")
    _wheel(box.combo)
    assert box.combo.currentIndex() == 0 and box.system.toPlainText() == "EDITED"


def test_save_as_asks_before_it_replaces_another_prompt(win, monkeypatch, answers):
    a, b = win.prompts[0]["name"], win.prompts[1]
    win._reload_prompt_combo(a)
    old = dict(b)
    win.sys_edit.setPlainText("NEW ONE")
    monkeypatch.setattr(config, "save_prompts", lambda p: True)
    monkeypatch.setattr(SaveAsDialog, "exec", lambda dlg: dlg.name.setText(b["name"]) or True)
    answers.reply = QMessageBox.No
    win.save_prompt_as()
    assert win.prompts[1] == old and len(answers) == 1
    answers.reply = QMessageBox.Yes
    win.save_prompt_as()
    assert win.prompts[1]["system"] == "NEW ONE" and len(answers) == 2
    win.save_prompt_as()  # now it is the selected one: as with Save, no question
    assert len(answers) == 2


def test_a_compared_caption_that_was_not_saved_is_in_the_log(win, tmp_path, monkeypatch, answers):
    _fill(win, tmp_path / "s", ["old", "old"])
    win._save_compared([(0, "saved one")], "compare prompts")
    _lock(monkeypatch)
    changed, errors, _ = win._save_compared([(1, "the best caption")], "compare prompts")
    log = win.log_view.toPlainText()
    assert changed == 0 and errors and "not saved: the best caption" in log and "not saved: saved one" not in log


def test_text_from_the_instance_is_never_html(win, answers):
    win.job_engine = win.vast
    win.vast.stop_reason = "The run on vast.ai failed: <img src='//evil.example/x.png'>\nmore"
    win._on_finished()
    text = answers[-1][1]
    assert "<img" not in text and "&lt;img" in text and "<br>more" in text
    win.vast.stop_reason = "plain & simple"
    win._on_finished()
    assert answers[-1][1] == "plain & simple"
    win.job_engine = win.engine


# ------------------------------------------------------------------ export
def _items(tmp_path, *names):
    out = []
    for n in names:
        p = tmp_path / "x" / n / "1.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        out.append((str(p), "a caption", False))
    return out


def _names(plan):
    return sorted(f[1][:-1] for f in plan.files)


def test_a_year_in_a_folder_name_is_no_repeat_count(tmp_path):
    items = _items(tmp_path, "anna", "2024_trip")
    key = lambda n: fs.key_of(tmp_path / "x" / n)  # noqa: E731
    plain = export.build_plan(items)
    assert _names(plain) == [("2024_trip",), ("anna",)] and not plain.repeats_used
    # the Trainer's Folder repeats gets turned on for anna: 2024_trip must then count once
    used = export.build_plan(items, {key("anna"): 10})
    assert _names(used) == [("10_anna",), ("1_2024_trip",)] and used.repeats_used
    # a count of its own goes before the year, not instead of it
    both = export.build_plan(_items(tmp_path, "2023_trip", "2024_trip"), {key("2023_trip"): 5, key("2024_trip"): 5})
    assert _names(both) == [("5_2023_trip",), ("5_2024_trip",)]
    # an existing count elsewhere turns it on too
    assert _names(export.build_plan(_items(tmp_path, "5_bob", "2024_trip"))) == [("1_2024_trip",), ("5_bob",)]
    reg = export.build_plan(_items(tmp_path, "1_reg", "20240131_trip"))
    assert _names(reg) == [("1_20240131_trip",), ("1_reg",)] and reg.repeats_used
    # a high count that is no year or date stays a count
    high = export.build_plan(_items(tmp_path, "150_carl", "10_bobby"))
    assert _names(high) == [("10_bobby",), ("150_carl",)] and high.repeats_used


def test_the_export_window_names_a_folder_that_carries_a_count(tmp_path):
    dlg = ExportDialog(_items(tmp_path, "5_anna", "bob"), [], state={"parent": str(tmp_path / "out")})
    assert "5_anna starts with a number, so trainers read it as 5 repeats" in dlg.notes.text()
    dlg = ExportDialog(_items(tmp_path, "2024_trip", "bob"), [], state={"parent": str(tmp_path / "out")})
    assert "starts with a number" not in dlg.notes.text()


@pytest.mark.parametrize("typed", ["datasets", "D:" if os.name == "nt" else "./sets"])
def test_the_export_folder_must_be_a_full_path(tmp_path, typed):
    dlg = ExportDialog(_items(tmp_path, "bob"), [], state={"parent": str(tmp_path / "out")})
    assert dlg.export_btn.isEnabled()
    dlg.parent_box.setText(typed)
    assert not dlg.export_btn.isEnabled() and "full path" in dlg.error.text()
    dlg.parent_box.setText(f'"{tmp_path / "out"}"')  # Copy as path
    assert dlg.export_btn.isEnabled() and dlg.parent_dir() == str(tmp_path / "out")


# ------------------------------------------------------------------ the workflow job
def test_the_job_state_survives_a_scanner(tmp_path, monkeypatch):
    real, tries = os.replace, []

    def held_once(a, b):
        tries.append(b)
        if len(tries) == 1:
            raise PermissionError(13, "held by a scanner")
        return real(a, b)
    monkeypatch.setattr(os, "replace", held_once)

    class Work:
        state, recs, refused = tmp_path / "captioner.json", [], {"i1"}
    cls = next(c for c in vars(jobs).values() if isinstance(c, type) and hasattr(c, "_save_state"))
    cls._save_state(Work)
    assert json.loads(Work.state.read_text(encoding="utf-8"))["refused"] == ["i1"] and len(tries) == 2


# ------------------------------------------------------------------ vast.ai
@pytest.mark.parametrize("raw, key", [("abc123\r\n".encode("utf-16"), "abc123"), (b"\xef\xbb\xbfabc123\n", "abc123"),
                                      (b"abc123", "abc123"), (b"\x81\xfe\x00", "")])
def test_the_cli_key_file_in_any_encoding(tmp_path, monkeypatch, raw, key):
    f = tmp_path / "vast_api_key"
    f.write_bytes(raw)
    monkeypatch.setattr(vast, "_key_files", lambda: [f])
    assert vast.api_key({})[0] == key


class _Api:
    def __init__(self, found):
        self.found, self.calls = found, []

    def find_by_label(self, label):
        return self.found


def _engine(api, remote=None):
    e = VastEngine(reaper_starter=None)
    e.api_factory = lambda key: api
    e.sleep = lambda s: None
    if remote is not None:
        e.remote_factory = lambda *a: remote
    return e


@pytest.mark.parametrize("found, says", [(None, "could not be read"), ([], "No instance labelled")])
def test_recovery_says_when_the_list_could_not_be_read(found, says):
    run = {"run_id": "u1", "label": "rulz-cap-u1", "instance_id": None, "ids": {}, "state": "creating"}
    e = _engine(_Api(found))
    e.run_recover(run, "key", "download")
    assert says in e.stop_reason and run["state"] == "creating"


@pytest.mark.parametrize("found, says", [(None, "could not be read"), ([], "no instance labelled")])
def test_an_unclear_rental_says_when_the_list_could_not_be_read(monkeypatch, found, says):
    api = vast.VastApi("key")
    api.sleep = lambda s: None

    def broken(*a, **k):
        raise vast.VastError("no answer")
    monkeypatch.setattr(api, "call", broken)
    monkeypatch.setattr(api, "find_by_label", lambda label: found)
    with pytest.raises(vast.UnclearCreate, match=says):
        api.create(1, {}, "rulz-cap-u1")


def test_nothing_is_rented_without_ssh(win, monkeypatch, answers):
    monkeypatch.undo()
    monkeypatch.setattr(vast.shutil, "which", lambda name: None if name == "scp" else name)
    text = vast.missing_ssh()
    assert text.startswith("scp could not") and "OpenSSH" in text
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda p, t, msg, *a: shown.append(msg)))
    monkeypatch.setattr("captioner.main_window.VastDialog", lambda *a, **k: pytest.fail("the window opened"))
    win.caption_on_vast()
    assert shown == [text]


def test_odd_result_lines_do_not_stop_the_others():
    data = (b'{"id":"1","content":123}\n' + b'{"id":"2","content":' + b"[" * 100000 + b"\n"
            + b'{"id":"3","content":"a cat","finish_reason":"stop"}\n')
    recs = vast.records(data)
    assert [r["id"] for r in recs][-1] == "3"
    s = {"prefix": "", "suffix": "", "single_line": True}
    assert VastEngine.result(recs[0], s)[:2] == ("failed", "the instance sent a result that is not text")
    assert VastEngine.result(recs[-1], s) == ("caption", "a cat", False)


_SAVER = """import sys
from captioner import vast
for i in range(40):
    vast.save_run({"run_id": f"{sys.argv[1]}{i}", "state": "active"})
"""


def test_two_windows_saving_runs_at_once_keep_every_run():
    env = dict(os.environ, PYTHONPATH=str(APP))
    vast.runs_file().parent.mkdir(parents=True, exist_ok=True)
    ps = [subprocess.Popen([sys.executable, "-c", _SAVER, n], env=env, cwd=str(APP)) for n in "ab"]
    assert [p.wait(60) for p in ps] == [0, 0]
    assert len(vast.load_runs()) == 80


def test_a_held_runs_lock_does_not_block_a_save(monkeypatch):
    vast.runs_file().parent.mkdir(parents=True, exist_ok=True)
    real = vast._runs_file_lock
    with real():
        monkeypatch.setattr(vast, "_runs_file_lock", lambda: real(wait=0.1))
        vast.save_run({"run_id": "z", "state": "active"})
    assert [r["run_id"] for r in vast.load_runs()] == ["z"]


linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the instance's own shell script (Linux)")


@linux
def test_unpacking_can_be_sent_again(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    subprocess.run(["tar", "-cf", "upload.tar", "manifest.json"], cwd=tmp_path, check=True)
    (tmp_path / "manifest.json").unlink()
    cmd = UNPACK.replace(vast.REMOTE, str(tmp_path))
    assert str(tmp_path) in cmd
    for _ in range(2):  # the second time upload.tar is gone: done is done
        assert subprocess.run(["sh", "-c", cmd]).returncode == 0
        assert (tmp_path / "ready").exists() and (tmp_path / "manifest.json").exists()
        assert not (tmp_path / "upload.tar").exists()
    (tmp_path / "ready").unlink()
    assert subprocess.run(["sh", "-c", cmd], stderr=subprocess.DEVNULL).returncode != 0  # nothing to unpack
    assert not (tmp_path / "ready").exists()


@linux
def test_a_stalled_download_is_ended_and_goes_on_where_it_was(tmp_path):
    """The real dl() of setup.sh against a server that sends 1000 bytes and then nothing, twice."""
    body, asked, over = os.urandom(5000), [], threading.Event()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-").split("=")[1].split("-")[0])
            asked.append(start)
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            if len(asked) < 3:
                self.wfile.write(body[start:start + 1000])
                self.wfile.flush()
                over.wait(20)
                self.close_connection = True
            else:
                self.wfile.write(body[start:])
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    setup = vast.SETUP
    assert "--retry" not in setup[setup.index("dl(){"):setup.index("dl '@MODEL")]
    script = (f"cd '{tmp_path}'\nst(){{ :; }}\nfail(){{ echo \"$1\"; exit 1; }}\nHF=\nsleep(){{ :; }}\n"
              + setup[setup.index("CT="):setup.index("G=https")].replace("--speed-time 60", "--speed-time 1")
              + setup[setup.index("dl(){"):setup.index("dl '@MODEL")]
              + f"dl http://127.0.0.1:{srv.server_port}/m {len(body)} model.gguf\n")
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    try:
        r = subprocess.run(["bash", "-c", script], timeout=40, env=env, capture_output=True, text=True)
    finally:
        over.set()
        srv.shutdown()
        srv.server_close()
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "model.gguf").read_bytes() == body and asked == [0, 1000, 2000]


# ------------------------------------------------------------------ run.bat
def _wheel_file(folder, name, files):
    info = f"{name}-1.0.dist-info"
    with zipfile.ZipFile(folder / f"{name}-1.0-py3-none-any.whl", "w") as z:
        for path, text in files.items():
            z.writestr(path, text)
        z.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        z.writestr(f"{info}/RECORD", "")


@pytest.mark.skipif(os.name != "nt", reason="run.bat needs Windows")
def test_run_bat_finishes_an_install_that_was_interrupted(tmp_path):
    app = tmp_path / "app dir"
    app.mkdir()
    shutil.copy(APP / "run.bat", app)
    (app / "main.py").write_text("import requests, PySide6.QtWidgets\nopen('started.txt', 'a').write('x')\n")
    _wheel_file(app, "PySide6", {"PySide6/__init__.py": "", "PySide6/QtWidgets.py": ""})
    _wheel_file(app, "requests", {"requests/__init__.py": ""})
    (app / "requirements.txt").write_text("--no-index\n--find-links .\nPySide6\nrequests\n")
    subprocess.run([sys.executable, "-m", "venv", str(app / ".venv")], check=True)  # made, but no packages in it
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_"))}

    def run():
        r = subprocess.run(["cmd", "/c", "run.bat"], cwd=app, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=120)
        end = time.monotonic() + 30
        while not (app / "started.txt").exists() and time.monotonic() < end:
            time.sleep(0.1)
        assert (app / "started.txt").exists(), r.stdout + r.stderr
        for _ in range(50):
            try:
                (app / "started.txt").unlink()
                break
            except OSError:  # the app is still closing it
                time.sleep(0.1)
        return r.stdout
    assert "Installing the packages" in run()
    assert "Installing the packages" not in run()  # all there: it just starts
