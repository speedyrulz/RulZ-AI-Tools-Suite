"""python -m posematch: library add/list/remove, prune and index."""

import os
import signal

import pytest

from posematch.__main__ import main
from posematch.engine import registry
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import DataLock


def _refs(tmp_path, n=3):
    folder = tmp_path / "refs"
    for i in range(n):
        make_fake_image(folder / f"img{i}.png", -60 + 40 * i)
    return folder


def _run(tmp_path, *args):
    return main(["--data-dir", str(tmp_path / "data"), *map(str, args)])


def test_add_list_index_remove_prune(tmp_path, capsys):
    folder = _refs(tmp_path)
    assert _run(tmp_path, "library", "add", "Mine", folder) == 0
    out = capsys.readouterr().out
    assert "created library 'Mine'" in out and "added folder" in out and "nothing was scanned" in out
    assert _run(tmp_path, "library", "add", "mine", folder) == 0
    assert "already in the library, unchanged" in capsys.readouterr().out
    assert _run(tmp_path, "library", "list") == 0
    out = capsys.readouterr().out
    assert "Mine" in out and "files: 0" in out and "analysed with" not in out

    assert _run(tmp_path, "index", "mine", "--engine", "fake") == 0
    out = capsys.readouterr().out
    assert "[1/3]" in out and "[3/3]" in out and "ok, 1 person" in out
    assert "3 files in the library; 0 already analysed" in out and "3 ok" in out
    assert _run(tmp_path, "index", "Mine", "--engine", "fake") == 0
    out = capsys.readouterr().out
    assert "[1/" not in out and "3 already analysed" in out

    assert _run(tmp_path, "library", "list") == 0
    out = capsys.readouterr().out
    assert "files: 3" in out and "analysed with fake-v1: 3 of 3" in out

    assert _run(tmp_path, "prune") == 0
    assert "deleted 0 file records" in capsys.readouterr().out
    assert _run(tmp_path, "library", "remove", "MINE") == 0
    out = capsys.readouterr().out
    assert "deleted 3 file records, 3 analyses, 3 people, 3 thumbnails" in out
    assert "no image file was touched" in out
    assert sorted(p.name for p in folder.iterdir()) == ["img0.png", "img1.png", "img2.png"]
    assert _run(tmp_path, "library", "list") == 0
    assert "no libraries" in capsys.readouterr().out


def test_bad_arguments_and_input_exit_2(tmp_path, capsys):
    folder = _refs(tmp_path, 1)
    assert _run(tmp_path, "library", "add", "L", tmp_path / "nowhere") == 2
    assert "no such file or folder" in capsys.readouterr().err
    assert _run(tmp_path, "library", "list") == 0  # nothing was added, not even the library
    assert "no libraries" in capsys.readouterr().out
    assert _run(tmp_path, "library", "add", "L", folder) == 0
    assert _run(tmp_path, "index", "L", "--engine", "nope") == 2
    assert "unknown engine" in capsys.readouterr().err
    assert _run(tmp_path, "index", "Other", "--engine", "fake") == 2
    assert "no library named" in capsys.readouterr().err
    assert _run(tmp_path, "library", "remove", "Other") == 2
    for argv in ([], ["index", "L"], ["library"], ["library", "add", "L"]):
        with pytest.raises(SystemExit) as e:
            main(["--data-dir", str(tmp_path / "data"), *argv])
        assert e.value.code == 2


def test_a_model_that_fails_to_load_exits_1_with_one_line(tmp_path, capsys, monkeypatch):
    class NoLoad(FakeEngine):
        engine_id = "noload-v1"

        def load(self, device):
            raise FileNotFoundError("model file missing: nowhere.onnx")

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "noload", NoLoad)
    folder = _refs(tmp_path)
    _run(tmp_path, "library", "add", "L", folder)
    capsys.readouterr()
    assert _run(tmp_path, "index", "L", "--engine", "noload", "--device", "Some Card",
                "--in-process") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "noload-v1" in err[0] and "'Some Card'" in err[0]
    assert "nowhere.onnx" in err[0] and "Traceback" not in err[0]
    # nothing was recorded for the failed load
    assert _run(tmp_path, "library", "list") == 0
    assert "analysed with" not in capsys.readouterr().out


def test_index_refuses_while_the_data_folder_is_locked(tmp_path, capsys):
    folder = _refs(tmp_path, 1)
    _run(tmp_path, "library", "add", "L", folder)
    capsys.readouterr()
    with DataLock(tmp_path / "data"):
        assert _run(tmp_path, "index", "L", "--engine", "fake") == 1
        assert "another index" in capsys.readouterr().err
        assert _run(tmp_path, "prune") == 1
    assert _run(tmp_path, "index", "L", "--engine", "fake") == 0


def test_a_database_of_another_version_exits_1(tmp_path, capsys):
    from posematch.library import connect

    conn = connect(tmp_path / "data")
    conn.execute("UPDATE meta SET value = '7' WHERE key = 'schema_version'")
    conn.close()
    assert _run(tmp_path, "library", "list") == 1
    assert "schema_version=7" in capsys.readouterr().err


def test_ctrl_c_stops_after_the_current_image_and_a_second_run_resumes(tmp_path, capsys, monkeypatch):
    folder = _refs(tmp_path, 4)
    _run(tmp_path, "library", "add", "L", folder)
    capsys.readouterr()
    before = signal.getsignal(signal.SIGINT)
    calls = []

    class Interrupted(FakeEngine):
        def analyse(self, image_rgb, boxes=None):
            calls.append(1)
            if len(calls) == 2:  # Ctrl+C arrives while the second image is being analysed
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return super().analyse(image_rgb, boxes)

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "interrupted", Interrupted)
    assert _run(tmp_path, "index", "L", "--engine", "interrupted", "--in-process") == 0
    out = capsys.readouterr().out
    assert "[2/4]" in out and "[3/4]" not in out and "stopped; run index again to resume" in out
    assert signal.getsignal(signal.SIGINT) is before  # the handler is restored
    assert _run(tmp_path, "index", "L", "--engine", "interrupted", "--in-process") == 0
    out = capsys.readouterr().out
    assert "[1/2]" in out and "2 already analysed" in out and "stopped" not in out


def test_a_second_ctrl_c_raises_at_once(tmp_path, monkeypatch):
    folder = _refs(tmp_path, 3)
    _run(tmp_path, "library", "add", "L", folder)

    class Impatient(FakeEngine):
        def analyse(self, image_rgb, boxes=None):
            handler = signal.getsignal(signal.SIGINT)
            handler(signal.SIGINT, None)
            handler(signal.SIGINT, None)

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "impatient", Impatient)
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, "index", "L", "--engine", "impatient", "--in-process")
    assert signal.getsignal(signal.SIGINT) is before


def test_missing_source_is_reported_not_fatal(tmp_path, capsys):
    folder = _refs(tmp_path, 2)
    _run(tmp_path, "library", "add", "L", folder)
    _run(tmp_path, "index", "L", "--engine", "fake")
    os.rename(folder, tmp_path / "away")
    capsys.readouterr()
    assert _run(tmp_path, "index", "L", "--engine", "fake") == 0
    out = capsys.readouterr().out
    assert "source is missing" in out and "2 already analysed" in out


def test_five_engine_errors_in_a_row_exit_1_without_a_traceback(tmp_path, capsys, monkeypatch):
    class Broken(FakeEngine):
        engine_id = "broken-v1"

        def analyse(self, image_rgb, boxes=None):
            raise RuntimeError("always")

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "broken", Broken)
    folder = _refs(tmp_path, 8)
    assert _run(tmp_path, "library", "add", "L", folder) == 0
    capsys.readouterr()
    assert _run(tmp_path, "index", "L", "--engine", "broken", "--in-process") == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert err.strip().splitlines()[-1].startswith("error: stopped after 5 engine errors in a row")
    assert "RuntimeError: always" in err and "saved" in err
    from posematch.library import connect

    conn = connect(tmp_path / "data")
    try:
        rows = conn.execute("SELECT status FROM analyses").fetchall()
    finally:
        conn.close()
    assert [r["status"] for r in rows] == ["engine_error"] * 5


def test_non_ascii_names_do_not_crash_a_redirected_stdout(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from PIL import Image

    folder = tmp_path / "参考"
    folder.mkdir()
    Image.new("RGB", (8, 8), (200, 10, 10)).save(folder / "a.png")
    env = dict(os.environ, PYTHONIOENCODING="cp1252", CUDA_VISIBLE_DEVICES="-1")
    repo = Path(__file__).resolve().parent.parent
    r = subprocess.run(
        [sys.executable, "-m", "posematch", "--data-dir", str(tmp_path / "data"),
         "library", "add", "L", str(folder)],
        cwd=repo, env=env, capture_output=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr.decode("cp1252", "replace")
    assert b"Traceback" not in r.stderr
    assert b"\\u53c2" in r.stdout  # backslash-replaced, not a crash
