"""python -m posematch index and rank through the worker process (the default), with the test
engines of tests/worker_engines.py. Everything runs on the CPU in tmp_path."""

from __future__ import annotations

import _thread
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import worker_engines as WE  # noqa: E402

from posematch import __main__ as cli  # noqa: E402
from posematch import gpu  # noqa: E402
from posematch.__main__ import main  # noqa: E402
from posematch.engine.fake import make_fake_image  # noqa: E402
from posematch.gpu import Card  # noqa: E402
from posematch.library import connect  # noqa: E402


@pytest.fixture
def rec(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "rec"
    folder.mkdir()
    monkeypatch.setenv("POSEMATCH_EXTRA_ENGINES", "worker_engines")
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(TESTS_DIR) + (os.pathsep + old if old else ""))
    monkeypatch.setenv(WE.DIR_ENV, str(folder))
    return folder


@pytest.fixture
def workers(monkeypatch):
    """The EngineWorker objects the command line made, so a test can see them closed."""
    made = []
    real = cli.EngineWorker

    def recording(*args, **kwargs):
        worker = real(*args, **kwargs)
        made.append(worker)
        return worker

    monkeypatch.setattr(cli, "EngineWorker", recording)
    yield made
    for worker in made:
        worker.close()


def run(tmp_path, *args):
    return main(["--data-dir", str(tmp_path / "data"), *map(str, args)])


def refs(tmp_path, n=4, name="refs") -> Path:
    folder = tmp_path / name
    for i in range(n):
        make_fake_image(folder / f"img{i}.png", -60 + 40 * i)
    return folder


def add_library(tmp_path, n=4) -> Path:
    folder = refs(tmp_path, n)
    assert run(tmp_path, "library", "add", "L", folder) == 0
    return folder


def loads(rec: Path) -> list[str]:
    path = rec / "loads.txt"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def analyses(data: Path):
    conn = connect(data)
    try:
        return conn.execute("SELECT status, error FROM analyses").fetchall()
    finally:
        conn.close()


def dump(data: Path) -> dict:
    """The database and thumbnails, without the timing columns."""
    conn = connect(data)
    try:
        out = {
            "files": [tuple(r) for r in conn.execute(
                "SELECT key, path, size, mtime_ns FROM files ORDER BY key")],
            "analyses": [tuple(r) for r in conn.execute(
                "SELECT file_id, engine_id, size, mtime_ns, status, error, width, height "
                "FROM analyses ORDER BY file_id, engine_id")],
            "people": [tuple(r) for r in conn.execute(
                "SELECT * FROM people ORDER BY file_id, engine_id, idx")],
            "engines": [tuple(r) for r in conn.execute("SELECT * FROM engines ORDER BY 1")],
        }
    finally:
        conn.close()
    out["thumbs"] = {p.name: p.read_bytes() for p in sorted((data / "thumbs").iterdir())}
    return out


def test_index_then_rank_through_the_worker(rec, tmp_path, capsys, workers):
    add_library(tmp_path)
    capsys.readouterr()
    assert run(tmp_path, "index", "L", "--engine", "t-rec") == 0
    out = capsys.readouterr().out
    assert "[4/4]" in out and "4 ok" in out and "model load:" in out
    assert len(workers) == 1 and workers[0]._child is None  # closed at the end
    assert len(loads(rec)) == 1
    q = make_fake_image(tmp_path / "q.png", 50, second_person=True)
    assert run(tmp_path, "rank", q, "--library", "L", "--engine", "t-rec") == 0
    out = capsys.readouterr().out
    assert "engine: t-rec-v1" in out and "ranked: 4" in out and "person 0 of 2" in out
    assert len(workers) == 2 and workers[1]._child is None
    assert len(loads(rec)) == 2


def test_an_unchanged_library_never_starts_the_worker(rec, tmp_path, capsys, workers):
    add_library(tmp_path, 2)
    assert run(tmp_path, "index", "L", "--engine", "t-rec") == 0
    assert run(tmp_path, "index", "L", "--engine", "t-rec") == 0
    assert "2 already analysed" in capsys.readouterr().out
    assert len(loads(rec)) == 1  # only the first run loaded the model


def test_rows_and_thumbnails_equal_an_in_process_run(rec, tmp_path):
    folder = refs(tmp_path, 3)
    make_fake_image(folder / "legs.png", 70, hide_legs=True, second_person=True)
    make_fake_image(folder / "nobody.png", 10, no_person=True)
    (folder / "bad.png").write_bytes(b"not an image")
    dumps = []
    for name, extra in (("worker", []), ("inproc", ["--in-process"])):
        base = tmp_path / name
        assert main(["--data-dir", str(base), "library", "add", "L", str(folder)]) == 0
        assert main(["--data-dir", str(base), "index", "L", "--engine", "t-rec", *extra]) == 0
        dumps.append(dump(base))
    a, b = dumps
    assert a["thumbs"] and a["people"]
    assert a == b
    assert {r[4] for r in a["analyses"]} == {"ok", "no_person", "unreadable"}


def test_a_load_failure_is_one_line_and_records_nothing(rec, tmp_path, capsys, workers):
    add_library(tmp_path)
    capsys.readouterr()
    assert run(tmp_path, "index", "L", "--engine", "t-load-raise") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "t-load-raise-v1" in err[0] and "ValueError: bad model file" in err[0]
    assert analyses(tmp_path / "data") == []
    assert len(loads(rec)) == 1 and workers[0]._child is None
    q = make_fake_image(tmp_path / "q.png", 0)
    assert run(tmp_path, "rank", q, "--library", "L", "--engine", "t-load-raise") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "could not be loaded" in err[0]


def test_five_engine_errors_in_a_row_exit_1(rec, tmp_path, capsys, workers):
    folder = refs(tmp_path, 8)
    assert run(tmp_path, "library", "add", "L", folder) == 0
    capsys.readouterr()
    assert run(tmp_path, "index", "L", "--engine", "t-analyse-raise") == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    last = err.strip().splitlines()[-1]
    assert last.startswith("error: stopped after 5 engine errors in a row")
    assert "RuntimeError: analyse blew up" in last
    assert [r["status"] for r in analyses(tmp_path / "data")] == ["engine_error"] * 5
    assert workers[0]._child is None
    # thumbnails of the failed images are kept, as in an in-process run
    assert len(list((tmp_path / "data" / "thumbs").iterdir())) == 5


def test_a_worker_crash_on_an_image_is_an_engine_error_for_it(rec, tmp_path, capsys):
    folder = refs(tmp_path, 2)
    assert run(tmp_path, "library", "add", "L", folder) == 0
    capsys.readouterr()
    assert run(tmp_path, "index", "L", "--engine", "t-analyse-crash") == 0
    out = capsys.readouterr().out
    assert "2 engine errors" in out and "WorkerCrashed" in out
    assert [r["status"] for r in analyses(tmp_path / "data")] == ["engine_error"] * 2


def fake_cards(monkeypatch):
    cards = [Card(0, "NVIDIA GeForce RTX 3090", "GPU-a", 20000, 24576),
             Card(1, "NVIDIA GeForce RTX 4060 Ti", "GPU-b", 13000, 16380)]
    monkeypatch.setattr(gpu, "list_cards", lambda: cards)


def test_not_enough_vram_at_load_is_one_line_and_records_nothing(rec, tmp_path, capsys, monkeypatch):
    fake_cards(monkeypatch)
    add_library(tmp_path)
    capsys.readouterr()
    assert run(tmp_path, "index", "L", "--engine", "t-vram-load") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "not enough VRAM" in err[0]
    assert "Card X" in err[0] and "1000 MiB free" in err[0] and "3072 MiB needed" in err[0]
    assert "RTX 3090: 20000 MiB" in err[0] and "RTX 4060 Ti: 13000 MiB" in err[0]
    assert analyses(tmp_path / "data") == []


def test_not_enough_vram_while_analysing_stops_the_run_and_records_nothing(
    rec, tmp_path, capsys, monkeypatch, workers
):
    fake_cards(monkeypatch)
    add_library(tmp_path)
    capsys.readouterr()
    assert run(tmp_path, "index", "L", "--engine", "t-oom-analyse") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "not enough VRAM" in err[0] and "while analyse" in err[0]
    assert analyses(tmp_path / "data") == []  # the card is at fault, not the image
    assert workers[0]._child is None
    q = make_fake_image(tmp_path / "q.png", 0)
    assert run(tmp_path, "rank", q, "--library", "L", "--engine", "t-oom-analyse") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "not enough VRAM" in err[0]


def test_bad_arguments_and_unreadable_input_fail_before_the_model_loads(
    rec, tmp_path, capsys, workers
):
    q = make_fake_image(tmp_path / "q.png", 50)
    assert run(tmp_path, "rank", q, "--library", "L", "--engine", "t-rec") == 2  # no data yet
    add_library(tmp_path)
    assert run(tmp_path, "index", "L", "--engine", "t-rec", "--in-process") == 0
    capsys.readouterr()
    base = ["rank", q, "--library", "L", "--engine", "t-rec"]
    assert run(tmp_path, "rank", q, "--library", "L", "--engine", "nope") == 2
    for extra in (["--top", "0"], ["--person", "-1"], ["--pose-weight", "-1"]):
        assert run(tmp_path, *base, *extra) == 2
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert run(tmp_path, "rank", bad, "--library", "L", "--engine", "t-rec") == 2
    assert run(tmp_path, "rank", tmp_path / "missing.png", "--library", "L",
               "--engine", "t-rec") == 2
    assert run(tmp_path, "index", "Other", "--engine", "t-rec") == 2
    assert len(loads(rec)) == 1  # only the --in-process index above loaded the model
    assert all(w._child is None for w in workers)


def test_a_worker_crash_on_the_rank_input_is_one_line(rec, tmp_path, capsys):
    add_library(tmp_path, 2)
    assert run(tmp_path, "index", "L", "--engine", "t-rec", "--in-process") == 0
    q = make_fake_image(tmp_path / "q.png", 0)
    capsys.readouterr()
    assert run(tmp_path, "rank", q, "--library", "L", "--engine", "t-analyse-crash") == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "the engine failed on the input image" in err[0]
    assert "exit code 7" in err[0] and "Traceback" not in err[0]


def test_ctrl_c_during_a_worker_analyse_stops_after_the_current_image(
    rec, tmp_path, capsys, workers
):
    add_library(tmp_path, 4)
    capsys.readouterr()
    before = signal.getsignal(signal.SIGINT)

    def interrupt_then_release():
        end = time.monotonic() + 30
        while (rec / "state.txt").exists() is False and time.monotonic() < end:
            time.sleep(0.02)
        _thread.interrupt_main(signal.SIGINT)  # runs the command's SIGINT handler in the parent
        time.sleep(0.5)
        (rec / "release").write_text("go")  # the image in progress now finishes

    timer = threading.Thread(target=interrupt_then_release)
    timer.start()
    code = run(tmp_path, "index", "L", "--engine", "t-wait-release")
    timer.join(10)
    out = capsys.readouterr().out
    assert code == 0
    assert "stopping after the current image" in out
    assert "[1/4]" in out and "[2/4]" not in out and "stopped; run index again to resume" in out
    assert signal.getsignal(signal.SIGINT) is before
    assert len(analyses(tmp_path / "data")) == 1
    assert workers[0]._child is None
    assert run(tmp_path, "index", "L", "--engine", "t-wait-release") == 0  # the second run resumes
    out = capsys.readouterr().out
    assert "[1/3]" in out and "1 already analysed" in out
