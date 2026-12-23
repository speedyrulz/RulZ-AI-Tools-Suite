"""The slowdowns left over from the speed audit of 2026-12 (0.3.5): slow drives and nvidia-smi."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from posematch import gpu
from posematch.engine import nlf
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.gpu import Card
from posematch.library import add_sources, index_library, load_reference_set
from posematch.library import files as files_module
from posematch.library.files import map_files
from test_worker import UUID_A, UUID_B, fake_cards, make, read_env, rec  # noqa: F401 - fixtures

CARD = Card(1, "NVIDIA GeForce RTX 4060 Ti", UUID_B, 13000, 16380)


# -- looking at many files -------------------------------------------------------------------


def test_a_fast_disk_is_asked_without_threads(monkeypatch):
    monkeypatch.setattr(files_module, "_SLOW_S", 1.0)
    seen = set()
    paths = [str(i) for i in range(500)]
    assert map_files(lambda p: seen.add(threading.current_thread()) or p + "!", paths) == [p + "!" for p in paths]
    assert seen == {threading.current_thread()}
    assert map_files(str, []) == []


def test_a_slow_drive_is_asked_by_several_threads_in_the_same_order():
    busy, most, lock = [0], [0], threading.Lock()

    def ask(path):
        with lock:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        time.sleep(0.002)
        with lock:
            busy[0] -= 1
        return int(path) * 2

    assert map_files(ask, [str(i) for i in range(400)]) == [i * 2 for i in range(400)]
    assert most[0] > 4


def test_one_slow_moment_is_not_a_slow_drive():
    seen = set()

    def ask(path):
        if path == "70":
            time.sleep(0.1)
        seen.add(threading.current_thread())

    map_files(ask, [str(i) for i in range(2000)])
    assert seen == {threading.current_thread()}


def test_an_error_of_a_file_is_raised_here():
    def ask(path):
        time.sleep(0.001)
        if path == "200":
            raise RuntimeError(path)

    with pytest.raises(RuntimeError, match="200"):
        map_files(ask, [str(i) for i in range(300)])


def test_it_goes_on_when_no_thread_can_be_started(monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(files_module, "_SLOW_S", -1.0)
    monkeypatch.setattr(threading.Thread, "start", refuse)
    assert map_files(int, [str(i) for i in range(400)]) == list(range(400))


def test_the_process_can_end_while_a_drive_hangs():
    code = (
        "import threading, time\n"
        "from posematch.library.files import map_files\n"
        "ask = lambda p: time.sleep(0.001 if int(p) < 128 else 60)\n"
        "threading.Thread(target=map_files, args=(ask, [str(i) for i in range(4000)]), daemon=True).start()\n"
        "time.sleep(1)\n"
    )
    root = Path(files_module.__file__).parents[2]
    subprocess.run([sys.executable, "-c", code], cwd=root, timeout=30, check=True)


def test_a_library_on_a_slow_drive_gives_the_same_answer(tmp_path, monkeypatch):
    refs = tmp_path / "refs"
    for i in range(6):
        make_fake_image(refs / f"{i}.png", 10.0 * i)
    data = tmp_path / "data"
    add_sources(data, "L", [refs])
    index_library(data, "L", FakeEngine(), "cpu")
    (refs / "2.png").unlink()
    os.utime(refs / "4.png", ns=(1, 1))

    def read():
        s = load_reference_set(data, "L", "fake-v1", True)
        return [r.path for r in s.rows], {k: [e.path for e in v] for k, v in s.groups.items()}

    local = read()
    assert len(local[0]) == 4 and len(local[1]["missing"]) == len(local[1]["not_analysed"]) == 1
    monkeypatch.setattr(files_module, "_BLOCK", 1)
    monkeypatch.setattr(files_module, "_SLOW_S", -1.0)  # every drive counts as slow
    assert read() == local
    summary = index_library(data, "L", FakeEngine(), "cpu")
    assert summary.members == 5 and summary.already_valid == 4 and summary.analysed["ok"] == 1


# -- nvidia-smi once per start ---------------------------------------------------------------


def _hand(monkeypatch, card=CARD, age=0.0):
    env = gpu.hand_over(card)
    [(name, value)] = env.items()
    when, *rest = json.loads(value)
    monkeypatch.setenv(name, json.dumps([when - age, *rest]))
    return name


def test_a_card_is_handed_over_once(monkeypatch):
    name = _hand(monkeypatch)
    assert gpu.handed_card(UUID_B.upper()) == CARD
    assert name not in os.environ and gpu.handed_card(UUID_B) is None


@pytest.mark.parametrize("age", [60.0, -60.0])
def test_an_old_card_is_not_used(monkeypatch, age):
    _hand(monkeypatch, age=age)
    assert gpu.handed_card(UUID_B) is None


@pytest.mark.parametrize("text", ["", "x", "3", "[1]", '[1, "a", "b", "c", "d", "e"]'])
def test_a_broken_card_is_not_used(monkeypatch, text):
    monkeypatch.setenv("POSEMATCH_CARD", text)
    assert gpu.handed_card(UUID_B) is None


def test_another_card_is_not_used(monkeypatch):
    _hand(monkeypatch)
    assert gpu.handed_card(UUID_A) is None


@pytest.mark.parametrize("handed, asked", [(CARD, 0), (Card(1, CARD.name, UUID_B, 100, 16380), 1), (None, 1)])
def test_nlf_asks_nvidia_smi_only_when_it_has_to(tmp_path, monkeypatch, handed, asked):
    """Too little memory a moment ago is looked at again before it is refused."""
    path = tmp_path / "m"
    path.write_bytes(b"aaaa")
    monkeypatch.setattr(nlf, "MODEL_SIZE", 4)
    monkeypatch.setattr(nlf, "MODEL_SHA256", "0" * 64)  # the load ends here, after the card
    calls = []
    monkeypatch.setattr(gpu, "list_cards", lambda: calls.append(1) or [CARD])
    if handed is not None:
        _hand(monkeypatch, handed)
    with pytest.raises(ValueError, match="SHA-256"):
        nlf.NlfEngine(model=path).load(UUID_B)
    assert len(calls) == asked


def test_only_the_first_worker_gets_the_card(rec, make, tmp_path, monkeypatch):  # noqa: F811
    """A later worker (after an unload) is started from the remembered card: its free memory is old."""
    fake_cards(monkeypatch)
    given = []
    worker = make("t-env", "RTX 4060 Ti")
    real = worker._child_env
    monkeypatch.setattr(worker, "_child_env", lambda extra: given.append(dict(extra)) or real(extra))
    image = make_fake_image(tmp_path / "a.png", 0)
    worker.analyse_file(image)
    worker.unload()
    worker.analyse_file(image)
    assert read_env(rec)["device"] == UUID_B
    assert json.loads(given[0]["POSEMATCH_CARD"])[1:] == [1, CARD.name, UUID_B, 13000, 16380]
    assert "POSEMATCH_CARD" not in given[1] and "POSEMATCH_CARD" not in os.environ
