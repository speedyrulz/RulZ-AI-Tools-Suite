"""Less memory for the same result (2.8.3)."""
import threading
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSize
from PySide6.QtGui import QColor, QImage, QImageReader

from captioner import backend, decode_gate, jobs, model, preview_window, vast
from captioner.config import DEFAULT_SETTINGS


def _image(path, side=64, fmt=QImage.Format_RGB32):
    img = QImage(side, side, fmt)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


# ---------------------------------------------------------------- pictures decoded at the same time
def _run_all(gate, sizes, hold=0.02):
    """Hold the gate with every size from a thread of its own; returns the most that was held at once."""
    lock, held, most = threading.Lock(), [0], [0]

    def work(size):
        with gate.hold(size):
            with lock:
                held[0] += size
                most[0] = max(most[0], held[0])
            time.sleep(hold)
            with lock:
                held[0] -= size
    threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in sizes]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
        assert not t.is_alive()
    assert gate.used == 0 and not gate._line
    return most[0]


def test_decodes_share_one_limit():
    assert _run_all(decode_gate.DecodeGate(100), [40] * 12) <= 100
    assert _run_all(decode_gate.DecodeGate(100), [250, 10, 250, 60, 60]) <= 250  # too large: alone, never refused
    assert _run_all(decode_gate.DecodeGate(100), [0] * 8) == 0


def test_a_large_decode_is_not_passed_over():
    gate, order = decode_gate.DecodeGate(100), []

    def work(name, size):
        with gate.hold(size):
            order.append(name)

    threads = [threading.Thread(target=work, args=a, daemon=True) for a in (("large", 90), ("small", 10))]
    with gate.hold(50):
        for n, t in enumerate(threads, 1):  # the small one would fit now, but the large one came first
            t.start()
            end = time.monotonic() + 10
            while len(gate._line) < n and time.monotonic() < end:
                time.sleep(0.005)
        assert order == []
    for t in threads:
        t.join(10)
    assert order == ["large", "small"]


def test_a_decode_that_fails_gives_its_room_back():
    gate = decode_gate.DecodeGate(100)
    with pytest.raises(ValueError), gate.hold(100):
        raise ValueError
    assert gate.used == 0


def test_decode_size(tmp_path):
    def size(path, scaled=None):
        r = QImageReader(path)
        return decode_gate.decode_size(r, r.size(), scaled)
    assert size(_image(tmp_path / "a.png", 400)) == 400 * 400 * 4
    assert size(_image(tmp_path / "a.png", 400), QSize(10, 10)) == 400 * 400 * 4  # decoded in full, then scaled
    assert size(_image(tmp_path / "deep.png", 400, QImage.Format_RGBA64)) == 400 * 400 * 8
    # Qt makes a full-size copy of these to scale them
    assert size(_image(tmp_path / "deep.png", 400, QImage.Format_RGBA64), QSize(10, 10)) == 400 * 400 * 16
    assert size(_image(tmp_path / "clear.png", 400, QImage.Format_ARGB32), QSize(10, 10)) == 400 * 400 * 8
    assert size(_image(tmp_path / "grey.png", 400, QImage.Format_Grayscale8), QSize(10, 10)) == 400 * 400 * 6
    assert size(_image(tmp_path / "grey.png", 400, QImage.Format_Grayscale8)) == 400 * 400
    assert size(_image(tmp_path / "a.jpg", 400), QSize(10, 10)) == 20 * 20 * 4  # scaled while it is decoded
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    assert size(str(tmp_path / "bad.png")) == 0


def test_captioning_and_thumbnails_wait_at_the_same_gate(tmp_path, monkeypatch):
    path, held = _image(tmp_path / "a.png", 300), []

    class Gate(decode_gate.DecodeGate):
        def hold(self, size):
            held.append(size)
            return super().hold(size)
    monkeypatch.setattr(decode_gate, "GATE", Gate(1000))
    assert backend.encode_image(path, 100)
    assert model._ThumbJob(path, None)._load().size() == QSize(256, 256)
    assert held == [300 * 300 * 4] * 2


# ---------------------------------------------------------------- pictures no longer needed
def test_a_closed_preview_lets_its_picture_go(tmp_path):
    m, px = model.ImageModel(), model.FilterProxy()
    px.setSourceModel(m)
    m.add_paths([_image(tmp_path / "a.png")])
    w = preview_window.PreviewWindow(m, px)
    w.show()
    assert w.view.image is not None
    w.close()  # the main window keeps `w` until the next preview is opened
    assert w.view.image is None and w.view._scaled is None and w._ahead is None
    w.deleteLater()
    QCoreApplication.sendPostedEvents(w, QEvent.DeferredDelete)


def test_a_job_does_not_hold_the_last_pictures_bytes(tmp_path):
    class Data(bytes):  # plain bytes can't be watched
        def __del__(self):
            gone.append(len(self))
    good = open(_image(tmp_path / "a.png"), "rb").read()
    placed, gone = [], []
    me = SimpleNamespace(job=SimpleNamespace(source=SimpleNamespace(read=Data),
                                             place=lambda name, data: placed.append((name, len(data)))))

    def place(data):
        return jobs._Captions._place(me, SimpleNamespace(item=data, img="a.png"))
    assert place(good) and placed == [("a.png", len(good))] and gone == [len(good)]
    assert not place(b"not a picture") and len(placed) == 1 and len(gone) == 2


# ---------------------------------------------------------------- llama-server's copies of old prompts
def test_llama_server_does_not_keep_every_finished_prompt(monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_CACHE_RAM", raising=False)
    for over in ({}, {"CUDA_VISIBLE_DEVICES": "1"}):
        assert backend.ServerManager.server_env(over)["LLAMA_ARG_CACHE_RAM"] == "0"
    monkeypatch.setenv("LLAMA_ARG_CACHE_RAM", "4096")  # the user's own choice
    assert backend.ServerManager.server_env({})["LLAMA_ARG_CACHE_RAM"] == "4096"


def test_nor_does_the_one_on_vast():
    script = vast.setup_script(vast.MODELS[0], 1, 2, 4096, DEFAULT_SETTINGS)
    assert script.count(" --cache-ram 0 -c 8192 --parallel 2 ") == 1
