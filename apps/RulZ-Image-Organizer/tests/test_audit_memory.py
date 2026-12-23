"""Memory: fewer copies and fewer loads, with the same results to the last pixel. These count what is alive (not
megabytes), and compare with the plain way of doing the same."""
import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage

from rulz import config, export, faces, imaging, scanner
from rulz.ai import server
from rulz.ai.jobs import Job
from test_ai_server import fake, free_ports  # noqa: F401 - a fixture
from test_audit_ui_pages import _wait, window  # noqa: F401 - a fixture
from test_export import _face, _photo

W, H = 700, 2 * imaging._STRIP + 37  # more than two strips, and a part of one


def _picture(mode: str) -> Image.Image:
    rng = np.random.default_rng(3)
    rgb = Image.fromarray(rng.integers(0, 256, (H, W, 3), np.uint8))
    alpha = Image.fromarray(rng.integers(0, 256, (H, W), np.uint8))
    if mode in ("RGBA", "LA"):
        im = rgb.convert(mode[:-1])
        im.putalpha(alpha)
        return im
    if mode == "P+":  # a palette with see-through colours
        im = rgb.quantize(64)
        im.info["transparency"] = bytes(range(0, 256, 4))
        return im
    if mode == "I;16":
        return Image.fromarray(rng.integers(0, 65536, (H, W), np.uint16))
    if mode == "I":
        return Image.fromarray(rng.integers(0, 65536, (H, W), np.int32))
    if mode in ("F", "F1"):
        return Image.fromarray(rng.random((H, W), np.float32) * (1 if mode == "F1" else 1000))
    return rgb.quantize(64) if mode == "P" else rgb.convert(mode)


def _plain(im: Image.Image, turn, max_side: int) -> np.ndarray:
    """What load() gives, worked out on whole pictures."""
    if turn:
        im = im.transpose(turn)
    if im.mode in imaging._HIGH_DEPTH:
        a = np.asarray(im, np.float32)
        hi = float(a.max())
        scale = 255.0 if im.mode == "F" and hi <= 1 else 255.0 / hi if im.mode == "F" else 255.0 / 65535
        im = Image.fromarray(np.clip(a * scale + 0.5, 0, 255).astype(np.uint8)).convert("RGB")
    elif im.mode in ("RGBA", "LA", "P"):
        rgba = im.convert("RGBA")
        im = Image.new("RGB", im.size, (255, 255, 255))
        im.paste(rgba, mask=rgba.getchannel("A"))
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(im)


@pytest.mark.parametrize("max_side", [200, 5000])  # made smaller, and as it is
@pytest.mark.parametrize("turn", [None, 6])
@pytest.mark.parametrize("mode, ext", [("RGB", "png"), ("L", "png"), ("RGBA", "png"), ("LA", "png"), ("P", "png"),
                                       ("P+", "png"), ("I;16", "png"), ("1", "png"), ("I", "tif"), ("F", "tif"),
                                       ("F1", "tif"), ("CMYK", "tif")])
def test_a_picture_is_the_same_without_the_copies(tmp_path, mode, ext, turn, max_side):
    im, path = _picture(mode), str(tmp_path / f"a.{ext}")
    if ext == "tif":
        turn = None  # Pillow turns a TIFF by itself
    exif = Image.Exif()
    if turn:
        exif[imaging._ORIENTATION] = turn
    im.save(path, exif=exif)
    with Image.open(path) as stored:
        stored.load()
        want = _plain(stored, imaging._TURNS.get(turn), max_side)
    got = imaging.load(path, max_side)
    assert got.image.mode == "RGB" and got.full_size == ((H, W) if turn else (W, H))
    assert np.array_equal(np.asarray(got.image), want)


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA", "I;16"])
def test_only_one_full_size_picture_is_left_when_it_is_made_smaller(tmp_path, monkeypatch, mode):
    path = str(tmp_path / "a.png")
    exif = Image.Exif()
    exif[imaging._ORIENTATION] = 6
    _picture(mode).save(path, exif=exif)
    alive, real = [], Image.Image.thumbnail

    def thumbnail(self, *args, **kw):
        gc.collect()
        alive.append(sum(isinstance(o, Image.Image) and sorted(o.size) == sorted((W, H)) for o in gc.get_objects()))
        return real(self, *args, **kw)

    monkeypatch.setattr(Image.Image, "thumbnail", thumbnail)
    imaging.load(path, 200)
    assert alive == [1]


# ---- the face models -------------------------------------------------------------------------------------------------
def test_the_threads_of_a_scan_share_the_big_models(monkeypatch):
    made = []

    def factory():
        made.append(faces.FaceEngine())
        return made[-1]

    make = scanner._twins(factory)
    together = threading.Barrier(3)
    with ThreadPoolExecutor(3) as pool:
        engines = list(pool.map(lambda _: (together.wait(20), make())[1], range(3)))
    assert len(made) == 1 and made[0] in engines
    assert len({id(e) for e in engines}) == len({id(e.detector) for e in engines}) == 3
    assert len({id(e.recognizer) for e in engines}) == len({id(e.expression_net) for e in engines}) == 1
    assert len({id(e.recognizer_lock) for e in engines}) == len({id(e.expression_lock) for e in engines}) == 1


def test_twins_at_work_together_give_what_one_engine_gives():
    rng = np.random.default_rng(5)
    pictures = [np.kron(rng.integers(0, 256, (12, 12, 3), np.uint8), np.ones((20, 20, 1), np.uint8)) for _ in range(12)]
    box = (0.2, 0.2, 0.5, 0.5)
    one = faces.FaceEngine()
    want = [one.embed_region(p, box) for p in pictures]
    local, first = threading.local(), faces.FaceEngine()

    def work(p):
        if not hasattr(local, "engine"):
            local.engine = first.twin()
        return local.engine.embed_region(p, box)

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(work, pictures))
    for a, b in zip(want, got):
        assert np.array_equal(a.embedding, b.embedding) and a.attrs == b.attrs and a.box == b.box


def test_the_viewers_face_models_are_let_go_of_when_idle(qapp, window, monkeypatch):  # noqa: F811
    v = window.viewer
    window._engine = object()
    v._embeds = 1
    v._engine_idle()
    assert window._engine is not None  # a face is being read with it
    monkeypatch.setattr(v, "_next_tag", lambda: None)
    v._engine_timer.setInterval(10)
    QGuiApplication.setOverrideCursor(Qt.BusyCursor)
    v._face_embedded(-1, None, "")
    _wait(qapp, lambda: window._engine is None)


# ---- the library -----------------------------------------------------------------------------------------------------
def test_embeddings_come_as_they_are_stored(db):
    ids, pids, vecs = db.embeddings("1")
    assert len(ids) == len(pids) == 0 and vecs.shape == (0, 128)
    db.x("INSERT INTO folders(id, path) VALUES(1, 'x')")
    db.x("INSERT INTO people(id, name) VALUES(7, 'Ann')")
    n = 2300  # more than two of the parts they are read in
    want = np.random.default_rng(1).random((n, 128), np.float32)
    with db.transaction():
        db.conn.executemany("INSERT INTO photos(id, folder_id, path) VALUES(?, 1, ?)", [(i, str(i)) for i in range(1, n + 1)])
        db.conn.executemany("INSERT INTO faces(id, photo_id, person_id, x, y, w, h, score, embedding) "
                            "VALUES(?, ?, ?, 0, 0, 1, 1, 1, ?)",
                            [(i, i, 7 if i % 3 == 0 else None, want[i - 1].tobytes()) for i in range(1, n + 1)])
    ids, pids, vecs = db.embeddings("id<=?", (n,))
    assert ids.dtype == pids.dtype == np.int64 and vecs.dtype == np.float32
    assert ids.tolist() == list(range(1, n + 1))
    assert pids.tolist() == [7 if i % 3 == 0 else -1 for i in range(1, n + 1)]
    assert np.array_equal(vecs, want) and not vecs.flags.writeable


def test_an_export_lets_go_of_a_photo_before_it_reads_the_next(db, tmp_path, monkeypatch):
    person = db.create_person("Ann")
    for i in range(3):
        pid, _ = _photo(db, tmp_path / "pics", f"{i}.jpg", size=(400, 400))
        _face(db, pid, person, box=(0.2, 0.2, 0.5, 0.5))
    old, left = [], []

    def render(path, boxes, *args):
        gc.collect()
        left.append(sum(r() is not None for r in old))
        out = [Image.new("RGB", (80, 80)) for _ in boxes]
        old.extend(weakref.ref(i) for i in out)
        return (400, 400), out

    monkeypatch.setattr(export, "render", render)
    res = export.export_training_set(db, person, str(tmp_path / "out"), export.TrainingOptions(size=0))
    assert res.written == 3 and left == [0, 0, 0]


def test_a_minimized_window_keeps_only_the_newest_thumbnails(qapp):
    from rulz.ui.thumbs import ThumbLoader, _cost

    t = ThumbLoader()
    for i in range(8):
        t._on_done(str(i), QImage(512, 512, QImage.Format_RGB32), False)  # 1 MB each
    t.get("0")  # shown again: the newest now
    t.trim(3)
    assert list(t.cache) == ["6", "7", "0"]
    assert t.cache_bytes == sum(_cost(p) for p in t.cache.values()) == 3 << 20


# ---- the AI server ---------------------------------------------------------------------------------------------------
def test_llama_server_keeps_no_old_requests_in_memory(monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_CACHE_RAM", raising=False)
    assert server.server_env({})["LLAMA_ARG_CACHE_RAM"] == "0"
    monkeypatch.setenv("LLAMA_ARG_CACHE_RAM", "512")  # the user's own choice
    assert server.server_env({})["LLAMA_ARG_CACHE_RAM"] == "512"


def test_a_captioner_that_is_loading_is_waited_for(fake):  # noqa: F811
    base, first = free_ports(2)
    fake.run_direct(base, "--fake-loading", "2", wait=False)
    eps, source = fake.manager().ensure(fake.cap(base_port=base), first, True, fake.log, lambda: False)
    assert source == "captioner" and eps[0]["url"] == f"http://127.0.0.1:{base}/v1"
    assert fake.launched == []  # the model is in the graphics card once
    assert sum("is loading the model" in line for line in fake.logs) == 1


def test_an_outdated_server_makes_room_before_the_wait(fake):  # noqa: F811
    base, first = free_ports(2)
    m = fake.manager()
    m.ensure(fake.cap(base_port=base), first, True, fake.log, lambda: False)
    fake.run_direct(base, "--fake-loading", "60", wait=False)
    end = time.monotonic() + 3
    with pytest.raises(server.Cancelled):  # other settings, so a new server is due
        m.ensure(fake.cap(base_port=base, ctx_size=1234), first, True, fake.log, lambda: time.monotonic() > end)
    assert len(fake.launched) == 1 and fake.launched[0].poll() is not None and not m.any_left()


def test_a_captioner_that_gets_ready_between_two_looks_is_used(fake, monkeypatch):  # noqa: F811
    base, first = free_ports(2)
    m = fake.manager()
    monkeypatch.setattr(m, "_wait_while_captioner_loads", lambda *a: fake.run_direct(base))
    _, source = m.ensure(fake.cap(base_port=base), first, True, fake.log, lambda: False)
    assert source == "captioner" and fake.launched == []


def test_any_left_sees_the_server_that_did_not_crash(fake):  # noqa: F811
    ports = free_ports(1)[0]
    m = fake.manager()
    m.ensure(fake.cap(), ports, True, fake.log, lambda: False)
    m._servers.append(type("Dead", (), {"alive": lambda s: False, "port": 0})())
    assert not m.running() and m.any_left()
    m._servers.pop()


def test_waiting_for_the_captioner_can_be_cancelled(fake):  # noqa: F811
    base, first = free_ports(2)
    fake.run_direct(base, "--fake-loading", "60", wait=False)
    end = time.monotonic() + 1
    with pytest.raises(server.Cancelled):
        fake.manager().ensure(fake.cap(base_port=base), first, True, fake.log, lambda: time.monotonic() > end)
    assert fake.launched == []


def test_a_captioner_that_dies_while_loading_is_replaced(fake):  # noqa: F811
    base, first = free_ports(2)
    theirs = fake.run_direct(base, "--fake-loading", "60", wait=False)
    threading.Timer(1, theirs.kill).start()
    _, source = fake.manager().ensure(fake.cap(base_port=base), first, True, fake.log, lambda: False)
    assert source == "own" and len(fake.launched) == 1


def test_another_program_that_answers_503_is_not_waited_for(monkeypatch):
    monkeypatch.setattr(server, "_health", lambda *a: (503, b"Service Unavailable"))
    assert not server.loading(1)
    monkeypatch.setattr(server, "_health", lambda *a: (503, b'{"error":{"message":"Loading model","code":503}}'))
    assert server.loading(1) and not server.healthy(1)


class _Servers:
    def __init__(self):
        self.on, self.stopped = True, 0

    def running(self):
        return False  # one of two has crashed

    def any_left(self):
        return self.on

    def stop(self):
        self.on, self.stopped = False, self.stopped + 1


def test_a_server_nothing_uses_any_more_is_stopped(qapp, window, monkeypatch):  # noqa: F811
    from rulz.ai import settings as ai_settings

    ai = window.ai
    ai._servers = mine = _Servers()

    def switch(mode):
        ai_settings.save({**ai_settings.load(), "mode": mode})
        window.ai_settings_changed()

    switch("captioner")
    assert mine.stopped == 0
    ai.job = Job("tag")
    switch("off")
    time.sleep(0.1)
    assert mine.stopped == 0  # a job still uses it
    ai.job = None
    window._ai_finished(Job("test"), "", True)
    _wait(qapp, lambda: mine.stopped == 1)
    window.ai_settings_changed()
    time.sleep(0.1)
    assert mine.stopped == 1
