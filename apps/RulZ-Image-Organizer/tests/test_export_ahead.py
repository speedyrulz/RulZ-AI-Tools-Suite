"""A training set reads several photos at once, and writes what it wrote when it read one after the other. What is read
together is counted, not timed."""
import os
import threading

import numpy as np
from PIL import Image

from rulz import export
from rulz.export import TrainingOptions
from test_export import _face, _files, _photo, _rescanned


def _noise(path, seed, size=(1600, 1200)):
    small = np.random.default_rng(seed).integers(0, 256, (12, 16, 3), np.uint8)
    Image.fromarray(small).resize(size, Image.Resampling.BICUBIC).save(path, quality=90)


def _library(db, tmp_path, n, **kw):
    """``n`` different photos with Anna in them, the first with two of her faces."""
    person = db.create_person("Änna")
    made = []
    for i in range(n):
        pid, path = _photo(db, tmp_path / "pics", f"é{i}.jpg", taken=1_600_000_000 + i, **kw)
        _noise(path, i)
        _rescanned(db, pid, path)
        _face(db, pid, person)
        made.append((pid, path))
    _face(db, made[0][0], person, box=(0.1, 0.1, 0.2, 0.2))
    return person, made


def test_photos_are_read_at_the_same_time(db, tmp_path, monkeypatch):
    monkeypatch.setattr(export.os, "cpu_count", lambda: 8)
    person, _ = _library(db, tmp_path, 4)
    both, real = threading.Barrier(2), export.render

    def render(*args):
        both.wait(20)  # broken, and the photo unreadable, when no second one is being read
        return real(*args)

    monkeypatch.setattr(export, "render", render)
    res = export.export_training_set(db, person, str(tmp_path / "out"), TrainingOptions())
    assert (res.written, res.problems) == (5, [])


def test_the_files_are_the_ones_reading_one_by_one_gives(db, tmp_path, monkeypatch):
    person, made = _library(db, tmp_path, 12)
    made[2][1].write_bytes(b"not a picture")
    _rescanned(db, *made[2])
    made[5][1].unlink()
    made[6][1].write_bytes(made[7][1].read_bytes() + b"changed since the scan")
    small, path = _photo(db, tmp_path / "pics", "small.jpg", taken=1_600_000_003)
    _face(db, small, person, box=(0.4, 0.4, 0.01, 0.01))
    out = tmp_path / "out", tmp_path / "one by one"
    seen = [], []
    for opts in (TrainingOptions(write_txt=True, trigger="anna"), TrainingOptions(crop="photo", size=768)):
        results = []
        for n, to in enumerate(out):
            with monkeypatch.context() as m:
                if n:
                    m.setattr(export, "_reading", lambda groups, o: [
                        (g, lambda g=g: export._read_photo(g, o)) for g in groups])
                results.append(export.export_training_set(db, person, str(to), opts, lambda *a: seen[n].append(a)))
        a, b = results
        assert (a.written, a.skipped, a.texts, a.reasons, a.problems, a.total) == \
            (b.written, b.skipped, b.texts, b.reasons, b.problems, b.total)
        assert a.written >= 9 and len(a.problems) == 3 and a.reasons["too small"] == 1
    assert seen[0] == seen[1]
    assert _files(out[0]) == _files(out[1]) != []
    for name in os.listdir(out[0]):
        assert (out[0] / name).read_bytes() == (out[1] / name).read_bytes()


def test_it_stops_between_two_photos_and_reads_no_further(db, tmp_path, monkeypatch):
    person, _ = _library(db, tmp_path, 30)
    read, real = [], export.render
    monkeypatch.setattr(export, "render", lambda *a: read.append(a[0]) or real(*a))
    done = []
    res = export.export_training_set(db, person, str(tmp_path / "out"), TrainingOptions(size=768),
                                     lambda n, *a: done.append(n), should_stop=lambda: len(done) >= 2)
    assert res.stopped and res.written == 3 and res.skipped == 31 - 3  # the first photo has two faces
    assert _files(tmp_path / "out") == ["Änna_0001.jpg", "Änna_0002.jpg", "Änna_0003.jpg"]
    assert len(read) <= 2 + 2 * export.READERS
    assert not [t for t in threading.enumerate() if t.name.startswith("export")]


def test_big_photos_are_read_one_at_a_time(db, tmp_path, monkeypatch):
    person, _ = _library(db, tmp_path, 5)
    monkeypatch.setattr(export, "AHEAD_PIXELS", 1600 * 1200 * 2 - 1)  # not even two of these
    now, most, lock, real = [], [], threading.Lock(), export.render

    def render(*args):
        with lock:
            now.append(1)
            most.append(len(now))
        try:
            return real(*args)
        finally:
            with lock:
                now.pop()

    monkeypatch.setattr(export, "render", render)
    res = export.export_training_set(db, person, str(tmp_path / "out"), TrainingOptions())
    assert res.written == 6 and max(most) == 1


def test_a_person_without_photos_and_one_with_a_single_photo(db, tmp_path):
    nobody = db.create_person("Nobody")
    res = export.export_training_set(db, nobody, str(tmp_path / "a"), TrainingOptions())
    assert (res.written, res.total, res.stopped) == (0, 0, False)
    person, _ = _library(db, tmp_path, 1)
    res = export.export_training_set(db, person, str(tmp_path / "b"), TrainingOptions())
    assert res.written == 2 and _files(tmp_path / "b") == ["Änna_0001.jpg", "Änna_0002.jpg"]
