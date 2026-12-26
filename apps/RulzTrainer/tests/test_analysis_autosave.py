"""The face and body analysis of a dataset is saved while it runs: a run stopped or killed at picture 9,900 of 10,000
used to look at all of them again, because faces.json and bodies.json were written once, after the last picture."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import atomic  # noqa: E402
from rulztrainer import regions as R  # noqa: E402

KINDS = ["faces", "bodies"]


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(t=500.0)
    monkeypatch.setattr(R, "time", SimpleNamespace(monotonic=lambda: now.t), raising=False)
    return now


@pytest.fixture
def pictures(tmp_path):
    out = []
    for i in range(10):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (32, 24), (i, 0, 0)).save(p)
        out.append(SimpleNamespace(image=p))
    return out


def _analyse(kind, items, cache, clock, seconds=25.0, stop_at=None, fail=(), looked=None, **kw):
    """One pass in which every picture takes `seconds`; Ctrl+C at picture `stop_at`."""
    looked = [] if looked is None else looked

    def look(path):
        n = int(Path(path).stem)
        looked.append(n)
        if n == stop_at:
            raise KeyboardInterrupt
        clock.t += seconds
        if n in fail:
            raise RuntimeError("unreadable")
        return n

    if kind == "bodies":
        return R.analyze_bodies(items, lambda p: [look(p) / 10], cache, **kw)

    def faces(path):
        n = look(path)
        return [SimpleNamespace(bbox=[1.0, 2.0, 10.0 + n, 12.0], kps=[[3.0, 4.0]], det_score=0.9,
                                normed_embedding=[n / 10] * 4)]

    return R.analyze_faces(items, SimpleNamespace(faces=faces), cache, **kw)


@pytest.fixture
def writes(monkeypatch):
    seen, real = [], atomic.writing

    def writing(path):
        seen.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(atomic, "writing", writing)
    return seen


@pytest.mark.parametrize("kind", KINDS)
def test_a_stopped_analysis_goes_on_where_it_was_saved(tmp_path, clock, pictures, kind):
    whole = tmp_path / "whole.json"
    found = _analyse(kind, pictures, whole, clock)
    cache = tmp_path / "c" / f"{kind}.json"
    with pytest.raises(KeyboardInterrupt):
        _analyse(kind, pictures, cache, clock, stop_at=8)
    kept = json.loads(cache.read_text())
    assert len(kept) == 6 and not list(cache.parent.glob("*.tmp"))  # saved at 75 s and 150 s: 25 s a picture
    looked = []
    assert _analyse(kind, pictures, cache, clock, looked=looked) == found
    assert looked == [6, 7, 8, 9] and cache.read_bytes() == whole.read_bytes()


@pytest.mark.parametrize("kind", KINDS)
def test_a_pass_that_ends_writes_the_file_it_always_wrote(tmp_path, clock, pictures, kind, monkeypatch, writes):
    saved, once = tmp_path / "saved.json", tmp_path / "once.json"
    a = _analyse(kind, pictures, saved, clock, fail={2})
    assert writes == ["saved.json"] * 3  # every 60 s or so (picture 2 failed: with the next one), and at the end
    monkeypatch.setattr(R, "SAVE_EVERY", float("inf"))
    b = _analyse(kind, pictures, once, clock, fail={2})
    assert writes[3:] == ["once.json"]
    assert a == b and saved.read_bytes() == once.read_bytes()


@pytest.mark.parametrize("kind", KINDS)
def test_a_quick_pass_and_one_with_nothing_to_do_write_as_before(tmp_path, clock, pictures, kind, writes):
    cache = tmp_path / f"{kind}.json"
    _analyse(kind, pictures, cache, clock, seconds=1.0)
    assert len(writes) == 1
    clock.t += 1000
    _analyse(kind, pictures, cache, clock)
    assert len(writes) == 1
    _analyse(kind, pictures, cache, clock, seconds=1.0, recache=True)
    assert len(writes) == 2


@pytest.mark.parametrize("kind", KINDS)
def test_a_save_that_fails_on_the_way_does_not_stop_the_pass(tmp_path, clock, pictures, kind, monkeypatch, caplog):
    cache, real, tries = tmp_path / f"{kind}.json", atomic.writing, []

    def writing(path):
        tries.append(clock.t)
        if len(tries) == 1:
            raise PermissionError("in use")
        return real(path)

    monkeypatch.setattr(atomic, "writing", writing)
    assert len(_analyse(kind, pictures, cache, clock)) == 10
    assert len(json.loads(cache.read_text())) == 10 and "in use" in caplog.text


def test_saving_a_large_file_stays_a_small_part_of_the_time(tmp_path, clock, pictures, monkeypatch):
    """The whole file is written each time, which takes seconds with embeddings of 20,000 pictures."""
    real, at = atomic.writing, []

    def slow(path):
        at.append(clock.t)
        clock.t += 9.0
        return real(path)

    monkeypatch.setattr(atomic, "writing", slow)
    _analyse("bodies", pictures, tmp_path / "bodies.json", clock, seconds=50.0)
    assert at == [600.0, 809.0, 1018.0]  # 100 s in, 180 s or more after that save ended, and the end
