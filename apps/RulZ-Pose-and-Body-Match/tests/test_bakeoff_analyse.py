import json
import os

import pytest

from posematch.contract import FORMAT_VERSION
from posematch.engine.fake import FakeEngine, make_fake_image
from tools.bakeoff.analyse import EngineSession, analyse_images, path_key


class CountingEngine(FakeEngine):
    def __init__(self, engine_id="fake-v1", fail_on_call=None):
        super().__init__()
        self.engine_id = engine_id
        self.fail_on_call = fail_on_call
        self.unloaded = False

    def analyse(self, image_rgb, boxes=None):
        if self.fail_on_call is not None and self.analyse_calls + 1 == self.fail_on_call:
            raise RuntimeError("boom")
        return super().analyse(image_rgb, boxes)

    def unload(self):
        super().unload()
        self.unloaded = True


def _make(tmp_path):
    a = make_fake_image(tmp_path / "a.png", 0)
    b = make_fake_image(tmp_path / "b.png", 40, second_person=True, hide_legs=True)
    c = make_fake_image(tmp_path / "c.png", 0, no_person=True)
    d = tmp_path / "d.jpg"
    d.write_text("not an image")
    return [a, b, c, d]


def test_statuses_and_file_format(tmp_path):
    paths = _make(tmp_path)
    saved = tmp_path / "out" / "inputs.json"
    engine = CountingEngine()
    res = analyse_images(engine, paths, saved, device="cpu")
    assert engine.unloaded
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["format_version"] == FORMAT_VERSION
    assert data["engine_id"] == "fake-v1" and data["has_joint_conf"] is True and data["device"] == "cpu"
    imgs = data["images"]
    assert set(imgs) == {path_key(p) for p in paths}
    assert all("\\" not in k for k in imgs)
    st = {k.rsplit("/", 1)[-1]: v for k, v in imgs.items()}
    assert st["a.png"]["status"] == "ok" and len(st["a.png"]["people"]) == 1
    assert st["a.png"]["width"] == 96 and st["a.png"]["height"] == 144
    assert st["a.png"]["size"] > 0 and st["a.png"]["mtime_ns"] > 0
    assert st["b.png"]["status"] == "ok" and len(st["b.png"]["people"]) == 2
    assert st["c.png"]["status"] == "no_person" and st["c.png"]["people"] == []
    assert st["d.jpg"]["status"] == "unreadable" and st["d.jpg"]["error"]
    assert st["a.png"]["error"] is None
    assert isinstance(st["a.png"]["load_s"], float) and isinstance(st["a.png"]["analyse_s"], float)
    # most prominent first: the larger person comes first
    first, second = st["b.png"]["people"]
    area = lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1])  # noqa: E731
    assert area(first) > area(second)
    # hidden legs are null in the file
    assert any(v is None for row in first["joints3d"] for v in row)
    assert res["images"].keys() == imgs.keys()


def test_resume(tmp_path):
    paths = _make(tmp_path)
    saved = tmp_path / "s.json"
    e1 = CountingEngine()
    analyse_images(e1, paths, saved)
    assert e1.analyse_calls == 3
    e2 = CountingEngine()
    analyse_images(e2, paths, saved)
    assert e2.analyse_calls == 0 and not e2.unloaded  # never loaded: nothing to do
    # touch a file: mtime changes
    st = os.stat(paths[0])
    os.utime(paths[0], ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    e3 = CountingEngine()
    analyse_images(e3, paths, saved)
    assert e3.analyse_calls == 1
    # change a file's size
    make_fake_image(paths[1], 40, size=(120, 160))
    e4 = CountingEngine()
    analyse_images(e4, paths, saved)
    assert e4.analyse_calls == 1
    # another engine id starts fresh
    e5 = CountingEngine(engine_id="other-v2")
    out = analyse_images(e5, paths, saved)
    assert e5.analyse_calls == 3 and out["engine_id"] == "other-v2"
    # removed files are dropped
    out = analyse_images(CountingEngine(engine_id="other-v2"), paths[:1], saved)
    assert list(out["images"]) == [path_key(paths[0])]
    assert list(json.loads(saved.read_text(encoding="utf-8"))["images"]) == [path_key(paths[0])]


def test_format_version_change_starts_fresh(tmp_path):
    paths = _make(tmp_path)[:1]
    saved = tmp_path / "s.json"
    analyse_images(CountingEngine(), paths, saved)
    data = json.loads(saved.read_text(encoding="utf-8"))
    data["format_version"] = FORMAT_VERSION + 1
    saved.write_text(json.dumps(data), encoding="utf-8")
    e = CountingEngine()
    analyse_images(e, paths, saved)
    assert e.analyse_calls == 1


class FailingEngine(CountingEngine):
    """Raises on the images whose red channel value is in `bad_reds`."""

    def __init__(self, bad_names=(), exc=RuntimeError("boom"), **kw):
        super().__init__(**kw)
        self.bad_names = set(bad_names)
        self.exc = exc
        self.current = None

    def analyse(self, image_rgb, boxes=None):
        if int(image_rgb[0, 0, 0]) in self.bad_names:
            self.analyse_calls += 1
            raise self.exc
        return super().analyse(image_rgb, boxes)


def _red(yaw):
    return int(round((yaw + 180) / 2))


def test_engine_error_is_recorded_and_run_continues(tmp_path):
    paths = [make_fake_image(tmp_path / f"i{n}.png", y) for n, y in enumerate((0, 20, 40, 60))]
    saved = tmp_path / "s.json"
    e = FailingEngine(bad_names={_red(20)})
    res = analyse_images(e, paths, saved)
    st = {k.rsplit("/", 1)[-1]: v for k, v in res["images"].items()}
    assert st["i1.png"]["status"] == "engine_error" and "boom" in st["i1.png"]["error"]
    assert st["i1.png"]["people"] == [] and st["i1.png"]["width"] == 96
    assert [st[f"i{n}.png"]["status"] for n in (0, 2, 3)] == ["ok"] * 3
    assert e.unloaded
    # not reused: tried again next run, others are skipped
    e2 = CountingEngine()
    res2 = analyse_images(e2, paths, saved)
    assert e2.analyse_calls == 1
    assert {v["status"] for v in res2["images"].values()} == {"ok"}


def test_five_failures_in_a_row_reraise_with_results_saved(tmp_path):
    good = [make_fake_image(tmp_path / f"a{n}.png", 0) for n in range(2)]
    bad = [make_fake_image(tmp_path / f"b{n}.png", 20, size=(96 + n, 144)) for n in range(6)]
    saved = tmp_path / "s.json"
    e = FailingEngine(bad_names={_red(20)})
    with pytest.raises(RuntimeError, match="boom"):
        analyse_images(e, good + bad, saved)
    assert e.unloaded and not e.loaded
    data = json.loads(saved.read_text(encoding="utf-8"))["images"]
    statuses = [v["status"] for v in data.values()]
    assert statuses.count("ok") == 2 and statuses.count("engine_error") == 5
    assert len(data) == 7  # the 6th bad image was never reached
    # a success in between resets the counter
    mixed = [make_fake_image(tmp_path / f"m{n}.png", 20, size=(100 + n, 144)) for n in range(8)]
    ok = make_fake_image(tmp_path / "okk.png", 0)
    order = mixed[:4] + [ok] + mixed[4:8]
    e3 = FailingEngine(bad_names={_red(20)})
    out = analyse_images(e3, order, tmp_path / "s2.json")
    assert sum(v["status"] == "engine_error" for v in out["images"].values()) == 8


def test_interruption_keeps_valid_previous_records(tmp_path):
    a, b, c = (make_fake_image(tmp_path / f"{n}.png", y) for n, y in (("a", 0), ("b", 10), ("c", 20)))
    saved = tmp_path / "s.json"
    analyse_images(CountingEngine(), [a, b, c], saved)
    st = os.stat(c)
    os.utime(c, ns=(st.st_atime_ns, st.st_mtime_ns + 7_000_000_000))
    for exc in (RuntimeError("boom"), KeyboardInterrupt()):
        e = FailingEngine(bad_names={_red(20)}, exc=exc)
        try:
            analyse_images(e, [a, b, c], saved)
        except BaseException as caught:  # KeyboardInterrupt is not an Exception
            assert isinstance(caught, KeyboardInterrupt)
        data = json.loads(saved.read_text(encoding="utf-8"))["images"]
        assert path_key(a) in data and path_key(b) in data
        assert e.unloaded


def test_load_failure_still_unloads(tmp_path):
    paths = _make(tmp_path)[:1]

    class BadLoad(CountingEngine):
        def load(self, device):
            raise MemoryError("half loaded")

    e = BadLoad()
    with pytest.raises(MemoryError):
        analyse_images(e, paths, tmp_path / "s.json")
    assert e.unloaded


def test_session_passed_in_is_used_and_not_closed(tmp_path):
    paths = _make(tmp_path)[:2]
    e = CountingEngine()
    session = EngineSession(e, "cpu")
    out = analyse_images(e, paths, tmp_path / "s.json", session=session)
    assert e.loaded and not e.unloaded and e.analyse_calls == 2
    assert out["engine_load_s"] is not None and session.load_s is not None
    out2 = analyse_images(e, paths[:1], tmp_path / "s2.json", session=session)
    assert out2["engine_load_s"] is None  # this call did not load
    session.close()
    session.close()
    assert e.unloaded


def test_pipeline_loads_engine_once_and_lazily(tmp_path):
    from tools.bakeoff.pipeline import run_bakeoff

    class Loads(CountingEngine):
        loads = 0

        def load(self, device):
            Loads.loads += 1
            super().load(device)

    ins, refs = tmp_path / "ins", tmp_path / "refs"
    make_fake_image(ins / "a.png", 0)
    make_fake_image(refs / "r.png", 0)

    def stub(q, r, w, m):
        from posematch.contract import PairScore
        return PairScore("ok", 50.0, 50.0, 50.0, False, 0.0, (), 5, False)

    e = Loads()
    run_bakeoff([e], ins, refs, tmp_path / "out", scorer=stub)
    assert Loads.loads == 1 and e.unloaded
    Loads.loads = 0
    e2 = Loads()
    run_bakeoff([e2], ins, refs, tmp_path / "out", scorer=stub)  # everything resumes
    assert Loads.loads == 0 and not e2.unloaded


def test_periodic_save_and_no_temp_files(tmp_path):
    paths = [make_fake_image(tmp_path / f"i{n:02d}.png", n * 4) for n in range(45)]
    saved = tmp_path / "o" / "s.json"
    snapshots = []

    class Spy(CountingEngine):
        def analyse(self, image_rgb, boxes=None):
            if saved.exists():
                snapshots.append(len(json.loads(saved.read_text(encoding="utf-8"))["images"]))
            return super().analyse(image_rgb, boxes)

    analyse_images(Spy(), paths, saved)
    assert max(snapshots) == 40  # written after 20 and after 40 images
    assert sorted(p.name for p in saved.parent.iterdir()) == ["s.json"]


class RaisingLoad(CountingEngine):
    def __init__(self):
        super().__init__()
        self.load_calls = 0
        self.unload_calls = 0

    def load(self, device):
        self.load_calls += 1
        raise FileNotFoundError("model file missing")

    def unload(self):
        self.unload_calls += 1
        super().unload()


def _records(path):
    return json.loads(path.read_text(encoding="utf-8"))["images"].values()


def test_load_error_analyse_images_stops_at_once(tmp_path):
    paths = [make_fake_image(tmp_path / f"i{n}.png", 0) for n in range(4)]
    e = RaisingLoad()
    with pytest.raises(FileNotFoundError, match="model file missing"):
        analyse_images(e, paths, tmp_path / "s.json")
    assert e.load_calls == 1 and e.unload_calls == 1 and e.analyse_calls == 0
    assert all(r["status"] != "engine_error" for r in _records(tmp_path / "s.json"))


def test_session_refuses_reuse_after_failed_load(tmp_path):
    paths = [make_fake_image(tmp_path / f"i{n}.png", 0) for n in range(2)]
    e = RaisingLoad()
    session = EngineSession(e, "cpu")
    with pytest.raises(FileNotFoundError):
        analyse_images(e, paths, tmp_path / "s.json", session=session)
    with pytest.raises(RuntimeError, match="failed to load"):
        analyse_images(e, paths, tmp_path / "s.json", session=session)
    assert e.load_calls == 1 and e.analyse_calls == 0
    assert all(r["status"] != "engine_error" for r in _records(tmp_path / "s.json"))
    session.close()
    assert e.unload_calls == 1


def test_load_error_through_run_bakeoff(tmp_path):
    from tools.bakeoff.pipeline import run_bakeoff

    ins, refs = tmp_path / "ins", tmp_path / "refs"
    for n in range(3):
        make_fake_image(ins / f"a{n}.png", 0)
        make_fake_image(refs / f"r{n}.png", 0)
    e = RaisingLoad()
    with pytest.raises(FileNotFoundError, match="model file missing"):
        run_bakeoff([e], ins, refs, tmp_path / "out", scorer=lambda *a: None)
    assert e.load_calls == 1 and e.unload_calls == 1
    assert not any(r["status"] == "engine_error" for r in _records(tmp_path / "out" / "fake-v1" / "inputs.json"))
    assert not (tmp_path / "out" / "fake-v1" / "refs.json").exists()


def test_load_time_not_in_first_analyse_s(tmp_path):
    import time

    class SlowLoad(CountingEngine):
        def load(self, device):
            time.sleep(0.3)
            super().load(device)

    paths = [make_fake_image(tmp_path / f"i{n}.png", 0) for n in range(2)]
    out = analyse_images(SlowLoad(), paths, tmp_path / "s.json")
    assert out["engine_load_s"] >= 0.29
    assert all(r["analyse_s"] < 0.2 for r in out["images"].values())
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["engine_load_s"] >= 0.29


def test_resume_has_no_load_and_timings(tmp_path):
    import statistics
    from posematch.contract import PairScore
    from tools.bakeoff.pipeline import run_bakeoff

    ins, refs = tmp_path / "ins", tmp_path / "refs"
    for n in range(3):
        make_fake_image(ins / f"a{n}.png", 10 * n)
        make_fake_image(refs / f"r{n}.png", 10 * n)

    def stub(q, r, w, m):
        return PairScore("ok", 50.0, 50.0, 50.0, False, 0.0, (), 5, False)

    first = run_bakeoff([FakeEngine()], ins, refs, tmp_path / "out", scorer=stub)
    t = first["engines"][0]["timings"]
    assert t["engine_load_s"] is not None
    recs = [r for f in ("inputs.json", "refs.json")
            for r in _records(tmp_path / "out" / "fake-v1" / f)]
    expected = statistics.fmean(r["load_s"] + r["analyse_s"] for r in recs)
    assert t["total_mean_s"] == pytest.approx(expected)
    assert t["projected_2000_s"] == pytest.approx(2000 * expected)
    assert t["mean_s"] == pytest.approx(statistics.fmean(r["analyse_s"] for r in recs))
    e2 = CountingEngine()
    again = run_bakeoff([e2], ins, refs, tmp_path / "out", scorer=stub)
    assert again["engines"][0]["timings"]["engine_load_s"] is None
    assert not e2.unloaded and e2.analyse_calls == 0
    assert json.loads((tmp_path / "out" / "fake-v1" / "inputs.json").read_text(encoding="utf-8"))["engine_load_s"] is None
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "not loaded this run" in page and "Decoding mean" in page
