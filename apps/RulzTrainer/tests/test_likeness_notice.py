"""status likeness_notice: when face or body scoring (or the face detector) cannot start, the run goes on and the
Monitor says what is off, why and what to do. The log lines stay as they were (checkrun matches them)."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import bodysim, facesim  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.app import remoterun  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


class Status:
    def __init__(self):
        self.data = {}

    def update(self, **k):
        self.data.update(k)


def _trainer(**cfg):
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(**cfg)
    tr.face_detector = None
    tr.status = Status()
    tr._setup_gold = lambda scorer: None
    tr._stage_progress = lambda *a: None
    return tr


def _notice(tr):
    return tr.status.data.get("likeness_notice", "")


def _fake_scorer(fail=0, refs=True):
    state = {"calls": 0}

    class Fake:
        def __init__(self, provider, det_size, model_name="buffalo_l", progress=None):
            state["calls"] += 1
            if state["calls"] <= fail:
                raise OSError("buffalo_l could not be downloaded after 4 attempts: [SSL: UNEXPECTED_EOF_WHILE_READING]")
            self.model_name, self.refs, self.ref_self_similarity = model_name, [], None

        def set_references(self, paths):
            self.refs = [(p, None) for p in paths] if refs else []

    return Fake


def test_a_face_model_that_will_not_load_says_so_and_the_log_line_is_unchanged(monkeypatch, caplog):
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", _fake_scorer(fail=9))
    tr = _trainer(face_refs=["a.png"])
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert tr._make_face_scorer() is None
    assert any(r.getMessage().startswith("Could not initialise face scoring (buffalo_l could not be downloaded")
               and r.getMessage().endswith("); disabled") for r in caplog.records)
    text = _notice(tr)
    assert text.startswith("No face scores in this run: the face model could not be loaded (")
    assert "UNEXPECTED_EOF" in text and "Training goes on" in text and "the download is tried again at the start" in text
    assert "\u2014" not in text and len(text) < 600


def test_a_model_that_fails_for_another_reason_promises_no_download(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("onnx session failed")

    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", broken)
    tr = _trainer(face_refs=["a.png"])
    assert tr._make_face_scorer() is None
    assert "onnx session failed" in _notice(tr) and "download" not in _notice(tr)


def test_missing_face_libraries_say_to_install_them(monkeypatch):
    monkeypatch.setattr(facesim, "available", lambda: (False, "face scoring needs 'insightface'"))
    tr = _trainer(face_refs=["a.png"])
    assert tr._make_face_scorer() is None
    assert "needs 'insightface'" in _notice(tr) and "install them" in _notice(tr)


def test_no_face_in_the_references_says_to_pick_other_pictures(monkeypatch):
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", _fake_scorer(refs=False))
    tr = _trainer(face_refs=["a.png"])
    assert tr._make_face_scorer() is None
    assert "no face was found" in _notice(tr) and "pick other reference pictures" in _notice(tr)
    assert "download" not in _notice(tr)


def test_a_detector_that_failed_keeps_its_notice_when_the_scorer_then_works(monkeypatch):
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", _fake_scorer(fail=1))
    tr = _trainer(face_refs=["a.png"], region_weights=True, likeness_curriculum=True)
    assert tr._ensure_face_detector() is None
    first = _notice(tr)
    assert first.startswith("The face detector could not be loaded when the run needed it (") and "in an earlier run" in first
    assert "the download is tried again" in first
    assert tr._make_face_scorer() is not None  # the second load works
    assert _notice(tr) == first and "No face scores" not in _notice(tr)
    assert tr._ensure_face_detector() is tr.face_detector and _notice(tr) == first


def test_a_detector_without_libraries_says_so_and_is_not_added_twice(monkeypatch):
    monkeypatch.setattr(facesim, "available", lambda: (False, "face scoring needs 'insightface'"))
    tr = _trainer(id_align=True)
    assert tr._ensure_face_detector() is None and tr._ensure_face_detector() is None
    assert _notice(tr).count("The face detector could not be loaded") == 1
    assert "install the face libraries" in _notice(tr) and "download" not in _notice(tr)


def test_the_same_failed_download_is_explained_once(monkeypatch):
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", _fake_scorer(fail=9))
    tr = _trainer(face_refs=["a.png"])
    assert tr._ensure_face_detector() is None and tr._make_face_scorer() is None
    assert _notice(tr).count("the download is tried again at the start") == 1
    assert _notice(tr).startswith("No face scores in this run: the face model could not be downloaded. The face detector")


def test_nothing_failing_sets_no_notice(monkeypatch):
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", _fake_scorer())
    tr = _trainer(face_refs=["a.png"])
    assert tr._make_face_scorer() is not None and tr._ensure_face_detector() is not None
    assert "likeness_notice" not in tr.status.data


def test_a_body_scorer_that_will_not_load_says_so(monkeypatch, caplog):
    def broken(*a, **k):
        raise OSError("pose model could not be downloaded after 4 attempts: timed out")

    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "BodyScorer", broken)
    tr = _trainer(body_refs=["b.png"])
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert tr._make_body_scorer() is None
    assert any(r.getMessage().startswith("Could not initialise body scoring (") for r in caplog.records)
    assert _notice(tr).startswith("No body scores in this run: the body model could not be loaded (")
    assert "the download is tried again at the start" in _notice(tr)


def test_body_references_with_nobody_usable_and_missing_libraries(monkeypatch):
    class Empty:
        ready = False

        def __init__(self, *a, **k):
            pass

        def set_references(self, paths):
            pass

    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "BodyScorer", Empty)
    tr = _trainer(body_refs=["b.png"])
    assert tr._make_body_scorer() is None and "no usable person was found" in _notice(tr)
    monkeypatch.setattr(bodysim, "available", lambda: (False, "body scoring needs 'mediapipe'"))
    tr = _trainer(body_refs=["b.png"])
    assert tr._make_body_scorer() is None and "install them" in _notice(tr)


def test_the_notice_keeps_what_is_there_and_a_bare_status_is_fine():
    tr = _trainer()
    tr.status.data["likeness_notice"] = "Earlier."
    tr._likeness_notice("One.")
    tr._likeness_notice("One.")
    assert _notice(tr) == "Earlier. One."
    bare = T.Trainer.__new__(T.Trainer)
    bare.status = SimpleNamespace(update=lambda **k: seen.update(k))
    seen = {}
    bare._likeness_notice("A.")
    bare._likeness_notice("A.")
    bare._likeness_notice("B.")
    assert seen == {"likeness_notice": "A. B."}
    T.Trainer.__new__(T.Trainer)._likeness_notice("no status at all")


def test_a_rented_run_passes_the_notice_on():
    out = remoterun.clean({"run_id": "r1", "likeness_notice": "No face scores in this run: x.", "secret": "no"}, "job")
    assert out["likeness_notice"] == "No face scores in this run: x." and "secret" not in out
