"""Regression tests for the core audit findings (scanner, body, AI client, jobs, server, build script)."""
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ai_stub import StubAI, save_photo
from rulz import scanner
from rulz.ai import client, settings as ai_settings
from rulz.faces import DetectedFace, FaceAttrs


def _never():
    return False


def _photos(folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (64, 48), (i * 40, 90, 160)).save(folder / f"img{i:03d}.jpg")
    return folder


class _Engine:
    body = None

    def detect(self, bgr):
        return [DetectedFace((0.25, 0.25, 0.5, 0.5), 0.9, np.ones(128, np.float32) / np.sqrt(128), FaceAttrs())]


def _synced(db, tmp_path, n=3):
    folder = _photos(tmp_path / "pics", n)
    db.add_folder(str(folder))
    scanner.sync_files(db, lambda *a: None, _never)
    return folder


# ---- B1: an unreachable photo stays pending ----------------------------------------------------------------
def test_unreachable_photo_stays_pending_and_is_analyzed_when_back(db, tmp_path):
    folder = _synced(db, tmp_path)
    away = tmp_path / "away.jpg"
    os.rename(folder / "img001.jpg", away)  # the drive drops during analysis
    seen = []
    n = scanner.process_pending(db, lambda *a: seen.append(a), lambda: None, _never, engine_factory=_Engine)
    row = db.one("SELECT faces_done, error FROM photos WHERE path LIKE '%img001.jpg'")
    assert (row[0], row[1]) == (0, None)
    assert n == 2 and db.one("SELECT COUNT(*) FROM photos WHERE faces_done=1")[0] == 2
    assert seen[-1][0] == 3 and seen[-1][1] == 3  # progress still reaches the end
    os.rename(away, folder / "img001.jpg")  # back, same size and date
    scanner.sync_files(db, lambda *a: None, _never)
    assert scanner.process_pending(db, lambda *a: None, lambda: None, _never, engine_factory=_Engine) == 1
    row = db.one("SELECT faces_done, error FROM photos WHERE path LIKE '%img001.jpg'")
    assert (row[0], row[1]) == (1, None)
    assert db.one("SELECT COUNT(*) FROM faces")[0] == 3


def test_open_failure_that_clears_before_the_recheck_stays_pending(db, tmp_path, monkeypatch):
    # A lock or a network hiccup that is over by the time the file is opened again is still "away for now".
    _synced(db, tmp_path, 1)

    def load(path, max_side):
        raise PermissionError(13, "locked by another program", path)

    monkeypatch.setattr(scanner.imaging, "load", load)
    scanner.process_pending(db, lambda *a: None, lambda: None, _never, engine_factory=_Engine)
    assert tuple(db.one("SELECT faces_done, error FROM photos")) == (0, None)


def test_scan_message_says_when_photos_could_not_be_opened(db, tmp_path, monkeypatch):
    _synced(db, tmp_path, 1)

    def load(path, max_side):
        raise FileNotFoundError(2, "gone for now", path)

    monkeypatch.setattr(scanner.imaging, "load", load)
    msg = scanner.full_scan(db, _Engine, lambda *a: None, lambda: None, _never)
    assert "1 photo couldn't be opened and will be tried again" in msg


def test_corrupt_photo_is_still_recorded_once(db, tmp_path):
    folder = _synced(db, tmp_path, 2)
    (folder / "img000.jpg").write_bytes(b"not a picture at all")
    scanner.process_pending(db, lambda *a: None, lambda: None, _never, engine_factory=_Engine)
    row = db.one("SELECT faces_done, error FROM photos WHERE path LIKE '%img000.jpg'")
    assert row[0] == 1 and row[1]
    assert scanner.process_pending(db, lambda *a: None, lambda: None, _never, engine_factory=_Engine) == 0


# ---- B2: backfill leaves unreadable photos for later ---------------------------------------------------------
def test_backfill_skips_unreachable_photo(db, tmp_path):
    folder = _synced(db, tmp_path, 1)
    scanner.process_pending(db, lambda *a: None, lambda: None, _never, engine_factory=_Engine)
    db.x("UPDATE faces SET attrs_done=0, body_done=0")
    os.rename(folder / "img000.jpg", tmp_path / "away.jpg")
    scanner.backfill_attributes(db, lambda: _Engine(), lambda *a: None, lambda: None, _never)
    assert db.one("SELECT attrs_done, body_done FROM faces")[0] == 0


# ---- B5: person boxes go to NMSBoxes as x, y, width, height ---------------------------------------------------
def test_person_boxes_next_to_each_other_both_survive_nms():
    from rulz import body

    size = body.BodyAnalyzer.DET_SIZE
    an = object.__new__(body.BodyAnalyzer)
    an.score_threshold, an.pose_threshold = 0.5, 0.5
    an.anchors = np.array([[110 / size, 110 / size], [135 / size, 110 / size]], np.float32)
    deltas = np.zeros((1, 2, 12), np.float32)
    deltas[0, :, 2:4] = 20  # two 20 x 20 boxes, 5 px apart, not overlapping
    scores = np.array([[[3.0], [2.0]]], np.float32)

    class Det:
        def setInput(self, x):
            pass

        def getUnconnectedOutLayersNames(self):
            return []

        def forward(self, names):
            return [scores, deltas]

    an.detector = Det()
    rows = an._detect_people(np.zeros((size, size, 3), np.uint8))
    assert len(rows) == 2
    assert sorted(rows[:, 0].round().tolist()) == [100.0, 125.0]  # still x1, y1, x2, y2


# ---- B6: hedged YES/NO replies are errors --------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["Yes, maybe", "No, not sure", "Yes, I cannot tell", "No, perhaps", "yes - it might be",
                                  "No. Hard to say.", "Yes, but unclear", "NO, can't tell"])
def test_hedged_leading_yes_no_raises(text):
    with pytest.raises(client.AIError):
        client.parse_answer(text)


@pytest.mark.parametrize("text, answer", [("No, there isn't.", False), ("No — I can't see a sweater.", False),
                                          ("**Yes**, a red sweater.", True), ("Not visible", False),
                                          ("<think>maybe yes</think>\nNO", False), ("I think yes", True)])
def test_plain_answers_still_parse(text, answer):
    assert client.parse_answer(text) is answer


# ---- B3 / B4: jobs ----------------------------------------------------------------------------------------------------
def _run(qapp, ctl, job):
    out = []
    ctl.finished.connect(lambda j, msg, ok: out.append((msg, ok)))
    ctl.start(job)
    end = time.monotonic() + 30
    while ctl.running and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    return out[-1]


def test_job_uses_the_settings_and_connection_the_user_approved(qapp, data_dir, monkeypatch):
    from rulz.ai.jobs import AIController, Job

    s = ai_settings.load()
    s.update(mode="own", urls="http://127.0.0.1:9/v1", model="m")
    conn = ai_settings.resolve(s)
    ai_settings.save({**s, "mode": "off"})  # changed after the consent
    monkeypatch.setattr(ai_settings, "load", lambda: pytest.fail("settings loaded again"))
    ctl = AIController()
    seen = []
    monkeypatch.setattr(ctl, "_test", lambda endpoints, c, st: seen.append((c, st)) or "fine")
    msg, ok = _run(qapp, ctl, Job("test", settings=s, conn=conn))
    assert ok and msg == "fine" and seen == [(conn, s)]


def test_stop_during_encoding_sends_nothing(qapp, db, tmp_path, data_dir):
    from rulz.ai.jobs import AIController, Job

    stub = StubAI()
    try:
        db.x("INSERT OR IGNORE INTO folders(id, path) VALUES(1, ?)", (str(tmp_path),))
        db.x("INSERT INTO photos(folder_id, path, fp, taken_at, faces_done) VALUES(1,?,?,?,1)",
             (save_photo(tmp_path / "a.jpg", "red"), "fp0", 1))
        s = ai_settings.load()
        s.update(mode="own", urls=stub.url, model="vis-model")
        ai_settings.save(s)
        ctl = AIController()
        real = client.encode_photo

        def encode(path, side):
            out = real(path, side)
            ctl.stop()  # Stop pressed while the photo is being prepared
            return out

        client_encode = client.encode_photo
        client.encode_photo = encode
        try:
            msg, ok = _run(qapp, ctl, Job("tag"))
        finally:
            client.encode_photo = client_encode
        assert stub.requests == []
    finally:
        stub.close()


# ---- B8: taskkill can't hang the caller ----------------------------------------------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="taskkill is the Windows path")
def test_kill_falls_back_when_taskkill_times_out(monkeypatch):
    from rulz.ai import server

    calls = {}

    def run(cmd, **kw):
        calls["timeout"] = kw.get("timeout")
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout") or 0)

    killed = []
    popen = SimpleNamespace(pid=1, kill=lambda: killed.append(1), wait=lambda timeout=None: 0)
    srv = SimpleNamespace(job=None, popen=popen, alive=lambda: True)
    monkeypatch.setattr(server.subprocess, "run", run)
    server._kill([srv])
    assert calls["timeout"] and killed == [1]


# ---- B10: build.ps1 stops on a failed native command (read-only check of the script text) ------------------
def test_build_script_checks_exit_codes():
    lines = (Path(__file__).resolve().parent.parent / "build.ps1").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("python -m venv", ".\\.venv\\Scripts\\python.exe")):
            assert "LASTEXITCODE" in lines[i + 1], line
