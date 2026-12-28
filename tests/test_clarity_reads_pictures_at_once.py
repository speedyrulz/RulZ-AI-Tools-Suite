"""A finished run's clarity and a LoRA test's are measured several pictures at once (pictures.on_threads), with the
numbers, the counts and the one warning of one after the other. Counted by thread, never timed."""
import json
import logging
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import clarity as C  # noqa: E402
from rulztrainer import pictures  # noqa: E402
from rulztrainer import testmeasures as M  # noqa: E402
from test_clarity import save, texture  # noqa: E402


@pytest.fixture
def measured(monkeypatch):
    """[(file name, True when the main thread measured it)], on a computer of four cores."""
    real, seen = C.measure, []

    def fn(path):
        seen.append((Path(path).name, threading.current_thread() is threading.main_thread()))
        return real(path)

    monkeypatch.setattr(C, "measure", fn)
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: 4)
    return seen


def _run(tmp_path: Path) -> Path:
    """Two probes of a race with people, whose paths are another machine's; one picture gone, one damaged."""
    run = tmp_path / "ein lauf ä"
    p = run / "probes"
    names = ["step000000_face_0.png", "step000000_body_0.png", "step000100_a_face_0.png", "step000100_b_face_0.png",
             "step000100_b_body_0.png", "step000100_b_body_1.png"]
    for i, n in enumerate(names[:5]):
        save(texture(96, i + 1), p / n)
    (p / names[4]).write_bytes(b"not a picture")
    a, b = f"C:\\runs\\probes\\{names[2]}", [f"/w/output/x/probes/{n}" for n in names[3:]]
    rows = [{"step": 0, "images": [*names[:2], "step000000_check-1.png", None, "notes.txt"]},
            {"step": 100, "images": [a, *b], "people": {"a": {"images": [a]}, "b": {"images": b}, "c": None}},
            {"step": "x", "images": ["step000200_face_0.png"]}, {"step": True, "images": ["step000300_face_0.png"]},
            {"step": 400}, {"step": 500, "images": [], "people": []}]
    (run / "likeness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return run


def test_a_runs_pictures_are_measured_once_each_and_on_threads(tmp_path, measured):
    got = C.measure_run(_run(tmp_path))
    assert got == {"steps_measured": 2, "pictures_measured": 4, "pictures_missing": 2}
    assert sorted(n for n, _ in measured) == ["step000000_body_0.png", "step000000_face_0.png", "step000100_a_face_0.png",
                                              "step000100_b_body_0.png", "step000100_b_face_0.png"]
    assert not any(main for _, main in measured)


def test_the_sidecar_is_the_one_a_single_core_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(C.time, "strftime", lambda *a: "2026-01-02T03:04:05")
    run, files = _run(tmp_path), []
    for cores in (4, 1):
        monkeypatch.setattr(pictures.os, "cpu_count", lambda cores=cores: cores)
        (run / "clarity.jsonl").unlink(missing_ok=True)
        C.measure_run(run)
        files.append((run / "clarity.jsonl").read_bytes())
    assert files[0] == files[1] and len(files[0].splitlines()) == 2
    row = json.loads(files[0].splitlines()[1])
    assert row["people"]["a"]["face_clarity"] and row["people"]["b"]["body_clarity"] is None


def test_the_warning_shows_once_however_many_pictures_fail_together(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(C, "_warned", False)
    bad = [tmp_path / f"{i}.png" for i in range(8)]
    for p in bad:
        p.write_bytes(b"junk")
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert pictures.on_threads(C.measure, bad) == [None] * 8
    assert len([r for r in caplog.records if "could not measure" in r.message]) == 1


def test_a_lora_tests_pictures_are_measured_on_threads(tmp_path, measured):
    cells = [{"contestant": "c1", "strength": 1.0, "prompt": 0, "seed": k, "image": f"images/{k}.png"} for k in range(5)]
    for k in range(4):  # (the fifth is missing)
        save(texture(64, k + 1), tmp_path / cells[k]["image"])
    cols = [{"contestant": "c1", "strength": 1.0}]
    assert M.add_clarity(tmp_path, cells, cols, full=5)["ok"]
    assert [n for n, _ in sorted(measured)] == [f"{k}.png" for k in range(5)] and not any(m for _, m in measured)
    assert [c["clarity"] for c in cells] == [(C.measure(tmp_path / c["image"]) or {}).get("index") for c in cells]
    assert cells[4]["clarity"] is None and len({c["clarity"] for c in cells}) == 5
    M.add_clarity(tmp_path, [], [], full=0)  # (a test without pictures)
