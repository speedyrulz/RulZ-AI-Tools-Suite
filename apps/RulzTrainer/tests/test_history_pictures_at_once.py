"""A finished run that comes into the history with its probe pictures (a vast.ai download, an old job folder) has them
copied several at once (history.keep_probe_images); the entries and the copies are those of one after the other."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import history, pictures  # noqa: E402


def _picture(path: Path, seed: int, size=(96, 64), mode="RGB") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], len(mode)), dtype=np.uint8)
    Image.fromarray(a, mode).save(path)
    return str(path)


def _status(job: Path) -> dict:
    """Probes of a run with people; one picture is damaged, one is gone, one has transparency, one is no probe. The
    step 200 is logged twice (a resumed run), and its second face picture is a damaged one of another folder first."""
    p, other = job / "probes", job / "older"
    _picture(p / "step000100_face_0.png", 1, (900, 1200))
    _picture(p / "step000100_face_1.png", 2, mode="RGBA")
    (p / "step000100_body_0.png").write_bytes(b"\x89PNG\r\n\x1a\nnot a picture")
    _picture(p / "step000200_a_face_0.png", 3)
    _picture(p / "step000200_face_1.png", 4)
    other.mkdir()
    (other / "step000200_face_1.png").write_bytes(b"junk")
    return {"probes": [
        {"step": 100, "face": 10.0, "body": 20.0, "combined": 15.0, "images": [str(p / n) for n in (
            "step000100_face_0.png", "step000100_face_1.png", "step000100_body_0.png", "step000100_body_1.png", "x.png")]},
        {"step": 200, "face_norm": 50.0, "body_norm": 40.0, "combined": 45.0, "images": [
            str(p / "step000200_a_face_0.png"), str(other / "step000200_face_1.png")],
         "people": {"a": {"face": 77.0, "body": None, "combined": 77.0}}},
        {"step": 200, "face": 1.0, "images": [str(p / "step000200_face_1.png")]}, {"step": 300}, {"step": 400, "images": []}]}


EXPECTED = [("step000100_face_0.jpg", 10.0), ("step000100_face_1.jpg", 10.0), ("step000200_a_face_0.jpg", 77.0),
            ("step000200_face_1.jpg", 1.0)]


def test_the_copies_are_made_on_threads_and_only_once(tmp_path, monkeypatch):
    status, root = _status(tmp_path / "job"), tmp_path / "history ä"
    real, seen = Image.open, []

    def fn(fp, *a, **k):
        seen.append(threading.current_thread() is threading.main_thread())
        return real(fp, *a, **k)

    monkeypatch.setattr(Image, "open", fn)
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: 4)
    kept = history.keep_probe_images("run", status, root)
    assert [(Path(e["file"]).name, e["face"]) for e in kept] == EXPECTED
    assert seen.count(True) == 1 and seen.count(False) == 5  # (alone: the second picture of a name whose first is damaged)
    seen.clear()
    assert [Path(e["file"]).name for e in history.keep_probe_images("run", status, root)][:3] == [n for n, _ in EXPECTED[:3]]
    assert len(seen) == 1  # what is copied already is not read again; the damaged picture is tried again


@pytest.mark.parametrize("cores", [1, 4])
def test_the_copies_and_entries_are_those_of_a_plain_loop(tmp_path, monkeypatch, cores):
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: cores)
    status, root = _status(tmp_path / "job"), tmp_path / "history"
    kept = history.keep_probe_images("run", status, root)
    assert [(e["step"], e["kind"], e["seed"], e.get("person")) for e in kept] == [
        (100, "face", 0, None), (100, "face", 1, None), (200, "face", 0, "a"), (200, "face", 1, None)]
    for name, src in (("step000100_face_0", "step000100_face_0"), ("step000100_face_1", "step000100_face_1"),
                      ("step000200_face_1", "step000200_face_1")):
        want = tmp_path / "want.jpg"
        with Image.open(tmp_path / "job" / "probes" / f"{src}.png") as im:
            im = pictures.to_rgb(im)
            im.thumbnail((history.PROBE_THUMB_PX, history.PROBE_THUMB_PX))
            im.save(want, quality=90)
        assert (root / "run" / f"{name}.jpg").read_bytes() == want.read_bytes()
    assert history.keep_probe_images("none", {}, root) == [] and not (root / "none").exists()


@pytest.mark.parametrize("cores", [1, 4])
def test_a_picture_that_moved_is_listed_with_the_copy_made_under_its_name(tmp_path, monkeypatch, cores):
    """A step logged twice (a run carried on), whose second picture is no longer where the record says: the copy made of
    the first one is its picture too, on the first save as on every later one."""
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: cores)
    name = "step000100_face_0.png"
    good, bad = _picture(tmp_path / "a" / name, 1), tmp_path / "b" / name
    bad.parent.mkdir()
    bad.write_bytes(b"junk")
    gone = str(tmp_path / "gone" / name)

    def faces(root, *images):
        status = {"probes": [{"step": 100, "face": float(i), "images": [img]} for i, img in enumerate(images)]}
        return [[e["face"] for e in history.keep_probe_images("run", status, tmp_path / root)] for _ in range(2)]

    assert faces("h1", good, gone) == [[0.0, 1.0]] * 2
    assert faces("h2", gone, good, gone) == [[1.0, 2.0], [0.0, 1.0, 2.0]]
    assert faces("h3", str(bad), gone) == [[], []]
    assert faces("h4", str(bad), gone, good, gone) == [[2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
