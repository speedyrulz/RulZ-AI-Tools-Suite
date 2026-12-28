"""The run report decodes the pictures of a page several at once (runreport.Page.read, pictures.on_threads) and draws
what it drew before. Counted by the thread that opens a picture, never timed."""
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("matplotlib")

from rulztrainer import pictures  # noqa: E402
from rulztrainer import runreport as R  # noqa: E402
from test_runreport import _job  # noqa: E402


@pytest.fixture
def opened(monkeypatch):
    """[(file name, True when the main thread opened it)] of every picture opened, on a computer of four cores."""
    real, seen = Image.open, []

    def fn(fp, *a, **k):
        seen.append((Path(str(fp)).name, threading.current_thread() is threading.main_thread()))
        return real(fp, *a, **k)

    monkeypatch.setattr(Image, "open", fn)
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: 4)
    return seen


def test_the_pdf_and_the_summary_read_their_pictures_on_threads(tmp_path, opened):
    run = R.load(_job(tmp_path))
    opened.clear()
    R.pdf(run, tmp_path / "r.pdf")
    probes = [x for x in opened if x[0].startswith("step")]
    assert len(probes) >= 30 and not any(main for _, main in probes)
    photos = [x for x in opened if x[0].startswith("p") and x[0].endswith(".jpg") and x[0] != "probe_0.jpg"]
    assert len(photos) >= 5 and not any(main for _, main in photos)
    opened.clear()
    R.summary(run, tmp_path / "s.png")
    assert opened and not any(main for name, main in opened if name.startswith("step"))


def test_the_pages_are_the_same_as_with_one_picture_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    monkeypatch.setattr(R.time, "strftime", lambda *a: "2026-01-02 03:04")
    run = R.load(_job(tmp_path, racer="lora8"))
    (run.job_dir / "probes" / "lora8_step000020_face_1.png").write_bytes(b"not a picture")  # left out, as before
    (run.job_dir / "probes" / "lora8_step000030_body_0.png").unlink()  # gone after the run was read
    made = []
    for cores in (4, 1):
        monkeypatch.setattr(pictures.os, "cpu_count", lambda cores=cores: cores)
        made.append((R.pdf(run, tmp_path / "r.pdf").read_bytes(), R.summary(run, tmp_path / "s.png").read_bytes()))
    assert made[0] == made[1]


def test_a_picture_is_read_once_a_page_and_a_bad_one_is_none(tmp_path, opened):
    good, wide, bad = tmp_path / "ein bild ä.png", tmp_path / "wide.png", tmp_path / "bad.png"
    Image.new("RGBA", (900, 600), (0, 0, 0, 0)).save(good)
    Image.new("RGB", (40, 20), (200, 10, 10)).save(wide)
    bad.write_bytes(b"\x89PNG\r\n\x1a\n")
    page = R.Page(R._mpl(), 4, 4)
    page.read([good, wide, bad, tmp_path / "gone.png", None, good])
    assert sorted(n for n, _ in opened) == ["bad.png", "ein bild ä.png", "gone.png", "wide.png"]
    assert page.picture(0, 0, 2, 2, bad) is None and page.picture(0, 0, 2, 2, tmp_path / "gone.png") is None
    assert page.picture(0, 0, 2, 2, good) == pytest.approx((0, 1 / 3, 2, 4 / 3))
    assert page.picture(0, 0, 2, 2, str(wide)) == pytest.approx((0, 0.5, 2, 1))
    assert len(opened) == 4
    assert page._thumbs[(str(good), 420)].size == (420, 280)
    assert page._thumbs[(str(good), 420)].getpixel((5, 5)) == (255, 255, 255)  # (transparency on white, as ever)
    page.picture(0, 0, 2, 2, good, max_px=300)  # another size is another picture
    assert len(opened) == 5 and opened[-1][1]  # (one picture alone needs no threads)
    R._mpl().close(page.fig)


def test_on_threads_is_the_plain_loop(monkeypatch):
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: 4)
    assert pictures.on_threads(str, []) == []
    assert pictures.on_threads(lambda x: x * 2, iter(range(50))) == [x * 2 for x in range(50)]
    main = threading.main_thread()
    assert pictures.on_threads(lambda x: threading.current_thread() is main, [1]) == [True]
    assert pictures.on_threads(lambda x: threading.current_thread() is main, [1, 2]) == [False, False]
    with pytest.raises(ZeroDivisionError):
        pictures.on_threads(lambda x: 1 // x, [2, 1, 0])
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: None)
    assert pictures.on_threads(lambda x: threading.current_thread() is main, [1, 2]) == [True, True]


def test_a_closing_program_does_not_work_off_all_of_them():
    """The WebUI closed while its thread copies a run's pictures: Python waits for what a pool holds, so only the few
    that were given out are finished, and the thread that asked for them meets no error."""
    code = ("import os, sys, threading, time\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
            "from rulztrainer import pictures\n"
            "pictures.os.cpu_count = lambda: 4\n"
            "began = threading.Event()\n"
            "def one(i):\n"
            "    time.sleep(0.02)\n"
            "    os.write(1, b'.')\n"
            "    began.set()\n"
            "threading.Thread(target=pictures.on_threads, args=(one, range(4000)), daemon=True).start()\n"
            "assert began.wait(60)\n")
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert got.returncode == 0 and got.stderr == ""
    assert 1 <= got.stdout.count(".") < 2000
