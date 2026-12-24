"""The hand-over actions (task 3.3): flipped copies, the clipboard, save copy, the menu and the grid
drag out. Everything runs offscreen in tmp_path; no test touches the real data folder."""

from __future__ import annotations

import os
import threading

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QGuiApplication, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QWidget

from posematch.imageio import load_image
from posematch.library.rank import RankedEntry, RankResult
from posematch.ui import handover, results
from posematch.ui.settings import Settings
from qtutil import pump, settle

DEAD = 4_000_000_000  # no process has a pid this large


# -- helpers ----------------------------------------------------------------------------------
def make_entry(path, mirrored=False) -> RankedEntry:
    return RankedEntry(str(path), "k", 50.0, 50.0, 50.0, 0.0, mirrored, 10, False, None, None, 1, None)


def two_colour(width=40, height=20) -> Image.Image:
    """Left half red, right half blue."""
    arr = np.zeros((height, width, 3), np.uint8)
    arr[:, : width // 2] = (255, 0, 0)
    arr[:, width // 2 :] = (0, 0, 255)
    return Image.fromarray(arr)


def is_red(px) -> bool:
    return px[0] > 200 and px[2] < 60


def is_blue(px) -> bool:
    return px[2] > 200 and px[0] < 60


@pytest.fixture
def world(tmp_path):
    refs, data, dest = tmp_path / "refs", tmp_path / "data", tmp_path / "dest"
    for folder in (refs, data, dest):
        folder.mkdir()
    return refs, data, dest


def snapshot(folder) -> dict:
    out = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            p = os.path.join(root, name)
            st = os.stat(p)
            out[p] = (st.st_size, st.st_mtime_ns)
    return out


def run_done(qapp, start) -> tuple[bool, str]:
    box = []
    start(lambda ok, msg: box.append((ok, msg)))
    pump(qapp, lambda: bool(box), what="done")
    return box[0]


def flip_one(qapp, copies, path):
    got = []
    copies.ready.connect(lambda p, f: got.append(("ready", p, f)))
    copies.failed.connect(lambda p, m: got.append(("failed", p, m)))
    copies.request(str(path))
    pump(qapp, lambda: bool(got), what="the flipped copy")
    return got[-1]


# -- clean_handover ---------------------------------------------------------------------------
def _folder(tmp_path):
    folder = handover.handover_dir(tmp_path)
    folder.mkdir(parents=True)
    return folder


def test_unrelated_files_and_folders_survive_start_and_close(tmp_path):
    folder = _folder(tmp_path)
    (folder / "photo.jpg").write_bytes(b"mine")
    (folder / "flipped-notapid.png").write_bytes(b"x")
    (folder / "flipped-1-2.png.bak").write_bytes(b"x")
    (folder / "flipped-1-2.gif").write_bytes(b"x")
    (folder / "sub").mkdir()
    (folder / "sub" / f"flipped-{DEAD}-5.png").write_bytes(b"x")
    (folder / f"flipped-{DEAD}-9.png").mkdir()  # a folder with a matching name
    handover.clean_handover(tmp_path)
    handover.clean_handover(tmp_path, own_only=True)
    assert (folder / "photo.jpg").read_bytes() == b"mine"
    assert (folder / "flipped-notapid.png").exists() and (folder / "flipped-1-2.png.bak").exists()
    assert (folder / "flipped-1-2.gif").exists()
    assert (folder / "sub" / f"flipped-{DEAD}-5.png").exists()
    assert (folder / f"flipped-{DEAD}-9.png").is_dir()
    assert folder.exists()


def test_start_keeps_live_pids_and_removes_dead_ones(tmp_path):
    folder = _folder(tmp_path)
    live = folder / f"flipped-{os.getpid()}-1.jpg"
    dead_png = folder / f"flipped-{DEAD}-2.png"
    dead_jpg = folder / f"flipped-{DEAD}-3.jpg"
    for f in (live, dead_png, dead_jpg):
        f.write_bytes(b"x")
    assert handover.clean_handover(tmp_path) == 2
    assert live.exists() and not dead_png.exists() and not dead_jpg.exists()


def test_start_keeps_the_files_of_another_running_process(tmp_path):
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        folder = _folder(tmp_path)
        theirs = folder / f"flipped-{child.pid}-1.png"
        theirs.write_bytes(b"x")
        assert handover.clean_handover(tmp_path) == 0 and theirs.exists()
    finally:
        child.kill()
        child.wait()


def test_close_removes_only_this_process_and_the_empty_folder(tmp_path):
    folder = _folder(tmp_path)
    mine = folder / f"flipped-{os.getpid()}-1.png"
    other = folder / f"flipped-{DEAD}-2.png"
    mine.write_bytes(b"x")
    other.write_bytes(b"x")
    handover.clean_handover(tmp_path, own_only=True)
    assert not mine.exists() and other.exists() and folder.exists()
    other.unlink()
    mine.write_bytes(b"x")
    handover.clean_handover(tmp_path, own_only=True)
    assert not folder.exists()


def test_a_link_as_handover_folder_is_left_alone(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    victim = target / f"flipped-{DEAD}-3.png"
    victim.write_bytes(b"x")
    link = handover.handover_dir(tmp_path / "data")
    link.parent.mkdir()
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import subprocess

            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
        except Exception:
            pytest.skip("cannot create a symlink or junction here")
    assert handover.clean_handover(tmp_path / "data") == 0
    assert handover.clean_handover(tmp_path / "data", own_only=True) == 0
    assert victim.exists()


# -- FlippedCopies ----------------------------------------------------------------------------
def test_a_jpeg_gives_a_mirrored_jpeg_and_the_original_is_untouched(qapp, world):
    refs, data, _ = world
    src = refs / "a.jpg"
    two_colour().save(src, quality=95, subsampling=0)
    before = (src.read_bytes(), src.stat().st_mtime_ns)
    copies = handover.FlippedCopies(data)
    try:
        kind, orig, flipped = flip_one(qapp, copies, src)
        assert kind == "ready" and orig == str(src)
        out = handover.handover_dir(data) / os.path.basename(flipped)
        assert out.parent == handover.handover_dir(data) and out.suffix == ".jpg"
        assert out.name.startswith(f"flipped-{os.getpid()}-")
        with Image.open(out) as im:
            assert im.format == "JPEG"
            rgb = im.convert("RGB")
            assert is_blue(rgb.getpixel((2, 10))) and is_red(rgb.getpixel((37, 10)))
        assert copies.get(str(src)) == out
    finally:
        copies.shutdown()
    assert (src.read_bytes(), src.stat().st_mtime_ns) == before


def test_a_png_gives_a_mirrored_png(qapp, world):
    refs, data, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    copies = handover.FlippedCopies(data)
    try:
        kind, _orig, flipped = flip_one(qapp, copies, src)
        assert kind == "ready" and flipped.endswith(".png")
        with Image.open(flipped) as im:
            assert im.format == "PNG"
            rgb = im.convert("RGB")
            assert rgb.getpixel((0, 0)) == (0, 0, 255) and rgb.getpixel((39, 0)) == (255, 0, 0)
    finally:
        copies.shutdown()


def test_an_exif_rotated_jpeg_is_flipped_after_its_rotation(qapp, world):
    refs, data, _ = world
    src = refs / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # shown rotated 90 degrees clockwise: upright it is 20 wide and 40 high
    two_colour(40, 20).save(src, quality=95, subsampling=0, exif=exif)
    upright = load_image(src)
    assert upright.shape[:2] == (40, 20)
    copies = handover.FlippedCopies(data)
    try:
        kind, _orig, flipped = flip_one(qapp, copies, src)
        assert kind == "ready"
        got = np.asarray(Image.open(flipped).convert("RGB")).astype(int)
        assert got.shape == upright.shape
        assert np.abs(got - upright[:, ::-1].astype(int)).max() < 40
    finally:
        copies.shutdown()


def _make_refs(refs, count):
    paths = []
    for i in range(count):
        p = refs / f"r{i}.png"
        two_colour().save(p)
        paths.append(p)
    return paths


def test_only_the_newest_flipped_copies_are_kept(qapp, world):
    refs, data, _ = world
    paths = _make_refs(refs, 5)
    copies = handover.FlippedCopies(data, keep=3)
    try:
        files = [flip_one(qapp, copies, p)[2] for p in paths]
        assert sorted(os.listdir(handover.handover_dir(data))) == sorted(os.path.basename(f) for f in files[2:])
        assert copies.get(str(paths[0])) is None and copies.get(str(paths[1])) is None
        assert all(copies.get(str(p)) is not None for p in paths[2:])
        # an evicted one is built again (and the oldest of the rest goes)
        kind, _o, again = flip_one(qapp, copies, paths[0])
        assert kind == "ready" and os.path.isfile(again)
        assert copies.get(str(paths[0])) is not None and copies.get(str(paths[2])) is None
        assert len(os.listdir(handover.handover_dir(data))) == 3
    finally:
        copies.shutdown()


def test_a_rebuilt_path_counts_once_and_as_newest(qapp, world):
    refs, data, _ = world
    paths = _make_refs(refs, 3)
    copies = handover.FlippedCopies(data, keep=3)
    try:
        for p in paths:
            flip_one(qapp, copies, p)
        stamp = handover.FlippedCopies._stamp(str(paths[0]))
        two_colour(30, 20).save(paths[0])  # the oldest changes: it is rebuilt, now the newest
        os.utime(paths[0], ns=(stamp[1] + 5_000_000_000, stamp[1] + 5_000_000_000))
        flip_one(qapp, copies, paths[0])
        assert len(os.listdir(handover.handover_dir(data))) == 3
        assert all(copies.get(str(p)) is not None for p in paths)
        two_colour().save(refs / "extra.png")
        flip_one(qapp, copies, refs / "extra.png")
        assert copies.get(str(paths[1])) is None  # the oldest now is paths[1], not the rebuilt path
        assert copies.get(str(paths[0])) is not None
        assert len(os.listdir(handover.handover_dir(data))) == 3
    finally:
        copies.shutdown()


def test_the_default_limit_is_ten():
    assert handover.MAX_FLIPPED_COPIES == 10


def test_the_second_request_is_served_from_the_cache(qapp, world, monkeypatch):
    refs, data, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    calls = []
    real = handover._encode_flipped
    monkeypatch.setattr(handover, "_encode_flipped", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    copies = handover.FlippedCopies(data)
    try:
        first = flip_one(qapp, copies, src)
        second = flip_one(qapp, copies, src)
        assert first[2] == second[2] and len(calls) == 1
        # a changed original is built again
        two_colour(40, 22).save(src)
        third = flip_one(qapp, copies, src)
        assert len(calls) == 2 and third[2] != first[2]
        assert not os.path.exists(first[2])  # the stale copy was removed (it is ours)
    finally:
        copies.shutdown()


def test_get_never_blocks_and_shutdown_ends_the_thread(qapp, world, monkeypatch):
    refs, data, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    started, release = threading.Event(), threading.Event()
    real = handover._encode_flipped

    def slow(*a, **k):
        started.set()
        release.wait(10)
        return real(*a, **k)

    monkeypatch.setattr(handover, "_encode_flipped", slow)
    copies = handover.FlippedCopies(data)
    got = []
    copies.ready.connect(lambda p, f: got.append(f))
    copies.request(str(src))
    assert started.wait(10)
    assert copies.get(str(src)) is None  # returns at once while the encoder is still working
    release.set()
    pump(qapp, lambda: bool(got), what="the copy")
    assert copies.get(str(src)) is not None
    thread = copies._thread
    assert thread is not None and thread.is_alive()
    copies.shutdown()
    assert not thread.is_alive()
    copies.request(str(src))  # after shutdown nothing is started again
    assert copies._thread is thread


def test_a_missing_file_fails_with_a_plain_message(qapp, world):
    refs, data, _ = world
    copies = handover.FlippedCopies(data)
    try:
        kind, _orig, message = flip_one(qapp, copies, refs / "gone.jpg")
        assert kind == "failed" and message == "The file is no longer there"
    finally:
        copies.shutdown()


# -- save_copy --------------------------------------------------------------------------------
def test_save_copy_numbers_a_clash_and_never_changes_an_existing_file(qapp, world):
    refs, _, dest = world
    src = refs / "pose_12.png"
    two_colour().save(src)
    payload = src.read_bytes()
    (dest / "pose_12.png").write_bytes(b"someone else's")
    existing = snapshot(dest)

    ok, saved = run_done(qapp, lambda d: handover.save_copy(str(src), str(dest), flipped=False, done=d))
    assert ok and os.path.basename(saved) == "pose_12-2.png"
    ok, saved3 = run_done(qapp, lambda d: handover.save_copy(str(src), str(dest), flipped=False, done=d))
    assert ok and os.path.basename(saved3) == "pose_12-3.png"
    assert (dest / "pose_12-2.png").read_bytes() == payload and (dest / "pose_12-3.png").read_bytes() == payload
    assert (dest / "pose_12.png").read_bytes() == b"someone else's"
    for p, stamp in existing.items():
        assert snapshot(dest)[p] == stamp


def test_save_copy_never_replaces_a_file_created_in_a_race(qapp, world, monkeypatch):
    refs, _, dest = world
    src = refs / "a.png"
    two_colour().save(src)
    real_open = open
    state = {"first": True}

    def racing_open(file, mode="r", *a, **k):
        # between the choice of a name and its creation, someone creates that very file
        if state["first"] and str(file).endswith("a.png") and "x" in mode:
            state["first"] = False
            real_open(file, "wb").write(b"raced")
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr("builtins.open", racing_open)
    ok, saved = run_done(qapp, lambda d: handover.save_copy(str(src), str(dest), flipped=False, done=d))
    monkeypatch.undo()
    assert ok and os.path.basename(saved) == "a-2.png"
    assert (dest / "a.png").read_bytes() == b"raced"


def test_save_copy_of_a_missing_source_or_folder_reports_without_raising(qapp, world):
    refs, _, dest = world
    ok, msg = run_done(qapp, lambda d: handover.save_copy(str(refs / "gone.png"), str(dest), flipped=False, done=d))
    assert not ok and msg == "The file is no longer there"
    src = refs / "a.png"
    two_colour().save(src)
    ok, msg = run_done(qapp, lambda d: handover.save_copy(str(src), str(dest / "nope"), flipped=False, done=d))
    assert not ok and "folder" in msg
    assert list(dest.iterdir()) == []


def test_save_flipped_copy_is_a_mirrored_jpeg_for_a_jpeg_and_a_png_otherwise(qapp, world):
    refs, _, dest = world
    jpg, png = refs / "a.jpg", refs / "b.png"
    two_colour().save(jpg, quality=95, subsampling=0)
    two_colour().save(png)
    ok, saved_j = run_done(qapp, lambda d: handover.save_copy(str(jpg), str(dest), flipped=True, done=d))
    assert ok and os.path.basename(saved_j) == "a-flipped.jpg"
    ok, saved_p = run_done(qapp, lambda d: handover.save_copy(str(png), str(dest), flipped=True, done=d))
    assert ok and os.path.basename(saved_p) == "b-flipped.png"
    with Image.open(saved_j) as im:
        assert im.format == "JPEG" and is_blue(im.convert("RGB").getpixel((2, 10)))
    with Image.open(saved_p) as im:
        assert im.format == "PNG" and im.convert("RGB").getpixel((0, 0)) == (0, 0, 255)
    ok, again = run_done(qapp, lambda d: handover.save_copy(str(png), str(dest), flipped=True, done=d))
    assert os.path.basename(again) == "b-flipped-2.png"


def test_save_flipped_copy_can_reuse_a_ready_flipped_file(qapp, world):
    refs, data, dest = world
    src = refs / "a.png"
    two_colour().save(src)
    copies = handover.FlippedCopies(data)
    try:
        _k, _o, flipped = flip_one(qapp, copies, src)
        ok, saved = run_done(qapp, lambda d: handover.save_copy(
            str(src), str(dest), flipped=True, done=d, flipped_file=copies.get(str(src)),
            source_stamp=handover.FlippedCopies._stamp(str(src))))
        assert ok and open(saved, "rb").read() == open(flipped, "rb").read()
    finally:
        copies.shutdown()


def test_a_ready_copy_that_is_gone_falls_back_to_flipping_the_original(qapp, world, monkeypatch):
    refs, data, dest = world
    src = refs / "a.png"
    two_colour().save(src)
    copies = handover.FlippedCopies(data)
    try:
        _k, _o, flipped = flip_one(qapp, copies, src)
        stamp = handover.FlippedCopies._stamp(str(src))
        expected = open(flipped, "rb").read()
        real_open, opened = open, []

        def vanishing_open(file, *args, **kwargs):
            # The ready copy is still there when it is chosen, and is deleted (evicted by the limit)
            # in the instant before it is opened.
            if os.fspath(file) == os.fspath(flipped):
                opened.append(file)
                os.unlink(flipped)
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(handover, "open", vanishing_open, raising=False)
        ok, saved = run_done(qapp, lambda d: handover.save_copy(
            str(src), str(dest), flipped=True, done=d, flipped_file=handover.Path(flipped),
            source_stamp=stamp))
        assert opened, "the ready copy was not chosen, so the race was not exercised"
        assert ok, saved
        assert open(saved, "rb").read() == expected  # the flip of the original, whole
    finally:
        copies.shutdown()


def test_a_changed_source_is_flipped_again_instead_of_saving_the_old_flip(qapp, world):
    refs, data, dest = world
    src = refs / "a.png"
    two_colour().save(src)
    copies = handover.FlippedCopies(data)
    try:
        _k, _o, flipped = flip_one(qapp, copies, src)
        stamp = handover.FlippedCopies._stamp(str(src))
        ready = copies.get(str(src))
        # the reference changes after the click, before the save runs: all green now
        Image.fromarray(np.full((20, 40, 3), (0, 255, 0), np.uint8)).save(src)
        os.utime(src, ns=(stamp[1] + 5_000_000_000, stamp[1] + 5_000_000_000))
        ok, saved = run_done(qapp, lambda d: handover.save_copy(
            str(src), str(dest), flipped=True, done=d, flipped_file=ready, source_stamp=stamp))
        assert ok
        with Image.open(saved) as im:
            px = im.convert("RGB").getpixel((2, 10))
        assert px[1] > 200 and px[0] < 60 and px[2] < 60  # the flip of the new source, not the old one
        assert open(flipped, "rb").read() != open(saved, "rb").read()
    finally:
        copies.shutdown()


def _make_all_green(src):
    st = os.stat(src)
    Image.fromarray(np.full((20, 40, 3), (0, 255, 0), np.uint8)).save(src)
    os.utime(src, ns=(st.st_mtime_ns + 5_000_000_000, st.st_mtime_ns + 5_000_000_000))


def _saved_pixel(path):
    with Image.open(path) as im:
        return im.convert("RGB").getpixel((2, 10))


def test_get_ready_gives_the_file_with_the_stamp_it_was_built_from(qapp, world):
    refs, data, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    copies = handover.FlippedCopies(data)
    try:
        _k, _o, flipped = flip_one(qapp, copies, src)
        stamp = handover.FlippedCopies._stamp(str(src))
        assert copies.get_ready(str(src)) == (handover.Path(flipped), stamp)
        _make_all_green(src)
        assert copies.get_ready(str(src)) is None and copies.get(str(src)) is None
    finally:
        copies.shutdown()


def test_the_save_action_flips_again_when_the_source_changes_around_the_lookup(qapp, world, monkeypatch):
    for when in ("before", "between"):
        refs, data, dest = world
        rig_world = (refs, data, dest)
        rig = Rig(qapp, rig_world, mirrored=True)
        try:
            flip_one(qapp, rig.copies, rig.src)
            if when == "before":
                _make_all_green(rig.src)
            else:
                real = rig.copies.get_ready

                def changing(path, real=real):
                    hit = real(path)
                    _make_all_green(rig.src)  # lands right after the lookup, before the worker runs
                    return hit

                monkeypatch.setattr(rig.copies, "get_ready", changing)
            rig.action("Save flipped copy to dest").trigger()
            pump(qapp, lambda: bool(rig.notes), what="the note")
            assert rig.notes[-1][0] == "muted"
            saved = sorted(dest.glob("pose_12-flipped*.png"))[-1]
            px = _saved_pixel(saved)
            assert px[1] > 200 and px[0] < 60 and px[2] < 60, when  # the flip of the new source
        finally:
            rig.close()
            monkeypatch.undo()
            for f in dest.iterdir():
                f.unlink()
            rig.src.unlink()


def test_a_name_that_already_exists_is_never_deleted_by_a_flip(qapp, world, monkeypatch):
    from types import SimpleNamespace

    refs, data, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    folder = handover.handover_dir(data)
    folder.mkdir(parents=True)
    taken = folder / f"flipped-{os.getpid()}-1000.png"
    taken.write_bytes(b"already here")
    numbers = iter(range(1000, 1100))
    monkeypatch.setattr(handover, "time", SimpleNamespace(
        time_ns=lambda: next(numbers), monotonic=handover.time.monotonic))
    copies = handover.FlippedCopies(data)
    try:
        kind, _orig, flipped = flip_one(qapp, copies, src)
        assert kind == "ready" and flipped != str(taken) and os.path.isfile(flipped)
        assert taken.read_bytes() == b"already here"
        with Image.open(flipped) as im:
            assert im.format == "PNG"
    finally:
        copies.shutdown()


def test_wait_for_jobs_waits_for_a_save_in_progress(qapp, world, monkeypatch):
    refs, _, dest = world
    src = refs / "a.png"
    two_colour().save(src)
    started, release = threading.Event(), threading.Event()
    real = handover._encode_flipped

    def slow(*a, **k):
        started.set()
        release.wait(10)
        return real(*a, **k)

    monkeypatch.setattr(handover, "_encode_flipped", slow)
    box = []
    handover.save_copy(str(src), str(dest), flipped=True, done=lambda ok, msg: box.append((ok, msg)))
    assert started.wait(10)
    assert handover.wait_for_jobs(0.1) is False  # still writing
    release.set()
    assert handover.wait_for_jobs(5) is True
    saved = dest / "a-flipped.png"
    with Image.open(saved) as im:
        im.load()
        assert im.convert("RGB").getpixel((0, 0)) == (0, 0, 255)
    pump(qapp, lambda: bool(box), what="done")
    assert box[0][0]


# -- the clipboard, the drag data, Explorer ---------------------------------------------------
def test_copy_path_puts_the_full_path_on_the_clipboard(qapp, tmp_path):
    handover.copy_path(str(tmp_path / "a b.png"))
    assert QGuiApplication.clipboard().text() == str(tmp_path / "a b.png")


def test_copy_image_original_has_image_data_and_the_file_url(qapp, world):
    refs, _, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    ok, _msg = run_done(qapp, lambda d: handover.copy_image(str(src), flipped=False, done=d))
    assert ok
    mime = QGuiApplication.clipboard().mimeData()
    assert mime.hasImage() and mime.hasUrls()
    assert mime.urls()[0].toLocalFile() == str(src).replace("\\", "/") or os.path.samefile(mime.urls()[0].toLocalFile(), src)
    image = QGuiApplication.clipboard().image()
    assert image.pixelColor(0, 0).red() == 255 and image.pixelColor(39, 0).blue() == 255


def test_copy_image_flipped_is_mirrored_image_data_only(qapp, world):
    refs, data, _ = world
    src = refs / "a.png"
    two_colour().save(src)
    ok, _msg = run_done(qapp, lambda d: handover.copy_image(str(src), flipped=True, done=d))
    assert ok
    mime = QGuiApplication.clipboard().mimeData()
    assert mime.hasImage() and not mime.hasUrls()
    image = QGuiApplication.clipboard().image()
    assert image.pixelColor(0, 0).blue() == 255 and image.pixelColor(39, 0).red() == 255
    assert not handover.handover_dir(data).exists()  # no file was needed


def _slow_decode(monkeypatch, slow_name, release):
    """load_image that waits on ``release`` for the file called ``slow_name`` only."""
    real = handover.load_image

    def load(path):
        if os.path.basename(str(path)) == slow_name:
            release.wait(10)
        return real(path)

    monkeypatch.setattr(handover, "load_image", load)


def test_a_slow_image_copy_does_not_replace_a_later_path_copy(qapp, world, monkeypatch):
    refs, _, _ = world
    a = refs / "a.png"
    two_colour().save(a)
    release = threading.Event()
    _slow_decode(monkeypatch, "a.png", release)
    box = []
    handover.copy_image(str(a), flipped=False, done=lambda ok, msg: box.append((ok, msg)))
    handover.copy_path("the later path")
    release.set()
    assert handover.wait_for_jobs(10)
    settle(qapp, 0.2)
    assert QGuiApplication.clipboard().text() == "the later path"
    assert box == []  # the older copy did not report


def test_the_later_image_copy_wins_over_a_slower_earlier_one(qapp, world, monkeypatch):
    refs, _, _ = world
    a, b = refs / "a.png", refs / "b.png"
    two_colour().save(a)  # left red
    Image.fromarray(np.full((20, 40, 3), (0, 255, 0), np.uint8)).save(b)  # all green
    release = threading.Event()
    _slow_decode(monkeypatch, "a.png", release)
    box_a, box_b = [], []
    handover.copy_image(str(a), flipped=False, done=lambda ok, msg: box_a.append(ok))
    handover.copy_image(str(b), flipped=False, done=lambda ok, msg: box_b.append(ok))
    pump(qapp, lambda: bool(box_b), what="the second copy")
    release.set()
    assert handover.wait_for_jobs(10)
    settle(qapp, 0.2)
    image = QGuiApplication.clipboard().image()
    assert image.pixelColor(0, 0).green() == 255 and image.pixelColor(0, 0).red() == 0
    assert box_a == [] and box_b == [True]


def test_copy_image_of_a_missing_file_reports_it(qapp, world):
    refs, _, _ = world
    ok, msg = run_done(qapp, lambda d: handover.copy_image(str(refs / "gone.png"), flipped=False, done=d))
    assert not ok and msg == "The file is no longer there"


def test_mime_for_is_the_file_url_or_the_flipped_file(tmp_path):
    original, flipped = tmp_path / "a.png", tmp_path / "f.png"
    mime = handover.mime_for(str(original))
    assert isinstance(mime, QMimeData) and len(mime.urls()) == 1
    assert mime.urls()[0].isLocalFile() and mime.urls()[0].toLocalFile().endswith("a.png")
    mime = handover.mime_for(str(original), flipped)
    assert mime.urls()[0].toLocalFile().endswith("f.png") and len(mime.urls()) == 1


EXPLORER = r"D:\Win\explorer.exe"  # the full path: never the one of the current folder


def test_open_folder_runs_explorer_with_the_file_selected_and_no_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", r"D:\Win")
    src = tmp_path / "a b.png"
    src.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(handover.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    assert handover.open_folder(str(src))
    # one command line, no shell=True, the path in quotes
    assert calls == [((f'explorer /select,"{os.path.normpath(str(src))}"',), {"executable": EXPLORER})]


def test_open_folder_quotes_a_path_with_a_comma(tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", r"D:\Win")
    src = tmp_path / "pose,1.png"  # no space: unquoted, Explorer would split it at the comma
    src.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(handover.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    assert handover.open_folder(str(src))
    assert calls == [((f'explorer /select,"{os.path.normpath(str(src))}"',), {"executable": EXPLORER})]


def test_open_folder_of_a_missing_file_opens_its_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", r"D:\Win")
    calls = []
    monkeypatch.setattr(handover.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    assert handover.open_folder(str(tmp_path / "gone.png"))
    assert calls == [((f'explorer "{os.path.normpath(str(tmp_path))}"',), {"executable": EXPLORER})]
    calls.clear()
    assert handover.open_folder(str(tmp_path / "gone-folder" / "gone.png"))  # nearest folder that exists
    assert calls[0][0][0] == f'explorer "{os.path.normpath(str(tmp_path))}"'


# -- add_actions ------------------------------------------------------------------------------
class Rig:
    def __init__(self, qapp, world, mirrored, flipped_shown=False, save_to="dest"):
        self.refs, self.data, self.dest = world
        self.src = self.refs / "pose_12.png"
        two_colour().save(self.src)
        self.settings = Settings(save_to_dir=str(self.dest) if save_to else None)
        self.saved_calls = 0
        self.notes: list[tuple[str, str]] = []
        self.copies = handover.FlippedCopies(self.data)
        self.parent = QWidget()
        self.menu = QMenu(self.parent)
        handover.add_actions(
            self.menu, make_entry(self.src, mirrored), flipped_shown=flipped_shown, settings=self.settings,
            save_settings=self._saved, copies=self.copies, parent=self.parent,
            notify=lambda tone, text: self.notes.append((tone, text)),
        )

    def _saved(self):
        self.saved_calls += 1

    def texts(self):
        return [a.text() for a in self.menu.actions() if not a.isSeparator()]

    def action(self, text):
        return next(a for a in self.menu.actions() if a.text() == text)

    def close(self):
        self.copies.shutdown()
        self.parent.deleteLater()


def test_actions_for_a_plain_entry(qapp, world):
    rig = Rig(qapp, world, mirrored=False)
    try:
        assert rig.texts() == ["Copy image", "Copy path", "Open folder", "Save copy to dest",
                               "Save copy to another folder…"]
    finally:
        rig.close()


def test_no_remembered_folder_leaves_out_the_quick_save(qapp, world):
    rig = Rig(qapp, world, mirrored=False, save_to=None)
    try:
        assert rig.texts() == ["Copy image", "Copy path", "Open folder", "Save copy to another folder…"]
    finally:
        rig.close()
    rig = Rig(qapp, world, mirrored=False, save_to=None)
    try:
        rig.settings.save_to_dir = str(world[2] / "gone")  # remembered, but no longer there
        menu = QMenu()
        handover.add_actions(menu, make_entry(rig.src), flipped_shown=False, settings=rig.settings,
                             save_settings=lambda: None, copies=rig.copies, parent=rig.parent,
                             notify=lambda *a: None)
        assert [a.text() for a in menu.actions()] == rig.texts()
    finally:
        rig.close()


def test_actions_for_a_mirrored_entry_and_the_order_when_flipped_is_shown(qapp, world):
    original = ["Copy image", "Copy path", "Open folder", "Save copy to dest", "Save copy to another folder…"]
    flipped = ["Copy flipped image", "Save flipped copy to dest", "Save flipped copy to another folder…"]
    rig = Rig(qapp, world, mirrored=True, flipped_shown=False)
    try:
        assert rig.texts() == original + flipped
    finally:
        rig.close()
    rig = Rig(qapp, world, mirrored=True, flipped_shown=True)
    try:
        assert rig.texts() == flipped + original
    finally:
        rig.close()


def test_a_flipped_view_of_a_plain_entry_has_no_flipped_actions(qapp, world):
    rig = Rig(qapp, world, mirrored=False, flipped_shown=True)
    try:
        assert not any("flipped" in t for t in rig.texts())
    finally:
        rig.close()


def test_the_save_actions_save_and_tell_the_window(qapp, world):
    rig = Rig(qapp, world, mirrored=True)
    try:
        rig.action("Save copy to dest").trigger()
        pump(qapp, lambda: bool(rig.notes), what="the note")
        assert rig.notes[-1] == ("muted", "Saved as pose_12.png in dest")
        rig.action("Save flipped copy to dest").trigger()
        pump(qapp, lambda: len(rig.notes) == 2, what="the second note")
        assert rig.notes[-1] == ("muted", "Saved as pose_12-flipped.png in dest")
        rig.action("Save copy to dest").trigger()
        pump(qapp, lambda: len(rig.notes) == 3, what="the third note")
        assert rig.notes[-1][1] == "Saved as pose_12-2.png in dest"
    finally:
        rig.close()


def test_a_missing_file_is_a_plain_error_note(qapp, world):
    rig = Rig(qapp, world, mirrored=False)
    try:
        rig.src.unlink()
        rig.action("Save copy to dest").trigger()
        pump(qapp, lambda: bool(rig.notes), what="the note")
        assert rig.notes[-1] == ("error", "The file is no longer there")
        rig.action("Copy image").trigger()
        pump(qapp, lambda: len(rig.notes) == 2, what="the second note")
        assert rig.notes[-1] == ("error", "The file is no longer there")
    finally:
        rig.close()


def test_copy_path_and_open_folder_actions(qapp, world, monkeypatch):
    calls = []
    monkeypatch.setattr(handover.subprocess, "Popen", lambda *a, **k: calls.append(a))
    rig = Rig(qapp, world, mirrored=False)
    try:
        rig.action("Copy path").trigger()
        assert QGuiApplication.clipboard().text() == str(rig.src)
        rig.action("Open folder").trigger()
        assert calls == [(f'explorer /select,"{os.path.normpath(str(rig.src))}"',)]
    finally:
        rig.close()


def test_another_folder_stores_it_calls_save_settings_and_saves(qapp, world, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    rig = Rig(qapp, world, mirrored=True)
    try:
        rig.action("Save flipped copy to another folder…").trigger()
        dialogs = rig.parent.findChildren(QFileDialog, "handover-folder-dialog")
        assert len(dialogs) == 1 and dialogs[0].fileMode() == QFileDialog.FileMode.Directory
        dialogs[0].fileSelected.emit(str(other))
        assert rig.settings.save_to_dir == str(other) and rig.saved_calls == 1
        pump(qapp, lambda: bool(rig.notes), what="the note")
        assert rig.notes[-1] == ("muted", "Saved as pose_12-flipped.png in other")
        assert (other / "pose_12-flipped.png").exists()
        dialogs[0].close()
    finally:
        rig.close()


# -- the grid drag out ------------------------------------------------------------------------
@pytest.fixture
def grid_panel(qapp, tmp_path, monkeypatch):
    drags = []

    def fake_exec(self, *args):
        drags.append((self.mimeData(), args))
        return Qt.DropAction.IgnoreAction

    monkeypatch.setattr(results.QDrag, "exec", fake_exec)
    entries = [make_entry(tmp_path / "a.png"), make_entry(tmp_path / "b.png", mirrored=True)]
    panel = results.ResultsPanel()
    panel.resize(700, 500)
    panel.set_result(RankResult("L", "fake-v1", {}, 2, 2, 0.0, ranked=entries))
    panel.show()
    settle(qapp, 0.05)
    yield panel, entries, drags
    panel.close()


def _centre(panel, row):
    return panel.grid.visualRect(panel.model.index(row, 0)).center()


def _press_and_move(panel, row, distance):
    view = panel.grid.viewport()
    start = _centre(panel, row)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    for step in range(1, 6):
        QTest.mouseMove(view, start + QPoint(distance * step // 5, 0))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start + QPoint(distance, 0))


def test_a_press_and_move_starts_a_drag_with_the_providers_data(qapp, grid_panel):
    panel, entries, drags = grid_panel
    seen = []

    def provider(entry):
        seen.append(entry.path)
        return handover.mime_for(entry.path)

    panel.drag_mime_provider = provider
    _press_and_move(panel, 1, 60)
    assert seen == [entries[1].path] and len(drags) == 1
    mime, args = drags[0]
    assert mime.urls()[0].toLocalFile().endswith("b.png")
    assert args == (Qt.DropAction.CopyAction,)


def test_a_plain_click_or_a_tiny_move_starts_no_drag(qapp, grid_panel):
    panel, _entries, drags = grid_panel
    panel.drag_mime_provider = lambda e: handover.mime_for(e.path)
    view = panel.grid.viewport()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _centre(panel, 0))
    _press_and_move(panel, 0, 1)
    assert drags == []


def test_no_provider_no_drag(qapp, grid_panel):
    panel, _entries, drags = grid_panel
    assert panel.drag_mime_provider is None
    _press_and_move(panel, 0, 60)
    assert drags == []
    panel.drag_mime_provider = lambda e: None  # a provider with nothing to give
    _press_and_move(panel, 0, 60)
    assert drags == []


def test_a_press_on_empty_space_starts_no_drag(qapp, grid_panel):
    panel, _entries, drags = grid_panel
    panel.drag_mime_provider = lambda e: handover.mime_for(e.path)
    view = panel.grid.viewport()
    start = QPoint(view.width() - 5, view.height() - 5)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(view, start - QPoint(50, 50))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start - QPoint(50, 50))
    assert drags == []


def test_double_click_still_activates_and_the_context_menu_still_asks(qapp, grid_panel):
    panel, entries, drags = grid_panel
    panel.drag_mime_provider = lambda e: handover.mime_for(e.path)
    got = []
    panel.result_activated.connect(got.append)
    view = panel.grid.viewport()
    where = _centre(panel, 0)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, where)
    # the second press of a double-click reaches the view as a MouseButtonDblClick event
    event = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(where), QPointF(view.mapToGlobal(where)),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(view, event)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, where)
    assert got and all(e == entries[0] for e in got) and drags == []
    asked = []
    panel.context_menu_requested.connect(lambda entry, menu: asked.append(entry))
    panel.grid.customContextMenuRequested.emit(_centre(panel, 1))
    assert asked == [entries[1]]


# -- nothing is written anywhere else ---------------------------------------------------------
def test_only_the_handover_folder_and_the_chosen_folder_are_written(qapp, world, tmp_path):
    refs, data, dest = world
    jpg, png = refs / "a.jpg", refs / "b.png"
    two_colour().save(jpg, quality=95, subsampling=0)
    two_colour().save(png)
    refs_before = snapshot(refs)
    copies = handover.FlippedCopies(data)
    try:
        flip_one(qapp, copies, jpg)
        flip_one(qapp, copies, png)
        run_done(qapp, lambda d: handover.save_copy(str(jpg), str(dest), flipped=False, done=d))
        run_done(qapp, lambda d: handover.save_copy(str(png), str(dest), flipped=True, done=d))
        run_done(qapp, lambda d: handover.copy_image(str(jpg), flipped=True, done=d))
    finally:
        copies.shutdown()
    assert snapshot(refs) == refs_before
    assert sorted(os.listdir(tmp_path)) == ["data", "dest", "refs"]
    assert os.listdir(data) == [handover.HANDOVER_NAME]
    assert len(os.listdir(handover.handover_dir(data))) == 2
    assert sorted(os.listdir(dest)) == ["a.jpg", "b-flipped.png"]
    assert handover.clean_handover(data, own_only=True) == 2
    assert os.listdir(data) == []
