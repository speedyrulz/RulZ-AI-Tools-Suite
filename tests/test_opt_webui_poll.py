"""What the classic page's timers do when nothing changed or their tab is hidden: the status file is parsed once per
change, the charts are built again only when what they draw changed, a hidden Monitor draws nothing and asks for no GPU
sample, the Samples grid and the job folder's downloads are not listed whole every tick, the Previous Runs timers rest
while it is hidden. Counts calls (reads, parses, chart updates, directory entries), never time. The page's own part runs
in NiceGUI's user simulation in a process of its own (tests/golden/opt_webui_poll.py)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402

SCRIPT = ROOT / "tests" / "golden" / "opt_webui_poll.py"


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = tmp_path_factory.mktemp("opt_poll") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=900,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["failures"] == [] and data["errors"] == [], data
    got = {s["name"]: {r["step"]: r for r in s["steps"]} for s in data["scenarios"]["download"]}
    for name, steps in got.items():
        assert "raised" not in steps, (name, steps)
    return got


# ---- the Monitor's poll and the run strip

def test_a_tick_on_an_unchanged_status_parses_nothing_again(page):
    """poll, update_log and pill_tick each read status.json: 3 parses a tick."""
    steps = page["status"]
    for label in ("same 1", "same 2", "settled again", "time, same", "smoothing, same"):
        assert steps[label]["parses"] <= 1, (label, steps[label])
    assert steps["changed, same size"]["parses"] == 1  # (once for the change, however many readers)


def test_a_tick_on_an_unchanged_status_builds_no_chart(page):
    steps = page["status"]
    for label in ("same 1", "same 2", "settled again", "time, same", "smoothing, same"):
        assert steps[label]["chart_updates"] == 0, (label, steps[label])


def test_a_changed_status_is_read_and_drawn_even_with_the_same_size(page):
    steps = page["status"]
    assert steps["changed, same size"]["loss_first"] == [[1, 0.2]]
    assert steps["changed, same size"]["chart_updates"] > 0
    assert steps["changed, same size"]["smoothed_last"] == [[50, 0.2]]


def test_a_status_written_a_moment_ago_is_never_kept(page):
    """Two rewrites within the file system's clock tick, the same size: each is read as it is."""
    steps = page["status"]
    assert steps["fresh 1"]["loss_first"] == [[1, 0.3]] and steps["fresh 1"]["chart_updates"] > 0
    assert steps["fresh 2"]["loss_first"] == [[1, 0.4]] and steps["fresh 2"]["chart_updates"] > 0
    assert steps["fresh 2"]["parses"] >= 1


def test_the_steps_time_switch_and_the_smoothing_redraw_the_charts_at_once(page):
    steps = page["status"]
    assert steps["Time"]["x_axis"] == "time" and steps["Time"]["chart_updates"] > 0
    assert steps["step again"]["x_axis"] == "step" and steps["step again"]["loss_first"] == [[1, 0.4]]
    assert steps["smoothing"]["smoothing_moved"] is True and steps["smoothing"]["chart_updates"] > 0


def test_polling_leaves_the_status_the_file_says(page):
    """The parsed dict is shared by every reader while the file is unchanged: nothing may have changed it."""
    got = page["status"]["unmutated"]
    assert got["unchanged"] is True and got["is_file"] is True


def test_a_hidden_monitor_draws_no_chart_and_asks_for_no_gpu_sample(page):
    steps = page["hidden"]
    for label in ("hidden 1", "hidden 2"):
        assert steps[label]["gpu"] == 0 and steps[label]["chart_updates"] == 0, (label, steps[label])
    assert steps["changed while hidden"]["chart_updates"] == 0
    # (nothing has asked for the GPUs yet: one look, or Test LoRAs and Score would name GPU 0 only)
    assert steps["no gpu known"]["gpu"] == 1 and steps["no gpu known"]["chart_updates"] == 0
    # (the new page's hooks read the GPU sample: while they asked a moment ago it is kept young)
    assert steps["hook asked"]["gpu"] == 1 and steps["hook asked"]["chart_updates"] == 0
    # the tiles that tick whatever the tab keep ticking
    assert steps["changed while hidden"]["step_tile"] == "51"
    assert steps["changed while hidden"]["loss_first"] == [[1, 0.1]]


def test_a_monitor_shown_again_is_drawn_at_once_without_waiting_for_a_tick(page):
    shown = page["hidden"]["shown"]
    assert shown["loss_first"] == [[2, 0.7]]  # (what the hidden ticks left out)
    assert shown["gpu"] >= 1  # (and the GPU tiles are looked at again)


# ---- the Samples tab

SAME = ("same 1", "same 2", "same, with the clip")


def test_an_unchanged_samples_folder_looks_up_no_picture_again(page):
    steps = page["samples"]
    for label in SAME:
        assert steps[label]["sample_media"] == 0, (label, steps[label]["sample_media"])


def test_the_samples_grid_shows_the_same_pictures_in_the_same_order(page):
    steps = page["samples"]
    assert steps["first"]["names"] == ["small.png", "alpha.png", "d.png", "c.png", "b.png", "a.png"]
    assert steps["new picture"]["names"][0] == "e.png" and len(steps["new picture"]["names"]) == 7
    assert steps["clip and video beside a picture"]["videos"] == 1  # (a clip finished beside a picture shows)
    assert steps["picture rewritten"]["names"] == ["a.png", "e.png", "small.png", "alpha.png", "d.png", "c.png",
                                                   "b.png"]  # (newest first)


def test_a_large_still_shows_a_cached_thumbnail_and_the_rest_show_the_picture(page):
    images = page["samples"]["first"]["images"]
    names = page["samples"]["first"]["names"]
    shown = dict(zip(names, images))
    assert "samples_job%5Csamples%5Csmall.png" in shown["small.png"]  # (not larger than a thumbnail)
    assert "samples_job%5Csamples%5Calpha.png" in shown["alpha.png"]  # (transparent: shown as it is)
    for name in ("a.png", "b.png", "c.png", "d.png"):
        assert ".rulz_cache%5Cthumbs%5C" in shown[name] and shown[name].count(".jpg") == 1, (name, shown[name])


def test_the_thumbnails_stay_out_of_the_samples_folder(page):
    files = page["samples"]["files"]
    assert files["cache"] and all(n.endswith(".jpg") for n in files["cache"])
    assert files["samples"] == ["a.png", "alpha.png", "b.png", "c.png", "d.png", "e.mp4", "e.png", "e.webp",
                                "small.png"]


# ---- JobFiles.show

def test_the_job_files_panel_stats_no_picture_to_count_them(page):
    steps = page["jobfiles"]
    assert steps["both folders"]["png_stats"] == 0 and steps["again"]["png_stats"] == 0
    assert steps["probes emptied"]["png_stats"] == 0 and steps["a picture back"]["png_stats"] == 0


def test_the_job_files_panel_enables_the_same_buttons(page):
    buttons = {label: (row["buttons"]["probes"], row["buttons"]["samples"], row["logs"])
               for label, row in page["jobfiles"].items()}
    assert buttons == {"both folders": (True, True, True), "again": (True, True, True),
                       "probes emptied": (False, True, True), "samples folder gone": (False, False, True),
                       "no status.json": (False, False, False), "a picture back": (True, True, True)}


# ---- Previous Runs

def test_the_previous_runs_timers_rest_while_the_tab_is_hidden(page):
    steps = page["history"]
    for label in ("hidden", "hidden again"):
        row = steps[label]
        assert (row["reload"], row["votes"], row["files"]) == (0, 0, 0), (label, row)
        assert row["fleet"] >= 1  # (the Fleet's runs still come into the history)
    shown = steps["shown, a tick"]
    assert shown["reload"] >= 1 and shown["files"] >= 1


def test_the_previous_runs_tab_looks_at_once_when_it_is_opened(page):
    row = page["history"]["opened"]
    assert row["reload"] >= 1 and row["votes"] >= 1 and row["files"] >= 1


# ---- webui.read_status

def counted(monkeypatch) -> dict:
    n = {"n": 0}
    real = webui.job_state.read_status

    def counting(job_dir):
        n["n"] += 1
        return real(job_dir)

    monkeypatch.setattr(webui.job_state, "read_status", counting)
    return n


def status_at(path: Path, data, age: float = 10.0) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")
    then = time.time() - age
    os.utime(path, (then, then))


def test_read_status_parses_an_unchanged_file_once(tmp_path, monkeypatch):
    status_at(tmp_path / "status.json", {"step": 1})
    n = counted(monkeypatch)
    monkeypatch.setattr(webui.JOB, "job_dir", tmp_path)
    for _ in range(6):
        assert webui.read_status() == {"step": 1}
    assert n["n"] == 1


def test_read_status_follows_a_file_rewritten_with_the_same_size(tmp_path, monkeypatch):
    status_at(tmp_path / "status.json", {"step": 1}, age=30)
    monkeypatch.setattr(webui.JOB, "job_dir", tmp_path)
    assert webui.read_status() == {"step": 1}
    status_at(tmp_path / "status.json", {"step": 2}, age=20)
    assert webui.read_status() == {"step": 2}
    status_at(tmp_path / "status.json", {"step": 3}, age=0)  # (written now: kept only once it is old enough)
    assert webui.read_status() == {"step": 3}
    status_at(tmp_path / "status.json", {"step": 4}, age=0)
    assert webui.read_status() == {"step": 4}


def test_read_status_never_keeps_a_torn_or_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(webui.JOB, "job_dir", tmp_path)
    assert webui.read_status() is None  # (no file)
    (tmp_path / "status.json").write_text('{"step": ', encoding="utf-8")
    os.utime(tmp_path / "status.json", (time.time() - 10,) * 2)
    assert webui.read_status() is None
    status_at(tmp_path / "status.json", {"step": 9}, age=10)
    assert webui.read_status() == {"step": 9}
    (tmp_path / "status.json").unlink()
    assert webui.read_status() is None
    monkeypatch.setattr(webui.JOB, "job_dir", None)
    assert webui.read_status() is None


def test_read_status_keeps_a_few_folders_and_each_answers_for_itself(tmp_path, monkeypatch):
    dirs = []
    for i in range(7):
        d = tmp_path / f"job{i}"
        d.mkdir()
        status_at(d / "status.json", {"job": i})
        dirs.append(d)
    n = counted(monkeypatch)
    for _ in range(2):
        for i, d in enumerate(dirs):
            monkeypatch.setattr(webui.JOB, "job_dir", d)
            assert webui.read_status() == {"job": i}
    assert n["n"] >= 7  # (every folder is read at least once)


def test_the_status_cache_stays_small(tmp_path, monkeypatch):
    for i in range(9):
        d = tmp_path / f"job{i}"
        d.mkdir()
        status_at(d / "status.json", {"job": i})
        monkeypatch.setattr(webui.JOB, "job_dir", d)
        assert webui.read_status() == {"job": i}
    assert len(webui._status_cache._items) <= webui._status_cache.keep


def test_read_status_from_several_threads_agrees(tmp_path, monkeypatch):
    status_at(tmp_path / "status.json", {"step": 5})
    monkeypatch.setattr(webui.JOB, "job_dir", tmp_path)
    seen, errors = [], []

    def reader():
        try:
            for _ in range(40):
                seen.append(webui.read_status())
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=reader) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and seen == [{"step": 5}] * 320


# ---- the new helpers

def test_has_job_images_stops_at_the_first_picture(tmp_path):
    (tmp_path / "samples").mkdir()
    assert webui.has_job_images(tmp_path, "samples") is False
    (tmp_path / "samples" / "notes.txt").write_text("x", encoding="utf-8")
    assert webui.has_job_images(tmp_path, "samples") is False
    (tmp_path / "samples" / "a.PNG").write_bytes(b"x")
    assert webui.has_job_images(tmp_path, "samples") is True
    assert webui.has_job_images(tmp_path, "probes") is False  # (no such folder)
    assert webui.has_job_images(tmp_path, "state_1") is False and webui.has_job_images(None, "samples") is False


def test_the_samples_signature_changes_with_a_picture_a_clip_or_its_size(tmp_path):
    sd = tmp_path / "samples"
    sd.mkdir()
    assert webui.samples_signature(sd) == [] and webui.samples_signature(None) == []
    (sd / "a.png").write_bytes(b"1234")
    one = webui.samples_signature(sd)
    assert one == webui.samples_signature(sd) and len(one) == 1
    (sd / "a.png").write_bytes(b"12345")  # the same name and clock, another size
    os.utime(sd / "a.png", ns=(os.stat(sd / "a.png").st_atime_ns, os.stat(sd / "a.png").st_mtime_ns))
    assert webui.samples_signature(sd) != one
    two = webui.samples_signature(sd)
    (sd / "a.webp").write_bytes(b"clip")
    three = webui.samples_signature(sd)
    assert three != two
    (sd / "a.mp4").write_bytes(b"video")
    assert webui.samples_signature(sd) != three
    (sd / "b.png").write_bytes(b"x")
    assert len(webui.samples_signature(sd)) == 2
    (tmp_path / "face_scores.jsonl").write_text("{}\n", encoding="utf-8")
    assert webui.samples_signature(sd)[-1][0] == "face_scores"


def make_png(path: Path, size=(1024, 768), mode="RGB") -> None:
    from PIL import Image

    Image.effect_noise(size, 60).convert(mode).save(path)


def test_a_thumbnail_keeps_the_proportions_and_is_made_once(tmp_path, monkeypatch):
    from PIL import Image

    src, tdir = tmp_path / "samples" / "a.png", tmp_path / ".rulz_cache" / "thumbs"
    src.parent.mkdir()
    make_png(src, (1024, 768))
    original = src.read_bytes()
    thumb = webui.sample_thumb(src, tdir)
    assert thumb is not None and thumb.parent == tdir and thumb.suffix == ".jpg"
    with Image.open(thumb) as im:
        assert im.size == (512, 384)
    assert src.read_bytes() == original and sorted(p.name for p in src.parent.iterdir()) == ["a.png"]
    saves = []
    real = Image.Image.save
    monkeypatch.setattr(Image.Image, "save", lambda self, *a, **k: (saves.append(1), real(self, *a, **k))[1])
    assert webui.sample_thumb(src, tdir) == thumb and saves == []  # (the same picture: the same file)
    make_png(src, (1024, 768))  # another picture of the same name
    other = webui.sample_thumb(src, tdir)
    assert other is not None and other != thumb and saves
    assert not list(tdir.glob("*.tmp"))


@pytest.mark.parametrize("make", ["small", "alpha", "palette_alpha", "grey16", "garbage", "missing"])
def test_a_picture_without_use_for_a_thumbnail_gets_none(tmp_path, make):
    from PIL import Image

    src, tdir = tmp_path / "s.png", tmp_path / "cache"
    if make == "small":
        make_png(src, (300, 200))
    elif make == "alpha":
        make_png(src, (900, 700), "RGBA")
    elif make == "palette_alpha":
        Image.new("P", (900, 700)).save(src, transparency=0)
    elif make == "grey16":
        Image.new("I;16", (900, 700)).save(src)
    elif make == "garbage":
        src.write_bytes(b"not a picture")
    assert webui.sample_thumb(src, tdir) is None
    assert not tdir.exists() or not list(tdir.iterdir())


def test_a_thumbnail_that_cannot_be_written_leaves_the_picture(tmp_path):
    src = tmp_path / "a.png"
    make_png(src)
    blocked = tmp_path / "cache"
    blocked.write_text("a file where the folder should be", encoding="utf-8")
    assert webui.sample_thumb(src, blocked / "thumbs") is None


def test_only_still_pictures_get_a_thumbnail(tmp_path):
    job = tmp_path / "job"
    sd = job / "samples"
    sd.mkdir(parents=True)
    for name in ("still.png", "clip.png", "video.png"):
        make_png(sd / name)
    make_png(sd / "clip.webp", (64, 64))
    make_png(sd / "video.webp", (64, 64))
    (sd / "video.mp4").write_bytes(b"v")
    got = webui.sample_grid_thumbs([sd / n for n in ("still.png", "clip.png", "video.png")], job)
    assert list(got) == [sd / "still.png"]
    assert got[sd / "still.png"].parent == job / ".rulz_cache" / "thumbs"
    assert [p.name for p in sd.iterdir() if p.suffix == ".jpg"] == []


# ---- the GPU rows the new page's hooks read

def test_the_new_pages_gpu_hook_never_waits_for_nvidia_smi(monkeypatch):
    """The hook runs under the draft's lock and in request threads: it takes the sample there is, and the sample the
    hook asks for is started in the background."""
    started = threading.Event()

    def smi():
        started.set()
        time.sleep(1.0)
        return [{"index": 0, "name": "GPU", "util": 1, "used": 1, "total": 2}]

    monkeypatch.setattr(webui, "gpu_stats", smi)
    old = [{"index": 0, "name": "GPU", "util": 0, "used": 1, "total": 2}]
    monkeypatch.setitem(webui._gpu_cache, "at", time.time() - 60)
    monkeypatch.setitem(webui._gpu_cache, "stats", old)
    monkeypatch.setitem(webui._gpu_cache, "busy", False)
    hooks = webui.new_ui_hooks()
    t0 = time.monotonic()
    rows = hooks.gpu_stats()
    assert rows == old and time.monotonic() - t0 < 0.5
    assert started.wait(2.0)  # (a new sample is on its way)
    time.sleep(1.3)
