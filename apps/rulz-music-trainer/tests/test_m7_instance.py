"""The trainer-side pieces M7 (vast.ai) needs on an instance: run_id in status.json, the --check flag of the trainer's CLI,
stems that survive a copy, and the encode's job record."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fakes import FakeFlowStage  # noqa: F401  (sets up sys.path)
from rulzmusic import status as status_mod
from rulzmusic import train
from rulzmusic.prep import stems
from rulzmusic.status import StatusWriter
from rulzmusic.webui import jobs

APP = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- run_id


def test_a_status_file_has_a_run_id_made_at_the_start_and_kept_when_the_folder_is_started_again(tmp_path):
    w = StatusWriter(tmp_path / "job", "j", 10)
    first = json.loads(w.path.read_text(encoding="utf-8"))["run_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", first) and w.data["run_id"] == first
    w.step(1, 0.5, 1e-4)
    w.finish("stopped")
    again = StatusWriter(tmp_path / "job", "j", 10)  # a resume in the same folder
    assert again.data["run_id"] == first and json.loads(again.path.read_text(encoding="utf-8"))["run_id"] == first
    other = StatusWriter(tmp_path / "other", "o", 10)
    assert other.data["run_id"] != first  # another run, another id
    again.finish("done")
    assert json.loads(again.path.read_text(encoding="utf-8"))["run_id"] == first  # the end keeps it


@pytest.mark.parametrize("junk", ["not json", '{"run_id": 5}', '{"run_id": "short"}', '{"run_id": "G' + "a" * 31 + '"}', "[]"])
def test_a_damaged_run_id_is_replaced_by_a_new_one(tmp_path, junk):
    folder = tmp_path / "job"
    folder.mkdir()
    (folder / "status.json").write_text(junk, encoding="utf-8")
    w = StatusWriter(folder, "j", 10)
    assert re.fullmatch(r"[0-9a-f]{32}", w.data["run_id"])


# ---------------------------------------------------------------- --check


def write_config(tmp_path, **kw) -> Path:
    dataset = tmp_path / "datasets" / "ds"
    if "no_dataset" not in kw:
        dataset.mkdir(parents=True, exist_ok=True)
        (dataset / "a.wav").write_bytes(b"w")
    kw.pop("no_dataset", None)
    cfg = {"family": "acestep15", "dataset": "datasets/ds", "output_dir": "output/j1", "name": "j1",
           "model": {"variant": "base"}, "train": {"steps": 7}}
    cfg.update(kw)
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(cfg), encoding="utf-8")  # JSON is YAML
    return path


def check(tmp_path, monkeypatch, **kw):
    monkeypatch.chdir(tmp_path)
    return train.check_run_config(write_config(tmp_path, **kw))


def test_check_answers_with_the_facts_of_a_good_config_and_creates_nothing(tmp_path, monkeypatch):
    answer = check(tmp_path, monkeypatch)
    assert answer == {"ok": True, "job": "j1", "family": "acestep15", "name": "j1", "steps": 7,
                      "dataset": "datasets/ds", "output_dir": "output/j1", "files": 1, "arch": "acestep15-base"}
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("kw, words", [
    ({"no_dataset": True}, "Dataset folder not found"),
    ({"output_dir": "D:/runs/j1"}, "output/<job name>"),
    ({"output_dir": "output/a/b"}, "output/<job name>"),
    ({"output_dir": "output/.."}, "output/<job name>"),
    ({"bogus": 1}, "unknown config keys"),
    ({"family": "acestep15", "train": {"batch_size": 2}}, "batch_size 1"),
    ({"family": "stableaudio3", "model": {"variant": "small-music-base"}}, "accepted in the WebUI"),
    ({"family": "stableaudio3", "model": {"variant": "small-music-base", "license_accepted": False}}, "accepted"),
])
def test_check_refuses_what_the_trainer_would_refuse(tmp_path, monkeypatch, kw, words):
    answer = check(tmp_path, monkeypatch, **kw)
    assert answer["ok"] is False and words in answer["error"] and not (tmp_path / "output").exists()


def test_check_accepts_stable_audio_3_with_the_licence_and_refuses_a_folder_without_songs(tmp_path, monkeypatch):
    ok = check(tmp_path, monkeypatch, family="stableaudio3", model={"variant": "small-music-base", "license_accepted": True})
    assert ok["ok"] is True and ok["arch"] == "stableaudio3-small-music-base"
    (tmp_path / "datasets" / "ds" / "a.wav").unlink()
    (tmp_path / "datasets" / "ds" / "readme.txt").write_text("x", encoding="utf-8")
    assert "no audio files" in train.check_run_config(tmp_path / "config.yaml")["error"]
    assert train.check_run_config(tmp_path / "missing.yaml")["ok"] is False


def test_the_check_flag_prints_one_json_line_exits_by_the_answer_and_never_builds_a_status_writer(tmp_path, monkeypatch):
    path = write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "StatusWriter", lambda *a, **k: pytest.fail("a status writer would create the run folder"))
    monkeypatch.setattr(train, "run", lambda *a, **k: pytest.fail("nothing is run"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = train.main([str(path), "--check", "--job-dir", str(tmp_path / "output" / "j1")])
    assert code == 0 and len(out.getvalue().strip().splitlines()) == 1
    assert json.loads(out.getvalue())["job"] == "j1" and not (tmp_path / "output").exists()
    write_config(tmp_path, no_dataset=True, dataset="datasets/missing")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert train.main([str(path), "--check"]) == 1
    assert json.loads(out.getvalue())["ok"] is False


def test_the_check_flag_through_the_real_command_line(tmp_path):
    path = write_config(tmp_path)
    done = subprocess.run([sys.executable, "-m", "rulzmusic.train", str(path), "--check"], cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONPATH=str(APP)))
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1])["ok"] is True and not (tmp_path / "output").exists()


# ---------------------------------------------------------------- stems after a copy


def make_stemmed_song(tmp_path) -> tuple[Path, Path]:
    dataset = tmp_path / "ds"
    dataset.mkdir()
    audio = dataset / "song.mp3"
    audio.write_bytes(b"audio" * 100)
    stat = audio.stat()
    for name in stems.STEM_NAMES:
        p = stems.stem_path(dataset, audio, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"flac")
    stems.stems_info_path(dataset, audio).write_text(
        json.dumps({"model": stems.SEPARATOR_MODEL, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}), encoding="utf-8")
    return dataset, audio


def test_stems_are_current_for_the_exact_stamp_and_after_a_copy_that_moved_the_time_by_up_to_two_seconds(tmp_path):
    dataset, audio = make_stemmed_song(tmp_path)
    assert stems.stems_current(dataset, audio)  # the exact rule, as before
    stat = audio.stat()
    for delta in (0.4, 1.9, -1.9):  # tar keeps whole and fractional seconds, not nanoseconds
        os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + int(delta * 1e9)))
        assert stems.stems_current(dataset, audio), delta
    for delta in (2.5, -2.5, 3600):  # a real change of the file's time
        os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + int(delta * 1e9)))
        assert not stems.stems_current(dataset, audio), delta


def test_a_changed_size_or_missing_stem_or_other_model_is_never_current_whatever_the_time(tmp_path):
    dataset, audio = make_stemmed_song(tmp_path)
    info_path = stems.stems_info_path(dataset, audio)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info_path.write_text(json.dumps(dict(info, size=info["size"] + 1)), encoding="utf-8")
    assert not stems.stems_current(dataset, audio)
    info_path.write_text(json.dumps(dict(info, model="other")), encoding="utf-8")
    assert not stems.stems_current(dataset, audio)
    info_path.write_text(json.dumps(dict(info, mtime_ns="soon")), encoding="utf-8")
    assert not stems.stems_current(dataset, audio)
    info_path.write_text(json.dumps(info), encoding="utf-8")
    assert stems.stems_current(dataset, audio)
    stems.stem_path(dataset, audio, "vocals").unlink()
    assert not stems.stems_current(dataset, audio)


# ---------------------------------------------------------------- the encode's job record


def wait_for(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_the_encode_writes_its_record_like_the_other_jobs_and_clears_it_when_it_ends(tmp_path):
    release = tmp_path / "release"
    script = tmp_path / "enc.py"
    script.write_text("import sys, time, pathlib\n"
                      "while not pathlib.Path(sys.argv[1]).exists():\n    time.sleep(0.05)\n", encoding="utf-8")
    app = tmp_path / "app"
    enc = jobs.EncodeJob(command=lambda cfg: [sys.executable, str(script), str(release)], cwd=tmp_path, folder=app)
    config = tmp_path / "tmpdir" / "c.yaml"
    enc.start(config, tmp_path / "enc.log")
    record = app / jobs.ENCODE_RECORD_FILE
    assert record.name == ".webui_encode_job.json" and enc.record_path == record
    rec = json.loads(record.read_text(encoding="utf-8"))
    assert set(rec) == {"pid", "job_dir", "started", "create_time"} and rec["pid"] == enc.proc.pid
    assert rec["job_dir"] == str(config.parent) and isinstance(rec["started"], float)
    assert enc.is_running() and record.is_file()
    release.write_text("go", encoding="utf-8")
    assert wait_for(lambda: not enc.is_running())
    assert not record.exists()  # cleared when its process was seen to end


def test_the_encode_record_is_what_the_agent_reads_as_busy(tmp_path):
    sys.path.insert(0, str(APP / "scripts" / "vast"))
    import rulz_agent as agent

    release = tmp_path / "release"
    script = tmp_path / "enc.py"
    script.write_text("import sys, time, pathlib\n"
                      "while not pathlib.Path(sys.argv[1]).exists():\n    time.sleep(0.05)\n", encoding="utf-8")
    enc = jobs.EncodeJob(command=lambda cfg: [sys.executable, str(script), str(release)], cwd=tmp_path, folder=tmp_path)
    assert agent.busy(tmp_path)["busy"] is False
    enc.start(tmp_path / "c.yaml", tmp_path / "enc.log")
    try:
        state = agent.busy(tmp_path)
        assert state["busy"] and [w["kind"] for w in state["what"]] == ["encode"] and state["what"][0]["pid"] == enc.proc.pid
    finally:
        release.write_text("go", encoding="utf-8")
        assert wait_for(lambda: not enc.is_running())
    assert agent.busy(tmp_path)["busy"] is False


def test_a_second_encode_record_is_not_removed_by_the_first_ones_end(tmp_path):
    enc = jobs.EncodeJob(command=lambda cfg: [sys.executable, "-c", "pass"], cwd=tmp_path, folder=tmp_path)
    enc.start(tmp_path / "c.yaml", tmp_path / "e.log")
    pid = enc.proc.pid
    assert wait_for(lambda: enc.proc.poll() is not None)
    # a start time no process has: pid + 1 may be a live process on a busy machine
    (tmp_path / jobs.ENCODE_RECORD_FILE).write_text(
        json.dumps({"pid": pid + 1, "create_time": 1.0, "job_dir": "x"}), encoding="utf-8")
    assert not enc.is_running()
    assert json.loads((tmp_path / jobs.ENCODE_RECORD_FILE).read_text(encoding="utf-8"))["pid"] == pid + 1


def test_an_unwritable_record_folder_never_stops_an_encode(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")  # a file where the folder should be
    enc = jobs.EncodeJob(command=lambda cfg: [sys.executable, "-c", "print('ok')"], cwd=tmp_path, folder=blocker / "app")
    enc.start(tmp_path / "c.yaml", tmp_path / "e.log")
    assert wait_for(lambda: not enc.is_running()) and enc.returncode == 0
