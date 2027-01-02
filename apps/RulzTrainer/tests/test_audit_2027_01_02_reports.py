"""The audit of 2027-01-02, group reports: moves of a save folder, LoRA Isolation's subjects, big photos, the run
report, the model card of a race, the check run, LoRA test warnings, the ComfyUI node and the state files that were
written over.
Temp folders only: no model, no GPU, no network."""
import json
import os
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "comfyui"))

from rulztrainer import autotest, checkrun, hfzip, isolation, modelcard  # noqa: E402
from rulztrainer import pictures, race, runreport, storage  # noqa: E402
from rulztrainer import loratest as LT  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_loratest_keep import TABLE  # noqa: E402
from test_loratest import FakeRunner, FakeScorer, hooks, make_spec, make_test, status_of  # noqa: E402

MB = 1_000_000


# ---------------------------------------------------------------- storage: a move resumed on a nearly full drive

class _OtherDrives:
    """os, with every path that holds "old" on another drive than the rest."""

    def __getattr__(self, name):
        return getattr(os, name)

    def stat(self, path, **kw):
        return SimpleNamespace(st_dev=1 if "old" in str(path) else 2)


def _move(tmp_path, monkeypatch, capacity, stop_at=None, journal=None):
    old, new = tmp_path / "old", tmp_path / "new"
    usage = namedtuple("usage", "free")
    used = lambda: sum(p.stat().st_size for p in new.rglob("*") if p.is_file())  # noqa: E731
    monkeypatch.setattr(storage, "MARGIN_BYTES", 0)
    monkeypatch.setattr(storage, "os", _OtherDrives())
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: usage(capacity - used()))
    saved, copied = {}, []

    def progress(src):
        copied.append(src)
        if stop_at and len(copied) == stop_at:
            raise OSError("drive unplugged")

    result = None
    try:
        result = storage.move_folder(old, new, kind="history", switch=lambda: None, set_move=saved.update,
                                     clear_move=lambda: None, journal=journal, progress=progress)
    except storage.StorageError as e:
        return str(e), saved, copied
    return result, saved, copied


@pytest.fixture
def ten_files(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    for i in range(10):
        (tmp_path / "old" / f"r{i}.bin").write_bytes(b"x" * MB)


def test_a_resumed_move_needs_room_for_what_is_left_only(tmp_path, monkeypatch, ten_files):
    text, journal, _ = _move(tmp_path, monkeypatch, 12 * MB, stop_at=8)
    assert "drive unplugged" in text
    result, _, copied = _move(tmp_path, monkeypatch, 12 * MB, journal=journal)
    assert isinstance(result, dict), result
    assert result["method"] == "copy" and result["files"] == 10 and result["bytes"] == 10 * MB and len(copied) == 2


def test_a_half_copied_file_counts_as_room(tmp_path, monkeypatch, ten_files):
    _, journal, _ = _move(tmp_path, monkeypatch, 10 * MB, stop_at=8)
    left = next(p.name for p in (tmp_path / "old").iterdir() if not (tmp_path / "new" / p.name).exists())
    (tmp_path / "new" / f"{left}.rulzmove").write_bytes(b"x" * (MB // 2))  # the copy died inside this file
    result, _, _ = _move(tmp_path, monkeypatch, 10 * MB, journal=journal)
    assert isinstance(result, dict), result


def test_a_resumed_move_is_still_refused_when_the_rest_does_not_fit(tmp_path, monkeypatch, ten_files):
    _, journal, _ = _move(tmp_path, monkeypatch, 10 * MB, stop_at=8)
    text, _, _ = _move(tmp_path, monkeypatch, 9 * MB, journal=journal)
    assert "Not enough free space there" in text and len(list((tmp_path / "old").iterdir())) == 10


# ------------------------------------------------ isolation: a trigger that ends in a class word by chance

@pytest.mark.parametrize("trigger, caption, fused, phrase, kind", [
    ("emmaroman", "emmaroman, a woman in a red dress", "emmaromanwoman", "a woman", "person"),
    ("emmaroman", "emmaroman, a young woman smiling", "emmaromanwoman", "a woman", "person"),
    ("bobcat", "bobcat, a man in a park", "bobcatman", "a man", "person"),
    # the word as it was joined on purpose: nothing contradicts its ending
    ("gweltman", "gweltman at a cafe", "gweltman", "a man", "person"),
    ("gweltman", "gweltman, a man in a hat", "gweltman", "a man", "person"),
    ("gweltman", "gweltman, a young guy", "gweltman", "a man", "person"),
    ("gweltwoman", "gweltwoman, a girl with a dog", "gweltwoman", "a woman", "person"),
    ("gweltman", "gweltman, a person in the rain", "gweltman", "a man", "person"),
    ("rexdog", "rexdog, a puppy", "rexdog", "a dog", "thing"),
])
def test_the_captions_say_whether_the_trigger_is_joined(trigger, caption, fused, phrase, kind):
    s = isolation.resolve_subject("ds", trigger, [caption] * 3)
    assert (s.fused, s.phrase, s.kind) == (fused, phrase, kind)


def test_one_odd_caption_does_not_split_a_joined_trigger():
    s = isolation.resolve_subject("ds", "gweltman", ["gweltman, a man"] * 3 + ["gweltman, a woman beside him"])
    assert s.fused == "gweltman"


def test_the_trigger_free_caption_says_one_thing():
    caps = ["emmaroman, a woman in a red dress"]
    s = isolation.resolve_subject("ds", "emmaroman", caps)
    assert isolation.dop_caption(isolation.fuse(caps[0], s.rules), [s.dop_pair]) == "a woman in a red dress"


def test_the_class_box_wins_over_the_captions():
    cfg = TrainConfig(isolation=True, datasets=[{"path": "ds", "trigger": "emmaroman"}], isolation_class="man")
    s = isolation.settings_subject(cfg, cfg.dataset_specs()[0], "emmaroman", ["emmaroman, a woman"])
    assert (s.fused, s.phrase) == ("emmaroman", "a man")


def test_a_run_of_an_older_version_goes_on_as_the_word_it_trained():
    cfg = TrainConfig(isolation=True, datasets=[{"path": "ds", "trigger": "emmaroman"}])
    was = isolation.resumed_subject({"config": cfg.to_dict()}, SimpleNamespace(path="ds"), "emmaroman",
                                    ["emmaroman, a woman"])
    assert was.fused == "emmaroman"


def test_the_prompt_word_is_not_certain_when_the_captions_contradict_it(tmp_path):
    def words(trigger, caption):
        folder = tmp_path / trigger
        folder.mkdir()
        (folder / "a.txt").write_text(caption, encoding="utf-8")
        rows = [{"path": str(folder), "trigger": trigger}]
        return isolation.prompt_triggers(TrainConfig(isolation=True, datasets=rows))

    assert words("gweltman", "gweltman, a man") == (["gweltman"], "")
    assert words("emmaroman", "emmaroman, a woman") == ([], isolation.NO_TRIGGER)


# ---------------------------------------------------------------- pictures: a phone's 200-megapixel photo

def _png_of(path, w, h):
    """A PNG whose header says w x h (Pillow checks the size before it reads any pixel)."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b""))
    return path


def test_a_200_megapixel_photo_trains_and_a_bomb_does_not(tmp_path):
    from rulztrainer.dataset import scan_header

    assert pictures.Image is Image
    assert scan_header(_png_of(tmp_path / "phone.png", 16320, 12240))[:2] == (16320, 12240)
    with pytest.raises(Image.DecompressionBombError):
        scan_header(_png_of(tmp_path / "bomb.png", 32000, 32000))


# ---------------------------------------------------------------- the run report

def _job(tmp_path, cfg="job_name: job\n", rows=(), status=None) -> Path:
    job = tmp_path / "output" / "job"
    job.mkdir(parents=True, exist_ok=True)
    (job / "config.yaml").write_text(cfg, encoding="utf-8")
    (job / "status.json").write_text(json.dumps(status or {"step": 10, "total": 10}), encoding="utf-8")
    (job / "likeness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return job


def _photos(folder: Path, names) -> Path:
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32)).save(folder / name)
    return folder


def test_a_dataset_named_by_dataset_dir_is_in_the_report_with_its_sub_folders(tmp_path):
    ds = _photos(tmp_path / "photos", ["0.png", "1.png", "2.png", "sub/3.png", "excluded_by_look/4.png",
                                       ".thumb/5.png"])
    job = _job(tmp_path)
    TrainConfig(dataset_dir=str(ds), job_name="job").save(job / "config.yaml")
    run = runreport.load(job, tmp_path)
    assert sorted(p.name for p in run.dataset) == ["0.png", "1.png", "2.png", "3.png"]
    assert dict(runreport.settings_rows(run))["Dataset"] == "photos (4 images)"


def test_control_pictures_are_not_counted_as_training_photos(tmp_path):
    ds = _photos(tmp_path / "photos", ["0.png", "control/0.png"])
    assert [p.parent.name for p in runreport.dataset_images(tmp_path, {"datasets": [
        {"path": str(ds), "control_dir": "control"}]})] == ["photos"]


@pytest.mark.parametrize("copy, limit", [(0.60, None), (0.70, "0.65")])
def test_the_copy_warning_uses_the_limit_the_run_used(tmp_path, copy, limit):
    job = _job(tmp_path, rows=[{"step": s, "face": 50, "combined": 50, "copy": c, "copy_baseline": 0.55}
                               for s, c in ((100, 0.4), (200, copy))])
    said = [text for _, text in runreport.verdict(runreport.load(job, tmp_path)) if "Copy score" in text]
    assert (said == []) if limit is None else (len(said) == 1 and f"limit {limit}" in said[0])


def test_a_copy_limit_of_zero_is_read_as_zero(tmp_path):
    job = _job(tmp_path, cfg="job_name: job\ncopy_max: 0.0\n",
               rows=[{"step": s, "combined": 50, "copy": c} for s, c in ((100, 0.1), (200, 0.3))])
    assert any("limit 0.00" in text for _, text in runreport.verdict(runreport.load(job, tmp_path)))


def test_a_report_that_fails_leaves_the_earlier_one_and_no_open_figure(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    job = _job(tmp_path, rows=[{"step": s, "face": 50, "combined": 50} for s in (100, 200)])
    made = runreport.generate(job, root=tmp_path)
    assert made["pdf"].read_bytes()[:5] == b"%PDF-" and Image.open(made["image"]).format == "PNG"
    before = {k: p.read_bytes() for k, p in made.items()}
    open_before = plt.get_fignums()

    def full(*a, **k):
        raise OSError("No space left on device")

    run = runreport.load(job, tmp_path)
    monkeypatch.setattr(runreport, "loss_chart", full)  # the summary's, and the PDF's third page
    for make, kind in ((runreport.summary, "image"), (runreport.pdf, "pdf")):
        with pytest.raises(OSError, match="No space"):
            make(run, made[kind])
        assert made[kind].read_bytes() == before[kind]
    assert plt.get_fignums() == open_before
    assert sorted(p.name for p in made["pdf"].parent.iterdir()) == ["job_report.pdf", "job_report.png"]


# ---------------------------------------------------------------- the model card of a race

def _lora(path: Path, racer: str = "", step: int = 600):
    import numpy as np
    from safetensors.numpy import save_file

    meta = {"ss_steps": str(step), **({"rulztrainer_race": f"{racer}: rank 8"} if racer else {})}
    save_file({"lora_up.weight": np.ones((2, 2), dtype=np.float32)}, str(path), metadata=meta)


@pytest.fixture
def raced(tmp_path):
    job = _job(tmp_path, rows=[{"step": 600, "face": f, "combined": f, "images": [f"probes/{n}_step000600_face_1.png"]}
                               for n, f in (("a", 80.0), ("b", 40.0), ("c", 30.0))]
               + [{"step": 900, "face": 85.0, "combined": 85.0, "images": ["probes/step000900_face_1.png"]}])
    (job / "race.json").write_text(json.dumps({"names": ["a", "b", "c"], "winner": "a", "last": "a"}), encoding="utf-8")
    return job


def test_a_raced_runs_card_shows_the_winners_scores(raced):
    assert modelcard.matching_scores(raced, 600) == {"face": 80.0, "combined": 80.0}
    assert modelcard.matching_scores(raced, 900) == {"face": 85.0, "combined": 85.0}  # (after the race)


def test_a_configurations_own_file_shows_its_own_scores(raced):
    _lora(raced / "job_b_dropped.safetensors", "b")
    _lora(raced / "job_best.safetensors", "a")
    assert modelcard.matching_scores(raced, 600, file="job_b_dropped.safetensors")["face"] == 40.0
    assert modelcard.matching_scores(raced, 600, file="job_best.safetensors")["face"] == 80.0
    _lora(raced / "job_c_000600.safetensors")  # a header that does not name it: the file's name does
    assert modelcard.matching_scores(raced, 600, file="job_c_000600.safetensors")["face"] == 30.0
    assert modelcard.matching_scores(raced, 900, file="job_b_dropped.safetensors") is None  # the winner's, not its own


def test_no_scores_while_the_race_has_no_winner(raced):
    (raced / "race.json").write_text(json.dumps({"names": ["a", "b", "c"], "winner": None}), encoding="utf-8")
    assert modelcard.matching_scores(raced, 600) is None


# ---------------------------------------------------------------- a race's last step

def test_a_rising_configuration_finishes_at_the_last_step():
    s = race.RaceSchedule(["a", "b"], 0, drop_lowest=False, patience=2, total_steps=40, rising=True)
    for n, (score, since) in enumerate(((50, 0), (44, 1), (45, 2), (46, 3)), 1):
        for i in range(2):
            if not s.done:
                s.record(i, float(score), 10 * n, best=50.0, best_step=10, since_improve=since)
        assert s.done is (n == 4), n  # out of patience at step 30 and spared: it is still rising
    assert s.left == {} and s.history[-1]["left"] == {"a": "finished"} and s.finished == {0}


# ---------------------------------------------------------------- the check run

@pytest.mark.parametrize("extra", [
    {"block_audit_every": 2, "probe_every": 100},
    {"optimizer": "keel5", "holdout_images": 3, "region_sweep_every": 50, "keel_lookahead": True,
     "keel_lookahead_holdout": True},
])
def test_the_baseline_runs_whatever_the_base_config_has_on(extra):
    base = {**TrainConfig(dataset_dir="d", trigger_word="x", model_path="krea/Krea-2", face_refs=["r.png"]).to_dict(),
            **extra}
    TrainConfig.from_dict(base).validate()  # it trains as it is
    entry = checkrun.plan(base, checkrun.select(["baseline"]), planner=lambda cfg, vram: 0)["cases"][0]
    assert entry["state"] == "queued", entry["reason"]


# ---------------------------------------------------------------- LoRA test warnings

class _Partial(FakeRunner):
    def use(self, path, cfg):
        super().use(path, cfg)
        return "3 of 400 layers did not match" if Path(path).name == "elena_best.safetensors" else None


def test_a_restarted_lora_test_says_each_warning_once(tmp_path):
    d = make_test(tmp_path, make_spec(tmp_path))
    said = ["c1: 3 of 400 layers did not match"]

    def stop_at(n):
        def on_render(r, jobs, strength):
            if len(r.rendered) == n:
                (d / "STOP").write_text("", encoding="utf-8")
        return on_render

    for runner in (_Partial(stop_at(2)), _Partial(stop_at(2)), _Partial()):
        (d / "STOP").unlink(missing_ok=True)
        assert LT.run(d, tmp_path, hooks(runner, FakeScorer(TABLE)), keep=True) == 0
        assert status_of(d)["notes"] == said
    # every picture kept: the file is not loaded, and its warning still holds
    assert LT.run(d, tmp_path, hooks(_Partial(), FakeScorer(TABLE)), keep=True) == 0
    assert status_of(d)["notes"] == said


# ---------------------------------------------------------------- the ComfyUI node

def test_the_node_sees_a_changed_likeness_file_however_it_was_named(tmp_path):
    from rulztrainer_likeness import nodes

    job = _job(tmp_path, rows=[{"step": 1}])
    node = next(c for c in vars(nodes).values() if isinstance(c, type) and "trainer_run" in str(
        getattr(getattr(c, "IS_CHANGED", None), "__func__", SimpleNamespace(__code__=SimpleNamespace(co_varnames=()))
                ).__code__.co_varnames))
    for i, typed in enumerate((job, job / "likeness.jsonl", f'"{job / "likeness.jsonl"}"')):
        before = node.IS_CHANGED(trainer_run=str(typed))
        os.utime(job / "likeness.jsonl", (1_000 + i, 1_000 + i))
        assert node.IS_CHANGED(trainer_run=str(typed)) != before, typed


# ---------------------------------------------------------------- damaged state files are kept

def _kept(folder: Path, stem: str) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in folder.glob(f"{stem}.unreadable-*")]


def test_a_damaged_picks_file_is_kept_when_a_pick_is_saved(tmp_path):
    import test_comfycard as TC

    _, src = TC.job(tmp_path)
    d = TC.test_case(tmp_path, src)
    store = TC.comfycard.picks_path(tmp_path / "output" / "_tests")
    store.write_text('{"abc": {"strength": 0.7', encoding="utf-8")
    TC.remember(tmp_path, d)
    assert TC.sha(src) in json.loads(store.read_text(encoding="utf-8"))
    assert _kept(store.parent, store.stem) == ['{"abc": {"strength": 0.7']


def test_a_damaged_list_of_automatic_tests_is_kept_and_known_tests_go_on(tmp_path, capsys):
    path = tmp_path / "_autotests.json"
    tests = autotest.AutoTests(path)
    assert tests.add(tmp_path / "a", "a") and tests.waiting() == ["a"]
    path.write_text('{"pending": [{"ke', encoding="utf-8")
    assert tests.waiting() == ["a"]  # damaged is not empty
    assert tests.add(tmp_path / "b", "b") and tests.waiting() == ["a", "b"]
    assert _kept(tmp_path, "_autotests") == ['{"pending": [{"ke']
    assert "was damaged and is kept as" in capsys.readouterr().out
    assert autotest.AutoTests(path).waiting() == ["a", "b"]


def test_a_list_of_automatic_tests_that_cannot_be_read_is_not_written_over(tmp_path, monkeypatch):
    path = tmp_path / "_autotests.json"
    assert autotest.AutoTests(path).add(tmp_path / "a", "a")
    other = autotest.AutoTests(path)  # a WebUI that has not read it yet
    monkeypatch.setattr("rulztrainer.train_queue.REPLACE_TRIES", 1)
    real = Path.read_text

    def locked(self, *a, **k):
        if self == path:
            raise PermissionError(13, "in use")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(OSError):
        other.add(tmp_path / "b", "b")
    other.note("c", "skipped", "Not tested.")  # printed, never raised
    monkeypatch.setattr(Path, "read_text", real)
    assert autotest.AutoTests(path).waiting() == ["a"]


def test_a_damaged_list_of_zip_datasets_has_a_reason(tmp_path):
    assert hfzip.sources_problem(tmp_path) == ""  # no list: no zip datasets
    path = tmp_path / hfzip.SOURCES_FILE
    path.write_text('{"version": 1, "sources": {}}', encoding="utf-8")
    assert hfzip.sources_problem(tmp_path) == ""
    for text in ('{"version": 1, "sour', "[]", '{"sources": 3}'):
        path.write_text(text, encoding="utf-8")
        assert hfzip.list_sources(tmp_path) == [] and "is damaged" in hfzip.sources_problem(tmp_path)
