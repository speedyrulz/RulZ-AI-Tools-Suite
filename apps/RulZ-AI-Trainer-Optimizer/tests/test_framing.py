"""Framing check from the trainer's dataset check: the helper commands (against a stub rulztrainer.datacheck), the
bridge calls (progress, cancel, environment) and the mapping to the knowledge's dataset rules."""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rulz_optimizer import bridge, framing

REAL_DATACHECK = Path(__file__).resolve().parents[2] / "RulzTrainer" / "rulztrainer" / "datacheck.py"

STUB = '''
import json, os, time
from pathlib import Path

VERSION = 1


def run_check(folder, *, resolutions=None, progress=None, device="cpu", models_dir=None, cancel=None,
              exclude_dirs=None):
    folder = Path(folder)
    (folder / "echo.json").write_text(json.dumps({
        "cwd": os.getcwd(), "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": device,
        "models_dir": models_dir, "exclude_dirs": exclude_dirs, "resolutions": resolutions,
        "cancel": cancel is None}), encoding="utf-8")
    progress(0.0, "Loading   the face model...")
    progress(0.5, "Reading faces and poses: 1 of 2 new")
    if (folder / "slow").exists():
        time.sleep(60)
    if (folder / "boom").exists():
        raise RuntimeError("no detector")
    report = {"version": 1, "created": "2026-12-14 10:00:00", "count": 12, "warnings": ["w1", "w2"],
              "faces": {"available": True, "no_face": ["a"], "ambiguous": [], "too_small": ["b", "c"], "cut_off": [],
                        "size_share": {"bins": [0.0, 0.1, 0.17, 0.24, 0.34, 0.5, 1.0], "counts": [0, 0, 1, 4, 5, 1]},
                        "pose": {"frontal": 5, "three_quarter": 3, "profile": 1}},
              "framing": {"headshot": 6, "upper": 4, "full": 2, "unknown": 0, "files": {"a.png": "full"}},
              "unavailable": ["pose note"], "unreadable": ["x.png"], "stamps": {}}
    (folder / "check.json").write_text(json.dumps(report), encoding="utf-8")
    return report


def load_report(folder, exclude_dirs=None):
    p = Path(folder) / "check.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    data["stale"] = (Path(folder) / "changed").exists()
    return data
'''


def make_trainer(tmp_path: Path, datacheck: bool = True) -> bridge.TrainerInstall:
    root = tmp_path / "trainer"
    pkg = root / "rulztrainer"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "4.110.1"\n', encoding="utf-8")
    (pkg / "config.py").write_text("", encoding="utf-8")
    if datacheck:
        (pkg / "datacheck.py").write_text(STUB, encoding="utf-8")
    return bridge.TrainerInstall(root.resolve(), Path(sys.executable), "4.110.1")


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "photos"
    f.mkdir()
    return f


# ---- the helper and the bridge

def test_report_none_when_never_checked(tmp_path, folder):
    inst = make_trainer(tmp_path)
    assert bridge.dataset_check_report(inst, folder) == {"ok": True, "report": None}


def test_run_then_report_trimmed(tmp_path, folder):
    inst = make_trainer(tmp_path)
    seen = []
    answer = bridge.dataset_check_run(inst, folder, [1.0, 0.5], progress=lambda f, t: seen.append((f, t)))
    assert answer["ok"] is True
    rep = answer["report"]
    assert rep["count"] == 12 and rep["created"] == "2026-12-14 10:00:00" and rep["stale"] is False
    assert rep["framing"] == {"headshot": 6, "upper": 4, "full": 2, "unknown": 0}
    assert rep["faces"]["no_face"] == 1 and rep["faces"]["too_small"] == 2 and rep["faces"]["cut_off"] == 0
    assert rep["faces"]["size_share"]["counts"] == [0, 0, 1, 4, 5, 1]
    assert rep["warnings"] == ["w1", "w2"] and rep["unavailable"] == ["pose note"] and rep["unreadable"] == 1
    assert "files" not in rep["framing"] and "stamps" not in rep
    assert seen == [(0.0, "Loading the face model..."), (0.5, "Reading faces and poses: 1 of 2 new")]
    assert bridge.dataset_check_report(inst, folder) == {"ok": True, "report": rep}


def test_stale_report_is_flagged(tmp_path, folder):
    inst = make_trainer(tmp_path)
    bridge.dataset_check_run(inst, folder)
    (folder / "changed").write_text("", encoding="utf-8")
    assert bridge.dataset_check_report(inst, folder)["report"]["stale"] is True


def test_run_uses_cpu_models_folder_cwd_and_no_gpu(tmp_path, folder, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    inst = make_trainer(tmp_path)
    assert bridge.dataset_check_run(inst, folder, [0.5, 1.0])["ok"] is True
    echo = json.loads((folder / "echo.json").read_text(encoding="utf-8"))
    assert Path(echo["cwd"]).resolve() == inst.root
    assert echo["cuda"] == "-1" and echo["device"] == "cpu" and echo["models_dir"] == "models"
    assert echo["exclude_dirs"] is None and echo["resolutions"] == [0.5, 1.0]


def test_resolutions_default_none_and_junk_dropped(tmp_path, folder):
    inst = make_trainer(tmp_path)
    bridge.dataset_check_run(inst, folder, [float("nan"), -1, 0, "x", True])
    assert json.loads((folder / "echo.json").read_text(encoding="utf-8"))["resolutions"] is None
    assert bridge._resolution_args([1.0, 0.5, 1.0]) == ["--resolutions", "0.5,1"]


def test_old_trainer_without_datacheck(tmp_path, folder):
    inst = make_trainer(tmp_path, datacheck=False)
    for answer in (bridge.dataset_check_report(inst, folder), bridge.dataset_check_run(inst, folder)):
        assert answer["ok"] is False and "4.18.0 or newer" in answer["message"]


def test_missing_folder_and_failed_check(tmp_path, folder):
    inst = make_trainer(tmp_path)
    assert bridge.dataset_check_report(inst, tmp_path / "nope")["ok"] is False
    (folder / "boom").write_text("", encoding="utf-8")
    answer = bridge.dataset_check_run(inst, folder)
    assert answer["ok"] is False and "no detector" in answer["message"]


def test_cancel_kills_and_gives_no_report(tmp_path, folder):
    inst = make_trainer(tmp_path)
    (folder / "slow").write_text("", encoding="utf-8")
    seen = []
    started = time.monotonic()
    answer = bridge.dataset_check_run(inst, folder, progress=lambda f, t: seen.append(f),
                                      cancel=lambda: len(seen) >= 2)
    assert time.monotonic() - started < 30
    assert answer["ok"] is False and answer["cancelled"] is True and "report" not in answer
    assert not (folder / "check.json").exists()


def test_timeout_gives_message_not_report(tmp_path, folder):
    inst = make_trainer(tmp_path)
    (folder / "slow").write_text("", encoding="utf-8")
    answer = bridge.dataset_check_run(inst, folder, timeout=3)
    assert answer["ok"] is False and answer["timed_out"] is True and "report" not in answer


def test_start_failure_and_bad_callbacks(tmp_path, folder):
    inst = make_trainer(tmp_path)
    broken = bridge.TrainerInstall(inst.root, tmp_path / "no-python.exe", None)
    assert bridge.dataset_check_run(broken, folder)["ok"] is False

    def bad(*_):
        raise RuntimeError("ui gone")

    assert bridge.dataset_check_run(inst, folder, progress=bad, cancel=bad)["ok"] is True


# ---- the mapping

KNOWLEDGE = {"dataset_rules": [{"id": "few_closeups", "text": "close text"}, {"id": "one_framing", "text": "one text"},
                               {"id": "no_distant_shots", "text": "far text"}]}
BINS = [0.0, 0.10, 0.17, 0.24, 0.34, 0.50, 1.0]


def report(count=20, headshot=8, upper=6, full=6, unknown=0, counts=(1, 2, 3, 4, 5, 5), available=True, **extra):
    rep = {"count": count, "created": "now", "stale": False, "warnings": ["trainer says so"],
           "faces": {"available": available, "size_share": {"bins": BINS, "counts": list(counts)}},
           "framing": {"headshot": headshot, "upper": upper, "full": full, "unknown": unknown}}
    rep.update(extra)
    return rep


def ids(view):
    return [r.id for r in view.rules]


def test_no_report():
    view = framing.framing_view(None, KNOWLEDGE)
    assert view.has_report is False and view.rules == [] and view.warnings == []


def test_counts_shares_warnings_verbatim_and_stale():
    view = framing.framing_view(report(stale=True, unavailable=["note"]), KNOWLEDGE)
    assert view.has_report and view.stale and view.count == 20 and view.created == "now"
    assert view.framing == {"headshot": 8, "upper": 6, "full": 6, "unknown": 0}
    assert view.shares["headshot"] == pytest.approx(0.4)
    assert view.warnings == ["trainer says so"] and view.unavailable == ["note"]
    assert view.small_faces == 6 and view.measured_faces == 20 and ids(view) == []


def test_few_closeups_hit_and_miss():
    assert ids(framing.framing_view(report(headshot=1, upper=10, full=9), KNOWLEDGE)) == ["few_closeups"]
    assert ids(framing.framing_view(report(headshot=2, upper=10, full=8), KNOWLEDGE)) == []  # exactly 10%: no warning
    assert ids(framing.framing_view(report(count=9, headshot=0, upper=5, full=4), KNOWLEDGE)) == []  # under 10 photos
    assert ids(framing.framing_view(report(headshot=0, upper=0, full=0, unknown=20), KNOWLEDGE)) == []  # nothing framed


def test_one_framing_hit_and_miss():
    view = framing.framing_view(report(headshot=0, upper=20, full=0), KNOWLEDGE)
    assert "one_framing" in ids(view) and "waist-up" in view.rules[-1].why
    assert "one_framing" not in ids(framing.framing_view(report(headshot=0, upper=19, full=1), KNOWLEDGE))
    # unknown frames do not count against it, but there must be 10 known ones
    assert "one_framing" in ids(framing.framing_view(report(count=14, headshot=10, upper=0, full=0, unknown=4),
                                                     KNOWLEDGE))
    assert "one_framing" not in ids(framing.framing_view(report(count=14, headshot=0, upper=9, full=0, unknown=5),
                                                         KNOWLEDGE))


def test_no_distant_shots_hit_and_miss():
    hit = framing.framing_view(report(counts=(0, 0, 0, 5, 8, 7)), KNOWLEDGE)
    assert "no_distant_shots" in ids(hit) and hit.small_faces == 0
    assert "no_distant_shots" not in ids(framing.framing_view(report(counts=(0, 0, 1, 5, 8, 6)), KNOWLEDGE))
    assert "no_distant_shots" not in ids(framing.framing_view(report(counts=(0, 0, 0, 3, 3, 3)), KNOWLEDGE))  # < 10
    assert "no_distant_shots" not in ids(framing.framing_view(report(counts=(0, 0, 0, 5, 8, 7), available=False),
                                                              KNOWLEDGE))
    odd = report(counts=(0, 0, 0, 5, 8, 7))
    odd["faces"]["size_share"]["bins"] = [0.0, 0.5, 1.0]  # other bins than the trainer's: no judgement
    assert "no_distant_shots" not in ids(framing.framing_view(odd, KNOWLEDGE))


def test_rule_text_comes_from_the_knowledge_and_missing_text_is_skipped():
    view = framing.framing_view(report(headshot=0, upper=20, full=0, counts=(0, 0, 0, 5, 8, 7)), KNOWLEDGE)
    assert [(r.id, r.text) for r in view.rules] == [("few_closeups", "close text"), ("one_framing", "one text"),
                                                    ("no_distant_shots", "far text")]
    partial = {"dataset_rules": [{"id": "one_framing", "text": "one text"}]}
    assert ids(framing.framing_view(report(headshot=0, upper=20, full=0), partial)) == ["one_framing"]
    assert framing.framing_view(report(headshot=0, upper=20, full=0), {}).rules == []


def test_real_knowledge_has_the_three_rules():
    from rulz_optimizer.knowledge import load
    kb = load(Path(__file__).resolve().parents[1] / "knowledge")
    view = framing.framing_view(report(headshot=0, upper=20, full=0, counts=(0, 0, 0, 5, 8, 7)), kb)
    assert ids(view) == ["few_closeups", "one_framing", "no_distant_shots"]


@pytest.mark.skipif(not REAL_DATACHECK.is_file(), reason="the trainer is not next to this app")
def test_constants_match_the_trainers_datacheck():
    text = REAL_DATACHECK.read_text(encoding="utf-8")

    def const(name):
        return eval(re.search(rf"^{name} = (.+?)(?:\s+#.*)?$", text, re.M).group(1))

    assert const("SPREAD_MIN_PHOTOS") == framing.SPREAD_MIN_PHOTOS
    assert const("FRAME_MIN_SHARE") == framing.FRAME_MIN_SHARE
    assert const("SIZE_EDGES") == framing.SIZE_EDGES
    assert const("VERSION") == 1


@pytest.mark.skipif(not REAL_DATACHECK.is_file(), reason="the trainer is not next to this app")
def test_trimmed_keys_exist_in_the_trainers_report():
    text = REAL_DATACHECK.read_text(encoding="utf-8")
    for key in ('"framing": framing', '"size_share": size_share_bins(shares)', 'report["warnings"] =', '"unreadable":',
                '"unavailable":', '"created":'):
        assert key in text
