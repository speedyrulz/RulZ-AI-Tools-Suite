"""Audit of 2026-12-27: the run report and the likeness spreadsheet of a resumed run, the dataset zip's fetches after a
break, the model card's privacy scan, the test's suggestion, the history's list and the folder scoring's files."""
import getpass
import json
import os
import re
import time
import types
import zipfile
from pathlib import Path

import pytest

from rulztrainer import hfzip, history, likeness_export, modelcard, score_folders
from rulztrainer import testmeasures as TM

from test_hfzip import FakeHub, home  # noqa: F401
from test_modelcard import _opts, job  # noqa: F401

LINK = "https://huggingface.co/datasets/me/sets/resolve/main/anna.zip"


# ---------------------------------------------------------------- the run report


def report(tmp_path, **kw):
    pytest.importorskip("matplotlib")
    from test_runreport import _job

    from rulztrainer import runreport as R

    return R, _job(tmp_path, maps=False, dataset=False, probes=False, **kw)


def drawn(R, chart, run):
    fig, ax = R._mpl().subplots()
    chart(ax, run)
    lines = {line.get_label(): (list(line.get_xdata()), list(line.get_ydata())) for line in ax.get_lines()}
    R._mpl().close(fig)
    return lines


def test_the_report_shows_the_warnings_of_every_part_of_the_run(tmp_path):
    R, folder = report(tmp_path)
    for n, (name, line) in enumerate((("train_segment2.log", "10:00:00 WARNING first"),
                                      ("train_oom1.log", "10:00:00 ERROR out of memory at step 5"),
                                      ("train_segment10.log", "10:00:00 WARNING third"),
                                      ("train_notes.log", "10:00:00 WARNING not a log of the run"))):
        (folder / name).write_text(line + "\n", encoding="utf-8")
        os.utime(folder / name, (1_700_000_000 + n, 1_700_000_000 + n))
    assert R.load(folder).notes == [("WARNING", "first"), ("ERROR", "out of memory at step 5"), ("WARNING", "third"),
                                    ("WARNING", "Near-duplicate check: 2 pair(s)"), ("ERROR", "something went sideways")]


@pytest.mark.parametrize("status, first, last", [
    ({"step": 3000, "losses": [0.1] * 2000}, 1001, 3000),  # status.json keeps the latest 2000
    ({"step": 2000, "losses": [0.1] * 500}, 1501, 2000),  # resumed at 1500: the list starts again
    ({"step": 2000, "losses": [0.1, None, 0.1]}, 1998, 2000),
    # a race's status step counts every configuration's steps
    ({"step": 900, "race_step": 300, "race": {"names": ["a", "b", "c"]}, "losses": [0.1] * 300}, 1, 300)])
def test_the_losses_are_drawn_at_their_own_steps(tmp_path, status, first, last):
    R, folder = report(tmp_path)
    run = R.load(folder)
    run.status = status
    xs = next(iter(drawn(R, R.loss_chart, run).values()))[0]
    assert (xs[0], xs[-1]) == (first, last)


def test_the_steps_of_the_reward_stage_have_no_loss(tmp_path):
    R, folder = report(tmp_path)
    run = R.load(folder)
    run.cfg = {**run.cfg, "reward_steps": 50}
    run.status = {"step": 340, "total": 350, "rewards": [[301, 50.0], [340, 60.0]], "losses": [0.1] * 300}
    xs = next(iter(drawn(R, R.loss_chart, run).values()))[0]
    assert (xs[0], xs[-1]) == (1, 300)


def resumed():
    """Probes to 2000, then carried on from the state of 1000: the later ones are the run."""
    steps, scores = [0, 500, 1000, 1500, 2000, 1000, 1500], [20.0, 60.0, 70.0, 90.0, 95.0, 71.0, 72.0]
    return [{"step": s, "face": v, "body": None, "combined_ema": v, "images": [f"step{s:06d}_face_{i}.png"]}
            for i, (s, v) in enumerate(zip(steps, scores))]


def test_a_resumed_run_s_likeness_chart_leaves_the_abandoned_part_out(tmp_path):
    R, folder = report(tmp_path)
    (folder / "likeness.jsonl").write_text("\n".join(map(json.dumps, resumed())), encoding="utf-8")
    assert drawn(R, R.likeness_chart, R.load(folder))["Combined"] == ([0, 500, 1000, 1500], [20.0, 60.0, 71.0, 72.0])


def test_a_resumed_run_s_spreadsheet_has_every_step_once(tmp_path):
    pytest.importorskip("openpyxl")
    (tmp_path / "likeness.jsonl").write_text("\n".join(map(json.dumps, resumed())), encoding="utf-8")
    sheet = likeness_export.build_workbook(tmp_path)["Raw probe scores"]
    assert [(r[0].value, r[1].value) for r in sheet.iter_rows(min_row=2)] == [
        (0, 20.0), (500, 60.0), (1000, 71.0), (1500, 72.0)]


def test_the_configurations_of_a_race_count_their_own_steps():
    rows = [{"step": s, "racer": r} for s in (0, 100, 200) for r in "ab"]
    assert history.kept_probes(rows, lambda rec: rec["racer"]) == rows
    again = [{"step": 100, "racer": "a"}]
    assert history.kept_probes(rows + again, lambda rec: rec["racer"]) == [
        rows[0], rows[1], rows[3], rows[5], again[0]]


def test_long_settings_stay_inside_their_card(tmp_path, monkeypatch):
    R, folder = report(tmp_path)
    settings = [(f"setting {i}", "a long value " * 20) for i in range(70)]
    monkeypatch.setattr(R, "changed_settings", lambda cfg: settings)
    cards, text, seen, over = {}, R.Page.text, [], []
    card = R.Page.card

    def card_spy(self, x, y, w, h, title=""):
        cards[id(self)] = y + h
        return card(self, x, y, w, h, title)

    def spy(self, x, y, s, *a, **kw):
        if str(s).startswith("setting "):
            seen.append(s)
            if y + 0.2 * 1.78 > cards[id(self)] or cards[id(self)] > R.A4[1] - 0.3:  # (0.3: the footer)
                over.append((s, y))
        return text(self, x, y, s, *a, **kw)

    monkeypatch.setattr(R.Page, "card", card_spy)
    monkeypatch.setattr(R.Page, "text", spy)
    R.pdf(R.load(folder), tmp_path / "r.pdf")
    assert seen == [k for k, _ in settings] and over == []


# ---------------------------------------------------------------- dataset zips from Hugging Face


@pytest.fixture
def anna(tmp_path, home, monkeypatch):  # noqa: F811
    z = tmp_path / "anna.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.png", b"x" * 1000)
    body = z.read_bytes()
    monkeypatch.setattr(hfzip, "OPENER", FakeHub({"anna.zip": body}))
    hfzip.add_source(LINK, "anna", "", root=home)
    return types.SimpleNamespace(root=home, body=body, incoming=home / hfzip.INCOMING)


def test_a_broken_download_goes_on_when_the_rest_fits(anna, monkeypatch):
    import hashlib

    size = len(anna.body)
    part = anna.incoming / f"dl-{hashlib.sha256(anna.body).hexdigest()[:16]}.zip.part"
    free = types.SimpleNamespace(free=hfzip.DISK_MARGIN + size + 10)  # the unpacked copy and ten bytes
    monkeypatch.setattr(hfzip.shutil, "disk_usage", lambda p: free)
    monkeypatch.setattr(hfzip, "_fetch_zip", lambda *a: "went on")
    with pytest.raises(ValueError, match="not enough disk"):
        hfzip.fetch_here("anna", anna.root)
    part.write_bytes(anna.body[:-20])
    with pytest.raises(ValueError, match="not enough disk.* more"):
        hfzip.fetch_here("anna", anna.root)
    part.write_bytes(anna.body[:-10])
    assert hfzip.fetch_here("anna", anna.root) == "went on"


def stage(anna, name):
    (anna.incoming / name).mkdir(parents=True)
    (anna.incoming / name / "old.png").write_bytes(b"old")
    return anna.incoming / name


def test_a_fetch_clears_what_a_closed_app_left_of_that_dataset_only(anna):
    gone = [stage(anna, n) for n in ("anna-6723f42f", "anna-82efd4d4.raw")]
    kept = [stage(anna, n) for n in ("anna-2-6723f42f", "anna-old-stuff", "bella-6723f42f")]
    hfzip.fetch_here("anna", anna.root)
    assert (anna.root / "anna" / "a.png").is_file()
    assert not any(p.exists() for p in gone) and all(p.is_dir() for p in kept)
    aside = stage(anna, "anna-old-0123abcd")  # closed while the replaced one was being removed
    hfzip.fetch_here("anna", anna.root)
    assert not aside.exists() and (anna.root / "anna" / "a.png").is_file()


def test_a_dataset_that_was_moved_aside_when_the_app_closed_comes_back(anna):
    hfzip._update(anna.root, "anna", unzipped={"sha256": "0" * 64, "digest": "d"})
    stage(anna, "anna-old-0123abcd")
    hfzip._tidy("anna", anna.root)
    assert (anna.root / "anna" / "old.png").is_file() and list(anna.incoming.iterdir()) == []


def test_what_a_removed_source_left_does_not_stop_the_fetch_of_the_same_name(anna):
    left = stage(anna, "anna-old-0123abcd")
    hfzip.fetch_here("anna", anna.root)
    assert (anna.root / "anna" / "a.png").is_file() and left.is_dir()


def test_a_dataset_named_like_a_copy_moved_aside_is_left_alone(anna):
    hfzip.add_source(LINK, "anna-old", "", root=anna.root)
    for name in ("anna", "anna-old"):
        hfzip._update(anna.root, name, unzipped={"sha256": "0" * 64, "digest": "d"})
    folder = stage(anna, "anna-old-0123abcd")  # "anna" moved aside, or "anna-old" half unpacked: not known
    hfzip._tidy("anna", anna.root)
    hfzip._tidy("anna-old", anna.root)
    assert folder.is_dir() and not (anna.root / "anna").exists()


# ---------------------------------------------------------------- the model card


@pytest.mark.parametrize("user", ["max", "Seed", "RulZ"])
def test_a_user_name_that_is_a_word_of_every_card_does_not_stop_it(job, monkeypatch, user):  # noqa: F811
    monkeypatch.setattr(getpass, "getuser", lambda: user)
    card = modelcard.write_card(job, _opts(job))
    assert "| Max steps | 3000 |" in (card / "README.md").read_text(encoding="utf-8")
    assert modelcard.read_header(card / "z-image-lora.safetensors")["modelspec.architecture"] == "Z-Image"
    for said in (f"A photo of {user}.", f"{user} steps outside", f"by {user}, Z-Image"):
        with pytest.raises(modelcard.CardError, match="user name"):
            modelcard.write_card(job, _opts(job, description=said))
    with pytest.raises(modelcard.CardError, match="user name"):
        modelcard.write_card(job, _opts(job, trigger_word=user))


def test_a_folder_named_after_the_model_does_not_stop_the_card(tmp_path):
    folder = tmp_path / "Klein" / "output" / "zq_01"
    folder.mkdir(parents=True)
    sc = modelcard._Scanner(folder)
    for own in ("# FLUX.2 Klein 9B LoRA", "flux-2-klein-9b-lora.safetensors", "https://huggingface.co/x/FLUX.2-klein-9B",
                "Base model: Flux.2 Klein 9B"):
        assert not [m for _, m in sc.hits(own) if "Klein" in m], own
    for leak in ("Klein", "from the Klein set", "FLUX.2 Klein 9B, Klein", "klein_photos"):
        assert [m for _, m in sc.hits(leak) if "Klein" in m], leak


def test_the_card_s_own_labels_are_the_ones_its_table_writes():
    header = {k: "7" for k in ("ss_network_dim", "ss_network_alpha", "ss_optimizer", "ss_learning_rate",
                               "ss_lr_scheduler", "ss_steps", "ss_max_train_steps", "ss_batch_size_per_device",
                               "ss_gradient_accumulation_steps", "ss_resolution", "ss_seed", "rulztrainer_ema")}
    assert tuple(k for k, _ in modelcard._settings_rows(header, {}))[1:] == modelcard._ROW_LABELS


# ---------------------------------------------------------------- Test LoRAs' suggestion


def suggest(columns, full=8):
    cells = [{"contestant": "c1", "strength": c["strength"], "prompt": i} for c in columns for i in range(full)]
    return TM.suggest(cells, [{"contestant": "c1", "framing": None, "soft": False, "copied": 0, **c} for c in columns],
                      ["c1"], full)


def test_a_strength_that_lost_most_faces_is_not_suggested():
    good = {"strength": 0.8, "combined": 71.0, "n": 8}
    got = suggest([good, {"strength": 1.4, "combined": 80.0, "n": 1}])
    assert got["strength"] == 0.8 and "only 1 of 8 pictures got a score" in got["why"]
    assert suggest([good, {"strength": 1.4, "combined": 80.0, "n": 6}])["strength"] == 1.4  # (one or two missed: fine)
    # a prompt that shows no face in any column holds none back
    assert suggest([{**good, "n": 4}, {"strength": 1.4, "combined": 80.0, "n": 4}])["strength"] == 1.4
    none = suggest([{**good, "soft": True}, {"strength": 1.4, "combined": 80.0, "n": 1}])
    assert none["contestant"] is None and "without a score" in none["why"]


# ---------------------------------------------------------------- the history's list, the folder scoring


def test_only_the_runs_that_changed_are_read_again(tmp_path, monkeypatch):
    def write(name, label, age=60):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"id": name, "identity": {}, "probes": {}, "label": label}), encoding="utf-8")
        os.utime(path, (time.time() - age,) * 2)

    for name in "abc":
        write(name, "old")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    os.utime(tmp_path / "broken.json", (time.time() - 60,) * 2)
    read, real = [], history._read_run
    monkeypatch.setattr(history, "_read_run", lambda p: (read.append(p.stem), real(p))[1])

    def labels():
        read.clear()
        return {r["id"]: r["label"] for r in history.list_runs(tmp_path)}

    assert labels() == {"a": "old", "b": "old", "c": "old"} and len(read) == 4
    assert labels() == {"a": "old", "b": "old", "c": "old"} and read == []
    write("b", "new", age=50)
    (tmp_path / "c.json").unlink()
    assert labels() == {"a": "old", "b": "new"} and read == ["b"]
    history.list_runs(tmp_path)[0]["label"] = "a caller's own"
    assert labels() == {"a": "old", "b": "new"}
    write("a", "now", age=0)  # just written: another write could share its time stamp
    labels()
    assert labels()["a"] == "now" and read == ["a"]


def test_a_workbook_that_is_open_in_excel_does_not_lose_the_scores(tmp_path, monkeypatch):
    class Locked:
        def save(self, path):
            raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(score_folders, "build_workbook", lambda *a: Locked())
    out = tmp_path / "runs.xlsx"
    out.write_bytes(b"the one that is open")
    with pytest.raises(PermissionError, match=re.escape("runs.json")):
        score_folders.export({"pictures": [1]}, out)
    assert json.loads((tmp_path / "runs.json").read_text(encoding="utf-8")) == {"pictures": [1]}
    assert out.read_bytes() == b"the one that is open"
    assert sorted(p.name for p in Path(tmp_path).iterdir()) == ["runs.json", "runs.xlsx"]
