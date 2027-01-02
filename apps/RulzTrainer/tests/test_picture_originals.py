"""A .jfif or .jpe beside a picture of the same name is that picture's original. Before 5.29.0 the Trainer did not read
the two types, so people saved such a file as JPG and left it where it was. Read as a picture of its own, the photo
trains twice, an edit pair has two control pictures and a regularisation picture has no caption: the last two stop a
run that worked. So a folder with such originals trains what it trained without them; a lone one is a picture."""
import json
import logging
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import datacheck, facesim, jobs_test, lookfilter, pictures, runreport, score_folders  # noqa: E402
from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import testmeasures  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_app_datasets import World  # noqa: E402

BLUE = (10, 20, 200)


def pic(path: Path, caption: str | None = "a red car", color=(200, 80, 40)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = {".png": "PNG", ".webp": "WEBP", ".bmp": "BMP"}.get(path.suffix.lower(), "JPEG")
    Image.new("RGB", (64, 64), color).save(path, kind)
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    return path


def original(path: Path) -> Path:
    return pic(path, None, BLUE)


def config(folder, **kw) -> TrainConfig:
    return TrainConfig(dataset_dir=str(folder), **{"trigger_word": "ohwx", "min_bucket_side": 64, **kw})


def edit_config(folder) -> TrainConfig:
    return TrainConfig(model_arch="fibo2", datasets=[{"path": str(folder), "control_dir": "control"}],
                       trigger_word="ohwx", min_bucket_side=64)


def names(files) -> list[str]:
    return [Path(p).name for p in files]


def plain_set(ds: Path) -> TrainConfig:
    for n in ("a.jpg", "b.jpeg", "c.png", "d.webp", "e.bmp", "sub/a.jpg"):
        pic(ds / n, f"a car in {n}")
    for n in ("a.jfif", "b.JPE", "c.jfif", "d.jpe", "e.JFIF", "sub/a.jfif"):
        original(ds / n)
    return config(ds, flip_augment=True, resolutions=[0.25, 0.5])


def edit_set(ds: Path) -> TrainConfig:
    for n in ("a.jpg", "b.png", "sub/a.jpg"):
        pic(ds / n, "make it red"), pic(ds / "control" / n, None)
    for n in ("a.jfif", "control/a.jfif", "control/b.jpe", "control/sub/a.JPE"):  # (a's target has one as well)
        original(ds / n)
    return edit_config(ds)


def reg_set(ds: Path) -> TrainConfig:
    for n in ("r1.jpg", "r2.png", "sub/r1.jpg"):
        pic(ds / n, f"a woman, {n}")
    for n in ("r1.jfif", "r2.jpe", "sub/r1.JFIF"):
        original(ds / n)
    return config(pic(ds.parent / "train" / "a.jpg").parent, reg_dir=str(ds))


# ---------------------------------------------------------------- the run

@pytest.mark.parametrize("build, scan", [(plain_set, D.scan_dataset), (edit_set, D.scan_dataset), (reg_set, D.scan_reg)])
def test_a_folder_with_originals_trains_what_it_trained_without_them(tmp_path, caplog, build, scan):
    ds = tmp_path / "set"
    cfg = build(ds)
    beside = sorted(p for p in ds.rglob("*") if p.suffix.lower() in (".jfif", ".jpe"))
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        items = scan(cfg)
        lines = [r.getMessage() for r in caplog.records]
        assert webui.start_warnings(cfg) == []
    told = [t for t in lines if "as the original" in t]
    assert len(told) == 1 and str(ds) in told[0] and f"{len(beside)} .jfif or .jpe files are left out" in told[0], lines
    assert not any("shared by" in t for t in lines)
    for p in beside:
        p.unlink()  # (5.27.0 did not read them)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert scan(cfg) == items and items  # (the same pictures, captions, control pictures and cache files)
    assert not any("as the original" in r.getMessage() for r in caplog.records)


def test_a_lone_one_is_a_picture(tmp_path):
    ds = tmp_path / "set"
    pic(ds / "a.jpg"), pic(ds / "b.jfif", "a blue car"), pic(ds / "c.jpe", "a van")
    pic(ds / "other" / "a.jfif", "a bus")  # (another folder: another picture)
    assert names(it.image for it in D.scan_dataset(config(ds))) == ["a.jpg", "b.jfif", "c.jpe", "a.jfif"]
    assert names(it.image for it in D.scan_reg(config(ds, reg_dir=str(ds), trigger_word=""))) \
        == ["a.jpg", "b.jfif", "c.jpe", "a.jfif"]
    pic(ds / "control" / "b.jfif", None), pic(ds / "control" / "a.jpe", None)
    pic(ds / "control" / "c.png", None), pic(ds / "control" / "other" / "a.jpg", None)
    assert names(it.ref for it in D.scan_dataset(edit_config(ds))) == ["a.jpe", "b.jfif", "c.png", "a.jpg"]


def test_a_folder_or_a_dead_link_named_like_a_picture_has_no_original(tmp_path):
    ds = tmp_path / "set"
    pic(ds / "a.jfif"), (ds / "a.jpg").mkdir()
    assert names(it.image for it in D.scan_dataset(config(ds))) == ["a.jfif"]
    assert names(webui.list_dataset_images(str(ds))) == ["a.jfif"]


# ---------------------------------------------------------------- before the start

def test_a_regularisation_picture_that_is_new_and_has_no_caption_is_named_before_the_run(tmp_path):
    train, reg = pic(tmp_path / "train" / "a.jpg").parent, tmp_path / "others"
    pic(reg / "r1.jpg", "a woman"), original(reg / "r1.jfif")
    cfg = config(train, reg_dir=str(reg))
    assert webui.start_warnings(cfg) == [] and len(D.scan_reg(cfg)) == 1
    original(reg / "r2.jfif"), original(reg / "r3.JPE"), pic(reg / "r4.jfif", "a man")
    (reg / "r3.txt").write_text(" \n", encoding="utf-8")  # (blank is no caption either)
    line, = webui.start_warnings(cfg)
    assert line.startswith("others: 2 .jfif or .jpe pictures have no caption") and "r2.jfif, r3.JPE" in line
    assert "r1.jfif" not in line and "r4" not in line and "reg_caption" in line
    issues = [i for i in webui.train_summary(cfg, 1)["issues"] if "r2.jfif" in i["message"]]
    assert [i["level"] for i in issues] == ["warning"]
    with pytest.raises(ValueError, match=r"2 regularisation picture.*r2\.jfif, r3\.JPE"):  # (what it warns of)
        D.scan_reg(cfg)
    cfg.reg_caption = "a person"
    assert webui.start_warnings(cfg) == [] and len(D.scan_reg(cfg)) == 4


def test_an_edit_picture_that_is_new_and_has_no_control_picture_is_named_before_the_run(tmp_path):
    ds = tmp_path / "set"
    cfg = edit_set(ds)
    assert webui.start_warnings(cfg) == []
    pic(ds / "n.jfif", "make it blue"), pic(ds / "m.png", "make it blue")
    line, = webui.start_warnings(cfg)  # (m.png stopped the run in every version)
    assert line.startswith("set: 1 .jfif or .jpe picture has no control picture") and "n.jfif" in line
    assert "a.jfif" not in line and "m.png" not in line
    with pytest.raises(ValueError, match=r"2 target picture.*m\.png.*n\.jfif"):
        D.scan_dataset(cfg)
    pic(ds / "control" / "n.jpe", None), pic(ds / "control" / "m.png", None)
    assert webui.start_warnings(cfg) == [] and len(D.scan_dataset(cfg)) == 5


def test_the_regularisation_warning_reads_the_caption_the_model_reads(tmp_path):
    train, reg = pic(tmp_path / "train" / "a.jpg").parent, tmp_path / "others"
    pic(reg / "r1.jfif", None)
    (reg / "r1.json").write_text('{"short_description": "a woman"}', encoding="utf-8")
    fibo = TrainConfig(model_arch="fibo2", dataset_dir=str(train), reg_dir=str(reg), trigger_word="ohwx",
                       min_bucket_side=64)
    assert not [w for w in webui.start_warnings(fibo) if "no caption" in w] and len(D.scan_reg(fibo)) == 1
    assert [w for w in webui.start_warnings(config(train, reg_dir=str(reg))) if "r1.jfif" in w]
    (reg / "r1.json").write_text("{}", encoding="utf-8")
    assert [w for w in webui.start_warnings(fibo) if "r1.jfif" in w]


def test_no_word_about_a_caption_they_do_not_share(tmp_path, caplog):
    ds = tmp_path / "set"
    pic(ds / "x.jpg"), original(ds / "x.jfif")
    cfg = config(ds, reg_dir=str(ds), reg_caption="a car")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        D.scan_dataset(cfg), D.scan_reg(cfg)
    texts = [r.getMessage() for r in caplog.records] + webui.start_warnings(cfg)
    assert not [t for t in texts if "shared by" in t]
    assert pictures.shared_caption_note(datacheck.list_images(ds), datacheck.caption_of) == ""
    pic(ds / "x.png")  # (x.jpg and x.png are two pictures, as before, and x.jfif is not a third)
    assert [t for t in webui.start_warnings(cfg) if "x.txt (x.jpg, x.png)" in t]


# ---------------------------------------------------------------- every other list of pictures

def test_every_list_and_count_leaves_them_out(tmp_path, monkeypatch):
    ds = tmp_path / "set"
    pic(ds / "a.jpg"), pic(ds / "b.png"), pic(ds / "c.jfif")
    original(ds / "a.jfif"), original(ds / "b.JPE")
    found = ["a.jpg", "b.png", "c.jfif"]
    assert sorted(names(score_folders.picture_files(ds))) == found  # (first: the cards make thumbnails)
    assert names(webui.list_dataset_images(str(ds))) == found
    assert webui.dataset_counts([str(ds)]) == {str(ds): (3, 3)}
    assert webui.dataset_cards_counts([str(ds)])[0][0]["images"] == 3
    assert webui.dataset_summary(str(ds))["images"] == 3
    assert names(webui._ds_media(ds)[0]) == found and webui.dataset_left_out(ds) == ""
    assert names(datacheck.list_images(ds)) == found
    assert names(facesim.expand_refs([str(ds)])) == found
    assert names(facesim.expand_refs([str(ds / "a.jfif")])) == ["a.jfif"]  # (picked by name: that file)
    assert names(runreport.dataset_images(ROOT, {"datasets": [{"path": str(ds)}]})) == found
    assert names(jobs_test.pictures([str(ds)])) == found
    assert names(testmeasures.photo_set({"dataset_dir": str(ds)}, ROOT)["photos"]) == found
    monkeypatch.chdir(tmp_path)
    w = World(tmp_path, monkeypatch)
    shutil.copytree(ds, w.root / "anna")
    body = w.call("GET", f"/datasets/{w.ident(w.root / 'anna')}/pictures?offset=0&limit=24").json()
    assert body["total"] == 3 and [p["name"] for p in body["pictures"]] == found and "left_out" not in body


def test_the_edit_pairs_are_counted_as_they_train(tmp_path):
    ds = tmp_path / "set"
    edit_set(ds)
    info = webui.dataset_edit_pairs(ds, "control")
    assert info["pairs"] == info["total"] == 3 and not info["missing"] and not info["duplicates"]
    assert webui.unset_control_count(ds) == 3


def test_a_copy_and_an_upload_keep_the_file(tmp_path):
    ds, dest = tmp_path / "set", tmp_path / "copy"
    pic(ds / "a.jpg"), original(ds / "a.jfif")
    webui.copy_into_dataset(ds, dest)
    assert sorted(names(dest.iterdir())) == ["a.jfif", "a.jpg", "a.txt"]
    assert webui.upload_target(dest, "a.jfif") == dest / "a.jfif"
    assert webui.dataset_counts([str(dest)]) == {str(dest): (1, 1)}


def test_a_check_report_of_before_is_still_current(tmp_path):
    """5.27.0 made it from the pictures it read: the originals, there all along, are no change."""
    ds = tmp_path / "set"
    a = pic(ds / "a.jpg")
    original(ds / "a.jfif")
    assert not datacheck.is_stale({"stamps": {"a.jpg": datacheck.stamp_of(a)}}, ds)


# ---------------------------------------------------------------- set aside and back

def tree(ds: Path) -> list[str]:
    return sorted(p.relative_to(ds).as_posix() for p in ds.rglob("*") if p.is_file() and ".rulz_cache" not in p.parts)


@pytest.mark.parametrize("whole", [False, True])
def test_the_original_is_set_aside_with_its_picture_and_comes_back(tmp_path, whole):
    """Left behind, it would be a lone .jfif: the photo that was taken out would train on."""
    ds = tmp_path / "set"
    pic(ds / "a.jpg"), pic(ds / "sub" / "x.jpg"), original(ds / "sub" / "x.jfif"), original(ds / "sub" / "x.JPE")
    before = tree(ds)
    moved, errors = lookfilter.move_out(ds, [str(ds / "sub" / "x.jpg")], whole=whole)
    assert names(moved) == ["x.jpg"] and not errors
    assert tree(ds) == ["a.jpg", "a.txt"] + [f"excluded_by_look/sub/x.{e}" for e in ("JPE", "jfif", "jpg", "txt")]
    assert names(lookfilter.excluded_images(ds)) == ["x.jpg"]  # (one picture set aside, not three)
    assert names(it.image for it in D.scan_dataset(config(ds))) == ["a.jpg"]
    back, errors = lookfilter.move_back(ds, names=["sub/x.jpg"] if whole else None)
    assert names(back) == ["x.jpg"] and not errors and tree(ds) == before


def test_the_original_stays_with_the_picture_that_stays(tmp_path):
    ds = tmp_path / "set"
    pic(ds / "x.jpg"), pic(ds / "x.png"), original(ds / "x.jfif")
    moved, errors = lookfilter.move_out(ds, [str(ds / "x.jpg")])
    assert len(moved) == 1 and not errors
    assert tree(ds) == ["excluded_by_look/x.jpg", "excluded_by_look/x.txt", "x.jfif", "x.png", "x.txt"]
    moved, errors = lookfilter.move_out(ds, [str(ds / "x.png")])
    assert len(moved) == 1 and not errors
    assert tree(ds) == [f"excluded_by_look/x.{e}" for e in ("jfif", "jpg", "png", "txt")]


def test_an_original_never_lands_on_another_file(tmp_path):
    ds = tmp_path / "set"
    pic(ds / "x.jpg"), original(ds / "x.jfif")
    there = pic(ds / "excluded_by_look" / "x.jfif", None, (1, 2, 3)).read_bytes()  # another photo of that name
    moved, errors = lookfilter.move_out(ds, [str(ds / "x.jpg")], whole=True)
    assert len(moved) == 1 and not errors
    assert (ds / "excluded_by_look" / "x.jfif").read_bytes() == there
    assert tree(ds) == [f"excluded_by_look/{n}" for n in ("x.jfif", "x_2.jfif", "x_2.jpg", "x_2.txt")]
    lookfilter.move_back(ds, names=["x_2.jpg"])
    assert tree(ds) == ["excluded_by_look/x.jfif", "x.jfif", "x.jpg", "x.txt"]


def test_an_original_that_cannot_go_along_is_said_and_one_set_aside_alone_stays(tmp_path, monkeypatch):
    ds = tmp_path / "set"
    pic(ds / "x.jpg"), original(ds / "x.jfif")
    real, before = lookfilter._rename, tree(ds)

    def locked(src, target):
        if Path(src).suffix == ".jfif" and "excluded_by_look" in Path(target).parts:
            raise PermissionError(13, "in use")
        real(src, target)

    monkeypatch.setattr(lookfilter, "_rename", locked)
    moved, errors = lookfilter.move_out(ds, [str(ds / "x.jpg")], whole=True)
    assert not moved and len(errors) == 1 and "x.jfif" in errors[0] and tree(ds) == before
    moved, errors = lookfilter.move_out(ds, [str(ds / "x.jpg")])
    assert len(moved) == 1 and "x.jfif" in errors[0]
    assert tree(ds) == ["excluded_by_look/x.jpg", "excluded_by_look/x.txt", "x.jfif"]


def test_a_picture_set_aside_by_an_older_version_comes_back_under_its_own_name(tmp_path):
    ds = tmp_path / "set"
    original(ds / "x.jfif"), pic(ds / "excluded_by_look" / "x.jpg")  # (5.27.0 left the original where it was)
    back, errors = lookfilter.move_back(ds)
    assert names(back) == ["x.jpg"] and not errors and tree(ds) == ["x.jfif", "x.jpg", "x.txt"]


def test_fizgig_scores_stay_with_the_picture(tmp_path):
    ds = tmp_path / "set"
    for n in ("a", "b"):
        pic(ds / f"{n}.jpg"), original(ds / f"{n}.jfif")
    (ds / lookfilter.FIZGIG_FILE).write_text(json.dumps({"scores": {"a": 0.5, "b": 0.1}, "cutoff": 0.3}),
                                             encoding="utf-8")
    assert names(lookfilter.load_scores(ds)["scores"]) == ["a.jpg", "b.jpg"]
