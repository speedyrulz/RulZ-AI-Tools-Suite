"""Picture types: one list for the whole Trainer (pictures.IMAGE_EXTS), with .jfif and .jpe read as the JPEGs they are,
and a word about the picture types nothing here reads (.heic, .tif, .gif, .jxl ...). A folder of 25 JPEGs and 15 iPhone
.heic photos used to train on 25 pictures with nothing said about the others: not in the log, not before the start,
not on the dataset page."""
import logging
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import datacheck, facesim, ignoremask, jobs_test, lookfilter, runreport, score_folders  # noqa: E402
from rulztrainer import dataset as D  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_app_datasets import World  # noqa: E402
from test_train_helpers_routes import World as HelperWorld, finished  # noqa: E402

JPEG_NAMES = ("a.jpg", "b.jpeg", "c.jfif", "d.JPE")


def pic(path: Path, caption: str | None = "a red car", color=(200, 80, 40), size=(64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "PNG" if path.suffix.lower() == ".png" else "JPEG")
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    return path


def raw(path: Path) -> Path:
    """A file of a type nothing here reads (what is in it does not matter: it is never opened)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not read")
    return path


def config(folder, **kw) -> TrainConfig:
    return TrainConfig(dataset_dir=str(folder), trigger_word="ohwx", **{"min_bucket_side": 64, **kw})


def names(files) -> list[str]:
    return [Path(p).name for p in files]


def said(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "left out" in r.getMessage()]


@pytest.fixture
def mixed(tmp_path) -> Path:
    """Four JPEGs under every name a JPEG has, a PNG, and four pictures nothing here reads."""
    ds = tmp_path / "photos"
    for n in (*JPEG_NAMES, "e.png"):
        pic(ds / n)
    for n in ("f.heic", "g.HEIC", "sub/h.tif", "i.gif", "j.jxl"):
        raw(ds / n)
    raw(ds / "notes.docx")
    raw(ds / ".thumbnails" / "k.heic")  # (hidden, and set aside: neither would ever train)
    raw(ds / "excluded_by_look" / "l.tif")
    return ds


# ---------------------------------------------------------------- the run

def test_the_run_trains_every_jpeg_and_says_what_it_leaves_out(mixed, caplog):
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        items = D.scan_dataset(config(mixed))
    assert names(it.image for it in items) == [*JPEG_NAMES, "e.png"]
    assert all("red car" in it.caption for it in items)
    lines = said(caplog)
    assert len(lines) == 1, lines  # one line for the dataset, not one per file
    assert str(mixed) in lines[0] and "5 pictures are left out" in lines[0]
    assert "2 .heic, 1 .gif, 1 .jxl, 1 .tif" in lines[0] and "f.heic" in lines[0] and "h.tif" in lines[0]
    assert "docx" not in lines[0] and "k.heic" not in lines[0] and "l.tif" not in lines[0]


def test_the_regularisation_folder_does_the_same(tmp_path, mixed, caplog):
    train = pic(tmp_path / "train" / "a.png").parent
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        items = D.scan_reg(config(train, reg_dir=str(mixed)))
    assert names(it.image for it in items) == [*JPEG_NAMES, "e.png"]
    assert len(said(caplog)) == 1 and "5 pictures are left out" in said(caplog)[0]


def test_a_dataset_without_such_files_says_nothing(tmp_path, caplog):
    ds = tmp_path / "plain"
    for n in ("a.png", "b.jpg"):
        pic(ds / n)
    raw(ds / "notes.docx")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert names(it.image for it in D.scan_dataset(config(ds, reg_dir=str(ds)))) == ["a.png", "b.jpg"]
        assert len(D.scan_reg(config(ds, reg_dir=str(ds)))) == 2
    assert said(caplog) == []
    assert not [w for w in webui.start_warnings(config(ds, reg_dir=str(ds))) if "left out" in w]


def test_a_folder_of_only_such_pictures_says_why_it_is_empty(tmp_path):
    ds = raw(tmp_path / "phone" / "IMG_1.HEIC").parent
    with pytest.raises(ValueError, match=r"No images found.*1 picture is left out.*1 \.heic"):
        D.scan_dataset(config(ds))
    train = pic(tmp_path / "train" / "a.png").parent
    with pytest.raises(ValueError, match=r"No images found.*1 picture is left out.*1 \.heic"):
        D.scan_reg(config(train, reg_dir=str(ds)))


def test_an_original_beside_its_converted_copy_is_not_missing(tmp_path, caplog):
    ds = tmp_path / "phone"
    pic(ds / "IMG_1.jpg")
    raw(ds / "IMG_1.HEIC")  # (the same photo: nothing is lost)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        assert len(D.scan_dataset(config(ds))) == 1
    assert said(caplog) == [] and not [w for w in webui.start_warnings(config(ds)) if "left out" in w]
    raw(ds / "IMG_2.heic")  # a Live Photo: its clip does not stand for the photo
    raw(ds / "IMG_2.mov")
    raw(ds / "other" / "IMG_1.heic")  # the same name in another folder is another photo
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        D.scan_dataset(config(ds))
    lines = [t for t in said(caplog) if "picture" in t.split("left out")[0]]
    assert len(lines) == 1 and "2 pictures are left out" in lines[0] and "2 .heic" in lines[0]


def test_an_edit_dataset_names_the_control_pictures_it_cannot_read(tmp_path):
    ds = tmp_path / "pairs"
    pic(ds / "a.jfif")
    raw(ds / "control" / "a.heic")
    cfg = TrainConfig(model_arch="fibo2", datasets=[{"path": str(ds), "control_dir": "control"}], trigger_word="ohwx",
                      min_bucket_side=64)
    with pytest.raises(ValueError, match=r"1 target picture.*missing control.*a\.jfif.*1 picture is left out.*\.heic"):
        D.scan_dataset(cfg)
    (ds / "control" / "a.heic").unlink()
    pic(ds / "control" / "a.jpe", caption=None)
    item, = D.scan_dataset(cfg)
    assert item.ref.name == "a.jpe"


# ---------------------------------------------------------------- x.jpg and x.jfif side by side

def test_two_pictures_of_one_name_share_the_caption_and_nothing_else(tmp_path):
    ds = tmp_path / "twins"
    a, b = pic(ds / "x.jpg"), pic(ds / "x.jfif", color=(10, 20, 200))
    items = D.scan_dataset(config(ds, flip_augment=True))
    assert names(it.image for it in items) == ["x.jfif", "x.jpg"]
    assert items[0].caption == items[1].caption and "red car" in items[0].caption  # x.txt, as x.jpg and x.png share it
    for part in ("latent_path", "latent_flip_path", "region_path"):
        assert len({getattr(it, part) for it in items}) == 2, part
    thumbs = webui.make_thumbs([a, b], ds)
    assert len(set(thumbs)) == 2 and all(t.suffix == ".jpg" and t.is_file() for t in thumbs)
    assert ignoremask.mask_path(ds, "x.jpg") != ignoremask.mask_path(ds, "x.jfif")
    # one of the two is set aside: the other keeps the caption they share
    moved, errors = lookfilter.move_out(ds, [str(b)])
    assert len(moved) == 1 and not errors
    assert (ds / "x.txt").is_file() and not b.exists() and a.is_file()
    assert (ds / "excluded_by_look" / "x.txt").is_file() and names(lookfilter.excluded_images(ds)) == ["x.jfif"]


def shared_lines(lines) -> list[str]:
    return [t for t in lines if "same name" in t]


def test_the_log_names_the_pictures_that_share_a_caption(tmp_path, caplog):
    ds = tmp_path / "twins"
    pic(ds / "x.jpg")
    pic(ds / "x.png", caption=None)  # (reads x.txt as well, whatever it shows)
    pic(ds / "sub" / "x.jpg", "a blue car")  # another folder: its own caption
    pic(ds / "x2.jpg")
    pic(ds / "alone.jpg", caption=None), pic(ds / "alone.png", caption=None)  # one name, but no caption at all
    raw(ds / "x2.mp4")
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        items = D.scan_dataset(config(ds, resolutions=[0.25, 0.5]))
        D.scan_reg(config(tmp_path, reg_dir=str(ds), reg_caption="a car"))
    assert len(items) == 12  # (each picture at two sizes, named once)
    lines = shared_lines(r.getMessage() for r in caplog.records)
    assert len(lines) == 2 and str(ds) in lines[0] and lines[1].startswith("Regularisation folder")
    for line in lines:
        assert "1 caption file is shared" in line and "x.txt (x.jpg, x.png)" in line and "alone" not in line, line


def test_no_word_about_captions_when_none_is_shared(tmp_path, caplog):
    ds = tmp_path / "plain"
    for n in ("a.jpg", "b.png", "sub/a.png"):
        pic(ds / n)
    bare = tmp_path / "bare"
    for n in ("a.jpg", "a.png"):  # (a dataset without captions trains on the trigger word alone)
        pic(bare / n, caption=None)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        D.scan_dataset(config(ds, reg_dir=str(ds))), D.scan_reg(config(ds, reg_dir=str(ds)))
        D.scan_dataset(config(bare))
    assert shared_lines(r.getMessage() for r in caplog.records) == []
    assert shared_lines(webui.start_warnings(config(ds, reg_dir=str(ds)))) == []
    assert shared_lines(webui.start_warnings(config(bare))) == []


def test_the_note_names_a_few_and_looks_only_at_the_pairs(tmp_path):
    from rulztrainer.pictures import shared_caption_note, shared_captions

    names_ = [f"p{i}.{ext}" for i in range(5) for ext in ("jpg", "png")] + [f"q{i}.jpg" for i in range(50)]
    asked = []

    def caption_of(p):
        asked.append(p.name)
        return p.with_suffix(".txt")

    files = [tmp_path / n for n in names_]
    for i in range(5):
        (tmp_path / f"p{i}.txt").write_text("a car", encoding="utf-8")
    note = shared_caption_note(files, caption_of)
    assert "5 caption files are shared" in note and "p0.txt (p0.jpg, p0.png)" in note and "p2.txt" in note
    assert "p3" not in note and "and 2 more" in note
    assert sorted(set(asked)) == [f"p{i}.jpg" for i in range(5)] and len(asked) == 5  # (nothing for the other 50)
    assert len(shared_captions([*files, *files], caption_of)[0][1]) == 2  # (a picture listed twice is one picture)


def test_the_start_warnings_name_the_shared_captions_once_per_folder(tmp_path):
    ds, reg = tmp_path / "twins", tmp_path / "others"
    for folder in (ds, reg):
        pic(folder / "x.jpg"), pic(folder / "x.png")
    cfg = TrainConfig(datasets=[{"path": str(ds)}, {"path": str(ds), "resolutions": [0.5]}], reg_dir=str(reg),
                      trigger_word="ohwx")
    lines = shared_lines(webui.start_warnings(cfg))
    assert [t.split(":")[0] for t in lines] == ["twins", "others"] and all("x.txt (x.jpg, x.png)" in t for t in lines)
    # a family that reads JSON captions names the file it reads
    (ds / "x.json").write_text('{"short_description": "a car"}', encoding="utf-8")
    fibo = TrainConfig(model_arch="fibo2", dataset_dir=str(ds), trigger_word="ohwx")
    line, = shared_lines(webui.start_warnings(fibo))
    assert "x.json (x.jpg, x.png)" in line


# ---------------------------------------------------------------- everything else that looks for pictures

def test_every_list_of_pictures_is_the_same_one(mixed):
    from rulztrainer import pictures

    for where in (D, datacheck, facesim, score_folders, webui):
        assert where.IMAGE_EXTS == pictures.IMAGE_EXTS, where.__name__
    found = [*JPEG_NAMES, "e.png"]
    assert names(datacheck.list_images(mixed)) == found
    assert names(webui.list_dataset_images(str(mixed))) == found
    assert names(facesim.expand_refs([str(mixed)])) == found
    assert sorted(names(p for p in score_folders.picture_files(mixed) if p.parent == mixed)) == sorted(found)
    assert names(runreport.dataset_images(ROOT, {"datasets": [{"path": str(mixed)}]})) == found
    assert names(jobs_test.pictures([str(mixed)])) == found


def test_avif_pictures_are_in_every_list_where_pillow_reads_them(tmp_path):
    """The workflow's LoRA test, its dataset step and the run report kept lists of their own without .avif."""
    from rulztrainer.pictures import AVIF_EXTS

    if not AVIF_EXTS:
        pytest.skip("this Pillow has no AVIF codec")
    ds = tmp_path / "photos"
    pic(ds / "b.png")
    Image.new("RGB", (64, 64), (200, 80, 40)).save(ds / "a.avif")
    assert names(jobs_test.pictures([str(ds)])) == ["a.avif", "b.png"]
    assert names(runreport.dataset_images(ROOT, {"datasets": [{"path": str(ds)}]})) == ["a.avif", "b.png"]
    assert names(it.image for it in D.scan_dataset(config(ds))) == ["a.avif", "b.png"]
    assert ".avif" in datacheck.IMAGE_EXTS  # (what jobs_data leaves pictures out by)


def test_the_copy_and_the_upload_take_them(tmp_path, mixed):
    dest = tmp_path / "datasets" / "new"
    out = webui.copy_into_dataset(mixed, dest)
    assert out["copied"] == 5 + 5 and names(webui.list_dataset_images(str(dest))) == [*JPEG_NAMES, "e.png"]
    for n in ("x.jfif", "x.JPE"):
        assert webui.upload_target(dest, n) == dest / n
        assert webui.upload_target(dest, n + ignoremask.EXT) == ignoremask.mask_path(dest, n)
    assert webui.upload_target(dest, "x.heic") is None


def test_the_page_routes_serve_them_as_jpegs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = World(tmp_path, monkeypatch)
    ds = w.root / "anna"
    for n in JPEG_NAMES:
        pic(ds / n)
    ident = w.ident(ds)
    body = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    assert [p["name"] for p in body["pictures"]] == list(JPEG_NAMES) and "left_out" not in body
    for n in JPEG_NAMES:
        for kind in ("thumb", "image"):  # (nosniff is sent along: a wrong type is a broken picture)
            r = w.call("GET", f"/datasets/{ident}/{kind}/{n}")
            assert r.headers["content-type"] == "image/jpeg", (kind, n)
        assert webui._serve_image(str(ds / n)).media_type == "image/jpeg", n
        assert webui._serve_blind(webui.BLIND_TOKENS.issue(ds / n)).media_type == "image/jpeg", n


def test_the_scan_on_the_train_page_shows_them(tmp_path, monkeypatch):
    w = HelperWorld(tmp_path, monkeypatch)
    photo = pic(tmp_path / "photos" / "a.jfif")
    w.fakes["scan_dataset"] = lambda cfg: ("1 image", [(str(photo), "a woman")])
    job = finished(w, "/train/checks/scan")
    r = w.get(f"/train/checks/jobs/{job['id']}/picture/0")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


# ---------------------------------------------------------------- said before the start and on the dataset page

def test_the_start_warnings_name_the_dataset(tmp_path, mixed):
    lines = [w for w in webui.start_warnings(config(mixed)) if "left out" in w]
    assert len(lines) == 1 and lines[0].startswith("photos: 5 pictures are left out") and "2 .heic" in lines[0]
    train = pic(tmp_path / "train" / "a.png").parent
    lines = [w for w in webui.start_warnings(config(train, reg_dir=str(mixed))) if "left out" in w]
    assert len(lines) == 1 and "5 pictures are left out" in lines[0]
    # the same folder twice (two resolutions of one dataset): said once
    cfg = TrainConfig(datasets=[{"path": str(mixed)}, {"path": str(mixed), "resolutions": "512"}], trigger_word="ohwx")
    assert len([w for w in webui.start_warnings(cfg) if "left out" in w]) == 1


def test_a_dataset_of_only_such_pictures_is_explained_before_the_start(tmp_path):
    ds = raw(tmp_path / "phone" / "IMG_1.HEIC").parent
    data = webui.datasets_summary([str(ds)])
    issues = webui.review_issues(config(ds), None, data, 1)
    assert any(level == "error" and "no images" in t for level, t in issues)
    assert any("1 picture is left out" in t for _, t in issues)


def test_the_dataset_page_says_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = World(tmp_path, monkeypatch)
    ds = w.root / "anna"
    pic(ds / "a.png")
    ident = w.ident(ds)
    assert "left_out" not in w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    raw(ds / "IMG_1.heic")
    raw(ds / "sub" / "scan.tiff")
    body = w.call("GET", f"/datasets/{ident}/pictures?offset=0&limit=24").json()
    assert body["total"] == 1 and "2 pictures are left out" in body["left_out"]
    assert "1 .heic, 1 .tiff" in body["left_out"] and "scan.tiff" in body["left_out"]
    assert webui.dataset_left_out(ds) == body["left_out"]  # (what the classic Dataset tab shows)
