"""Ignored areas of photos in the app (docs/new-ui-contract.md, "Phase 5: Datasets"): the routes that read and save a
mask, the share in the pictures list, and a mask going along when its photo is set aside, brought back, copied,
uploaded or sent. The training side is tests/test_ignoremask.py; the test world is tests/test_app_datasets.World."""
import base64
import io
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_agent  # noqa: E402
import rulz_plan  # noqa: E402
import webui  # noqa: E402
from rulztrainer import hfzip, lookfilter  # noqa: E402
from rulztrainer import ignoremask as IM  # noqa: E402
from rulztrainer.app import security  # noqa: E402
from test_app_datasets import World, img  # noqa: E402

ASIDE = "excluded_by_look"


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def png(size=(32, 24), box=(0, 0, 16, 24), mode="L", kind="PNG") -> bytes:
    """What a page sends: white, `box` painted black (RGBA: what a canvas makes)."""
    im = Image.new("L", size, 255)
    if box:
        im.paste(0, box)
    buf = io.BytesIO()
    im.convert(mode).save(buf, kind)
    return buf.getvalue()


def paint(ds: Path, rel: str, box=(0, 0, 16, 24)) -> Path:
    facts = IM.picture_facts(ds / rel)
    path = IM.mask_path(ds, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(png(facts[1:], box))) as im:
        path.write_bytes(IM.encode(im.convert("L"), facts))
    return path


def pics(w, name="anna") -> Path:
    ds = w.root / name
    img(ds / "a.png", "a red car")
    img(ds / "b.png", color=(1, 2, 3))
    img(ds / "sub" / "c.png", "the car, red", color=(4, 5, 6))
    return ds


def read(w, ident, name, ok=(200,)) -> dict:
    return w.call("GET", f"/datasets/{ident}/mask/{name}", ok=ok).json()


def save(w, ident, name, data, stamp="none", ok=(200,), method="PUT", headers=None, photo=None) -> dict:
    """photo: the tag of the picture that was painted, by default the one there now."""
    kw = {} if data is None else {"content": data}
    if photo is None:
        photo = read(w, ident, name, ok=range(200, 500)).get("photo", "x")
    return w.call(method, f"/datasets/{ident}/mask/{name}?stamp={stamp}&photo={photo}", ok=ok, headers=headers,
                  **kw).json()


def cards(w, ident, **q) -> dict:
    args = "&".join(f"{k}={v}" for k, v in {"limit": 50, **q}.items())
    return {p["name"]: p for p in w.call("GET", f"/datasets/{ident}/pictures?{args}").json()["pictures"]}


# ---------------------------------------------------------------- the routes


@pytest.mark.parametrize("mode", ["1", "L", "RGB", "RGBA"])
def test_a_mask_is_saved_read_and_taken_away(w, mode):
    ds = pics(w)
    ident = w.ident(ds)
    before = (ds / "sub" / "c.png").read_bytes()
    got = read(w, ident, "sub/c.png")
    assert got.pop("photo")
    assert got == {"width": 32, "height": 24, "stamp": "none", "png": None, "ignored": None}
    got = save(w, ident, "sub/c.png", png(mode=mode))
    assert got["ignored"] == 0.5 and got["stamp"] != "none" and "ignored_problem" not in got
    path = ds / "ignore_masks" / "sub" / "c.png.mask"
    assert path.is_file() and (ds / "sub" / "c.png").read_bytes() == before  # (the photo is never touched)
    assert [p.name for p in path.parent.iterdir()] == ["c.png.mask"]  # (no half-written file beside it)
    back = read(w, ident, "sub/c.png")
    assert back["stamp"] == got["stamp"] and back["ignored"] == 0.5 and "problem" not in back
    with Image.open(io.BytesIO(base64.b64decode(back["png"]))) as im:
        assert im.format == "PNG" and im.mode == "1" and im.size == (32, 24)
        assert im.getpixel((2, 2)) == 0 and im.getpixel((30, 2)) == 255
    assert IM.load(ds, ds / "sub" / "c.png").ignored == 0.5  # (what a run reads)
    gone = save(w, ident, "sub/c.png", None, got["stamp"], method="DELETE")
    assert gone == {"stamp": "none", "ignored": None} and not (ds / "ignore_masks").exists()


def test_a_see_through_pixel_trains(w):
    ds = pics(w)
    im = Image.new("RGBA", (32, 24), (0, 0, 0, 0))
    im.paste((0, 0, 0, 255), (0, 0, 8, 24))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    assert save(w, w.ident(ds), "a.png", buf.getvalue())["ignored"] == 0.25


def test_an_all_white_mask_is_no_mask(w):
    ds = pics(w)
    ident = w.ident(ds)
    assert save(w, ident, "a.png", png(box=None)) == {"stamp": "none", "ignored": None}
    assert not (ds / "ignore_masks").exists()
    stamp = save(w, ident, "a.png", png())["stamp"]
    paint(ds, "b.png")
    assert save(w, ident, "a.png", png(box=None), stamp) == {"stamp": "none", "ignored": None}
    assert [p.name for p in (ds / "ignore_masks").iterdir()] == ["b.png.mask"]  # (another photo's stays)


def test_a_mask_someone_else_changed_is_not_overwritten(w):
    ds = pics(w)
    ident = w.ident(ds)
    first = save(w, ident, "a.png", png())["stamp"]
    path = ds / "ignore_masks" / "a.png.mask"
    kept = path.read_bytes()
    for method, data in (("PUT", png(box=(0, 0, 4, 24))), ("DELETE", None)):
        got = save(w, ident, "a.png", data, "none", ok=(409,), method=method)
        assert got["error"] == "changed" and got["stamp"] == first and path.read_bytes() == kept
    assert save(w, ident, "a.png", png(box=(0, 0, 8, 24)), first)["ignored"] == 0.25
    assert save(w, ident, "a.png", png(), "", ok=(400,))["error"] == "bad_request"


def test_paint_of_one_photo_never_lands_on_another_that_replaced_it(w):
    """The photo is replaced by another of the same pixel size while its editor is open (camera sets share one size)."""
    ds = pics(w)
    ident = w.ident(ds)
    opened = read(w, ident, "a.png")
    Image.effect_noise((32, 24), 60).convert("RGB").save(ds / "a.png")
    for method, data in (("PUT", png()), ("DELETE", None)):
        got = save(w, ident, "a.png", data, opened["stamp"], ok=(409,), method=method, photo=opened["photo"])
        assert got["error"] == "picture" and "open it again" in got["message"]
    assert not (ds / "ignore_masks").exists() and cards(w, ident)["a.png"]["ignored"] is None
    again = read(w, ident, "a.png")
    assert (again["width"], again["height"]) == (opened["width"], opened["height"]) and again["photo"] != opened["photo"]
    assert save(w, ident, "a.png", png(), again["stamp"], photo=again["photo"])["ignored"] == 0.5
    assert read(w, ident, "a.png")["photo"] == again["photo"]  # (painting does not touch the photo)
    assert save(w, ident, "a.png", png(), again["stamp"], ok=(400,), photo="")["error"] == "bad_request"


def test_what_is_not_a_mask_of_this_picture_is_refused(w, tmp_path):
    ds = pics(w)
    ident = w.ident(ds)
    for data in (b"", b"not a picture", png(kind="BMP"), png()[:60], png((24, 32)), png((4000, 3000), None)):
        got = save(w, ident, "a.png", data, ok=(400,))
        assert got["error"] == "mask" and got["message"], data[:20]
    assert save(w, ident, "a.png", b"x" * (IM.MAX_BYTES + 1), ok=(413,))["error"] == "too_large"
    assert not (ds / "ignore_masks").exists()
    for name in ("gone.png", "a.txt", "sub/a.png"):
        assert save(w, ident, name, png(), ok=(404,))["error"] == "name", name
        assert read(w, ident, name, ok=(404,))["error"] == "name", name
    for name in ("..%2Fother%2Fa.png", "%2Fetc%2Fa.png"):
        assert save(w, ident, name, png(), ok=(400, 404))["error"] == "name", name
    assert w.call("GET", "/datasets/nope/mask/a.png", ok=(400, 404))
    assert save(w, ident, "a.png", png(), ok=(401,), headers={security.TOKEN_HEADER: "no"})


def test_masks_are_not_read_or_written_through_a_link(w, tmp_path):
    ds = pics(w)
    ident = w.ident(ds)
    out = tmp_path / "out"
    out.mkdir()
    try:
        os.symlink(out, ds / "ignore_masks", target_is_directory=True)
    except OSError:
        pytest.skip("no links here")
    assert save(w, ident, "a.png", png(), ok=(400,))["error"] == "name"
    assert read(w, ident, "a.png", ok=(400,))["error"] == "name"
    assert webui.upload_target(ds, "a.png.mask") is None and not list(out.iterdir())


def test_a_turned_photo_is_painted_the_way_it_is_seen(w):
    ds = w.root / "turned"
    ds.mkdir(parents=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (32, 24)).save(ds / "p.jpg", exif=exif)
    ident = w.ident(ds)
    got = read(w, ident, "p.jpg")
    assert (got["width"], got["height"]) == (24, 32)
    assert save(w, ident, "p.jpg", png((32, 24)), ok=(400,))["error"] == "mask"
    assert save(w, ident, "p.jpg", png((24, 32), (0, 0, 24, 8)))["ignored"] == 0.25


def test_a_photo_changed_after_painting_says_so(w):
    ds = pics(w)
    ident = w.ident(ds)
    stamp = save(w, ident, "a.png", png())["stamp"]
    Image.effect_noise((32, 24), 60).convert("RGB").save(ds / "a.png")
    got = read(w, ident, "a.png")
    assert got["png"] is None and got["ignored"] is None and "changed" in got["problem"] and got["stamp"] == stamp
    card = cards(w, ident)["a.png"]
    assert card["ignored"] is None and card["ignored_problem"] == got["problem"]
    again = save(w, ident, "a.png", png(), stamp)  # (painted again: used again)
    assert again["ignored"] == 0.5 and "ignored_problem" not in cards(w, ident)["a.png"]
    (ds / "ignore_masks" / "a.png.mask").write_bytes(b"broken")
    got = read(w, ident, "a.png")
    assert got["png"] is None and "cannot be read" in got["problem"]
    assert cards(w, ident)["a.png"]["ignored_problem"] == got["problem"]
    assert save(w, ident, "a.png", None, got["stamp"], method="DELETE")["stamp"] == "none"


def test_saving_waits_for_no_job_that_owns_the_folder(w):
    ds = pics(w)
    ident = w.ident(ds)
    with w.ui.datasets().locks.claim(ident, "delete"):
        assert save(w, ident, "a.png", png(), ok=(409,))["error"] == "busy"
    assert not (ds / "ignore_masks").exists()


# ---------------------------------------------------------------- the pictures list


def test_the_list_tells_the_ignored_share_and_never_lists_a_mask(w):
    ds = pics(w)
    ident = w.ident(ds)
    assert {p["ignored"] for p in cards(w, ident).values()} == {None}
    save(w, ident, "a.png", png(box=(0, 0, 8, 24)))
    got = cards(w, ident)
    assert set(got) == {"a.png", "b.png", "sub/c.png"} and got["a.png"]["ignored"] == 0.25
    assert got["b.png"]["ignored"] is None
    assert [d["images"] for d in w.call("GET", "/datasets").json()["datasets"] if d["name"] == "anna"] == [3]


# ---------------------------------------------------------------- set aside and bring back


def test_a_mask_goes_aside_and_comes_back_with_its_photo(w):
    ds = pics(w)
    ident = w.ident(ds)
    kept = {rel: paint(ds, rel).read_bytes() for rel in ("a.png", "sub/c.png")}
    out = w.call("POST", f"/datasets/{ident}/pictures/move-out", {"names": list(kept), "apply": False}).json()
    out = w.call("POST", f"/datasets/{ident}/pictures/move-out",
                 {"names": list(kept), "apply": True, "token": out["token"]}).json()
    assert not out.get("errors"), out
    assert {p.relative_to(ds / "ignore_masks").as_posix() for p in IM.files(ds)} == {
        f"{ASIDE}/a.png.mask", f"{ASIDE}/sub/c.png.mask"}
    assert save(w, ident, f"{ASIDE}/a.png", png(), ok=(400,))["error"] == "name"  # (no editing while it is set aside)
    moved = cards(w, ident, show="moved")
    assert len(moved) == 2 and all(p["ignored"] == 0.5 for p in moved.values())
    back = w.call("POST", f"/datasets/{ident}/pictures/move-back", {"names": list(moved)}).json()
    assert not back.get("errors"), back
    assert {rel: IM.mask_path(ds, rel).read_bytes() for rel in kept} == kept
    assert not (ds / "ignore_masks" / ASIDE).exists()


def test_a_photo_that_takes_another_name_keeps_its_mask(tmp_path):
    ds = tmp_path / "ds"
    img(ds / "a.png")
    img(ds / ASIDE / "a.png", color=(9, 9, 9))
    old, new = paint(ds, f"{ASIDE}/a.png", (0, 0, 8, 24)), paint(ds, "a.png")
    before, mine = old.read_bytes(), new.read_bytes()
    places: dict = {}
    moved, errors = lookfilter.move_out(ds, [ds / "a.png"], places, whole=True)
    assert moved and not errors and old.read_bytes() == before
    target = places[str(ds / "a.png")]
    assert target.name != "a.png" and IM.mask_path(ds, target.relative_to(ds)).read_bytes() == mine
    back, errors = lookfilter.move_back(ds, [target.relative_to(ds / ASIDE).as_posix()])
    assert back and not errors and (ds / "a.png").is_file() and IM.mask_path(ds, "a.png").read_bytes() == mine


def test_a_mask_that_cannot_go_along_keeps_the_photo_where_it_is(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    img(ds / "a.png", "a caption")
    path = paint(ds, "a.png")
    before = {p.relative_to(ds).as_posix(): p.read_bytes() for p in ds.rglob("*") if p.is_file()}
    real = lookfilter._rename

    def stuck(src, dest):
        if str(src).endswith(IM.EXT):
            raise PermissionError("in use")
        return real(src, dest)

    monkeypatch.setattr(lookfilter, "_rename", stuck)
    moved, errors = lookfilter.move_out(ds, [ds / "a.png"], whole=True)
    assert not moved and "ignored areas could not go along" in " ".join(errors)
    assert {p.relative_to(ds).as_posix(): p.read_bytes() for p in ds.rglob("*") if p.is_file()} == before
    assert not (ds / "ignore_masks" / ASIDE).exists()
    # the look filter's own sweep moves the photo all the same and says what stayed (as it does for a caption)
    moved, errors = lookfilter.move_out(ds, [ds / "a.png"])
    assert moved and errors and path.is_file() and (ds / ASIDE / "a.png").is_file()


# ---------------------------------------------------------------- copy, upload, send


def test_a_folder_copy_takes_the_masks(w, tmp_path):
    src = tmp_path / "from"
    for rel in ("a.png", "sub/c.png", "other/d.png"):
        img(src / rel)
    paint(src, "a.png")
    paint(src, "sub/c.png")
    paint(src / "other", "d.png")  # (a dataset of its own inside the folder)
    (src / "notes.mask").write_bytes(b"another program's")
    ds = w.root / "to"
    ds.mkdir(parents=True)
    out = webui.copy_into_dataset(src, ds)
    assert out["ignored"] == 1 and not (ds / "notes.mask").exists()
    assert {IM.picture_of(ds, p) for p in IM.files(ds)} == {"a.png", "sub/c.png", "other/d.png"}
    assert all(IM.load(ds, ds / rel).ignored == 0.5 for rel in ("a.png", "sub/c.png", "other/d.png"))
    assert webui.copy_into_dataset(src, ds)["copied"] == 0


def test_an_uploaded_mask_lands_where_the_trainer_looks(w):
    ds = pics(w)
    ident = w.ident(ds)
    data = paint(ds, "a.png").read_bytes()
    IM.mask_path(ds, "a.png").unlink()

    def put(name, offset, total, chunk):
        return w.client.put(f"/api/v1/datasets/{ident}/upload?name={name}&offset={offset}&total={total}",
                            content=chunk, headers=w.token)

    n = len(data)
    assert put("a.png.mask", 0, n, data[:50]).json() == {"done": False, "have": 50}
    assert put("a.png.mask", 50, n, data[50:]).json() == {"done": True, "have": n, "replaced": False}
    assert IM.mask_path(ds, "a.png").read_bytes() == data and not (ds / "a.png.mask").exists()
    assert put("a.png.mask", 0, n, data).json()["replaced"] is True
    assert cards(w, ident)["a.png"]["ignored"] == 0.5
    assert put("notes.mask", 0, 4, b"mask").status_code == 400
    assert put("b.png.mask", 0, IM.MAX_BYTES + 1, b"mask").status_code == 400
    assert {p.name for p in (ds / "ignore_masks").iterdir()} == {"a.png.mask"}


def test_half_uploaded_masks_are_cleaned_up(w):
    ds = pics(w)
    path = paint(ds, "a.png")
    webui.write_upload_piece(ds, "b.png.mask", 0, 100, b"half", "abc123XYZ")
    left = [p for p in path.parent.iterdir() if p.name.endswith(".part")]
    assert len(left) == 1
    os.utime(left[0], (1, 1))
    assert webui.clean_upload_parts(ds) == 1 and [p.name for p in path.parent.iterdir()] == ["a.png.mask"]


def test_a_send_takes_the_masks_and_a_zip_keeps_them(tmp_path):
    ds = tmp_path / "ds"
    img(ds / "a.png", "x")
    before = rulz_plan._inventory(ds)
    path = paint(ds, "a.png")
    assert rulz_plan._inventory(ds) == (before[0] + 1, before[1] + path.stat().st_size)
    digest = hfzip.folder_digest(ds)
    path.write_bytes(path.read_bytes() + b" ")  # (painted again: not the copy an instance has)
    assert hfzip.folder_digest(ds) != digest
    zipped = tmp_path / "ds.zip"
    with zipfile.ZipFile(zipped, "w") as z:
        for p in ds.rglob("*"):
            if p.is_file():
                z.write(p, "anna/" + p.relative_to(ds).as_posix())
    hfzip.extract_zip(str(zipped), str(tmp_path / "there"), "")
    assert (tmp_path / "there" / "ignore_masks" / "a.png.mask").read_bytes() == path.read_bytes()


def test_the_send_warning(tmp_path):
    ds = tmp_path / "ds"
    img(ds / "a.png")
    plan = [{"path": str(ds), "name": "anna"}, {"path": "", "name": "files", "files": []}]
    assert IM.painted_datasets(plan) == [] == IM.painted_datasets(None)
    paint(ds, "a.png")
    names = IM.painted_datasets(plan)
    assert names == ["anna"]
    old = IM.send_warning(names, {"id": 1, "version": "4.100.0", "ignore_masks": False})
    assert old.startswith("anna has pictures with ignored areas") and "too old" in old and "update" in old
    assert "not been looked at" in IM.send_warning(names, {"id": 1, "ignore_masks": None})
    assert IM.send_warning(names, {"id": 1, "ignore_masks": True}) == ""
    assert IM.send_warning([], {"id": 1, "ignore_masks": False}) == "" == IM.send_warning(names, None)
    assert IM.send_warning(["a", "b"], {"ignore_masks": False}).startswith("2 of the datasets have")
    assert IM.TOO_OLD in old and "refused" in old
    # (a regularisation folder's masks are used by no version, so an older Trainer loses nothing)
    assert IM.painted_datasets(plan, str(ds)) == [] and IM.painted_datasets(plan, str(tmp_path / "x")) == ["anna"]


def test_the_instance_tells_whether_its_trainer_knows_masks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rulztrainer").mkdir()
    monkeypatch.setattr(rulz_agent.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=""))
    assert rulz_agent.machine_status()["ignore_masks"] is False
    (tmp_path / "rulztrainer" / "ignoremask.py").write_text("", encoding="utf-8")
    assert rulz_agent.machine_status()["ignore_masks"] is True
