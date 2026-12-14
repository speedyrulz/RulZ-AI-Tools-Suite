"""1.13.0 feature 4: export a run's matches as a training dataset. A fake model (no GPU), runs written by hand."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from image_detection import ModelError, ModelServerDown
from image_detection.prompts import CAPTION_PROMPT
from PIL import Image
from review_support import LOCAL, settings, tree_bytes
from starlette.requests import Request

import crawler_app.dataset_export as de
from crawler_app.config import REPO_ROOT
from crawler_app.server import create_app
from crawler_app.storage import RunStorage

RED, BLUE, GREEN = (255, 0, 0), (0, 0, 255), (0, 200, 0)


# ---- helpers ---------------------------------------------------------------------------------------------


def encode(img: Image.Image, fmt: str, orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    kw = {}
    if orientation:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kw["exif"] = exif
    if fmt == "JPEG":
        kw["quality"] = 98
    img.save(buf, fmt, **kw)
    return buf.getvalue()


def solid(color, size=(200, 150), fmt="PNG", orientation=None) -> bytes:
    return encode(Image.new("RGB", size, color), fmt, orientation)


def two_tone(size=(200, 300), top=BLUE, bottom=RED) -> Image.Image:
    """Upright picture: the top third one colour, the rest another."""
    im = Image.new("RGB", size, bottom)
    im.paste(top, (0, 0, size[0], size[1] // 3))
    return im


def stored_rotated(upright: Image.Image, fmt="PNG") -> bytes:
    """The picture as a camera stores it with EXIF orientation 6 (shown rotated 90 degrees clockwise)."""
    return encode(upright.rotate(90, expand=True), fmt, orientation=6)


def entry(file: str, conf=0.9, **extra) -> dict:
    return {"file": file, "url": "http://x/" + file, "page": "http://x/", "confidence": conf, "evidence": "e",
            "sha256": file, "width": 10, "height": 10, "original": True, **extra}


def make_run(tmp_path: Path, name: str, pictures: dict[str, bytes], entries: list[dict] | None = None, **meta) -> Path:
    folder = tmp_path / "out" / name
    folder.mkdir(parents=True)
    for file, data in pictures.items():
        (folder / file).write_bytes(data)
    doc = {"started": "2026-12-14T10:00:00", "status": "done", "start_url": "http://x/", "threshold": 0.7,
           "tag": {"id": "red_shape", "rubric": "r"},
           "matches": entries if entries is not None else [entry(f) for f in pictures]}
    doc.update(meta)
    (folder / "matches.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


class ExportFake:
    """Stands in for the DetectionService: caption(image, prompt) and subject_box(image)."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.captions: dict[str, str] = {}  # picture stem -> caption (default "A caption of <stem>.")
        self.box = (0.0, 0.7, 1.0, 1.0)
        self.box_error: Exception | None = None
        self.caption_error: Exception | None = None
        self.box_calls = 0
        self.release = threading.Event()
        self.release.set()  # clear it to hold every caption call
        self.started = 0

    async def health(self):
        return {"model": "fake", "server": "up", "slots_free": 2, "stats": {}}

    async def caption(self, image, prompt):
        import asyncio

        self.started += 1
        self.prompts.append(prompt)
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        if self.caption_error is not None:
            raise self.caption_error
        return self.captions.get(image.id, f"A caption of {image.id}.")

    async def subject_box(self, image):
        self.box_calls += 1
        if self.box_error is not None:
            raise self.box_error
        return self.box


def client(tmp_path: Path, svc, host: str = "127.0.0.1", **kw) -> TestClient:
    st = settings(tmp_path, export_settings_path=tmp_path / "export_settings.json", **kw)
    return TestClient(create_app(st, service=svc, browser=object()), base_url=LOCAL, client=(host, 50000))


def wait_export(c: TestClient, export_id: str, timeout: float = 30.0) -> dict:
    end = time.monotonic() + timeout
    while True:
        job = c.get(f"/api/export/{export_id}").json()
        if job["status"] != "running":
            return job
        assert time.monotonic() < end, "export did not finish"
        time.sleep(0.02)


def start(c: TestClient, run: str, target: Path, **body):
    return c.post(f"/api/history/{run}/export-dataset", json={"target": str(target), **body})


def request(client_host="127.0.0.1", host="127.0.0.1:8000", extra=()) -> Request:
    headers = [(b"host", host.encode()), *((k.encode(), v.encode()) for k, v in extra)]
    return Request({"type": "http", "headers": headers, "client": (client_host, 1234), "method": "POST", "path": "/"})


# ---- crop and resize maths -------------------------------------------------------------------------------


def test_the_crop_is_a_square_of_the_short_side_centred_on_the_box():
    # landscape 400x200: side 200, box centred at x = 300
    assert de.crop_rect(400, 200, (0.6, 0.2, 0.9, 0.8)) == (200, 0, 400, 200)
    assert de.crop_rect(400, 200, (0.4, 0.1, 0.6, 0.9)) == (100, 0, 300, 200)  # box centre x = 200: centred
    # portrait 200x400: side 200; a centre near the top clamps to the top, near the bottom to the bottom
    assert de.crop_rect(200, 400, (0.0, 0.0, 1.0, 0.5)) == (0, 0, 200, 200)
    assert de.crop_rect(200, 400, (0.0, 0.7, 1.0, 1.0)) == (0, 200, 200, 400)
    assert de.crop_rect(200, 400, (0.0, 0.3, 1.0, 0.7)) == (0, 100, 200, 300)


def test_without_a_box_the_crop_is_the_centre_and_a_square_picture_is_whole():
    assert de.crop_rect(400, 200, None) == (100, 0, 300, 200)
    assert de.crop_rect(201, 400, None) == (0, 100, 201, 301)
    assert de.crop_rect(300, 300, (0.1, 0.1, 0.2, 0.2)) == (0, 0, 300, 300)
    for w, h in ((1000, 333), (333, 1000), (5, 5), (3, 1000)):
        for box in (None, (0.0, 0.0, 0.1, 0.1), (0.9, 0.9, 1.0, 1.0), (0.4, 0.4, 0.6, 0.6)):
            left, top, right, bottom = de.crop_rect(w, h, box)
            assert right - left == bottom - top == min(w, h)
            assert 0 <= left and right <= w and 0 <= top and bottom <= h


def test_a_crop_of_an_exif_rotated_picture_works_on_the_upright_picture():
    upright = two_tone((200, 300))  # blue top third, red below
    data = stored_rotated(upright)  # stored 300x200
    assert de.inspect_image(data) == (200, 300, True)
    out, ext = de.render_image(data, crop=True, box=(0.0, 0.7, 1.0, 1.0), resize=None)
    assert ext == ".png"
    img = Image.open(io.BytesIO(out))
    assert img.size == (200, 200) and img.getpixel((100, 5)) == RED and img.getpixel((100, 195)) == RED  # the bottom
    out, _ = de.render_image(data, crop=True, box=(0.0, 0.0, 1.0, 0.3), resize=None)  # the top: blue first
    assert Image.open(io.BytesIO(out)).getpixel((100, 5)) == BLUE
    out, _ = de.render_image(data, crop=True, box=None, resize=None)  # centre: y 50..250, blue only down to 100
    img = Image.open(io.BytesIO(out))
    assert img.getpixel((100, 10)) == BLUE and img.getpixel((100, 150)) == RED


def test_a_rotated_picture_without_crop_is_written_upright_without_the_exif_tag():
    data = stored_rotated(two_tone((200, 300)), fmt="JPEG")
    assert de.needs_rewrite(200, 300, True, False, None)
    out, ext = de.render_image(data, crop=False, box=None, resize=None)
    assert ext == ".jpg"
    img = Image.open(io.BytesIO(out))
    assert img.format == "JPEG" and img.size == (200, 300) and not img.getexif().get(0x0112)


def test_resize_shrinks_the_long_edge_and_never_enlarges():
    data = solid(RED, (400, 300))
    out, ext = de.render_image(data, crop=False, box=None, resize=200)
    assert ext == ".png" and Image.open(io.BytesIO(out)).size == (200, 150)
    out, _ = de.render_image(data, crop=False, box=None, resize=500)  # bigger than the picture: unchanged size
    assert Image.open(io.BytesIO(out)).size == (400, 300)
    out, _ = de.render_image(data, crop=True, box=None, resize=100)  # crop first (300 square), then shrink
    assert Image.open(io.BytesIO(out)).size == (100, 100)
    assert not de.needs_rewrite(400, 300, False, False, 500) and not de.needs_rewrite(400, 300, False, False, 400)
    assert de.needs_rewrite(400, 300, False, False, 399)
    assert not de.needs_rewrite(300, 300, False, True, None)  # a square needs no crop
    assert not de.needs_rewrite(300, 300, False, True, 300)  # a square already at that size
    assert de.needs_rewrite(400, 300, False, True, 300)  # the crop itself is a change
    assert de.needs_rewrite(400, 300, False, True, 299) and de.needs_rewrite(400, 300, False, True, None)


def test_jpeg_stays_jpeg_and_everything_else_becomes_png():
    for fmt, ext in (("JPEG", ".jpg"), ("PNG", ".png"), ("WEBP", ".png"), ("GIF", ".png"), ("BMP", ".png")):
        out, got = de.render_image(solid(RED, (120, 90), fmt), crop=True, box=None, resize=None)
        assert got == ext and Image.open(io.BytesIO(out)).size == (90, 90)
    # transparency survives (PNG), and a palette picture is made a real colour mode first
    rgba = Image.new("RGBA", (100, 50), (255, 0, 0, 0))
    out, ext = de.render_image(encode(rgba, "PNG"), crop=True, box=None, resize=20)
    img = Image.open(io.BytesIO(out))
    assert ext == ".png" and img.size == (20, 20) and img.mode == "RGBA" and img.getpixel((5, 5))[3] == 0
    pal = Image.new("RGB", (100, 50), RED).convert("P")
    out, _ = de.render_image(encode(pal, "PNG"), crop=False, box=None, resize=50)
    assert Image.open(io.BytesIO(out)).size == (50, 25)


# ---- names and files -------------------------------------------------------------------------------------


def test_stems_are_unique_whatever_the_extension_or_case():
    stems = de.unique_stems(["a.jpg", "a.webp", "A.png", "b.png", "a_2.png"])
    assert len({s.lower() for s in stems}) == 5 and stems[0] == "a" and stems[3] == "b"
    assert de.unique_stems(["con.png", "nul.jpg"])[0] not in ("con", "nul")
    assert all(de.unique_stems(["...png", ".png"]))


def test_write_pair_never_overwrites_and_cleans_up_after_itself(tmp_path):
    de.write_pair(tmp_path, "a", ".png", b"IMG", "caption")
    assert (tmp_path / "a.png").read_bytes() == b"IMG"
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "caption"
    with pytest.raises(FileExistsError):
        de.write_pair(tmp_path, "a", ".png", b"OTHER", "other")
    assert (tmp_path / "a.png").read_bytes() == b"IMG"  # untouched
    (tmp_path / "b.txt").write_text("mine")  # a caption file already there: the new picture is taken back
    with pytest.raises(FileExistsError):
        de.write_pair(tmp_path, "b", ".png", b"IMG", "caption")
    assert not (tmp_path / "b.png").exists() and (tmp_path / "b.txt").read_text() == "mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "a.txt", "b.txt"]


def test_the_caption_line_is_trigger_comma_caption_or_just_the_caption():
    assert de.caption_text("ohwx woman", "A woman.") == "ohwx woman, A woman."
    assert de.caption_text("", "A woman.") == "A woman." and de.caption_text("  ", "A woman.") == "A woman."


# ---- the target folder -----------------------------------------------------------------------------------


def _forbidden(tmp_path):
    return [(tmp_path / "out").resolve(), Path(REPO_ROOT).resolve()]


def _refused(raw, tmp_path):
    with pytest.raises(de.HTTPException) as e:
        de.prepare_target(raw, _forbidden(tmp_path))
    return e.value


def test_a_missing_folder_is_created_and_an_empty_one_is_accepted(tmp_path):
    new = tmp_path / "ds"
    assert de.prepare_target(str(new), _forbidden(tmp_path)) == new.resolve() and new.is_dir()
    assert de.prepare_target(str(new), _forbidden(tmp_path)) == new.resolve()  # now empty and existing


def test_a_target_that_must_be_refused_is(tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    (full / "x.txt").write_text("x")
    err = _refused(str(full), tmp_path)
    assert err.status_code == 409 and err.detail == "Pick an empty folder."
    (tmp_path / "out").mkdir()
    assert _refused(str(tmp_path / "out"), tmp_path).status_code == 422
    assert _refused(str(tmp_path / "out" / "sub" / "deeper"), tmp_path).status_code == 422
    assert not (tmp_path / "out" / "sub").exists()  # refused before anything was created
    assert _refused(str(Path(REPO_ROOT) / "exported"), tmp_path).status_code == 422
    assert _refused(str(REPO_ROOT), tmp_path).status_code == 422
    assert not (Path(REPO_ROOT) / "exported").exists()
    assert _refused(Path(tmp_path.anchor).as_posix(), tmp_path).status_code == 422  # a drive root
    assert _refused("relative/folder", tmp_path).status_code == 422 and _refused("  ", tmp_path).status_code == 422
    assert _refused(str(tmp_path / "no" / "parent"), tmp_path).status_code == 422
    assert _refused(str(full / "x.txt"), tmp_path).status_code == 422  # a file
    link_target = tmp_path / "out" / "inner"
    link_target.mkdir()
    try:
        (tmp_path / "link").symlink_to(link_target, target_is_directory=True)
    except OSError:
        return  # no symlinks here
    assert _refused(str(tmp_path / "link"), tmp_path).status_code == 422  # a link into the output folder


def test_only_this_pc_is_accepted():
    assert de.this_pc_only(request()) and de.this_pc_only(request("::1", "[::1]:8000"))
    assert de.this_pc_only(request(host="localhost"))
    assert not de.this_pc_only(request("192.168.1.20"))  # another computer
    assert not de.this_pc_only(request("testclient"))
    assert not de.this_pc_only(request(host="my-pc.tailnet.ts.net"))
    assert not de.this_pc_only(request(host="localhost:abc"))
    from crawler_app.server import _QUIT_PROXY_HEADERS

    for header in _QUIT_PROXY_HEADERS:
        assert not de.this_pc_only(request(extra=[(header, "1.2.3.4")])), header


def test_start_and_cancel_answer_403_to_anyone_but_this_pc(tmp_path):
    make_run(tmp_path, "run1", {"a.png": solid(RED)})
    svc = ExportFake()
    with client(tmp_path, svc, host="203.0.113.5") as c:  # another computer
        r = start(c, "run1", tmp_path / "ds")
        assert r.status_code == 403 and not (tmp_path / "ds").exists() and svc.started == 0
        assert c.post("/api/export/abc/cancel").status_code == 403
    with client(tmp_path, svc) as c:
        for header in ("x-forwarded-for", "tailscale-user-login", "via"):
            r = c.post("/api/history/run1/export-dataset", json={"target": str(tmp_path / "ds")}, headers={header: "x"})
            assert r.status_code == 403, header
        assert not (tmp_path / "ds").exists() and svc.started == 0


# ---- which pictures --------------------------------------------------------------------------------------


def _zip_files(st: RunStorage, min_conf: float, tag=None) -> set[str]:
    zf = zipfile.ZipFile(io.BytesIO(b"".join(st.iter_zip(min_conf, tag))))
    return {n.rsplit("/", 1)[-1] for n in zf.namelist() if n != "matches.json"}


def test_the_shown_matches_are_the_ones_the_zip_holds(tmp_path):
    files = {f"{n}.png": solid(RED, (50, 50 + i)) for i, n in enumerate("abcdef")}
    one = make_run(tmp_path, "single", files, [
        entry("a.png", 0.95), entry("b.png", 0.6), entry("c.png", 0.99, replaced_by="d.png"), entry("d.png", 0.7),
        {**entry("e.png"), "confidence": "high"},
    ])
    tags = [{"id": "red_shape", "rubric": "r", "threshold": 0.7, "prompt": "red"},
            {"id": "blue_shape", "rubric": "r", "threshold": 0.7, "prompt": "blue"}]

    def t(red, blue):
        out = {}
        if red is not None:
            out["red_shape"] = {"match": True, "confidence": red, "evidence": "", "passed": True}
        if blue is not None:
            out["blue_shape"] = {"match": True, "confidence": blue, "evidence": "", "passed": blue >= 0.7}
        return out

    entries = [entry("a.png", 0.9, tags=t(0.9, 0.8)), entry("b.png", 0.6, tags=t(0.9, 0.6)),
               entry("c.png", 0.7, tags=t(0.7, None)),
               entry("d.png", 0.95, tags=t(0.95, 0.95), replaced_by="f.png"), entry("e.png", 0.8, tags=t(None, 0.8)),
               entry("f.png", 0.95, tags=t(0.95, 0.95))]
    any_run = make_run(tmp_path, "any", files, entries, tags=tags, mode="any", format=2)
    all_run = make_run(tmp_path, "all", files, entries, tags=tags, mode="all", format=2)
    cases = [(one, 0.0, None), (one, 0.7, None), (one, 0.96, None)]
    for folder in (any_run, all_run):
        for conf in (0.0, 0.7, 0.85, 0.99):
            cases += [(folder, conf, None), (folder, conf, "red_shape"), (folder, conf, "blue_shape")]
    for folder, conf, tag in cases:
        st = RunStorage.load(folder)
        got = de.shown_matches(st, conf, tag)
        assert len(got) == len(set(got))
        assert set(got) == _zip_files(st, conf, tag), (folder.name, conf, tag)
    st = RunStorage.load(one)
    assert sorted(de.shown_matches(st, 0.0)) == ["a.png", "b.png", "d.png"]


def test_the_estimate_counts_the_shown_matches_and_names_its_constants(tmp_path):
    make_run(tmp_path, "run1", {f"{i}.png": solid(RED) for i in range(5)},
             [entry(f"{i}.png", 0.5 + i / 10) for i in range(5)])
    with client(tmp_path, ExportFake()) as c:
        r = c.post("/api/export/estimate", json={"run": "run1", "min_confidence": 0.7}).json()
        assert r == {"total": 3, "estimate_s": round(3 * de.SECONDS_PER_IMAGE)}
        r = c.post("/api/export/estimate", json={"run": "run1", "crop_square": True}).json()
        assert r["total"] == 5 and r["estimate_s"] == round(5 * (de.SECONDS_PER_IMAGE + de.SECONDS_PER_IMAGE_CROP))
        assert c.post("/api/export/estimate", json={"run": "nope"}).status_code == 404
        assert c.post("/api/export/estimate", json={"run": "../x"}).status_code == 404
        assert c.post("/api/export/estimate", json={"run": "run1", "tag": "zzz"}).status_code == 422
    assert (de.SECONDS_PER_IMAGE, de.SECONDS_PER_IMAGE_CROP) == (3.0, 0.5)


# ---- settings --------------------------------------------------------------------------------------------


def test_settings_round_trip_with_defaults_when_missing_or_unreadable(tmp_path):
    path = tmp_path / "export_settings.json"
    with client(tmp_path, ExportFake()) as c:
        first = c.get("/api/export-settings").json()
        assert first["caption_prompt"] == CAPTION_PROMPT == first["default_caption_prompt"]
        assert (first["trigger"], first["min_side"], first["resize_long_edge"], first["crop_square"],
                first["target"]) == ("", 0, None, False, "")
        assert not path.exists()  # reading never writes
        saved = {"target": "D:\\sets\\red", "trigger": "ohwx", "min_side": 512, "resize_long_edge": 1024,
                 "crop_square": True, "caption_prompt": "Describe it briefly."}
        assert c.post("/api/export-settings", json=saved).json()["trigger"] == "ohwx"
        assert {k: v for k, v in c.get("/api/export-settings").json().items() if k in saved} == saved
        assert json.loads(path.read_text(encoding="utf-8"))["min_side"] == 512
        assert [p.name for p in tmp_path.glob("export_settings*")] == ["export_settings.json"]  # no .part left
        # an empty prompt saves as the default; bad values are refused
        r = c.post("/api/export-settings", json={**saved, "caption_prompt": "  "})
        assert r.json()["caption_prompt"] == CAPTION_PROMPT
        assert c.post("/api/export-settings", json={**saved, "min_side": -1}).status_code == 422
        assert c.post("/api/export-settings", json={**saved, "crop_square": "yes"}).status_code == 422
        path.write_text("{not json", encoding="utf-8")
        assert c.get("/api/export-settings").json()["min_side"] == 0  # unreadable: defaults
        path.write_text(json.dumps({"trigger": "kept", "min_side": "wide", "resize_long_edge": 5, "crop_square": True}),
                        encoding="utf-8")
        got = c.get("/api/export-settings").json()
        assert (got["trigger"], got["min_side"], got["resize_long_edge"], got["crop_square"]) == ("kept", 0, None, True)
        path.write_text("[1, 2]", encoding="utf-8")
        assert c.get("/api/export-settings").json()["trigger"] == ""


# ---- a full export ---------------------------------------------------------------------------------------


def _mixed_run(tmp_path):
    pics = {
        "plain.png": solid(RED, (300, 200)),
        "photo.jpg": solid(BLUE, (320, 240), "JPEG"),
        "turned.jpg": stored_rotated(two_tone((240, 320)), "JPEG"),
        "tiny.png": solid(GREEN, (40, 40)),
        "plain.webp": solid(GREEN, (300, 200), "WEBP"),  # same stem as plain.png
        "broken.png": b"not a picture at all",
    }
    return make_run(tmp_path, "run1", pics), pics


def test_a_full_export_writes_pictures_and_captions_and_leaves_the_run_alone(tmp_path):
    folder, pics = _mixed_run(tmp_path)
    before = tree_bytes(folder)
    svc = ExportFake()
    target = tmp_path / "ds"
    with client(tmp_path, svc) as c:
        r = start(c, "run1", target, trigger="ohwx woman", min_side=100)
        assert r.status_code == 200, r.text
        answer = r.json()
        assert answer["total"] == 6 and answer["estimate_s"] == round(6 * de.SECONDS_PER_IMAGE)
        job = wait_export(c, answer["id"])
    assert job["status"] == "done" and job["done"] == 6 and job["total"] == 6
    assert job["written"] == 4 and job["skipped"] == {"small": 1, "refused": 0, "failed": 1}
    assert job["target"] == str(target.resolve())
    names = sorted(p.name for p in target.iterdir())
    stems = sorted({p.stem for p in target.iterdir()})
    assert len(stems) == 4 and all(f"{s}.txt" in names for s in stems)
    assert len(names) == 8 and "tiny.png" not in names and "tiny.txt" not in names
    # byte-identical copies when nothing changes; each caption is "trigger, caption", UTF-8
    assert (target / "plain.png").read_bytes() == pics["plain.png"]
    assert (target / "photo.jpg").read_bytes() == pics["photo.jpg"]
    assert (target / "plain.txt").read_text(encoding="utf-8") == "ohwx woman, A caption of plain."
    # the webp with the same stem got its own name; it is copied as it is (nothing to change)
    assert sum(1 for p in target.iterdir() if p.suffix == ".webp") == 1
    # the EXIF-rotated photo was written upright (and stayed JPEG)
    turned = Image.open(target / "turned.jpg")
    assert turned.format == "JPEG" and turned.size == (240, 320) and not turned.getexif().get(0x0112)
    assert tree_bytes(folder) == before  # the run folder is untouched
    assert svc.box_calls == 0 and all(p == CAPTION_PROMPT for p in svc.prompts)


def test_crop_and_resize_use_the_models_box_and_fall_back_to_the_centre(tmp_path):
    make_run(tmp_path, "run1", {"p.png": stored_rotated(two_tone((200, 300))), "sq.png": solid(RED, (120, 120))})
    svc = ExportFake()
    svc.box = (0.0, 0.7, 1.0, 1.0)  # the bottom of the upright picture
    with client(tmp_path, svc) as c:
        job = wait_export(c, start(c, "run1", tmp_path / "a", crop_square=True, resize_long_edge=100,
                                   caption_prompt="Describe it.").json()["id"])
        assert job["status"] == "done" and job["written"] == 2
        assert svc.box_calls == 1 and set(svc.prompts) == {"Describe it."}  # a square picture needs no box call
        svc.box_error = ModelError("no")  # the box call fails: the centre crop is used, the picture still exported
        job = wait_export(c, start(c, "run1", tmp_path / "b", crop_square=True).json()["id"])
        assert job["status"] == "done" and job["written"] == 2 and job["skipped"]["failed"] == 0
    img = Image.open(tmp_path / "a" / "p.png")
    assert img.size == (100, 100) and img.getpixel((50, 5)) == RED and img.getpixel((50, 95)) == RED
    assert Image.open(tmp_path / "a" / "sq.png").size == (100, 100)
    centre = Image.open(tmp_path / "b" / "p.png")
    assert centre.size == (200, 200) and centre.getpixel((100, 10)) == BLUE and centre.getpixel((100, 150)) == RED


def test_refused_and_empty_captions_are_counted_and_nothing_is_written_for_them(tmp_path):
    make_run(tmp_path, "run1", {"a.png": solid(RED), "b.png": solid(RED, (210, 150)), "c.png": solid(RED, (220, 150))})
    svc = ExportFake()
    svc.captions = {"a": "", "b": ""}
    target = tmp_path / "ds"
    with client(tmp_path, svc) as c:
        job = wait_export(c, start(c, "run1", target).json()["id"])
    assert job["status"] == "done" and job["written"] == 1 and job["skipped"]["refused"] == 2
    assert sorted(p.name for p in target.iterdir()) == ["c.png", "c.txt"]


def test_the_hidden_and_low_confidence_matches_are_not_exported(tmp_path):
    pics = {f"{n}.png": solid(RED, (200 + i, 150)) for i, n in enumerate("abc")}
    make_run(tmp_path, "run1", pics,
             [entry("a.png", 0.95), entry("b.png", 0.5), entry("c.png", 0.99, replaced_by="a.png")])
    with client(tmp_path, ExportFake()) as c:
        r = start(c, "run1", tmp_path / "ds", min_confidence=0.8)
        assert r.json()["total"] == 1
        wait_export(c, r.json()["id"])
    assert sorted(p.name for p in (tmp_path / "ds").iterdir()) == ["a.png", "a.txt"]


def test_start_refusals_leave_no_trace(tmp_path):
    make_run(tmp_path, "run1", {"a.png": solid(RED)})
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "keep.txt").write_text("mine")
    with client(tmp_path, ExportFake()) as c:
        r = start(c, "run1", tmp_path / "full")
        assert r.status_code == 409 and r.json()["detail"] == "Pick an empty folder."
        assert start(c, "run1", tmp_path / "out" / "run1" / "sub").status_code == 422
        assert start(c, "run1", Path(REPO_ROOT) / "ds").status_code == 422
        assert start(c, "run1", Path(tmp_path.anchor)).status_code == 422
        assert start(c, "nope", tmp_path / "ds").status_code == 404
        assert start(c, "run1", tmp_path / "ds", min_confidence=2).status_code == 422
        assert start(c, "run1", tmp_path / "ds", tag="zzz").status_code == 422
        assert start(c, "run1", tmp_path / "ds", resize_long_edge=3).status_code == 422
    assert [p.name for p in (tmp_path / "full").iterdir()] == ["keep.txt"]
    assert not (tmp_path / "out" / "run1" / "sub").exists() and not (Path(REPO_ROOT) / "ds").exists()
    assert not (tmp_path / "ds").exists()


def test_an_export_with_no_matching_pictures_is_refused_before_a_folder_is_made(tmp_path):
    make_run(tmp_path, "run1", {"a.png": solid(RED)}, [entry("a.png", 0.5)])
    with client(tmp_path, ExportFake()) as c:
        r = start(c, "run1", tmp_path / "ds", min_confidence=0.9)
        assert r.status_code == 422 and not (tmp_path / "ds").exists()


def test_only_one_export_runs_at_a_time_and_cancel_stops_after_the_pictures_in_progress(tmp_path):
    make_run(tmp_path, "run1", {f"p{i}.png": solid(RED, (200 + i, 150)) for i in range(8)})
    svc = ExportFake()
    svc.release.clear()  # hold the model
    with client(tmp_path, svc) as c:
        first = start(c, "run1", tmp_path / "one").json()
        end = time.monotonic() + 10
        while svc.started < de.EXPORT_PARALLEL:
            assert time.monotonic() < end
            time.sleep(0.01)
        assert start(c, "run1", tmp_path / "two").status_code == 409
        assert not (tmp_path / "two").exists()
        assert c.get("/api/export-running").json()["export"]["id"] == first["id"]  # a reloaded page can follow it
        mid = c.get(f"/api/export/{first['id']}").json()
        assert mid["status"] == "running" and mid["done"] == 0 and mid["total"] == 8
        cancelling = c.post(f"/api/export/{first['id']}/cancel").json()
        assert cancelling["status"] == "running" and cancelling["message"].startswith("Cancelling")
        assert c.get(f"/api/export/{first['id']}").json()["message"].startswith("Cancelling")  # kept while it ends
        svc.release.set()
        job = wait_export(c, first["id"])
        assert job["status"] == "cancelled" and job["written"] == job["done"] == de.EXPORT_PARALLEL
        assert svc.started == de.EXPORT_PARALLEL  # nothing new was started after the cancel
        assert len(list((tmp_path / "one").glob("*.png"))) == de.EXPORT_PARALLEL  # files already written stay
        assert c.post(f"/api/export/{first['id']}/cancel").json()["status"] == "cancelled"
        assert c.post("/api/export/nope/cancel").status_code == 404 and c.get("/api/export/nope").status_code == 404
        assert c.get("/api/export-running").json() == {"export": None}
        # and the next export may start
        assert wait_export(c, start(c, "run1", tmp_path / "three").json()["id"])["status"] == "done"


def test_a_model_server_that_goes_down_ends_the_export_as_failed(tmp_path):
    make_run(tmp_path, "run1", {f"p{i}.png": solid(RED, (200 + i, 150)) for i in range(4)})
    svc = ExportFake()
    svc.caption_error = ModelServerDown("down")
    with client(tmp_path, svc) as c:
        job = wait_export(c, start(c, "run1", tmp_path / "ds").json()["id"])
    assert job["status"] == "failed" and "model server is down" in job["message"].lower() and job["written"] == 0
    assert list((tmp_path / "ds").iterdir()) == []


def test_one_failing_picture_is_counted_and_the_rest_go_on(tmp_path):
    make_run(tmp_path, "run1", {"a.png": solid(RED), "b.png": solid(RED, (210, 150))},
             [entry("a.png"), entry("b.png"), entry("gone.png")])  # gone.png is not in the folder: not listed at load
    svc = ExportFake()
    svc.caption_error = ModelError("bad answer")
    with client(tmp_path, svc) as c:
        job = wait_export(c, start(c, "run1", tmp_path / "ds").json()["id"])
    assert job["status"] == "done" and job["skipped"]["failed"] == 2 and job["written"] == 0
    assert "caption of" not in json.dumps(job)  # nothing but counts in the report


def test_a_match_whose_file_leaves_the_run_folder_is_never_read(tmp_path, monkeypatch):
    make_run(tmp_path, "run1", {"a.png": solid(RED), "b.png": solid(RED, (210, 150))}, [entry("a.png"), entry("b.png")])
    real = RunStorage.file_path

    def file_path(self, name):  # what file_path answers for a link to a file outside the run folder
        return None if name == "b.png" else real(self, name)

    monkeypatch.setattr(RunStorage, "file_path", file_path)
    svc = ExportFake()
    with client(tmp_path, svc) as c:
        job = wait_export(c, start(c, "run1", tmp_path / "ds").json()["id"])
    assert job["written"] == 1 and job["skipped"]["failed"] == 1
    assert sorted(f.name for f in (tmp_path / "ds").iterdir()) == ["a.png", "a.txt"]


def test_a_cancel_waits_for_a_picture_write_in_progress(tmp_path, monkeypatch):
    import asyncio

    folder = make_run(tmp_path, "run1", {"a.png": solid(RED)}, [entry("a.png")])
    started, release = threading.Event(), threading.Event()
    real = de.write_pair

    def slow_write(*args):
        started.set()
        release.wait(5)
        real(*args)

    monkeypatch.setattr(de, "write_pair", slow_write)
    item = de.Item("a.png", (folder / "a.png").resolve(), "a", de._ident((folder / "a.png").resolve()))
    target = tmp_path / "ds"
    target.mkdir()

    async def main():
        job = de.Job("j", "run1", target, [item], de.ExportOptions(), "p", 1)
        task = asyncio.ensure_future(de._run_job(job, ExportFake()))
        while not started.is_set():
            assert not task.done(), job.view()
            await asyncio.sleep(0.01)
        task.cancel()
        threading.Timer(0.3, release.set).start()
        with pytest.raises(asyncio.CancelledError):
            await task
        return job

    job = asyncio.run(main())
    assert job.status == "cancelled" and sorted(f.name for f in target.iterdir()) == ["a.png", "a.txt"]


def test_a_cmyk_picture_loses_its_cmyk_profile_when_it_becomes_rgb():
    img = Image.new("CMYK", (40, 30), (0, 255, 255, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", icc_profile=b"fake cmyk profile")
    out, ext = de.render_image(buf.getvalue(), False, None, 20)
    with Image.open(io.BytesIO(out)) as res:
        assert ext == ".jpg" and res.mode in ("RGB", "L") and "icc_profile" not in res.info
    rgb = io.BytesIO()
    Image.new("RGB", (40, 30), RED).save(rgb, format="JPEG", icc_profile=b"fake rgb profile")
    out, _ = de.render_image(rgb.getvalue(), False, None, 20)
    with Image.open(io.BytesIO(out)) as res:
        assert res.info.get("icc_profile") == b"fake rgb profile"


def test_saving_export_settings_is_for_this_pc_only(tmp_path):
    svc = ExportFake()
    with client(tmp_path, svc, host="203.0.113.5") as c:
        assert c.post("/api/export-settings", json={"trigger": "x"}).status_code == 403
    with client(tmp_path, svc) as c:
        assert c.post("/api/export-settings", json={"trigger": "x"}, headers={"x-forwarded-for": "1.2.3.4"}).status_code == 403
        assert c.post("/api/export-settings", json={"trigger": "x"}).status_code == 200


def test_a_file_replaced_after_the_check_is_refused_not_read(tmp_path):
    a = tmp_path / "a.png"
    a.write_bytes(solid(RED))
    ident = de._ident(a.resolve())
    assert de._read_still_inside(a.resolve(), ident) == a.read_bytes()
    other = tmp_path / "other.png"
    other.write_bytes(solid(BLUE))
    a.unlink()
    other.rename(a)  # same name, another file
    with pytest.raises(OSError):
        de._read_still_inside(a.resolve(), ident)


def test_a_file_that_could_not_be_checked_at_the_start_is_never_read(tmp_path):
    a = tmp_path / "a.png"
    a.write_bytes(solid(RED))
    with pytest.raises(OSError):
        de._read_still_inside(a.resolve(), None)
