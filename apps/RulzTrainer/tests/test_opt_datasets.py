"""Speed fixes in the new UI's datasets service that must leave every answer as it was: the pictures page keeps the
media listing of the last few datasets while the folder's stamp holds, and the caption loops resolve the dataset folder
once. Counted (walks, realpath calls), never timed; on the fake datasets of tests/test_app_datasets.py."""
import copy
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_app_datasets import World, anna, img  # noqa: E402
from test_app_ds_fixes import junction  # noqa: E402

from rulztrainer.app import datasets  # noqa: E402


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def counted_media(w, monkeypatch) -> list:
    calls: list = []
    svc = w.svc()
    real = svc.api.media

    def media(folder, cdir=""):
        calls.append((str(folder), cdir))
        return real(folder, cdir)

    monkeypatch.setattr(svc.api, "media", media)
    return calls


def page(w, ident, offset=0, limit=96) -> dict:
    return w.call("GET", f"/datasets/{ident}/pictures?offset={offset}&limit={limit}").json()


def names(body) -> list[str]:
    return [p["name"] for p in body["pictures"]]


# ---------------------------------------------------------------- P34: the media listing


def test_paging_through_a_dataset_walks_it_once(w, monkeypatch):
    ds = anna(w)
    for i in range(6):
        img(ds / f"p{i}.png", f"caption {i}")
    ident = w.ident(ds)
    calls = counted_media(w, monkeypatch)
    pages = [page(w, ident, offset, 3) for offset in (0, 3, 6, 0, 3)]
    assert len(calls) == 1, calls
    assert [n for p in pages[:3] for n in names(p)] == names(page(w, ident))
    assert pages[0] == pages[3] and pages[1] == pages[4] and pages[0]["total"] == 9


def test_the_answer_is_what_a_fresh_walk_gives(w, monkeypatch):
    """With the kept listing and without it (every request walks), the page is the same."""
    ds = anna(w)
    (ds / "clip.mp4").write_bytes(b"v")
    (ds / "line.mp3").write_bytes(b"s")
    img(ds / "control" / "a.png")
    ident = w.ident(ds)
    kept = [page(w, ident, o, 2) for o in (0, 2, 4)] + [page(w, ident, 0, 2)]
    svc = w.svc()
    monkeypatch.setattr(svc, "_media_of", lambda entry, cdir: tuple(svc.api.media(entry["abs"], cdir)))
    fresh = [page(w, ident, o, 2) for o in (0, 2, 4)] + [page(w, ident, 0, 2)]
    assert kept == fresh and kept[0]["videos"] == 1 and kept[0]["recordings"] == 1


def test_a_file_added_removed_or_renamed_anywhere_is_seen_by_the_next_request(w):
    ds = anna(w)
    ident = w.ident(ds)
    assert names(page(w, ident)) == ["a.png", "b.png", "sub/c.png"]
    img(ds / "sub" / "deeper" / "d.png", "deep")  # added, two folders down
    assert names(page(w, ident)) == ["a.png", "b.png", "sub/c.png", "sub/deeper/d.png"]
    (ds / "sub" / "c.png").rename(ds / "sub" / "z.png")  # renamed in a subfolder
    assert names(page(w, ident)) == ["a.png", "b.png", "sub/deeper/d.png", "sub/z.png"]
    (ds / "sub" / "deeper" / "d.png").unlink()  # removed
    assert names(page(w, ident)) == ["a.png", "b.png", "sub/z.png"]
    (ds / "b.png").write_bytes(b"x" * 5000)  # a picture changed in place: its size shows
    assert next(p for p in page(w, ident)["pictures"] if p["name"] == "b.png")["bytes"] == 5000
    (ds / "clip.mp4").write_bytes(b"v")  # a clip counts in the same listing
    assert page(w, ident)["videos"] == 1
    (ds / "clip.mp4").unlink()
    assert page(w, ident)["videos"] == 0


def test_an_upload_a_copy_and_a_caption_are_seen_by_the_next_request(w, tmp_path):
    ds = anna(w)
    ident = w.ident(ds)
    assert page(w, ident)["total"] == 3
    data = b"\x89PNG\r\n\x1a\n" + os.urandom(40)
    r = w.client.put(f"/api/v1/datasets/{ident}/upload?name=up.png&offset=0&total={len(data)}", content=data,
                     headers=w.token)
    assert r.status_code == 200 and r.json()["done"] is True
    body = page(w, ident)
    assert body["total"] == 4 and "up.png" in names(body)
    src = tmp_path / "source"
    img(src / "s1.png", "from elsewhere")
    img(src / "s2.png")
    w.call("POST", f"/datasets/{ident}/copy-from", {"path": str(src)}, ok=(200, 202))
    deadline = 0
    while page(w, ident)["total"] != 6 and deadline < 200:
        deadline += 1
        import time

        time.sleep(0.05)
    assert page(w, ident)["total"] == 6
    stamp = page(w, ident)["pictures"][1]["caption"]["stamp"]
    assert stamp == "none"
    r = w.call("PUT", f"/datasets/{ident}/caption/b.png", {"text": "new words", "stamp": "none", "file": "b.txt"})
    body = page(w, ident)
    assert next(p for p in body["pictures"] if p["name"] == "b.png")["caption"]["text"] == "new words"
    plan = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "words", "replace": "things"}).json()
    done = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "words", "replace": "things", "apply": True,
                                                              "token": plan["token"]}).json()
    assert done["count"] == 1
    assert next(p for p in page(w, ident)["pictures"] if p["name"] == "b.png")["caption"]["text"] == "new things"


def test_a_control_folder_change_is_seen_by_the_next_request(w):
    ds = anna(w)
    img(ds / "control" / "a.png")
    img(ds / "control" / "b.png")
    ident = w.ident(ds)
    plain = page(w, ident)
    assert plain["total"] == 5 and plain["pairs"] is None
    w.change({"datasets": [{"path": str(ds), "control_dir": "control"}]})
    paired = page(w, ident)
    assert paired["total"] == 3 and paired["pairs"] is not None and "control/a.png" not in names(paired)
    w.change({"datasets": [{"path": str(ds)}]})
    assert page(w, ident) == plain


def test_the_kept_listings_are_few_and_never_shared(w, tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "MEDIA_KEPT", 2)
    made = [anna(w, f"set{i}") for i in range(4)]
    for ds in made:
        w.call("POST", "/datasets/add", {"path": str(ds)}, ok=(200, 400))
    calls = counted_media(w, monkeypatch)
    for ds in made:
        page(w, w.ident(ds))
    assert len(w.svc()._media) <= 2
    first = len(calls)
    page(w, w.ident(made[-1]))
    assert len(calls) == first  # the newest is still kept
    page(w, w.ident(made[0]))
    assert len(calls) == first + 1  # the oldest was let go: walked again
    # what a caller does to a list it got does not reach the kept one
    svc = w.svc()
    entry = svc.resolve(w.ident(made[-1]))
    imgs, vids, *rest = svc._media_of(entry, "")
    imgs.clear()
    again = svc._media_of(entry, "")[0]
    assert len(again) == 3


# ---------------------------------------------------------------- P36: the folder resolved once per loop


class Realpaths:
    """Counts the resolutions of the dataset folder that datasets.py itself asks for (the classic side's write guard
    resolves it too, for its own reasons; that is webui's)."""

    def __init__(self, monkeypatch, folder: Path):
        self.folder = os.path.normcase(os.path.realpath(folder))
        self.of_folder = 0
        real = os.path.realpath

        def counted(path, *a, **k):
            out = real(path, *a, **k)
            if os.path.normcase(out) == self.folder and sys._getframe(1).f_code.co_filename == datasets.__file__:
                self.of_folder += 1
            return out

        monkeypatch.setattr(os.path, "realpath", counted)


def test_inside_answers_as_it_did(tmp_path):
    ds = tmp_path / "ds"
    img(ds / "a.png")
    out = tmp_path / "out"
    img(out / "o.png")
    root = datasets.real_root(ds)
    cases = [ds / "a.png", ds / "gone.txt", ds, out / "o.png", tmp_path / "ds2" / "x", ds / ".." / "out" / "o.png"]
    for case in cases:
        old = datasets.os.path.normcase(os.path.realpath(case)).startswith(
            datasets.os.path.normcase(os.path.realpath(ds)).rstrip("\\/") + os.sep)
        assert datasets.inside(case, ds) is old
        assert datasets.inside(case, ds, root) is old


def test_a_page_a_preview_and_an_apply_resolve_the_folder_once(w, monkeypatch):
    ds = anna(w)
    for i in range(10):
        img(ds / f"q{i}.png", f"car number {i}")
    ident = w.ident(ds)
    count = Realpaths(monkeypatch, ds)
    body = page(w, ident)
    assert body["total"] == 13
    assert count.of_folder <= 4, count.of_folder  # (a few, whatever the count of pictures; the old code: one each)
    count.of_folder = 0
    plan = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "car", "replace": "bike"}).json()
    assert plan["count"] >= 12
    assert count.of_folder <= 4, count.of_folder
    count.of_folder = 0
    done = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "car", "replace": "bike", "apply": True,
                                                              "token": plan["token"]}).json()
    assert done["count"] == plan["count"]
    assert count.of_folder <= 4, count.of_folder


def test_a_caption_that_leads_out_of_the_dataset_is_still_refused_in_every_loop(w, tmp_path):
    ds = anna(w)
    out = tmp_path / "secret"
    img(out / "p.png", "secret words")
    junction(out, ds / "j")
    ident = w.ident(ds)
    body = page(w, ident)
    pic = next(p for p in body["pictures"] if p["name"] == "j/p.png")
    assert pic["caption"]["text"] == "" and pic["caption"].get("error")
    plan = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "secret", "replace": "x"}).json()
    assert plan["count"] == 0
    plan = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "car", "replace": "bike"}).json()
    done = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "car", "replace": "bike", "apply": True,
                                                              "token": plan["token"]}).json()
    assert done["count"] == plan["count"] == 2
    assert (out / "p.txt").read_text(encoding="utf-8") == "secret words"


def test_the_page_is_the_same_as_with_the_folder_resolved_for_each_caption(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    new = page(w, ident)
    svc = w.svc()
    real = svc.caption_of
    monkeypatch.setattr(svc, "caption_of", lambda img, wins, folder, root=None: real(img, wins, folder))
    assert page(w, ident) == new
    assert copy.deepcopy(new)["pictures"][0]["caption"]["text"] == "a red car"
