"""1.20.0 feature 7: what past searches already saved (library.py): reading it, the fingerprints worked out once and kept
in fingerprints.json, which pictures are the same, and the list of skipped ones."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
from pathlib import Path

import pytest
from PIL import Image
from review_support import RED, png, tree_bytes
from test_neardup import encode, photo

from crawler_app import library, neardup, storage
from crawler_app.fetcher import check_image_bytes
from crawler_app.library import (
    AlreadySaved, Picture, PrintIndex, SavedIndex, already_saved_view, fill_prints, keep_prints, known_prints, past_runs,
    pictures_of, read_already_saved, saved_pictures,
)
from crawler_app.neardup import Fingerprint, fingerprint, near
from crawler_app.runs import ByteBudget
from crawler_app.storage import RunStorage


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def old_run(tmp_path: Path, name: str, pictures: dict[str, bytes], dhash: bool = False, **extra) -> Path:
    """A past search as an older version left it (format 1: no fingerprints), unless `dhash`. `extra`: file -> more."""
    folder = tmp_path / "out" / name
    folder.mkdir(parents=True)
    matches = []
    for file, data in pictures.items():
        (folder / file).write_bytes(data)
        e = {"file": file, "url": "http://x/" + file, "page": "http://x/", "confidence": 0.9, "evidence": "",
             "sha256": sha(data), "width": 10, "height": 10, "original": False}
        if dhash and (fp := fingerprint(data)) is not None:
            e["dhash"] = fp.to_json()
        matches.append({**e, **extra.get(file.split(".")[0], {})})
    (folder / "matches.json").write_text(json.dumps({
        "started": "2026-11-01T10:00:00", "status": "done", "start_url": "http://x/", "threshold": 0.7,
        "tag": {"id": "red_shape", "rubric": "r"}, "matches": matches}), encoding="utf-8")
    return folder


class Filler:
    """fill_prints as a search calls it, counting the pictures decoded."""

    def __init__(self, path: Path, budget: int = 10**9):
        self.path, self.budget = path, ByteBudget(budget)
        self.decoded = 0
        self.steps: list[tuple[int, int]] = []
        self.go_on = lambda: True

    async def make(self, data):
        self.decoded += 1
        return await asyncio.to_thread(fingerprint, data)

    async def go(self):
        return self.go_on()

    async def fill(self, pictures):
        return await fill_prints(pictures, self.path, self.budget, self.make, self.go,
                                 lambda done, total: self.steps.append((done, total)))

    def __call__(self, pictures) -> str:
        return asyncio.run(self.fill(pictures))


# ---- reading past searches ------------------------------------------------------------------------------


def test_every_saved_picture_still_on_disk_is_read_and_nothing_else(tmp_path):
    a, b, c = encode(photo(1)), encode(photo(2)), encode(photo(3))
    old_run(tmp_path, "2026-11-01_1000_old_x", {"a.jpg": a, "gone.jpg": b})
    (tmp_path / "out" / "2026-11-01_1000_old_x" / "gone.jpg").unlink()
    new = old_run(tmp_path, "2026-11-02_1000_new_x", {"big.jpg": b, "small.jpg": c}, dhash=True,
                  small={"replaced_by": "big.jpg"})
    (new / "removed.json").write_text(json.dumps({"version": 1, "removed": {"big.jpg": {}}}), encoding="utf-8")
    (new / "_review").mkdir()  # near-misses do not count
    (new / "_review" / "nm.jpg").write_bytes(a)
    broken = tmp_path / "out" / "2026-11-03_1000_broken_x"
    broken.mkdir()
    (broken / "matches.json").write_text("{", encoding="utf-8")
    (tmp_path / "out" / "not a search").mkdir()
    (tmp_path / "out" / "a file.txt").write_text("x", encoding="utf-8")
    out = tmp_path / "out"
    names = past_runs(out)
    assert names == ["not a search", "2026-11-03_1000_broken_x", new.name, "2026-11-01_1000_old_x"]
    got = saved_pictures(out, new.name)
    assert [(p.run, p.file, p.sha256) for p in got] == [(new.name, "big.jpg", sha(b)), (new.name, "small.jpg", sha(c))]
    assert all(p.fp is not None and p.path is None for p in got)
    [old] = saved_pictures(out, "2026-11-01_1000_old_x")
    assert old.sha256 == sha(a) and old.fp is None and old.path.name == "a.jpg"
    assert saved_pictures(out, "not a search") == []
    with pytest.raises(ValueError):
        saved_pictures(out, broken.name)
    assert past_runs(tmp_path / "nowhere") == []
    assert [p.file for p in pictures_of(RunStorage.load(new), ["small.jpg", "other.jpg"])] == ["small.jpg"]


def test_odd_values_in_a_matches_json_are_ignored(tmp_path):
    a = encode(photo(1))
    odd = [{"hash": "f" * 40, "width": 5, "height": 5}, {"hash": "ff00ff00", "width": 0, "height": 5}, "x", 7,
           {"hash": "ff00ff00", "width": float("inf"), "height": 5}, {"hash": "-ff00ff00", "width": 5, "height": 5},
           {"hash": "ff00ff00", "width": 10**400, "height": 1}]
    folder = old_run(tmp_path, "r", {f"p{i}.jpg": a for i in range(len(odd))},
                     **{f"p{i}": {"dhash": d, "sha256": i} for i, d in enumerate(odd)})
    got = saved_pictures(tmp_path / "out", folder.name)
    assert len(got) == len(odd) and all(p.fp is None and p.sha256 == "" and p.path is not None for p in got)


# ---- fingerprints, made once --------------------------------------------------------------------------------


def test_missing_fingerprints_are_made_once_and_kept(tmp_path):
    a, flat = encode(photo(1)), png(RED)
    out, path = tmp_path / "out", tmp_path / "fingerprints.json"
    one = old_run(tmp_path, "r1", {"a.jpg": a, "flat.png": flat})
    two = old_run(tmp_path, "r2", {"again.jpg": a})
    before = tree_bytes(out)
    fill = Filler(path)
    pictures = saved_pictures(out, "r1") + saved_pictures(out, "r2")
    assert fill(pictures) == ""
    assert fill.decoded == 2 and sorted(fill.steps) == [(0, 2), (1, 2), (2, 2)]  # the same content is decoded once
    assert pictures[0].fp == pictures[2].fp == fingerprint(a) and pictures[1].fp is None
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "version": 1, "prints": {sha(a): fingerprint(a).to_json(), sha(flat): None}}
    later = Filler(path)
    pictures = saved_pictures(out, "r1") + saved_pictures(out, "r2")
    assert later(pictures) == "" and later.decoded == 0 and later.steps == []  # "no usable one" is remembered too
    assert pictures[0].fp == fingerprint(a)
    assert tree_bytes(out) == before and one.is_dir() and two.is_dir()
    assert not list(tmp_path.glob("*.part"))


def test_a_file_changed_by_hand_does_not_pass_for_the_saved_picture(tmp_path):
    a, b = encode(photo(1)), encode(photo(2))
    folder = old_run(tmp_path, "r1", {"a.jpg": a})
    (folder / "a.jpg").write_bytes(b)
    old_run(tmp_path, "r2", {"a.jpg": a})
    path = tmp_path / "fingerprints.json"
    pictures = saved_pictures(tmp_path / "out", "r1") + saved_pictures(tmp_path / "out", "r2")
    assert Filler(path)(pictures) == ""
    assert [p.fp for p in pictures] == [fingerprint(b), fingerprint(a)]
    assert known_prints(path, [sha(a), sha(b)]) == {sha(a): fingerprint(a), sha(b): fingerprint(b)}


def test_a_picture_that_cannot_be_read_is_left_for_the_next_time(tmp_path):
    a = encode(photo(1))
    folder = old_run(tmp_path, "r1", {"a.jpg": a})
    path = tmp_path / "fingerprints.json"
    [p] = saved_pictures(tmp_path / "out", "r1")
    (folder / "a.jpg").unlink()
    fill = Filler(path, budget=1)
    assert fill([p]) == "" and p.fp is None and fill.decoded == 0 and not path.exists()
    assert fill.budget.free == fill.budget.total


def test_a_damaged_file_is_moved_aside_and_rebuilt(tmp_path):
    a = encode(photo(1))
    old_run(tmp_path, "r1", {"a.jpg": a})
    path = tmp_path / "fingerprints.json"
    for n, text in enumerate(("{", "[]", '{"version": 1}', '{"version": "1", "prints": {}}'), 1):
        path.write_text(text, encoding="utf-8")
        fill = Filler(path)
        assert fill(saved_pictures(tmp_path / "out", "r1")) == "" and fill.decoded == 1
        assert known_prints(path, [sha(a)]) == {sha(a): fingerprint(a)}
        aside = list(tmp_path.glob("fingerprints.json.bad-*"))
        assert len(aside) == n and text in [f.read_text(encoding="utf-8") for f in aside]
    # one damaged entry costs that one only
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["prints"].update({sha(a): {"hash": "x"}, "other": None})
    path.write_text(json.dumps(doc), encoding="utf-8")
    fill = Filler(path)
    assert fill(saved_pictures(tmp_path / "out", "r1")) == "" and fill.decoded == 1
    assert known_prints(path, [sha(a), "other", "unknown"]) == {sha(a): fingerprint(a), "other": None}
    assert len(list(tmp_path.glob("fingerprints.json.bad-*"))) == 4


def test_a_newer_versions_file_is_neither_used_nor_changed(tmp_path):
    a = encode(photo(1))
    old_run(tmp_path, "r1", {"a.jpg": a})
    path = tmp_path / "fingerprints.json"
    text = json.dumps({"version": 2, "prints": {sha(a): None}})
    path.write_text(text, encoding="utf-8")
    fill = Filler(path)
    pictures = saved_pictures(tmp_path / "out", "r1")
    assert "another version" in fill(pictures)
    assert pictures[0].fp == fingerprint(a) and path.read_text(encoding="utf-8") == text
    assert [p.name for p in tmp_path.iterdir() if p.name != "out"] == ["fingerprints.json"]


def test_a_file_that_cannot_be_written_or_read_costs_only_time(tmp_path, monkeypatch):
    a = encode(photo(1))
    old_run(tmp_path, "r1", {"a.jpg": a})
    path = tmp_path / "fingerprints.json"
    keep_prints(path, {"kept": None})
    before = path.read_bytes()

    def refuse(tmp, target):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as m:
        m.setattr(storage, "replace_retrying", refuse)
        pictures = saved_pictures(tmp_path / "out", "r1")
        assert "could not be written" in Filler(path)(pictures) and pictures[0].fp == fingerprint(a)
    assert path.read_bytes() == before and not list(tmp_path.glob("*.part"))
    path.unlink()
    path.mkdir()  # a folder in its place: neither read nor written, nor moved
    pictures = saved_pictures(tmp_path / "out", "r1")
    assert Filler(path)(pictures) != "" and pictures[0].fp == fingerprint(a) and path.is_dir()


def test_the_file_is_bounded_and_the_newest_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "MAX_PRINTS", 3)
    path = tmp_path / "fingerprints.json"
    assert keep_prints(path, {"a": None, "b": None, "c": None}) == ""
    assert keep_prints(path, {"a": None, "d": None}) == ""
    assert list(json.loads(path.read_text(encoding="utf-8"))["prints"]) == ["c", "a", "d"]


def test_the_work_stops_when_told_to_or_cancelled_and_keeps_what_it_made(tmp_path):
    pics = {f"p{i}.jpg": encode(photo(i, (300, 225))) for i in range(12)}
    old_run(tmp_path, "r1", pics)
    path = tmp_path / "fingerprints.json"
    fill = Filler(path)
    fill.go_on = lambda: fill.decoded < 4
    assert fill(saved_pictures(tmp_path / "out", "r1")) == ""
    n = fill.decoded
    assert 4 <= n < 12 and len(json.loads(path.read_text(encoding="utf-8"))["prints"]) == n
    assert fill.budget.free == fill.budget.total

    async def cancelled():
        second = Filler(path)
        real = second.make

        async def make(data):
            if second.decoded >= 2:
                await asyncio.sleep(60)
            return await real(data)

        second.make = make
        task = asyncio.ensure_future(second.fill(saved_pictures(tmp_path / "out", "r1")))
        while second.decoded < 2:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert second.budget.free == second.budget.total
        return second.decoded

    more = asyncio.run(cancelled())
    assert len(json.loads(path.read_text(encoding="utf-8"))["prints"]) == n + more


def test_memory_stays_inside_the_budget_and_long_work_is_kept_on_the_way(tmp_path, monkeypatch):
    pics = {f"p{i}.jpg": encode(photo(i, (300, 225))) for i in range(8)}
    old_run(tmp_path, "r1", pics)
    path = tmp_path / "fingerprints.json"
    monkeypatch.setattr(library, "KEEP_EVERY_S", 0.0)
    kept: list[int] = []
    real = library.keep_prints
    monkeypatch.setattr(library, "keep_prints", lambda p, made: (kept.append(len(made)), real(p, made))[1])
    fill = Filler(path, budget=1)  # every picture is bigger: one at a time
    now, most = [0], [0]
    make = fill.make

    async def counted(data):
        now[0] += 1
        most[0] = max(most[0], now[0])
        try:
            return await make(data)
        finally:
            now[0] -= 1

    fill.make = counted
    assert fill(saved_pictures(tmp_path / "out", "r1")) == ""
    assert most[0] == 1 and fill.budget.free == fill.budget.total == 1
    assert len(kept) > 1 and sum(kept) == 8 and len(known_prints(path, map(sha, pics.values()))) == 8


# ---- which pictures are the same --------------------------------------------------------------------------------


@pytest.mark.parametrize("distance", [4, 8])
def test_the_index_finds_exactly_the_near_ones(distance):
    rnd = random.Random(3)
    index, prints = PrintIndex(distance), []
    for _ in range(60):
        base = rnd.getrandbits(64)
        for flips in (0, 1, distance, distance + 1, 14):
            h = base
            for bit in rnd.sample(range(64), flips):
                h ^= 1 << bit
            prints.append(Fingerprint(h, rnd.choice((400, 404, 420)), 300))
    assert [index.add(fp) for fp in prints] == list(range(len(prints))) and len(index) == len(prints)
    for fp in prints:
        assert index.near(fp) == [n for n, q in enumerate(prints) if near(fp, q, distance)]


def test_only_the_same_content_or_a_copy_at_least_as_large_counts():
    big = photo(1)
    mid = encode(big.resize((800, 600)))
    index = SavedIndex([Picture("r", "small.jpg", "s", fingerprint(encode(big.resize((400, 300))))),
                        Picture("r", "mid.jpg", sha(mid), fingerprint(mid)),
                        Picture("r", "flat.png", sha(png(RED)), None)])
    assert index.has_prints and index.same(sha(mid)).file == "mid.jpg" and index.same("other") is None
    for copy in (encode(big.resize((800, 600)), quality=50), encode(big.resize((600, 450)), "WEBP", quality=60),
                 encode(big.resize((200, 150)))):
        assert index.copy_of(fingerprint(copy)).file == "mid.jpg"  # the largest one
    assert index.copy_of(fingerprint(encode(big))) is None  # larger than every saved copy
    assert index.copy_of(fingerprint(encode(photo(2, (400, 300))))) is None
    assert index.copy_of(fingerprint(encode(big.resize((500, 450))))) is None  # another shape
    assert index.copy_of(None) is None and index.same(sha(png(RED))).file == "flat.png"
    assert not SavedIndex().has_prints and SavedIndex().same("x") is None


# ---- already_saved.json -------------------------------------------------------------------------------------


def _img(n: int, url: str | None = None):
    return check_image_bytes(url or f"http://x/{n}.png", "http://x/", png((n, 0, 0)), 10**9)


def test_the_list_is_capped_and_written_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "MAX_LISTED", 2)
    listed = AlreadySaved()
    assert not listed.dirty and read_already_saved(tmp_path) == ({"version": 1, "total": 0, "pictures": []}, "")
    listed.add(_img(1, "data:image/png;base64,AAAA"), Picture("r", "a.png", "x"), True)
    for n in (2, 3):
        listed.add(_img(n), Picture("r", "a.png", "x"), False)
    listed.write(tmp_path)
    doc, problem = read_already_saved(tmp_path)
    assert not listed.dirty and problem == "" and doc["total"] == 3 and len(doc["pictures"]) == 2
    assert doc["pictures"][0] == {"url": "(inline data: image)", "page": "http://x/", "sha256": _img(1).sha256,
                                  "width": 200, "height": 150, "same": True, "run": "r", "file": "a.png"}
    before = (tmp_path / "already_saved.json").read_bytes()

    def fail(tmp, target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(storage, "replace_retrying", fail)
    listed.add(_img(4), Picture("r", "a.png", "x"), False)
    with pytest.raises(OSError):
        listed.write(tmp_path)
    assert listed.dirty and [p.name for p in tmp_path.iterdir()] == ["already_saved.json"]
    assert (tmp_path / "already_saved.json").read_bytes() == before


def test_the_page_gets_links_only_to_copies_that_are_there(tmp_path):
    folder = old_run(tmp_path, "red hair (best)", {"a b.png": png(RED), "gone.png": png(RED)})
    (folder / "gone.png").unlink()
    (tmp_path / "out" / "secret.png").write_bytes(b"x")
    outside = [("red hair (best)", "../secret.png"), ("..", "secret.png"), ("red hair (best)", str(tmp_path / "x")),
               ("red hair (best)", "..\\secret.png"), (None, 5), ("red hair (best)", ""), ("no such run", "a b.png")]
    if hasattr(os, "symlink") and os.name != "nt":
        (folder / "link.png").symlink_to(tmp_path / "out" / "secret.png")
        outside.append(("red hair (best)", "link.png"))
    inside = [("red hair (best)", "a b.png"), ("red hair (best)", "gone.png")]
    rows = [{"run": r, "file": f} for r, f in inside + outside]
    view = already_saved_view(tmp_path / "out", {"total": 99, "pictures": rows})
    assert view["total"] == 99 and view["problem"] == ""
    first, gone, *bad = view["pictures"]
    assert first == {"url": "", "page": "", "width": None, "height": None, "same": False, "run": "red hair (best)",
                     "file": "a b.png", "link": "/api/history/red%20hair%20%28best%29/files/a%20b.png"}
    assert gone["file"] == "gone.png" and gone["link"] is None
    assert all(p["link"] is None and "/" not in p["file"] and "\\" not in p["file"] and p["run"] != ".." for p in bad)


@pytest.mark.parametrize("text", ["{", "[]", '{"version": 2, "pictures": []}', '{"version": 1, "pictures": 5}'])
def test_a_list_that_cannot_be_read_says_so(tmp_path, text):
    (tmp_path / "already_saved.json").write_text(text, encoding="utf-8")
    doc, problem = read_already_saved(tmp_path)
    assert doc["pictures"] == [] and problem == library.ALREADY_PROBLEM
    assert (tmp_path / "already_saved.json").read_text(encoding="utf-8") == text


def test_a_flat_picture_has_no_fingerprint():
    assert fingerprint(encode(Image.new("RGB", (300, 200), "white"))) is None  # what the tests above rely on


def test_running_out_of_memory_is_no_answer_and_is_tried_again(tmp_path, monkeypatch):
    """"No usable fingerprint" is kept for good, so it must only be said of the picture, never of the computer."""
    out = old_run(tmp_path, "r1", {"a.jpg": encode(photo(1))}).parent
    real, broken = neardup.dhash, [True]

    def dhash(im):
        if broken:
            raise MemoryError
        return real(im)

    monkeypatch.setattr(neardup, "dhash", dhash)
    fill = Filler(tmp_path / "fingerprints.json")
    [p] = saved_pictures(out, "r1")
    assert fill([p]) == "" and p.fp is None and not fill.path.exists() and fill.budget.free == fill.budget.total
    broken.clear()
    assert fill([p]) == "" and p.fp is not None and fill.path.exists()
