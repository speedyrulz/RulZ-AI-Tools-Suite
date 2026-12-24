"""Dataset clean-up in place (docs/new-ui-contract.md, "Phase 5: Datasets"): the picture filters, setting single
pictures aside and bringing them back, and the caption findings of the Check tool. The files are the person's own, so
the moves are held to a byte-for-byte round trip and to never overwriting. The test world is slice 1's
(tests/test_app_datasets.World); nothing loads a model or touches a GPU."""
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer import captioncheck, lookfilter  # noqa: E402
from rulztrainer.app import dsscan  # noqa: E402
from test_app_datasets import World, img  # noqa: E402

ASIDE = "excluded_by_look"


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def tree(ds: Path) -> dict[str, bytes]:
    """Every file of the dataset with its bytes (not the cache of thumbnails and reports)."""
    return {p.relative_to(ds).as_posix(): p.read_bytes() for p in ds.rglob("*")
            if p.is_file() and ".rulz_cache" not in p.parts}


def set_aside(w, ident, names, ok=(200,)):
    plan = w.call("POST", f"/datasets/{ident}/pictures/move-out", {"names": names, "apply": False}, ok=ok)
    if plan.status_code != 200:
        return plan
    return w.call("POST", f"/datasets/{ident}/pictures/move-out",
                  {"names": names, "apply": True, "token": plan.json()["token"]}).json()


def restore(w, ident, names, ok=(200,)):
    r = w.call("POST", f"/datasets/{ident}/pictures/move-back", {"names": names}, ok=ok)
    return r.json() if r.status_code == 200 else r


def page(w, ident, **params):
    return w.call("GET", f"/datasets/{ident}/pictures", params=params).json()


def names_of(body):
    return [p["name"] for p in body["pictures"]]


def pics(w, name="kit"):
    ds = w.root / name
    img(ds / "a.png", "Kit in a RED coat")
    img(ds / "b.png", "", color=(1, 2, 3))
    img(ds / "c.png", color=(4, 5, 6))
    img(ds / "sub" / "d.png", "kit on a red\r\nchair", color=(7, 8, 9))
    return ds


# ---------------------------------------------------------------- caption findings


def test_repeated_captions_ignore_case_spacing_and_empty_ones():
    rows = [("a.png", "A dog,  running", False), ("b.png", "a dog, running\n", False), ("c.png", "a cat", False),
            ("d.png", "", False), ("e.png", "  ", False), ("f.json", '{"x": 1}', True), ("g.json", '{"x": 1}', True)]
    out = captioncheck.check(rows, 77)
    assert [r["pictures"] for r in out["repeated"]] == [["a.png", "b.png"], ["f.json", "g.json"]]
    assert out["repeated"][0]["text"] == "A dog,  running"


def test_common_words_need_ten_captions_and_leave_out_class_words_and_the_trigger():
    rows = [(f"{i}.png", f"ohwx woman, a beach photo number {i}", False) for i in range(9)]
    assert captioncheck.check(rows, None, "ohwx woman")["common"] == []  # (nine are too few)
    rows.append(("9.png", "ohwx woman, a person on the beach", False))
    common = {c["word"]: (c["count"], c["of"]) for c in captioncheck.check(rows, None, "ohwx woman")["common"]}
    assert common == {"beach": (10, 10), "number": (9, 10), "photo": (9, 10)}  # (90% is nearly every)
    # JSON captions count neither as captions nor as words
    rows = rows[:9] + [(f"j{i}.png", '{"beach": "beach"}', True) for i in range(5)]
    assert captioncheck.check(rows, None, "ohwx")["common"] == []


def test_too_long_counts_the_trigger_and_one_line_at_a_time():
    short, long = "word " * 70, "word " * 80
    rows = [("a.png", short, False), ("b.png", long, False), ("j.png", '{"k": "' + long + '"}', True)]
    out = captioncheck.check(rows, 77)
    assert [t["name"] for t in out["too_long"]] == ["b.png"] and out["too_long"][0]["tokens"] == 82
    assert [t["name"] for t in captioncheck.check(rows, 77, "one two three four five six")["too_long"]] == ["a.png",
                                                                                                        "b.png"]
    lines = [("a.png", short + "\n" + short, False)]
    assert captioncheck.check(lines, 77, caption_lines=True)["too_long"] == []
    assert captioncheck.check(lines, 77)["too_long"]
    assert captioncheck.check(rows, None)["too_long"] == []
    assert captioncheck.estimate_tokens("夕焼けの海") > captioncheck.estimate_tokens("sunset")


def test_token_limits_are_the_models_own():
    from rulztrainer import archs
    from rulztrainer.flux2 import loading as flux2
    from rulztrainer.flux3 import loading as flux3
    from rulztrainer.ideogram4 import loading as ideogram
    from rulztrainer.krea2 import loading as krea2
    from rulztrainer.mgit import loading as mgit
    from rulztrainer.pan2.model import MAX_TEXT_TOKENS as PAN2
    from rulztrainer.zimage import loading as zimage

    known = set(archs._ARCHS)
    assert set(captioncheck.FIXED_TOKENS) <= known and set(captioncheck.CAPPED_TOKENS) <= known
    for name, arch in archs._ARCHS.items():
        if arch.max_text_tokens:
            assert captioncheck.FIXED_TOKENS[name] == arch.max_text_tokens, name
    caps = captioncheck.CAPPED_TOKENS
    assert (caps["krea2"], caps["zimage"], caps["flux2_klein"]) == (krea2.MAX_TEXT_TOKENS, zimage.MAX_TOKENS,
                                                                    flux2.MAX_TOKENS)
    assert (caps["flux3_klein"], caps["ideogram4"], caps["ostris_mgit"], caps["pan2"]) == (
        flux3.MAX_TOKENS, ideogram.MAX_TEXT_TOKENS, mgit.MAX_TOKENS, PAN2)
    assert captioncheck.token_limit("sdxl", 1024) == 77
    assert captioncheck.token_limit("krea2", 1024) == 512 and captioncheck.token_limit("krea2", 128) == 128
    assert captioncheck.token_limit("qwen_image21", None) == 1024
    assert captioncheck.token_limit("pan2", 1024) == 1536 and captioncheck.token_limit("pan2", 600) == 600
    assert captioncheck.token_limit("", 1024) is None


def test_the_check_tool_has_caption_findings_without_a_saved_report(w):
    ds = w.root / "cap"
    for i in range(11):
        img(ds / f"{i}.png", "ohwx, a woman at the harbour", color=(i, 0, 0))
    ident = w.ident(ds)
    w.change({"datasets": [{"path": str(ds), "trigger": "harbour"}]})
    got = w.call("GET", f"/datasets/{ident}/check").json()
    assert got["report"] is None
    cap = got["captions"]
    assert len(cap["repeated"]) == 1 and len(cap["repeated"][0]["pictures"]) == 11
    assert [c["word"] for c in cap["common"]] == ["ohwx"]  # (the row's trigger is left out)
    assert cap["limit"] and cap["too_long"] == []
    # always current: an edited caption is seen at the next look
    (ds / "0.txt").write_text("something else", encoding="utf-8")
    assert len(w.call("GET", f"/datasets/{ident}/check").json()["captions"]["repeated"][0]["pictures"]) == 10
    assert not (ds / ".rulz_cache" / "check.json").exists()


# ---------------------------------------------------------------- the filters


def test_the_text_filter_covers_the_whole_dataset_across_pages(w):
    ds = w.root / "many"
    for i in range(30):
        img(ds / f"p{i:02d}.png", "plain" if i in (3, 4, 5, 6) else f"a Teal wall {i}", color=(i, 0, 0))
    ident = w.ident(ds)
    plain = page(w, ident)
    assert (plain["total"], plain["matching"], len(plain["pictures"])) == (30, 30, 24)
    first = page(w, ident, q="tEAL")
    assert (first["total"], first["matching"], len(first["pictures"])) == (30, 26, 24)
    assert names_of(page(w, ident, q="teal", offset=24)) == ["p28.png", "p29.png"]
    assert page(w, ident, q="nothing like it")["matching"] == 0
    assert w.call("GET", f"/datasets/{ident}/pictures?show=bogus", ok=(400,)).json()["error"] == "bad_request"


def test_no_caption_flagged_and_q_with_show(w, monkeypatch):
    ds = pics(w)
    ident = w.ident(ds)
    assert names_of(page(w, ident, show="no_caption")) == ["b.png", "c.png"]
    assert page(w, ident, show="no_caption", q="red")["matching"] == 0
    assert names_of(page(w, ident, q="red")) == ["a.png", "sub/d.png"]
    # without a saved Check nothing is flagged
    assert page(w, ident, show="flagged")["matching"] == 0
    report = {"faces": {"no_face": ["b.png"], "too_small": ["sub/d.png"]},
              "duplicates": {"groups": [{"files": ["a.png", "sub/d.png"]}]}}
    monkeypatch.setattr(w.ds, "check_load", lambda folder, cdir="": report)
    got = page(w, ident, show="flagged")
    assert {p["name"]: p["flags"] for p in got["pictures"]} == {
        "a.png": ["near_duplicate"], "b.png": ["no_face"], "sub/d.png": ["too_small", "near_duplicate"]}
    assert got["matching"] == 3 and got["total"] == 4
    assert names_of(page(w, ident, show="flagged", q="red")) == ["a.png", "sub/d.png"]
    assert {p["name"]: p["flags"] for p in page(w, ident)["pictures"]}["c.png"] == []


# ---------------------------------------------------------------- set aside and back


def test_one_picture_out_and_back_is_byte_for_byte(w):
    ds = pics(w)
    (ds / "sub" / "d.json").write_bytes(b'{"caption": "x"}\r\n')
    ident, before = w.ident(ds), tree(ds)
    out = set_aside(w, ident, ["sub/d.png"])
    assert out["moved"] == ["sub/d.png"] and out["places"] == {"sub/d.png": "sub/d.png"} and out["errors"] == []
    assert set(tree(ds)) == {"a.png", "a.txt", "b.png", "b.txt", "c.png", f"{ASIDE}/sub/d.png",
                             f"{ASIDE}/sub/d.txt", f"{ASIDE}/sub/d.json"}
    assert [d for d in out["datasets"] if d["id"] == ident][0]["images"] == 3
    aside = page(w, ident, show="moved")
    assert (aside["matching"], aside["total"], names_of(aside)) == (1, 3, ["sub/d.png"])
    assert aside["pictures"][0]["moved"] is True
    assert aside["pictures"][0]["caption"]["text"].startswith("kit on a red")  # (the .txt: not a JSON caption model)
    assert page(w, ident, show="moved", q="CHAIR")["matching"] == 1
    assert page(w, ident, q="chair")["matching"] == 0
    back = restore(w, ident, ["sub/d.png"])
    assert back["moved"] == ["sub/d.png"] and back["excluded"] == 0 and back["errors"] == []
    assert tree(ds) == before and not (ds / ASIDE).exists()


def test_two_pictures_sharing_one_caption(w):
    ds = w.root / "twin"
    img(ds / "a.png", "shared words")
    img(ds / "a.jpg", color=(9, 9, 9))
    ident, before = w.ident(ds), tree(ds)
    set_aside(w, ident, ["a.png"])
    assert (ds / "a.txt").read_bytes() == b"shared words" == (ds / ASIDE / "a.txt").read_bytes()
    set_aside(w, ident, ["a.jpg"])
    assert not (ds / "a.txt").exists() and set(tree(ds)) == {f"{ASIDE}/a.png", f"{ASIDE}/a.jpg", f"{ASIDE}/a.txt"}
    restore(w, ident, ["a.png"])  # (one of the two: it takes a copy, the other keeps the caption)
    assert (ds / "a.txt").read_bytes() == (ds / ASIDE / "a.txt").read_bytes() == b"shared words"
    restore(w, ident, ["a.jpg"])
    assert tree(ds) == before
    # both at once, as one Undo sends them
    set_aside(w, ident, ["a.png", "a.jpg"])
    assert restore(w, ident, ["a.png", "a.jpg"])["moved"] == ["a.png", "a.jpg"]
    assert tree(ds) == before


def test_a_video_of_the_same_name_keeps_its_caption(w):
    ds = w.root / "clip"
    img(ds / "a.png", "words")
    (ds / "a.mp4").write_bytes(b"clip")
    ident, before = w.ident(ds), tree(ds)
    set_aside(w, ident, ["a.png"])
    assert (ds / "a.txt").read_bytes() == b"words"
    restore(w, ident, ["a.png"])
    assert tree(ds) == before


def test_a_name_taken_meanwhile_is_never_overwritten(w):
    ds = pics(w)
    ident = w.ident(ds)
    old = (ds / "a.png").read_bytes()
    set_aside(w, ident, ["a.png"])
    img(ds / "a.png", "a new one", color=(100, 100, 100))
    new = (ds / "a.png").read_bytes()
    back = restore(w, ident, ["a.png"])
    assert back["moved"] == ["a_2.png"] and back["errors"] == []
    assert (ds / "a.png").read_bytes() == new and (ds / "a.txt").read_bytes() == b"a new one"
    assert (ds / "a_2.png").read_bytes() == old and (ds / "a_2.txt").read_bytes() == b"Kit in a RED coat"


def test_a_clash_in_the_set_aside_folder_comes_back_under_its_own_name(w):
    ds = pics(w)
    ident = w.ident(ds)
    set_aside(w, ident, ["a.png"])
    img(ds / "a.png", "a second one", color=(100, 100, 100))
    older, before = (ds / ASIDE / "a.png").read_bytes(), tree(ds)
    out = set_aside(w, ident, ["a.png"])
    assert out["places"] == {"a.png": "a_2.png"}
    assert (ds / ASIDE / "a.png").read_bytes() == older  # (the older one is not overwritten)
    assert (ds / ASIDE / "a_2.txt").read_bytes() == b"a second one"
    back = restore(w, ident, ["a_2.png"])  # (Undo sends the place: the picture gets its name back)
    assert back["moved"] == ["a.png"] and tree(ds) == before
    assert not (ds / ".rulz_cache" / lookfilter.ORIGINS_FILE).exists()
    # Move all back of the Look filter gives the name back as well
    set_aside(w, ident, ["a.png"])
    (ds / ASIDE / "a.png").unlink()  # (the older one taken out by hand)
    (ds / ASIDE / "a.txt").unlink()
    w.call("POST", f"/datasets/{ident}/look/move-back", {})
    assert (ds / "a.png").is_file() and not (ds / "a_2.png").exists()
    assert (ds / "a.txt").read_bytes() == b"a second one"


def test_a_crafted_name_record_cannot_move_a_picture_elsewhere(tmp_path):
    ds = tmp_path / "ds"
    img(ds / ASIDE / "a_2.png")
    (ds / ".rulz_cache").mkdir()
    for bad in ('{"from": {"a_2.png": "../a.png"}}', '{"from": {"a_2.png": "sub/a.png"}}',
                '{"from": {"a_2.png": "b.png"}}', '{"from": [1]}', "[]", "nonsense"):
        (ds / ".rulz_cache" / lookfilter.ORIGINS_FILE).write_text(bad, encoding="utf-8")
        assert lookfilter.read_origins(ds) == {}, bad


def test_a_picture_set_aside_with_no_caption_never_takes_anothers(w):
    ds = w.root / "nocap"
    img(ds / "a.jpg", color=(9, 9, 9))
    ident = w.ident(ds)
    set_aside(w, ident, ["a.jpg"])
    img(ds / "a.png", "only the png's")
    out = set_aside(w, ident, ["a.png"])
    assert out["places"] == {"a.png": "a_2.png"}
    restore(w, ident, ["a.jpg"])
    assert not (ds / "a.txt").exists()


def test_a_caption_that_cannot_follow_keeps_the_picture_in_place(w, monkeypatch):
    ds = pics(w)
    ident, before = w.ident(ds), tree(ds)
    real = shutil.move

    def locked(src, dst):
        if str(src).endswith(".txt"):
            raise PermissionError("the file is open in another program")
        return real(src, dst)

    monkeypatch.setattr(shutil, "move", locked)
    out = set_aside(w, ident, ["a.png"])
    assert out["moved"] == [] and out["places"] == {} and "open in another program" in out["errors"][0]
    assert tree(ds) == before


def test_a_locked_picture_is_not_left_in_two_places(w, monkeypatch):
    """Windows: the rename of an open file fails, and shutil.move then copies and fails to remove the original."""
    ds = pics(w)
    ident, before = w.ident(ds), tree(ds)

    def half(src, dst):
        shutil.copy2(src, dst)
        raise PermissionError("the file is open in another program")

    monkeypatch.setattr(shutil, "move", half)
    out = set_aside(w, ident, ["a.png"])
    assert out["moved"] == [] and out["errors"]
    assert tree(ds) == before


def test_marks_and_references_leave_with_the_picture(w):
    ds = pics(w)
    ident = w.ident(ds)
    w.change({"datasets": [{"path": str(ds)}], "face_refs": f"{ds / 'a.png'}\n{ds / 'c.png'}",
              "body_refs": str(ds / "a.png")})
    dsscan.write_marks(ds, {"mode": "face", "marks": {"face": ["a.png", "c.png"], "body": ["a.png"]}})
    out = set_aside(w, ident, ["a.png"])
    form = w.ui.draft().whole_state()["form"]
    assert str(ds / "a.png") not in str(form["face_refs"]) and str(ds / "c.png") in str(form["face_refs"])
    assert str(ds / "a.png") not in str(form["body_refs"]) and out["draft_rev"] is not None
    assert dsscan.read_marks(ds)["marks"] == {"face": ["c.png"], "body": []}


def test_the_plan_token_and_busy_are_checked(w):
    ds = pics(w)
    ident = w.ident(ds)
    plan = w.call("POST", f"/datasets/{ident}/pictures/move-out", {"names": ["a.png"], "apply": False}).json()
    assert (plan["images"], plan["captions"]) == (1, 1) and (ds / "a.png").is_file()
    img(ds / "a.png", color=(50, 50, 50))
    os.utime(ds / "a.png", ns=(1, 1))
    r = w.call("POST", f"/datasets/{ident}/pictures/move-out",
               {"names": ["a.png"], "apply": True, "token": plan["token"]}, ok=(409,))
    assert r.json()["error"] == "changed" and (ds / "a.png").is_file()
    svc = w.ui.datasets()
    with svc.locks.claim(ident, "copy"):
        r = set_aside(w, ident, ["a.png"], ok=(409,))
        assert r.json()["error"] == "busy"
        assert restore(w, ident, ["a.png"], ok=(409,)).json()["error"] == "busy"
    for body in ({}, {"names": []}, {"names": "a.png"}, {"names": ["a.png"], "apply": True}):
        w.call("POST", f"/datasets/{ident}/pictures/move-out", body, ok=(400,))
    w.call("POST", f"/datasets/{ident}/pictures/move-back", {"names": []}, ok=(400,))


@pytest.mark.parametrize("name, status", [("../a.png", 400), (f"{ASIDE}/x.png", 400), (".rulz_cache/x.png", 400),
                                          ("missing.png", 404), ("a.txt", 404), ("control/a.png", 404)])
def test_only_the_datasets_own_pictures_are_set_aside(w, name, status):
    ds = pics(w)
    img(ds / "control" / "a.png")
    img(ds / ASIDE / "x.png")
    w.change({"datasets": [{"path": str(ds), "control_dir": "control"}]})
    ident, before = w.ident(ds), tree(ds)
    set_aside(w, ident, [name], ok=(status,))
    assert tree(ds) == before


def test_a_linked_set_aside_folder_is_refused(w, tmp_path):
    ds = pics(w)
    outside = tmp_path / "elsewhere"
    img(outside / "y.png")
    try:
        os.symlink(outside, ds / ASIDE, target_is_directory=True)
    except OSError:
        pytest.skip("no link can be made here")
    ident = w.ident(ds)
    assert set_aside(w, ident, ["a.png"], ok=(409,)).json()["error"] == "refused"
    assert restore(w, ident, ["y.png"], ok=(409,)).json()["error"] == "refused"
    assert page(w, ident, show="moved")["matching"] == 0
    assert (ds / "a.png").is_file() and (outside / "y.png").is_file()


def test_set_aside_pictures_are_shown_but_never_written(w):
    ds = pics(w)
    ident = w.ident(ds)
    set_aside(w, ident, ["sub/d.png"])
    for route in ("thumb", "image"):
        w.call("GET", f"/datasets/{ident}/{route}/sub/d.png?moved=1")
        w.call("GET", f"/datasets/{ident}/{route}/{ASIDE}/sub/d.png", ok=(400,))
        w.call("GET", f"/datasets/{ident}/{route}/sub/d.png", ok=(400, 404))
        w.call("GET", f"/datasets/{ident}/{route}/a.png?moved=1", ok=(400, 404))
        w.call("GET", f"/datasets/{ident}/{route}/%2e%2e/a.png?moved=1", ok=(400,))
    w.call("PUT", f"/datasets/{ident}/caption/{ASIDE}/sub/d.png",
           {"text": "x", "stamp": "none", "file": f"{ASIDE}/sub/d.txt"}, ok=(400,))
    assert (ds / ASIDE / "sub" / "d.txt").read_bytes() == b"kit on a red\r\nchair"
    assert restore(w, ident, ["nope.png"], ok=(404,)).status_code == 404
    assert restore(w, ident, ["../a.png"], ok=(400,)).status_code == 400


def test_a_set_aside_baseline_is_not_answered_until_it_is_back(w):
    """A scan is refused for a baseline that is not there, and a picture without a card cannot be unticked."""
    ds = pics(w)
    ident = w.ident(ds)
    lookfilter.save_scores(ds, [str(ds / "a.png"), str(ds / "c.png")],
                           {str(ds / n): 0.5 for n in ("a.png", "b.png", "c.png")}, "face")
    look = lambda: w.call("GET", f"/datasets/{ident}/look").json()  # noqa: E731
    assert sorted(look()["baselines"]) == ["a.png", "c.png"]
    set_aside(w, ident, ["a.png"])
    assert look()["baselines"] == ["c.png"]
    restore(w, ident, ["a.png"])
    assert sorted(look()["baselines"]) == ["a.png", "c.png"]


def test_one_already_restored_does_not_hold_back_the_others(w):
    ds = pics(w)
    ident, before = w.ident(ds), tree(ds)
    set_aside(w, ident, ["a.png", "c.png"])
    restore(w, ident, ["a.png"])
    out = restore(w, ident, ["a.png", "c.png"])  # (the message's Undo, after a.png's own Restore)
    assert out["moved"] == ["c.png"] and out["gone"] == ["a.png"] and out["errors"] == []
    assert tree(ds) == before
    restore(w, ident, ["a.png", "c.png"], ok=(404,))  # (nothing left to bring back)
    assert restore(w, ident, ["a.png", "../c.png"], ok=(400,)).status_code == 400


def test_pages_do_not_read_the_saved_check_again_until_it_changes(w, monkeypatch):
    """Reading a report walks the whole dataset to say whether it is stale: not once for every page of pictures."""
    ds = pics(w)
    ident = w.ident(ds)
    path = ds / ".rulz_cache" / "check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text("one", encoding="utf-8")
    reads = []

    def load(folder, cdir=""):
        reads.append(1)
        return {"unreadable": ["b.png" if path.read_text(encoding="utf-8") == "one" else "c.png"]}

    monkeypatch.setattr(w.ds, "check_load", load)
    assert names_of(page(w, ident, show="flagged")) == ["b.png"]
    page(w, ident)
    page(w, ident, offset=1)
    assert len(reads) == 1
    path.write_text("another", encoding="utf-8")
    assert names_of(page(w, ident, show="flagged")) == ["c.png"]
    assert len(reads) == 2
