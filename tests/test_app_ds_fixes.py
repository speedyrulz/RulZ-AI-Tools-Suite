"""Phase 5 (Datasets), the slice 1 review fixes (fixes_5_s1): one test per finding, each red on the code before the
fix. Same world as test_app_datasets (a tmp datasets folder, fakes for the Recycle Bin, the zip download and the
network; no GPU)."""
import codecs
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import webui  # noqa: E402
from rulztrainer.app import api, datasetroutes, datasets, dsscan, security  # noqa: E402
from test_app_datasets import BACKSLASH, LINK, World, anna, img  # noqa: E402


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def junction(target: Path, link: Path) -> None:
    try:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return
    except (ImportError, AttributeError, OSError):
        pass
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this system cannot make a link here")


def hf_downloaded(w, name="kiwi") -> str:
    out = w.call("POST", "/datasets/hf", {"rows": [{"link": LINK, "name": name, "password": ""}],
                                          "download": False}).json()
    plan = w.call("POST", f"/datasets/hf/{name}/download", {"apply": False}).json()
    job = w.call("POST", f"/datasets/hf/{name}/download", {"apply": True, "token": plan["token"]}).json()["job"]
    assert w.wait(job["id"])["state"] == "done"
    return out["added"][0]["id"]


def same_size_edit(path: Path, text: str) -> None:
    """Change a file's bytes without changing its size; its change time moves on."""
    old = path.read_bytes()
    assert len(text.encode()) == len(old)
    st = path.stat()
    path.write_bytes(text.encode())
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


# ---------------------------------------------------------------- 1. caption links


def test_1_a_caption_reached_through_a_junction_is_not_read_or_changed(w, tmp_path):
    ds = anna(w)
    out = tmp_path / "secret"
    img(out / "p.png", "secret words")
    junction(out, ds / "j")
    ident = w.ident(ds)
    body = w.call("GET", f"/datasets/{ident}/pictures?limit=96").json()
    pic = next(p for p in body["pictures"] if p["name"] == "j/p.png")
    assert pic["caption"]["text"] == "" and pic["caption"].get("error")
    plan = w.call("POST", f"/datasets/{ident}/captions/bulk", {"find": "secret", "replace": "x"}).json()
    assert plan["count"] == 0
    assert (out / "p.txt").read_text(encoding="utf-8") == "secret words"


def test_1_a_caption_target_out_of_the_dataset_is_refused_on_save(w, tmp_path):
    ds = anna(w)
    out = tmp_path / "elsewhere.txt"
    w.ds.caption_target = lambda image, wins: (out, False)  # (where a caption link would lead)
    r = w.call("PUT", f"/datasets/{w.ident(ds)}/caption/a.png", {"text": "x", "stamp": "none", "file": "a.txt"},
               ok=None)
    assert r.status_code == 400 and r.json()["error"] == "name", r.text
    assert not out.exists()


# ---------------------------------------------------------------- 2. tokens fingerprint the files


def test_2_delete_token_sees_a_same_size_edit(w):
    ds = anna(w)
    ident = w.ident(ds)
    plan = w.call("POST", f"/datasets/{ident}/delete", {"apply": False}).json()
    same_size_edit(ds / "a.txt", "A RED CAR")
    r = w.call("POST", f"/datasets/{ident}/delete", {"apply": True, "token": plan["token"]}, ok=(409,))
    assert r.json()["error"] == "changed" and ds.is_dir()


def test_2_hf_replace_and_forget_tokens_see_a_same_size_edit(w):
    hf_downloaded(w)
    folder = w.root / "kiwi"
    (folder / "z1.txt").write_text("my edit", encoding="utf-8")
    plan = w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}).json()
    assert plan["changed"] is True
    same_size_edit(folder / "z1.txt", "MY EDIT")
    assert w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": plan["token"]},
                  ok=(409,)).json()["error"] == "changed"
    plan = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}).json()
    same_size_edit(folder / "z1.txt", "my edit")
    assert w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": True,
                                                       "token": plan["token"]}, ok=(409,)).json()["error"] == "changed"
    assert folder.is_dir()


# ---------------------------------------------------------------- 3. claim first, then check, then act


def _order_spy(w, monkeypatch, act_name: str) -> list:
    s = w.svc()
    events: list = []
    real_claim, real_in_use, real_act = s.locks.claim, s.in_use, getattr(s.api, act_name)

    def claim(*a, **k):
        events.append("claim")
        return real_claim(*a, **k)

    def in_use(e, *a, **k):
        events.append("in_use")
        return real_in_use(e, *a, **k)

    def act(*a, **k):
        events.append("act")
        return real_act(*a, **k)

    monkeypatch.setattr(s.locks, "claim", claim)
    monkeypatch.setattr(s, "in_use", in_use)
    monkeypatch.setattr(s.api, act_name, act)
    return events


def _checked_inside(events: list) -> bool:
    if "claim" not in events or "act" not in events:
        return False
    between = events[events.index("claim") + 1:events.index("act")]
    return "in_use" in between


def test_3_delete_rechecks_inside_its_claim(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    plan = w.call("POST", f"/datasets/{ident}/delete", {"apply": False}).json()
    events = _order_spy(w, monkeypatch, "delete")
    w.call("POST", f"/datasets/{ident}/delete", {"apply": True, "token": plan["token"]})
    assert _checked_inside(events), events


def test_3_forget_claims_then_rechecks(w, monkeypatch):
    hf_downloaded(w)
    plan = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}).json()
    events = _order_spy(w, monkeypatch, "hf_remove")
    w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": True, "token": plan["token"]})
    assert _checked_inside(events), events


def test_3_a_write_checks_the_delete_mark_under_the_guard(w, monkeypatch):
    """A write that read "nothing runs" just before the delete took its mark is still refused under the guard."""
    ds = anna(w)
    ident = w.ident(ds)
    s = w.svc()
    monkeypatch.setattr(s, "in_use", lambda e: [])  # (the read before the mark)
    with s.locks.claim(ident, "delete", [], None):
        r = w.call("PUT", f"/datasets/{ident}/caption/b.png", {"text": "x", "stamp": "none", "file": "b.txt"},
                   ok=None)
    assert r.status_code == 409 and r.json()["error"] == "busy", r.text
    assert not (ds / "b.txt").exists()


# ---------------------------------------------------------------- 4. the forget plan says the truth


def test_4_forget_plan_says_permanent_bytes_and_warns_of_changes(w):
    hf_downloaded(w)
    plan = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}).json()
    assert plan["disposal"] == "permanent" and plan["bytes"] > 0 and not plan.get("warning")
    (w.root / "kiwi" / "z1.txt").write_text("my edit", encoding="utf-8")
    plan = w.call("POST", "/datasets/hf/kiwi/forget", {"delete_folder": True, "apply": False}).json()
    assert plan["warning"]


# ---------------------------------------------------------------- 5. the undo snapshot first


def test_5_no_snapshot_no_change(w):
    ds = anna(w)
    (ds / ".rulz_cache").write_text("not a folder", encoding="utf-8")  # (the snapshot cannot be written)
    route = f"/datasets/{w.ident(ds)}/captions/bulk"
    p = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    r = w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": p["token"]}, ok=None)
    assert r.status_code != 200
    assert (ds / "a.txt").read_text(encoding="utf-8") == "a red car"


def test_5_snapshot_is_on_disk_before_the_first_caption_is_written(w, monkeypatch):
    ds = anna(w)
    undo = ds / ".rulz_cache" / "caption_undo.json"
    seen: list = []
    real_replace = os.replace

    def spy_replace(src, dst, *a, **k):  # (a caption is written atomically: its temp file replaces it)
        if Path(dst).suffix == ".txt":
            seen.append(undo.is_file())
        return real_replace(src, dst, *a, **k)

    real_cap = w.ds.write_caption
    monkeypatch.setattr(os, "replace", spy_replace)
    monkeypatch.setattr(w.ds, "write_caption", lambda cap, j, t, **k: (seen.append(undo.is_file()),
                                                                       real_cap(cap, j, t, **k))[1])
    route = f"/datasets/{w.ident(ds)}/captions/bulk"
    p = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": p["token"]})
    assert seen and all(seen), seen


def test_5_never_recreates_a_folder_that_is_gone(w, tmp_path):
    gone = w.root / "gone"
    with pytest.raises(OSError):
        w.svc()._save_undo(str(gone), [])
    with pytest.raises(OSError):
        dsscan.write_marks(gone, {"mode": "face", "marks": {"face": [], "body": []}})
    assert not gone.exists()


# ---------------------------------------------------------------- 6. caption bytes kept as they were


def test_6_bulk_and_undo_keep_line_endings_encodings_and_bytes(w):
    ds = w.root / "enc"
    img(ds / "crlf.png")
    img(ds / "u16.png")
    img(ds / "bom8.png")
    img(ds / "odd.png")
    crlf = b"a car\r\nsecond line car"
    u16 = codecs.BOM_UTF16_LE + "a car".encode("utf-16-le")
    bom8 = codecs.BOM_UTF8 + "a car".encode("utf-8")
    odd = b"a car \x81"  # (cp1252 has no character for 0x81: not lossless)
    for n, raw in (("crlf", crlf), ("u16", u16), ("bom8", bom8), ("odd", odd)):
        (ds / f"{n}.txt").write_bytes(raw)
    ident = w.ident(ds)
    route = f"/datasets/{ident}/captions/bulk"
    p = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    assert p["count"] == 3 and p["unreadable"] == 1
    w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": p["token"]})
    assert (ds / "crlf.txt").read_bytes() == b"a bike\r\nsecond line bike"
    assert (ds / "u16.txt").read_bytes() == codecs.BOM_UTF16_LE + "a bike".encode("utf-16-le")
    assert (ds / "bom8.txt").read_bytes() == codecs.BOM_UTF8 + b"a bike"
    assert (ds / "odd.txt").read_bytes() == odd
    w.call("POST", f"/datasets/{ident}/captions/undo")
    assert [(ds / f"{n}.txt").read_bytes() for n in ("crlf", "u16", "bom8")] == [crlf, u16, bom8]


def test_6_a_typed_crlf_is_not_doubled(w):
    ds = anna(w)
    w.call("PUT", f"/datasets/{w.ident(ds)}/caption/b.png", {"text": "one\r\ntwo", "stamp": "none", "file": "b.txt"})
    assert (ds / "b.txt").read_bytes() == b"one\r\ntwo"


# ---------------------------------------------------------------- 7. one service


def test_7_one_datasets_service_under_concurrent_first_calls(w, monkeypatch):
    class Slow(datasets.Datasets):
        def __init__(self, *a, **k):
            time.sleep(0.05)
            super().__init__(*a, **k)

    monkeypatch.setattr(datasetroutes, "Datasets", Slow)
    ui = api.mount(FastAPI(), w.hooks, dist_dir=w.tmp / "dist2", names={"mypc"})
    got: list = []
    threads = [threading.Thread(target=lambda: got.append(ui.datasets())) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(x) for x in got}) == 1


# ---------------------------------------------------------------- 8. job claims are atomic


def test_8_copy_and_an_hf_swap_never_start_together(w, monkeypatch):
    kid = hf_downloaded(w)
    s = w.svc()
    w.ds.copy = lambda src, dest, progress=None, cancel=None: {"copied": 0}
    nested: dict = {}
    real_start = s.jobs.start

    def start(dataset_id, kind, work, *a, **k):
        if kind == "copy" and "hf" not in nested:
            folder = w.root / "kiwi"
            (folder / "z1.txt").write_text("edit", encoding="utf-8")
            plan = s.hf_download("kiwi", {"apply": False}) if not s.in_use(s.hf_entry("kiwi")) else None
            try:
                nested["hf"] = s.hf_download("kiwi", {"apply": True, "token": plan["token"]}) if plan else "busy"
            except security.ApiError as e:
                nested["hf"] = e.code
        return real_start(dataset_id, kind, work, *a, **k)

    monkeypatch.setattr(s.jobs, "start", start)
    w.call("POST", f"/datasets/{kid}/copy-from", {"path": str(w.tmp)}, ok=None)
    assert nested["hf"] in ("busy",), nested


def test_8_a_check_start_and_a_bulk_apply_never_run_together(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    s = w.svc()
    w.ds.check_run = lambda *a, **k: {"count": 0}
    route = f"/datasets/{ident}/captions/bulk"
    p = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    nested: dict = {}
    real_start = s.jobs.start

    def start(dataset_id, kind, work, *a, **k):
        if kind == "check" and "bulk" not in nested:
            try:
                nested["bulk"] = s.bulk(ident, {"find": "car", "replace": "bike", "apply": True, "token": p["token"]})
            except security.ApiError as e:
                nested["bulk"] = e.code
        return real_start(dataset_id, kind, work, *a, **k)

    monkeypatch.setattr(s.jobs, "start", start)
    w.call("POST", f"/datasets/{ident}/check", ok=None)
    assert nested["bulk"] == "busy", nested
    assert (ds / "a.txt").read_text(encoding="utf-8") == "a red car"


# ---------------------------------------------------------------- 9. hf_add download goes through the checks


def test_9_add_and_download_refuses_a_zip_a_run_trains_on(w, monkeypatch):
    monkeypatch.setattr(webui, "hf_run_uses", lambda path: True)
    out = w.call("POST", "/datasets/hf", {"rows": [{"link": LINK, "name": "kiwi", "password": ""}],
                                          "download": True}).json()
    assert out["jobs"] == [] and out["failed"] and "run" in out["failed"][0]["message"]
    assert w.fetches == []


# ---------------------------------------------------------------- 10. a control folder from a draft row


def test_10_an_absolute_or_unc_control_dir_is_ignored_and_never_looked_at(w, monkeypatch):
    ds = anna(w)
    unc = BACKSLASH * 2 + "nas-box" + BACKSLASH + "share" + BACKSLASH + "ctl"
    w.change({"datasets": [{"path": str(ds), "control_dir": unc}]})
    looked: list = []

    def recorder(name, real):
        def fn(path, *a, **k):
            if "nas-box" in str(path).lower():
                looked.append((name, str(path)))
                raise OSError("a network path was touched")
            return real(path, *a, **k)
        return fn

    for mod, name in ((os, "stat"), (os, "lstat"), (os, "scandir"), (os, "listdir"), (os.path, "realpath"),
                      (os.path, "isdir"), (os.path, "exists"), (os.path, "isfile")):
        monkeypatch.setattr(mod, name, recorder(f"{mod.__name__}.{name}", getattr(mod, name)))
    if os.name == "nt":
        import nt

        monkeypatch.setattr(nt, "_getfinalpathname", recorder("nt._getfinalpathname", nt._getfinalpathname))
    w.call("GET", "/datasets")
    body = w.call("GET", f"/datasets/{w.ident(ds)}/pictures").json()
    assert body["total"] == 3 and body.get("control_note")
    for bad in ("C:/x", "/abs", "a:b"):
        assert datasets.safe_control_dir(bad)[0] == ""
    assert looked == []


# ---------------------------------------------------------------- 11. ids follow links on plain drive paths


def test_11_a_junction_and_its_target_share_one_id(w, tmp_path):
    ds = anna(w)
    link = tmp_path / "alias"
    junction(ds, link)
    assert w.ident(link) == w.ident(ds)


# ---------------------------------------------------------------- 12. the list finds a row's control folder


@pytest.mark.skipif(os.name != "nt", reason="another spelling of one path needs Windows")
def test_12_the_list_finds_the_control_folder_by_path_not_spelling(w):
    ds = w.root / "edit"
    img(ds / "a.png")
    for i in range(4):
        img(ds / "control" / f"c{i}.png")
    w.change({"datasets": [{"path": str(ds).replace(BACKSLASH, "/").upper(), "control_dir": "control"}]})
    row = next(d for d in w.call("GET", "/datasets").json()["datasets"] if d["name"] == "edit")
    assert row["thumbs"] == ["a.png"], row


# ---------------------------------------------------------------- 13. one odd caption is one picture's error


def test_13_an_unreadable_caption_does_not_fail_the_page(w, monkeypatch):
    ds = anna(w)
    real = Path.read_bytes

    def locked(self):
        if self.name == "a.txt":
            raise PermissionError(13, "locked")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", locked)
    body = w.call("GET", f"/datasets/{w.ident(ds)}/pictures").json()
    a = next(p for p in body["pictures"] if p["name"] == "a.png")
    assert a["caption"].get("error") and a["caption"]["text"] == ""
    p = w.call("POST", f"/datasets/{w.ident(ds)}/captions/bulk", {"find": "car", "replace": "bike"}).json()
    assert p["unreadable"] == 1 and p["count"] == 1
    r = w.call("PUT", f"/datasets/{w.ident(ds)}/caption/a.png", {"text": "x", "stamp": "none", "file": "a.txt"},
               ok=None)
    assert r.status_code != 200  # (never overwrites a caption it could not read)


# ---------------------------------------------------------------- 14. delete_info gets an absolute path


def test_14_delete_plan_counts_whatever_the_current_folder(w, tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "ROOT", tmp_path)
    ds = anna(w)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    plan = w.call("POST", f"/datasets/{w.ident(ds)}/delete", {"apply": False}).json()
    assert plan["images"] == 3 and plan["bytes"] > 0


# ---------------------------------------------------------------- 15. names: case and short names


@pytest.mark.parametrize("name", ["Excluded_By_Look/x.png", "EXCLUD~1/x.png", "RULZ_C~1/t.jpg", "photo~1.png"])
def test_15_case_and_short_names_are_refused(w, name):
    ds = anna(w)
    with pytest.raises(security.ApiError) as e:
        datasets.check_name(str(ds), name)
    assert e.value.code == "name"


# ---------------------------------------------------------------- 16. replaced is decided at the first piece


def test_16_replaced_only_when_the_file_was_there_before_the_first_piece(w):
    ds = anna(w)
    url = f"/api/v1/datasets/{w.ident(ds)}/upload"
    data = os.urandom(200)
    r = w.client.put(url + "?name=n.png&offset=0&total=200&uid=u1abcdef", content=data[:100], headers=w.token)
    assert r.json() == {"done": False, "have": 100}
    (ds / "n.png").write_bytes(b"made meanwhile")
    r = w.client.put(url + "?name=n.png&offset=100&total=200&uid=u1abcdef", content=data[100:], headers=w.token)
    assert r.json() == {"done": True, "have": 200, "replaced": False}
    r = w.client.put(url + "?name=n.png&offset=0&total=200&uid=u2abcdef", content=data, headers=w.token)
    assert r.json()["replaced"] is True


# ---------------------------------------------------------------- 17. the classic delete mark, past the claim


def test_17_a_write_during_a_classic_delete_hits_the_classic_mark(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    s = w.svc()
    monkeypatch.setattr(s, "in_use", lambda e: [])  # (the gap: nothing seen yet)
    key = webui._real_key(ds)
    with webui._upload_slots_lock:
        webui._deleting_folders.add(key)
    try:
        r = w.client.put(f"/api/v1/datasets/{ident}/upload?name=late.png&offset=0&total=1&uid=abcdef",
                         content=b"x", headers=w.token)
        assert r.status_code == 409 and r.json()["error"] == "busy", r.text
        r = w.call("PUT", f"/datasets/{ident}/caption/b.png", {"text": "x", "stamp": "none", "file": "b.txt"},
                   ok=(409,))
        assert r.json()["error"] == "busy"
    finally:
        with webui._upload_slots_lock:
            webui._deleting_folders.discard(key)
    assert not (ds / "late.png").exists() and not (ds / "b.txt").exists()


# ---------------------------------------------------------------- 18. fewer walks


def test_18_known_is_cached_and_pictures_walk_once(w, monkeypatch):
    ds = anna(w)
    calls = {"registered": 0, "walks": 0}
    real_reg = w.ds.registered
    w.ds.registered = lambda: (calls.__setitem__("registered", calls["registered"] + 1), real_reg())[1]
    w.call("GET", "/datasets")
    w.call("GET", "/datasets")
    assert calls["registered"] == 1
    w.call("POST", "/datasets", {"name": "new"})
    w.call("GET", "/datasets")
    assert calls["registered"] == 2
    real_list = webui.list_dataset_images

    def counting(*a, **k):
        calls["walks"] += 1
        return real_list(*a, **k)

    monkeypatch.setattr(webui, "list_dataset_images", counting)
    w.call("GET", f"/datasets/{w.ident(ds)}/pictures?offset=1")
    assert calls["walks"] == 1


# ---------------------------------------------------------------- draft_rows: the rows the page unticks


def test_draft_rows_are_the_indexes_counted_as_this_dataset(w, tmp_path):
    ds = anna(w)
    other = anna(w, "bob")
    spelled = str(ds).replace(BACKSLASH, "/") if os.name == "nt" else str(ds) + "/"
    w.change({"datasets": [{"path": str(other)}, {"path": spelled}]})  # (the draft keeps one row per folder)
    by = {d["name"]: d for d in w.call("GET", "/datasets").json()["datasets"]}
    assert by["anna"]["draft_rows"] == [1] and by["bob"]["draft_rows"] == [0]
    assert by["anna"]["training"] is True
    w.change({"datasets": []})
    assert all(d["draft_rows"] == [] for d in w.call("GET", "/datasets").json()["datasets"])


# ---------------------------------------------------------------- names with ~2: a phone's edited copies


@pytest.mark.parametrize("name", ["20220101_123456~2.jpg", "IMG~2.jpg", "trip~1/a.png"])
def test_a_real_picture_named_with_a_tilde_and_digit_works_everywhere(w, name):
    """Android galleries save an edited photo as <name>~2.jpg: it was listed, but its thumbnail, its caption and its move
    were refused, and the undo of a bulk caption change left it changed for good."""
    ds = w.root / "phone"
    img(ds / name, "a red car")
    img(ds / "b.png", "a red car")
    url = f"/datasets/{w.ident(ds)}"
    assert name in [p["name"] for p in w.call("GET", f"{url}/pictures").json()["pictures"]]
    assert w.call("GET", f"{url}/thumb/{name}", ok=None).status_code == 200
    ask = {"find": "red", "replace": "blue"}
    plan = w.call("POST", f"{url}/captions/bulk", ask).json()
    assert plan["count"] == 2
    w.call("POST", f"{url}/captions/bulk", {**ask, "apply": True, "token": plan["token"]})
    caption = (ds / name).with_suffix(".txt")
    assert caption.read_text(encoding="utf-8") == "a blue car"
    assert w.call("POST", f"{url}/captions/undo").json() == {"restored": 2, "skipped": []}
    assert caption.read_text(encoding="utf-8") == "a red car"
    plan = w.call("POST", f"{url}/pictures/move-out", {"names": [name]}).json()
    w.call("POST", f"{url}/pictures/move-out", {"names": [name], "apply": True, "token": plan["token"]})
    assert not (ds / name).exists()
    assert [p["name"] for p in w.call("GET", f"{url}/pictures?show=moved").json()["pictures"]] == [name]
    assert w.call("GET", f"{url}/thumb/{name}?moved=1", ok=None).status_code == 200


def test_a_bulk_change_leaves_out_a_caption_its_undo_would_refuse(w, monkeypatch):
    ds = w.root / "odd"
    img(ds / "a.png", "a red car")
    img(ds / "b.png", "a red car")
    monkeypatch.setattr(datasets, "DEVICE_NAMES", {"b"})  # (Windows makes no file with a real device's name)
    plan = w.call("POST", f"/datasets/{w.ident(ds)}/captions/bulk", {"find": "red", "replace": "blue"}).json()
    assert [c["name"] for c in plan["changes"]] == ["a.png"] and plan["unreadable"] == 1
