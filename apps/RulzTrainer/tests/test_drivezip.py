"""rulztrainer/drivezip.py (docs/drive-to-rentals-contract.md, sections 6 and 13): the zip of a dataset folder and its
check, a zip of the user's own, the record file, passwords, Save again, and what a crash at each step leaves. Google is
the one of test_drive_google.py on this PC; other programs are python processes started here."""
# ruff: noqa: F811 - the fixtures are test_drive_google.py's
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
sys.path.insert(0, str(REPO / "tests"))

import rulz_drive as rd  # noqa: E402
import rulz_remote  # noqa: E402
from test_drive_google import SECRETS, drive, google, only_this_pc, sha  # noqa: E402,F401
from test_hfzip import aes_zip, needs_pyzipper, plain_zip, zipcrypto_zip  # noqa: E402

from rulztrainer import drivelib, drivezip, hfzip  # noqa: E402

PW = "pass wörd-SENTINEL"
OTHER = "another-SENTINEL"
PNG = bytes(range(256)) * 300
HF_LINK = "https://huggingface.co/datasets/me/set/resolve/main/anna.zip"


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A datasets folder with the dataset "anna"; the only one that uses() knows."""
    root = tmp_path / "datasets"
    monkeypatch.setattr(hfzip, "DATASETS_ROOT", root)
    make(root / "anna")
    return root


def make(folder):
    (folder / "sub").mkdir(parents=True)
    (folder / ".rulz_cache").mkdir()
    (folder / "1.png").write_bytes(PNG)
    (folder / "1.txt").write_text("a woman, " * 400, encoding="utf-8")
    (folder / "sub" / "2 é.PNG").write_bytes(PNG[::-1])
    (folder / "sub" / "empty.txt").write_bytes(b"")
    (folder / ".rulz_cache" / "x.pt").write_bytes(b"cache")
    (folder / ".hidden").write_bytes(b"h")


@pytest.fixture
def lib():
    return drivelib.Library()


@pytest.fixture
def save(drive, lib, root):
    def run(name="anna", password="", **more):
        return drivezip.save_dataset(name, password, drive=drive, library=lib, root=root, **more)

    return run


@pytest.fixture
def add(drive, lib, root):
    def run(path, name="bert", password="", **more):
        return drivezip.add_zip(path, name, password, drive=drive, library=lib, root=root, **more)

    return run


def kept(google) -> dict:
    """{name in Drive: [ids]} of the files that carry a dataset's mark."""
    out = {}
    for fid, row in google.files.items():
        if row["props"].get("rulz") == "dataset":
            out.setdefault(google.path_of(fid), []).append(fid)
    return out


def data_of(google, lib, uid) -> bytes:
    return google.files[lib.get(uid)["id"]]["data"]


def unpacked(google, lib, uid, tmp_path, password=None) -> dict:
    """{path: bytes} of what a rental gets from the zip: hfzip's unzip, whose code the agent has too."""
    zip_path, stage = tmp_path / f"{uid}.zip", tmp_path / f"out-{uid}"
    zip_path.write_bytes(data_of(google, lib, uid))
    hfzip.extract_zip(zip_path, stage, password)
    try:
        return {p.relative_to(stage).as_posix(): p.read_bytes() for p in stage.rglob("*") if p.is_file()}
    finally:
        shutil.rmtree(stage)


def tree(folder) -> dict:
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def visible(folder) -> dict:
    return {k: v[0] for k, v in tree(folder).items() if not k.startswith(".")}


def passwords() -> dict:
    return hfzip._passwords()


def edit(root, name="anna"):
    (root / name / "1.txt").write_text("a woman in a hat", encoding="utf-8")


def work(lib) -> list:
    folder = lib.path.with_name(drivezip.WORK)
    return list(folder.iterdir()) if folder.exists() else []


# ---------------------------------------------------------------- saving a folder


@pytest.mark.parametrize("password", ["", pytest.param(PW, marks=needs_pyzipper)])
def test_a_folder_becomes_a_zip_that_a_rental_unpacks_to_the_same_files(google, lib, root, save, tmp_path, password):
    before, said = tree(root / "anna"), []
    row = save(password=password, progress=lambda text, part: said.append((text, part)))
    assert tree(root / "anna") == before
    assert kept(google).keys() == {"RulZ AI Trainer/Datasets/anna/anna.zip"} and google.shared() == []
    uid = row["uid"]
    data = data_of(google, lib, uid)
    assert row["sha256"] == sha(data) and row["size"] == len(data) and uid == sha(data)[:16]
    assert google.files[lib.get(uid)["id"]]["props"] == {"rulz": "dataset", "uid": uid}
    assert unpacked(google, lib, uid, tmp_path, password or None) == visible(root / "anna")
    with zipfile.ZipFile(tmp_path / f"{uid}.zip") as zf:
        infos = zf.infolist()
    assert {i.filename.split("/")[0] for i in infos} == {"anna"}  # one top folder, which the unpacking takes off
    by_name = {i.filename: i for i in infos}
    assert by_name["anna/1.txt"].compress_size < by_name["anna/1.txt"].file_size / 4
    assert by_name["anna/1.png"].compress_size >= len(PNG)
    assert all(bool(i.flag_bits & 1) == bool(password) for i in infos)
    parts = [part for _, part in said]
    assert parts == sorted(parts) and parts[-1] == 1.0 and said[0][0].startswith("Zipping anna")
    assert lib.get(uid)["state"] == "ready" and lib.entry(uid) and work(lib) == []
    assert not any(password and password in str(x) for x in (said, row, lib.path.read_text(encoding="utf-8")))


def test_the_row_has_what_hfzip_rows_have(root, save):
    row = save()
    hf = hfzip._view("x", {}, root, {})
    assert set(hf) < set(row)
    assert row == drivezip.list_sources(root)[0] == drivezip.source_containing(str(root / "anna" / "1.png"), root)
    assert (row["store"], row["repo_type"], row["path"]) == ("drive", "drive", "anna.zip")
    assert [row[k] for k in ("repo_id", "revision", "link", "commit", "cache")] == ["", "", "", "", None]
    assert row["here"] and row["packed"] and not (row["changed_here"] or row["encrypted"] or row["has_password"]
                                                  or row["missing_password"] or row["save_cache"])
    data = json.loads((root / drivezip.SOURCES_FILE).read_text(encoding="utf-8"))
    assert data == {"version": 1, "sources": {"anna": {
        "store": "drive", "uid": row["uid"], "path": "anna.zip", "size": row["size"], "sha256": row["sha256"],
        "encrypted": False, "save_cache": False, "packed": {"digest": rulz_remote.dataset_digest(root / "anna")}}}}
    assert hfzip.list_sources(root) == [] and not (root / hfzip.SOURCES_FILE).exists()
    assert drivezip.source_containing(str(root / "annabel"), root) is None
    assert drivezip.source_containing("datasets/anna", root)["name"] == "anna"


def test_a_folder_that_changed_is_said_to_and_without_it_the_zip_is_the_dataset(root, save):
    save()
    edit(root)
    row = drivezip.list_sources(root)[0]
    assert row["changed_here"] and not row["here"]
    quick = drivezip.list_sources(root, digests=False)[0]
    assert quick["here"] and not quick["changed_here"]
    shutil.rmtree(root / "anna")
    row = drivezip.list_sources(root)[0]
    assert not row["changed_here"] and not row["here"]


@pytest.mark.parametrize("name, why", [("nobody", "no dataset folder"), ("ANNA", "no dataset folder"),
                                       ("a/b", "Rename"), ("..", "Rename"), ("", "Rename"), ("empty", "no files")])
def test_what_is_no_dataset_is_refused(google, root, save, name, why):
    (root / "empty").mkdir()
    (root / "empty" / ".x").write_bytes(b"1")
    with pytest.raises(ValueError, match=why):
        save(name)
    assert kept(google) == {} and drivezip.list_sources(root) == []


def test_a_name_is_in_one_file_only(google, root, save, add, tmp_path):
    hfzip.add_source(HF_LINK, "Carl", "", root=root, check=False)
    make(root / "Carl")
    for run in (lambda: save("Carl"), lambda: add(plain_zip(tmp_path / "z.zip", [("a.png", PNG)]), "carl")):
        with pytest.raises(ValueError, match="Hugging Face zip, which it keeps"):
            run()
    assert drivezip.list_sources(root) == [] and kept(google) == {}
    add(plain_zip(tmp_path / "z.zip", [("a.png", PNG)]), "bert")
    for name in ("bert", "BERT"):
        with pytest.raises(ValueError, match="already a Google Drive zip dataset called bert"):
            hfzip.add_source(HF_LINK, name, "p", root=root, check=False)
    assert [s["name"] for s in hfzip.list_sources(root)] == ["Carl"] and passwords() == {}


def test_a_name_that_hugging_face_took_during_the_upload_is_not_taken_over(google, lib, root, save, monkeypatch):
    real = rd.Drive.put

    def put(self, *a, **k):
        out = real(self, *a, **k)
        shutil.rmtree(root / "anna")
        hfzip.add_source(HF_LINK, "anna", "p", root=root, check=False)
        return out

    monkeypatch.setattr(rd.Drive, "put", put)
    with pytest.raises(ValueError, match="Hugging Face"):
        save(password="")
    assert drivezip.list_sources(root) == [] and list(passwords().values()) == ["p"]
    (item,) = lib.items("dataset").values()  # it stays in the list, where it can be removed
    assert item["state"] == "ready" and not item["unrecorded"]


def test_a_file_that_changes_while_it_is_zipped_is_refused(google, lib, root, save):
    def progress(text, part):
        if text.startswith("Zipping") and part:
            edit(root)

    with pytest.raises(ValueError, match="changed while it was zipped"):
        save(progress=progress)
    assert kept(google) == {} and lib.items() == {} and work(lib) == [] and passwords() == {}


def test_a_zip_that_does_not_hold_the_folder_is_not_uploaded(google, lib, save, monkeypatch):
    pack = drivezip._pack

    def damaged(files, name, password, target, tell, stopped):
        wrote = pack(files, name, password, target, tell, stopped)
        data = bytearray(target.read_bytes())
        at = data.index(PNG)
        data[at + 1000] ^= 1
        target.write_bytes(bytes(data))
        return wrote

    monkeypatch.setattr(drivezip, "_pack", damaged)
    with pytest.raises(hfzip.ZipRefused):
        save()
    monkeypatch.setattr(drivezip, "_pack", lambda files, *a: pack(files[1:], *a) | {"anna/x": (1, 1)})
    with pytest.raises(hfzip.ZipRefused, match="does not hold"):
        save()
    assert kept(google) == {} and lib.items() == {} and work(lib) == []


@needs_pyzipper
def test_a_zip_whose_password_does_not_open_it_is_not_uploaded(google, save, monkeypatch):
    pack = drivezip._pack
    monkeypatch.setattr(drivezip, "_pack", lambda files, name, password, *a: pack(files, name, OTHER, *a))
    with pytest.raises(hfzip.ZipRefused) as e:
        save(password=PW)
    assert e.value.kind == "password" and PW not in str(e.value) and kept(google) == {} and passwords() == {}


def test_too_little_disk_or_room_in_drive_is_said_before_the_work(google, save, monkeypatch):
    monkeypatch.setattr(drivezip, "_pack", lambda *a: pytest.fail("zipped"))
    google.quota = {"limit": "1000", "usage": "0"}
    with pytest.raises(rd.DriveError) as e:
        save()
    assert e.value.kind == "quota"
    google.quota = {"limit": str(10 ** 12), "usage": "0"}
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10 ** 9, 10 ** 9, 1000))
    with pytest.raises(hfzip.ZipRefused, match="not enough disk") as e:
        save()
    assert e.value.kind == "disk"


def test_not_connected_and_a_damaged_library_are_said_at_once(google, drive, lib, root, save, monkeypatch):
    monkeypatch.setattr(drivezip, "_pack", lambda *a: pytest.fail("zipped"))
    lib.path.write_text("{", encoding="utf-8")
    with pytest.raises(drivelib.LibraryError, match="damaged"):
        save()
    assert lib.path.read_text(encoding="utf-8") == "{"
    lib.path.unlink()
    alone = rd.Drive(drive.path.with_name("none.json"), google=google.google)
    with pytest.raises(rd.DriveError) as e:
        drivezip.save_dataset("anna", "", drive=alone, library=lib, root=root)
    assert e.value.kind == "signed_out"


@pytest.mark.parametrize("at", ["Zipping", "Checking", "Uploading"])
def test_a_cancel_leaves_nothing(google, lib, root, save, at):
    before, cancel = tree(root / "anna"), threading.Event()
    with pytest.raises(rd.DriveError) as e:
        save(progress=lambda text, part: text.startswith(at) and cancel.set(), cancel=cancel)
    assert e.value.kind == "cancelled"
    assert (kept(google), lib.items(), work(lib), passwords(), drivezip.list_sources(root)) == ({}, {}, [], {}, [])
    assert tree(root / "anna") == before
    assert save()["here"]


def test_a_cancel_after_the_last_byte_takes_the_file_back(google, lib, root, save, monkeypatch):
    """Google has the whole file, and the cancel is noticed before it said so."""
    cancel, real = threading.Event(), rd.Drive._send

    def send(self, *a):
        real(self, *a)
        raise rd.DriveError("cancelled", "Cancelled.")

    monkeypatch.setattr(rd.Drive, "_send", send)
    with pytest.raises(rd.DriveError):
        save(cancel=cancel)
    assert kept(google) == {} and lib.items() == {} and drivezip.list_sources(root) == []


def test_a_cancel_google_cannot_hear_is_remembered(google, drive, lib, root, save, monkeypatch):
    real = rd.Drive._send

    def send(self, *a):
        real(self, *a)
        google.fault("GET", "/drive/v3/files/", 50, 500)
        raise rd.DriveError("cancelled", "Cancelled.")

    monkeypatch.setattr(rd.Drive, "_send", send)
    with pytest.raises(rd.DriveError) as e:
        save()
    assert e.value.kind == "cancelled" and len(kept(google)) == 1
    google.faults.clear()
    drivezip.sweep(drive=drive, library=lib)
    assert kept(google) == {} and lib.items() == {} and drivezip.list_sources(root) == []


def test_two_saves_at_once_wait_for_each_other(google, lib, root, save):
    make(root / "bert")
    rows, said, busy = {}, [], threading.Event()

    def first(text, part):
        busy.set()
        time.sleep(0.02)

    one = threading.Thread(target=lambda: rows.update(anna=save(progress=first)))
    one.start()
    assert busy.wait(20)
    rows["bert"] = save("bert", progress=lambda text, part: said.append(text))
    one.join(30)
    assert said[0].startswith("Waiting for another dataset") and len(kept(google)) == 2
    assert {r["name"]: r["uid"] for r in drivezip.list_sources(root)} == {n: r["uid"] for n, r in rows.items()}


def test_a_wait_can_be_cancelled_and_a_sweep_does_not_wait(drive, lib, root, save):
    cancel = threading.Event()
    with drivezip._alone(lib):
        assert drivezip.sweep(drive=drive, library=lib) == 0
        with pytest.raises(rd.DriveError) as e:
            save(progress=lambda *a: cancel.set(), cancel=cancel)
    assert e.value.kind == "cancelled"


# ---------------------------------------------------------------- passwords


@needs_pyzipper
def test_passwords_are_in_the_password_file_only(google, lib, root, save, capfd):
    row = save(password=PW)
    assert row["encrypted"] and row["has_password"] and not row["missing_password"]
    assert passwords() == {"drive:anna:": PW} and drivezip.password_for("anna", root) == PW
    drivezip.set_password("anna", OTHER, root)
    assert drivezip.password_for("anna", root) == OTHER and passwords() == {"drive:anna:": OTHER}
    drivezip.set_password("anna", "", root)
    row = drivezip.list_sources(root)[0]
    assert passwords() == {} and row["missing_password"] and not row["has_password"]
    for file in (root / drivezip.SOURCES_FILE, lib.path):
        assert "SENTINEL" not in file.read_text(encoding="utf-8")
    assert "SENTINEL" not in "".join(capfd.readouterr())


def test_a_zip_without_a_password_takes_none(root, save):
    save()
    with pytest.raises(ValueError, match="has no password"):
        drivezip.set_password("anna", PW, root)
    with pytest.raises(ValueError, match="no Google Drive zip called"):
        drivezip.set_password("nobody", PW, root)
    assert passwords() == {} and drivezip.password_for("anna", root) is drivezip.password_for("nobody", root) is None


@needs_pyzipper
def test_save_again_keeps_the_password_unless_another_is_given(google, drive, lib, root, save, tmp_path):
    save(password=PW)
    edit(root)
    row = save(password=None)
    assert row["encrypted"] and unpacked(google, lib, row["uid"], tmp_path, PW)["1.txt"] == b"a woman in a hat"
    drivezip.set_password("anna", "", root)
    with pytest.raises(hfzip.ZipRefused, match="not saved on this PC") as e:
        save(password=None)
    assert e.value.kind == "password"
    row = save(password=OTHER)
    drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False)  # (an old zip keeps its password till then)
    assert passwords() == {"drive:anna:": OTHER} and unpacked(google, lib, row["uid"], tmp_path, OTHER)
    row = save(password="")
    drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False)
    assert not row["encrypted"] and passwords() == {} and unpacked(google, lib, row["uid"], tmp_path)


@needs_pyzipper
def test_a_save_that_fails_leaves_the_old_zip_with_its_password(google, drive, lib, root, save, tmp_path):
    old = save(password=PW)
    edit(root)
    google.fault("POST", "/upload/", 50, 403, "forbidden")
    with pytest.raises(rd.DriveError):
        save(password=OTHER)
    assert drivezip.password_for("anna", root) == PW and passwords() == {"drive:anna:": PW}
    row = drivezip.list_sources(root)[0]
    assert row["uid"] == old["uid"] and row["changed_here"] and unpacked(google, lib, row["uid"], tmp_path, PW)


HF_KEY = "dataset:me/set:anna.zip"


def with_hugging_face():
    with hfzip.edit_passwords() as saved:
        saved[HF_KEY] = "hf-SENTINEL"


@needs_pyzipper
def test_a_replaced_zip_keeps_its_password_until_it_is_gone(google, drive, lib, root, save, tmp_path):
    with_hugging_face()
    needed = set()
    first = save(password=PW)["uid"]
    needed.add(first)
    edit(root)
    second = save(password=OTHER, in_use=needed.__contains__)["uid"]
    assert drivezip.password_for("anna", root) == drivezip.password_for("anna", root, second) == OTHER
    assert drivezip.password_for("anna", root, first) == PW
    assert unpacked(google, lib, first, tmp_path, drivezip.password_for("anna", root, first))
    drivezip.set_password("anna", "typed again", root)  # (that of the zip of now)
    third = save(password="", in_use=needed.__contains__)["uid"]
    assert drivezip.password_for("anna", root, third) is drivezip.password_for("anna", root) is None
    assert drivezip.password_for("anna", root, first) == PW
    assert passwords() == {HF_KEY: "hf-SENTINEL", f"drive:anna:{first}": PW}  # (the second zip is gone already)
    drivezip.sweep(drive=drive, library=lib, in_use=needed.__contains__)
    assert drivezip.password_for("anna", root, first) == PW
    needed.clear()
    drivezip.sweep(drive=drive, library=lib, in_use=needed.__contains__)
    assert lib.get(first) is None and passwords() == {HF_KEY: "hf-SENTINEL"}


@needs_pyzipper
def test_a_dataset_that_is_removed_leaves_the_replaced_zip_its_password(google, drive, lib, root, save):
    first = save(password=PW)["uid"]
    edit(root)
    save(password=None)
    drivezip.remove_source("anna", root)
    assert passwords() == {f"drive:anna:{first}": PW} and drivezip.password_for("anna", root, first) == PW
    save(password=OTHER)  # (a new dataset of that name)
    assert drivezip.password_for("anna", root, first) == PW and drivezip.password_for("anna", root) == OTHER
    lib.drop(first)  # (as the list's own Remove, and the program ended there)
    assert drivezip.left_passwords(lib) == [f"drive:anna:{first}"]
    drivezip.sweep(drive=drive, library=lib)
    assert passwords() == {"drive:anna:": OTHER} and drivezip.left_passwords(lib) == []


@needs_pyzipper
@pytest.mark.parametrize("at", [("drivezip", "_stage_password", True), ("drive", "_send", True),
                                ("drivezip", "_keep_password", False), ("drivezip", "_keep_password", True),
                                ("hfzip", "_write", 1), ("hfzip", "_write", 2), ("hfzip", "_write", 3),
                                ("hfzip", "_write", 4)])
def test_a_crash_at_any_step_of_save_again_loses_no_password(google, drive, lib, root, save, tmp_path, at):
    """_write: the password file (staged, kept), the record and the password file once more; it ends after the nth."""
    with_hugging_face()
    first = save(password=PW)["uid"]
    edit(root)
    crash(google, drive, lib, root, at, OTHER)

    def readable():
        """Every zip that is there opens with the password that this PC has for it."""
        for uid, item in lib.items().items():
            if item["state"] == "ready":
                assert unpacked(google, lib, uid, tmp_path, drivezip.password_for("anna", root, uid)), uid
        row = drivezip.list_sources(root)[0]
        assert drivezip.password_for("anna", root) == (PW if row["uid"] == first else OTHER)

    readable()
    drivezip.sweep(drive=drive, library=lib)
    readable()
    assert drivezip.password_for("anna", root, first) == PW and passwords()[HF_KEY] == "hf-SENTINEL"
    row = save(password=OTHER)
    drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False)
    readable()
    assert list(lib.items()) == [row["uid"]] and passwords() == {HF_KEY: "hf-SENTINEL", "drive:anna:": OTHER}


def test_a_library_that_cannot_be_read_forgets_no_password(lib, root, save):
    save()
    with hfzip.edit_passwords() as saved:
        saved["drive:anna:" + "a" * 16] = PW
    lib.path.write_text("{broken", encoding="utf-8")
    assert drivezip.left_passwords(lib) == []
    with pytest.raises(ValueError):
        with drivezip._alone(lib):
            pass
    assert passwords() == {"drive:anna:" + "a" * 16: PW}


# ---------------------------------------------------------------- save again and the old file


def test_save_again_switches_the_record_and_leaves_the_old_file_to_the_sweep(google, drive, lib, root, save):
    cache = {"uid": "c" * 16, "sha256": "c" * 64, "size": 7, "saved": 5.0}
    first = save()
    drivezip.set_save_cache("anna", True, root)
    drivezip.set_cache("anna", cache, root)
    edit(root)
    second = save()
    (root / "anna" / "3.txt").write_text("x", encoding="utf-8")
    third = save()
    uids = [r["uid"] for r in (first, second, third)]
    assert len(set(uids)) == 3 and third["save_cache"] and third["here"]
    assert third["cache"] == {**cache, "store": "drive", "path": "anna.rulzcache.zip"}
    assert drivezip.uses(uids[2]) == drivezip.uses("c" * 16) == ["anna"] and drivezip.uses(uids[0]) == []
    assert drivezip.sweep(drive=drive, library=lib) == 0  # nobody says whether a send uses them
    asked = []
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda u: asked.append(u) or u == uids[0]) == 1
    assert set(asked) == set(uids[:2]) and set(lib.items()) == {uids[0], uids[2]}
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda u: False) == 1
    assert list(lib.items()) == [uids[2]] and [len(v) for v in kept(google).values()] == [1]
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda u: pytest.fail("asked again")) == 0


def test_save_again_can_delete_the_old_file_itself(google, lib, root, save):
    save()
    edit(root)
    row = save(in_use=lambda uid: False)
    assert list(lib.items()) == [row["uid"]] and [len(v) for v in kept(google).values()] == [1]


def test_a_file_that_is_lent_or_used_by_another_folder_stays(google, drive, lib, root, save, tmp_path):
    first = save()
    edit(root)
    with drive.lend(lib.entry(first["uid"])) as address:
        address()
        save(in_use=lambda uid: False)
        assert lib.get(first["uid"])
    other = tmp_path / "elsewhere"
    shutil.copytree(root, other)
    data = json.loads((other / drivezip.SOURCES_FILE).read_text(encoding="utf-8"))
    data["sources"] = {"old": {**data["sources"]["anna"], "uid": first["uid"], "sha256": first["sha256"]}}
    (other / drivezip.SOURCES_FILE).write_text(json.dumps(data), encoding="utf-8")
    assert [r["name"] for r in drivezip.list_sources(other)] == ["old"] and drivezip.uses(first["uid"]) == ["old"]
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False) == 0 and lib.get(first["uid"])
    (other / drivezip.SOURCES_FILE).write_text("{", encoding="utf-8")
    for run in (lambda: drivezip.uses(first["uid"]),
                lambda: drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False)):
        with pytest.raises(ValueError, match="cannot be read"):  # never taken for "not used"
            run()
    assert lib.get(first["uid"])


def test_the_old_file_stays_while_the_new_one_is_not_there(google, drive, lib, root, save):
    first = save()
    edit(root)
    second = save()
    google.files[lib.get(second["uid"])["id"]]["trashed"] = True
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False) == 0 and lib.get(first["uid"])


def test_going_back_to_an_earlier_state_keeps_the_file_that_is_used(google, drive, lib, root, save):
    text = root / "anna" / "1.txt"
    was = (text.read_bytes(), text.stat().st_mtime_ns)
    first = save()
    edit(root)
    lib.update(save()["uid"], at=time.time() + 60)  # (the sweep looks at the newest first)
    text.write_bytes(was[0])
    os.utime(text, ns=(was[1], was[1]))
    puts = sum(r[0] == "PUT" for r in google.requests)
    again = save()  # the same bytes: the file that is there is taken
    assert again["uid"] == first["uid"] and sum(r[0] == "PUT" for r in google.requests) == puts
    drivezip.remove_source("anna", root)
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False) == 1
    assert list(lib.items()) == [first["uid"]]


def test_a_file_that_google_lost_is_uploaded_again(google, lib, root, save):
    row = save()
    google.files.pop(lib.get(row["uid"])["id"])
    again = save()
    assert again["uid"] == row["uid"] and lib.get(row["uid"])["id"] in google.files and drivezip.uses(row["uid"])


@needs_pyzipper
def test_another_password_drops_the_saved_cache(google, drive, lib, root, save):
    """Its pack has the key of before: a rental could not open it, and an open one of a dataset that now has a
    password would stay open."""
    save()
    up = drive.begin("Datasets/anna/anna.rulzcache.zip", 4, sha(b"pack"), {"rulz": "cache", "uid": sha(b"pack")[:16]})
    google.add(up.id, up.name, up.parent, "application/zip", b"pack")
    uid = lib.add("cache", up.entry(), "ready")
    drivezip.set_cache("anna", {"uid": uid, "sha256": sha(b"pack"), "size": 4}, root)
    row = save(password=PW, in_use=lambda u: False)
    assert row["cache"] is None and list(lib.items()) == [row["uid"]] and up.id not in google.files


# ---------------------------------------------------------------- what an ended program leaves

PROGRAM = """
import json, os, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/scripts/vast"]
import rulz_drive as rd
from pathlib import Path
from rulztrainer import drivelib, drivezip, hfzip
a = json.loads(sys.argv[2])
hfzip.PASSWORDS = Path(a["passwords"])
drive = rd.Drive(a["drive"], google=rd.Google(**a["google"]), sleep=lambda s: None)
library = drivelib.Library(a["library"])

def die(owner, name, after):
    real, calls = getattr(owner, name), []
    def run(*args, **more):
        if after:
            real(*args, **more)
        calls.append(1)
        if type(after) is int and len(calls) < after:
            return
        os._exit(7)
    setattr(owner, name, run)

owner, name, after = a["at"]
die({"drivezip": drivezip, "drive": rd.Drive, "library": drivelib.Library, "hfzip": hfzip}[owner], name, after)
drivezip.save_dataset("anna", a["password"], drive=drive, library=library, root=Path(a["root"]))
"""


def crash(google, drive, lib, root, at, password=""):
    done = subprocess.run([sys.executable, "-c", PROGRAM, str(REPO), json.dumps({
        "passwords": str(hfzip.PASSWORDS), "drive": str(drive.path), "google": google.google._asdict(),
        "library": str(lib.path), "root": str(root), "password": password, "at": at})],
        timeout=120, capture_output=True, text=True)
    assert done.returncode == 7, done.stderr


@pytest.mark.parametrize("password", ["", pytest.param(PW, marks=needs_pyzipper)])
@pytest.mark.parametrize("at, whole", [
    (("drivezip", "_pack", True), False), (("drivezip", "_stage_password", True), False),
    (("drive", "_send", False), False), (("drive", "_send", True), True), (("drivezip", "_record", False), True),
    (("drivezip", "_record", True), True)])
def test_a_crash_at_each_step_is_finished_by_the_next_sweep(google, drive, lib, root, tmp_path, at, whole, password):
    before = tree(root / "anna")
    crash(google, drive, lib, root, at, password)
    assert work(lib) and tree(root / "anna") == before
    if whole:  # in Drive with its mark, and in the library with the name
        assert len(kept(google)) == 1 and [i["dataset"] for i in lib.items().values()] == ["anna"]
    drivezip.sweep(drive=drive, library=lib)
    assert work(lib) == [] and tree(root / "anna") == before
    rows = drivezip.list_sources(root)
    assert len(rows) == whole == len(lib.items()) == len(kept(google))
    if whole:
        assert rows[0]["here"] and lib.entry(rows[0]["uid"]) and not lib.get(rows[0]["uid"])["unrecorded"]
        assert unpacked(google, lib, rows[0]["uid"], tmp_path, drivezip.password_for("anna", root))
        assert passwords() == ({"drive:anna:": PW} if password else {})


def test_the_zip_of_an_ended_program_is_gone_before_the_disk_is_looked_at(google, drive, lib, root, save, monkeypatch):
    crash(google, drive, lib, root, ("drivezip", "_pack", True))
    seen, real = [], drivezip._make_zip
    monkeypatch.setattr(drivezip, "_make_zip", lambda *a: seen.append(work(lib)) or real(*a))
    assert save()["here"] and seen == [[]]


@needs_pyzipper
@pytest.mark.parametrize("at", [("drive", "_send", True), ("drivezip", "_record", False)])
def test_a_crash_of_save_again_keeps_the_old_zip_usable_until_the_new_one_is(google, drive, lib, root, save, tmp_path,
                                                                           at):
    old = save(password=PW)
    edit(root)
    crash(google, drive, lib, root, at, OTHER)
    row = drivezip.list_sources(root)[0]
    assert row["uid"] == old["uid"] and drivezip.password_for("anna", root) == PW
    puts = sum(r[0] == "PUT" for r in google.requests)
    row = save(password=OTHER)  # the same folder and password: the file of the ended program is taken
    assert row["uid"] != old["uid"] and sum(r[0] == "PUT" for r in google.requests) == puts
    drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False)
    assert drivezip.password_for("anna", root) == OTHER and list(lib.items()) == [row["uid"]]
    assert unpacked(google, lib, row["uid"], tmp_path, OTHER)["1.txt"] == b"a woman in a hat"


@needs_pyzipper
def test_a_crash_between_the_record_and_the_password_loses_no_password(google, drive, lib, root, save, monkeypatch):
    row = save(password=PW)
    edit(root)
    real = drivezip._forget_passwords
    monkeypatch.setattr(drivezip, "_forget_passwords", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        save(password=OTHER)
    monkeypatch.setattr(drivezip, "_forget_passwords", real)
    now = drivezip.list_sources(root)[0]
    assert now["uid"] != row["uid"] and drivezip.password_for("anna", root) == OTHER  # the staged one
    google.files[lib.get(now["uid"])["id"]]["trashed"] = True  # (the user can take it out of the trash again)
    drivezip.sweep(drive=drive, library=lib)
    assert lib.get(now["uid"]) is None and drivezip.password_for("anna", root) == OTHER


def test_an_upload_whose_dataset_got_another_zip_stays_in_the_list(google, drive, lib, root, save):
    crash(google, drive, lib, root, ("drivezip", "_record", False))
    (left,) = lib.items()
    data = {"version": 1, "sources": {"anna": {"store": "drive", "uid": "d" * 16, "sha256": "d" * 64, "size": 5,
                                               "path": "anna.zip", "encrypted": False, "save_cache": False}}}
    (root / drivezip.SOURCES_FILE).write_text(json.dumps(data), encoding="utf-8")
    lib.update(left, replaces=["d" * 16])
    drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False)
    assert drivezip.list_sources(root)[0]["uid"] == "d" * 16 and lib.get(left)["replaces"] == []
    assert lib.entry(left) and not lib.get(left)["unrecorded"] and len(kept(google)) == 1


def test_a_record_that_cannot_be_written_now_is_written_later(google, drive, lib, root, save, monkeypatch):
    real = hfzip._write

    def full(path, data, private=False):
        if path.name == drivezip.SOURCES_FILE:
            raise OSError(28, "No space left on device")
        real(path, data, private)

    monkeypatch.setattr(hfzip, "_write", full)
    with pytest.raises(ValueError, match="cannot be written"):
        save()
    drivezip.sweep(drive=drive, library=lib)  # still full
    assert drivezip.list_sources(root) == [] and len(kept(google)) == 1
    monkeypatch.setattr(hfzip, "_write", real)
    drivezip.sweep(drive=drive, library=lib)
    assert drivezip.list_sources(root)[0]["here"] and len(kept(google)) == 1


def test_a_sweep_without_an_answer_forgets_nothing(google, drive, lib, root):
    crash(google, drive, lib, root, ("drivezip", "_record", False))
    google.fault("GET", "/drive/v3/files/", 50, 503)
    before = lib.path.read_text(encoding="utf-8")
    with pytest.raises(rd.DriveError):
        drivezip.sweep(drive=drive, library=lib)
    assert lib.path.read_text(encoding="utf-8") == before and drivezip.list_sources(root) == []


def test_a_lost_library_is_rebuilt_from_the_marks_in_drive(google, drive, lib, root, save):
    row = save()
    lib.path.unlink()
    assert lib.rebuild(drive) == 1 and lib.entry(row["uid"])["id"] in google.files
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False) == 0 and lib.entry(row["uid"])
    assert drivezip.uses(row["uid"]) == ["anna"] and save()["uid"] == row["uid"] and len(lib.items()) == 1


def test_uses_knows_the_folders_that_other_programs_saved_from(root, save, monkeypatch, tmp_path):
    row = save()
    monkeypatch.setattr(drivezip, "_roots", {})
    monkeypatch.setattr(hfzip, "DATASETS_ROOT", tmp_path / "another")
    assert drivezip.uses(row["uid"]) == ["anna"]


# ---------------------------------------------------------------- a zip of the user's own


@pytest.mark.parametrize("make_zip, password", [
    (plain_zip, ""), (zipcrypto_zip, "old one"), pytest.param(aes_zip, PW, marks=needs_pyzipper)])
def test_a_zip_is_uploaded_as_it_is(google, lib, root, add, tmp_path, make_zip, password):
    files = [("top/a.png", PNG), ("top/a.txt", b"a")]
    path = make_zip(tmp_path / "mine.zip", files, *([password] if password else []))
    data = path.read_bytes()
    row = add(path, password=password)
    assert path.read_bytes() == data == data_of(google, lib, row["uid"])
    assert kept(google).keys() == {"RulZ AI Trainer/Datasets/bert/bert.zip"}
    assert row["encrypted"] == bool(password) and not (row["packed"] or row["here"] or row["changed_here"])
    assert drivezip.password_for("bert", root) == (password or None) and not (root / "bert").exists()
    drivezip.set_save_cache("bert", True, root)
    assert add(path, password=password)["save_cache"] and len(lib.items()) == 1  # the same again: no second upload
    other = add(path, "carl", password)
    assert other["uid"] == row["uid"] and drivezip.uses(row["uid"]) == ["bert", "carl"]
    drivezip.remove_source("bert", root)
    assert drivezip.password_for("carl", root) == (password or None) and drivezip.uses(row["uid"]) == ["carl"]


def test_a_zip_that_no_rental_could_unpack_is_refused(google, lib, root, add, tmp_path):
    good = [("a.png", PNG)]
    damaged = plain_zip(tmp_path / "damaged.zip", good)
    data = bytearray(damaged.read_bytes())
    data[data.index(PNG) + 9] ^= 1
    damaged.write_bytes(bytes(data))
    (tmp_path / "text.zip").write_bytes(b"no zip")
    (tmp_path / "seven.zip").write_bytes(hfzip.SEVEN_MAGIC + b"x" * 40)
    (tmp_path / "a.7z").write_bytes(b"x")
    (tmp_path / "folder.zip").mkdir()
    locked = zipcrypto_zip(tmp_path / "locked.zip", good, "right")
    for path, password in ((damaged, ""), (tmp_path / "text.zip", ""), (tmp_path / "seven.zip", ""),
                           (tmp_path / "a.7z", ""), (tmp_path / "folder.zip", ""), (tmp_path / "nothing.zip", ""),
                           (plain_zip(tmp_path / "out.zip", [("../a.png", PNG)]), ""),
                           (plain_zip(tmp_path / "link.zip", good, [("l", "/etc")]), ""),
                           (plain_zip(tmp_path / "none.zip", [("__MACOSX/x", b"1")]), ""),
                           (plain_zip(tmp_path / "open.zip", good), PW), (locked, ""), (locked, "wrong")):
        with pytest.raises(ValueError) as e:
            add(path, password=password)
        assert "SENTINEL" not in str(e.value) and str(tmp_path) not in str(e.value), path
    assert kept(google) == {} and lib.items() == {} and drivezip.list_sources(root) == [] and passwords() == {}


def test_a_taken_name_is_refused(google, root, add, save, tmp_path):
    one, two = plain_zip(tmp_path / "1.zip", [("a.png", PNG)]), plain_zip(tmp_path / "2.zip", [("b.png", PNG)])
    with pytest.raises(ValueError, match="already a dataset called anna"):
        add(one, "anna")
    add(one)
    for name in ("bert", "Bert"):
        with pytest.raises(ValueError, match="already a Google Drive zip dataset called bert"):
            add(two, name)
    make(root / "bert")  # a folder of its own, of that name
    assert drivezip.list_sources(root)[0]["changed_here"]  # so a send takes the folder, not other pictures
    with pytest.raises(ValueError, match="not made from this folder"):
        save("bert")
    assert len(kept(google)) == 1


# ---------------------------------------------------------------- the record file, removing


def test_removing_forgets_the_record_and_never_deletes_a_folder_that_was_zipped(google, drive, lib, root, save):
    save(password="")
    before = tree(root / "anna")
    path = root / drivezip.SOURCES_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sources"]["anna"]["unzipped"] = {"digest": "x"}  # both: the folder was zipped all the same
    path.write_text(json.dumps(data), encoding="utf-8")
    assert drivezip.remove_source("anna", root, delete_folder=True) is False
    assert tree(root / "anna") == before and drivezip.list_sources(root) == [] and len(kept(google)) == 1
    with pytest.raises(ValueError, match="no Google Drive zip called"):
        drivezip.remove_source("anna", root)
    del data["sources"]["anna"]["packed"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert drivezip.remove_source("anna", root) is False and tree(root / "anna") == before
    path.write_text(json.dumps(data), encoding="utf-8")
    assert drivezip.remove_source("anna", root, delete_folder=True) is True and not (root / "anna").exists()


def test_a_removed_dataset_is_not_brought_back_by_a_save_that_ran(google, drive, lib, root, save):
    save()
    edit(root)

    def progress(text, part):
        if text.startswith("Uploading") and drivezip.list_sources(root):
            drivezip.remove_source("anna", root)

    with pytest.raises(ValueError, match="stays in the list"):
        save(progress=progress)
    assert drivezip.list_sources(root) == [] and len(lib.items()) == 2
    assert drivezip.sweep(drive=drive, library=lib, in_use=lambda uid: False) == 0  # nobody asked to delete the old one
    assert len(lib.items()) == 2 and [len(v) for v in kept(google).values()] == [2]


def test_a_cache_record_must_be_one(root, save):
    save()
    good = {"uid": "a" * 16, "sha256": "a" * 64, "size": 3}
    for bad in ({}, {**good, "uid": "b" * 16}, {**good, "size": 0}, {**good, "sha256": "a"}, {**good, "size": "3"}):
        with pytest.raises(ValueError):
            drivezip.set_cache("anna", bad, root)
    row = drivezip.set_cache("anna", good, root)
    assert row["cache"]["saved"] == pytest.approx(time.time(), abs=60)
    assert drivezip.set_cache("anna", None, root)["cache"] is None
    for run in (lambda: drivezip.set_cache("x", good, root), lambda: drivezip.set_save_cache("x", True, root)):
        with pytest.raises(ValueError, match="no Google Drive zip"):
            run()


def test_entries_that_cannot_be_used_are_not_listed_and_not_lost(root, save):
    odd = {"store": "drive", "uid": "e" * 16, "note": "of a newer version"}
    (root / drivezip.SOURCES_FILE).write_text(json.dumps({"version": 1, "sources": {"odd": odd}}), encoding="utf-8")
    assert drivezip.list_sources(root) == []
    save()
    data = json.loads((root / drivezip.SOURCES_FILE).read_text(encoding="utf-8"))
    assert data["sources"]["odd"] == odd and [r["name"] for r in drivezip.list_sources(root)] == ["anna"]
    assert drivezip.uses("e" * 16) == ["odd"]


def test_a_strict_look_does_not_take_an_unreadable_file_for_no_datasets(root, save):
    save()
    path = root / drivezip.SOURCES_FILE
    assert [r["name"] for r in drivezip.list_sources(root, strict=True)] == ["anna"]
    path.write_text("{broken", encoding="utf-8")
    assert drivezip.list_sources(root) == []
    with pytest.raises(ValueError, match="cannot be read"):
        drivezip.list_sources(root, strict=True)
    path.unlink()
    assert drivezip.list_sources(root, strict=True) == []


def test_programs_that_change_the_records_and_passwords_at_once_lose_nothing(root):
    entry = {"store": "drive", "sha256": "f" * 64, "uid": "f" * 16, "size": 5, "path": "n.zip", "encrypted": True}
    (root / drivezip.SOURCES_FILE).write_text(json.dumps({"version": 1, "sources": {f"n{i}": entry for i in range(4)}}),
                                              encoding="utf-8")
    code = ("import sys; sys.path.insert(0, sys.argv[1])\nfrom pathlib import Path\n"
            "from rulztrainer import drivezip, hfzip\nhfzip.PASSWORDS = Path(sys.argv[2])\n"
            "root, n = Path(sys.argv[3]), sys.argv[4]\n"
            "for i in range(15):\n    drivezip.set_save_cache(n, i % 2 == 0, root)\n"
            "    drivezip.set_password(n, f'{n}-{i}', root)\n")
    programs = [subprocess.Popen([sys.executable, "-c", code, str(REPO), str(hfzip.PASSWORDS), str(root), f"n{i}"])
                for i in range(4)]
    assert [p.wait(120) for p in programs] == [0] * 4
    assert all(r["save_cache"] for r in drivezip.list_sources(root))
    assert passwords() == {f"drive:n{i}:": f"n{i}-14" for i in range(4)}


@needs_pyzipper
def test_no_secret_and_no_file_id_gets_out(google, drive, lib, root, save, capfd, caplog):
    said = []
    row = save(password=PW, progress=lambda text, part: said.append(text))
    edit(root)
    google.fault("POST", "/upload/", 50, 403, "forbidden")
    with pytest.raises(rd.DriveError) as e:
        save(password=OTHER)
    text = " ".join([*said, str(row), str(e.value), str(drivezip.list_sources(root)), caplog.text,
                     (root / drivezip.SOURCES_FILE).read_text(encoding="utf-8"), *capfd.readouterr()])
    assert not [s for s in (*SECRETS, "SENTINEL", "file_id_") if s in text]


# ---------------------------------------------------------------- the tests' own guard


def test_no_test_can_reach_the_user_s_own_files(tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    for path in (rd.CONFIG, rd.Drive().path, hfzip.PASSWORDS, drivelib.Library().path,
                 Path(os.environ["RULZ_DRIVE_LIBRARY_FILE"])):
        assert Path(path).is_relative_to(base), path
