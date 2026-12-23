"""The instance side of saved dataset caches (rulz_agent.py cache-pack, cache-pack-state, cache-place, cache-state):
the detached packing child, the manifest that gives a fresh unzip's pictures their old times back (so every cache key
is the same again), the faces.json / bodies.json keys moved to another root, and the refusals. No network, no GPU."""
import base64
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402

try:
    import pyzipper
except ImportError:  # pragma: no cover - CI installs it
    pyzipper = None

needs_pyzipper = pytest.mark.skipif(pyzipper is None, reason="pyzipper is not installed")

PASSWORD = "s3cret-Pa55 word!"
MARK = "hfzip:" + "a" * 64


# ---------------------------------------------------------------- helpers


@pytest.fixture
def inst(tmp_path, monkeypatch):
    root = tmp_path / "inst"
    (root / "output").mkdir(parents=True)
    monkeypatch.chdir(root)
    return root


def run_agent(*args, config=None):
    agent.SENT_CONFIG = base64.b64encode(json.dumps(config).encode()).decode() if config is not None else ""
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = agent.main(list(args))
    finally:
        agent.SENT_CONFIG = ""
    return code, (json.loads(out.getvalue()) if out.getvalue().strip() else None), err.getvalue()


def file_key(path: Path) -> str:
    """rulztrainer/regions.py _file_key (the faces.json / bodies.json key, and the start of dataset.latent_key)."""
    st = path.stat()
    return f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}"


PICTURES = {"1.png": b"png-one" * 300, "1.txt": b"a woman", "sub/2.jpg": b"jpg-two" * 500}


def make_dataset(root: Path, name="anna") -> Path:
    """datasets/<name> with pictures (times far in the past, as a PC would have them), a hidden file, its mark and a
    .rulz_cache keyed like the trainer keys it."""
    folder = root / "datasets" / name
    for rel, data in PICTURES.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(data)
    for i, rel in enumerate(sorted(PICTURES)):
        t = 1_600_000_000_000_000_000 + i * 1_000_000_000 + 123_400  # a multiple of 100 ns: NTFS keeps it whole
        os.utime(folder / rel, ns=(t, t))
    (folder / ".hidden.png").write_bytes(b"not a picture of the set")
    (folder / ".rulz_upload").write_text(MARK)
    cache = folder / ".rulz_cache"
    (cache / "latents").mkdir(parents=True)
    (cache / "text").mkdir()
    faces = {file_key(folder / "1.png"): {"bbox": [1, 2, 3, 4]}, file_key(folder / "sub" / "2.jpg"): {"bbox": None},
             "/elsewhere/x.png|1|2": {"bbox": None}}
    (cache / "faces.json").write_text(json.dumps(faces))
    (cache / "bodies.json").write_text(json.dumps({file_key(folder / "1.png"): {"emb": [0.5]}}))
    (cache / "latents" / "k1.safetensors").write_bytes(os.urandom(4096))
    (cache / "text" / "t.safetensors").write_bytes(b"text features")
    (cache / "check.json").write_text("{}")
    (cache / "faces.json.123-abcdef01.tmp").write_text("half")  # a write under way: never packed
    (cache / agent.CACHE_PLACED).write_text(json.dumps({"mark": "hfzip:" + "b" * 64}))  # an earlier placing
    return folder


def wait_pack(name="anna", limit=300):
    for _ in range(limit):
        state = run_agent("cache-pack-state", "--name", name)[1]
        if state["state"] not in ("starting", "running"):
            return state
        time.sleep(0.1)
    raise AssertionError(f"the pack did not end: {state}")


def pack(name="anna", password=PASSWORD):
    code, answer, err = run_agent("cache-pack", "--name", name, config={"password": password})
    assert code == 0, err
    assert answer["state"] in ("starting", "running", "done"), answer
    return wait_pack(name)


def unpack_pack(root: Path, zip_path: Path, folder="anna.rulzcache", password=PASSWORD) -> Path:
    """What dataset-unzip does with the pack zip: unpacked (no single top folder to strip) and marked."""
    body = zip_path.read_bytes()
    dest = root / "datasets" / folder
    dest.mkdir(parents=True)
    with pyzipper.AESZipFile(zip_path) as z:
        if password:
            z.setpassword(password.encode())
        z.extractall(dest)
    (dest / ".rulz_upload").write_text("hfzip:" + hashlib.sha256(body).hexdigest())
    return dest


def fresh_unzip_times(folder: Path):
    """Each picture gets a new time, as a fresh unzip on a new instance gives it."""
    for rel in PICTURES:
        t = time.time_ns() // 100 * 100
        os.utime(folder / rel, ns=(t, t))


def can_symlink(tmp_path) -> bool:
    try:
        os.symlink(tmp_path, tmp_path / "probe-link", target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    os.unlink(tmp_path / "probe-link")
    return True


# ---------------------------------------------------------------- the child and its program


def test_the_pack_child_gets_its_program_and_password_on_stdin():
    text = Path(agent.__file__).read_text(encoding="utf-8")
    assert len(agent.PACK_BOOT) < 200 and "PACK_BOOT]" in text
    assert '"-c", PACK_PROGRAM' not in text
    assert agent.PACK_PROGRAM.isascii()


def test_pictures_are_hashed_in_blocks(tmp_path):
    child = agent.embedded(agent.PACK_PROGRAM, "rulz_cachepack_test")
    child.BLOCK = 7
    data = os.urandom(1000)
    (tmp_path / "p.png").write_bytes(data)
    seen = []
    assert child.sha256_of(tmp_path / "p.png", seen.append) == hashlib.sha256(data).hexdigest()
    assert len(seen) == 143 and max(seen) == 7 and sum(seen) == 1000


def test_the_picture_walk_is_the_digest_walk(tmp_path):
    from rulztrainer import hfzip

    folder = make_dataset(tmp_path)
    child = agent.embedded(agent.PACK_PROGRAM, "rulz_cachepack_test")
    rows = child.pictures(str(folder))
    assert [r for r, _, _ in rows] == ["1.png", "1.txt", "sub/2.jpg"]
    import rulz_remote

    # the same files the digests count (they also skip hidden files and folders)
    assert rulz_remote.dataset_digest(folder) == hfzip.folder_digest(folder)
    digest_rows = []
    for d, dirs, names in os.walk(folder):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        digest_rows += [Path(d, n).relative_to(folder).as_posix() for n in sorted(names) if not n.startswith(".")]
    assert digest_rows == [r for r, _, _ in rows]


# ---------------------------------------------------------------- cache-pack and the round trip


@needs_pyzipper
def test_round_trip_puts_the_old_times_back_and_the_cache_in_place(inst, monkeypatch):
    folder = make_dataset(inst)
    keys_before = {rel: file_key(folder / rel) for rel in PICTURES}
    times = {rel: (folder / rel).stat().st_mtime_ns for rel in PICTURES}
    started = []
    real_popen = subprocess.Popen

    def popen(argv, *a, **kw):
        started.append(argv)
        return real_popen(argv, *a, **kw)

    monkeypatch.setattr(agent.subprocess, "Popen", popen)
    state = pack()
    assert state["state"] == "done", state
    assert started and all(PASSWORD not in str(arg) for arg in started[0])
    zip_path = inst / state["path"]
    assert state["path"] == "output/_cachepack/anna.rulzcache.zip"
    assert state["bytes"] == zip_path.stat().st_size
    assert state["sha256"] == hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert not list((inst / "output" / "_cachepack").glob("*.part"))
    for p in (inst / "output").rglob("*"):
        if p.is_file() and p.suffix != ".zip":
            assert PASSWORD.encode() not in p.read_bytes(), p

    with zipfile.ZipFile(zip_path) as z:  # AES: the standard library cannot read it
        names = set(z.namelist())
        infos = {i.filename: i for i in z.infolist()}
        assert all(i.flag_bits & 0x1 for i in infos.values())
        with pytest.raises(Exception):
            z.read("rulzcache.json")
    assert names == {"rulzcache.json", "cache/faces.json", "cache/bodies.json", "cache/latents/k1.safetensors",
                     "cache/text/t.safetensors", "cache/check.json"}
    with pyzipper.AESZipFile(zip_path) as z:
        z.setpassword(PASSWORD.encode())
        manifest = json.loads(z.read("rulzcache.json"))
        assert z.getinfo("cache/latents/k1.safetensors").compress_type == zipfile.ZIP_STORED
        assert z.getinfo("cache/faces.json").compress_type == zipfile.ZIP_DEFLATED
    assert manifest["version"] == 1 and manifest["dataset"] == "anna"
    assert manifest["root"] == folder.resolve().as_posix()
    assert set(manifest["pictures"]) == set(PICTURES)  # hidden files and .rulz_upload left out
    for rel, data in PICTURES.items():
        assert manifest["pictures"][rel] == [len(data), times[rel], hashlib.sha256(data).hexdigest()]

    # a new instance: the dataset unzipped afresh (new times, no cache), then the pack unzipped beside it
    cache_files = {p.relative_to(folder / ".rulz_cache").as_posix(): p.read_bytes()
                   for p in (folder / ".rulz_cache").rglob("*") if p.is_file()}
    import shutil

    shutil.rmtree(folder / ".rulz_cache")
    fresh_unzip_times(folder)
    assert all(file_key(folder / rel) != keys_before[rel] for rel in PICTURES)
    pack_dir = unpack_pack(inst, zip_path)
    mark = (pack_dir / ".rulz_upload").read_text()
    assert run_agent("cache-state", "--name", "anna")[1] == {"name": "anna", "mark": "", "listing": "",
                                                             "placed_listing": ""}

    code, record, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 0, err
    assert {k: record[k] for k in ("mark", "placed", "matched", "changed", "root_same", "kept")} == {
        "mark": mark, "placed": 5, "matched": 3, "changed": 0, "root_same": True, "kept": 0}
    assert {rel: (folder / rel).stat().st_mtime_ns for rel in PICTURES} == times
    assert {rel: file_key(folder / rel) for rel in PICTURES} == keys_before
    faces = json.loads((folder / ".rulz_cache" / "faces.json").read_text())
    assert keys_before["1.png"] in faces and keys_before["sub/2.jpg"] in faces
    for rel in ("latents/k1.safetensors", "text/t.safetensors", "check.json", "bodies.json"):
        assert (folder / ".rulz_cache" / rel).read_bytes() == cache_files[rel]
    assert not (folder / ".rulz_cache" / "faces.json.123-abcdef01.tmp").exists()
    assert not pack_dir.exists()
    placed = json.loads((folder / ".rulz_cache" / agent.CACHE_PLACED).read_text())
    assert placed == record
    state = run_agent("cache-state", "--name", "anna")[1]
    assert state == {"name": "anna", "mark": mark, "listing": record["listing"], "placed_listing": record["listing"]}
    assert record["listing"] and record["unrestored"] == 0 and "note" not in record
    (folder / ".rulz_cache" / "latents" / "k2.safetensors").write_bytes(b"new")  # the run computed something new
    (folder / ".rulz_cache" / "x.tmp").write_bytes(b"partial")  # (a partial file does not count)
    state = run_agent("cache-state", "--name", "anna")[1]
    assert state["placed_listing"] == record["listing"] and state["listing"] != record["listing"]
    (folder / ".rulz_cache" / "latents" / "k2.safetensors").unlink()
    assert run_agent("cache-state", "--name", "anna")[1]["listing"] == record["listing"]
    try:  # the trainer's own key function, where its imports (torch) are installed
        from rulztrainer.regions import _file_key
    except ImportError:
        _file_key = None
    if _file_key is not None:
        assert _file_key(folder / "1.png") in faces

    # idempotent: the pack is gone, the record answers; the same pack again changes nothing and goes
    again = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert again[0] == 0 and again[1] == record
    pack_dir = unpack_pack(inst, zip_path)
    again = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert again[0] == 0 and again[1] == record and not pack_dir.exists()
    assert {rel: (folder / rel).stat().st_mtime_ns for rel in PICTURES} == times


@needs_pyzipper
def test_a_pack_made_elsewhere_moves_the_face_and_body_keys_to_this_root(tmp_path, monkeypatch):
    a = tmp_path / "instance a"
    (a / "output").mkdir(parents=True)
    monkeypatch.chdir(a)
    folder_a = make_dataset(a)
    old_keys = {rel: file_key(folder_a / rel) for rel in PICTURES}
    state = pack()
    assert state["state"] == "done", state

    b = tmp_path / "instance b"
    (b / "output").mkdir(parents=True)
    import shutil

    shutil.copytree(folder_a, b / "datasets" / "anna", ignore=shutil.ignore_patterns(".rulz_cache"))
    monkeypatch.chdir(b)
    folder_b = b / "datasets" / "anna"
    fresh_unzip_times(folder_b)
    unpack_pack(b, a / state["path"])
    code, record, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 0, err
    assert record["root_same"] is False and record["matched"] == 3
    new_keys = {rel: file_key(folder_b / rel) for rel in PICTURES}
    assert all(new_keys[rel] != old_keys[rel] for rel in PICTURES)  # another path
    faces = json.loads((folder_b / ".rulz_cache" / "faces.json").read_text())
    bodies = json.loads((folder_b / ".rulz_cache" / "bodies.json").read_text())
    assert set(faces) == {new_keys["1.png"], new_keys["sub/2.jpg"], "/elsewhere/x.png|1|2"}
    assert faces[new_keys["1.png"]] == {"bbox": [1, 2, 3, 4]}
    assert set(bodies) == {new_keys["1.png"]}


@needs_pyzipper
def test_a_changed_picture_keeps_its_time_and_a_cache_file_already_there_is_kept(inst):
    folder = make_dataset(inst)
    state = pack()
    assert state["state"] == "done", state
    import shutil

    shutil.rmtree(folder / ".rulz_cache")
    fresh_unzip_times(folder)
    (folder / "1.png").write_bytes(b"PNG-ONE" * 300)  # same size, other picture
    (folder / "1.txt").write_bytes(b"a woman, smiling")  # another size
    (folder / "sub" / "2.jpg").unlink()
    t_changed = (folder / "1.png").stat().st_mtime_ns
    (folder / ".rulz_cache" / "text").mkdir(parents=True)
    (folder / ".rulz_cache" / "text" / "t.safetensors").write_bytes(b"computed here")
    unpack_pack(inst, inst / state["path"])
    code, record, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 0, err
    assert (record["matched"], record["changed"], record["missing"], record["kept"], record["placed"]) == (0, 2, 1, 1, 4)
    assert (folder / "1.png").stat().st_mtime_ns == t_changed
    assert (folder / ".rulz_cache" / "text" / "t.safetensors").read_bytes() == b"computed here"


@needs_pyzipper
def test_a_time_the_file_system_does_not_keep_counts_as_unrestored_not_matched(inst, monkeypatch):
    folder = make_dataset(inst)
    state = pack()
    assert state["state"] == "done", state
    import shutil

    shutil.rmtree(folder / ".rulz_cache")
    fresh_unzip_times(folder)
    unpack_pack(inst, inst / state["path"])
    real = agent.os.utime

    def rounding(path, *a, ns=None, **kw):  # a file system that keeps whole seconds only
        if ns is not None:
            ns = tuple(v // 1_000_000_000 * 1_000_000_000 + 7 for v in ns)
        return real(path, *a, ns=ns, **kw)

    monkeypatch.setattr(agent.os, "utime", rounding)
    code, record, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 0, err
    assert record["matched"] == 0 and record["unrestored"] == 3 and "3 picture(s)" in record["note"]


@needs_pyzipper
def test_a_dataset_without_a_password_gets_a_plain_zip(inst):
    make_dataset(inst)
    state = pack(password="")
    assert state["state"] == "done", state
    with zipfile.ZipFile(inst / state["path"]) as z:
        assert json.loads(z.read("rulzcache.json"))["version"] == 1


def test_nothing_to_save_fails_with_kind_empty(inst):
    folder = inst / "datasets" / "anna"
    folder.mkdir(parents=True)
    (folder / "1.png").write_bytes(b"x")
    code, answer, _ = run_agent("cache-pack", "--name", "anna", config={"password": PASSWORD})
    assert code == 0 and answer["state"] == "failed" and answer["kind"] == "empty"
    (folder / ".rulz_cache").mkdir()
    (folder / ".rulz_cache" / agent.CACHE_PLACED).write_text("{}")
    (folder / ".rulz_cache" / "x.json.1-abcdef01.tmp").write_text("{}")
    code, answer, _ = run_agent("cache-pack", "--name", "anna", config={"password": PASSWORD})
    assert answer["state"] == "failed" and answer["kind"] == "empty"
    assert PASSWORD not in json.dumps(answer)


def test_cache_pack_refuses_bad_names_and_a_missing_folder_or_config(inst):
    for bad in ("../anna", ".anna", "a/b", ""):
        assert run_agent("cache-pack", "--name", bad, config={"password": PASSWORD})[0] == 1
    code, _, err = run_agent("cache-pack", "--name", "anna", config={"password": PASSWORD})
    assert code == 1 and "no dataset folder" in err
    (inst / "datasets" / "anna").mkdir(parents=True)
    code, _, err = run_agent("cache-pack", "--name", "anna")
    assert code == 1 and "sent config" in err
    assert run_agent("cache-pack-state", "--name", "anna")[1] == {"name": "anna", "state": "none", "done": 0, "size": 0}


def test_the_child_never_writes_the_password_in_its_errors(tmp_path):
    child = agent.embedded(agent.PACK_PROGRAM, "rulz_cachepack_test")
    folder = make_dataset(tmp_path)
    job = {"name": "anna", "folder": str(folder), "root": folder.as_posix(), "zip": str(tmp_path / "o" / "a.zip"),
           "rel": "output/_cachepack/a.zip", "state": str(tmp_path / "state.json"), "password": PASSWORD}

    def boom(path):
        raise RuntimeError(f"could not read with {PASSWORD} at https://example.invalid/x?token=1")

    child.pictures = boom
    assert child.run(dict(job)) == "failed"
    text = (tmp_path / "state.json").read_text()
    assert PASSWORD not in text and "<password>" in text and "<address>" in text and "token" not in text
    assert json.loads(text)["kind"] == "error"
    assert not (tmp_path / "o" / "a.zip.part").exists()

    child = agent.embedded(agent.PACK_PROGRAM, "rulz_cachepack_test2")
    child.PYZIPPER = "rulz_no_such_module_here"
    child.PIP_COMMAND = [sys.executable, "-c", "pass"]
    assert child.run(dict(job)) == "failed"
    data = json.loads((tmp_path / "state.json").read_text())
    assert data["kind"] == "pyzipper" and PASSWORD not in json.dumps(data)

    child.DISK_MARGIN = 1 << 62
    assert child.run(dict(job)) == "failed"
    assert json.loads((tmp_path / "state.json").read_text())["kind"] == "disk"


def test_a_child_that_died_reads_as_interrupted_and_the_watchdog_waits_for_a_running_one(inst):
    state_path, _ = agent.cachepack_paths("anna")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    agent.write_json(state_path, {"name": "anna", "state": "running", "done": 5, "size": 10, "pid": dead.pid,
                                  "created": time.time() - 5, "updated": time.time()})
    assert run_agent("cache-pack-state", "--name", "anna")[1]["state"] == "interrupted"
    watch = agent.embedded_watch()
    assert not watch.fetching(inst / "output" / "_fetch", time.time())
    import psutil

    me = psutil.Process()
    agent.write_json(state_path, {"name": "anna", "state": "running", "done": 5, "size": 10, "pid": me.pid,
                                  "created": me.create_time(), "updated": time.time()})
    assert run_agent("cache-pack-state", "--name", "anna")[1]["state"] == "running"
    assert watch.fetching(inst / "output" / "_fetch", time.time())  # arriving: no idle stop in the middle of a pack


def test_a_done_pack_whose_zip_went_reads_as_none(inst):
    state_path, _ = agent.cachepack_paths("anna")
    agent.write_json(state_path, {"name": "anna", "state": "done", "done": 3, "size": 3, "pid": 1, "bytes": 3,
                                  "path": "output/_cachepack/anna.rulzcache.zip", "sha256": "0" * 64})
    assert run_agent("cache-pack-state", "--name", "anna")[1]["state"] == "none"
    agent.CACHEPACK_DIR.mkdir(parents=True)
    agent.cachepack_zip("anna").write_bytes(b"zip")
    answer = run_agent("cache-pack-state", "--name", "anna")[1]
    assert answer == {"name": "anna", "state": "done", "done": 3, "size": 3, "path": "output/_cachepack/anna.rulzcache.zip",
                      "bytes": 3, "sha256": "0" * 64}


# ---------------------------------------------------------------- cache-place refusals


def fake_pack(root: Path, pictures=None, files=None, mark=MARK, folder="anna.rulzcache") -> Path:
    pack_dir = root / "datasets" / folder
    (pack_dir / "cache").mkdir(parents=True)
    manifest = {"version": 1, "dataset": "anna", "root": (root / "datasets" / "anna").resolve().as_posix(),
                "made": 1, "pictures": pictures or {}}
    (pack_dir / "rulzcache.json").write_text(json.dumps(manifest))
    for rel, data in (files or {"faces.json": b"{}"}).items():
        (pack_dir / "cache" / rel).parent.mkdir(parents=True, exist_ok=True)
        (pack_dir / "cache" / rel).write_bytes(data)
    if mark:
        (pack_dir / ".rulz_upload").write_text(mark)
    return pack_dir


def plain_dataset(root: Path) -> Path:
    folder = root / "datasets" / "anna"
    folder.mkdir(parents=True)
    (folder / "1.png").write_bytes(b"one")
    os.utime(folder / "1.png", ns=(10**18, 10**18))
    return folder


def row(data: bytes, mtime_ns=1_500_000_000_000_000_000):
    return [len(data), mtime_ns, hashlib.sha256(data).hexdigest()]


@pytest.mark.parametrize("bad", ["../1.png", "/etc/passwd", "sub/../../1.png", "C:/x.png", "a\\..\\b.png", "./1.png",
                                 "a//b.png", ""])
def test_cache_place_refuses_a_manifest_path_that_leaves_the_folder(inst, bad):
    folder = plain_dataset(inst)
    pack_dir = fake_pack(inst, pictures={"1.png": row(b"one"), bad: row(b"one")})
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "nothing was placed" in err
    assert (folder / "1.png").stat().st_mtime_ns == 10**18  # nothing changed before the refusal
    assert not (folder / ".rulz_cache").exists() and pack_dir.is_dir()


def test_cache_place_refuses_bad_rows_names_and_folders_that_are_not_packs(inst):
    folder = plain_dataset(inst)
    fake_pack(inst, pictures={"1.png": [3, "x", "y"]})
    assert "picture row" in run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")[2]
    import shutil

    shutil.rmtree(inst / "datasets" / "anna.rulzcache")
    for name, pack_name in (("anna", "../x"), ("../anna", "p"), ("anna", ".p"), ("anna", "anna")):
        assert run_agent("cache-place", "--name", name, "--pack", pack_name)[0] == 1
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "no unpacked cache pack" in err
    unmarked = fake_pack(inst, mark="")
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "no hfzip mark" in err and unmarked.is_dir()  # someone's folder: never removed
    shutil.rmtree(unmarked)
    no_manifest = fake_pack(inst)
    (no_manifest / "rulzcache.json").unlink()
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "not a cache pack" in err and no_manifest.is_dir()
    shutil.rmtree(no_manifest)
    fake_pack(inst)
    code, _, err = run_agent("cache-place", "--name", "bert", "--pack", "anna.rulzcache")
    assert code == 1 and "no dataset folder" in err
    assert not (folder / ".rulz_cache").exists()


def test_cache_place_never_follows_a_symbolic_link(inst, tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("no symbolic links here")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.png").write_bytes(b"one")
    os.utime(outside / "victim.png", ns=(10**18, 10**18))
    folder = plain_dataset(inst)
    os.symlink(outside / "victim.png", folder / "2.png")
    os.symlink(outside, folder / "linked", target_is_directory=True)

    # a picture behind a link: its target keeps its time
    pack_dir = fake_pack(inst, pictures={"2.png": row(b"one"), "linked/victim.png": row(b"one")})
    code, record, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 0, err
    assert record["missing"] == 2 and record["matched"] == 0
    assert (outside / "victim.png").stat().st_mtime_ns == 10**18
    assert not pack_dir.exists()

    # a link inside the pack: refused before anything moves
    import shutil

    shutil.rmtree(folder / ".rulz_cache")
    pack_dir = fake_pack(inst, files={"faces.json": b"{}"})
    os.symlink(outside / "victim.png", pack_dir / "cache" / "evil.json")
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "symbolic link" in err
    assert not (folder / ".rulz_cache").exists() and pack_dir.is_dir()
    shutil.rmtree(pack_dir)

    # a link in the dataset's .rulz_cache where the pack's files go: refused
    (folder / ".rulz_cache").mkdir()
    os.symlink(outside, folder / ".rulz_cache" / "latents", target_is_directory=True)
    pack_dir = fake_pack(inst, files={"latents/k.safetensors": b"x"})
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "symbolic link" in err
    assert sorted(p.name for p in outside.iterdir()) == ["victim.png"]
    shutil.rmtree(pack_dir)

    # .rulz_cache itself a link: refused
    (folder / ".rulz_cache" / "latents").unlink()
    (folder / ".rulz_cache").rmdir()
    os.symlink(outside, folder / ".rulz_cache", target_is_directory=True)
    fake_pack(inst)
    code, _, err = run_agent("cache-place", "--name", "anna", "--pack", "anna.rulzcache")
    assert code == 1 and "not a folder" in err
    assert sorted(p.name for p in outside.iterdir()) == ["victim.png"]
