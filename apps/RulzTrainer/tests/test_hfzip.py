"""rulztrainer/hfzip.py: Hugging Face password-protected zip datasets (links, the sources and password files, asking
Hugging Face, the safe unzip, fetch_here) and the instance's copy of the unzip (rulz_agent.py UNZIP_PROGRAM,
dataset-unzip, unzip-state). No network: Hugging Face is a fake opener. No GPU."""
import base64
import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import zipfile
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_remote  # noqa: E402

from rulztrainer import hfzip  # noqa: E402

try:
    import pyzipper
except ImportError:  # the AES tests need it (requirements.txt has it); the rest run on the standard library
    pyzipper = None
needs_pyzipper = pytest.mark.skipif(pyzipper is None, reason="pyzipper is not installed")

SHA = "0" * 64
COMMIT = "c" * 40


# ---------------------------------------------------------------- zips for the tests

_CRC = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0xEDB88320 if _c & 1 else _c >> 1
    _CRC.append(_c)


def _zipcrypto(data: bytes, pwd: bytes, check: int) -> bytes:
    """Traditional PKWARE encryption (the standard library can read it but not write it)."""
    k0, k1, k2 = 305419896, 591751049, 878082192

    def update(c):
        nonlocal k0, k1, k2
        k0 = (k0 >> 8) ^ _CRC[(k0 ^ c) & 0xFF]
        k1 = ((k1 + (k0 & 0xFF)) * 134775813 + 1) & 0xFFFFFFFF
        k2 = (k2 >> 8) ^ _CRC[(k2 ^ (k1 >> 24)) & 0xFF]

    for c in pwd:
        update(c)
    out = bytearray()
    for c in bytes(11) + bytes([check]) + data:
        t = (k2 | 2) & 0xFFFF
        out.append(c ^ (((t * (t ^ 1)) >> 8) & 0xFF))
        update(c)
    return bytes(out)


def zipcrypto_zip(path, files, password, deflate=True, attr=0):
    """files: [(name, bytes)] -> a ZipCrypto zip written by hand. attr: each entry's external attributes (1: the
    MS-DOS read-only flag)."""
    pwd = password.encode()
    with open(path, "wb") as f:
        central = []
        for name, data in files:
            crc = zlib.crc32(data) & 0xFFFFFFFF
            if deflate:
                co = zlib.compressobj(6, zlib.DEFLATED, -15)
                comp, method = co.compress(data) + co.flush(), 8
            else:
                comp, method = data, 0
            enc = _zipcrypto(comp, pwd, crc >> 24)
            nb = name.encode()
            off = f.tell()
            f.write(struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 1, method, 0, 0x21, crc, len(enc), len(data),
                                len(nb), 0) + nb + enc)
            central.append((nb, method, crc, len(enc), len(data), off))
        cd = f.tell()
        for nb, method, crc, csize, usize, off in central:
            f.write(struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 1, method, 0, 0x21, crc, csize, usize,
                                len(nb), 0, 0, 0, 0, attr, off) + nb)
        end = f.tell()
        f.write(struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(central), len(central), end - cd, cd, 0))
    return Path(path)


def aes_zip(path, files, password):
    with pyzipper.AESZipFile(path, "w", compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as z:
        z.setpassword(password.encode())
        for name, data in files:
            z.writestr(name, data)
    return Path(path)


def plain_zip(path, files, symlinks=()):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files:
            z.writestr(name, data)
        for name, target in symlinks:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o120777 << 16)
            z.writestr(info, target)
    return Path(path)


IMAGES = [("anna/1.png", b"png-one" * 50), ("anna/1.txt", b"a woman"), ("anna/sub/2.png", b"png-two" * 70)]


def wrong_password_passing_the_check(path):
    """A password ZipCrypto's one-byte check lets through (the data then fails its CRC or its inflate)."""
    with zipfile.ZipFile(path) as z:
        info = z.infolist()[0]
        for n in range(20000):
            pw = f"wrong{n}"
            try:
                z.read(info, pwd=pw.encode())
            except RuntimeError:
                continue
            except Exception:  # noqa: BLE001
                return pw
    raise AssertionError("no password passed the check byte")


# ---------------------------------------------------------------- both copies of the unzip

def agent_unzip():
    return agent.embedded(agent.UNZIP_PROGRAM, "rulz_unzip_test")


@pytest.fixture(params=["hfzip", "agent"])
def extract(request):
    return hfzip.extract_zip if request.param == "hfzip" else agent_unzip().extract_zip


def test_the_unzip_child_gets_its_program_on_stdin_not_its_command_line():
    assert len(agent.UNZIP_BOOT) < 200 and "UNZIP_BOOT]" in Path(agent.__file__).read_text(encoding="utf-8")
    assert '"-c", UNZIP_PROGRAM' not in Path(agent.__file__).read_text(encoding="utf-8")


def test_the_agent_carries_the_same_unzip_code():
    text = (REPO / "rulztrainer" / "hfzip.py").read_text(encoding="utf-8")
    block = text[text.index("# --- copy begins"):text.index("# --- copy ends ---")]
    assert block in agent.UNZIP_PROGRAM
    assert agent.UNZIP_PROGRAM.isascii()


@needs_pyzipper
def test_zipcrypto_and_aes_unpack_with_the_single_top_folder_stripped(tmp_path, extract):
    for i, make in enumerate((lambda p: zipcrypto_zip(p, IMAGES, "secret"), lambda p: aes_zip(p, IMAGES, "secret"))):
        z = make(tmp_path / f"z{i}.zip")
        stage = tmp_path / f"out{i}"
        got = extract(z, stage, "secret")
        assert got["files"] == 3
        assert (stage / "1.png").read_bytes() == IMAGES[0][1] and (stage / "sub" / "2.png").is_file()
        assert not (stage / "anna").exists()


def test_macosx_is_skipped_and_dotfiles_do_not_count_as_a_second_top_folder(tmp_path, extract):
    z = plain_zip(tmp_path / "z.zip", IMAGES + [("__MACOSX/anna/._1.png", b"junk"), (".DS_Store", b"x")])
    extract(z, tmp_path / "out")
    assert (tmp_path / "out" / "1.png").is_file() and not (tmp_path / "out" / "__MACOSX").exists()
    two = plain_zip(tmp_path / "two.zip", [("a/1.png", b"1"), ("b/2.png", b"2")])
    extract(two, tmp_path / "out2")
    assert (tmp_path / "out2" / "a" / "1.png").is_file()  # two top folders: kept as they are
    flat = plain_zip(tmp_path / "flat.zip", [("1.png", b"1")])
    extract(flat, tmp_path / "out3")
    assert (tmp_path / "out3" / "1.png").is_file()


@pytest.mark.parametrize("bad", ["../evil.txt", "anna/../../evil.txt", "/etc/evil.txt", "C:/evil.txt",
                                 "..\\evil.txt", "anna\\..\\..\\evil.txt", "c:evil.txt", "anna/a:stream"])
def test_entries_that_could_leave_the_folder_are_refused_and_nothing_is_written(tmp_path, extract, bad):
    z = plain_zip(tmp_path / "z.zip", [("anna/1.png", b"1"), (bad, b"evil")])
    with pytest.raises(ValueError) as e:
        extract(z, tmp_path / "out")
    assert getattr(e.value, "kind", "zip") == "zip"
    assert not (tmp_path / "out").exists() and not (tmp_path / "evil.txt").exists()


def test_a_symbolic_link_is_refused(tmp_path, extract):
    z = plain_zip(tmp_path / "z.zip", [("anna/1.png", b"1")], symlinks=[("anna/link", "/etc/passwd")])
    with pytest.raises(ValueError, match="symbolic link"):
        extract(z, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_backslashes_are_folder_separators(tmp_path, extract):
    z = plain_zip(tmp_path / "z.zip", [("set\\a\\1.png", b"1"), ("set\\2.png", b"2")])
    extract(z, tmp_path / "out")
    assert (tmp_path / "out" / "a" / "1.png").read_bytes() == b"1"


@needs_pyzipper
def test_a_wrong_password_leaves_nothing_with_a_readable_message(tmp_path, extract):
    zc = zipcrypto_zip(tmp_path / "zc.zip", IMAGES, "secret")
    aes = aes_zip(tmp_path / "aes.zip", IMAGES, "secret")
    for z in (zc, aes):
        with pytest.raises(ValueError) as e:
            extract(z, tmp_path / "out", "nope")
        assert e.value.kind == "password" and "password" in str(e.value).lower()
        assert not (tmp_path / "out").exists()
        with pytest.raises(ValueError) as e:
            extract(z, tmp_path / "out", None)
        assert e.value.kind == "password" and not (tmp_path / "out").exists()


@pytest.mark.parametrize("deflate", [True, False])
def test_a_wrong_zipcrypto_password_that_passes_the_check_byte_fails_on_its_check_and_leaves_nothing(
        tmp_path, extract, deflate):
    big = [("anna/1.png", bytes(range(256)) * 400), ("anna/2.png", b"x" * 1000)]
    z = zipcrypto_zip(tmp_path / "z.zip", big, "secret", deflate=deflate)
    pw = wrong_password_passing_the_check(z)
    with pytest.raises(ValueError) as e:
        extract(z, tmp_path / "out", pw)
    assert e.value.kind == "password" and not (tmp_path / "out").exists()


def test_a_cancel_leaves_nothing(tmp_path, extract):
    z = plain_zip(tmp_path / "z.zip", IMAGES)
    with pytest.raises(ValueError) as e:
        extract(z, tmp_path / "out", cancel=lambda: True)
    assert e.value.kind == "cancelled" and not (tmp_path / "out").exists()


def test_too_little_disk_is_refused_before_anything_is_written(tmp_path, extract, monkeypatch):
    z = plain_zip(tmp_path / "z.zip", IMAGES)
    usage = type("U", (), {"free": 1000, "total": 10, "used": 0})()
    monkeypatch.setattr("shutil.disk_usage", lambda p: usage)
    with pytest.raises(ValueError) as e:
        extract(z, tmp_path / "out")
    assert e.value.kind == "disk" and not (tmp_path / "out").exists()


def test_a_damaged_zip_is_refused(tmp_path, extract):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip at all")
    with pytest.raises(ValueError, match="not a readable zip"):
        extract(bad, tmp_path / "out")


def test_windows_names_are_refused_only_for_windows():
    for name in ("anna/con.txt", "anna/a?.png", "anna/x. "):
        with pytest.raises(hfzip.ZipRefused):
            hfzip.member_parts(name, windows=True)
        assert hfzip.member_parts(name, windows=False)


# ---------------------------------------------------------------- links

@pytest.mark.parametrize("link,want", [
    ("https://huggingface.co/datasets/me/sets/resolve/main/anna.zip",
     ("dataset", "me/sets", "main", "anna.zip")),
    ("https://huggingface.co/datasets/me/sets/blob/v2/folder/Anna%20B.ZIP?download=true",
     ("dataset", "me/sets", "v2", "folder/Anna B.ZIP")),
    ("https://huggingface.co/me/model-repo/resolve/0123abcd/x.zip", ("model", "me/model-repo", "0123abcd", "x.zip")),
    ("hf://datasets/me/sets/a/b.zip", ("dataset", "me/sets", "main", "a/b.zip")),
    ("hf://me/repo/b.zip", ("model", "me/repo", "main", "b.zip")),
    ("  https://huggingface.co/datasets/me/sets/resolve/refs/pr/3/x.zip ", ("dataset", "me/sets", "refs/pr/3", "x.zip")),
])
def test_links_are_parsed(link, want):
    got = hfzip.parse_link(link)
    assert (got["repo_type"], got["repo_id"], got["revision"], got["path"]) == want


@pytest.mark.parametrize("link", ["", "https://example.com/x.zip", "https://huggingface.co/datasets/me/sets",
                                  "https://huggingface.co/datasets/me/sets/resolve/main/x.tar",
                                  "https://huggingface.co/datasets/me/sets/resolve/main/../x.zip",
                                  "https://huggingface.co/datasets/me/sets/resolve/main/x.zip?token=abc"])
def test_bad_links_are_refused_with_a_message(link):
    with pytest.raises(ValueError) as e:
        hfzip.parse_link(link)
    assert str(e.value)


# ---------------------------------------------------------------- a fake Hugging Face

class FakeHub:
    """HEAD on huggingface.co answers like Hugging Face does; GET on the signed address serves the zip."""

    def __init__(self, files):
        self.files = files  # {path: bytes}
        self.requests = []
        self.mode = "lfs"
        self.commit = COMMIT

    def __call__(self, request, timeout=30):
        url, method = request.full_url, request.get_method()
        headers = {k.lower(): v for k, v in request.header_items()}
        self.requests.append((method, url, headers))
        if url.startswith("https://huggingface.co/"):
            path = url.split("/resolve/", 1)[1].split("/", 1)[1]
            path = urllib.parse.unquote(path)
            if self.mode in ("401", "403", "404"):
                raise urllib.error.HTTPError(url, int(self.mode), "no", {}, None)
            if self.mode == "plain":
                raise urllib.error.HTTPError(url, 307, "Temporary", {"Location": "/api/resolve-cache/x"}, None)
            if self.mode == "evil":
                raise urllib.error.HTTPError(url, 302, "Found", {"Location": "https://evil.example.com/x"}, None)
            if path not in self.files:
                raise urllib.error.HTTPError(url, 404, "no", {}, None)
            body = self.files[path]
            raise urllib.error.HTTPError(url, 302, "Found", {
                "Location": f"https://cas-bridge.xethub.hf.co/{hashlib.sha256(body).hexdigest()}?sig=SECRET",
                "X-Linked-ETag": f'"{hashlib.sha256(body).hexdigest()}"', "X-Linked-Size": str(len(body)),
                "X-Repo-Commit": self.commit}, None)
        assert "authorization" not in headers, "the token went to the CDN"
        if self.mode == "hop" and "hop=1" not in url:
            raise urllib.error.HTTPError(url, 302, "Found", {"Location": url + "&hop=1"}, None)
        sha = url.split("/")[-1].split("?")[0]
        body = next(b for b in self.files.values() if hashlib.sha256(b).hexdigest() == sha)
        start = int(headers.get("range", "bytes=0-")[6:].rstrip("-") or 0)
        response = io.BytesIO(body[start:])
        response.status = 206 if start else 200
        return response

    def gets(self):
        return [r for r in self.requests if r[0] == "GET"]


LINK = "https://huggingface.co/datasets/me/sets/resolve/main/anna.zip"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / ".rulztrainer" / "zip_passwords.json")
    monkeypatch.setenv("HF_TOKEN", "hf_secrettokenvalue123")
    return root


def hub_with(tmp_path, password="secret", files=IMAGES):
    z = zipcrypto_zip(tmp_path / "anna.zip", files, password)
    return FakeHub({"anna.zip": z.read_bytes()})


def test_sources_and_passwords_live_in_two_files_that_never_mix(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    src = hfzip.add_source(LINK, "anna", "pa55-word!", root=home)
    assert src["sha256"] == hashlib.sha256(hub.files["anna.zip"]).hexdigest() and src["commit"] == COMMIT
    assert src["has_password"] and not src["here"] and not src["changed_here"] and src["revision"] == "main"
    assert hub.requests[0][2]["authorization"] == "Bearer hf_secrettokenvalue123"
    sources_text = (home / hfzip.SOURCES_FILE).read_text(encoding="utf-8")
    assert "pa55-word!" not in sources_text and "hf_secret" not in sources_text and "sig=" not in sources_text
    stored = json.loads(hfzip.PASSWORDS.read_text(encoding="utf-8"))
    assert stored == {"version": 1, "passwords": {"dataset:me/sets:anna.zip": "pa55-word!"}}
    assert hfzip.password_for("dataset", "me/sets", "anna.zip") == "pa55-word!"
    listed = hfzip.list_sources(home)
    assert [s["name"] for s in listed] == ["anna"] and "password" not in json.dumps(listed).replace("has_password", "")
    hfzip.set_password("anna", "other", root=home)
    assert hfzip.password_for("dataset", "me/sets", "anna.zip") == "other"
    hfzip.remove_source("anna", root=home)
    assert hfzip.list_sources(home) == [] and hfzip.password_for("dataset", "me/sets", "anna.zip") is None


def test_names_follow_the_dataset_rules_and_are_not_taken_twice(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    (home / "taken").mkdir()
    for name, bad in (("", "name"), ("con", "letters"), ("a/b", "letters"), ("taken", "already")):
        with pytest.raises(ValueError, match=bad):
            hfzip.add_source(LINK, name, "pw", root=home, check=False)
    hfzip.add_source(LINK, "anna", "pw", root=home, check=False)
    with pytest.raises(ValueError, match="another"):
        hfzip.add_source("hf://datasets/me/sets/other.zip", "anna", "pw", root=home, check=False)
    with pytest.raises(ValueError, match="already"):
        hfzip.add_source(LINK, "ANNA", "pw", root=home, check=False)
    again = hfzip.add_source(LINK, "anna", "new", root=home, check=False)  # the same zip: updated
    assert again["has_password"] and hfzip.password_for("dataset", "me/sets", "anna.zip") == "new"


@pytest.mark.parametrize("mode,message", [("401", "private"), ("403", "refused the token"), ("404", "not in that"),
                                          ("plain", "LFS/Xet"), ("evil", "not allowed")])
def test_hugging_face_refusals_are_readable_and_save_nothing(tmp_path, home, monkeypatch, mode, message):
    hub = hub_with(tmp_path)
    hub.mode = mode
    monkeypatch.setattr(hfzip, "OPENER", hub)
    with pytest.raises(ValueError, match=message) as e:
        hfzip.add_source(LINK, "anna", "pw", root=home)
    assert "hf_secret" not in str(e.value) and "http" not in str(e.value)
    assert hfzip.list_sources(home) == [] and not hfzip.PASSWORDS.exists()


def test_fetch_here_unpacks_skips_when_unchanged_and_sees_local_edits(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.add_source(LINK, "anna", "secret", root=home)
    seen = []
    folder = hfzip.fetch_here("anna", root=home, progress=lambda t, f: seen.append((t, f)))
    assert folder == home / "anna" and (folder / "1.png").read_bytes() == IMAGES[0][1]
    assert (folder / ".rulz_upload").read_text() == "hfzip:" + hashlib.sha256(hub.files["anna.zip"]).hexdigest()
    assert seen[-1][1] == 1.0 and all("secret" not in t and "sig=" not in t for t, _ in seen)
    assert len(hub.gets()) == 1 and not list((home / ".rulz_incoming").iterdir())
    src = hfzip.list_sources(home)[0]
    assert src["here"] and not src["changed_here"]
    hfzip.fetch_here("anna", root=home)
    assert len(hub.gets()) == 1  # unchanged: nothing downloaded
    text = folder / "1.txt"
    text.write_text("a woman, edited")
    os.utime(text, (time.time() + 5, time.time() + 5))
    src = hfzip.list_sources(home)[0]
    assert not src["here"] and src["changed_here"]
    assert hfzip.source_for_path(str(folder), home)["name"] == "anna"
    assert hfzip.source_for_path("datasets/anna", home)["name"] == "anna"
    assert hfzip.source_for_path(str(home / "other"), home) is None


def test_a_wrong_password_on_fetch_keeps_the_old_folder_untouched(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hfzip.fetch_here("anna", root=home)
    before = sorted(p.name for p in (home / "anna").rglob("*"))
    new = zipcrypto_zip(tmp_path / "new.zip", IMAGES + [("anna/3.png", b"three")], "secret")
    hub.files["anna.zip"] = new.read_bytes()  # a new version on Hugging Face
    hfzip.set_password("anna", "wrong!", root=home)
    with pytest.raises(ValueError, match="password") as e:
        hfzip.fetch_here("anna", root=home)
    assert "wrong!" not in str(e.value)
    assert sorted(p.name for p in (home / "anna").rglob("*")) == before
    assert not [p for p in (home / ".rulz_incoming").iterdir() if p.is_dir()]
    hfzip.set_password("anna", "secret", root=home)
    hfzip.fetch_here("anna", root=home)
    assert (home / "anna" / "3.png").read_bytes() == b"three" and not list(home.glob(".rulz_incoming/anna-*"))


def test_a_cancelled_fetch_leaves_nothing(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    hfzip.add_source(LINK, "anna", "secret", root=home)
    with pytest.raises(ValueError, match="Cancelled"):
        hfzip.fetch_here("anna", root=home, cancel=lambda: True)
    assert not (home / "anna").exists() and not list((home / ".rulz_incoming").iterdir())


def test_remove_with_delete_folder_deletes_only_a_folder_it_made(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hfzip.fetch_here("anna", root=home)
    hfzip.remove_source("anna", root=home, delete_folder=True)
    assert not (home / "anna").exists()


def test_the_unpack_digest_is_the_send_flows_digest(tmp_path):
    folder = tmp_path / "set"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.png").write_bytes(b"1")
    (folder / "sub" / "b.txt").write_bytes(b"22")
    (folder / ".rulz_cache").mkdir()
    (folder / ".rulz_cache" / "x").write_bytes(b"cache")
    assert hfzip.folder_digest(folder) == rulz_remote.dataset_digest(folder)


# ---------------------------------------------------------------- the instance: dataset-unzip and unzip-state

@pytest.fixture
def inst(tmp_path, monkeypatch):
    root = tmp_path / "inst"
    (root / "output").mkdir(parents=True)
    monkeypatch.chdir(root)
    return root


def run_agent(*args, config=None):
    agent.SENT_CONFIG = base64.b64encode(json.dumps(config).encode()).decode() if config else ""
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = agent.main(list(args))
    finally:
        agent.SENT_CONFIG = ""
    return code, (json.loads(out.getvalue()) if out.getvalue().strip() else None), err.getvalue()


def arrived(inst, zip_path, name="anna.zip"):
    body = Path(zip_path).read_bytes()
    sha = hashlib.sha256(body).hexdigest()
    rel = f"models/sent/{sha[:12]}/{name}"
    (inst / rel).parent.mkdir(parents=True, exist_ok=True)
    (inst / rel).write_bytes(body)
    agent.write_sent_record(rel, len(body), sha)
    return rel, "hfzip:" + sha


@needs_pyzipper
def test_dataset_unzip_runs_detached_writes_the_mark_and_removes_the_zip(tmp_path, inst):
    rel, mark = arrived(inst, aes_zip(tmp_path / "z.zip", IMAGES, "secret"))
    code, answer, err = run_agent("dataset-unzip", "--zip", rel, "--name", "anna",
                                  config={"password": "secret", "mark": mark})
    assert code == 0, err
    for _ in range(200):
        state = run_agent("unzip-state", "--name", "anna")[1]
        if state["state"] not in ("starting", "running"):
            break
        time.sleep(0.1)
    assert state["state"] == "done", state
    assert (inst / "datasets" / "anna" / "1.png").is_file()
    assert (inst / "datasets" / "anna" / ".rulz_upload").read_text() == mark
    assert not (inst / rel).exists() and not agent.sent_record(rel)
    assert not list((inst / "datasets" / ".rulz_incoming").iterdir())
    state_files = list((inst / "output" / "_fetch").glob("unzip-*.json"))
    assert state_files and all(b"secret" not in p.read_bytes() for p in state_files)
    again = run_agent("dataset-unzip", "--zip", rel, "--name", "anna", config={"password": "secret", "mark": mark})
    assert again[1]["state"] == "done"  # the same mark: nothing to do (the zip is gone, that is fine)


def test_dataset_unzip_never_unpacks_over_another_folder_and_refuses_bad_input(tmp_path, inst):
    rel, mark = arrived(inst, plain_zip(tmp_path / "z.zip", IMAGES))
    (inst / "datasets" / "anna").mkdir(parents=True)
    (inst / "datasets" / "anna" / "keep.png").write_bytes(b"theirs")
    code, _, err = run_agent("dataset-unzip", "--zip", rel, "--name", "anna", config={"password": "", "mark": mark})
    assert code == 1 and "not unpacked over" in err
    for bad in (["--zip", "../x.zip", "--name", "b"], ["--zip", rel, "--name", "../b"], ["--zip", rel, "--name", ".b"]):
        assert run_agent("dataset-unzip", *bad, config={"password": "", "mark": mark})[0] == 1
    assert run_agent("dataset-unzip", "--zip", rel, "--name", "b", config={"password": "", "mark": "x"})[0] == 1
    assert (inst / "datasets" / "anna" / "keep.png").read_bytes() == b"theirs"


def test_the_unzip_child_fails_cleanly_on_a_wrong_password_and_keeps_the_zip(tmp_path, inst, monkeypatch):
    rel, mark = arrived(inst, zipcrypto_zip(tmp_path / "z.zip", IMAGES, "secret"))
    (inst / "output" / "_fetch").mkdir(parents=True, exist_ok=True)
    child = agent_unzip()
    monkeypatch.setattr(child, "fast_unzipper", lambda pw: None)  # the Python path (the system unzips are tested below)
    job = {"zip": rel, "record": str(agent.sent_record_path(rel)), "datasets": "datasets", "name": "anna",
           "password": "nope", "mark": mark, "state": str(inst / "output" / "_fetch" / "u.json")}
    assert child.run(job) == "failed"
    state = json.loads((inst / "output" / "_fetch" / "u.json").read_text())
    assert state["kind"] == "password" and "nope" not in json.dumps(state)
    assert not (inst / "datasets" / "anna").exists() and (inst / rel).exists()
    assert not [p for p in (inst / "datasets" / ".rulz_incoming").iterdir()]


def test_a_running_unzip_counts_as_arriving_for_the_watchdog(tmp_path, inst):
    watch = agent.embedded(agent.WATCH_PROGRAM, "rulz_watch_test")
    state_path, _ = agent.unzip_paths("anna")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"state": "running", "pid": os.getpid(), "created": None}))
    assert watch.fetching(inst / "output" / "_fetch", time.time())


HAS_UNZIP = hasattr(os, "fork") and bool(__import__("shutil").which("unzip"))
HAS_7Z = os.name == "nt" and hfzip.fast_unzipper("secret") is not None
if os.environ.get("RULZ_REQUIRE_REAL_UNZIP") and not HAS_UNZIP:  # the Linux CI job: this route must really run
    raise RuntimeError("RULZ_REQUIRE_REAL_UNZIP is set but there is no fork + unzip here")


def unzip_copies():
    return [hfzip, agent_unzip()]


def counting_python(monkeypatch, module):
    used = []
    real = module.extract_zip
    monkeypatch.setattr(module, "extract_zip", lambda *a, **k: (used.append(1), real(*a, **k))[1])
    return used


@pytest.mark.skipif(not (HAS_UNZIP or HAS_7Z), reason="needs Linux and unzip, or Windows and 7-Zip")
@pytest.mark.parametrize("which", ["hfzip", "agent"])
def test_a_real_system_unzip_takes_the_password_without_a_command_line(tmp_path, monkeypatch, which):
    child = hfzip if which == "hfzip" else agent_unzip()
    monkeypatch.setattr(child, "STALL", 20.0)
    z = zipcrypto_zip(tmp_path / "z.zip.part", IMAGES, "secret")  # fetch_here's download keeps this name
    used = counting_python(monkeypatch, child)
    started = []
    real_popen = child.subprocess.Popen
    monkeypatch.setattr(child.subprocess, "Popen", lambda args, *a, **k: (started.append(list(args)),
                                                                          real_popen(args, *a, **k))[1])
    slow = []
    out = child.unpack(str(z), str(tmp_path / "out"), "secret", slow=slow.append)
    assert out["files"] == 3 and used == [] and slow == [] and (tmp_path / "out" / "sub" / "2.png").is_file()
    assert (tmp_path / "out" / "1.png").read_bytes() == IMAGES[0][1]
    assert not (tmp_path / "out.raw").exists()
    assert all("secret" not in " ".join(a) for a in started)  # 7-Zip: the password went to its standard input
    with pytest.raises(ValueError) as e:
        child.unpack(str(z), str(tmp_path / "out2"), "nope")
    assert e.value.kind == "password" and not (tmp_path / "out2").exists() and not (tmp_path / "out2.raw").exists()


@pytest.mark.skipif(not HAS_UNZIP, reason="needs Linux and unzip")
def test_unzip_gets_the_password_only_once_it_reads_it(tmp_path, monkeypatch):
    """unzip prints its prompt, then turns echo off, which throws away what was typed before (here with a pause between
    the two, as on a busy machine)."""
    slow = tmp_path / "unzip"
    slow.write_text(f"""#!{sys.executable}
import os, sys, termios, time
sys.stderr.write("password: "); sys.stderr.flush()
time.sleep(0.5)
new = termios.tcgetattr(0)
new[3] &= ~termios.ECHO
termios.tcsetattr(0, termios.TCSAFLUSH, new)
word = sys.stdin.readline().strip()
os.execvp("unzip", ["unzip", "-P", word] + sys.argv[1:])
""", encoding="utf-8")
    slow.chmod(0o755)
    for i, child in enumerate(unzip_copies()):
        monkeypatch.setattr(child, "STALL", 5.0)
        z = zipcrypto_zip(tmp_path / f"z{i}.zip", IMAGES, "secret")
        out = tmp_path / f"out{i}"
        child.system_unzip(str(z), str(out), "secret", None, str(slow))
        assert (out / "1.png").read_bytes() == IMAGES[0][1]


@pytest.mark.skipif(not (HAS_UNZIP or HAS_7Z), reason="needs Linux and unzip, or Windows and 7-Zip")
def test_a_cancel_stops_the_system_unzip_and_leaves_nothing(tmp_path):
    for i, child in enumerate(unzip_copies()):
        z = zipcrypto_zip(tmp_path / f"z{i}.zip", IMAGES, "secret")
        tool = child.fast_unzipper("secret")
        with pytest.raises(ValueError) as e:
            tool[0](str(z), str(tmp_path / f"out{i}"), "secret", None, tool[1], cancel=lambda: True)
        assert e.value.kind == "cancelled"
        assert not (tmp_path / f"out{i}").exists() and not (tmp_path / f"out{i}.raw").exists()


def test_a_redirect_on_the_cdn_is_followed_and_checked(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hub.mode = "hop"
    assert (hfzip.fetch_here("anna", root=home) / "1.png").is_file()
    assert any("hop=1" in url for _, url, _ in hub.gets())



# ---------------------------------------------------------------- fix round: ChangedHere, refresh, quick list, guards

def test_a_folder_changed_here_is_not_replaced_without_overwrite_changes(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.add_source(LINK, "anna", "secret", root=home)
    folder = hfzip.fetch_here("anna", root=home)
    text = folder / "1.txt"
    text.write_text("a woman, edited")
    os.utime(text, (time.time() + 5, time.time() + 5))
    asked = len(hub.requests)
    with pytest.raises(hfzip.ChangedHere, match="changed on this PC since it was unzipped") as e:
        hfzip.fetch_here("anna", root=home)
    assert isinstance(e.value, ValueError) and len(hub.requests) == asked  # nothing asked, nothing downloaded
    assert text.read_text() == "a woman, edited"
    hfzip.fetch_here("anna", root=home, overwrite_changes=True)
    assert text.read_bytes() == b"a woman" and len(hub.gets()) == 2
    src = hfzip.list_sources(home)[0]
    assert src["here"] and not src["changed_here"]


def test_refresh_source_picks_up_a_zip_replaced_on_hugging_face(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    before = hfzip.add_source(LINK, "anna", "secret", root=home)
    assert hfzip.refresh_source("anna", root=home) == before  # unchanged
    new = zipcrypto_zip(tmp_path / "new.zip", IMAGES + [("anna/3.png", b"three")], "secret").read_bytes()
    hub.files["anna.zip"] = new
    hub.commit = "d" * 40
    got = hfzip.refresh_source("anna", root=home)
    assert got["sha256"] == hashlib.sha256(new).hexdigest() and got["size"] == len(new) and got["commit"] == "d" * 40
    assert hfzip.list_sources(home)[0]["sha256"] == got["sha256"]
    hub.mode = "401"
    with pytest.raises(ValueError) as e:
        hfzip.refresh_source("anna", root=home)
    assert "hf_secret" not in str(e.value) and "http" not in str(e.value)
    assert hfzip.list_sources(home)[0]["sha256"] == got["sha256"]  # the old record stays
    with pytest.raises(ValueError, match="no Hugging Face zip"):
        hfzip.refresh_source("nobody", root=home)


def test_list_sources_without_digests_skips_the_folder_walk(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hfzip.add_source("hf://datasets/me/sets/other.zip", "bob", "pw", root=home, check=False)
    folder = hfzip.fetch_here("anna", root=home)
    (folder / "1.txt").write_text("edited")
    os.utime(folder / "1.txt", (time.time() + 5, time.time() + 5))

    def no_walk(path):
        raise AssertionError("walked the folder")

    monkeypatch.setattr(hfzip, "folder_digest", no_walk)
    quick = {s["name"]: (s["here"], s["changed_here"]) for s in hfzip.list_sources(home, digests=False)}
    assert quick == {"anna": (True, False), "bob": (False, False)}


def test_remove_source_says_whether_it_deleted_a_folder(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hfzip.fetch_here("anna", root=home)
    assert hfzip.remove_source("anna", root=home, delete_folder=True) is True and not (home / "anna").exists()
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hfzip.fetch_here("anna", root=home)
    assert hfzip.remove_source("anna", root=home) is False and (home / "anna").is_dir()  # kept without delete_folder
    (home / "anna").rename(home / "kept")
    hfzip.add_source(LINK, "anna", "secret", root=home, check=False)
    (home / "anna").mkdir()  # a folder this source did not unpack (no record)
    assert hfzip.remove_source("anna", root=home, delete_folder=True) is False and (home / "anna").is_dir()


def test_two_names_of_one_zip_do_not_download_into_the_same_part_file_at_once(tmp_path, home, monkeypatch):
    hub = hub_with(tmp_path)
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.add_source(LINK, "anna", "secret", root=home)
    hfzip.add_source(LINK, "anna2", "secret", root=home)
    refused = []

    def progress(text, frac):
        if text.startswith("Downloading") and not refused:
            try:
                hfzip.fetch_here("anna2", root=home)
                refused.append("not refused")
            except ValueError as e:
                refused.append(str(e))

    hfzip.fetch_here("anna", root=home, progress=progress)
    assert refused and "already being downloaded" in refused[0]
    assert not (home / "anna2").exists()
    assert (hfzip.fetch_here("anna2", root=home) / "1.png").is_file()  # the guard was let go


def test_the_system_unzip_route_counts_what_unzip_writes_macosx_included(tmp_path, monkeypatch):
    child = agent_unzip()
    z = plain_zip(tmp_path / "z.zip", IMAGES + [("__MACOSX/anna/._big", b"\0" * 3_000_000)])
    usage = type("U", (), {"free": child.DISK_MARGIN + 1_000_000, "total": 10, "used": 0})()
    monkeypatch.setattr(child.shutil, "disk_usage", lambda p: usage)
    with pytest.raises(child.Fallback):  # the whole archive does not fit: Python unpacks it (planned files only)
        child.system_unzip(str(z), str(tmp_path / "out"), "secret")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.raw").exists()
    assert child.extract_zip(str(z), str(tmp_path / "out"))["files"] == 3


# ---------------------------------------------------------------- ZipCrypto speed, AES and pyzipper

@needs_pyzipper
def test_zip_encryption_reads_the_headers(tmp_path):
    assert hfzip.zip_encryption(zipcrypto_zip(tmp_path / "c.zip", IMAGES, "pw")) == "zipcrypto"
    assert hfzip.zip_encryption(aes_zip(tmp_path / "a.zip", IMAGES, "pw")) == "aes"
    assert hfzip.zip_encryption(plain_zip(tmp_path / "p.zip", IMAGES)) == "none"
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        hfzip.zip_encryption(tmp_path / "bad.zip")


def test_the_slow_text_estimates_the_time():
    text = hfzip.slow_text(10_000_000_000)
    assert text.startswith("old ZipCrypto encryption, unpacking runs at about 1 MB/s (about 2 h 50 min for 10.0 GB)")
    assert "AES-256 zips unpack about 40x faster" in text
    assert "(about 17 min for 1.0 GB)" in hfzip.slow_text(1_000_000_000)
    assert "under a minute" in hfzip.slow_text(1000)


@needs_pyzipper
def test_python_decrypting_zipcrypto_says_how_slow_and_only_then(tmp_path, monkeypatch):
    for child in unzip_copies():
        monkeypatch.setattr(child, "fast_unzipper", lambda pw: None)  # Windows without 7-Zip, or no unzip
        for i, (make, want) in enumerate(((lambda p: zipcrypto_zip(p, IMAGES, "secret"), 1),
                                          (lambda p: aes_zip(p, IMAGES, "secret"), 0))):
            slow = []
            out = tmp_path / f"{child.__name__}-{i}"
            child.unpack(str(make(tmp_path / f"{child.__name__}-{i}.zip")), str(out), "secret", slow=slow.append)
            assert len(slow) == want and (out / "1.png").is_file()
            if want:
                assert "old ZipCrypto encryption" in slow[0] and "about 1 MB/s" in slow[0]


def test_a_failing_system_unzip_falls_back_to_python_with_the_slow_note(tmp_path, monkeypatch):
    for child in unzip_copies():
        def broken(*a, **k):
            raise child.Fallback()
        monkeypatch.setattr(child, "fast_unzipper", lambda pw, f=broken: (f, "x"))
        slow = []
        out = tmp_path / child.__name__
        child.unpack(str(zipcrypto_zip(tmp_path / f"{child.__name__}.zip", IMAGES, "secret")), str(out), "secret",
                     slow=slow.append)
        assert len(slow) == 1 and (out / "sub" / "2.png").is_file()


def test_7zip_is_used_on_windows_only_for_an_ascii_password(monkeypatch):
    monkeypatch.setattr(hfzip, "SEVEN_ZIP_PLACES", ())  # (7-Zip's own folder comes first where it is installed)
    monkeypatch.setattr(hfzip.os, "name", "nt")
    monkeypatch.delattr(hfzip.os, "fork", raising=False)
    monkeypatch.setattr(hfzip.shutil, "which", lambda n: r"C:\7z\7z.exe" if n == "7z" else None)
    assert hfzip.fast_unzipper("secret") == (hfzip.seven_zip_unzip, r"C:\7z\7z.exe")
    assert hfzip.fast_unzipper("geheim\u00e4") is None and hfzip.fast_unzipper("") is None


def test_fetch_here_shows_the_slow_note_when_python_decrypts_zipcrypto(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    monkeypatch.setattr(hfzip, "fast_unzipper", lambda pw: None)
    hfzip.add_source(LINK, "anna", "secret", root=home)
    seen = []
    hfzip.fetch_here("anna", root=home, progress=lambda t, f: seen.append(t))
    assert any(t.startswith("anna: old ZipCrypto encryption, unpacking runs at about 1 MB/s") for t in seen)
    assert all("secret" not in t for t in seen)


class _NoPyzipper:
    """A meta path finder that makes `import pyzipper` fail, as on an install that predates it."""

    def find_spec(self, name, path=None, target=None):
        if name == "pyzipper" or name.startswith("pyzipper."):
            raise ModuleNotFoundError("No module named 'pyzipper'")
        return None


def test_ensure_pyzipper_installs_it_once_with_this_python_or_says_what_to_run(monkeypatch):
    blocker = _NoPyzipper()
    monkeypatch.setattr(sys, "meta_path", [blocker] + sys.meta_path)
    monkeypatch.delitem(sys.modules, "pyzipper", raising=False)
    runs = []
    monkeypatch.setattr(hfzip.subprocess, "run", lambda args, **k: runs.append(args))  # never a real pip here
    with pytest.raises(ValueError) as e:
        hfzip.ensure_pyzipper()
    assert runs == [[sys.executable, "-m", "pip", "install", "-q", "pyzipper"]]
    assert "pip install pyzipper" in str(e.value) and "install.bat" in str(e.value)
    if pyzipper is not None:  # the install worked: the import goes through afterwards
        def installs(args, **k):
            runs.append(args)
            sys.meta_path.remove(blocker)
        monkeypatch.setattr(hfzip.subprocess, "run", installs)
        seen = []
        hfzip.ensure_pyzipper(lambda t, f: seen.append(t))
        assert len(runs) == 2 and any("installing pyzipper" in t for t in seen)
        hfzip.ensure_pyzipper()
        assert len(runs) == 2  # there now: pip is not run again


@needs_pyzipper
def test_fetch_here_of_an_aes_zip_without_pyzipper_fails_clearly(tmp_path, home, monkeypatch):
    z = aes_zip(tmp_path / "anna.zip", IMAGES, "secret")
    monkeypatch.setattr(hfzip, "OPENER", FakeHub({"anna.zip": z.read_bytes()}))
    hfzip.add_source(LINK, "anna", "secret", root=home)
    monkeypatch.setattr(sys, "meta_path", [_NoPyzipper()] + sys.meta_path)
    monkeypatch.delitem(sys.modules, "pyzipper", raising=False)
    monkeypatch.setattr(hfzip.subprocess, "run", lambda args, **k: None)
    with pytest.raises(ValueError, match="pyzipper"):
        hfzip.fetch_here("anna", root=home)
    assert not (home / "anna").exists()


def test_the_instance_state_carries_the_slow_note(tmp_path, inst, monkeypatch):
    rel, mark = arrived(inst, zipcrypto_zip(tmp_path / "z.zip", IMAGES, "secret"))
    (inst / "output" / "_fetch").mkdir(parents=True, exist_ok=True)
    child = agent_unzip()
    monkeypatch.setattr(child, "fast_unzipper", lambda pw: None)
    state_path, _ = agent.unzip_paths("anna")
    job = {"zip": rel, "record": str(agent.sent_record_path(rel)), "datasets": "datasets", "name": "anna",
           "password": "secret", "mark": mark, "state": str(state_path)}
    assert child.run(job) == "done"
    state = agent.unzip_status("anna")
    assert state["state"] == "done" and "old ZipCrypto encryption" in state["note"]


@pytest.mark.skipif(not (HAS_UNZIP or HAS_7Z), reason="needs Linux and unzip, or Windows and 7-Zip")
def test_files_the_zip_marks_read_only_come_out_writable_and_a_failure_leaves_nothing(tmp_path, monkeypatch):
    for i, child in enumerate(unzip_copies()):
        z = zipcrypto_zip(tmp_path / f"z{i}.zip", IMAGES, "secret", attr=1)
        used = counting_python(monkeypatch, child)
        out = tmp_path / f"out{i}"
        child.unpack(str(z), str(out), "secret")
        assert used == [] and not (tmp_path / f"out{i}.raw").exists()
        (out / "1.png").write_bytes(b"edited")  # writable, like Python's route leaves it
        __import__("shutil").rmtree(out)
        tool = child.fast_unzipper("secret")
        seen = []

        def refuse(rows, raw, *rest, seen=seen):  # a failure once the read-only files are in .raw: both folders go
            seen.append(sorted(p.name for p in Path(raw).rglob("*.png")))
            if os.name == "nt":  # 7-Zip gave them the zip's read-only flag
                assert all(not (p.stat().st_mode & 0o200) for p in Path(raw).rglob("*.png"))
            raise child.Fallback()

        monkeypatch.setattr(child, "_system_place", refuse)
        with pytest.raises(child.Fallback):
            tool[0](str(z), str(tmp_path / f"bad{i}"), "secret", None, tool[1])
        assert seen == [["1.png", "2.png"]]
        assert not (tmp_path / f"bad{i}").exists() and not (tmp_path / f"bad{i}.raw").exists()


# ---------------------------------------------------------------- fix round 3: containment, fetching, kills, unzip-stop

def test_source_containing_finds_the_folder_and_what_is_inside_it_only(home):
    hfzip.add_source(LINK, "anna", "secret", root=home, check=False)
    hfzip.add_source(LINK.replace("anna.zip", "anna2.zip"), "anna2", "secret", root=home, check=False)
    find = lambda p: (hfzip.source_containing(p, root=home) or {}).get("name")  # noqa: E731
    assert find("datasets/anna") == "anna" and find("datasets/anna/") == "anna"
    assert find("datasets/anna/sub/face.png") == "anna"  # nothing of it has to exist
    assert find(str(home / "anna" / "1.txt")) == "anna"
    assert find("datasets/anna2/x.png") == "anna2" and find("datasets/annabel/x.png") is None
    assert find("datasets") is None and find("") is None and find(str(home.parent / "anna")) is None
    assert find("datasets/ANNA/x.png") == ("anna" if os.name == "nt" else None)
    src = hfzip.source_containing("datasets/anna/x", root=home)
    assert src["changed_here"] is False and "secret" not in json.dumps(src) and src["has_password"]
    assert hfzip.source_for_path("datasets/anna/x", root=home) is None  # that one stays the exact folder


def test_fetching_names_the_sources_whose_fetch_runs_now(tmp_path, home, monkeypatch):
    monkeypatch.setattr(hfzip, "OPENER", hub_with(tmp_path))
    hfzip.add_source(LINK, "anna", "secret", root=home)
    seen = []
    hfzip.fetch_here("anna", root=home, progress=lambda t, f: seen.append((hfzip.fetching(home),
                                                                             hfzip.fetching(tmp_path / "other"))))
    assert seen and all(here == {"anna"} and other == set() for here, other in seen)
    assert hfzip.fetching(home) == set() and hfzip._busy == set()


def _raise_boom(*_a):
    raise RuntimeError("boom")


def test_an_error_in_the_7zip_loop_kills_7zip_and_leaves_nothing(tmp_path, monkeypatch):
    """A progress callback that raises must not leave 7-Zip running (a stand-in that would run for ten minutes)."""
    started = []
    real_popen = __import__("subprocess").Popen

    def stand_in(args, *a, **k):
        proc = real_popen([sys.executable, "-c", "import sys, time; sys.stdin.read(); time.sleep(600)"], *a, **k)
        started.append(proc)
        return proc

    for i, child in enumerate(unzip_copies()):
        monkeypatch.setattr(child.subprocess, "Popen", stand_in)
        z = zipcrypto_zip(tmp_path / f"z{i}.zip", IMAGES, "secret")
        t0 = time.time()
        with pytest.raises(RuntimeError, match="boom"):
            child.seven_zip_unzip(str(z), str(tmp_path / f"out{i}"), "secret", progress=_raise_boom, seven="7z")
        assert time.time() - t0 < 60 and started[-1].poll() is not None
        assert not (tmp_path / f"out{i}").exists() and not (tmp_path / f"out{i}.raw").exists()
    assert len(started) == 2


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the pseudo-terminal route needs fork (Linux, macOS)")
def test_an_error_in_the_unzip_loop_kills_unzip_and_its_group_and_leaves_nothing(tmp_path):
    """The pty route: unzip waiting for something (a stand-in shell that starts a sleep) is killed with its process
    group when the progress callback raises; before the fix the finally waited for it for ever."""
    import threading

    pids = tmp_path / "pids"
    script = tmp_path / "unzip"
    script.write_text(f"#!/bin/sh\necho $$ > {pids}.sh\nsleep 600 &\necho $! > {pids}.sleep\nwait\n")
    script.chmod(0o755)
    noted = [Path(f"{pids}.{name}") for name in ("sh", "sleep")]

    def boom_once_it_runs(*_a):  # on a busy machine the first call can come before the stand-in has started its sleep
        if all(p.exists() and p.read_text().strip() for p in noted):
            raise RuntimeError("boom")

    for i, child in enumerate(unzip_copies()):
        for p in noted:
            p.unlink(missing_ok=True)
        z = zipcrypto_zip(tmp_path / f"z{i}.zip", IMAGES, "secret")
        got = []

        def go():
            try:
                child.system_unzip(str(z), str(tmp_path / f"out{i}"), "secret", progress=boom_once_it_runs,
                                   unzip=str(script))
            except BaseException as e:  # noqa: BLE001
                got.append(e)

        t = threading.Thread(target=go, daemon=True)
        t.start()
        t.join(60)
        assert not t.is_alive(), "system_unzip still waits for its child"
        assert got and isinstance(got[0], RuntimeError) and "boom" in str(got[0])
        assert not (tmp_path / f"out{i}").exists() and not (tmp_path / f"out{i}.raw").exists()
        for name in ("sh", "sleep"):
            pid = int(Path(f"{pids}.{name}").read_text())
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                raise AssertionError(f"the {name} stand-in is still running")


def _stand_in_child():
    import subprocess
    import psutil

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    return proc, psutil.Process(proc.pid).create_time()


def _unzip_state(inst, name, **data):
    state_path, _ = agent.unzip_paths(name)
    agent.write_json(inst / state_path, dict({"name": name, "done": 1, "size": 10, "updated": time.time()}, **data))
    return inst / state_path


def test_unzip_stop_kills_the_child_removes_its_stage_and_keeps_the_zip(tmp_path, inst):
    rel, mark = arrived(inst, plain_zip(tmp_path / "z.zip", IMAGES))
    proc, created = _stand_in_child()
    try:
        _unzip_state(inst, "anna", state="running", pid=proc.pid, created=created, mark=mark)
        incoming = inst / "datasets" / ".rulz_incoming"
        for d in ("anna-0123abcd", "anna-0123abcd.raw", "annabel-0123abcd", "anna-keep"):
            (incoming / d).mkdir(parents=True)
            (incoming / d / "1.png").write_bytes(b"x")
        code, answer, err = run_agent("unzip-stop", "--name", "anna")
        assert code == 0, err
        assert answer["stopped"] is True and answer["state"] == "failed" and answer["kind"] == "cancelled"
        assert proc.wait(timeout=20) is not None
        assert sorted(p.name for p in incoming.iterdir()) == ["anna-keep", "annabel-0123abcd"]
        assert (inst / rel).is_file() and agent.sent_record(rel) and not (inst / "datasets" / "anna").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
    code, answer, err = run_agent("dataset-unzip", "--zip", rel, "--name", "anna", config={"password": "", "mark": mark})
    assert code == 0, err
    for _ in range(200):  # a later Send unpacks the zip that stayed
        state = run_agent("unzip-state", "--name", "anna")[1]
        if state["state"] not in ("starting", "running"):
            break
        time.sleep(0.1)
    assert state["state"] == "done" and (inst / "datasets" / "anna" / "1.png").is_file()


def test_unzip_stop_kills_no_reused_pid_and_leaves_a_finished_unzip_alone(tmp_path, inst):
    proc, created = _stand_in_child()
    try:
        _unzip_state(inst, "anna", state="running", pid=proc.pid, created=created - 100, mark="hfzip:" + SHA)
        code, answer, err = run_agent("unzip-stop", "--name", "anna")
        assert code == 0, err
        assert answer["stopped"] is False and proc.poll() is None  # another process got that pid: not killed
        assert answer["state"] == "failed" and answer["kind"] == "cancelled"
    finally:
        proc.kill()
    (inst / "datasets" / "bob").mkdir(parents=True)
    (inst / "datasets" / "bob" / ".rulz_upload").write_text("hfzip:" + SHA)
    _unzip_state(inst, "bob", state="done", pid=12345, created=1.0, mark="hfzip:" + SHA)
    code, answer, err = run_agent("unzip-stop", "--name", "bob")
    assert code == 0 and answer["state"] == "done" and answer["stopped"] is False
    assert (inst / "datasets" / "bob" / ".rulz_upload").is_file()
    code, answer, err = run_agent("unzip-stop", "--name", "nobody")  # nothing there: nothing to do
    assert code == 0 and answer["state"] == "none" and answer["stopped"] is False
    assert run_agent("unzip-stop", "--name", "../x")[0] == 1


# ---------------------------------------------------------------- 7z archives (py7zr)

try:
    import py7zr
except ImportError:  # requirements.txt has it; the 7z tests need it
    py7zr = None
needs_py7zr = pytest.mark.skipif(py7zr is None, reason="py7zr is not installed")


def seven_zip(path, files, password=None, header_encryption=False, symlinks=()):
    """files: [(name, bytes)] -> a 7z archive (AES-256 with a password; names encrypted too with header_encryption)."""
    with py7zr.SevenZipFile(path, "w", password=password, header_encryption=header_encryption) as z:
        for name, data in files:
            z.writestr(data, name)
    if symlinks:  # py7zr stores a link it finds on disk as a link
        src = Path(str(path) + ".src")
        (src / "anna").mkdir(parents=True)
        for name, data in files:
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            (src / name).write_bytes(data)
        for name, target in symlinks:
            os.symlink(target, src / name)
        with py7zr.SevenZipFile(path, "w", password=password) as z:
            z.writeall(src / "anna", "anna")
    return Path(path)


@pytest.fixture(params=["hfzip", "agent"])
def unpack_any(request):
    return hfzip.unpack if request.param == "hfzip" else agent_unzip().unpack


@needs_py7zr
@pytest.mark.parametrize("password,header", [(None, False), ("secret", False), ("secret", True)])
def test_a_7z_archive_unpacks_like_a_zip(tmp_path, unpack_any, password, header):
    z = seven_zip(tmp_path / "anna.7z", IMAGES + [("anna/empty.txt", b"")], password, header)
    assert hfzip.is_7z(z) and not hfzip.is_7z(plain_zip(tmp_path / "p.zip", IMAGES))
    seen = []
    got = unpack_any(z, tmp_path / "out", password, progress=lambda d, t: seen.append((d, t)))
    out = tmp_path / "out"
    assert got == {"files": 4, "bytes": sum(len(d) for _, d in IMAGES)}
    assert (out / "1.png").read_bytes() == IMAGES[0][1] and (out / "sub" / "2.png").read_bytes() == IMAGES[2][1]
    assert (out / "empty.txt").read_bytes() == b"" and not (out / "anna").exists()
    assert seen and seen[-1] == (got["bytes"], got["bytes"])


@needs_py7zr
def test_a_7z_named_zip_is_still_read_as_7z(tmp_path):
    z = seven_zip(tmp_path / "dl-0123.zip.part", IMAGES, "secret")
    assert hfzip.unpack(z, tmp_path / "out", "secret")["files"] == 3


@needs_py7zr
@pytest.mark.parametrize("header", [False, True])
def test_a_wrong_or_missing_7z_password_leaves_nothing(tmp_path, unpack_any, header):
    z = seven_zip(tmp_path / "anna.7z", IMAGES, "secret", header)
    for password in ("badpw-9", None):
        with pytest.raises(ValueError) as e:
            unpack_any(z, tmp_path / "out", password)
        assert e.value.kind == "password" and "password" in str(e.value) and "badpw-9" not in str(e.value)
        assert not (tmp_path / "out").exists()


@needs_py7zr
def test_7z_entries_that_are_not_allowed_are_refused_before_anything_is_written(tmp_path, unpack_any):
    for i, files in enumerate(([("anna/bad\x01name.txt", b"x")], [("anna/a.txt", b"1"), ("anna/a.txt", b"2")])):
        z = seven_zip(tmp_path / f"bad{i}.7z", files)
        with pytest.raises(ValueError, match="nothing was unpacked"):
            unpack_any(z, tmp_path / f"out{i}")
        assert not (tmp_path / f"out{i}").exists()
    z = seven_zip(tmp_path / "w.7z", [("anna/con.txt", b"x")])
    with pytest.raises(ValueError, match="Windows"):
        hfzip.extract_7z(z, tmp_path / "w", windows=True)
    assert hfzip.extract_7z(z, tmp_path / "w", windows=False)["files"] == 1


@needs_py7zr
@pytest.mark.skipif(os.name == "nt", reason="symbolic links need rights on Windows")
def test_a_symbolic_link_in_a_7z_is_refused(tmp_path, unpack_any):
    z = seven_zip(tmp_path / "l.7z", IMAGES, symlinks=[("anna/link", "/etc/passwd")])
    with pytest.raises(ValueError, match="symbolic link"):
        unpack_any(z, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@needs_py7zr
def test_a_cancelled_7z_unpack_leaves_nothing(tmp_path, unpack_any):
    z = seven_zip(tmp_path / "anna.7z", IMAGES, "secret")
    with pytest.raises(ValueError) as e:
        unpack_any(z, tmp_path / "out", "secret", cancel=lambda: True)
    assert e.value.kind == "cancelled" and not (tmp_path / "out").exists()


@needs_py7zr
def test_a_damaged_7z_is_refused_and_leaves_nothing(tmp_path, unpack_any):
    body = bytearray(seven_zip(tmp_path / "anna.7z", [("anna/big.bin", os.urandom(200000))]).read_bytes())
    body[100] ^= 0xFF
    (tmp_path / "bad.7z").write_bytes(bytes(body))
    with pytest.raises(ValueError, match="damaged"):
        unpack_any(tmp_path / "bad.7z", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    (tmp_path / "cut.7z").write_bytes(bytes(body[:40]))
    with pytest.raises(ValueError):
        unpack_any(tmp_path / "cut.7z", tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


@needs_py7zr
def test_too_little_disk_for_a_7z_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    z = seven_zip(tmp_path / "anna.7z", IMAGES, "secret")
    monkeypatch.setattr(hfzip.shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    with pytest.raises(ValueError) as e:
        hfzip.unpack(z, tmp_path / "out", "secret")
    assert e.value.kind == "disk" and not (tmp_path / "out").exists()


def test_7z_links_are_accepted_and_other_archives_are_not():
    assert hfzip.parse_link("https://huggingface.co/datasets/me/sets/resolve/main/Anna.7Z")["path"] == "Anna.7Z"
    for link in ("hf://datasets/me/sets/a.7z.001", "hf://datasets/me/sets/a.rar", "hf://datasets/me/sets/a.tar.gz"):
        with pytest.raises(ValueError, match=r"\.7z"):
            hfzip.parse_link(link)


@needs_py7zr
def test_fetch_here_downloads_and_unpacks_a_7z(tmp_path, home, monkeypatch):
    z = seven_zip(tmp_path / "anna.7z", IMAGES, "secret", header_encryption=True)
    hub = FakeHub({"anna.7z": z.read_bytes()})
    monkeypatch.setattr(hfzip, "OPENER", hub)
    hfzip.add_source("https://huggingface.co/datasets/me/sets/resolve/main/anna.7z", "anna", "secret", root=home)
    folder = hfzip.fetch_here("anna", root=home)
    assert (folder / "1.png").read_bytes() == IMAGES[0][1]
    assert (folder / ".rulz_upload").read_text() == "hfzip:" + hashlib.sha256(hub.files["anna.7z"]).hexdigest()
    assert not list((home / ".rulz_incoming").iterdir())
    hfzip.set_password("anna", "nope", root=home)
    (folder / "1.png").unlink()  # changed here: a fetch would replace it
    with pytest.raises(ValueError, match="password"):
        hfzip.fetch_here("anna", root=home, overwrite_changes=True)
    assert (folder / "1.txt").is_file() and not [p for p in (home / ".rulz_incoming").iterdir() if p.is_dir()]


class _NoPy7zr:
    def find_spec(self, name, path=None, target=None):
        if name == "py7zr" or name.startswith("py7zr."):
            raise ModuleNotFoundError("No module named 'py7zr'")
        return None


@needs_py7zr
def test_a_7z_without_py7zr_is_installed_once_or_fails_clearly(tmp_path, home, monkeypatch):
    z = seven_zip(tmp_path / "anna.7z", IMAGES, "secret")
    monkeypatch.setattr(hfzip, "OPENER", FakeHub({"anna.7z": z.read_bytes()}))
    hfzip.add_source("hf://datasets/me/sets/anna.7z", "anna", "secret", root=home)
    blocker = _NoPy7zr()
    monkeypatch.setattr(sys, "meta_path", [blocker] + sys.meta_path)
    for loaded in [m for m in sys.modules if m == "py7zr" or m.startswith("py7zr.")]:
        monkeypatch.delitem(sys.modules, loaded)
    assert hfzip.needs_py7zr(z) and not hfzip.needs_py7zr(plain_zip(tmp_path / "p.zip", IMAGES))
    runs = []
    monkeypatch.setattr(hfzip.subprocess, "run", lambda args, **k: runs.append(args))  # never a real pip here
    with pytest.raises(ValueError, match="pip install py7zr") as e:
        hfzip.fetch_here("anna", root=home)
    assert "install.bat" in str(e.value) and runs == [[sys.executable, "-m", "pip", "install", "-q", "py7zr"]]
    assert not (home / "anna").exists()

    def installs(args, **k):
        runs.append(args)
        sys.meta_path.remove(blocker)
    monkeypatch.setattr(hfzip.subprocess, "run", installs)
    seen = []
    assert (hfzip.fetch_here("anna", root=home, progress=lambda t, f: seen.append(t)) / "1.png").is_file()
    assert len(runs) == 2 and any("installing py7zr" in t for t in seen)


@needs_py7zr
def test_the_instance_unpacks_a_7z_detached(tmp_path, inst):
    rel, mark = arrived(inst, seven_zip(tmp_path / "z.7z", IMAGES, "secret"), name="anna.7z")
    code, _, err = run_agent("dataset-unzip", "--zip", rel, "--name", "anna",
                             config={"password": "secret", "mark": mark})
    assert code == 0, err
    for _ in range(200):
        state = run_agent("unzip-state", "--name", "anna")[1]
        if state["state"] not in ("starting", "running"):
            break
        time.sleep(0.1)
    assert state["state"] == "done", state
    assert (inst / "datasets" / "anna" / "sub" / "2.png").read_bytes() == IMAGES[2][1]
    assert (inst / "datasets" / "anna" / ".rulz_upload").read_text() == mark and not (inst / rel).exists()


@needs_py7zr
def test_the_instance_child_fails_cleanly_on_a_wrong_7z_password(tmp_path, inst):
    rel, mark = arrived(inst, seven_zip(tmp_path / "z.7z", IMAGES, "secret"), name="anna.7z")
    (inst / "output" / "_fetch").mkdir(parents=True, exist_ok=True)
    job = {"zip": rel, "record": str(agent.sent_record_path(rel)), "datasets": "datasets", "name": "anna",
           "password": "nope", "mark": mark, "state": str(inst / "output" / "_fetch" / "u.json")}
    assert agent_unzip().run(job) == "failed"
    state = json.loads((inst / "output" / "_fetch" / "u.json").read_text())
    assert state["kind"] == "password" and "nope" not in json.dumps(state)
    assert not (inst / "datasets" / "anna").exists() and (inst / rel).exists()
