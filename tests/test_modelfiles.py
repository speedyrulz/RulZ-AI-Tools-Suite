"""posematch.modelfiles: setup of the model files, with no network beyond 127.0.0.1 and fake files."""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from posematch import modelfiles as mf
from posematch.engine import nlf, rtmw3d

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


NLF_BYTES = b"nlf-fake-" * 400
POSE_BYTES = b"pose-fake-" * 300
DET_BYTES = b"det-fake-" * 500
MEMBER = "20230928/yolox_onnx/fake/end2end.onnx"
EVIL_BYTES = b"evil"


def _make_zip(member_bytes: bytes = DET_BYTES) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(MEMBER, member_bytes)
        zf.writestr("../evil.onnx", EVIL_BYTES)
        zf.writestr("other/readme.txt", b"hello")
    return buf.getvalue()


ZIP_BYTES = _make_zip()


class _Handler(BaseHTTPRequestHandler):
    routes: dict = {}
    hits: list = []

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):
        type(self).hits.append(self.path)
        body = type(self).routes.get(self.path)
        if self.path == "/drop":
            self.send_response(200)
            self.send_header("Content-Length", str(len(NLF_BYTES)))
            self.end_headers()
            self.wfile.write(NLF_BYTES[:100])
            self.wfile.flush()
            self.close_connection = True
            return
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", type(self).base + "/nlf")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def server():
    handler = type("H", (_Handler,), {"routes": {}, "hits": []})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.05), daemon=True)
    t.start()
    handler.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    handler.routes.update({"/nlf": NLF_BYTES, "/pose": POSE_BYTES, "/det.zip": ZIP_BYTES})
    yield handler
    httpd.shutdown()
    httpd.server_close()


def _fake_manifest(base: str):
    return (
        mf.Item("nlf-l", "nlf/nlf.bin", len(NLF_BYTES), _sha(NLF_BYTES),
                base + "/nlf", len(NLF_BYTES), _sha(NLF_BYTES)),
        mf.Item("rtmw3d-x", "rtmw3d-x/pose.onnx", len(POSE_BYTES), _sha(POSE_BYTES),
                base + "/pose", len(POSE_BYTES), _sha(POSE_BYTES)),
        mf.Item("rtmw3d-x", "yolox/extracted/" + MEMBER, len(DET_BYTES), _sha(DET_BYTES),
                base + "/det.zip", len(ZIP_BYTES), _sha(ZIP_BYTES),
                zip_rel="yolox/det.zip", zip_member=MEMBER),
    )


@pytest.fixture()
def fake(server, monkeypatch):
    monkeypatch.setattr(mf, "manifest", lambda: _fake_manifest(server.base))
    monkeypatch.setattr(mf, "_RETRY_DELAY", 0.0)
    return server


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def _populate(root: Path, nlf_=True, pose=True, det=True):
    for ok, rel, data in (
        (nlf_, "nlf/nlf.bin", NLF_BYTES),
        (pose, "rtmw3d-x/pose.onnx", POSE_BYTES),
        (det, "yolox/extracted/" + MEMBER, DET_BYTES),
    ):
        if ok:
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)


def _all_files(root: Path):
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file())


def test_full_download_into_empty_folder(fake, tmp_path, capsys):
    m = tmp_path / "models"
    assert mf.main(["--models-dir", str(m), "--yes"]) == 0
    assert (m / "nlf/nlf.bin").read_bytes() == NLF_BYTES
    assert (m / "rtmw3d-x/pose.onnx").read_bytes() == POSE_BYTES
    assert (m / ("yolox/extracted/" + MEMBER)).read_bytes() == DET_BYTES
    # No leftovers: no .part, no zip kept, nothing written from the ../ member.
    assert _all_files(m) == sorted(["nlf/nlf.bin", "rtmw3d-x/pose.onnx", "yolox/extracted/" + MEMBER])
    assert not (tmp_path / "evil.onnx").exists()
    assert not (m.parent / "evil.onnx").exists()
    assert "models folder is ready" in capsys.readouterr().out


def test_correct_files_are_not_touched_or_fetched(fake, tmp_path):
    m = tmp_path / "m"
    _populate(m)
    before = _snapshot(m)
    time.sleep(0.02)
    assert mf.main(["--models-dir", str(m), "--yes"]) == 0
    assert _snapshot(m) == before
    assert fake.hits == []


def test_only_missing_files_are_fetched(fake, tmp_path):
    m = tmp_path / "m"
    _populate(m, pose=False)
    assert mf.main(["--models-dir", str(m), "--yes"]) == 0
    assert fake.hits == ["/pose"]


def test_wrong_size_rejected_part_removed_existing_kept(fake, tmp_path, capsys):
    fake.routes["/pose"] = POSE_BYTES + b"x"
    m = tmp_path / "m"
    _populate(m, nlf_=False, det=False)
    old = (m / "rtmw3d-x/pose.onnx")
    old.write_bytes(b"old wrong content")  # wrong existing file
    assert mf.main(["--models-dir", str(m), "--engine", "rtmw3d-x", "--yes"]) == 1
    assert old.read_bytes() == b"old wrong content"
    assert not list(m.rglob("*.part"))
    assert "NOT ready" in capsys.readouterr().out


def test_wrong_hash_rejected(fake, tmp_path):
    bad = bytearray(POSE_BYTES)
    bad[0] ^= 1
    fake.routes["/pose"] = bytes(bad)
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "rtmw3d-x", "--yes"]) == 1
    assert not (m / "rtmw3d-x/pose.onnx").exists()
    assert not list(m.rglob("*.part"))


def test_wrong_existing_file_replaced_only_by_good_download(fake, tmp_path):
    m = tmp_path / "m"
    _populate(m)
    (m / "nlf/nlf.bin").write_bytes(b"short")
    assert mf.main(["--models-dir", str(m), "--yes"]) == 0
    assert (m / "nlf/nlf.bin").read_bytes() == NLF_BYTES
    assert fake.hits == ["/nlf"]


def test_stale_part_is_restarted(fake, tmp_path):
    m = tmp_path / "m"
    (m / "nlf").mkdir(parents=True)
    (m / "nlf/nlf.bin.part").write_bytes(b"junk from an interrupted run" * 1000)
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 0
    assert (m / "nlf/nlf.bin").read_bytes() == NLF_BYTES
    assert not (m / "nlf/nlf.bin.part").exists()


def test_answer_no_changes_nothing(fake, tmp_path, monkeypatch, capsys):
    m = tmp_path / "m"
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert mf.main(["--models-dir", str(m)]) == 1
    assert not m.exists() or _all_files(m) == []
    assert fake.hits == []
    out = capsys.readouterr().out
    assert "noncommercial" in out and "Apache 2.0" in out and "not confirmed" in out


def test_end_of_input_is_no(fake, tmp_path, monkeypatch):
    def eof(prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m)]) == 1
    assert fake.hits == []
    assert not m.exists() or _all_files(m) == []


def test_answer_yes_downloads(fake, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "Yes")
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m)]) == 0
    assert len(asked) == 1 and asked[0].startswith("Download 3 files")
    assert len(_all_files(m)) == 3


def test_check_exit_codes_and_writes_nothing(fake, tmp_path, capsys):
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--check"]) == 1
    assert not m.exists()
    assert "missing" in capsys.readouterr().out
    _populate(m)
    (m / "nlf/nlf.bin").write_bytes(b"x" * len(NLF_BYTES))  # right size, wrong hash
    before = _snapshot(m)
    assert mf.main(["--models-dir", str(m), "--check"]) == 1
    out = capsys.readouterr().out
    assert "wrong" in out and "SHA-256" in out
    assert _snapshot(m) == before
    (m / "nlf/nlf.bin").write_bytes(NLF_BYTES)
    before = _snapshot(m)
    assert mf.main(["--models-dir", str(m), "--check"]) == 0
    assert _snapshot(m) == before
    assert fake.hits == []


def test_from_with_unpacked_detector(fake, tmp_path):
    src = tmp_path / "src"
    _populate(src)
    before = _snapshot(src)
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--from", str(src)]) == 0
    assert _all_files(m) == _all_files(src)
    assert _snapshot(src) == before
    assert fake.hits == []


def test_from_with_only_the_zip(fake, tmp_path):
    src = tmp_path / "src"
    _populate(src, det=False)
    (src / "yolox").mkdir(parents=True)
    (src / "yolox/det.zip").write_bytes(ZIP_BYTES)
    before = _snapshot(src)
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--from", str(src)]) == 0
    assert (m / ("yolox/extracted/" + MEMBER)).read_bytes() == DET_BYTES
    assert not (m / "yolox/det.zip").exists()
    assert _snapshot(src) == before
    assert not list(tmp_path.rglob("evil.onnx"))
    assert fake.hits == []


def test_from_missing_or_wrong_file_is_reported_not_downloaded(fake, tmp_path, capsys):
    src = tmp_path / "src"
    _populate(src, pose=False)
    (src / "nlf/nlf.bin").write_bytes(b"wrong")
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--from", str(src)]) == 1
    assert fake.hits == []
    assert not (m / "nlf/nlf.bin").exists() and not (m / "rtmw3d-x/pose.onnx").exists()
    assert (m / ("yolox/extracted/" + MEMBER)).read_bytes() == DET_BYTES
    assert not list(m.rglob("*.part"))
    assert "FAILED" in capsys.readouterr().out


def test_engine_filter(fake, tmp_path):
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 0
    assert _all_files(m) == ["nlf/nlf.bin"]
    m2 = tmp_path / "m2"
    assert mf.main(["--models-dir", str(m2), "--engine", "rtmw3d-x", "--yes"]) == 0
    assert _all_files(m2) == sorted(["rtmw3d-x/pose.onnx", "yolox/extracted/" + MEMBER])
    assert mf.main(["--models-dir", str(m2), "--engine", "nlf-l", "--check"]) == 1


def test_http_404(fake, tmp_path, capsys):
    del fake.routes["/pose"]
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "rtmw3d-x", "--yes"]) == 1
    out = capsys.readouterr().out
    assert "HTTP 404" in out and "FAILED" in out
    assert not (m / "rtmw3d-x/pose.onnx").exists()
    assert not list(m.rglob("*.part"))


def test_dropped_connection(fake, tmp_path, monkeypatch, capsys):
    fake.routes["/nlf"] = None
    monkeypatch.setattr(
        mf, "manifest",
        lambda: tuple(
            (mf.Item(i.engine, i.rel, i.size, i.sha256, fake.base + "/drop", i.download_size,
                     i.download_sha256) if i.rel == "nlf/nlf.bin" else i)
            for i in _fake_manifest(fake.base)
        ),
    )
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 1
    out = capsys.readouterr().out
    assert "incomplete" in out or "connection" in out
    assert fake.hits.count("/drop") == mf._RETRIES
    assert not (m / "nlf/nlf.bin").exists()
    assert not list(m.rglob("*.part"))


def test_no_network(tmp_path, monkeypatch, capsys):
    # A port with nothing listening.
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    monkeypatch.setattr(mf, "manifest", lambda: _fake_manifest(f"http://127.0.0.1:{port}"))
    monkeypatch.setattr(mf, "_RETRY_DELAY", 0.0)
    monkeypatch.setattr(mf, "_RETRIES", 2)
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 1
    assert "connection" in capsys.readouterr().out
    assert not list(m.rglob("*.part"))


def test_detector_extracted_by_exact_member_name_only(fake, tmp_path):
    # A zip whose only matching-looking member has a different name must not be accepted.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("evil/" + MEMBER, DET_BYTES)
        zf.writestr("../" + MEMBER, DET_BYTES)
    z = buf.getvalue()
    fake.routes["/det.zip"] = z
    items = tuple(
        (mf.Item(i.engine, i.rel, i.size, i.sha256, i.url, len(z), _sha(z), i.zip_rel, i.zip_member)
         if i.is_zip_member else i)
        for i in _fake_manifest(fake.base)
    )
    import pytest as _p
    mp = _p.MonkeyPatch()
    mp.setattr(mf, "manifest", lambda: items)
    try:
        m = tmp_path / "m"
        assert mf.main(["--models-dir", str(m), "--engine", "rtmw3d-x", "--yes"]) == 1
    finally:
        mp.undo()
    assert not (m / ("yolox/extracted/" + MEMBER)).exists()
    assert not list(tmp_path.rglob("end2end.onnx"))
    assert not list(m.rglob("*.part"))


def test_traversal_member_is_never_written(fake, tmp_path):
    m = tmp_path / "deep" / "m"
    assert mf.main(["--models-dir", str(m), "--yes"]) == 0
    assert not list(tmp_path.rglob("evil.onnx"))


def test_file_in_use_gives_clear_message(fake, tmp_path, monkeypatch, capsys):
    real = os.replace

    def locked(a, b):
        raise PermissionError(13, "The process cannot access the file")
    monkeypatch.setattr(mf.os, "replace", locked)
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 1
    assert "open in another program" in capsys.readouterr().out
    assert not list(m.rglob("*.part"))
    monkeypatch.setattr(mf.os, "replace", real)


def test_ctrl_c_removes_part_and_exits_1(fake, tmp_path, monkeypatch):
    m = tmp_path / "m"
    real = mf._stream_to_part

    def boom(src, part, *a, **k):
        part.write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(mf, "_stream_to_part", boom)
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 1
    assert not list(m.rglob("*.part"))
    monkeypatch.setattr(mf, "_stream_to_part", real)


def test_bad_arguments_exit_2():
    with pytest.raises(SystemExit) as e:
        mf.main(["--engine", "bogus"])
    assert e.value.code == 2


def test_real_manifest_matches_adapter_constants():
    items = {i.rel: i for i in mf.manifest()}
    n = items[nlf.MODEL_REL]
    assert (n.size, n.sha256, n.download_size, n.url) == (
        nlf.MODEL_SIZE, nlf.MODEL_SHA256, nlf.MODEL_SIZE, mf.NLF_URL)
    p = items[rtmw3d.POSE_MODEL_REL]
    assert (p.size, p.sha256, p.download_size, p.url) == (
        rtmw3d.POSE_MODEL_SIZE, rtmw3d.POSE_MODEL_SHA256, rtmw3d.POSE_MODEL_SIZE, mf.POSE_URL)
    d = items[rtmw3d.DET_MODEL_REL]
    assert (d.size, d.sha256) == (rtmw3d.DET_MODEL_SIZE, rtmw3d.DET_MODEL_SHA256)
    assert d.download_size == 94_223_081
    assert d.download_sha256 == "a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde"
    assert d.zip_member == "20230928/yolox_onnx/yolox_m_8xb8-300e_humanart-c2c7a14a/end2end.onnx"
    assert d.zip_rel == "yolox-m-humanart/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
    assert len(items) == 3
    assert all(i.url.startswith("https://") for i in items.values())


def _zip_part_items(fake):
    return [i for i in _fake_manifest(fake.base) if i.is_zip_member]


def test_correct_existing_zip_is_reused_and_kept(fake, tmp_path, monkeypatch):
    m = tmp_path / "m"
    _populate(m, det=False)
    (m / "yolox").mkdir(parents=True)
    (m / "yolox/det.zip").write_bytes(ZIP_BYTES)
    before = (m / "yolox/det.zip").stat().st_mtime_ns

    def no_input(prompt=""):
        raise AssertionError("must not ask when nothing needs downloading")
    monkeypatch.setattr("builtins.input", no_input)
    assert mf.main(["--models-dir", str(m)]) == 0
    assert fake.hits == []
    assert (m / ("yolox/extracted/" + MEMBER)).read_bytes() == DET_BYTES
    assert (m / "yolox/det.zip").read_bytes() == ZIP_BYTES
    assert (m / "yolox/det.zip").stat().st_mtime_ns == before
    assert not list(m.rglob("*.part"))


def test_existing_zip_not_counted_in_prompt(fake, tmp_path, monkeypatch):
    m = tmp_path / "m"
    _populate(m, nlf_=False, det=False)
    (m / "yolox").mkdir(parents=True)
    (m / "yolox/det.zip").write_bytes(ZIP_BYTES)
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "y")
    assert mf.main(["--models-dir", str(m)]) == 0
    assert asked[0].startswith("Download 1 files")
    assert fake.hits == ["/nlf"]
    assert (m / "yolox/det.zip").read_bytes() == ZIP_BYTES


def test_no_after_local_unpack_does_not_claim_nothing_changed(fake, tmp_path, monkeypatch, capsys):
    m = tmp_path / "m"
    _populate(m, nlf_=False, det=False)
    (m / "yolox").mkdir(parents=True)
    (m / "yolox/det.zip").write_bytes(ZIP_BYTES)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert mf.main(["--models-dir", str(m)]) == 1
    out = capsys.readouterr().out
    assert fake.hits == []
    assert (m / ("yolox/extracted/" + MEMBER)).read_bytes() == DET_BYTES  # unpacked locally
    assert "Nothing was downloaded" in out
    assert "Nothing was changed" not in out


def test_wrong_existing_zip_untouched_and_download_goes_to_part(fake, tmp_path, monkeypatch):
    m = tmp_path / "m"
    _populate(m, det=False)
    (m / "yolox").mkdir(parents=True)
    (m / "yolox/det.zip").write_bytes(b"not the right zip")
    seen = []
    real = mf.download_to_part

    def spy(url, part, *a, **k):
        seen.append(part.name)
        return real(url, part, *a, **k)
    monkeypatch.setattr(mf, "download_to_part", spy)
    assert mf.main(["--models-dir", str(m), "--yes"]) == 0
    assert seen == ["det.zip.part"]
    assert (m / "yolox/det.zip").read_bytes() == b"not the right zip"
    assert (m / ("yolox/extracted/" + MEMBER)).read_bytes() == DET_BYTES
    assert not list(m.rglob("*.part"))


def test_from_never_deletes_source_zip(fake, tmp_path):
    src = tmp_path / "src"
    _populate(src, det=False)
    (src / "yolox").mkdir(parents=True)
    (src / "yolox/det.zip").write_bytes(ZIP_BYTES)
    before = _snapshot(src)
    assert mf.main(["--models-dir", str(tmp_path / "m"), "--from", str(src)]) == 0
    assert _snapshot(src) == before


def test_redirect_to_http_is_refused(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        mf, "manifest",
        lambda: tuple(
            (mf.Item(i.engine, i.rel, i.size, i.sha256, fake.base + "/redir", i.download_size,
                     i.download_sha256) if i.rel == "nlf/nlf.bin" else i)
            for i in _fake_manifest(fake.base)
        ),
    )
    m = tmp_path / "m"
    assert mf.main(["--models-dir", str(m), "--engine", "nlf-l", "--yes"]) == 1
    assert "non-https" in capsys.readouterr().out
    assert fake.hits == ["/redir"]
    assert not (m / "nlf/nlf.bin").exists()
    assert not list(m.rglob("*.part"))
