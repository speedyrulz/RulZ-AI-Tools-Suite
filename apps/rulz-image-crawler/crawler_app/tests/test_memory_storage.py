"""The web server's memory: matches.json and zips are made in pieces, without changing a byte."""

from __future__ import annotations

import io
import json
import threading
import time
import weakref
import zipfile

import pytest

from crawler_app import storage as storage_mod
from crawler_app.server import HistoryIndex, _sse
from crawler_app.storage import RunStorage, _ZipStream, joined, json_bytes, manifest_pieces

ENTRY = {"file": "a.jpg", "confidence": 0.9, "evidence": "line\nbreak \"q\" \U0001f600 é", "sha256": "0" * 64,
         "tags": {"red": {"passed": True, "confidence": 0.9, "list": [1, {"deep": []}], "empty": {}}}}
META = {"format": 2, "status": "done", "tags": [{"id": "red", "rubric": "a\nb \U0001f600", "threshold": 0.7}]}

DOCS = {
    "empty": {**META, "matches": []},
    "one": {**META, "matches": [ENTRY]},
    "many": {**META, "matches": [ENTRY, {"file": "b.jpg"}, 7, None, []] * 40},
    "lone surrogate": {"folder": "half \ud83d", "matches": [{"file": "x\udc00.jpg"}]},
    "only matches": {"matches": [ENTRY]},
    "matches not last": {"matches": [ENTRY], "status": "done"},
    "no matches": dict(META),
    "not a list": {**META, "matches": {"a": 1}},
}


@pytest.mark.parametrize("doc", DOCS.values(), ids=DOCS.keys())
def test_the_manifest_pieces_are_the_same_bytes(doc):
    assert b"".join(manifest_pieces(doc)) == json_bytes(doc, indent=2)


def _run(folder, entries) -> RunStorage:
    folder.mkdir()
    st = RunStorage(folder, dict(META))
    st.entries = entries
    return st


def test_matches_json_on_disk_is_unchanged(tmp_path):
    st = _run(tmp_path / "run", [ENTRY] * 500)  # more than one written piece
    st.write_manifest()
    assert (st.folder / "matches.json").read_bytes() == json_bytes({**META, "matches": [ENTRY] * 500}, indent=2)
    assert [p.name for p in st.folder.iterdir()] == ["matches.json"]


@pytest.mark.parametrize("count", [0, 1, 700])
def test_the_zip_is_the_one_writestr_would_make(tmp_path, monkeypatch, count):
    entries = [dict(ENTRY, file=f"{i}.jpg", tags=None) for i in range(count)]
    st = _run(tmp_path / "run", entries)
    for e in entries:
        (st.folder / e["file"]).write_bytes(b"picture" + e["file"].encode())
    real = time.localtime
    monkeypatch.setattr(time, "localtime", lambda *_: real(1_700_000_000))
    want = io.BytesIO()
    with zipfile.ZipFile(want, "w", compression=zipfile.ZIP_STORED) as zf:
        for e in entries:
            zf.write(st.folder / e["file"], e["file"])
        zf.writestr("matches.json", json_bytes({**META, "matches": entries}, indent=2))
    sent = list(joined(st.iter_zip(0.0)))
    assert all(type(c) is bytes for c in sent)
    assert b"".join(sent) == want.getvalue()


class _Chunk(bytearray):
    """A bytearray that can be watched (bytearray itself takes no weak references)."""


def test_joined_cuts_big_chunks_and_lets_each_go_before_the_next():
    sizes = [2500, 3, 4000, 1000, 1, 2, 3300, 5]
    want = b"".join(bytes([i]) * n for i, n in enumerate(sizes))
    pulled = []

    def chunks():
        last = None
        for i, n in enumerate(sizes):
            assert last is None or last() is None, "a big chunk is still held"
            chunk = _Chunk(bytes([i]) * n)
            last = weakref.ref(chunk) if n >= 1000 else None
            pulled.append(i)
            yield chunk
            del chunk

    out = joined(chunks(), 1000)
    first = next(out)
    assert pulled == [0] and type(first) is bytes and len(first) == 1000  # sent at once
    sent = [first, *out]
    assert b"".join(sent) == want
    assert all(type(c) is bytes and len(c) <= 1999 for c in sent)  # no whole big chunk anywhere


def test_a_small_first_chunk_is_sent_at_once():
    pulled = []

    def chunks():
        for c in (b"abc", b"def"):
            pulled.append(c)
            yield c

    out = joined(chunks(), 1000)
    assert next(out) == b"abc" and pulled == [b"abc"]
    assert list(out) == [b"def"]


def test_take_hands_the_buffer_over_or_copies_the_finished_part():
    out = _ZipStream()
    out.write(memoryview(b"hello "))
    out.write(b"world")
    held = out._buf
    got = out.take()
    assert got is held and got == b"hello world"  # everything: not copied
    out.write(b"abcdef")
    out.seek(out.tell() - 2)  # part of what is held
    part = out.take()
    assert type(part) is bytes and part == b"abcd"
    out.seek(0, io.SEEK_END)
    assert out.take() == b"ef" and got == b"hello world"


def _past(out, name, count) -> None:
    folder = out / name
    folder.mkdir(parents=True)
    (folder / "a.jpg").write_bytes(b"x")
    (folder / "matches.json").write_text(json.dumps({"matches": [{"file": "a.jpg"}] * count}), encoding="utf-8")


def test_history_keeps_fewer_runs_when_they_are_big(tmp_path):
    for name, count in (("a", 12_000), ("b", 12_000), ("c", 12_000), ("huge", 40_000), ("d", 5)):
        _past(tmp_path, name, count)
    history = HistoryIndex(tmp_path)
    for name, cached in (("a", ["a"]), ("b", ["a", "b"]), ("c", ["b", "c"]), ("huge", ["huge"]), ("d", ["d"])):
        history.storage(name)
        assert list(history._runs) == cached
    small = HistoryIndex(tmp_path, keep_runs=1)
    small.storage("d")
    small.storage("a")
    assert list(small._runs) == ["a"]


def test_requests_missing_one_run_at_once_load_it_once(tmp_path, monkeypatch):
    _past(tmp_path, "a", 1)
    _past(tmp_path, "b", 1)
    history = HistoryIndex(tmp_path)
    real = RunStorage.load
    loads, release = [], threading.Event()

    def slow(folder):
        loads.append(folder.name)
        if folder.name == "a":
            assert release.wait(5)
        return real(folder)

    monkeypatch.setattr(RunStorage, "load", slow)
    got = []
    threads = [threading.Thread(target=lambda: got.append(history.storage("a"))) for _ in range(5)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    assert history.storage("b").has_file("a.jpg")  # another run does not wait for this one
    release.set()
    for t in threads:
        t.join(5)
    assert sorted(loads) == ["a", "b"] and len(got) == 5 and all(s is got[0] for s in got)


def test_every_request_gets_the_error_of_an_unreadable_run(tmp_path):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "matches.json").write_text("[", encoding="utf-8")
    history = HistoryIndex(tmp_path)
    for _ in range(2):
        with pytest.raises(ValueError):
            history.storage("bad")
    with pytest.raises(FileNotFoundError):
        history.storage("gone")


def test_events_are_the_same_bytes_on_the_wire():
    ev = {"type": "match", "match": {"file": "x\ud83d.jpg", "evidence": "é\n\U0001f600"}}
    old = f"event: {ev['type']}\ndata: {json_bytes(ev).decode('utf-8')}\n\n".encode("utf-8")
    assert _sse(ev) == old
