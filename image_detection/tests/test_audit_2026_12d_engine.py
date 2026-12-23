"""Audit 2026-12 (fourth round), the engine: what 1.17.9 fixed. (The plain "no route" download error and the cache
that cannot be moved worked before too: they must stay that way.)"""

from __future__ import annotations

import errno
import http.client
import runpy
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import image_detection
from image_detection.cache import ResultCache, TagResult
from image_detection.config import Settings
from image_detection.llm import match_probabilities
from image_detection.server import create_app

DOWNLOAD = Path(image_detection.__file__).parent / "scripts" / "download_model.py"
YES = TagResult(True, 0.9, "x" * 200)


def _damaged(path: Path) -> None:
    """A cache with rows whose pages, all after the first few, are overwritten with rubbish."""
    c = ResultCache(path)
    for i in range(3000):
        c._db.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?)", (f"img{i:06}", "r", "m", 1, 0.9, "x" * 200, i))
    c._db.commit()
    c._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()
    data = bytearray(path.read_bytes())
    data[4096 * 8:] = b"\xaa" * (len(data) - 4096 * 8)
    path.write_bytes(data)


@pytest.mark.parametrize("max_rows", [0, 100])
def test_a_cache_damaged_inside_is_replaced_and_works_again(tmp_path, max_rows):
    path = tmp_path / "cache.sqlite3"
    _damaged(path)
    c = ResultCache(path, max_rows)
    for i in range(0, 3000, 100):
        c.get_many(f"img{i:06}", ["r"], "m")
    c.put_many("new", "m", {"r": YES})
    assert c.get_many("new", ["r"], "m") == {"r": YES}
    c.close()
    assert len(list(tmp_path.glob("*.corrupt-*"))) == 1  # kept, not deleted
    c = ResultCache(path)
    assert c.get_many("new", ["r"], "m") == {"r": YES}  # also after a restart
    c.close()


def test_a_cache_another_process_already_replaced_is_left_alone(tmp_path):
    path = tmp_path / "cache.sqlite3"
    c = ResultCache(path)
    c.put_many("a", "m", {"r": YES})
    c._repair(sqlite3.DatabaseError("database disk image is malformed"))
    assert c.get_many("a", ["r"], "m") == {"r": YES} and not list(tmp_path.glob("*.corrupt-*"))
    c.close()


def test_a_damaged_cache_that_cannot_be_moved_never_raises(tmp_path, monkeypatch):
    path = tmp_path / "cache.sqlite3"
    _damaged(path)

    def held(*a):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(ResultCache, "_set_aside", staticmethod(held))
    c = ResultCache(path)
    for i in range(0, 3000, 100):
        c.get_many(f"img{i:06}", ["r"], "m")
    c.close()


def _tok(text, **probs):
    import math

    return {"token": text, "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]}


def test_a_tag_called_match_gets_its_own_probability():
    tokens = [_tok('{"results":{"cat":{"match":'), _tok("true", true=0.8, false=0.2),
              _tok('},"match":{"match":'), _tok("false", false=0.7, true=0.3), _tok("}}}")]
    got = match_probabilities(tokens, ["cat", "match"])
    assert got == {"cat": pytest.approx(0.8), "match": pytest.approx(0.3)}


@pytest.mark.parametrize("path, body", [("/expand_tag", '{"text": NaN}'), ("/expand_tag", '{"text": "\\ud83d"}'),
                                        ("/classify", '{"images": [], "tags": [], "threshold": 1e400}')])
def test_the_service_refuses_what_it_cannot_repeat(tmp_path, path, body):
    with TestClient(create_app(Settings(cache_path=tmp_path / "c.sqlite3")), base_url="http://127.0.0.1") as c:
        r = c.post(path, content=body, headers={"Content-Type": "application/json"})
        assert r.status_code == 422 and r.json()["detail"][0]["msg"]
        r = c.post(path, content=body, headers={"Content-Type": "application/json", "Origin": "http://["})
        assert r.status_code == 403


@pytest.mark.parametrize("error, said", [
    (OSError(errno.ENOSPC, "No space left on device"), "the drive is full"),
    (http.client.IncompleteRead(b""), "run it again; it resumes"),
    (OSError("no route"), "Check your internet connection"),
])
def test_a_download_that_fails_says_what_to_do(monkeypatch, error, said):
    def fail(self, *a, **k):
        raise error

    monkeypatch.setattr(Path, "mkdir", fail)  # the first thing main() does
    monkeypatch.setattr(sys, "argv", [str(DOWNLOAD)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(DOWNLOAD), run_name="__main__")
    assert said in str(e.value)
