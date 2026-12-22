"""Audit of the data area: a zip download whose server ends early, with and without an error."""
import hashlib

import pytest

from rulztrainer import hfzip

DATA = bytes(range(100))


class Response:
    status = 206
    headers: dict = {}

    def __init__(self, body, error=None):
        self.body, self.error = body, error

    def read(self, n):
        if self.body:
            out, self.body = self.body, b""
            return out
        if self.error:
            raise self.error
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def _fetch(tmp_path, monkeypatch, answer):
    asked, waits = [], []

    def opener(request, timeout=0):
        asked.append(request)
        assert len(asked) < 200, "it asks for ever"
        have = int((request.get_header("Range") or "bytes=0-")[6:-1])
        return answer(have)

    monkeypatch.setattr(hfzip, "OPENER", opener)
    monkeypatch.setattr(hfzip, "_cdn_ok", lambda a: True)
    monkeypatch.setattr(hfzip.time, "sleep", waits.append)
    part = tmp_path / "z.part"
    hfzip._download(lambda: "https://cdn/z", part, len(DATA), hashlib.sha256(DATA).hexdigest(), "z", None, None)
    assert part.read_bytes() == DATA
    return asked, waits


def test_a_server_that_sends_nothing_ends_the_download(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="ending early"):
        _fetch(tmp_path, monkeypatch, lambda have: Response(b""))


@pytest.mark.parametrize("error", [None, ConnectionResetError("reset")])
def test_a_download_that_goes_on_after_every_drop_arrives(tmp_path, monkeypatch, error):
    asked, waits = _fetch(tmp_path, monkeypatch, lambda have: Response(DATA[have:have + 10], error))
    assert len(asked) == 10


def test_a_server_that_starts_over_at_every_drop_ends_the_download(tmp_path, monkeypatch):
    def whole(have):  # (no Range: the whole file again, dropped at the same byte)
        response = Response(DATA[:10], ConnectionResetError("reset"))
        response.status = 200
        return response

    with pytest.raises(ValueError, match="kept failing"):
        _fetch(tmp_path, monkeypatch, whole)
