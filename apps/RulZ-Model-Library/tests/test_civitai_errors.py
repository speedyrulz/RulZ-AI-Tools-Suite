"""B7: Civitai lookup errors: cut-off answers, "slow down" answers, unexpected exceptions, a visible stop."""
import http.client
import io
import json
import threading
import time
import urllib.error

import pytest

from rulz_model_library import civitai, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


OK_BODY = json.dumps({'id': 2, 'modelId': 1, 'name': 'v2', 'baseModel': 'X', 'model': {'name': 'M', 'type': 'LORA'}}).encode()


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)


@pytest.fixture
def lib(tmp_path, make_st):
    root_dir = tmp_path / 'models'
    for i in range(6):
        make_st(root_dir / ('m%d.safetensors' % i), {'w%d' % i: ('F32', [i + 1])})
    roots = [Root(id='r', label='R', side='win', path=str(root_dir), kind='custom')]
    lib = Library(Settings(roots=roots, hash_auto=False), data_dir=tmp_path / 'data')
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    yield lib
    lib.close()


def run_all(lib):
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    return lib.civitai_status()


def test_a_cut_off_answer_is_a_civitai_error(monkeypatch):
    class Cut(Resp):
        def read(self, *a):
            raise http.client.IncompleteRead(b'abc')

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', lambda req, timeout=None: Cut(b''))
    with pytest.raises(civitai.CivitaiError) as ei:
        civitai.fetch('a' * 64)
    assert ei.value.code is None


def test_a_cut_off_answer_does_not_end_the_run(lib, monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b'abc')
        return Resp(OK_BODY)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    st = run_all(lib)
    assert len(calls) == 6 and st['done'] == 6 and st['errors'] == 1 and st['stopped'] == ''


def test_http_error_carries_code_and_retry_after(monkeypatch):
    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, 'slow', {'Retry-After': '2'}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    with pytest.raises(civitai.CivitaiError) as ei:
        civitai.fetch('a' * 64)
    assert ei.value.code == 429 and ei.value.retry_after == 2

    def urlopen500(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, 'bad', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen500)
    with pytest.raises(civitai.CivitaiError) as ei:
        civitai.fetch('a' * 64)
    assert ei.value.code == 500 and ei.value.retry_after is None


def test_429_waits_the_asked_time_and_retries_the_same_file(lib, monkeypatch):
    calls, waits = [], []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, 'slow', {'Retry-After': '2'}, None)
        return Resp(OK_BODY)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(lib._shutdown, 'wait', lambda timeout=None: waits.append(timeout) or False)
    st = run_all(lib)
    assert waits == [2] and calls[0] == calls[1]  # the same file again
    assert len(calls) == 7 and st['done'] == 6 and st['stopped'] == ''


def test_three_429_answers_stop_the_run_with_a_sentence(lib, monkeypatch):
    waits = []

    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 429, 'slow', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(lib._shutdown, 'wait', lambda timeout=None: waits.append(timeout) or False)
    st = run_all(lib)
    assert waits == [30, 60, 120]
    assert 'slow down' in st['stopped'] and 'stopped' in st['stopped']
    # a new run clears the sentence
    monkeypatch.setattr(civitai.urllib.request, 'urlopen', lambda req, timeout=None: Resp(OK_BODY))
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    assert lib.civitai_status()['stopped'] == ''


def test_retry_after_is_capped_at_300(lib, monkeypatch):
    waits = []
    n = []

    def urlopen(req, timeout=None):
        n.append(1)
        if len(n) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, 'busy', {'Retry-After': '9999'}, None)
        return Resp(OK_BODY)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(lib._shutdown, 'wait', lambda timeout=None: waits.append(timeout) or False)
    run_all(lib)
    assert waits == [300]


def test_five_failures_in_a_row_stop_the_run_with_a_sentence(lib, monkeypatch):
    def urlopen(req, timeout=None):
        raise urllib.error.URLError('down')

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    st = run_all(lib)
    assert st['errors'] == 5 and st['done'] == 5
    assert 'in a row' in st['stopped'] and 'stopped' in st['stopped']


def test_an_unexpected_exception_in_one_lookup_does_not_end_the_run(lib, monkeypatch):
    real = civitai.lookup
    calls = []

    def lookup(sha, index=None, force=False):
        calls.append(sha)
        if len(calls) == 1:
            raise KeyError('boom')
        return real(sha, index, force)

    monkeypatch.setattr(civitai, 'lookup', lookup)
    monkeypatch.setattr(civitai.urllib.request, 'urlopen', lambda req, timeout=None: Resp(OK_BODY))
    st = run_all(lib)
    assert len(calls) == 6 and st['done'] == 6 and st['errors'] == 1


def test_a_close_ends_the_wait_at_once(lib, monkeypatch):
    asked = threading.Event()
    waiting = threading.Event()
    real_wait = lib._shutdown.wait

    def urlopen(req, timeout=None):
        asked.set()
        raise urllib.error.HTTPError(req.full_url, 429, 'slow', {'Retry-After': '250'}, None)

    def wait(timeout=None):
        waiting.set()  # the worker is in its wait now
        return real_wait(timeout)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(lib._shutdown, 'wait', wait)
    lib.civitai_lookup_all()
    assert asked.wait(20), 'the worker never asked Civitai'
    assert waiting.wait(20), 'the worker never reached its wait'
    started = time.monotonic()
    lib.close()
    assert time.monotonic() - started < 10
    wait_until(lambda: not lib.civitai_status()['running'], timeout=10)
