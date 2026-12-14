"""0.8.0, the Library side: the setting, the update field on records, the filter and facet, the CSV column, starting
the check (by hand, after a lookup run, daily), status, the inert state. No network: urlopen is replaced."""
from __future__ import annotations

import csv
import io
import json
import socket
import threading
import time
import urllib.error

import pytest

from rulz_model_library import civitai, config, updates
from rulz_model_library.config import Settings
from rulz_model_library.service import CSV_COLUMNS, Library
from test_060_space import hashed_library, libs, no_real_detection, wait_until  # noqa: F401


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def versions(*ids):
    return {'id': 10, 'modelVersions': [{'id': i, 'name': 'v%d' % i, 'baseModel': 'SDXL 1.0',
                                         'publishedAt': '2025-0%d-09T08:00:00Z' % (i % 9 + 1)} for i in ids]}


class Net:
    """The fake Civitai: by-hash answers for the two files (model 10 version 100 and model 20 version 300) and the
    models answers."""

    def __init__(self, models=None):
        self.models = models if models is not None else {10: versions(300, 200, 100), 20: versions(300)}
        self.requests: list[str] = []
        self.error: Exception | None = None

    def __call__(self, req, timeout=None):
        url = req.full_url
        self.requests.append(url)
        if self.error is not None:
            raise self.error
        if '/model-versions/by-hash/' in url:
            return Resp(json.dumps({'id': 100, 'modelId': 10, 'name': 'v100', 'baseModel': 'SDXL 1.0',
                                    'model': {'name': 'M', 'type': 'LORA'}}).encode())
        model_id = int(url.rsplit('/', 1)[1])
        if model_id not in self.models:
            raise urllib.error.HTTPError(url, 404, 'x', {}, io.BytesIO(b''))
        return Resp(json.dumps(self.models[model_id]).encode())

    def model_requests(self):
        return [u for u in self.requests if '/api/v1/models/' in u]


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)


@pytest.fixture
def net(monkeypatch):
    n = Net()
    monkeypatch.setattr('urllib.request.urlopen', n)
    return n


def store_answers(lib):
    """face -> model 10 version 100, other -> model 20 version 300 (the newest of its model)."""
    by_name = {r['name']: r for r in lib.files()}
    lib._index.put_civitai(by_name['face.safetensors']['sha256'],
                           {'model': 'Face', 'version': 'v100', 'base_model': 'SDXL 1.0', 'checked_at': time.time(),
                            'url': 'https://civitai.com/models/10?modelVersionId=100'})
    lib._index.put_civitai(by_name['other.safetensors']['sha256'],
                           {'model': 'Other', 'version': 'v300', 'base_model': 'SDXL 1.0', 'model_id': 20,
                            'version_id': 300, 'checked_at': time.time(), 'url': ''})


@pytest.fixture
def world(libs, tmp_path, make_st):  # noqa: F811
    lib, _ = hashed_library(libs, tmp_path, make_st, civitai_updates=True)
    store_answers(lib)
    return lib


def by_name(lib):
    return {r['name']: r for r in lib.files()}


def run_check(lib):
    lib.check_updates()
    wait_until(lambda: not lib.updates_status()['running'])
    return lib.updates_status()


# ---------------------------------------------------------------- the setting

def test_the_setting_is_off_by_default_and_saved_and_loaded_like_the_others(tmp_path):
    assert Settings().civitai_updates is False
    s = Settings(roots=[], civitai_updates=True)
    assert config.settings_to_dict(s)['civitai_updates'] is True
    st, bad = config._check_settings({'civitai_updates': True})
    assert st.civitai_updates is True and bad == []
    st, bad = config._check_settings({'civitai_updates': 'yes'})
    assert st.civitai_updates is False and bad == ['civitai_updates']
    assert config._check_settings({})[0].civitai_updates is False


def test_the_setting_is_saved_through_update_settings(libs, tmp_path):
    lib = libs([])
    lib.update_settings(civitai_updates=True)
    saved = json.loads((tmp_path / 'data' / 'settings.json').read_text('utf-8'))
    assert saved['civitai_updates'] is True and lib.settings().civitai_updates is True


# ---------------------------------------------------------------- records, filter, facet, CSV

def test_a_check_asks_once_per_model_and_the_records_carry_the_update(world, net):
    st = run_check(world)
    assert st['done'] == 2 and st['total'] == 2 and st['errors'] == 0 and st['stopped'] == ''
    assert sorted(net.model_requests()) == ['https://civitai.com/api/v1/models/10',
                                            'https://civitai.com/api/v1/models/20']
    recs = by_name(world)
    assert recs['face.safetensors']['update'] == {
        'version': 'v300', 'version_id': 300, 'date': '2025-04-09T08:00:00Z', 'base_model': 'SDXL 1.0',
        'other_base': False, 'newer_count': 2, 'url': 'https://civitai.com/models/10?modelVersionId=300'}
    assert recs['other.safetensors']['update'] is None  # already the newest


def test_the_filter_and_the_facet_count_files_with_an_update(world, net):
    run_check(world)
    assert world.facets()['update'] == 1
    assert [r['name'] for r in world.files(update=True)] == ['face.safetensors']
    assert len(world.files()) == 2 and len(world.files(update=False)) == 2


def test_the_csv_has_a_last_column_with_the_name_of_the_new_version(world, net):
    run_check(world)
    assert CSV_COLUMNS[-1] == 'update_version'
    rows = list(csv.reader(io.StringIO(world.export_csv().decode('utf-8-sig'))))
    assert rows[0][-1] == 'update_version' and rows[0][-2] == 'used_by'
    assert {r[0]: r[-1] for r in rows[1:]} == {'face.safetensors': 'v300', 'other.safetensors': ''}
    only = list(csv.reader(io.StringIO(world.export_csv(update=True).decode('utf-8-sig'))))
    assert [r[0] for r in only[1:]] == ['face.safetensors']


def test_a_file_whose_version_is_missing_from_the_list_has_no_flag(world, net):
    net.models[10] = versions(300, 200)  # version 100 was removed or made private
    run_check(world)
    assert by_name(world)['face.safetensors']['update'] is None and world.facets()['update'] == 0


def test_a_404_is_stored_and_gives_no_flag(world, net):
    del net.models[10]
    st = run_check(world)
    assert st['errors'] == 0
    assert world._index.get_update(10)['not_found'] is True
    assert by_name(world)['face.safetensors']['update'] is None
    n = len(net.model_requests())
    run_check(world)
    assert len(net.model_requests()) == n  # the 404 is reused for a day as well


def test_the_result_is_reused_for_a_day_and_asked_again_after(world, net):
    run_check(world)
    n = len(net.model_requests())
    run_check(world)
    assert len(net.model_requests()) == n
    old = world._index.get_update(10)['checked_at'] - 25 * 3600
    world._index.put_update(10, world._index.get_update(10), checked_at=old)
    run_check(world)
    assert len(net.model_requests()) == n + 1


def test_429_waits_and_three_waits_stop_the_run_and_say_so(world, net, monkeypatch):
    net.error = urllib.error.HTTPError('https://civitai.com/x', 429, 'x', {'Retry-After': '0'}, io.BytesIO(b''))
    st = run_check(world)
    assert 'slow down' in st['stopped'] and st['errors'] == 1
    assert len(net.model_requests()) == 4  # the first model: one try and three retries, then the run stops
    assert world._index.update_map() == {}
    assert st['last_run']['stopped'] == st['stopped']


def test_the_check_holds_back_while_a_lookup_run_is_going(world, net):
    with world._lock:
        world._civ['running'] = True
    with pytest.raises(ValueError, match='lookup is running'):
        world.check_updates()
    assert net.requests == []
    t = threading.Thread(target=world._updates_pause)
    t.start()
    time.sleep(0.2)
    assert t.is_alive()  # waits for the lookup run
    with world._lock:
        world._civ['running'] = False
    t.join(5)
    assert not t.is_alive()


# ---------------------------------------------------------------- the setting is off

def test_with_the_setting_off_nothing_is_sent_and_nothing_is_shown(libs, tmp_path, make_st, net):
    lib, _ = hashed_library(libs, tmp_path, make_st)  # civitai_updates is off
    store_answers(lib)
    lib._index.put_update(10, {'versions': [{'id': 300, 'name': 'v300', 'base_model': 'x', 'date': ''},
                                            {'id': 100, 'name': 'v100', 'base_model': 'x', 'date': ''}]})
    with pytest.raises(ValueError, match='Turn on'):
        lib.check_updates()
    assert lib._start_updates() is False
    assert lib._auto_updates_tick(now=lib._started_mono + 10_000) is False
    assert net.requests == []
    assert all(r['update'] is None for r in lib.files())  # stored results are kept, not shown
    assert lib.facets()['update'] == 0 and lib.files(update=True) == []
    rows = list(csv.reader(io.StringIO(lib.export_csv().decode('utf-8-sig'))))
    assert {r[-1] for r in rows[1:]} == {''}
    lib.update_settings(civitai_updates=True)  # turned on: the kept result shows again, still no request
    assert by_name(lib)['face.safetensors']['update']['version'] == 'v300' and net.requests == []
    lib.update_settings(civitai_updates=False)
    assert by_name(lib)['face.safetensors']['update'] is None


def test_the_view_version_changes_when_the_setting_changes(libs):
    lib = libs([])
    before = lib.view_version()
    lib.update_settings(civitai_updates=True)
    assert lib.view_version() != before


def test_a_lookup_run_with_the_setting_off_asks_no_model(libs, tmp_path, make_st, net):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    time.sleep(0.2)
    assert net.requests and net.model_requests() == []
    assert not lib.updates_status()['running'] and lib.updates_status()['last_run'] is None


# ---------------------------------------------------------------- when it runs

def test_the_check_follows_a_lookup_run_when_the_setting_is_on(libs, tmp_path, make_st, net):
    lib, _ = hashed_library(libs, tmp_path, make_st, civitai_updates=True)
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    wait_until(lambda: lib.updates_status()['last_run'] is not None and not lib.updates_status()['running'])
    assert net.model_requests() == ['https://civitai.com/api/v1/models/10']  # both files matched the same model
    first_by_hash = next(i for i, u in enumerate(net.requests) if '/by-hash/' in u)
    assert net.requests.index(net.model_requests()[0]) > first_by_hash
    assert all(r['update'] and r['update']['version'] == 'v300' for r in lib.files())


def test_the_daily_check_is_not_due_in_the_first_two_minutes_then_runs_once_a_day(world, net):
    start = world._started_mono
    assert updates.UPDATE_HOURS == 24
    assert world._auto_updates_tick(now=start + 60) is False  # quiet time
    assert net.requests == []
    assert world._auto_updates_tick(now=start + 121) is True
    wait_until(lambda: not world.updates_status()['running'] and world.updates_status()['last_run'])
    assert len(net.model_requests()) == 2
    assert world._auto_updates_tick(now=start + 3600) is False  # next one is a day after the run
    assert world._auto_updates_tick(now=world._upd_next + 1) is True
    wait_until(lambda: not world.updates_status()['running'])
    assert len(net.model_requests()) == 2  # the results are under a day old at the app's clock: nothing asked again


def test_the_daily_check_does_not_start_during_a_lookup_run_or_a_check(world, net):
    start = world._started_mono
    with world._lock:
        world._civ['running'] = True
    assert world._auto_updates_tick(now=start + 500) is False
    with world._lock:
        world._civ['running'] = False
        world._upd['running'] = True
    assert world._auto_updates_tick(now=start + 500) is False
    assert world._start_updates() is False  # never two at once
    with world._lock:
        world._upd['running'] = False
    assert net.requests == []


def test_the_last_run_is_kept_in_the_index_and_shown_by_the_status(world, net):
    assert world.updates_status() == {'running': False, 'done': 0, 'total': 0, 'errors': 0, 'stopped': '',
                                      'last_run': None}
    st = run_check(world)
    last = st['last_run']
    assert last['checked'] == 2 and last['errors'] == 0 and last['stopped'] == '' and abs(last['at'] - time.time()) < 60
    stored = json.loads(world._index.get_meta('updates_last_run'))
    assert stored == last
    world._upd_last = None  # a new start: read from the index
    assert world.updates_status()['last_run'] == last


# ---------------------------------------------------------------- the inert state

def test_an_inert_library_runs_no_check_and_sends_nothing(tmp_path, monkeypatch, net):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'settings.json').write_bytes(b'{"roots": [ not json')
    lib = Library(data_dir=data)
    try:
        assert lib._inert
        with pytest.raises(ValueError):
            lib.check_updates()
        assert lib._start_updates() is False
        assert lib._auto_updates_tick(now=lib._started_mono + 10_000) is False
        assert lib.updates_status()['running'] is False
    finally:
        lib.close()
    assert net.requests == []


def test_no_network_is_touched_by_records_filters_or_status_alone(world, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError('a network connection was made')

    monkeypatch.setattr(socket.socket, 'connect', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)
    world.files()
    world.facets()
    world.updates_status()
    world.export_csv(update=True)


# ---------------------------------------------------------------- review fixes (0.8.0)

def test_turning_the_setting_off_stops_the_run_before_its_next_request(world, net, monkeypatch):
    import dataclasses
    real = net.__call__

    def turn_off_after_first(req, timeout=None):
        out = real(req, timeout)
        world._settings = dataclasses.replace(world._settings, civitai_updates=False)
        return out

    monkeypatch.setattr('urllib.request.urlopen', turn_off_after_first)
    world.check_updates()
    wait_until(lambda: not world.updates_status()['running'])
    assert len(net.model_requests()) == 1
    assert world.updates_status()['stopped'] == 'The check stopped because it was turned off.'


def test_a_lookup_that_ends_during_a_check_gets_its_new_matches_checked(world, net, monkeypatch):
    net.models[30] = versions(400, 300)
    gate, inside = threading.Event(), threading.Event()
    real = net.__call__

    def hold_first_model(req, timeout=None):
        if '/api/v1/models/' in req.full_url and not inside.is_set():
            inside.set()
            assert gate.wait(10)
        return real(req, timeout)

    monkeypatch.setattr('urllib.request.urlopen', hold_first_model)
    world.check_updates()
    assert inside.wait(10)  # the check read its model list (10 and 20) and is asking about the first
    sha = by_name(world)['other.safetensors']['sha256']
    world._index.put_civitai(sha, {'model': 'Other', 'version': 'v300', 'base_model': 'SDXL 1.0', 'model_id': 30,
                                   'version_id': 300, 'checked_at': time.time(), 'url': ''})
    world.civitai_lookup_all()  # every answer is fresh: no request, it ends at once
    wait_until(lambda: not world.civitai_status()['running'])
    gate.set()
    wait_until(lambda: 'https://civitai.com/api/v1/models/30' in net.model_requests())
    wait_until(lambda: not world.updates_status()['running'])
    assert sorted(net.model_requests()) == ['https://civitai.com/api/v1/models/10',
                                            'https://civitai.com/api/v1/models/20',
                                            'https://civitai.com/api/v1/models/30']
    assert by_name(world)['other.safetensors']['update']['version_id'] == 400
