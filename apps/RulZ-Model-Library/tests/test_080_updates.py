"""0.8.0, the rules in updates.py: the numbers in a stored answer, the stored version list, the update choice, the
24 hour reuse, the 404 and the slow-down handling of the run. No network: urllib.request.urlopen is replaced."""
from __future__ import annotations

import io
import json
import threading
import urllib.error

import pytest

from rulz_model_library import civitai, updates
from rulz_model_library.index import Index


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def http_error(code, retry_after=None):
    headers = {'Retry-After': str(retry_after)} if retry_after is not None else {}
    return urllib.error.HTTPError('https://civitai.com/x', code, 'x', headers, io.BytesIO(b''))


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)


@pytest.fixture
def index(tmp_path):
    ix = Index(tmp_path / 'index.sqlite')
    yield ix
    ix.close()


def version(vid, name=None, base='SDXL 1.0', published='2025-01-01T00:00:00.000Z', **extra):
    return dict({'id': vid, 'name': name or 'v%d' % vid, 'baseModel': base, 'publishedAt': published}, **extra)


def answer(*versions):
    return {'id': 10, 'name': 'M', 'modelVersions': list(versions)}


def run_ids(index, ids, urlopen, monkeypatch, wait=lambda s: False, pause=lambda: None):
    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    state = {'total': 0, 'done': 0, 'errors': 0, 'stopped': ''}
    updates.run(index, ids, state, threading.Lock(), lambda: False, wait, pause)
    return state


# ---------------------------------------------------------------- the numbers

def test_the_numbers_come_from_the_fields_else_from_the_url():
    assert updates.ids_from_answer({'model_id': 10, 'version_id': 20, 'url': ''}) == (10, 20)
    assert updates.ids_from_answer({'model_id': 10, 'version_id': 20, 'url': 'https://civitai.com/models/1?modelVersionId=2'}) \
        == (10, 20)  # the fields win
    assert updates.ids_from_answer({'url': 'https://civitai.com/models/123?modelVersionId=456'}) == (123, 456)
    assert updates.ids_from_answer({'url': 'https://civitai.com/models/123/?modelVersionId=456&x=1'}) == (123, 456)
    assert updates.ids_from_answer({'model_id': 7, 'url': 'https://civitai.com/models/123?modelVersionId=456'}) == (7, 456)


@pytest.mark.parametrize('civ', [
    None, {}, {'not_found': True, 'checked_at': 1}, {'url': ''}, {'url': 'https://civitai.com/models/12'},
    {'url': 'https://civitai.com/models/12?modelVersionId='}, {'url': 'https://civitai.com/models/12?modelVersionId=abc'},
    {'url': 'https://civitai.com/models/0?modelVersionId=5'}, {'url': 'https://civitai.com/models/x?modelVersionId=5'},
    {'url': 'https://civitai.com/models/-4?modelVersionId=5'}, {'url': 'https://civitai.com/models/1.5?modelVersionId=5'},
    {'url': 'https://evil.example/models/12?modelVersionId=5'}, {'url': 'http://civitai.com/models/12?modelVersionId=5'},
    {'url': 'https://civitai.com/other/12?modelVersionId=5'}, {'model_id': True, 'version_id': True},
    {'model_id': -1, 'version_id': 2}, {'model_id': '12', 'version_id': 'x'}, {'url': 12},
])
def test_an_answer_without_two_positive_numbers_is_skipped(civ):
    assert updates.ids_from_answer(civ) is None


def test_the_lookup_stores_the_numbers_as_fields():
    stored = civitai.parse({'id': 2, 'modelId': 1, 'name': 'v', 'model': {'name': 'M'}})
    assert stored['model_id'] == 1 and stored['version_id'] == 2
    assert updates.ids_from_answer(stored) == (1, 2)
    odd = civitai.parse({'id': 'x', 'modelId': None})
    assert 'model_id' not in odd and 'version_id' not in odd


def test_model_ids_are_distinct_in_the_order_first_seen():
    civs = [{'model_id': 5, 'version_id': 1}, {'url': 'https://civitai.com/models/3?modelVersionId=9'},
            {'model_id': 5, 'version_id': 2}, {'not_found': True}, None]
    assert updates.model_ids(civs) == [5, 3]


# ---------------------------------------------------------------- the stored version list

def test_the_list_skips_private_versions_and_versions_without_an_id():
    data = answer(version(5, availability='Private'), version(4, availability='Public'), version(3, availability=None),
                  {'name': 'no id'}, version(True, 'bool id'), version(2, availability='EarlyAccess'),
                  'junk', version(1))
    assert [v['id'] for v in updates.parse_model(data)['versions']] == [4, 3, 1]


def test_the_date_is_published_else_created_as_given_and_only_two_hundred_are_kept():
    data = answer(version(3, published='2025-03-01T10:00:00Z', createdAt='2025-01-01T00:00:00Z'),
                  {'id': 2, 'name': 'b', 'createdAt': '2024-12-31T00:00:00Z'}, {'id': 1, 'name': 'c'})
    got = updates.parse_model(data)['versions']
    assert got[0] == {'id': 3, 'name': 'v3', 'base_model': 'SDXL 1.0', 'date': '2025-03-01T10:00:00Z'}
    assert got[1]['date'] == '2024-12-31T00:00:00Z' and got[2]['date'] == ''
    many = updates.parse_model(answer(*[version(i) for i in range(500, 0, -1)]))['versions']
    assert len(many) == 200 and many[0]['id'] == 500
    assert updates.parse_model({'modelVersions': 'x'}) == {'versions': []} and updates.parse_model({}) == {'versions': []}


# ---------------------------------------------------------------- the update choice

CIV = {'model_id': 10, 'version_id': 100, 'base_model': 'SDXL 1.0'}


def stored(*ids, bases=None):
    return {'versions': [{'id': i, 'name': 'v%d' % i, 'base_model': (bases or {}).get(i, 'SDXL 1.0'),
                          'date': '2025-0%d-05T00:00:00Z' % (i % 9 + 1)} for i in ids]}


def test_the_newest_version_is_the_update_and_newer_count_says_how_many_stand_before_the_file():
    up = updates.update_for(CIV, stored(300, 200, 100, 50))
    assert up == {'version': 'v300', 'version_id': 300, 'date': '2025-04-05T00:00:00Z', 'base_model': 'SDXL 1.0',
                  'other_base': False, 'newer_count': 2, 'url': 'https://civitai.com/models/10?modelVersionId=300'}
    assert updates.update_for(CIV, stored(200, 100))['newer_count'] == 1


def test_no_update_when_the_file_is_the_newest_or_its_version_is_not_in_the_list():
    assert updates.update_for(CIV, stored(100, 50)) is None  # the newest
    assert updates.update_for(CIV, stored(300, 200)) is None  # removed or private: not in the list, no flag
    assert updates.update_for(CIV, stored()) is None
    assert updates.update_for(CIV, {'not_found': True}) is None
    assert updates.update_for(CIV, None) is None
    assert updates.update_for(CIV, {'versions': 'x'}) is None
    assert updates.update_for({'url': 'junk'}, stored(300, 100)) is None


def test_a_private_newer_version_never_becomes_the_update():
    data = answer(version(300, availability='Private'), version(200), version(100))
    up = updates.update_for(CIV, updates.parse_model(data))
    assert up['version_id'] == 200 and up['newer_count'] == 1
    only_private = updates.parse_model(answer(version(300, availability='Private'), version(100)))
    assert updates.update_for(CIV, only_private) is None


def test_a_different_base_model_still_counts_and_is_said():
    up = updates.update_for(CIV, stored(300, 100, bases={300: 'Flux.1 D'}))
    assert up['other_base'] is True and up['base_model'] == 'Flux.1 D'
    assert updates.update_for(CIV, stored(300, 100))['other_base'] is False
    no_base = dict(CIV, base_model='')
    assert updates.update_for(no_base, stored(300, 100, bases={300: 'Flux.1 D'}))['other_base'] is False


def test_the_result_is_reused_for_24_hours():
    assert updates.UPDATE_HOURS == 24
    assert not updates.fresh(None) and not updates.fresh({}) and not updates.fresh({'checked_at': 'x'})
    assert updates.fresh({'checked_at': 1000.0}, now=1000.0 + 24 * 3600 - 1)
    assert not updates.fresh({'checked_at': 1000.0}, now=1000.0 + 24 * 3600 + 1)


# ---------------------------------------------------------------- the run

def test_the_run_asks_once_per_model_stores_the_answer_and_reuses_it_for_a_day(index, monkeypatch):
    seen = []

    def urlopen(req, timeout=None):
        seen.append((req.full_url, req.get_header('User-agent')))
        return Resp(json.dumps(answer(version(300), version(100))).encode())

    state = run_ids(index, [10, 20], urlopen, monkeypatch)
    assert [u for u, _ in seen] == ['https://civitai.com/api/v1/models/10', 'https://civitai.com/api/v1/models/20']
    assert all(ua.startswith('RulZ-Model-Library/') for _, ua in seen)
    assert state['total'] == 2 and state['done'] == 2 and state['errors'] == 0 and state['stopped'] == ''
    assert [v['id'] for v in index.get_update(10)['versions']] == [300, 100]
    seen.clear()
    run_ids(index, [10, 20], urlopen, monkeypatch)
    assert seen == []  # both are under a day old
    index.put_update(10, {'versions': []}, checked_at=index.get_update(10)['checked_at'] - 25 * 3600)
    state = run_ids(index, [10, 20], urlopen, monkeypatch)
    assert [u for u, _ in seen] == ['https://civitai.com/api/v1/models/10'] and state['total'] == 1


def test_a_404_is_stored_and_not_asked_again_within_a_day(index, monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise http_error(404)

    state = run_ids(index, [10], urlopen, monkeypatch)
    assert index.get_update(10)['not_found'] is True and state['errors'] == 0 and state['done'] == 1
    run_ids(index, [10], urlopen, monkeypatch)
    assert len(calls) == 1
    assert updates.update_for(CIV, index.get_update(10)) is None


def test_other_errors_store_nothing_and_five_in_a_row_stop_the_run(index, monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.URLError('down')

    state = run_ids(index, [1, 2, 3, 4, 5, 6, 7], urlopen, monkeypatch)
    assert len(calls) == 5 and state['errors'] == 5 and 'Five checks in a row failed' in state['stopped']
    assert index.update_map() == {}


def test_one_failure_between_good_answers_does_not_stop_the_run(index, monkeypatch):
    def urlopen(req, timeout=None):
        if req.full_url.endswith('/2'):
            raise urllib.error.URLError('down')
        return Resp(json.dumps(answer(version(3), version(1))).encode())

    state = run_ids(index, [1, 2, 3], urlopen, monkeypatch)
    assert state['errors'] == 1 and state['stopped'] == '' and state['done'] == 3
    assert set(index.update_map()) == {1, 3}


def test_429_waits_as_long_as_asked_then_goes_on(index, monkeypatch):
    waits, answers = [], [http_error(429, 7), http_error(503, 999), None]

    def urlopen(req, timeout=None):
        a = answers.pop(0)
        if a is not None:
            raise a
        return Resp(json.dumps(answer(version(3), version(1))).encode())

    state = run_ids(index, [10], urlopen, monkeypatch, wait=lambda s: waits.append(s) or False)
    assert waits == [7.0, 300.0]  # the server's number, capped at 300
    assert state['errors'] == 0 and state['stopped'] == '' and index.get_update(10) is not None


def test_429_without_retry_after_uses_30_60_120_and_the_third_wait_is_the_last(index, monkeypatch):
    waits, calls = [], []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise http_error(429)

    state = run_ids(index, [10, 20], urlopen, monkeypatch, wait=lambda s: waits.append(s) or False)
    assert waits == [30.0, 60.0, 120.0] and len(calls) == 4  # the 4th answer ends the run
    assert 'slow down' in state['stopped'] and state['errors'] == 1 and state['done'] == 1
    assert index.update_map() == {}


def test_closing_ends_a_wait_at_once_and_stops_the_run(index, monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(1)
        raise http_error(429)

    state = run_ids(index, [10, 20], urlopen, monkeypatch, wait=lambda s: True)
    assert len(calls) == 1 and state['stopped'] == ''


def test_an_answer_that_is_not_a_model_is_a_failure_not_a_stored_result(index, monkeypatch):
    for body in (b'not json', b'[1, 2]'):
        state = run_ids(index, [10], lambda req, timeout=None, b=body: Resp(b), monkeypatch)
        assert state['errors'] == 1
    assert index.update_map() == {}


def test_the_body_may_be_large_but_not_larger_than_8_mb(index, monkeypatch):
    assert civitai.MODEL_MAX_BODY == 8 * 1024 * 1024
    big = json.dumps(answer(*[version(i) for i in range(300, 0, -1)])).encode()
    assert 1024 < len(big)
    monkeypatch.setattr(civitai, 'MODEL_MAX_BODY', len(big) - 1)
    state = run_ids(index, [10], lambda req, timeout=None: Resp(big), monkeypatch)
    assert state['errors'] == 1 and index.update_map() == {}
    monkeypatch.setattr(civitai, 'MODEL_MAX_BODY', len(big))
    state = run_ids(index, [10], lambda req, timeout=None: Resp(big), monkeypatch)
    assert state['errors'] == 0 and len(index.get_update(10)['versions']) == 200


def test_the_pause_hook_is_called_before_every_request(index, monkeypatch):
    order = []

    def urlopen(req, timeout=None):
        order.append('request')
        return Resp(json.dumps(answer(version(3), version(1))).encode())

    run_ids(index, [1, 2], urlopen, monkeypatch, pause=lambda: order.append('pause'))
    assert order == ['pause', 'request', 'pause', 'request']


def test_an_index_from_before_0_8_0_has_no_table_and_still_works(tmp_path):
    ix = Index(tmp_path / 'old.sqlite')
    ix._conn().execute('DROP TABLE civitai_updates')
    ix._conn().commit()
    assert ix.get_update(1) is None and ix.update_map() == {}
    ix.put_update(1, {'versions': []})  # nothing to write to: no error
    ix.close()
    again = Index(tmp_path / 'old.sqlite')  # the table is added at the next open
    again.put_update(1, {'versions': []})
    assert again.get_update(1) is not None
    again.close()
    ro = Index(tmp_path / 'old.sqlite', repair=False)  # the settings-problem state writes nothing
    ro.put_update(2, {'versions': []})
    assert ro.get_update(2) is None
    ro.close()
