import io
import json
import urllib.error

import pytest

from rulz_model_library import civitai, runs
from rulz_model_library.index import Index


# ---- runs

def write_run(folder, run_id, job_dir, started=1000.0, trigger='ohwx', job='job1', arch='flux2'):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ('%s.json' % run_id)).write_text(json.dumps({
        'version': 1, 'id': run_id, 'job': job, 'job_dir': job_dir, 'started': started, 'arch': arch,
        'config_all': {'trigger_word': trigger, 'job_name': job}}))


def test_load_runs_and_history_dirs(tmp_path, monkeypatch):
    out = tmp_path / 'output'
    write_run(out / '_history', 'run-a', str(out / 'job1'))
    elsewhere = tmp_path / 'hist2'
    write_run(elsewhere, 'run-b', str(out / 'job2'), trigger='')
    (out / '_history' / 'junk.json').write_text('{nope')
    (out / '_history' / 'list.json').write_text('[1]')
    (out / '_history' / 'nodir.json').write_text(json.dumps({'id': 'x'}))
    home = tmp_path / 'trainer-home'
    home.mkdir()
    (home / 'storage.json').write_text(json.dumps({'history_dir': str(elsewhere)}))
    dirs = runs.history_dirs([str(out)])
    assert dirs == [out / '_history', elsewhere]
    loaded = {r['run_id']: r for r in runs.load_runs(dirs)}
    assert set(loaded) == {'run-a', 'run-b'}
    assert loaded['run-a']['trigger_word'] == 'ohwx' and loaded['run-a']['arch'] == 'flux2'
    assert loaded['run-b']['trigger_word'] == ''


def test_link_by_folder_then_hash(tmp_path):
    out = 'C:\\Trainer\\output'
    all_runs = [{'run_id': 'r1', 'job': 'j1', 'job_dir': out + '\\j1', 'started': 100.0, 'arch': 'a',
                 'trigger_word': 'tw'}]
    files = [
        {'key': 'win:1', 'side': 'win', 'path': out + '\\j1\\out.safetensors', 'mtime': 200.0, 'sha256': 'h' * 64},
        {'key': 'win:2', 'side': 'win', 'path': 'D:\\copies\\out-copy.safetensors', 'mtime': 5.0, 'sha256': 'h' * 64},
        {'key': 'wsl:3', 'side': 'wsl', 'path': '/home/u/ComfyUI/models/loras/out.safetensors', 'mtime': 5.0,
         'sha256': 'h' * 64},
        {'key': 'win:4', 'side': 'win', 'path': 'D:\\copies\\other.safetensors', 'mtime': 5.0, 'sha256': 'o' * 64},
        {'key': 'win:5', 'side': 'win', 'path': 'D:\\copies\\unhashed.safetensors', 'mtime': 5.0, 'sha256': None},
        {'key': 'win:6', 'side': 'win', 'path': out + '\\j1x\\similar-folder.safetensors', 'mtime': 5.0,
         'sha256': None},
    ]
    result = runs.link(files, all_runs)
    assert result['win:1']['how'] == 'folder' and result['win:1']['run_id'] == 'r1'
    assert result['win:1']['trigger_word'] == 'tw' and result['win:1']['job'] == 'j1'
    assert result['win:2']['how'] == 'hash' and result['wsl:3']['how'] == 'hash'
    assert result['win:4'] is None and result['win:5'] is None and result['win:6'] is None


def test_link_is_case_insensitive_on_windows_and_reaches_wsl_mounts():
    all_runs = [{'run_id': 'r1', 'job': 'j', 'job_dir': 'C:\\Trainer\\Output\\j', 'started': 1.0, 'arch': '',
                 'trigger_word': ''}]
    files = [{'key': 'a', 'side': 'win', 'path': 'c:\\trainer\\output\\j\\x.safetensors', 'mtime': 5, 'sha256': None},
             {'key': 'b', 'side': 'wsl', 'path': '/mnt/c/Trainer/Output/j/x.safetensors', 'mtime': 5, 'sha256': None}]
    res = runs.link(files, all_runs)
    assert res['a']['how'] == 'folder' and res['b']['how'] == 'folder'


def test_link_picks_the_run_that_was_running_when_the_file_was_written():
    folder = 'C:\\T\\o\\j'
    all_runs = [{'run_id': 'old', 'job': 'j', 'job_dir': folder, 'started': 100.0, 'arch': '', 'trigger_word': ''},
                {'run_id': 'new', 'job': 'j', 'job_dir': folder, 'started': 500.0, 'arch': '', 'trigger_word': ''}]
    f = lambda m: [{'key': 'k', 'side': 'win', 'path': folder + '\\x.safetensors', 'mtime': m, 'sha256': None}]
    assert runs.link(f(300.0), all_runs)['k']['run_id'] == 'old'
    assert runs.link(f(900.0), all_runs)['k']['run_id'] == 'new'
    assert runs.link(f(10.0), all_runs)['k']['run_id'] == 'old'


# ---- civitai

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


VERSION = {'id': 22, 'modelId': 11, 'name': 'v1.0', 'baseModel': 'Flux.1 D', 'trainedWords': ['ohwx'],
           'model': {'name': 'My LoRA', 'type': 'LORA'}}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)


def test_lookup_parses_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append((req.full_url, req.get_header('User-agent'), timeout))
        return FakeResponse(json.dumps(VERSION).encode())

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', fake_urlopen)
    ix = Index(tmp_path / 'i.sqlite')
    sha = 'ab' * 32
    a = civitai.lookup(sha, ix)
    assert a['model'] == 'My LoRA' and a['version'] == 'v1.0' and a['base_model'] == 'Flux.1 D'
    assert a['url'] == 'https://civitai.com/models/11?modelVersionId=22' and a['trained_words'] == ['ohwx']
    assert calls[0][0] == civitai.URL % sha and calls[0][1].startswith('RulZ-Model-Library/') and calls[0][2] == 15
    b = civitai.lookup(sha, ix)
    assert b == a and len(calls) == 1  # cached
    civitai.lookup(sha, ix, force=True)
    assert len(calls) == 2
    ix.close()


def test_cache_expires_after_30_days(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(civitai.urllib.request, 'urlopen',
                        lambda req, timeout=None: calls.append(1) or FakeResponse(json.dumps(VERSION).encode()))
    ix = Index(tmp_path / 'i.sqlite')
    sha = 'cd' * 32
    import time
    ix.put_civitai(sha, dict(civitai.parse(VERSION), checked_at=time.time() - 31 * 86400))
    civitai.lookup(sha, ix)
    assert len(calls) == 1
    civitai.lookup(sha, ix)
    assert len(calls) == 1
    ix.close()


def test_404_is_not_found_and_cached(tmp_path, monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, 'nope', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', fake_urlopen)
    ix = Index(tmp_path / 'i.sqlite')
    r = civitai.lookup('ef' * 32, ix)
    assert r['not_found'] is True and r['checked_at'] > 0
    assert ix.get_civitai('ef' * 32)['not_found'] is True
    ix.close()


def test_errors_are_raised_and_not_cached(tmp_path, monkeypatch):
    ix = Index(tmp_path / 'i.sqlite')

    def http500(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, 'bad', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', http500)
    with pytest.raises(civitai.CivitaiError, match='500'):
        civitai.lookup('12' * 32, ix)

    def offline(req, timeout=None):
        raise urllib.error.URLError('no network')

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', offline)
    with pytest.raises(civitai.CivitaiError, match='reach'):
        civitai.lookup('12' * 32, ix)
    monkeypatch.setattr(civitai.urllib.request, 'urlopen', lambda r, timeout=None: FakeResponse(b'<html>'))
    with pytest.raises(civitai.CivitaiError, match='JSON'):
        civitai.lookup('12' * 32, ix)
    assert ix.get_civitai('12' * 32) is None
    with pytest.raises(ValueError):
        civitai.lookup('short', ix)
    ix.close()


def test_rate_limit_waits_between_requests(monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.3)
    monkeypatch.setattr(civitai.urllib.request, 'urlopen',
                        lambda req, timeout=None: FakeResponse(json.dumps(VERSION).encode()))
    import time
    civitai.fetch('aa' * 32)
    t0 = time.monotonic()
    civitai.fetch('bb' * 32)
    assert time.monotonic() - t0 >= 0.25
