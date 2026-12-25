"""The Library facade end to end on fake model files in tmp_path (Windows side real, WSL side through a fake agent)."""
import dataclasses
import hashlib
import json
import os
import sys
import threading
import time

import pytest

from rulz_model_library import civitai, hashing, scan, service, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library

IS_WIN = sys.platform.startswith('win')


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def scan_and_wait(lib, root_ids=None):
    lib.rescan(root_ids)
    wait_until(lambda: not lib.scan_status()['running'])


def hash_and_wait(lib, keys=None):
    lib.start_hashing(keys)
    wait_until(lambda: not lib.hash_status()['running'])


def sha_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    """A Library with no roots runs detection on first start: never against this PC's WSL in tests."""
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=roots, hash_auto=kw.pop('hash_auto', False), **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def win_root(path, rid='win-llm', kind='custom', label='Test models'):
    return Root(id=rid, label=label, side='win', path=str(path), kind=kind)


@pytest.fixture
def models(tmp_path, make_st, make_gguf):
    root = tmp_path / 'models'
    make_st(root / 'loras' / 'face.safetensors', {'a.lora_A.weight': ('F32', [4])},
            {'ss_base_model_version': 'flux2_klein_9b', 'ss_seed': '1'})
    make_st(root / 'checkpoints' / 'sdxl.safetensors', {'model.diffusion_model.x': ('F16', [8])})
    make_gguf(root / 'llm' / 'tiny.gguf')
    make_st(root / 'broken' / 'bad.safetensors', cut=3)
    return root


def test_scan_lists_files_with_headers_and_kinds(libs, models):
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    recs = {r['name']: r for r in lib.files()}
    assert set(recs) == {'face.safetensors', 'sdxl.safetensors', 'tiny.gguf', 'bad.safetensors'}
    face = recs['face.safetensors']
    assert face['kind'] == 'lora' and face['base_model'] == 'FLUX.2 Klein 9B' and face['format'] == 'safetensors'
    assert face['base_model_raw'] == 'flux2_klein_9b'
    assert face['rel'] == 'loras/face.safetensors' and face['side'] == 'win' and face['tensors'] == 1
    assert face['meta']['ss_seed'] == '1' and face['header_ok'] is True and face['error'] == ''
    assert face['key'] == 'win:' + face['path'] and face['root_label'] == 'Test models'
    # 0.2.0: actions are allowed outside Hugging Face caches (see test_fileops_service.py for the other cases)
    assert face['sha256'] is None and face['hash_state'] == 'none' and face['actions_allowed'] is True
    assert face['hf'] is None and face['civitai'] is None and face['run'] is None and face['is_link'] is False
    assert recs['sdxl.safetensors']['kind'] == 'checkpoint'
    assert recs['tiny.gguf']['kind'] == 'llm' and recs['tiny.gguf']['base_model'] == 'Tiny Llama'
    bad = recs['bad.safetensors']
    assert bad['header_ok'] is False and bad['error'] and bad['flags'] == ['damaged?']
    assert lib.file(face['key'])['name'] == 'face.safetensors' and lib.file('win:nope') is None
    st = lib.scan_status()
    assert st['running'] is False and st['files'] == 4 and st['errors'] == [] and st['finished_at']


def test_filters_facets_and_search(libs, models):
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    assert [r['name'] for r in lib.files(kind='lora')] == ['face.safetensors']
    assert [r['name'] for r in lib.files(base_model='FLUX.2 Klein 9B')] == ['face.safetensors']
    assert [r['name'] for r in lib.files(search='SDXL')] == ['sdxl.safetensors']
    assert [r['name'] for r in lib.files(search='loras face')] == ['face.safetensors']
    assert [r['name'] for r in lib.files(flag='damaged?')] == ['bad.safetensors']
    assert lib.files(root_id='other') == [] and lib.files(linked_only=True) == []
    f = lib.facets()
    assert f['kinds']['lora'] == 1 and f['kinds']['llm'] == 1 and f['roots'] == {'win-llm': 4}
    assert f['base_models']['FLUX.2 Klein 9B'] == 1 and f['flags'] == {'damaged?': 1}
    t = lib.totals()
    assert t['files'] == 4 and t['bytes'] > 0 and t['hashed'] == 0 and t['duplicate_bytes'] == 0


def test_hashing_duplicates_and_totals(libs, models, tmp_path):
    copy = tmp_path / 'models' / 'backup' / 'face-copy.safetensors'
    copy.parent.mkdir()
    copy.write_bytes((models / 'loras' / 'face.safetensors').read_bytes())
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    hash_and_wait(lib)
    recs = {r['name']: r for r in lib.files()}
    face = recs['face.safetensors']
    assert face['sha256'] == sha_of(models / 'loras' / 'face.safetensors') and face['hash_state'] == 'done'
    assert recs['face-copy.safetensors']['sha256'] == face['sha256']
    assert 'duplicate' in face['flags'] and 'duplicate' in recs['face-copy.safetensors']['flags']
    assert 'duplicate' not in recs['sdxl.safetensors']['flags']
    groups = lib.duplicates()
    assert len(groups) == 1
    g = groups[0]
    assert g['sha256'] == face['sha256'] and g['count'] == 2 and g['wasted'] == g['size'] == face['size']
    assert {f['name'] for f in g['files']} == {'face.safetensors', 'face-copy.safetensors'}
    assert lib.totals()['duplicate_bytes'] == face['size'] and lib.totals()['hashed'] == 5
    assert [p['name'] for p in lib.problems()] == ['bad.safetensors']  # 'duplicate' alone is not a problem
    s = lib.hash_status()
    assert s['running'] is False and s['queue'] == 0 and s['done_bytes'] == s['total_bytes'] > 0 and s['errors'] == []


def test_hashing_goes_smallest_first_and_pause_resumes(libs, models, monkeypatch):
    order = []
    real = hashing.HashQueue._hash_windows

    def spy(self, path):
        order.append(path)
        return real(self, path)

    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', spy)
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    sizes = {r['path']: r['size'] for r in lib.files()}
    lib.pause_hashing()
    assert lib.hash_status()['paused'] is True
    lib.start_hashing()  # starting resumes
    wait_until(lambda: not lib.hash_status()['running'])
    assert order == sorted(order, key=lambda p: sizes[p])
    assert lib.hash_status()['paused'] is False


def test_hashing_selected_keys_only(libs, models):
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    key = [r['key'] for r in lib.files() if r['name'] == 'sdxl.safetensors'][0]
    hash_and_wait(lib, [key])
    assert [r['name'] for r in lib.files() if r['sha256']] == ['sdxl.safetensors']


def test_hash_auto_runs_after_scan(libs, models):
    lib = libs([win_root(models)], hash_auto=True)
    scan_and_wait(lib)
    wait_until(lambda: lib.totals()['hashed'] == 4)


def test_hash_of_missing_file_is_an_error_state(libs, models):
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    victim = models / 'checkpoints' / 'sdxl.safetensors'
    key = 'win:' + str(victim)
    victim.unlink()
    hash_and_wait(lib, [key])
    r = lib.file(key)
    assert r['hash_state'] == 'error' and r['hash_error'] and r['sha256'] is None
    assert lib.hash_status()['errors']


def test_stale_hash_after_the_file_changes(libs, models, tmp_path):
    copy = models / 'face-copy.safetensors'
    copy.write_bytes((models / 'loras' / 'face.safetensors').read_bytes())
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    hash_and_wait(lib)
    assert len(lib.duplicates()) == 1
    copy.write_bytes(copy.read_bytes() + b'\x00')
    scan_and_wait(lib)
    r = [x for x in lib.files() if x['name'] == 'face-copy.safetensors'][0]
    assert r['hash_state'] == 'stale' and r['civitai'] is None
    assert lib.duplicates() == [] and 'duplicate' not in r['flags']
    hash_and_wait(lib)  # stale files are hashed again
    r = [x for x in lib.files() if x['name'] == 'face-copy.safetensors'][0]
    assert r['hash_state'] == 'done' and r['sha256'] == sha_of(copy)


def test_copies_that_differ_are_flagged(libs, tmp_path, make_st):
    one, two = tmp_path / 'm1', tmp_path / 'm2'
    tensors = {'w': ('F32', [64])}
    # the same file in two sources (a Trainer LoRA copied into ComfyUI), one copy damaged
    make_st(one / 'job' / 'model.safetensors', tensors, {'k': 'v'}, payload=b'\x01' * 256)
    make_st(two / 'loras' / 'model.safetensors', tensors, {'k': 'v'}, payload=b'\x02' * 256)
    # one source, folders of the same name: copies too
    make_st(one / 'x' / 'loras' / 'dup.safetensors', tensors, {'k': 'v'}, payload=b'\x04' * 256)
    make_st(one / 'y' / 'loras' / 'dup.safetensors', tensors, {'k': 'v'}, payload=b'\x05' * 256)
    make_st(one / 'c' / 'other.safetensors', tensors, {'k': 'v'}, payload=b'\x03' * 256)  # other name: not compared
    lib = libs([win_root(one), win_root(two, 'win-2')])
    scan_and_wait(lib)
    hash_and_wait(lib)
    flagged = sorted(r['rel'] for r in lib.files(flag='copies differ'))
    assert flagged == ['job/model.safetensors', 'loras/model.safetensors', 'x/loras/dup.safetensors',
                       'y/loras/dup.safetensors']
    assert len(lib.problems()) == 4


def test_trainer_states_with_one_name_are_not_copies(libs, tmp_path, make_st):
    # RulZ AI Trainer keeps state_000200/lora.safetensors and state_000805/lora.safetensors: same name, size and
    # header, different steps. They are different files, not damaged copies.
    root = tmp_path / 'out'
    tensors = {'w': ('F32', [64])}
    make_st(root / 'run' / 'state_000200' / 'lora.safetensors', tensors, {'k': 'v'}, payload=b'\x01' * 256)
    make_st(root / 'run' / 'state_000805' / 'lora.safetensors', tensors, {'k': 'v'}, payload=b'\x02' * 256)
    lib = libs([win_root(root)])
    scan_and_wait(lib)
    hash_and_wait(lib)
    assert lib.files(flag='copies differ') == []


def test_same_name_different_headers_are_not_copies(libs, tmp_path, make_st):
    root = tmp_path / 'm'
    make_st(root / 'a' / 'last.safetensors', {'w': ('F32', [8])}, {'ss_seed': '1'}, payload=b'\x01' * 32)
    make_st(root / 'b' / 'last.safetensors', {'w': ('F32', [8])}, {'ss_seed': '2'}, payload=b'\x02' * 32)
    lib = libs([win_root(root)])
    scan_and_wait(lib)
    hash_and_wait(lib)
    assert lib.files(flag='copies differ') == []


def test_hf_mismatch_flag(libs, tmp_path, make_st):
    root = tmp_path / 'hub'
    snap = root / 'models--org--name' / 'snapshots' / 'rev1'
    make_st(snap / 'model.safetensors')
    lib = libs([win_root(root, rid='win-hf', kind='hf_cache')])
    scan_and_wait(lib)
    key = lib.files()[0]['key']
    assert lib.files()[0]['hf'] == {'repo': 'org/name', 'file': 'model.safetensors', 'expected_sha256': None,
                                    'ok': None}
    # the blob name the cache link would have: put it in the index as if the scan had found a link to blobs/<sha>
    expected = 'e' * 64
    row = lib._index.get(key)
    lib._index.upsert_file(dict(row, hf={'repo': 'org/name', 'file': 'model.safetensors',
                                         'expected_sha256': expected}), 99)
    hash_and_wait(lib)
    r = lib.file(key)
    assert r['hf']['ok'] is False and 'hash mismatch' in r['flags']
    assert [p['key'] for p in lib.problems()] == [key]
    lib._index.upsert_file(dict(row, hf={'repo': 'org/name', 'file': 'model.safetensors',
                                         'expected_sha256': r['sha256']}), 100)
    r = lib.file(key)
    assert r['hf']['ok'] is True and r['flags'] == []


def test_hf_info_parsing():
    root = Root('h', 'HF', 'wsl', '/home/u/.cache/huggingface/hub', 'hf_cache')
    sha = 'a1' * 32
    info = scan.hf_info(root, 'models--org--name/snapshots/rev/sub/model.safetensors',
                        '/home/u/.cache/huggingface/hub/models--org--name/blobs/' + sha)
    assert info == {'repo': 'org/name', 'file': 'sub/model.safetensors', 'expected_sha256': sha}
    assert scan.hf_info(root, 'models--gpt2/snapshots/r/m.safetensors', '/x/m.safetensors')['repo'] == 'gpt2'
    assert scan.hf_info(root, 'datasets--o--d/snapshots/r/m.gguf', '/x')['repo'] == 'datasets/o/d'
    assert scan.hf_info(root, 'models--a--b--c/snapshots/r/m', '/x')['repo'] == 'a/b--c'
    assert scan.hf_info(root, 'loose/model.safetensors', '/x') is None
    assert scan.hf_info(Root('c', 'C', 'win', 'C:\\x', 'custom'), 'a/b/c/d', '/x') is None


def test_rescan_removes_vanished_files_but_keeps_rows_when_the_root_is_unreadable(libs, models, tmp_path):
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    (models / 'llm' / 'tiny.gguf').unlink()
    scan_and_wait(lib)
    assert 'tiny.gguf' not in {r['name'] for r in lib.files()}
    moved = tmp_path / 'models-away'
    models.rename(moved)
    scan_and_wait(lib)
    assert len(lib.files()) == 3  # the folder is gone (unplugged drive?): rows are kept, with an error
    assert lib.scan_status()['errors']
    assert moved.exists()  # and nothing is ever touched on disk


def test_rows_of_other_roots_survive_a_single_root_rescan(libs, models, tmp_path, make_st):
    other = tmp_path / 'other'
    make_st(other / 'x.safetensors')
    lib = libs([win_root(models), win_root(other, rid='win-other', label='Other')])
    scan_and_wait(lib)
    assert len(lib.files()) == 5
    scan_and_wait(lib, ['win-other'])
    assert len(lib.files()) == 5


def test_disabled_roots_are_hidden_and_not_scanned(libs, models, tmp_path, make_st):
    other = tmp_path / 'other'
    make_st(other / 'x.safetensors')
    r2 = win_root(other, rid='win-other', label='Other')
    lib = libs([win_root(models), r2])
    scan_and_wait(lib)
    r2.enabled = False
    assert {r['root_id'] for r in lib.files()} == {'win-llm'}
    (other / 'y.safetensors').write_bytes(b'x' * 10)
    scan_and_wait(lib)
    r2.enabled = True
    assert [r['name'] for r in lib.files(root_id='win-other')] == ['x.safetensors']


def test_runs_link_by_folder_and_hash(libs, tmp_path, make_st):
    out = tmp_path / 'RulzTrainer' / 'output'
    lora = out / 'job1' / 'job1.safetensors'
    make_st(lora, {'a.lokr_w1': ('F32', [4])}, {'ss_seed': '3'})
    copy = tmp_path / 'models' / 'loras' / 'job1_final.safetensors'
    copy.parent.mkdir(parents=True)
    copy.write_bytes(lora.read_bytes())
    make_st(tmp_path / 'models' / 'loras' / 'unrelated.safetensors', {'a.lora_A.w': ('F32', [4])})
    hist = out / '_history'
    hist.mkdir(parents=True)
    (hist / 'job1-2026.json').write_text(json.dumps({
        'id': 'job1-2026', 'job': 'job1', 'job_dir': str(out / 'job1'), 'started': 1000.0, 'arch': 'flux2_klein',
        'config_all': {'trigger_word': 'ohwx woman'}}))
    lib = libs([win_root(out, rid='win-trainer', kind='trainer', label='Trainer'),
                win_root(tmp_path / 'models', rid='win-m', label='Models')])
    scan_and_wait(lib)
    hash_and_wait(lib)
    wait_until(lambda: lib.files(linked_only=True) and len(lib.files(linked_only=True)) == 2)
    recs = {r['name']: r for r in lib.files()}
    run = recs['job1.safetensors']['run']
    assert run == {'run_id': 'job1-2026', 'job': 'job1', 'started': 1000.0, 'trigger_word': 'ohwx woman',
                   'arch': 'flux2_klein', 'how': 'folder'}
    assert recs['job1_final.safetensors']['run']['how'] == 'hash'
    assert recs['unrelated.safetensors']['run'] is None
    assert sorted(r['name'] for r in lib.files(search='ohwx')) == ['job1.safetensors', 'job1_final.safetensors']
    assert lib.facets()['kinds']['lora'] == 3


def test_civitai_lookup_single_and_all(libs, models, monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)
    calls = []

    def fake_urlopen(req, timeout=None):
        import io
        import urllib.error
        calls.append(req.full_url)
        if calls and req.full_url.endswith(sha_of(models / 'loras' / 'face.safetensors')):
            body = json.dumps({'id': 2, 'modelId': 1, 'name': 'v2', 'baseModel': 'Flux.2 Klein 9B',
                               'model': {'name': 'Face', 'type': 'LORA'}}).encode()

            class R(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            return R(body)
        raise urllib.error.HTTPError(req.full_url, 404, 'nope', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', fake_urlopen)
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    key = [r['key'] for r in lib.files() if r['name'] == 'face.safetensors'][0]
    with pytest.raises(ValueError, match='Hash this file first'):
        lib.civitai_lookup(key)
    with pytest.raises(ValueError):
        lib.civitai_lookup('win:nope')
    hash_and_wait(lib)
    r = lib.civitai_lookup(key)
    assert r['civitai']['model'] == 'Face' and r['civitai']['base_model'] == 'Flux.2 Klein 9B'
    assert r['civitai']['url'] == 'https://civitai.com/models/1?modelVersionId=2'
    assert lib.file(key)['civitai']['version'] == 'v2'
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    assert lib.civitai_status()['done'] == lib.civitai_status()['total'] == 3  # the other three; face was cached
    others = [x for x in lib.files() if x['name'] != 'face.safetensors']
    assert all(x['civitai'] and x['civitai']['not_found'] for x in others)
    assert len(calls) == 4  # one single lookup, then the three files that were not cached yet


def test_civitai_auto_after_hashing(libs, models, monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)
    seen = []

    def fake_urlopen(req, timeout=None):
        import urllib.error
        seen.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 404, 'nope', {}, None)

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', fake_urlopen)
    lib = libs([win_root(models)], civitai_auto=True, hash_auto=True)
    scan_and_wait(lib)
    wait_until(lambda: len(seen) == 4)


def test_civitai_failures_are_counted_and_stop_the_bulk_run(libs, models, monkeypatch):
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0.0)

    def offline(req, timeout=None):
        import urllib.error
        raise urllib.error.URLError('down')

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', offline)
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    hash_and_wait(lib)
    lib.civitai_lookup_all()
    wait_until(lambda: not lib.civitai_status()['running'])
    assert lib.civitai_status()['errors'] == 4


# ---- WSL side through a fake agent

WSL_FILES = {
    '/home/u/ComfyUI/models/loras/wsl-lora.safetensors': b'lora-bytes' * 10,
    '/home/u/ComfyUI/models/checkpoints/ck.safetensors': b'ck-bytes' * 10,
}


class FakeWsl:
    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(wsl, 'run_agent', self.run_agent)

    def run_agent(self, distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        self.calls.append((distro, args))
        if args[0] == 'scan':
            kind, _, root = args[1].partition('=')
            count = 0
            for path, data in WSL_FILES.items():
                if path.startswith(root):
                    count += 1
                    on_line({'type': 'file', 'root': root, 'path': path, 'size': len(data), 'mtime': 1733000000.5,
                             'is_link': False, 'real_path': path, 'format': 'safetensors', 'error': '',
                             'header': {'metadata': {'ss_base_model_version': 'sdxl'}, 'tensor_count': 2,
                                        'tensor_hints': {'lora': 'lora' in path}, 'sig': 'sig' + str(count)}})
            on_line({'type': 'done', 'count': count})
            return 0
        if args[0] == 'hash':
            data = WSL_FILES[args[1]]
            on_line({'type': 'progress', 'done': 5, 'total': len(data)})
            on_line({'type': 'hash', 'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data),
                     'mtime': 1733000000.5})
            return 0
        return 0


def test_wsl_root_scan_hash_and_paths(libs, monkeypatch):
    fake = FakeWsl(monkeypatch)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    assert fake.calls[0] == ('Ubuntu-24.04', ['scan', 'comfyui=/home/u/ComfyUI/models'])
    recs = {r['name']: r for r in lib.files()}
    lora = recs['wsl-lora.safetensors']
    assert lora['key'] == 'wsl:/home/u/ComfyUI/models/loras/wsl-lora.safetensors' and lora['side'] == 'wsl'
    assert lora['rel'] == 'loras/wsl-lora.safetensors' and lora['kind'] == 'lora' and lora['base_model'] == 'SDXL'
    assert lora['folder'] == '/home/u/ComfyUI/models/loras' and lora['tensors'] == 2
    assert recs['ck.safetensors']['kind'] == 'checkpoint'
    hash_and_wait(lib)
    lora = lib.file(lora['key'])
    assert lora['sha256'] == hashlib.sha256(WSL_FILES[lora['path']]).hexdigest() and lora['hash_state'] == 'done'
    assert ('Ubuntu-24.04', ['hash', lora['path']]) in fake.calls
    assert lib.windows_path(lora['key']) == '\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\ComfyUI\\models\\loras\\wsl-lora.safetensors'


def test_wsl_scan_without_done_line_keeps_rows(libs, monkeypatch):
    FakeWsl(monkeypatch)
    root = Root('wsl-comfyui', 'ComfyUI', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    assert len(lib.files()) == 2

    def cut_off(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        on_line({'type': 'error', 'path': '/x', 'message': 'permission denied'})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', cut_off)
    scan_and_wait(lib)
    assert len(lib.files()) == 2
    assert lib.scan_status()['errors']


def test_wsl_missing_distro_is_reported_not_raised(libs, monkeypatch):
    root = Root('wsl-comfyui', 'ComfyUI', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root])
    scan_and_wait(lib)
    assert lib.files() == [] and 'WSL' in lib.scan_status()['errors'][0]
    with pytest.raises(ValueError, match='WSL'):
        lib.add_root('wsl', '/home/u/x')


# ---- roots and settings

def test_add_and_remove_roots(libs, models, tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    r = lib.add_root('win', str(other))
    assert r.id == 'custom-1' and r.kind == 'custom' and r.detected is False and r.enabled and r.label == 'other'
    assert lib.add_root('win', str(tmp_path / 'other2') if (tmp_path / 'other2').mkdir() is None else '', 'Mine').id \
        == 'custom-2'
    with pytest.raises(ValueError, match='already'):
        lib.add_root('win', str(other))
    with pytest.raises(ValueError, match='does not exist'):
        lib.add_root('win', str(tmp_path / 'nowhere'))
    with pytest.raises(ValueError):
        lib.add_root('win', '  ')
    saved = json.loads((tmp_path / 'data' / 'settings.json').read_text())
    assert [x['id'] for x in saved['roots']] == ['win-llm', 'custom-1', 'custom-2']
    assert saved['roots'][2]['label'] == 'Mine'
    lib.remove_root('win-llm')
    assert [x.id for x in lib.roots()] == ['custom-1', 'custom-2']
    assert lib.files() == []
    assert (models / 'loras' / 'face.safetensors').exists()  # only rows were forgotten
    assert lib._index.count() == 0


def test_add_wsl_root_checks_the_folder_through_unc(libs, monkeypatch, tmp_path):
    lib = libs([], wsl_distro='Ubuntu-24.04')
    monkeypatch.setattr(service.os.path, 'isdir', lambda p: p == '\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\m')
    r = lib.add_root('wsl', '/home/u/m/')
    assert r.side == 'wsl' and r.path == '/home/u/m' and r.label == 'm (WSL)'
    with pytest.raises(ValueError, match='does not exist'):
        lib.add_root('wsl', '/home/u/none')
    with pytest.raises(ValueError, match='inside WSL'):
        lib.add_root('wsl', 'relative/path')


def test_save_settings_persists(libs, tmp_path):
    lib = libs([])
    s = lib.settings()
    s.dark, s.hash_auto, s.civitai_auto = False, False, True
    lib.save_settings(s)
    saved = json.loads((tmp_path / 'data' / 'settings.json').read_text())
    assert saved['dark'] is False and saved['civitai_auto'] is True
    lib2 = Library(data_dir=tmp_path / 'data')  # reads the file
    try:
        assert lib2.settings().civitai_auto is True and lib2.settings().dark is False
    finally:
        lib2.close()


def test_first_start_detects_roots_saves_and_scans(tmp_path, make_st, monkeypatch):
    models = tmp_path / 'detected'
    make_st(models / 'a.safetensors')
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [win_root(models)])
    lib = Library(data_dir=tmp_path / 'data')
    try:
        lib._init_thread.join(10)
        wait_until(lambda: not lib.scan_status()['running'] and lib.scan_status()['finished_at'])
        wait_until(lambda: len(lib.files()) == 1)
        saved = json.loads((tmp_path / 'data' / 'settings.json').read_text())
        assert [r['id'] for r in saved['roots']] == ['win-llm']
        assert lib.detect_roots() == []  # already listed: detection offers only folders that are new
    finally:
        lib.close()


def test_open_folder_and_windows_path(libs, models, monkeypatch):
    opened = []
    monkeypatch.setattr(service.subprocess, 'Popen', lambda cmd, **k: opened.append(cmd))
    monkeypatch.setattr(service.sys, 'platform', 'win32')
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    key = [r['key'] for r in lib.files() if r['name'] == 'face.safetensors'][0]
    path = str(models / 'loras' / 'face.safetensors')
    assert lib.windows_path(key) == path
    lib.open_folder(key)
    assert opened == [['explorer.exe', '/select,' + path]]
    with pytest.raises(ValueError):
        lib.open_folder('win:nope')


def test_the_library_never_writes_into_model_folders(libs, models):
    before = sorted(str(p.relative_to(models)) for p in models.rglob('*'))
    mtimes = {p: p.stat().st_mtime for p in models.rglob('*') if p.is_file()}
    lib = libs([win_root(models)], hash_auto=True)
    scan_and_wait(lib)
    wait_until(lambda: lib.totals()['hashed'] == 4)
    lib.close()
    assert sorted(str(p.relative_to(models)) for p in models.rglob('*')) == before
    assert {p: p.stat().st_mtime for p in models.rglob('*') if p.is_file()} == mtimes


def test_scan_reuses_headers_of_unchanged_files(libs, models, monkeypatch):
    lib = libs([win_root(models)])
    scan_and_wait(lib)
    calls = []
    real = scan.headers.inspect_file
    monkeypatch.setattr(scan.headers, 'inspect_file', lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    scan_and_wait(lib)
    assert [c for c in calls if not c.endswith('bad.safetensors')] == []  # only the damaged file is read again
    assert len(lib.files()) == 4


# ---- review fixes: overlapping roots, cancel, distro list

# ---- the WSL distro is fixed for the life of the process

def test_the_distro_is_resolved_once_at_start(libs, monkeypatch):
    FakeWsl(monkeypatch)
    picks = []

    def pick(settings, cancel=None):
        picks.append(1)
        return 'Ubuntu-24.04'

    monkeypatch.setattr(Library, '_auto_distro', staticmethod(pick))
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root])
    scan_and_wait(lib)
    hash_and_wait(lib)
    scan_and_wait(lib)
    assert len(picks) == 1 and lib.active_distro() == 'Ubuntu-24.04'
    assert lib._index.get_meta('wsl_distro') == 'Ubuntu-24.04'
    assert lib.windows_path(lib.files()[0]['key']).startswith('\\\\wsl.localhost\\Ubuntu-24.04\\')


def test_an_explicit_distro_is_used_without_looking_for_one(libs, monkeypatch):
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda s, cancel=None: pytest.fail('auto-detect must not run')))
    lib = libs([], wsl_distro='Debian')
    wait_until(lambda: lib.active_distro() == 'Debian')


def _seed_two_sides(tmp_path, models, distro):
    """A data folder whose index holds WSL rows (scanned in `distro`) and Windows rows."""
    lib = Library(Settings(roots=[Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models',
                                       'comfyui'), win_root(models)], hash_auto=False, wsl_distro=distro),
                  data_dir=tmp_path / 'data')
    scan_and_wait(lib)
    hash_and_wait(lib)
    lib.close()


def test_wsl_rows_are_dropped_at_start_when_the_stored_distro_differs(tmp_path, models, monkeypatch):
    fake = FakeWsl(monkeypatch)
    _seed_two_sides(tmp_path, models, 'Ubuntu-24.04')
    lib = Library(Settings(roots=[Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models',
                                       'comfyui'), win_root(models)], hash_auto=False, wsl_distro='Debian'),
                  data_dir=tmp_path / 'data')
    try:
        wait_until(lambda: lib.active_distro() == 'Debian')
        assert [r for r in lib.files() if r['side'] == 'wsl'] == []  # rows only; nothing was scanned yet
        assert len([r for r in lib.files() if r['side'] == 'win']) == 4
        assert lib._index.get_meta('wsl_distro') == 'Debian'
        n = len(fake.calls)
        scan_and_wait(lib)
        assert fake.calls[n][0] == 'Debian'
        assert all(r['hash_state'] == 'none' for r in lib.files() if r['side'] == 'wsl')
    finally:
        lib.close()


def test_wsl_rows_are_kept_at_start_when_the_stored_distro_is_the_same(tmp_path, models, monkeypatch):
    FakeWsl(monkeypatch)
    _seed_two_sides(tmp_path, models, 'Ubuntu-24.04')
    lib = Library(Settings(roots=[Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models',
                                       'comfyui'), win_root(models)], hash_auto=False, wsl_distro='Ubuntu-24.04'),
                  data_dir=tmp_path / 'data')
    try:
        wait_until(lambda: lib.active_distro() == 'Ubuntu-24.04')
        wsl_rows = [r for r in lib.files() if r['side'] == 'wsl']
        assert len(wsl_rows) == 2 and all(r['hash_state'] == 'done' for r in wsl_rows)
    finally:
        lib.close()


def test_no_distro_drops_nothing(tmp_path, models, monkeypatch):
    FakeWsl(monkeypatch)
    _seed_two_sides(tmp_path, models, 'Ubuntu-24.04')
    lib = Library(Settings(roots=[Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models',
                                       'comfyui'), win_root(models)], hash_auto=False), data_dir=tmp_path / 'data')
    try:
        lib._ready.wait(10)
        assert lib.active_distro() == '' and len([r for r in lib.files() if r['side'] == 'wsl']) == 2
        assert lib._index.get_meta('wsl_distro') == 'Ubuntu-24.04'
    finally:
        lib.close()


def test_a_wsl_job_waits_for_startup_but_windows_work_does_not(libs, models, monkeypatch):
    fake = FakeWsl(monkeypatch)
    gate = threading.Event()

    def slow_pick(settings, cancel=None):
        gate.wait(10)
        return 'Ubuntu-24.04'

    monkeypatch.setattr(Library, '_auto_distro', staticmethod(slow_pick))
    lib = libs([win_root(models), Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models',
                                       'comfyui')])
    lib.rescan()
    wait_until(lambda: len([r for r in lib.files() if r['side'] == 'win']) == 4)  # Windows roots went ahead
    time.sleep(0.2)
    assert lib.scan_status()['running'] and fake.calls == []  # the WSL root waits for the distro
    with pytest.raises(AssertionError):
        wait_until(lambda: lib.active_distro(), timeout=0.2)
    gate.set()
    wait_until(lambda: not lib.scan_status()['running'])
    assert fake.calls[0][0] == 'Ubuntu-24.04' and len([r for r in lib.files() if r['side'] == 'wsl']) == 2


def test_add_wsl_root_waits_for_startup(libs, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda s, cancel=None: (gate.wait(10), 'Ubuntu-24.04')[1]))
    monkeypatch.setattr(service.os.path, 'isdir', lambda p: p == '\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\m')
    lib = libs([])
    out = {}
    t = threading.Thread(target=lambda: out.update(root=lib.add_root('wsl', '/home/u/m')))
    t.start()
    time.sleep(0.3)
    assert t.is_alive()
    gate.set()
    t.join(10)
    assert out['root'].path == '/home/u/m'


def test_saving_a_new_distro_changes_settings_json_only(libs, models, monkeypatch, tmp_path):
    fake = FakeWsl(monkeypatch)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root, win_root(models)], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    hash_and_wait(lib)
    before = [(r['key'], r['sha256'], r['hash_state']) for r in lib.files()]
    live = lib.settings()
    lib.save_settings(dataclasses.replace(live, wsl_distro='Debian'))
    assert json.loads((tmp_path / 'data' / 'settings.json').read_text())['wsl_distro'] == 'Debian'
    assert lib.active_distro() == 'Ubuntu-24.04' and lib.distro_restart_needed() is True
    assert [(r['key'], r['sha256'], r['hash_state']) for r in lib.files()] == before
    assert lib._index.get_meta('wsl_distro') == 'Ubuntu-24.04'
    # other saves keep the pending choice, and jobs go on using the distro in use
    s = lib.settings()
    s.civitai_auto = True
    lib.save_settings(s)
    assert json.loads((tmp_path / 'data' / 'settings.json').read_text())['wsl_distro'] == 'Debian'
    scan_and_wait(lib)
    assert {c[0] for c in fake.calls} == {'Ubuntu-24.04'}
    assert [(r['key'], r['sha256'], r['hash_state']) for r in lib.files()] == before
    # saving the old value again clears the need to restart
    lib.save_settings(dataclasses.replace(lib.settings(), wsl_distro='Ubuntu-24.04'))
    assert lib.distro_restart_needed() is False


def test_overlapping_roots_are_refused(libs, tmp_path, monkeypatch):
    parent = tmp_path / 'models'
    child = parent / 'loras'
    sibling = tmp_path / 'models2'  # same prefix, not inside
    for d in (child, sibling):
        d.mkdir(parents=True)
    lib = libs([Root('win-llm', 'LLM models', 'win', str(parent), 'llm')])
    with pytest.raises(ValueError, match='inside LLM models, which is already scanned'):
        lib.add_root('win', str(child))
    with pytest.raises(ValueError, match='already in the list'):
        lib.add_root('win', str(parent) + os.sep)  # the same folder, with a trailing separator
    assert lib.add_root('win', str(sibling)).path == str(sibling)
    lib2 = libs([Root('win-x', 'Child root', 'win', str(child), 'custom')])
    with pytest.raises(ValueError, match='contains Child root, which is already scanned'):
        lib2.add_root('win', str(parent))
    assert len(lib2.roots()) == 1


@pytest.mark.skipif(not IS_WIN, reason='case-insensitive file system')
def test_the_same_folder_in_another_case_is_refused(libs, tmp_path):
    parent = tmp_path / 'models'
    parent.mkdir()
    lib = libs([Root('win-llm', 'LLM models', 'win', str(parent), 'llm')])
    with pytest.raises(ValueError, match='already in the list'):
        lib.add_root('win', str(parent).upper())


def test_overlapping_wsl_roots_are_refused_and_other_side_is_free(libs, tmp_path, monkeypatch):
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    monkeypatch.setattr(service.os.path, 'isdir', lambda p: True)
    with pytest.raises(ValueError, match=r'inside ComfyUI models \(WSL\), which is already scanned'):
        lib.add_root('wsl', '/home/u/ComfyUI/models/loras/')
    with pytest.raises(ValueError, match='contains ComfyUI models'):
        lib.add_root('wsl', '/home/u/ComfyUI')
    assert lib.add_root('wsl', '/home/u/ComfyUI/models2').path == '/home/u/ComfyUI/models2'
    assert lib.add_root('win', str(tmp_path)).side == 'win'  # a Windows folder is never "inside" a WSL one


def test_detection_skips_roots_that_overlap(libs, tmp_path, monkeypatch):
    parent = tmp_path / 'p'
    (parent / 'sub').mkdir(parents=True)
    other = tmp_path / 'o'
    other.mkdir()
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [
        win_root(parent, 'a', label='Parent'), win_root(parent / 'sub', 'b', label='Sub'),
        win_root(other, 'c', label='Other')])
    far = tmp_path / 'far'
    far.mkdir()
    lib = libs([win_root(far, 'z')])  # a root exists, so no first-start detection runs
    assert [r.id for r in lib.detect_roots()] == ['a', 'c']
    lib2 = libs([win_root(other, 'x')])
    assert [r.id for r in lib2.detect_roots()] == ['a']


def test_cancel_scan_stops_it_and_keeps_rows(libs, monkeypatch):
    FakeWsl(monkeypatch)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    assert len(lib.files()) == 2
    started = threading.Event()

    def hang(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        started.set()
        assert cancel is not None and cancel.wait(10)
        return -1

    monkeypatch.setattr(wsl, 'run_agent', hang)
    lib.cancel_scan()  # nothing running: no effect on the next scan
    lib.rescan()
    assert started.wait(10)
    lib.cancel_scan()
    wait_until(lambda: not lib.scan_status()['running'])
    assert len(lib.files()) == 2  # incomplete scan: the old rows stay


def test_wsl_distros_never_blocks_and_refreshes_in_the_background(libs, monkeypatch):
    release = threading.Event()
    calls = []

    def slow():
        calls.append(1)
        release.wait(10)
        return ['Ubuntu-24.04', 'Debian']

    monkeypatch.setattr(Library, '_list_distros', staticmethod(slow))
    lib = libs([])
    t0 = time.time()
    assert lib.wsl_distros() == [] and time.time() - t0 < 1  # the first fill is still running
    release.set()
    wait_until(lambda: lib.wsl_distros() == ['Ubuntu-24.04', 'Debian'])
    n = len(calls)
    assert lib.wsl_distros() == ['Ubuntu-24.04', 'Debian'] and len(calls) == n  # fresh: no new call
    release.clear()
    at, names = lib._distros_cache
    lib._distros_cache = (at - service.DISTROS_MAX_AGE - 1, names)
    assert lib.wsl_distros() == ['Ubuntu-24.04', 'Debian']  # old list returned at once
    wait_until(lambda: len(calls) == n + 1)
    release.set()


# ---- third review: bounded startup, shutdown, detection, settings writes

WSL_ROOT = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')


def test_discovery_runs_get_an_idle_timeout_and_stop_on_cancel(monkeypatch):
    seen = []

    def fake_run(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        seen.append((distro, args[0], idle_timeout, cancel))
        return 0

    monkeypatch.setattr(wsl, 'distros', lambda *a, **k: ['A', 'B'])
    monkeypatch.setattr(wsl, 'run_agent', fake_run)
    stop = threading.Event()
    assert sources.pick_distro(Settings(), stop) == 'A'
    assert seen and all(t[2] == sources.DISCOVERY_IDLE and t[3] is stop for t in seen)
    stop.set()
    seen.clear()
    assert sources.pick_distro(Settings(), stop) == '' and seen == []  # cancelled: nothing is started


def test_a_hung_discovery_times_out_and_wsl_reports_it(libs, monkeypatch):
    monkeypatch.setattr(service, 'DISCOVERY_TIMEOUT', 0.3)
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda s, cancel=None: (cancel.wait(20), '')[1]))
    lib = libs([WSL_ROOT])
    assert lib._ready.wait(10)  # the startup ended by itself
    assert lib.active_distro() == ''
    scan_and_wait(lib)
    assert 'WSL did not answer' in lib.scan_status()['errors'][0]
    with pytest.raises(ValueError, match='WSL did not answer'):
        lib.add_root('wsl', '/home/u/x')


def test_a_wsl_row_dropped_during_startup_is_skipped_by_the_hash_worker(tmp_path, monkeypatch):
    from rulz_model_library.index import Index
    index = Index(tmp_path / 'i.sqlite')
    path = '/home/u/ComfyUI/models/loras/wsl-lora.safetensors'
    index.upsert_file({'key': 'wsl:' + path, 'side': 'wsl', 'path': path, 'name': 'wsl-lora.safetensors',
                       'folder': '/x', 'root_id': 'r', 'root_label': 'R', 'rel': 'a', 'size': 5, 'mtime': 1.0,
                       'format': 'safetensors', 'kind': 'lora', 'real_path': path}, 1)
    gate = threading.Event()
    calls = []
    monkeypatch.setattr(wsl, 'run_agent', lambda *a, **k: calls.append(a) or 0)

    def distro():
        gate.wait(10)
        return 'Debian'

    q = hashing.HashQueue(index, distro)
    q.start(['wsl:' + path])
    time.sleep(0.2)
    assert q.status()['running'] and q.status()['current'] == 'wsl:' + path
    index.delete_side('wsl')  # what the startup sync does
    gate.set()
    wait_until(lambda: not q.status()['running'])
    assert calls == [] and q.status()['errors'] == []
    q.close()
    index.close()


def test_close_during_startup_aborts_waiters_and_skips_the_sync(tmp_path, monkeypatch):
    from rulz_model_library.index import Index
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda s, cancel=None: (cancel.wait(20), 'Ubuntu')[1]))
    lib = Library(Settings(roots=[WSL_ROOT], hash_auto=False), data_dir=tmp_path / 'data')
    out = {}

    def add():
        try:
            lib.add_root('wsl', '/home/u/x')
        except ValueError as e:
            out['err'] = str(e)

    t = threading.Thread(target=add)
    t.start()
    time.sleep(0.3)
    assert t.is_alive()
    t0 = time.time()
    lib.close()
    t.join(10)
    assert not t.is_alive() and 'WSL' in out['err'] and time.time() - t0 < 8
    assert not lib._startup_thread.is_alive()
    ix = Index(tmp_path / 'data' / 'index.sqlite')
    assert ix.get_meta('wsl_distro') is None  # startup did not sync after the close
    ix.close()


def test_detect_roots_without_a_distro_asks_for_windows_folders_only(libs, monkeypatch):
    asked = []
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: asked.append((wsl, s.wsl_distro)) or [])
    lib = libs([win_root('C:/x')])
    lib.detect_roots()
    assert asked == [(False, '')]
    lib.set_wsl_distro('Pending')  # saved for the next start: must not be used for detection
    lib.detect_roots()
    assert asked[-1][0] is False
    lib2 = libs([win_root('C:/y')], wsl_distro='Ubuntu-24.04')
    wait_until(lambda: lib2.active_distro() == 'Ubuntu-24.04')
    lib2.save_settings(dataclasses.replace(lib2.settings(), wsl_distro='Later'))
    lib2.detect_roots()
    assert asked[-1] == (True, 'Ubuntu-24.04')


def test_a_failed_write_leaves_the_old_settings_in_place(libs, monkeypatch):
    lib = libs([])
    old = lib.settings()

    def boom(s, d):
        raise OSError('disk full')

    monkeypatch.setattr(service.config, 'save_settings', boom)
    with pytest.raises(OSError):
        lib.save_settings(dataclasses.replace(old, civitai_auto=True))
    with pytest.raises(OSError):
        lib.set_wsl_distro('Debian')
    assert lib.settings() is old and old.civitai_auto is False and old.wsl_distro == ''


def test_field_updates_apply_to_the_current_settings(libs, tmp_path):
    lib = libs([win_root('C:/x', 'a'), win_root('C:/y', 'b')])
    lib.update_settings(civitai_auto=True)
    lib.set_wsl_distro('Debian')  # does not undo the change before it
    lib.set_root_enabled('b', False)
    saved = json.loads((tmp_path / 'data' / 'settings.json').read_text())
    assert saved['civitai_auto'] is True and saved['wsl_distro'] == 'Debian'
    assert [(r['id'], r['enabled']) for r in saved['roots']] == [('a', True), ('b', False)]
    with pytest.raises(ValueError):
        lib.update_settings(nonsense=1)
    assert lib.add_detected_roots([win_root('C:/x/sub', 'c'), win_root('C:/z', 'd')]) == 1  # 'c' overlaps 'a'
    assert [r.id for r in lib.roots()] == ['a', 'b', 'd']


def test_windows_path_does_not_block_and_refetches_after_startup(tmp_path, models, monkeypatch):
    FakeWsl(monkeypatch)
    _seed_two_sides(tmp_path, models, 'Ubuntu-24.04')
    gate = threading.Event()
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda s, cancel=None: (gate.wait(20), 'Debian')[1]))
    lib = Library(Settings(roots=[WSL_ROOT], hash_auto=False), data_dir=tmp_path / 'data')
    try:
        key = [r['key'] for r in lib.files() if r['side'] == 'wsl'][0]
        t0 = time.time()
        p = lib.windows_path(key)  # startup is not ready: the stored distro is used after about a second
        assert 0.8 < time.time() - t0 < 5 and p.startswith('\\\\wsl.localhost\\Ubuntu-24.04\\')
        gate.set()  # Debian: the startup drops the Ubuntu rows
        wait_until(lambda: lib.active_distro() == 'Debian')
        with pytest.raises(ValueError, match='not in the library'):
            lib.windows_path(key)
    finally:
        gate.set()
        lib.close()
