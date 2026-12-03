"""The Library facade end to end on fake model files in tmp_path (Windows side real, WSL side through a fake agent)."""
import hashlib
import json
import threading
import time

import pytest

from rulz_model_library import civitai, hashing, scan, service, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library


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
    monkeypatch.setattr(sources, 'detect_roots', lambda s: [])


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
    assert face['kind'] == 'lora' and face['base_model'] == 'flux2_klein_9b' and face['format'] == 'safetensors'
    assert face['rel'] == 'loras/face.safetensors' and face['side'] == 'win' and face['tensors'] == 1
    assert face['meta']['ss_seed'] == '1' and face['header_ok'] is True and face['error'] == ''
    assert face['key'] == 'win:' + face['path'] and face['root_label'] == 'Test models'
    assert face['sha256'] is None and face['hash_state'] == 'none' and face['actions_allowed'] is False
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
    assert [r['name'] for r in lib.files(base_model='flux2_klein_9b')] == ['face.safetensors']
    assert [r['name'] for r in lib.files(search='SDXL')] == ['sdxl.safetensors']
    assert [r['name'] for r in lib.files(search='loras face')] == ['face.safetensors']
    assert [r['name'] for r in lib.files(flag='damaged?')] == ['bad.safetensors']
    assert lib.files(root_id='other') == [] and lib.files(linked_only=True) == []
    f = lib.facets()
    assert f['kinds']['lora'] == 1 and f['kinds']['llm'] == 1 and f['roots'] == {'win-llm': 4}
    assert f['base_models']['flux2_klein_9b'] == 1 and f['flags'] == {'damaged?': 1}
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
    assert lora['rel'] == 'loras/wsl-lora.safetensors' and lora['kind'] == 'lora' and lora['base_model'] == 'sdxl'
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
    monkeypatch.setattr(sources, 'pick_distro', lambda s: '')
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
    monkeypatch.setattr(sources, 'detect_roots', lambda s: [win_root(models)])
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


# ---- review fixes: distro, overlapping roots, cancel, distro list

def test_changing_the_distro_drops_wsl_rows_and_their_hashes(libs, models, monkeypatch):
    fake = FakeWsl(monkeypatch)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root, win_root(models)], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    hash_and_wait(lib)
    wsl_keys = [r['key'] for r in lib.files() if r['side'] == 'wsl']
    assert len(wsl_keys) == 2 and all(lib.file(k)['hash_state'] == 'done' for k in wsl_keys)
    win_before = len([r for r in lib.files() if r['side'] == 'win'])
    s = lib.settings()
    s.wsl_distro = 'Debian'  # edited in place, like the settings tab does
    lib.save_settings(s)
    assert len([r for r in lib.files() if r['side'] == 'win']) == win_before
    wait_until(lambda: not lib.scan_status()['running'])  # the change started a rescan of the roots by itself
    assert fake.calls[-1][0] == 'Debian'
    again = [lib.file(k) for k in wsl_keys]  # rebuilt for Debian: nothing is reused from the old distro
    assert all(r and r['sha256'] is None and r['hash_state'] == 'none' for r in again)
    # the same distro again changes nothing
    n = len(fake.calls)
    lib.save_settings(lib.settings())
    assert len([r for r in lib.files() if r['side'] == 'wsl']) == 2 and len(fake.calls) == n


def test_auto_detected_distro_change_is_noticed_when_a_scan_starts(libs, monkeypatch):
    FakeWsl(monkeypatch)
    picked = {'name': 'Ubuntu-24.04'}
    monkeypatch.setattr(sources, 'pick_distro', lambda s: picked['name'])
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root])
    scan_and_wait(lib)
    key = lib.files()[0]['key']
    hash_and_wait(lib)
    assert lib.file(key)['hash_state'] == 'done'
    picked['name'] = 'Debian'
    lib._distro_cache = None
    lib._index.set_hash_error('wsl', lib.file(key)['real_path'], 'marker')  # a row that must not survive
    scan_and_wait(lib)
    row = lib.file(key)
    assert row['hash_state'] == 'none' and row['sha256'] is None and row['hash_error'] == ''



def test_a_running_scan_is_cancelled_by_a_distro_change_and_nothing_old_is_written(libs, monkeypatch):
    """The first distro change used to deadlock: save_settings held the service lock while it waited for SQLite's
    write lock, which the scan held while its emit waited for the service lock."""
    started = threading.Event()
    seen = []

    def scan_agent(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        seen.append(distro)
        if args[0] != 'scan':
            return 0
        path, data = next(iter(WSL_FILES.items()))
        on_line({'type': 'file', 'root': '/home/u/ComfyUI/models', 'path': path, 'size': len(data), 'mtime': 1.0,
                 'is_link': False, 'real_path': path, 'format': 'safetensors', 'error': '', 'header': None})
        if distro == 'Ubuntu-24.04':  # the old distro's scan: an uncommitted row, then waits to be cancelled
            started.set()
            assert cancel is not None and cancel.wait(10)
            return -1
        on_line({'type': 'done', 'count': 1})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', scan_agent)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    lib.rescan()
    assert started.wait(10)
    s = lib.settings()
    s.wsl_distro = 'Debian'  # edited in place, like the settings tab does
    t0 = time.time()
    lib.save_settings(s)
    assert time.time() - t0 < 10
    wait_until(lambda: not lib.scan_status()['running'])
    assert seen[-1] == 'Debian' and lib._index.get_meta('wsl_distro') == 'Debian'
    assert len(lib.files()) == 1 and lib.settings().wsl_distro == 'Debian'


def test_a_scan_that_picked_the_old_distro_cannot_store_it_after_the_change(libs, monkeypatch):
    """A scan that is still looking up the distro (auto) when the user saves another one must not sync the
    index back to the old one afterwards."""
    gate = threading.Event()
    picked = threading.Event()
    seen = []

    def slow_pick(settings):
        picked.set()
        gate.wait(10)
        return 'Ubuntu-24.04'

    def agent(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        seen.append(distro)
        on_line({'type': 'done', 'count': 0})
        return 0

    monkeypatch.setattr(sources, 'pick_distro', slow_pick)
    monkeypatch.setattr(wsl, 'run_agent', agent)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root])
    lib._index.set_meta('wsl_distro', 'Ubuntu-24.04')
    lib.rescan()
    assert picked.wait(10)
    s = lib.settings()
    s.wsl_distro = 'Debian'
    saver = threading.Thread(target=lib.save_settings, args=(s,))
    saver.start()
    time.sleep(0.3)
    assert saver.is_alive()  # it waits for the scan, which waits for the lookup
    gate.set()
    saver.join(20)
    assert not saver.is_alive()
    wait_until(lambda: not lib.scan_status()['running'])
    assert lib._index.get_meta('wsl_distro') == 'Debian'
    assert seen[-1] == 'Debian'


def test_a_distro_change_that_cannot_stop_the_scan_is_refused(libs, monkeypatch):
    monkeypatch.setattr(service, 'DISTRO_CHANGE_WAIT', 0.4)
    release = threading.Event()
    started = threading.Event()

    def stubborn(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        started.set()
        release.wait(10)  # ignores cancel
        return -1

    monkeypatch.setattr(wsl, 'run_agent', stubborn)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    lib._index.set_meta('wsl_distro', 'Ubuntu-24.04')
    lib.rescan()
    assert started.wait(10)
    s = lib.settings()
    s.wsl_distro = 'Debian'
    with pytest.raises(ValueError, match='Could not change the distro while a scan is running; try again'):
        lib.save_settings(s)
    assert lib.settings().wsl_distro == 'Ubuntu-24.04'  # the live object is put back
    assert lib._index.get_meta('wsl_distro') == 'Ubuntu-24.04'
    release.set()
    wait_until(lambda: not lib.scan_status()['running'])
    assert lib._changing is False
    lib.rescan()  # scans work again
    wait_until(lambda: not lib.scan_status()['running'])


def test_no_scan_or_hash_starts_during_a_distro_change(libs, monkeypatch):
    FakeWsl(monkeypatch)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    lib._changing = True
    lib.rescan()
    assert lib.scan_status()['running'] is False
    lib.start_hashing()
    assert lib.hash_status()['running'] is False and lib.hash_status()['queue'] == 0


def test_a_hash_made_before_a_distro_change_is_dropped_even_a_to_b_to_a(tmp_path, monkeypatch):
    """The string compare passes after A -> B -> A: the generation does not."""
    from rulz_model_library.index import Index
    index = Index(tmp_path / 'i.sqlite')
    path = '/home/u/ComfyUI/models/loras/wsl-lora.safetensors'
    index.upsert_file({'key': 'wsl:' + path, 'side': 'wsl', 'path': path, 'name': 'wsl-lora.safetensors',
                       'folder': '/x', 'root_id': 'r', 'root_label': 'R', 'rel': 'a', 'size': 5, 'mtime': 1.0,
                       'format': 'safetensors', 'kind': 'lora', 'real_path': path}, 1)
    gen = {'n': 0}

    def agent(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        gen['n'] += 2  # A -> B -> A while the helper works
        on_line({'type': 'hash', 'sha256': 'ab' * 32, 'size': 5, 'mtime': 1.0})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', agent)
    q = hashing.HashQueue(index, lambda: 'A', gen=lambda: gen['n'])
    q.start(['wsl:' + path])
    wait_until(lambda: not q.status()['running'])
    row = index.get('wsl:' + path)
    assert row['sha256'] is None and row['hash_state'] == 'none'
    # without a change in between, the same job stores its hash
    monkeypatch.setattr(wsl, 'run_agent', lambda *a, **k: (a[2]({'type': 'hash', 'sha256': 'cd' * 32, 'size': 5,
                                                                   'mtime': 1.0}), 0)[1])
    q.start(['wsl:' + path])
    wait_until(lambda: not q.status()['running'])
    assert index.get('wsl:' + path)['sha256'] == 'cd' * 32
    q.close()
    index.close()


def test_a_distro_change_cancels_the_hash_queue(libs, monkeypatch):
    started = threading.Event()
    seen = []

    def agent(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None):
        seen.append((distro, args[0]))
        if args[0] == 'scan':
            return FakeWsl.run_agent(fake, distro, args, on_line, cancel)
        started.set()
        assert cancel is not None and cancel.wait(10)  # a hash that only ends when it is cancelled
        return -1

    fake = FakeWsl(monkeypatch)
    monkeypatch.setattr(wsl, 'run_agent', agent)
    root = Root('wsl-comfyui', 'ComfyUI models (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')
    lib = libs([root], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    lib.start_hashing()
    assert started.wait(10)
    s = lib.settings()
    s.wsl_distro = 'Debian'
    lib.save_settings(s)
    assert lib.hash_status()['running'] is False and lib.hash_status()['queue'] == 0
    wait_until(lambda: not lib.scan_status()['running'])
    assert all(r['sha256'] is None for r in lib._index.all_files())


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
        lib.add_root('win', str(parent).upper())
    assert lib.add_root('win', str(sibling)).path == str(sibling)
    lib2 = libs([Root('win-x', 'Child root', 'win', str(child), 'custom')])
    with pytest.raises(ValueError, match='contains Child root, which is already scanned'):
        lib2.add_root('win', str(parent))
    assert len(lib2.roots()) == 1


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
    monkeypatch.setattr(sources, 'detect_roots', lambda s: [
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
