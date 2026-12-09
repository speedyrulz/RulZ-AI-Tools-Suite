import json
import threading
from pathlib import Path

from rulz_model_library import config, hostcheck, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index


# ---- config

def test_data_dir_uses_env(tmp_path):
    assert config.data_dir() == tmp_path / 'ml-home'


def test_settings_round_trip_and_atomic(tmp_path):
    folder = tmp_path / 'data'
    s = Settings(port=9000, dark=False, hash_auto=False, wsl_distro='Debian',
                 roots=[Root('wsl-comfyui', 'ComfyUI', 'wsl', '/home/u/ComfyUI/models', 'comfyui'),
                        Root('custom-1', 'Mine', 'win', 'D:\\m', 'custom', enabled=False, detected=False)])
    config.save_settings(s, folder)
    assert not list(folder.glob('*.tmp'))
    back = config.load_settings(folder)
    assert back == s


def test_settings_wrong_types_fall_back(tmp_path):
    folder = tmp_path / 'data'
    folder.mkdir()
    (folder / 'settings.json').write_text(json.dumps({
        'port': 'abc', 'dark': 'yes', 'host': 5, 'hash_auto': False, 'unknown': 1,
        'roots': [{'id': 'a', 'side': 'win', 'path': 'C:\\x', 'kind': 'weird'}, {'id': 'b'}, 'junk',
                  {'id': 'a', 'side': 'win', 'path': 'C:\\y'}]}))
    s = config.load_settings(folder)
    assert s.port == 8785 and s.dark is True and s.host == '127.0.0.1' and s.hash_auto is False
    assert [r.id for r in s.roots] == ['a'] and s.roots[0].kind == 'custom' and s.roots[0].label == 'a'


def test_broken_settings_file_is_left_where_it_is(tmp_path):
    """0.2.1: loading never moves a damaged file; it is moved aside only when the user picks a way out on the page."""
    folder = tmp_path / 'data'
    folder.mkdir()
    (folder / 'settings.json').write_text('{not json')
    assert config.load_settings(folder) == Settings()
    assert config.read_settings(folder)[1].state == 'damaged'
    assert not list(folder.glob('settings.json.broken-*'))
    assert (folder / 'settings.json').read_text() == '{not json'


def test_missing_settings_is_default(tmp_path):
    assert config.load_settings(tmp_path / 'none') == Settings()


# ---- hostcheck

def test_hostcheck_env_name(monkeypatch):
    monkeypatch.setenv('RULZ_ML_ALLOWED_HOSTS', 'alias.test, other.test')
    assert hostcheck.extra_hosts_from_env() == frozenset({'alias.test', 'other.test'})
    monkeypatch.setenv('RULZ_ML_ALLOWED_HOSTS', '*')
    assert hostcheck.extra_hosts_from_env() is None
    assert hostcheck.allowed('localhost:8785') and hostcheck.allowed('127.0.0.1:8785') and hostcheck.allowed('[::1]:8785')
    assert not hostcheck.allowed('evil.example.com:8785')


# ---- index

def rec(key='win:C:\\m\\a.safetensors', size=10, mtime=100.0, root_id='r1', **kw):
    base = {'key': key, 'side': 'win', 'path': key[4:], 'name': 'a.safetensors', 'folder': 'C:\\m', 'root_id': root_id,
            'root_label': 'R1', 'rel': 'a.safetensors', 'size': size, 'mtime': mtime, 'format': 'safetensors',
            'kind': 'lora', 'base_model': 'B', 'meta': {'ss_seed': '1'}, 'tensors': 4, 'header_ok': True,
            'error': '', 'is_link': False, 'real_path': key[4:], 'sig': 's', 'hf': None}
    base.update(kw)
    return base


def test_index_upsert_get_and_json(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s = ix.begin_scan(['r1'])
    ix.upsert_file(rec(hf={'repo': 'o/n', 'file': 'f', 'expected_sha256': 'ab'}), s)
    row = ix.get('win:C:\\m\\a.safetensors')
    assert row['meta'] == {'ss_seed': '1'} and row['hf']['repo'] == 'o/n' and row['header_ok'] is True
    assert row['hash_state'] == 'none' and row['sha256'] is None
    ix.close()


def test_hash_goes_stale_when_size_or_mtime_changes(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s1 = ix.begin_scan()
    ix.upsert_file(rec(), s1)
    ix.set_hash('win', 'C:\\m\\a.safetensors', 'f' * 64, 10, 100.0)
    ix.upsert_file(rec(), ix.begin_scan())
    assert ix.get(rec()['key'])['hash_state'] == 'done'
    ix.upsert_file(rec(mtime=200.0), ix.begin_scan())
    row = ix.get(rec()['key'])
    assert row['hash_state'] == 'stale' and row['sha256'] == 'f' * 64
    ix.upsert_file(rec(size=11), ix.begin_scan())
    assert ix.get(rec()['key'])['hash_state'] == 'stale'
    ix.upsert_file(rec(), ix.begin_scan())  # back to what the hash was made at
    assert ix.get(rec()['key'])['hash_state'] == 'done'
    ix.close()


def test_finish_root_drops_unseen_rows_of_that_root_only(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s0 = ix.begin_scan()
    ix.upsert_file(rec(key='win:C:\\m\\a'), s0)
    ix.upsert_file(rec(key='win:C:\\m\\b'), s0)
    ix.upsert_file(rec(key='win:D:\\o\\c', root_id='r2'), s0)
    s1 = ix.begin_scan()
    ix.upsert_file(rec(key='win:C:\\m\\a'), s1)
    assert ix.finish_root('r1', s1) == 1
    assert {r['key'] for r in ix.all_files()} == {'win:C:\\m\\a', 'win:D:\\o\\c'}
    assert ix.delete_root('r2') == 1
    ix.close()


def test_set_hash_covers_links_and_errors(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s = ix.begin_scan()
    ix.upsert_file(rec(key='win:C:\\m\\real', real_path='C:\\m\\real'), s)
    ix.upsert_file(rec(key='win:C:\\m\\link', real_path='C:\\m\\real', is_link=True), s)
    keys = ix.set_hash('win', 'C:\\m\\real', 'a' * 64, 10, 100.0)
    assert sorted(keys) == ['win:C:\\m\\link', 'win:C:\\m\\real']
    assert all(r['sha256'] == 'a' * 64 for r in ix.all_files())
    ix.set_hash_error('win', 'C:\\m\\real', 'boom')
    assert {r['hash_state'] for r in ix.all_files()} == {'error'}
    ix.close()


def test_index_civitai_cache_and_runs(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    ix.put_civitai('a' * 64, {'model': 'M', 'checked_at': 5.0})
    assert ix.get_civitai('a' * 64)['model'] == 'M' and ix.get_civitai('b' * 64) is None
    assert ix.civitai_map()['a' * 64]['checked_at'] == 5.0
    ix.upsert_file(rec(), ix.begin_scan())
    ix.set_runs({rec()['key']: {'run_id': 'r'}})
    assert ix.get(rec()['key'])['run'] == {'run_id': 'r'}
    ix.set_runs({rec()['key']: None})
    assert ix.get(rec()['key'])['run'] is None
    ix.close()


def test_index_is_usable_from_several_threads(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s = ix.begin_scan()
    errors = []

    def work(n):
        try:
            for i in range(50):
                ix.upsert_file(rec(key='win:C:\\m\\t%d_%d' % (n, i)), s)
                ix.all_files()
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and ix.count() == 200
    ix.close()


# ---- sources

def test_detect_roots_reads_launcher_and_llm_settings(tmp_path, monkeypatch):
    appdata = tmp_path / 'appdata'
    trainer = tmp_path / 'RulzTrainer'
    (trainer / 'output').mkdir(parents=True)
    llm = tmp_path / 'llm'
    llm.mkdir()
    (appdata / 'RulZ AI Tools Suite').mkdir(parents=True)
    (appdata / 'RulZ AI Tools Suite' / 'installed.json').write_text(json.dumps({'rulz-trainer': {'dir': str(trainer)}}))
    (appdata / 'RulZ LLM Suite').mkdir()
    (appdata / 'RulZ LLM Suite' / 'settings.json').write_text(json.dumps({'modelsDir': str(llm)}))
    hub = tmp_path / 'hfhome' / 'hub'
    hub.mkdir(parents=True)
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'hfhome'))
    monkeypatch.setattr(wsl, 'distros', lambda *a, **k: [])
    roots = {r.id: r for r in sources.detect_roots(Settings())}
    assert roots['win-trainer'].path == str(trainer / 'output') and roots['win-trainer'].kind == 'trainer'
    assert roots['win-llm'].path == str(llm) and roots['win-llm'].kind == 'llm'
    assert roots['win-hf-cache'].path == str(hub) and roots['win-hf-cache'].kind == 'hf_cache'
    assert all(r.side == 'win' and r.detected for r in roots.values())


def test_detect_roots_wsl_picks_distro_with_comfyui(monkeypatch):
    monkeypatch.setattr(wsl, 'distros', lambda *a, **k: ['Debian', 'Ubuntu-24.04'])

    def fake_run(distro, args, on_line, cancel=None, **kw):
        if distro == 'Ubuntu-24.04':
            if args[0] == 'find-comfyui':
                on_line({'type': 'comfyui', 'path': '/home/u/ComfyUI'})
            if args[0] == 'find-hf-cache':
                on_line({'type': 'hf_cache', 'path': '/home/u/.cache/huggingface/hub'})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', fake_run)
    assert sources.pick_distro(Settings()) == 'Ubuntu-24.04'
    assert sources.pick_distro(Settings(wsl_distro='Debian')) == 'Debian'
    roots = {r.id: r for r in sources.detect_roots(Settings())}
    assert roots['wsl-comfyui'].path == '/home/u/ComfyUI/models' and roots['wsl-comfyui'].side == 'wsl'
    assert roots['wsl-comfyui'].kind == 'comfyui' and roots['wsl-hf-cache'].kind == 'hf_cache'


def test_detect_falls_back_to_default_distro_and_survives_failures(monkeypatch):
    monkeypatch.setattr(wsl, 'distros', lambda *a, **k: ['Debian', 'Other'])
    monkeypatch.setattr(wsl, 'run_agent', lambda *a, **k: 0)
    assert sources.pick_distro(Settings()) == 'Debian'

    def boom(*a, **k):
        raise RuntimeError('wsl exploded')

    monkeypatch.setattr(wsl, 'run_agent', boom)
    assert sources.detect_roots(Settings()) is not None  # no exception: every source is wrapped


def test_detect_never_lists_the_old_comfyui_install(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, 'FORBIDDEN', (str(tmp_path / 'blocked').lower(),))
    (tmp_path / 'blocked' / 'x').mkdir(parents=True)
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'blocked' / 'x'))
    monkeypatch.setattr(wsl, 'distros', lambda *a, **k: [])
    assert not [r for r in sources.detect_roots(Settings()) if r.kind == 'hf_cache']


def test_forbidden_accepts_the_host_separator_and_the_backslash(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, 'FORBIDDEN', (str(tmp_path / 'blocked').lower(), 'c:\\ai\\comfyui'))
    assert sources._forbidden(str(tmp_path / 'blocked'))
    assert sources._forbidden(str(tmp_path / 'blocked' / 'x'))  # below it, with the separator of this host
    assert sources._forbidden(str(tmp_path / 'BLOCKED' / 'x' / 'y'))
    assert not sources._forbidden(str(tmp_path / 'blocked2'))  # same prefix, not inside
    assert not sources._forbidden(str(tmp_path / 'other'))
    assert sources._forbidden('C:\\AI\\ComfyUI\\models')  # the old rule: a backslash below the folder
    assert not sources._forbidden('C:\\AI\\ComfyUI2')


def test_hf_cache_dedup(tmp_path, monkeypatch):
    hub = tmp_path / 'h'
    hub.mkdir()
    monkeypatch.setenv('HF_HUB_CACHE', str(hub))
    monkeypatch.setenv('HUGGINGFACE_HUB_CACHE', str(hub))
    assert len([r for r in sources._win_hf_roots() if r.path == str(hub)]) == 1


def test_set_hash_leaves_rows_a_scan_has_moved_on(tmp_path):
    """A hash made at an older size or mtime must not overwrite what a newer scan recorded."""
    ix = Index(tmp_path / 'i.sqlite')
    s = ix.begin_scan()
    ix.upsert_file(rec(key='win:C:\\m\\real', real_path='C:\\m\\real'), s)
    ix.upsert_file(rec(key='win:C:\\m\\link', real_path='C:\\m\\real', is_link=True, size=11, mtime=100.0), s)
    # the file changed after the hash was started: the rows of the new stat are not touched
    keys = ix.set_hash('win', 'C:\\m\\real', 'a' * 64, 10, 100.0004)  # inside the 1e-3 tolerance
    assert keys == ['win:C:\\m\\real']
    real, link = ix.get('win:C:\\m\\real'), ix.get('win:C:\\m\\link')
    assert real['hash_state'] == 'done' and real['size'] == 10 and real['mtime'] == 100.0
    assert link['sha256'] is None and link['hash_state'] == 'none' and link['size'] == 11
    # scan records a newer mtime, then the old hash arrives: nothing changes
    ix.upsert_file(rec(key='win:C:\\m\\real', real_path='C:\\m\\real', mtime=250.0), ix.begin_scan())
    assert ix.get('win:C:\\m\\real')['hash_state'] == 'stale'
    assert ix.set_hash('win', 'C:\\m\\real', 'b' * 64, 10, 100.0) == []
    row = ix.get('win:C:\\m\\real')
    assert row['hash_state'] == 'stale' and row['sha256'] == 'a' * 64 and row['mtime'] == 250.0
    assert row['sha_mtime'] == 100.0004  # the first hash's stat
    ix.close()


def test_index_side_rows_and_meta(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s = ix.begin_scan()
    ix.upsert_file(rec(key='win:C:\\m\\a'), s)
    ix.upsert_file(rec(key='wsl:/h/a', side='wsl', path='/h/a', real_path='/h/a'), s)
    assert ix.count_side('wsl') == 1
    assert ix.delete_side('wsl') == 1
    assert [r['key'] for r in ix.all_files()] == ['win:C:\\m\\a']
    assert ix.get_meta('wsl_distro') is None
    ix.set_meta('wsl_distro', 'Ubuntu')
    ix.set_meta('wsl_distro', 'Debian')
    assert ix.get_meta('wsl_distro') == 'Debian'
    ix.close()
    assert Index(tmp_path / 'i.sqlite').get_meta('wsl_distro') == 'Debian'


def _hash_fixture(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    s = ix.begin_scan()
    ix.upsert_file(rec(key='win:C:\\m\\real', real_path='C:\\m\\real'), s)
    ix.upsert_file(rec(key='win:C:\\m\\link', real_path='C:\\m\\real', is_link=True), s)
    ix.upsert_file(rec(key='win:C:\\m\\moved', real_path='C:\\m\\real', size=11), s)  # a scan saw a newer size
    return ix


def test_set_hash_is_one_statement_with_returning(tmp_path):
    from rulz_model_library import index
    assert index.USE_RETURNING  # SQLite here is newer than 3.35
    ix = _hash_fixture(tmp_path)
    statements = []
    ix._conn().set_trace_callback(statements.append)
    keys = ix.set_hash('win', 'C:\\m\\real', 'a' * 64, 10, 100.0)
    assert sorted(keys) == ['win:C:\\m\\link', 'win:C:\\m\\real']
    updates = [x for x in statements if x.startswith('UPDATE files')]
    assert len(updates) == 1 and 'RETURNING key' in updates[0]
    assert not any(x.startswith('SELECT key') for x in statements)  # no separate SELECT that could disagree
    assert ix.get('win:C:\\m\\moved')['sha256'] is None
    ix.close()


def test_set_hash_falls_back_to_one_immediate_transaction(tmp_path, monkeypatch):
    from rulz_model_library import index
    monkeypatch.setattr(index, 'USE_RETURNING', False)  # SQLite older than 3.35
    ix = _hash_fixture(tmp_path)
    statements = []
    ix._conn().set_trace_callback(statements.append)
    keys = ix.set_hash('win', 'C:\\m\\real', 'a' * 64, 10, 100.0)
    assert sorted(keys) == ['win:C:\\m\\link', 'win:C:\\m\\real']
    assert statements[0] == 'BEGIN IMMEDIATE' and 'COMMIT' in statements[-1]
    assert ix.get('win:C:\\m\\real')['hash_state'] == 'done' and ix.get('win:C:\\m\\moved')['sha256'] is None
    assert ix.set_hash('win', 'C:\\m\\nothing', 'b' * 64, 10, 100.0) == []
    ix.close()


def test_set_hash_returns_exactly_the_rows_it_updated_under_concurrent_scans(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    ix.upsert_file(rec(key='win:C:\\m\\real', real_path='C:\\m\\real'), ix.begin_scan())
    stop = threading.Event()

    def scanner():
        n = 0
        while not stop.is_set():
            n += 1
            ix.upsert_file(rec(key='win:C:\\m\\real', real_path='C:\\m\\real', mtime=100.0 + (n % 2) * 50), n)

    t = threading.Thread(target=scanner)
    t.start()
    try:
        for _ in range(100):
            keys = ix.set_hash('win', 'C:\\m\\real', 'a' * 64, 10, 100.0)
            assert keys in ([], ['win:C:\\m\\real'])
    finally:
        stop.set()
        t.join()
    ix.close()
