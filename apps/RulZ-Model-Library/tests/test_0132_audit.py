"""0.13.2: the bugs an audit found in the backend. Each test fails on 0.13.0."""
from __future__ import annotations

import http.server
import importlib.util
import json
import os
import pickle
import shutil
import socket
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import batch, civitai, fsops, hashing, headers, main, previews, runs, scan, service, sources
from rulz_model_library import space, verify, workflows, wsl
from rulz_model_library.config import Root, Settings, WorkflowFolder
from rulz_model_library.service import Library

LORA = {'x.lora_A.weight': ('F32', [64])}


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots=(), **kw):
        kw.setdefault('hash_auto', False)
        lib = Library(Settings(roots=list(roots), **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        wait_until(lib._ready.is_set)
        return lib

    yield make
    for lib in made:
        lib.close()


def win(path, rid='w'):
    return Root(rid, rid.upper(), 'win', str(path), 'custom')


def rescan(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def hash_all(lib, keys=None):
    lib.start_hashing(keys)
    wait_until(lambda: not lib.hash_status()['running'])


def acted(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()['last']


def names(lib):
    return sorted(r['name'] for r in lib.files())


# ---------------------------------------------------------------- Holding

@pytest.mark.skipif(sys.platform.startswith('win'), reason='the WSL side: links and /mnt')
def test_a_source_linked_to_a_windows_drive_has_that_drives_holding_folder(tmp_path, monkeypatch):
    real = os.path.realpath
    monkeypatch.setattr(fsops.os.path, 'realpath',
                        lambda p, **k: '/mnt/d/models' if str(p) == '/home/me/ComfyUI/models' else real(p, **k))
    found = fsops._candidate_holdings(['/home/me/ComfyUI/models'])
    assert '/mnt/d/' + fsops.HOLDING_NAME in found
    assert len(found) == len(set(found)) == 2


def test_a_drive_whose_last_source_was_removed_keeps_its_holding_entries(libs, monkeypatch):
    lib = libs([Root('d', 'D', 'wsl', '/mnt/d/models', 'comfyui')])
    monkeypatch.delenv('RULZ_ML_HOLDING_WSL')
    asked = []
    monkeypatch.setattr(lib, '_op', lambda side, req, **k: (asked.append(req), {'entries': []})[1])
    monkeypatch.setattr(service.os.path, 'isdir', lambda p: str(p).endswith(fsops.HOLDING_NAME))
    lib.remove_root('d')
    lib._list_held('wsl')
    assert asked[-1]['also'] == ['/mnt/d/' + fsops.HOLDING_NAME] and asked[-1]['roots'] == []
    # it is on disk, not in the index: a rebuilt index and the next start know it too
    saved = json.loads((lib._dir / service.HOLDINGS_FILE).read_text(encoding='utf-8'))
    assert saved == {'wsl': ['/mnt/d/' + fsops.HOLDING_NAME]}


def test_the_listing_also_reads_the_folders_used_before(tmp_path, make_st):
    old = tmp_path / fsops.HOLDING_NAME
    f = make_st(tmp_path / 'm' / 'a.safetensors')
    side = 'win' if fsops.IS_WINDOWS else 'wsl'
    fsops.run_op({'op': 'hold', 'side': side, 'path': str(f), 'roots': [str(tmp_path / 'm')], 'root_id': 'r',
                  'holding': str(old), 'reason': 'delete', 'expect_size': f.stat().st_size,
                  'expect_mtime': f.stat().st_mtime})
    now = tmp_path / 'now' / fsops.HOLDING_NAME
    req = {'op': 'held-list', 'side': side, 'holdings': [str(now)]}
    assert fsops.run_op(req)['entries'] == []
    twice = os.path.join(str(tmp_path), '.', fsops.HOLDING_NAME)  # another spelling of the same folder
    assert len(fsops.run_op(dict(req, also=[str(old), str(now), twice]))['entries']) == 1


def test_a_damaged_list_of_holding_folders_is_ignored(libs, monkeypatch):
    lib = libs()
    monkeypatch.delenv('RULZ_ML_HOLDING_WSL')
    f = lib._dir / service.HOLDINGS_FILE
    for text in ('{', '[]', '{"wsl": 3}', '{"wsl": ["/etc", "relative/.rulz-model-trash", 5, null]}'):
        f.write_text(text, encoding='utf-8')
        assert not lib._known_holdings().get('wsl')
    lib._remember_holdings('wsl', ['/mnt/e/' + fsops.HOLDING_NAME, None, '/etc'])
    assert lib._known_holdings()['wsl'] == ['/mnt/e/' + fsops.HOLDING_NAME]


def test_the_list_of_holding_folders_is_not_lost_when_it_cannot_be_read_now(libs, monkeypatch):
    lib = libs()
    monkeypatch.delenv('RULZ_ML_HOLDING_WSL')
    old, new = '/mnt/e/' + fsops.HOLDING_NAME, '/mnt/f/' + fsops.HOLDING_NAME
    lib._remember_holdings('wsl', [old])
    with monkeypatch.context() as mp:
        mp.setattr(Path, 'read_text', lambda *a, **k: (_ for _ in ()).throw(PermissionError(13, 'in use')))
        lib._remember_holdings('wsl', [new])
    assert lib._known_holdings()['wsl'] == [old]
    lib._remember_holdings('wsl', [new])
    assert lib._known_holdings()['wsl'] == [old, new]


def test_a_removed_source_without_a_holding_folder_is_not_remembered(libs, monkeypatch):
    lib = libs([Root('z', 'Z', 'wsl', '/mnt/z/models', 'custom')])
    monkeypatch.delenv('RULZ_ML_HOLDING_WSL')
    lib.remove_root('z')
    assert not (lib._dir / service.HOLDINGS_FILE).exists()


@pytest.mark.skipif(not fsops.IS_WINDOWS, reason='drive letters')
def test_two_spellings_of_a_drive_are_one_holding_folder(libs, monkeypatch):
    lib = libs()
    monkeypatch.delenv('RULZ_ML_HOLDING_WIN')
    lib._remember_holdings('win', ['q:\\' + fsops.HOLDING_NAME])
    lib._remember_holdings('win', ['Q:\\' + fsops.HOLDING_NAME])
    assert lib._known_holdings()['win'] == ['q:\\' + fsops.HOLDING_NAME]


@pytest.mark.skipif(not fsops.IS_WINDOWS, reason='the Windows read-only attribute')
def test_a_read_only_file_in_holding_can_be_emptied(libs, tmp_path, make_st):
    f = make_st(tmp_path / 'models' / 'a.safetensors')
    os.chmod(f, stat.S_IREAD)
    lib = libs([win(tmp_path / 'models')])
    rescan(lib)
    lib.delete(lib.files()[0]['key'])
    assert acted(lib)['ok']
    (entry,) = lib.held()
    lib.empty([entry['entry']])
    last = acted(lib)
    assert last['ok'], last
    assert lib.held() == [] and not list(Path(tmp_path / 'holding-win').rglob('*.safetensors'))


@pytest.mark.skipif(not fsops.IS_WINDOWS, reason='the Windows read-only attribute')
def test_the_plain_windows_delete_of_0_13_1_refuses_a_read_only_file(tmp_path, monkeypatch):
    """The reason for FileDispositionInfoEx: with only the call 0.13.1 made, the file stays."""
    import ctypes
    f = tmp_path / 'a.bin'
    f.write_bytes(b'x')
    os.chmod(f, stat.S_IREAD)
    real = ctypes.WinDLL

    def only_plain(*a, **k):
        dll = real(*a, **k)
        call = dll.SetFileInformationByHandle
        call.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]

        def set_information(handle, kind, data, size):
            return 0 if kind == 21 else call(handle, kind, data, size)

        class Dll:
            CreateFileW, CloseHandle = dll.CreateFileW, dll.CloseHandle
            SetFileInformationByHandle = staticmethod(set_information)

        return Dll

    want = fsops.ident_of(str(f))
    with monkeypatch.context() as mp:
        mp.setattr(ctypes, 'WinDLL', only_plain)
        with pytest.raises(PermissionError):
            fsops._win_delete_if_same(str(f), want)
    assert f.exists()
    fsops._win_delete_if_same(str(f), want)
    assert not f.exists()


# ---------------------------------------------------------------- reading files

def test_loras_in_nested_widget_values_are_found():
    rows = [{}, {'type': 'PowerLoraLoaderHeaderWidget'},
            {'on': True, 'lora': 'char.safetensors', 'strength': 1, 'strengthTwo': None}, {}, '']
    ui_file = {'nodes': [{'id': 1, 'type': 'Power Lora Loader (rgthree)', 'widgets_values': rows}], 'links': []}
    api_file = {'1': {'class_type': 'Power Lora Loader (rgthree)', 'inputs': {'lora_1': rows[2]}}}
    for obj in (ui_file, api_file):
        out = workflows.parse(json.dumps(obj).encode(), 'a.json')
        assert [r['name'] for r in out['refs']] == ['char.safetensors']


def test_workflows_read_by_an_older_version_are_read_once_more(libs, tmp_path):
    wf = tmp_path / 'wf'
    wf.mkdir()
    (wf / 'a.json').write_text(json.dumps({'nodes': [{'type': 'X', 'widgets_values': [{'lora': 'c.safetensors'}]}]}))
    lib = libs(workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wf))])
    rescan(lib)
    assert [r['name'] for r in lib._index.workflow_rows()[0]['refs']] == ['c.safetensors']
    conn = lib._index._conn()  # as 0.13.0 left it: the same size and time, nothing found
    conn.execute("UPDATE workflows SET refs='[]'")
    conn.execute("DELETE FROM meta WHERE k='workflow_parser:wf-1'")
    conn.commit()
    rescan(lib)
    assert [r['name'] for r in lib._index.workflow_rows()[0]['refs']] == ['c.safetensors']
    conn.execute("UPDATE workflows SET refs='[]'")
    conn.commit()
    rescan(lib)
    assert lib._index.workflow_rows()[0]['refs'] == []  # only once: an unchanged file is not read again


def test_a_workflow_that_is_in_use_is_tried_again_and_nothing_counts_as_never_used(libs, tmp_path, make_st, monkeypatch):
    make_st(tmp_path / 'm' / 'loras' / 'x.safetensors')
    wf = tmp_path / 'wf'
    wf.mkdir()
    (wf / 'my.json').write_text(json.dumps({'nodes': [{'type': 'LoraLoader', 'widgets_values': ['x.safetensors']}]}))
    locked = [True]

    def opener(p, *a, **k):
        if locked[0] and str(p).endswith('my.json'):
            raise PermissionError(13, 'in use by another process')
        return open(p, *a, **k)

    monkeypatch.setattr(workflows, 'open', opener, raising=False)
    lib = libs([Root('r', 'R', 'win', str(tmp_path / 'm'), 'comfyui')],
               workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wf))])
    rescan(lib)
    assert lib.files()[0]['used_by_complete'] is False and lib.files(never_used=True) == []
    assert any('could not be read' in e for e in lib.scan_status()['errors'])
    locked[0] = False
    rescan(lib)
    rec = lib.files()[0]
    assert rec['used_by_complete'] is True and [u['workflow'] for u in rec['used_by']] == ['my']


def test_a_workflow_that_can_never_be_opened_does_not_hold_up_its_folder(libs, tmp_path, monkeypatch):
    wf = tmp_path / 'wf'
    wf.mkdir()
    for n in 'abc':
        (wf / (n + '.json')).write_text(json.dumps({'nodes': [{'type': 'X', 'widgets_values': [n + '.safetensors']}]}))
    locked, read, orig = [False], [], workflows.read_workflow

    def opener(p, *a, **k):
        if locked[0] and str(p).endswith('a.json'):
            raise PermissionError(13, 'no access')
        return open(p, *a, **k)

    monkeypatch.setattr(workflows, 'open', opener, raising=False)
    monkeypatch.setattr(workflows, 'read_workflow', lambda p, s: (read.append(os.path.basename(p)), orig(p, s))[1])
    lib = libs(workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wf))])
    rescan(lib)
    locked[0] = True
    (wf / 'a.json').write_text('{"changed": 1}')
    (wf / 'b.json').unlink()
    read.clear()
    rescan(lib)
    rows = {r['name']: [x['name'] for x in r['refs']] for r in lib._index.workflow_rows()}
    assert rows == {'a.json': ['a.safetensors'], 'c.json': ['c.safetensors']}  # b is gone, a as it was last read
    rescan(lib)
    assert read == ['a.json', 'a.json']  # only that one is tried again


class _Quiet(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def serve():
    made = []

    def make(handler):
        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return srv.server_port

    yield make
    for srv in made:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize('name', ['a.jpg', 'chunked.jpg'])
def test_a_picture_that_was_cut_off_is_not_kept(tmp_path, serve, name):
    import urllib.request
    full = b'\xff\xd8\xff\xe0' + b'x' * 500000

    class H(_Quiet):
        def do_GET(self):
            if 'chunked' in self.path:
                self.protocol_version = 'HTTP/1.1'
                self.close_connection = True
                self.send_response(200)
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                self.wfile.write(b'7a120\r\n' + full[:60000])
                return
            self.send_response(200)
            self.send_header('Content-Length', str(len(full)))
            self.end_headers()
            self.wfile.write(full[:60000])

    port = serve(H)

    class Opener:
        def open(self, req, timeout):
            url = 'http://127.0.0.1:%d/%s' % (port, req.full_url.rsplit('/', 1)[-1])
            return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=5)

    folder = tmp_path / 'previews'
    folder.mkdir()
    with pytest.raises(previews.PreviewError):
        previews.download_civitai_preview('https://image.civitai.com/x/' + name, folder, 'a' * 64, opener=Opener())
    assert [p for p in folder.rglob('*') if p.is_file()] == []


HF = 'models--a--b/snapshots/abc/'


@pytest.mark.parametrize('rel, tensors, kind', [
    (HF + 'text_encoder_2/model-00002-of-00002.safetensors',
     ['encoder.block.22.layer.0.SelfAttention.q.weight', 'encoder.final_layer_norm.weight'], 'other'),
    (HF + 'text_encoder/model.safetensors', ['encoder.layer.0.attention.self.query.weight'], 'other'),
    (HF + 'vae/x.safetensors', ['encoder.down_blocks.0.resnets.0.conv1.weight', 'decoder.mid.attn_1.k.weight',
                                'encoder.down.0.block.0.conv1.weight'], 'vae'),
    (HF + 'pytorch_lora_weights.safetensors',
     ['unet.down_blocks.0.attn1.processor.to_k_lora.down.weight', 'unet.down_blocks.0.attn1.processor.to_k_lora.up.weight'],
     'lora')])
def test_the_kind_from_the_tensor_names(tmp_path, make_st, rel, tensors, kind):
    f = make_st(tmp_path / 'x.safetensors', {n: ('F32', [1]) for n in tensors})
    compact, err = headers.inspect_file(str(f), 'safetensors')
    assert not err and headers.classify(rel, 'safetensors', compact)[0] == kind


@pytest.mark.parametrize('broken', ['count', 'surrogate'])
def test_one_damaged_header_does_not_stop_the_other_files_from_being_listed(libs, tmp_path, make_st, make_gguf, broken):
    m = tmp_path / 'models'
    make_st(m / 'a.safetensors')
    if broken == 'count':
        make_gguf(m / 'b.gguf', tensor_count=3 | 1 << 63)
    else:
        make_st(m / 'b.gguf', None, {'modelspec.architecture': 'flux \ud83d'}).rename(m / 'b.safetensors')
    make_st(m / 'z.safetensors')
    lib = libs([win(m)])
    rescan(lib)
    assert len(names(lib)) == 3 and lib.scan_status()['errors'] == []


# ---------------------------------------------------------------- the re-check, hashing, looking up

def _recheck_changed(lib, path):
    st = os.stat(path)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    lib.verify_again('win:%s' % path)
    wait_until(lambda: lib.file('win:%s' % path)['verify'] and not lib.hash_status()['running'])


@pytest.mark.parametrize('op', ['rename', 'move'])
def test_a_file_found_changed_on_disk_stays_so_after_a_rename_or_move(libs, tmp_path, make_st, op):
    m = tmp_path / 'models'
    a = make_st(m / 'a.safetensors', LORA)
    (m / 'sub').mkdir()
    shutil.copy2(a, m / 'sub' / 'good.safetensors')
    lib = libs([win(m)])
    rescan(lib)
    hash_all(lib)
    _recheck_changed(lib, a)
    assert 'changed on disk' in lib.file('win:%s' % a)['flags']
    if op == 'rename':
        lib.rename('win:%s' % a, 'b.safetensors')
        new = m / 'b.safetensors'
    else:
        lib.move('win:%s' % a, 'w', 'other')
        new = m / 'other' / 'a.safetensors'
    assert acted(lib)['ok']
    rec = lib.file('win:%s' % new)
    assert 'changed on disk' in rec['flags'] and rec['verify']['state'] == 'changed'
    for g in lib.keep_one_plan('shortest'):
        assert not g['delete_keys'] and g['keeper_key'] != rec['key']  # never kept over the good copy
    assert lib._index.verify_map().keys() == {('win', str(new)), ('win', str(m / 'sub' / 'good.safetensors'))} \
        or len(lib._index.verify_map()) == 1


def test_rows_of_wsl_do_not_use_up_the_recheck_budget_while_wsl_is_away(libs, tmp_path, make_st, monkeypatch):
    m = tmp_path / 'models'
    make_st(m / 'a.safetensors', payload=b'x' * (1 << 20))
    wroot = Root('l', 'L', 'wsl', '/m', 'custom')
    lib = libs([win(m), wroot])
    rescan(lib)
    hash_all(lib)
    sid = lib._index.begin_scan(['l'])
    for i in range(3):
        p = '/m/w%d.safetensors' % i
        lib._index.upsert_file(scan.build_record(wroot, p, 5 << 20, 1000.0, 'safetensors', False, p, None, ''), sid)
        lib._index.set_hash('wsl', p, '%064x' % (i + 1), 5 << 20, 1000.0)
    monkeypatch.setattr(verify, 'GB', 1 << 20)
    lib._settings.verify_budget_gb = 10
    assert not lib._active
    assert lib.start_verify() == 1
    wait_until(lambda: not lib.hash_status()['running'])
    assert lib._verify_last()['errors'] == 0


def test_the_automatic_rescan_does_not_resume_a_paused_recheck(libs, tmp_path, make_st, monkeypatch):
    m = tmp_path / 'models'
    for i in range(3):
        make_st(m / ('f%d.safetensors' % i), metadata={'n': str(i)})
    lib = libs([win(m)], hash_auto=True, auto_rescan_minutes=5)
    rescan(lib)
    wait_until(lambda: all(r['hash_state'] == 'done' for r in lib.files()) and not lib.hash_status()['running'])
    entered, orig = threading.Event(), hashing.fsops._open_verify

    def slow(p):
        entered.set()
        time.sleep(0.2)
        return orig(p)

    monkeypatch.setattr(hashing.fsops, '_open_verify', slow)
    lib.start_verify()
    assert entered.wait(10)
    lib.pause_hashing()
    assert lib.hash_status()['mode'] == 'verify' and lib.hash_status()['queue']
    t0 = lib._auto_clock() + 1000
    lib._auto_rescan_tick(t0)
    assert lib._auto_rescan_tick(t0 + 301) is False
    assert lib.hash_status()['paused']
    lib._hash.resume()
    wait_until(lambda: not lib.hash_status()['running'])
    assert lib._auto_rescan_tick(t0 + 302) is True  # its turn was not skipped


def test_a_file_action_during_a_pause_leaves_the_rest_paused(libs, tmp_path, make_st, monkeypatch):
    m = tmp_path / 'models'
    for i in range(3):
        make_st(m / ('f%d.safetensors' % i), metadata={'n': str(i)})
    lib = libs([win(m)])
    rescan(lib)
    opened, go, orig = [], threading.Event(), hashing.HashQueue._hash_windows

    def slow(self, path):
        opened.append(path)
        go.wait(10)
        return orig(self, path)

    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', slow)
    lib.start_hashing()
    wait_until(lambda: opened)
    lib.pause_hashing()  # in the middle of the first file
    go.set()
    row = lib._index.get(lib._hash.current_key())
    assert lib._hash.release('win', row['real_path'], 5)  # what a rename of that file does first
    time.sleep(0.8)
    assert len(opened) == 1 and lib.hash_status()['paused'] and lib.hash_status()['queue'] == 2
    lib._hash.unblock('win', row['real_path'])
    lib._hash.resume()
    wait_until(lambda: not lib.hash_status()['running'])
    assert sum(r['hash_state'] == 'done' for r in lib.files()) >= 2


def test_files_hashed_during_a_civitai_run_are_looked_up_after_it(libs, tmp_path, make_st, monkeypatch):
    m = tmp_path / 'models'
    make_st(m / 'a.safetensors', metadata={'n': '1'})
    gate, asked = threading.Event(), []

    def fetch(sha):
        asked.append(sha)
        if len(asked) == 1:
            gate.wait(20)
        return {'model': 'M', 'version': 'v', 'checked_at': time.time(), 'url': ''}

    monkeypatch.setattr(civitai, 'fetch', fetch)
    lib = libs([win(m)], hash_auto=True, civitai_auto=True)
    rescan(lib)
    wait_until(lambda: len(asked) == 1)
    make_st(m / 'b.safetensors', metadata={'n': '2'})
    rescan(lib)
    wait_until(lambda: len(lib.files()) == 2 and all(r['hash_state'] == 'done' for r in lib.files())
               and not lib.hash_status()['running'])
    gate.set()
    wait_until(lambda: all(r['civitai'] for r in lib.files()))
    wait_until(lambda: not lib.civitai_status()['running'])
    assert len(asked) == len(set(asked)) == 2


def test_the_pickle_check_goes_on_after_the_automatic_emptying(libs, tmp_path, monkeypatch):
    m = tmp_path / 'models'
    m.mkdir()
    (m / 'x.pt').write_bytes(pickle.dumps({'a': 1}, protocol=2) + b' ' * 3000000)
    lib = libs([win(m)])
    go, orig = threading.Event(), lib._list_held
    monkeypatch.setattr(lib, '_list_held', lambda side: (go.wait(10), orig(side))[1])
    lib._may_auto_empty = True
    t = threading.Thread(target=lib._auto_empty)
    t.start()
    wait_until(lambda: lib.action_status()['running'])
    rescan(lib)
    time.sleep(0.3)
    assert (lib.files()[0]['pickle'] or {}).get('state') != 'checked'
    go.set()
    t.join(10)
    wait_until(lambda: (lib.files()[0]['pickle'] or {}).get('state') == 'checked')


# ---------------------------------------------------------------- sources and actions

def test_a_path_that_depends_on_the_current_folder_is_refused(libs, tmp_path, make_st, monkeypatch):
    make_st(tmp_path / 'cwd' / 'models' / 'a.safetensors')
    monkeypatch.chdir(tmp_path / 'cwd')
    lib = libs()
    with pytest.raises(ValueError, match='full path'):
        lib.add_root('win', 'models')
    with pytest.raises(ValueError, match='full path'):
        lib.add_workflow_folder('win', 'models')
    assert lib.roots() == []
    lib.add_root('win', str(tmp_path / 'cwd' / 'models'))


@pytest.mark.skipif(not fsops.IS_WINDOWS, reason='drive letters')
def test_a_bare_drive_letter_means_the_drive():
    assert Library._full_win_path('D:') == 'D:\\'
    assert Library._full_win_path('d:/models/') == 'd:\\models'
    for bad in ('D:models', '\\models', 'models'):
        with pytest.raises(ValueError):
            Library._full_win_path(bad)


def test_a_source_cannot_be_removed_while_a_file_is_moved(libs, tmp_path, make_st, monkeypatch):
    m = tmp_path / 'models'
    make_st(m / 'a.safetensors')
    lib = libs([win(m)])
    rescan(lib)
    moved, go, orig = threading.Event(), threading.Event(), lib._op

    def op(side, req, *a, **k):
        res = orig(side, req, *a, **k)
        if req['op'] == 'rename' and not req.get('dry_run'):
            moved.set()
            go.wait(10)
        return res

    monkeypatch.setattr(lib, '_op', op)
    threading.Timer(3, go.set).start()  # never hangs, whatever fails
    lib.rename('win:%s' % (m / 'a.safetensors'), 'b.safetensors')
    wait_until(lambda: (m / 'b.safetensors').exists())
    with pytest.raises(ValueError, match='file action is running'):
        lib.remove_root('w')
    go.set()
    assert acted(lib)['ok'] and names(lib) == ['b.safetensors']
    lib.remove_root('w')
    assert lib.roots() == [] and lib.files() == []


def test_a_batch_goes_on_when_a_file_gets_its_first_hash_meanwhile(libs, tmp_path, make_st, monkeypatch):
    m = tmp_path / 'models'
    for n in 'abcd':
        make_st(m / (n + '.safetensors'), metadata={'n': n})
    lib = libs([win(m)])
    rescan(lib)
    keys = ['win:%s' % (m / (n + '.safetensors')) for n in 'abcd']
    plan = lib.plan_batch(keys)
    orig, once = Library._do_hold, []

    def hold(self, info):
        if not once:
            once.append(1)
            self._hash.start([keys[3]])
            wait_until(lambda: self._index.get(keys[3])['hash_state'] == 'done')
        return orig(self, info)

    monkeypatch.setattr(Library, '_do_hold', hold)
    lib.delete_many(keys, fingerprint=plan['fingerprint'])
    last = acted(lib)
    assert last['ok'] and not last['not_done'], last
    assert list(m.rglob('*.safetensors')) == []


def _linked_pair(lib):
    size = 6 * 1024 ** 3
    roots = {r.id: r for r in lib.roots()}
    a = scan.build_record(roots['u'], '/home/me/ComfyUI/models/loras/x.safetensors', size, 1000.0, 'safetensors', True,
                          '/mnt/d/models/x.safetensors', None, '')
    b = dict(a, key='win:D:\\models\\x.safetensors', side='win', path='D:\\models\\x.safetensors', folder='D:\\models',
             root_id='w', root_label='W', rel='x.safetensors', is_link=False, real_path='D:\\models\\x.safetensors')
    lib._index.upsert_files([a, b], lib._index.begin_scan())
    for r in (a, b):
        lib._index.set_hash(r['side'], r['real_path'], 'ab' * 32, size, 1000.0)
    return a, b, size


def test_a_wsl_link_to_a_windows_file_is_that_file_not_a_copy(libs, monkeypatch):
    lib = libs([Root('w', 'W', 'win', 'D:\\models', 'custom'),
                Root('u', 'U', 'wsl', '/home/me/ComfyUI/models', 'comfyui')])
    monkeypatch.setattr(lib, '_active', 'Ubuntu')
    monkeypatch.setattr(fsops, 'IS_WINDOWS', True) if not fsops.IS_WINDOWS else None
    a, b, size = _linked_pair(lib)
    recs = lib._assemble()[0]
    monkeypatch.undo()
    assert [r['flags'] for r in recs if 'duplicate' in r['flags']] == []
    assert len({r['real_id'] for r in recs}) == 1
    s = space.space(recs)
    assert s['total'] == {'files': 1, 'bytes': size} and s['duplicates']['groups'] == 0


def test_deleting_that_windows_file_warns_about_the_wsl_link(libs, monkeypatch):
    lib = libs([Root('w', 'W', 'win', 'D:\\models', 'custom'),
                Root('u', 'U', 'wsl', '/home/me/ComfyUI/models', 'comfyui')])
    _, b, size = _linked_pair(lib)
    with monkeypatch.context() as mp:
        mp.setattr(lib, '_active', 'Ubuntu')
        mp.setattr(fsops, 'IS_WINDOWS', True)
        for op in ('delete', 'rename', 'move'):
            text = ' '.join(lib._other_side_warning(op, lib._index.get(b['key'])))
            assert '/home/me/ComfyUI/models/loras/x.safetensors' in text and 'WSL side' in text


def test_a_run_started_in_wsl_is_linked_to_the_windows_files():
    f = [{'key': 'win:1', 'side': 'win', 'path': r'C:\AI\output\me\lora.safetensors', 'sha256': None, 'mtime': 200.0}]
    run = {'run_id': 'r', 'job': 'me', 'job_dir': '/mnt/c/AI/output/me', 'started': 100.0, 'arch': '', 'trigger_word': ''}
    assert runs.link(f, [run])['win:1']['run_id'] == 'r'
    f[0]['path'] = '/mnt/c/AI/output/me/lora.safetensors'  # this app on Linux: 'win' is that machine itself
    assert runs.link(f, [run])['win:1']['run_id'] == 'r'
    assert wsl.mnt_to_win('/mnt/c') == 'C:\\' and wsl.mnt_to_win('/mnt/cd/x') == '' and wsl.mnt_to_win('/home/x') == ''


# ---------------------------------------------------------------- a proxy

def test_the_apps_own_address_is_never_asked_through_a_proxy(serve, monkeypatch):
    import urllib.request

    class Proxy(_Quiet):
        def do_GET(self):
            self.send_response(502)
            self.end_headers()

    class App(_Quiet):
        def do_GET(self):
            body = json.dumps({'app': main.APP_NAME, 'busy': False, 'urls': ['u']}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    proxy, app = serve(Proxy), serve(App)
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        free = s.getsockname()[1]
    for v in ('no_proxy', 'NO_PROXY', 'HTTP_PROXY'):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:%d' % proxy)
    monkeypatch.setattr(urllib.request, '_opener', None)
    spec = importlib.util.spec_from_file_location('rulz_tray_0132', Path(__file__).parents[1] / 'rulz_tray.py')
    tray = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tray)
    assert tray.http_answers(tray.local_url(free, tray.STATUS_PATH)) is False
    assert tray.is_our_app(app) is True
    assert tray.fetch_status(app) == tray.parse_status(json.dumps({'app': main.APP_NAME, 'busy': False, 'urls': ['u']}))
    assert main._already_running(app) is True


def test_one_real_file_from_both_sides():
    ids = [batch.physical('wsl', '/mnt/d/Models/x.safetensors', ('Ubuntu',), True, long_names=False),
           batch.physical('win', 'D:\\models\\X.safetensors', ('Ubuntu',), True, long_names=False)]
    assert ids[0] == ids[1]
