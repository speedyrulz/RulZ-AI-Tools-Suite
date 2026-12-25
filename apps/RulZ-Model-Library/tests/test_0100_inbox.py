"""0.10.0 Downloads inbox (inbox.py and its Library methods): readiness on temp folders with a fake clock, the inbox
scan of ready files only, suggestions, and the batch move (Windows for real on temp folders, WSL through a fake
agent). The real Downloads folder, real WSL and the network are never touched."""
import json
import os
import sqlite3
import shutil
import sys
import time
from pathlib import Path

import pytest

from rulz_model_library import batch, config, fsops, headers, inbox, scan, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.fileops import OpFailed
from rulz_model_library.service import Library, PlanChanged

pytestmark = pytest.mark.skipif(not sys.platform.startswith('win'), reason='the inbox is a Windows folder')

LORA = {'lora_unet_a.lora_down.weight': ('F32', [4, 2]), 'lora_unet_a.lora_up.weight': ('F32', [2, 4])}
COMFY = 'win-comfy'


def wait_until(cond, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


def wait_hash(lib):
    wait_until(lambda: not lib.hash_status()['running'] and not lib.hash_status()['queue'])


def log_lines(tmp_path):
    p = tmp_path / 'data' / 'actions.log'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


_MAKE = {}


@pytest.fixture(autouse=True)
def _st_maker(make_st):
    _MAKE['st'] = make_st


def headers_make(path, tensors, meta=None, cut=0):
    return _MAKE['st'](path, tensors, meta, cut=cut)


def lora(path, n=1, meta=None):
    tensors = dict(LORA)
    tensors['lora_unet_a.alpha'] = ('F32', [n])
    return Path(headers_make(path, tensors, meta))


@pytest.fixture
def tree(tmp_path):
    dl = tmp_path / 'Downloads'
    dl.mkdir()
    comfy = tmp_path / 'ComfyUI' / 'models'
    (comfy / 'loras').mkdir(parents=True)
    return {'dl': dl, 'comfy': comfy}


@pytest.fixture
def libs(tmp_path, tree):
    made = []

    def make(roots=None, inbox_path=None, **kw):
        roots = [Root(COMFY, 'ComfyUI', 'win', str(tree['comfy']), 'comfyui')] if roots is None else roots
        s = Settings(roots=roots, hash_auto=kw.pop('hash_auto', False),
                     inbox_path=str(tree['dl']) if inbox_path is None else inbox_path, **kw)
        lib = Library(s, data_dir=tmp_path / 'data')
        made.append(lib)
        assert lib._ready.wait(10)
        if lib._inbox_poller is not None:
            lib._inbox_poller.created = 0.0  # the fake clock starts at 0
        return lib

    yield make
    for lib in made:
        lib.close()


def ready_now(lib, t0=0.0):
    """Two polls 61 s apart (fake clock), then wait for the inbox hashing."""
    lib._inbox_tick(now=t0)
    lib._inbox_tick(now=t0 + 61)
    wait_hash(lib)


def inbox_rows(lib):
    return [r for r in lib._index.all_files() if r['root_id'] == inbox.ROOT_ID]


def waiting_reasons(lib):
    return {w['name']: w['reason'] for w in lib.inbox_waiting()}


# ---------------------------------------------------------------- readiness

def test_a_file_is_ready_after_60_seconds_unchanged(libs, tree):
    lora(tree['dl'] / 'face.safetensors')
    lib = libs()
    assert lib._inbox_tick(now=0) is False
    assert waiting_reasons(lib) == {'face.safetensors': 'changing'}
    lib._inbox_tick(now=30)
    assert waiting_reasons(lib) == {'face.safetensors': 'changing'} and not inbox_rows(lib)
    assert lib._inbox_tick(now=61) is True
    assert waiting_reasons(lib) == {}
    wait_hash(lib)
    rows = lib.inbox_list()
    assert [r['name'] for r in rows] == ['face.safetensors']
    r = rows[0]
    assert r['hash_state'] == 'done' and r['suggest_kind'] == 'loras' and r['suggest_from'] == 'header'
    assert r['suggest_root_id'] == COMFY and r['suggest_folder'] == 'loras' and r['ticked_by_default']


def test_empty_partial_names_partial_siblings_and_other_downloads_hold_a_file_back(libs, tree):
    dl = tree['dl']
    (dl / 'empty.safetensors').write_bytes(b'')
    lora(dl / 'x.part.safetensors')
    lora(dl / 'sib.safetensors')
    (dl / 'sib.safetensors.aria2').write_bytes(b'state')
    lora(dl / 'ok.safetensors')
    lib = libs()
    lib._inbox_tick(now=0)
    lib._inbox_tick(now=61)
    w = waiting_reasons(lib)
    assert w['empty.safetensors'] == 'empty' and w['x.part.safetensors'] == 'partial'
    assert w['sib.safetensors'] == 'partial' and 'ok.safetensors' not in w
    assert set(lib._inbox_poller.ready) == {str(dl / 'ok.safetensors')}
    # a browser download in progress in the folder holds everything back while it grows
    cr = dl / 'Unconfirmed 1234.crdownload'
    cr.write_bytes(b'a')
    lib._inbox_tick(now=90)
    assert waiting_reasons(lib)['ok.safetensors'] == 'download'
    assert waiting_reasons(lib)['Unconfirmed 1234.crdownload'] == 'partial'
    lib._inbox_tick(now=120)  # unchanged since the last poll: no longer holds the others back, but the minute
    assert waiting_reasons(lib)['ok.safetensors'] == 'changing'  # starts again once nothing is writing
    lib._inbox_tick(now=181)
    assert str(dl / 'ok.safetensors') in lib._inbox_poller.ready
    with open(cr, 'ab') as f:
        f.write(b'more')
    lib._inbox_tick(now=190)
    assert str(dl / 'ok.safetensors') not in lib._inbox_poller.ready


def test_a_growing_file_written_through_an_open_handle_is_never_ready(libs, tree):
    p = tree['dl'] / 'grow.safetensors'
    lib = libs()
    with open(p, 'wb') as f:
        f.write(b'\x00' * 1000)
        f.flush()
        lib._inbox_tick(now=0)
        for i in range(1, 5):
            f.write(b'\x01' * 1000)
            f.flush()
            os.fsync(f.fileno())
            lib._inbox_tick(now=61 * i)
            assert waiting_reasons(lib) == {'grow.safetensors': 'changing'}
            assert lib._inbox_poller.state[str(p)][0] == 1000 * (i + 1)  # by path: the size as it is now
    assert not inbox_rows(lib)


def test_firefox_sequence_final_name_at_zero_bytes_plus_part(libs, tree):
    dl = tree['dl']
    final = dl / 'model.safetensors'
    final.write_bytes(b'')
    part = dl / 'model.safetensors.part'
    part.write_bytes(b'\x00' * 100)
    lib = libs()
    lib._inbox_tick(now=0)
    assert waiting_reasons(lib)['model.safetensors'] in ('partial', 'empty')
    part.write_bytes(b'\x00' * 5000)
    lib._inbox_tick(now=61)
    assert waiting_reasons(lib)['model.safetensors'] == 'partial'
    lib._inbox_tick(now=122)  # .part unchanged for a minute, but it is still there: never ready
    assert waiting_reasons(lib)['model.safetensors'] == 'partial' and not lib._inbox_poller.ready
    # Firefox ends: the .part replaces the final name
    part.unlink()
    final.unlink()
    lora(final)
    lib._inbox_tick(now=130)
    assert waiting_reasons(lib) == {'model.safetensors': 'changing'}
    lib._inbox_tick(now=170)
    assert not lib._inbox_poller.ready
    lib._inbox_tick(now=191)
    assert set(lib._inbox_poller.ready) == {str(final)}


def test_chrome_sequence_unconfirmed_crdownload_then_rename(libs, tree):
    dl = tree['dl']
    cr = dl / 'Unconfirmed 777.crdownload'
    cr.write_bytes(b'\x00' * 10)
    lib = libs()
    lib._inbox_tick(now=0)
    cr.write_bytes(b'\x00' * 20)
    lib._inbox_tick(now=30)
    assert waiting_reasons(lib) == {'Unconfirmed 777.crdownload': 'partial'}
    cr.unlink()
    lora(dl / 'style.safetensors')
    lib._inbox_tick(now=60)
    assert waiting_reasons(lib) == {'style.safetensors': 'changing'}
    lib._inbox_tick(now=100)
    assert not lib._inbox_poller.ready
    assert lib._inbox_tick(now=121) is True
    assert [r['name'] for r in inbox_rows(lib)] == ['style.safetensors']


def test_a_restart_needs_60_seconds_again_and_keeps_the_rows_meanwhile(libs, tree, tmp_path):
    lora(tree['dl'] / 'face.safetensors')
    lib = libs()
    ready_now(lib)
    sha = inbox_rows(lib)[0]['sha256']
    assert sha and lib.inbox_list()
    lib.close()
    lib2 = libs()
    assert lib2.inbox_list() == []  # nothing is ready after a restart
    assert inbox_rows(lib2)[0]['sha256'] == sha  # the row and its hash stay meanwhile
    lib2._inbox_tick(now=0)
    lib2._inbox_tick(now=30)
    assert lib2.inbox_list() == [] and inbox_rows(lib2)
    lib2._inbox_tick(now=61)
    rows = lib2.inbox_list()
    assert len(rows) == 1 and rows[0]['hash_state'] == 'done' and rows[0]['sha256'] == sha


def test_a_bin_file_is_listed_only_when_it_reads_as_a_model(libs, tree):
    dl = tree['dl']
    (dl / 'junk.bin').write_bytes(b'\x11' * (1 << 20))  # not a model: never listed, not even as waiting
    (dl / 'model.bin').write_bytes(b'\x80\x02' + b'\x00' * (1 << 20))  # an old torch.save pickle
    (dl / 'small.bin').write_bytes(b'\x80\x02' + b'\x00' * 100)  # under 1 MB: the scanner skips it
    lib = libs()
    lib._inbox_tick(now=0)
    assert waiting_reasons(lib) == {'model.bin': 'changing'}
    lib._inbox_tick(now=61)
    assert set(lib._inbox_poller.ready) == {str(dl / 'model.bin')}
    assert [r['name'] for r in inbox_rows(lib)] == ['model.bin']
    assert headers.bin_is_model(str(dl / 'model.bin')) and not headers.bin_is_model(str(dl / 'junk.bin'))


# ---------------------------------------------------------------- the scan path

def test_the_scan_never_indexes_a_file_that_is_not_ready(libs, tree):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lib = libs(auto_rescan_minutes=5)
    root = lib._inbox_root_obj
    got = []
    assert scan.scan_root(root, '', got.append, []) is False and got == []  # no ready list: nothing, not complete
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    assert not inbox_rows(lib)  # a scan of all sources never walks the inbox
    ready_now(lib)
    assert [r['name'] for r in inbox_rows(lib)] == ['a.safetensors']
    lora(dl / 'b.safetensors')  # new, not ready
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    assert [r['name'] for r in inbox_rows(lib)] == ['a.safetensors']
    # the automatic rescan too
    clock = [10_000.0]
    lib._auto_clock = lambda: clock[0]
    lib._started_mono = 0.0
    lib._auto_rescan_tick(now=clock[0])
    assert lib._auto_rescan_tick(now=clock[0] + 400) is True
    wait_until(lambda: not lib.scan_status()['running'])
    assert [r['name'] for r in inbox_rows(lib)] == ['a.safetensors']
    # the ready files are re-read by path: one that changed since the poll is left out
    only = dict(lib._inbox_poller.ready)
    p = str(dl / 'a.safetensors')
    with open(p, 'ab') as f:
        f.write(b'x')
    got = []
    assert scan.scan_root(root, '', got.append, [], only=only) is True and got == []


def test_the_inbox_is_not_a_source_and_is_never_saved_in_roots(libs, tree, tmp_path):
    lib = libs()
    assert [r.id for r in lib.roots()] == [COMFY]
    assert lib._root_by_id(inbox.ROOT_ID).kind == 'downloads'
    lib.set_inbox(str(tree['dl']))  # same folder: nothing changes
    lib.set_inbox('')
    lib.set_inbox(str(tree['dl']))
    data = json.loads((tmp_path / 'data' / 'settings.json').read_text(encoding='utf-8'))
    assert [r['id'] for r in data['roots']] == [COMFY]
    assert data['inbox_path'] == str(tree['dl']) and data['inbox_target_root'] == ''
    assert Root.from_dict({'id': 'x', 'path': 'C:\\x', 'side': 'win', 'kind': 'downloads'}).kind == 'custom'
    assert 'downloads' not in config.ROOT_KINDS
    with pytest.raises(ValueError):
        lib.remove_root(inbox.ROOT_ID)
    with pytest.raises(ValueError):
        lib.update_settings(inbox_path='')
    with pytest.raises(ValueError):
        lib.set_root_enabled(inbox.ROOT_ID, False)


def test_settings_files_with_and_without_the_new_keys(tmp_path, tree):
    root = {'id': COMFY, 'label': 'ComfyUI', 'side': 'win', 'path': str(tree['comfy']), 'kind': 'comfyui',
            'enabled': True, 'detected': False}
    d = tmp_path / 'cfg'
    d.mkdir()
    (d / 'settings.json').write_text(json.dumps({'roots': [root], 'inbox_path': str(tree['dl']),
                                                 'inbox_target_root': COMFY, 'from_a_later_version': 1}),
                                     encoding='utf-8')
    s, st = config.read_settings(d)
    assert st.state == 'ok' and [config.asdict(r) for r in s.roots] == [root]
    assert s.inbox_path == str(tree['dl']) and s.inbox_target_root == COMFY
    # an older file without them: the inbox is off
    (d / 'settings.json').write_text(json.dumps({'roots': [root]}), encoding='utf-8')
    s, st = config.read_settings(d)
    assert st.state == 'ok' and s.inbox_path == '' and [config.asdict(r) for r in s.roots] == [root]
    # a value that is not text is an invalid field (inbox off), never a settings problem
    (d / 'settings.json').write_text(json.dumps({'roots': [root], 'inbox_path': 5}), encoding='utf-8')
    s, st = config.read_settings(d)
    assert st.state == 'invalid' and 'inbox_path' in st.invalid_fields and s.inbox_path == ''
    assert [config.asdict(r) for r in s.roots] == [root]


def test_folders_that_cannot_be_the_inbox(libs, tree, tmp_path):
    wf = tmp_path / 'workflows'
    wf.mkdir()
    lib = libs(inbox_path='')
    lib.add_workflow_folder('win', str(wf))
    (tmp_path / 'x' / fsops.HOLDING_NAME / 'y').mkdir(parents=True)
    Path(os.environ['RULZ_ML_HOLDING_WIN']).mkdir(parents=True, exist_ok=True)
    cases = {
        str(tree['comfy']): 'a source already',
        str(tree['comfy'] / 'loras'): 'inside ComfyUI',
        str(tmp_path / 'ComfyUI'): 'contains ComfyUI',
        str(tmp_path / 'data'): "app's own data folder",
        str(wf): 'workflow folder',
        str(tmp_path / 'nope'): 'does not exist',
        'Downloads': 'full Windows folder path',
        str(Path(tmp_path).anchor): 'whole drive',
        os.environ['RULZ_ML_HOLDING_WIN']: 'holding folder',
        str(tmp_path / 'x' / fsops.HOLDING_NAME / 'y'): 'holding folder',
    }
    for path, words in cases.items():
        with pytest.raises(ValueError, match=words):
            lib.set_inbox(path)
    assert lib.settings().inbox_path == '' and lib._inbox_root_obj is None
    # a WSL source under /mnt/<d>/ that holds the folder counts too
    mnt = lib._to_mnt(str(tmp_path))
    lib2 = libs(roots=[Root('wsl-x', 'Mounted', 'wsl', mnt, 'custom')], inbox_path='')
    with pytest.raises(ValueError, match='inside Mounted'):
        lib2.set_inbox(str(tree['dl']))
    # the other way round: a source or workflow folder that overlaps the inbox
    lib.set_inbox(str(tree['dl']))
    (tree['dl'] / 'sub').mkdir()
    with pytest.raises(ValueError, match='inside the Downloads inbox'):
        lib.add_root('win', str(tree['dl'] / 'sub'))
    with pytest.raises(ValueError, match='contains the Downloads inbox'):
        lib.add_root('win', str(tmp_path))
    with pytest.raises(ValueError, match='Downloads inbox'):
        lib.add_workflow_folder('win', str(tree['dl'] / 'sub'))
    assert lib.add_detected_roots([Root('win-x', 'X', 'win', str(tree['dl']), 'custom')]) == 0


def test_the_test_guard_refuses_the_real_downloads_folder(libs, tmp_path):
    lib = libs(inbox_path='')
    real = [p for p in (inbox._known_downloads(),
                        os.path.join((os.environ.get('HOMEDRIVE') or '') + (os.environ.get('HOMEPATH') or ''),
                                     'Downloads')) if p and os.path.isabs(p)]
    assert real
    for p in real:
        with pytest.raises(ValueError, match='Test run'):
            lib.set_inbox(p)
        assert inbox.test_guard(p)
    assert 'outside the test folders' in inbox.test_guard('C:\\Windows\\Temp')
    # a saved setting naming it keeps the inbox off at start
    lib2 = libs(inbox_path=real[0])
    assert lib2._inbox_root_obj is None and 'Test run' in lib2.inbox_status()['error']
    assert inbox.test_guard(str(tmp_path)) == ''


# ---------------------------------------------------------------- the poller thread

def test_the_poller_thread_runs_only_while_the_inbox_is_on(libs, tree, monkeypatch, tmp_path):
    lib = libs()
    assert lib._inbox_thread is None and not lib.inbox_status()['polling']  # never under the test guard by itself
    monkeypatch.setattr(Library, 'INBOX_THREAD_IN_TESTS', True)
    monkeypatch.setattr(Library, 'INBOX_POLL_SECONDS', 0.05)
    lib.close()
    lib = libs()
    wait_until(lambda: lib.inbox_status()['polling'] and lib.inbox_status()['last_poll'] is not None)
    lib.set_inbox('')
    assert not lib.inbox_status()['polling'] and lib._inbox_thread is None
    lib.set_inbox(str(tree['dl']))
    t = lib._inbox_thread
    wait_until(lambda: lib.inbox_status()['polling'])
    lib.close()
    assert not t.is_alive()
    off = libs(inbox_path='')
    assert off._inbox_thread is None and off._inbox_poller is None
    off.close()
    # inert (a settings problem): no inbox at all
    d = tmp_path / 'inert'
    d.mkdir()
    (d / 'settings.json').write_text('{broken', encoding='utf-8')
    monkeypatch.setenv('RULZ_ML_HOME', str(d))
    inert = Library(data_dir=d)
    try:
        assert inert._inert and inert._inbox_root_obj is None and inert._inbox_thread is None
        assert inert._inbox_tick(now=100) is False
        with pytest.raises(ValueError):
            inert.set_inbox(str(tree['dl']))
    finally:
        inert.close()


def test_turning_the_inbox_off_or_moving_it_drops_its_rows_only(libs, tree, tmp_path):
    lora(tree['dl'] / 'face.safetensors')
    lib = libs()
    ready_now(lib)
    assert inbox_rows(lib)
    other = tmp_path / 'Other'
    other.mkdir()
    lib.set_inbox(str(other))
    assert not inbox_rows(lib) and (tree['dl'] / 'face.safetensors').exists()
    lib.set_inbox(str(tree['dl']))
    lib._inbox_poller.created = 0.0
    ready_now(lib)
    assert inbox_rows(lib)
    lib.set_inbox('')
    assert not inbox_rows(lib) and lib.inbox_list() == [] and (tree['dl'] / 'face.safetensors').exists()
    assert lib._root_by_id(inbox.ROOT_ID) is None


def test_hashing_of_other_files_holds_the_inbox_scan_back(libs, tree, monkeypatch):
    lora(tree['dl'] / 'face.safetensors')
    lib = libs()
    monkeypatch.setattr(lib._hash, 'status', lambda: {'running': True, 'queue': 1, 'mode': 'hash'})
    monkeypatch.setattr(lib._hash, 'queued_keys', lambda: {'win:C:\\elsewhere.safetensors'})
    lib._inbox_tick(now=0)
    assert lib._inbox_tick(now=61) is False and not inbox_rows(lib)
    monkeypatch.setattr(lib._hash, 'queued_keys', lambda: set())
    monkeypatch.setattr(lib._hash, 'status', lambda: {'running': False, 'queue': 0, 'mode': 'hash'})
    assert lib._inbox_tick(now=62) is True and inbox_rows(lib)


# ---------------------------------------------------------------- suggestions

def _civ(lib, key, ctype, **kw):
    sha = lib._index.get(key)['sha256']
    lib._index.put_civitai(sha, dict({'model': 'M', 'version': 'v1', 'type': ctype, 'base_model': 'SDXL 1.0',
                                      'url': 'https://civitai.com/models/1'}, **kw))


def test_suggestions_from_civitai_types_and_header_kinds(libs, tree, make_gguf):
    dl = tree['dl']
    headers_make(dl / 'lora.safetensors', LORA)
    headers_make(dl / 'vae.safetensors', {'decoder.conv_in.weight': ('F32', [2]), 'encoder.conv_in.weight': ('F32', [3])})
    headers_make(dl / 'full.safetensors', {'model.diffusion_model.x': ('F32', [2]),
                                           'first_stage_model.y': ('F32', [2]), 'cond_stage_model.z': ('F32', [2])})
    headers_make(dl / 'unet.safetensors', {'model.diffusion_model.x': ('F32', [5])})
    headers_make(dl / 'dit.safetensors', {'double_blocks.0.img_attn.qkv.weight': ('F32', [6])})
    headers_make(dl / 'emb.safetensors', {'emb_params': ('F32', [7])})
    headers_make(dl / 'up.safetensors', {'model.0.weight': ('F32', [8])})
    make_gguf(dl / 'q.gguf', tensor_count=0)  # 0.10.0 fixes: a whole GGUF (no tensors)
    lib = libs()
    ready_now(lib)
    k = lambda n: 'win:' + str(dl / n)  # noqa: E731
    rows = {r['name']: r for r in lib.inbox_list()}
    assert (rows['lora.safetensors']['suggest_kind'], rows['lora.safetensors']['suggest_from']) == ('loras', 'header')
    assert rows['vae.safetensors']['suggest_kind'] == 'vae'
    assert rows['full.safetensors']['suggest_kind'] == 'checkpoints'
    assert rows['unet.safetensors']['suggest_kind'] == 'diffusion_models'  # header checkpoint, diffusion model only
    assert rows['dit.safetensors']['suggest_kind'] == '' and not rows['dit.safetensors']['ticked_by_default']
    assert rows['q.gguf']['suggest_kind'] == '' and 'kind of model is not known' in rows['q.gguf']['why_not_ticked']
    _civ(lib, k('dit.safetensors'), 'Checkpoint')
    _civ(lib, k('full.safetensors'), 'Checkpoint')
    _civ(lib, k('emb.safetensors'), 'TextualInversion')
    _civ(lib, k('up.safetensors'), 'Upscaler')
    _civ(lib, k('q.gguf'), 'Checkpoint')
    _civ(lib, k('lora.safetensors'), 'LoCon')
    _civ(lib, k('vae.safetensors'), 'Controlnet')
    rows = {r['name']: r for r in lib.inbox_list()}
    assert rows['dit.safetensors']['suggest_kind'] == 'diffusion_models'  # Civitai Checkpoint, diffusion model only
    assert rows['full.safetensors']['suggest_kind'] == 'checkpoints'
    assert rows['emb.safetensors']['suggest_kind'] == 'embeddings'
    assert rows['up.safetensors']['suggest_kind'] == 'upscale_models'
    assert rows['q.gguf']['suggest_kind'] == 'diffusion_models'
    assert rows['lora.safetensors']['suggest_kind'] == 'loras' and rows['lora.safetensors']['suggest_from'] == 'civitai'
    assert rows['vae.safetensors']['suggest_kind'] == 'controlnet'
    assert rows['emb.safetensors']['civitai']['type'] == 'TextualInversion'
    assert rows['emb.safetensors']['base_model'] == 'SDXL'  # 0.18.0: the clean name; Civitai's own stays with it
    assert rows['emb.safetensors']['civitai']['base_model'] == 'SDXL 1.0'
    for t, want in (('LORA', 'loras'), ('DoRA', 'loras'), ('VAE', 'vae')):
        assert inbox.suggest_kind(lib, {'civitai': {'type': t}, 'kind': 'other', 'path': '', 'size': 0,
                                        'mtime': 0, 'format': 'safetensors'})[0] == want
    for hk, want in (('text_encoder', 'text_encoders'), ('clip_vision', 'clip_vision'), ('embedding', 'embeddings'),
                     ('upscaler', 'upscale_models'), ('controlnet', 'controlnet'), ('llm', ''), ('other', '')):
        assert inbox.suggest_kind(lib, {'civitai': None, 'kind': hk, 'path': '', 'size': 0, 'mtime': 0,
                                        'format': 'safetensors'})[0] == want


def test_target_root_setting(libs, tree, tmp_path):
    other = tmp_path / 'Comfy2' / 'models'
    other.mkdir(parents=True)
    lora(tree['dl'] / 'face.safetensors')
    lib = libs(roots=[Root(COMFY, 'ComfyUI', 'win', str(tree['comfy']), 'comfyui'),
                      Root('win-comfy-2', 'ComfyUI 2', 'win', str(other), 'comfyui')])
    ready_now(lib)
    r = lib.inbox_list()[0]
    assert r['suggest_root_id'] == '' and 'several ComfyUI folders' in r['why_not_ticked']
    with pytest.raises(ValueError):
        lib.set_inbox_target('nope')
    lib.set_inbox_target('win-comfy-2')
    s = lib.inbox_settings()
    assert s['target_root'] == 'win-comfy-2' and s['target_root_effective'] == 'win-comfy-2'
    assert {c['id'] for c in s['target_choices']} == {COMFY, 'win-comfy-2'}
    r = lib.inbox_list()[0]
    assert r['suggest_root_id'] == 'win-comfy-2' and r['ticked_by_default']


def test_already_have_and_maybe_unfinished(libs, tree):
    dl = tree['dl']
    lora(dl / 'dup.safetensors')
    shutil.copy2(dl / 'dup.safetensors', tree['comfy'] / 'loras' / 'dup.safetensors')
    headers_make(dl / 'cut.safetensors', LORA, cut=8)
    lib = libs()
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.start_hashing()
    wait_hash(lib)
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    d = rows['dup.safetensors']
    assert d['already_have'] and d['already_have'][0]['path'] == str(tree['comfy'] / 'loras' / 'dup.safetensors')
    assert not d['ticked_by_default'] and 'already' in d['why_not_ticked']
    c = rows['cut.safetensors']
    assert c['maybe_unfinished'] and not c['ticked_by_default'] and 'unfinished download' in c['why_not_ticked']
    plan = lib.inbox_plan_moves([{'key': d['key'], 'root_id': COMFY, 'folder': 'loras'},
                                 {'key': c['key'], 'root_id': COMFY, 'folder': 'loras'}])
    assert plan['included'] == 0 and plan['refused'] == 2
    assert 'Move it to Holding instead' in plan['items'][0]['refusal']
    assert 'unfinished download' in plan['items'][1]['refusal']


def test_keep_one_copy_never_keeps_or_removes_an_inbox_file(libs, tree):
    dl = tree['dl']
    lora(dl / 'dup.safetensors')
    shutil.copy2(dl / 'dup.safetensors', tree['comfy'] / 'loras' / 'dup.safetensors')
    shutil.copy2(dl / 'dup.safetensors', tree['comfy'] / 'loras' / 'dup2.safetensors')
    lib = libs()
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    ready_now(lib)
    lib.start_hashing()
    wait_hash(lib)
    inbox_key = 'win:' + str(dl / 'dup.safetensors')
    assert len(lib.duplicates()[0]['files']) == 3  # the inbox copy shows in Duplicates
    for rule in ('oldest', 'newest', 'shortest'):
        plan = lib.keep_one_plan(rule)
        assert len(plan) == 1
        e = plan[0]
        assert e['keeper_key'] != inbox_key and inbox_key not in e['delete_keys']
        assert any(x['key'] == inbox_key and 'Downloads inbox' in x['reason'] for x in e['left_alone'])
    row = lib._index.get('win:' + str(tree['comfy'] / 'loras' / 'dup.safetensors'))
    assert 'Downloads inbox' in batch.keeper_problem(lib, row, inbox_key, set())
    with pytest.raises(ValueError):
        lib.keep_one_plan('folder', inbox.ROOT_ID)
    # Move: never into the inbox
    p = lib.plan_action('move', key=row['key'], root_id=inbox.ROOT_ID, folder='')
    assert not p['ok'] and 'Downloads inbox' in p['refusal']


# ---------------------------------------------------------------- the batch move

def _items(rows, folder='loras', root_id=COMFY):
    return [{'key': r['key'], 'root_id': root_id, 'folder': folder} for r in rows]


def test_plan_refuses_unhashed_and_not_ready_files_and_the_fingerprint_follows_the_files(libs, tree):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    (dl / 'a.json').write_text('{}', encoding='utf-8')
    lib = libs()
    lib._inbox_tick(now=0)
    lib._hash.pause()  # hashing waits: the plan must refuse the unhashed file
    lib._inbox_tick(now=61)
    keys = ['win:' + str(dl / 'a.safetensors'), 'win:' + str(dl / 'b.safetensors')]
    plan = lib.inbox_plan_moves([{'key': k, 'root_id': COMFY, 'folder': 'loras'} for k in keys])
    assert plan['included'] == 0 and all('hashed' in i['refusal'] for i in plan['items'])
    lib.start_hashing(keys)
    wait_hash(lib)
    items = [{'key': k, 'root_id': COMFY, 'folder': 'loras'} for k in keys]
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 2 and plan['refused'] == 0 and plan['warnings'] == []
    assert plan['items'][0]['files'][1]['path'].endswith('a.json')
    assert plan['total_bytes'] == sum(os.path.getsize(dl / n) for n in ('a.safetensors', 'b.safetensors', 'a.json'))
    fp = plan['fingerprint']
    assert lib.inbox_plan_moves(items)['fingerprint'] == fp
    (dl / 'a.json').write_text('{"x": 1}', encoding='utf-8')
    assert lib.inbox_plan_moves(items)['fingerprint'] != fp
    with pytest.raises(PlanChanged):
        lib.inbox_move_many(items, fp)
    with pytest.raises(ValueError, match='fingerprint'):
        lib.inbox_move_many(items, None)
    # a file that is changing again is not ready: refused
    with open(dl / 'b.safetensors', 'ab') as f:
        f.write(b'z')
    lib._inbox_poller.poll(70)  # a poll only: the row is still there, the file is not ready
    plan = lib.inbox_plan_moves(items)
    assert plan['items'][1]['refusal'].startswith('It is not a finished download')
    lib._inbox_tick(now=71)  # the inbox scan: its row leaves the index
    plan = lib.inbox_plan_moves(items)
    assert plan['items'][1]['refusal'] == 'That file is not in the Downloads inbox any more.'
    # the same file twice
    plan = lib.inbox_plan_moves([items[0], dict(items[0])])
    assert plan['included'] == 1 and 'listed twice' in plan['items'][1]['refusal']


def test_same_side_batch_move_history_and_log(libs, tree, tmp_path):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    (dl / 'a.preview.png').write_bytes(b'png')
    lora(dl / 'b.safetensors', 2)
    lib = libs()
    ready_now(lib)
    rows = lib.inbox_list()
    items = _items(rows)
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 2 and not any(i['cross'] for i in plan['items'])
    lib.inbox_move_many(items, plan['fingerprint'])
    st = wait_action(lib)
    last = st['last']
    assert last['op'] == inbox.OP and last['ok'], st
    assert [d['name'] for d in last['done']] == ['a.safetensors', 'b.safetensors'] and last['not_done'] == []
    assert 'batch_done' not in st and 'batch_total' not in st
    loras = tree['comfy'] / 'loras'
    assert sorted(os.listdir(loras)) == ['a.preview.png', 'a.safetensors', 'b.safetensors']
    assert os.listdir(dl) == []
    row = lib.file('win:' + str(loras / 'a.safetensors'))
    assert row['root_id'] == COMFY and row['kind'] == 'lora' and row['hash_state'] == 'done'
    assert lib.inbox_list() == []
    lines = log_lines(tmp_path)
    bstart = [x for x in lines if x['event'] == 'start' and x['op'] == inbox.OP]
    assert len(bstart) == 1
    bid = bstart[0]['action']
    moves = [x for x in lines if x['event'] == 'start' and x['op'] == 'move']
    assert len(moves) == 2 and all(x['batch'] == bid for x in moves)
    hist = lib.action_history()
    top = [h for h in hist if h['op'] == inbox.OP]
    assert len(top) == 1 and top[0]['label'] == 'Move from Downloads (batch)' and top[0]['batch'] == bid
    assert top[0]['result'] == 'done'
    assert sum(1 for h in hist if h['op'] == 'move' and h['batch'] == bid) == 2


def test_cancel_between_files_and_first_failure_stop(libs, tree, monkeypatch):
    dl = tree['dl']
    for i, n in enumerate('abc'):
        lora(dl / (n + '.safetensors'), i + 1)
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    real = Library._run_one

    def cancel_after_first(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        self._act_cancel.set()
        return out

    monkeypatch.setattr(Library, '_run_one', cancel_after_first)
    lib.inbox_move_many(items, lib.inbox_plan_moves(items)['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'cancelled'
    assert [d['name'] for d in last['done']] == ['a.safetensors']
    assert [d['name'] for d in last['not_done']] == ['b.safetensors', 'c.safetensors']
    assert 'moved before this stay moved' in last['message']
    monkeypatch.setattr(Library, '_run_one', real)
    # first failure: the second file's target name is taken after the plan
    lib._inbox_tick(now=200)
    rows = lib.inbox_list()
    assert [r['name'] for r in rows] == ['b.safetensors', 'c.safetensors']
    items = _items(rows)
    fp = lib.inbox_plan_moves(items)['fingerprint']

    def block_second(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        lora(tree['comfy'] / 'loras' / 'c.safetensors', 9)
        return out

    monkeypatch.setattr(Library, '_run_one', block_second)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and [d['name'] for d in last['done']] == ['b.safetensors']
    assert (dl / 'c.safetensors').exists() and 'c.safetensors was not moved' in last['message']


def test_a_file_that_changed_between_plan_and_run_stops_the_batch(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    (dl / 'b.json').write_text('{}', encoding='utf-8')
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real = Library._run_one

    def change_second(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        (dl / 'b.json').write_text('{"changed": true}', encoding='utf-8')
        return out

    monkeypatch.setattr(Library, '_run_one', change_second)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'changed' and 'side files changed' in last['message']
    assert (dl / 'b.safetensors').exists() and not (dl / 'a.safetensors').exists()


def test_a_same_stem_pair_moves_with_the_side_files_going_to_the_second(libs, tree, make_gguf):
    dl = tree['dl']
    lora(dl / 'x.safetensors')
    make_gguf(dl / 'x.gguf', tensor_count=0)
    (dl / 'x.json').write_text('{}', encoding='utf-8')
    lib = libs()
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    assert rows['x.safetensors']['shared'] == 'x.gguf'
    items = [{'key': rows['x.safetensors']['key'], 'root_id': COMFY, 'folder': 'loras'},
             {'key': rows['x.gguf']['key'], 'root_id': COMFY, 'folder': 'loras'}]
    lib.inbox_move_many(items, lib.inbox_plan_moves(items)['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert sorted(os.listdir(tree['comfy'] / 'loras')) == ['x.gguf', 'x.json', 'x.safetensors']


def test_cross_drive_move_copies_holds_the_original_and_cleans_a_failed_copy(libs, tree, tmp_path, monkeypatch):
    monkeypatch.setattr(fsops, 'same_fs', lambda a, b: False)
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 2 and all(i['cross'] for i in plan['items'])
    assert any('freed only when the holding folder is emptied' in w for w in plan['warnings'])
    # the copy of the second file goes wrong: it stops there, the first stays moved, no partial is left
    real_read = fsops._readinto

    def corrupt(f, buf, phase):
        n = real_read(f, buf, phase)
        if n and phase == 'copy' and str(getattr(f, 'name', '')).endswith('b.safetensors') and n > 10:
            buf[5] ^= 0xFF
        return n

    monkeypatch.setattr(fsops, '_readinto', corrupt)
    lib.inbox_move_many(items, plan['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and [d['name'] for d in last['done']] == ['a.safetensors'], last
    loras = tree['comfy'] / 'loras'
    assert sorted(os.listdir(loras)) == ['a.safetensors']
    assert (dl / 'b.safetensors').exists() and not (dl / 'a.safetensors').exists()
    held = lib.held()
    assert len(held) == 1 and held[0]['reason'] == 'move-source'
    lines = log_lines(tmp_path)
    bid = [x for x in lines if x['op'] == inbox.OP][0]['action']
    copies = [x for x in lines if x['event'] == 'start' and x['op'] == 'move']
    assert len(copies) == 2 and all(x['batch'] == bid and x['partials'] for x in copies)
    assert not any('.rulz-partial-' in n for n in os.listdir(loras))


def test_the_startup_note_names_an_unfinished_inbox_move_and_its_half_copy(libs, tree, tmp_path, caplog):
    d = tmp_path / 'data'
    d.mkdir(exist_ok=True)
    part = str(tree['comfy'] / 'loras' / 'a.safetensors.rulz-partial-0123456789ab')
    lines = [{'event': 'start', 'action': 'b1', 'op': inbox.OP, 'kind': inbox.OP, 'side': 'win',
              'paths': [str(tree['dl'] / 'a.safetensors')], 'sizes': [10], 'target': '', 'partials': [],
              'entries': [], 'time': time.time()},
             {'event': 'start', 'action': 'f1', 'op': 'move', 'kind': 'copy', 'side': 'win',
              'paths': [str(tree['dl'] / 'a.safetensors')], 'sizes': [10],
              'target': str(tree['comfy'] / 'loras' / 'a.safetensors'),
              'partials': [part], 'entries': [], 'batch': 'b1', 'time': time.time()}]
    (d / 'actions.log').write_text(''.join(json.dumps(x) + '\n' for x in lines), encoding='utf-8')
    with caplog.at_level('WARNING'):
        lib = libs()
    msgs = [r.getMessage() for r in caplog.records]
    assert any('a Downloads inbox move did not finish' in m for m in msgs)
    assert any('a file action did not finish' in r.getMessage() and part in r.args[2] for r in caplog.records
               if isinstance(r.args, tuple) and len(r.args) == 3)
    hist = lib.action_history()
    top = [h for h in hist if h['op'] == inbox.OP][0]
    assert top['result'] == 'unfinished' and top['batch'] == 'b1' and top['label'] == 'Move from Downloads (batch)'
    assert [h['batch'] for h in hist if h['op'] == 'move'] == ['b1']


# ---------------------------------------------------------------- Windows Downloads -> WSL ComfyUI (fake agent)

WSL_MODELS = '/home/u/ComfyUI/models'


class FakeWsl:
    """Answers the WSL side of a cross move: copy (dry run and real, into a local folder standing in for WSL), free
    and the holding listing. The Windows side (the hold of the original) runs for real."""

    def __init__(self, lib, local: Path, free: int = 10 ** 13, fail_hold: bool = False):
        self.lib, self.local, self.free, self.fail_hold = lib, local, free, fail_hold
        self.calls = []
        self.devs: dict = {}
        self.whole_seconds = False
        self.real = lib._op
        lib._op = self.op

    def to_local(self, wsl_path: str) -> Path:
        assert wsl_path.startswith(WSL_MODELS)
        return self.local / wsl_path[len(WSL_MODELS):].lstrip('/')

    def op(self, side, req, cancel=None, track=False, notify=None):
        if side != 'wsl':
            if self.fail_hold and req['op'] == 'hold' and not req.get('dry_run') and req.get('reason') == 'move-source':
                raise OpFailed('os', 'the holding folder is not writable (test)')
            return self.real(side, req, cancel, track, notify)
        self.calls.append(dict(req))
        if req['op'] == 'free':
            return {'free': self.free}
        if req['op'] == 'stat':  # every folder on one device unless the test says otherwise
            return {'exists': False, 'dev': {d: self.devs.get(d, 7) for d in req.get('dev_of') or []}}
        if req['op'] == 'held-list':
            return {'entries': []}
        assert req['op'] == 'copy', req
        src = self.lib._mnt_to_win(req['src'])
        found, shared = fsops.side_files(src)
        files = [(src, True)] + [(p, False) for p, _ in found]
        mnt_dir = req['src'].rsplit('/', 1)[0]
        listed = []
        for p, model in files:
            st = os.stat(p)
            listed.append({'path': mnt_dir + '/' + os.path.basename(p), 'size': st.st_size, 'model': model,
                           'ident': {'size': st.st_size, 'ino': 1, 'dev': 2,
                                     # drvfs gives Linux whole-second mtimes of /mnt paths
                                     'mtime_ns': st.st_mtime_ns // 10 ** 9 * 10 ** 9 if self.whole_seconds
                                     else st.st_mtime_ns}})
        if req.get('dry_run'):
            return {'files': listed, 'shared': shared,
                    'partials': [req['dest_dir'] + '/' + os.path.basename(p) + '.rulz-partial-' + req['op_id']
                                 for p, _ in files]}
        dest = self.to_local(req['dest_dir'])
        dest.mkdir(parents=True, exist_ok=True)
        sources_ = []
        for p, _ in files:
            shutil.copyfile(p, dest / os.path.basename(p))
            st = os.stat(p)
            sources_.append({'name': os.path.basename(p), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns})
        st = os.stat(dest / os.path.basename(src))
        return {'size': st.st_size, 'mtime': st.st_mtime, 'sources': sources_,
                'real_path': req['dest_dir'] + '/' + os.path.basename(src)}


@pytest.fixture
def wsl_lib(libs):
    def make():
        lib = libs(roots=[Root('wsl-comfy', 'ComfyUI (WSL)', 'wsl', WSL_MODELS, 'comfyui')])
        lib._active = 'Test'
        return lib
    return make


def test_cross_side_move_to_wsl_with_a_fake_agent(wsl_lib, tree, tmp_path):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    (dl / 'a.json').write_text('{}', encoding='utf-8')
    lib = wsl_lib()
    fake = FakeWsl(lib, tmp_path / 'wslfs')
    ready_now(lib)
    rows = lib.inbox_list()
    assert rows[0]['suggest_root_id'] == 'wsl-comfy' and rows[0]['ticked_by_default']
    items = _items(rows, root_id='wsl-comfy')
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 1 and plan['items'][0]['cross'], plan
    assert plan['items'][0]['target'] == WSL_MODELS + '/loras/a.safetensors'
    assert any('freed only when' in w for w in plan['warnings'])
    assert plan['total_bytes'] == os.path.getsize(dl / 'a.safetensors') + 2
    assert any(c['op'] == 'free' for c in fake.calls)
    assert lib.inbox_plan_moves(items)['fingerprint'] == plan['fingerprint']  # op_id is not in it
    lib.inbox_move_many(items, plan['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert sorted(os.listdir(tmp_path / 'wslfs' / 'loras')) == ['a.json', 'a.safetensors']
    assert not (dl / 'a.safetensors').exists() and not (dl / 'a.json').exists()
    row = lib.file('wsl:' + WSL_MODELS + '/loras/a.safetensors')
    assert row['root_id'] == 'wsl-comfy' and row['kind'] == 'lora' and row['hash_state'] == 'done'
    assert [h['reason'] for h in lib.held()] == ['move-source']


def test_free_space_at_the_target_is_summed_over_the_list(wsl_lib, tree, tmp_path):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    lib = wsl_lib()
    size = os.path.getsize(dl / 'a.safetensors')
    fake = FakeWsl(lib, tmp_path / 'wslfs', free=fsops.FREE_MARGIN + size + size // 2)
    ready_now(lib)
    items = _items(lib.inbox_list(), root_id='wsl-comfy')
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 1 and plan['items'][0]['included']
    assert 'Not enough free space' in plan['items'][1]['refusal']
    fake.free = 0
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 0 and all('Not enough free space' in i['refusal'] for i in plan['items'])


def test_a_cross_move_that_dies_between_copy_and_hold_stops_the_batch(wsl_lib, tree, tmp_path):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    lib = wsl_lib()
    FakeWsl(lib, tmp_path / 'wslfs', fail_hold=True)
    ready_now(lib)
    items = _items(lib.inbox_list(), root_id='wsl-comfy')
    lib.inbox_move_many(items, lib.inbox_plan_moves(items)['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done'] == []
    assert 'Both copies are there now' in last['message']
    assert [d['name'] for d in last['not_done']] == ['a.safetensors', 'b.safetensors']
    assert (dl / 'a.safetensors').exists() and (tmp_path / 'wslfs' / 'loras' / 'a.safetensors').exists()
    assert not (tmp_path / 'wslfs' / 'loras' / 'b.safetensors').exists()  # the batch stopped at the first file


# ---------------------------------------------------------------- review fixes (round 1)

def test_fix1_a_download_that_resumes_after_it_was_ready_is_refused_and_not_ready(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    lora(dl / 'c.safetensors', 3)
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    # in the plan: a partial file for it appeared since the last poll (aria2's control file)
    (dl / 'c.safetensors.aria2').write_bytes(b'x')
    plan = lib.inbox_plan_moves(items)
    assert 'started downloading again' in plan['items'][2]['refusal']
    assert plan['items'][0]['included'] and plan['items'][1]['included']
    assert str(dl / 'c.safetensors') not in lib._inbox_poller.ready
    (dl / 'c.safetensors.aria2').unlink()
    # in the plan: the file itself grew since the last poll
    with open(dl / 'b.safetensors', 'ab') as f:
        f.write(b'z')
    plan = lib.inbox_plan_moves(items[:2])
    assert plan['included'] == 1 and 'started downloading again' in plan['items'][1]['refusal']
    # right before the move: the batch stops at the file that started again
    lib._inbox_tick(now=100)
    lib._inbox_tick(now=200)
    wait_hash(lib)
    rows = lib.inbox_list()
    assert [r['name'] for r in rows] == ['a.safetensors', 'b.safetensors', 'c.safetensors']
    items = _items(rows)
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real = Library._run_one

    def resume_second(self, info, batch=None, before=None):
        if info['row']['name'] == 'b.safetensors':
            (dl / 'Unconfirmed 9.crdownload').write_bytes(b'chrome is writing')
        return real(self, info, batch, before)

    monkeypatch.setattr(Library, '_run_one', resume_second)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and [d['name'] for d in last['done']] == ['a.safetensors']
    nd = {d['name']: d['why'] for d in last['not_done']}
    assert 'Another download' in nd['b.safetensors']
    assert nd['c.safetensors'] == 'Not started: the batch stopped before this file.'
    assert (dl / 'b.safetensors').exists() and str(dl / 'b.safetensors') not in lib._inbox_poller.ready


def test_fix2_side_files_of_a_same_stem_pair_are_bound(libs, tree, make_gguf, monkeypatch):
    dl = tree['dl']
    lora(dl / 'x.safetensors')
    make_gguf(dl / 'x.gguf', tensor_count=0)
    (dl / 'x.json').write_text('{}', encoding='utf-8')
    lib = libs()
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    # only x.gguf in the batch; x.safetensors leaves by another way: the side files it takes now were never bound
    items = [{'key': rows['x.gguf']['key'], 'root_id': COMFY, 'folder': 'loras'}]
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real_slot = Library._take_slot

    def move_sibling_away(self, op, name, allow_scan=False):  # after the confirm's plan, before the worker
        out = real_slot(self, op, name, allow_scan)
        os.replace(dl / 'x.safetensors', tree['comfy'] / 'x.safetensors')
        return out

    monkeypatch.setattr(Library, '_take_slot', move_sibling_away)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    monkeypatch.setattr(Library, '_take_slot', real_slot)
    assert not last['ok'] and 'side files changed' in last['message'] and (dl / 'x.gguf').exists()
    os.replace(tree['comfy'] / 'x.safetensors', dl / 'x.safetensors')
    lib._inbox_tick(now=300)
    lib._inbox_tick(now=400)
    wait_hash(lib)
    # both in the batch, but the shared side file changes after the first moved: refused
    rows = {r['name']: r for r in lib.inbox_list()}
    items = [{'key': rows['x.safetensors']['key'], 'root_id': COMFY, 'folder': 'loras'},
             {'key': rows['x.gguf']['key'], 'root_id': COMFY, 'folder': 'loras'}]
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real = Library._run_one

    def change_json(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        (dl / 'x.json').write_text('{"changed": 1}', encoding='utf-8')
        return out

    monkeypatch.setattr(Library, '_run_one', change_json)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and [d['name'] for d in last['done']] == ['x.safetensors']
    assert 'side files changed' in last['not_done'][0]['why'] and (dl / 'x.gguf').exists()


def test_fix3_overlaps_are_compared_where_folders_really_lead(libs, tree, tmp_path, monkeypatch):
    import _winapi
    lib = libs(inbox_path='')
    link = tmp_path / 'LinkToLoras'
    _winapi.CreateJunction(str(tree['comfy'] / 'loras'), str(link))
    with pytest.raises(ValueError, match='inside ComfyUI'):
        lib.set_inbox(str(link))
    link2 = tmp_path / 'LinkToData'
    (tmp_path / 'data').mkdir(exist_ok=True)
    _winapi.CreateJunction(str(tmp_path / 'data'), str(link2))
    with pytest.raises(ValueError, match="app's own data folder"):
        lib.set_inbox(str(link2))
    # the other way round: a new source that is a junction into the inbox
    lib.set_inbox(str(tree['dl']))
    (tree['dl'] / 'sub').mkdir()
    link3 = tmp_path / 'LinkIntoDownloads'
    _winapi.CreateJunction(str(tree['dl'] / 'sub'), str(link3))
    with pytest.raises(ValueError, match='inside the Downloads inbox'):
        lib.add_root('win', str(link3))
    with pytest.raises(ValueError, match='Downloads inbox'):
        lib.add_workflow_folder('win', str(link3))
    # a folder whose real location cannot be told is refused
    lib.set_inbox('')
    other = tmp_path / 'Other'
    other.mkdir()

    def broken(p, *a, **k):
        raise OSError(22, 'cannot resolve')

    monkeypatch.setattr(os.path, 'realpath', broken)
    with pytest.raises(ValueError, match='real location'):
        lib.set_inbox(str(other))


def test_fix4_a_stored_inbox_row_that_is_not_ready_is_left_alone(libs, tree, monkeypatch, tmp_path):
    from rulz_model_library import picklescan
    dl = tree['dl']
    lora(dl / 'face.safetensors')
    (dl / 'old.ckpt').write_bytes(b'PK\x03\x04' + b'\x00' * 100)
    lib = libs()
    lib._inbox_tick(now=0)
    lib._hash.pause()
    lib._inbox_tick(now=61)
    key = 'win:' + str(dl / 'face.safetensors')
    assert lib._index.get(key) and not lib._index.get(key)['sha256']
    lib.close()
    lib2 = libs()  # a restart: the rows stay, nothing is ready for 60 s
    row = lib2._index.get(key)
    assert row is not None
    for op in ('delete', 'rename'):
        p = lib2.plan_action(op, key=key, new_name='other.safetensors')
        assert not p['ok'] and 'not a finished download' in p['refusal']
    p = lib2.plan_action('move', key=key, root_id=COMFY, folder='loras')
    assert not p['ok'] and 'not a finished download' in p['refusal']
    lib2._hash.pause()
    lib2.start_hashing()
    assert key not in lib2._hash.queued_keys()
    lib2.start_hashing([key])
    assert key not in lib2._hash.queued_keys()
    assert all(r['root_id'] != inbox.ROOT_ID for r in lib2._pickle_candidates(set()))
    lib2._index.set_hash('win', row['real_path'], 'ab' * 32, row['size'], row['mtime'])
    with pytest.raises(ValueError, match='not finished'):
        lib2.civitai_lookup(key)
    asked = []
    from rulz_model_library import civitai
    monkeypatch.setattr(civitai, 'lookup', lambda sha, index, force=False: asked.append(sha) or {})
    lib2._civitai_worker()
    assert 'ab' * 32 not in asked
    # once ready again, everything works (the row and its hash were kept)
    lib2._hash.resume()
    lib2._inbox_tick(now=0)
    lib2._inbox_tick(now=61)
    wait_hash(lib2)
    assert lib2.plan_action('delete', key=key)['ok']
    assert not inbox.not_ready(lib2, lib2._index.get('win:' + str(dl / 'old.ckpt')))
    assert {r['name'] for r in lib2.inbox_list()} == {'face.safetensors', 'old.ckpt'}


def test_fix5_a_download_that_resumes_during_the_header_read_is_not_indexed(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lib = libs()
    lib._inbox_tick(now=0)
    real = headers.inspect_file

    def resume(path, fmt, size=-1):
        out = real(path, fmt, size)
        with open(path, 'ab') as f:
            f.write(b'more bytes arrive')
        return out

    monkeypatch.setattr(headers, 'inspect_file', resume)
    lib._inbox_tick(now=61)
    assert not inbox_rows(lib)
    assert lib._hash.queued_keys() == set() and lib._hash.current_key() is None


def test_fix6_the_result_names_refused_files_and_why_each_file_was_not_moved(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    headers_make(dl / 'cut.safetensors', LORA, cut=8)
    lib = libs()
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    items = _items([rows['a.safetensors'], rows['cut.safetensors'], rows['b.safetensors']])
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 2 and plan['refused'] == 1
    real = Library._run_one

    def fail_first(self, info, batch=None, before=None):
        def refuse():
            raise OpFailed('changed', 'refused for the test')
        return real(self, info, batch, refuse)

    monkeypatch.setattr(Library, '_run_one', fail_first)
    lib.inbox_move_many(items, plan['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done'] == []
    assert last['not_done'] == [
        {'name': 'a.safetensors', 'path': str(dl / 'a.safetensors'), 'key': rows['a.safetensors']['key'],
         'why': 'refused for the test'},
        {'name': 'b.safetensors', 'path': str(dl / 'b.safetensors'), 'key': rows['b.safetensors']['key'],
         'why': 'Not started: the batch stopped before this file.'}]
    assert [r['name'] for r in last['refused']] == ['cut.safetensors']
    assert 'unfinished download' in last['refused'][0]['why'] and last['refused'][0]['key'] == rows['cut.safetensors']['key']


# ---------------------------------------------------------------- review fixes (round 2: Antigravity, Grok)

import struct  # noqa: E402
import threading  # noqa: E402
import zipfile  # noqa: E402


def _gstr(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def whole_gguf(path, cut=0):
    """A GGUF with one F32 tensor of 8 values in its table and its data (32 bytes) after the aligned start."""
    out = b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 1, 1)
    out += _gstr('general.architecture') + struct.pack('<I', 8) + _gstr('flux')
    out += _gstr('w') + struct.pack('<I', 1) + struct.pack('<Q', 8) + struct.pack('<IQ', 0, 0)
    out += b'\x00' * ((-len(out)) % 32)
    out += b'\x01' * 32
    if cut:
        out = out[:-cut]
    Path(path).write_bytes(out)
    return Path(path)


def test_fix7_set_inbox_waits_for_any_file_action_and_nothing_starts_after_close(libs, tree, monkeypatch):
    lib = libs(inbox_path='')
    with lib._lock:
        lib._act.update(running=True, op='move')
    with pytest.raises(ValueError, match='A file action is running'):
        lib.set_inbox(str(tree['dl']))
    with lib._lock:
        lib._act.update(op='auto-empty')  # it only touches holding folders
    lib.set_inbox(str(tree['dl']))
    with lib._lock:
        lib._act.update(running=False, op='')
    # the saved setting counts for the overlap check before configure takes it up
    lib.set_inbox('')
    monkeypatch.setattr(inbox, 'configure', lambda lib_: None)
    lib.set_inbox(str(tree['dl']))
    (tree['dl'] / 'sub').mkdir()
    with pytest.raises(ValueError, match='Downloads inbox'):
        lib.add_root('win', str(tree['dl'] / 'sub'))
    monkeypatch.undo()
    # after close, configure starts no poller thread
    lib2 = libs()
    lib2.INBOX_THREAD_IN_TESTS = True
    lib2.close()
    inbox.configure(lib2)
    assert not inbox.thread_alive(lib2)


def test_fix15_a_poller_thread_that_does_not_end_keeps_its_handle_and_the_index_open(libs, tree, monkeypatch):
    lib = libs()
    release = threading.Event()
    t = threading.Thread(target=release.wait, args=(30,), daemon=True)
    t.start()
    lib._inbox_thread, lib._inbox_stop = t, threading.Event()
    monkeypatch.setattr(inbox, 'STOP_WAIT', 0.2)
    assert inbox.stop_thread(lib) is False and lib._inbox_thread is t
    assert inbox.start_thread(lib) is False and lib._inbox_thread is t  # no second thread
    with pytest.raises(ValueError, match='still finishing'):
        lib.set_inbox('')
    closed = []
    real_close = lib._index.close
    monkeypatch.setattr(lib._index, 'close', lambda: closed.append(1))
    lib.close()
    assert closed == []  # left open under the living thread
    release.set()
    t.join(5)
    real_close()


def test_fix8_the_batch_pins_the_wsl_distro_for_each_file(libs, tree, monkeypatch):
    lora(tree['dl'] / 'a.safetensors')
    lib = libs()
    lib._active = 'Test'
    ready_now(lib)
    items = _items(lib.inbox_list())
    fp = lib.inbox_plan_moves(items)['fingerprint']
    seen = []
    real = Library._run_one

    def spy(self, info, batch=None, before=None):
        seen.append(getattr(self._op_pin, 'distro', ''))
        return real(self, info, batch, before)

    monkeypatch.setattr(Library, '_run_one', spy)
    lib.inbox_move_many(items, fp)
    assert wait_action(lib)['last']['ok']
    assert seen == ['Test'] and getattr(lib._op_pin, 'distro', '') == ''


def test_fix9_cancel_after_the_plan_and_a_destination_turned_off_stop_the_move(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real_plan = Library._plan

    def cancel_after_plan(self, *a, **k):
        out = real_plan(self, *a, **k)
        if a and a[0] == 'move' and self._act['running']:
            self._act_cancel.set()
        return out

    monkeypatch.setattr(Library, '_plan', cancel_after_plan)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'cancelled' and last['done'] == []
    assert (dl / 'a.safetensors').exists()
    monkeypatch.undo()
    # the destination turned off between the plan and the move: refused right before it
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real = Library._run_one

    def turn_off(self, info, batch=None, before=None):
        self._settings = dataclasses_replace(self._settings, roots=[
            Root(COMFY, 'ComfyUI', 'win', str(tree['comfy']), 'comfyui', enabled=False)])
        return real(self, info, batch, before)

    monkeypatch.setattr(Library, '_run_one', turn_off)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'turned off' in last['not_done'][0]['why'] and (dl / 'a.safetensors').exists()


def dataclasses_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


def test_fix10_an_aria2_download_waits_a_full_minute_after_its_control_file_goes(libs, tree):
    dl = tree['dl']
    lora(dl / 'big.safetensors')  # aria2 pre-allocates the full size and keeps it steady
    (dl / 'big.safetensors.aria2').write_bytes(b'ctl')
    lib = libs()
    lib._inbox_tick(now=0)
    lib._inbox_tick(now=100)
    assert waiting_reasons(lib)['big.safetensors'] == 'partial'
    (dl / 'big.safetensors.aria2').unlink()
    lib._inbox_tick(now=101)
    assert waiting_reasons(lib)['big.safetensors'] == 'changing'
    lib._inbox_tick(now=150)
    assert str(dl / 'big.safetensors') not in lib._inbox_poller.ready
    lib._inbox_tick(now=162)
    assert str(dl / 'big.safetensors') in lib._inbox_poller.ready


def test_fix11_suggestions_unmapped_civitai_types_ss_meta_and_text_encoders(libs, tree):
    dl = tree['dl']
    lora(dl / 'motion.safetensors')
    headers_make(dl / 'ssdiff.safetensors', {'model.diffusion_model.x': ('F32', [2])},
                 meta={'ss_network_module': 'networks.lora'})
    headers_make(dl / 'te.safetensors', {'text_encoder.x': ('F32', [2]), 'transformer.y': ('F32', [3])})
    lib = libs()
    ready_now(lib)
    _civ(lib, 'win:' + str(dl / 'motion.safetensors'), 'MotionModule')
    rows = {r['name']: r for r in lib.inbox_list()}
    assert rows['motion.safetensors']['suggest_kind'] == ''  # not a header guess either
    assert lib._index.get('win:' + str(dl / 'ssdiff.safetensors'))['kind'] == 'lora'  # the Library's kind stays
    assert rows['ssdiff.safetensors']['suggest_kind'] == 'diffusion_models'  # not loras
    assert not headers.tensor_facts(str(dl / 'te.safetensors'), 'safetensors')['diffusion_only']


def test_fix12_free_space_is_summed_per_disk_not_per_source(libs, tree, tmp_path):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    other = '/home/u/Other/models'
    lib = libs(roots=[Root('wsl-comfy', 'ComfyUI (WSL)', 'wsl', WSL_MODELS, 'comfyui'),
                      Root('wsl-other', 'Other (WSL)', 'wsl', other, 'comfyui')])
    lib._active = 'Test'
    ready_now(lib)
    size = os.path.getsize(dl / 'a.safetensors')
    fake = FakeWsl(lib, tmp_path / 'wslfs', free=fsops.FREE_MARGIN + size + 10)
    rows = {r['name']: r for r in lib.inbox_list()}
    items = [{'key': rows['a.safetensors']['key'], 'root_id': 'wsl-comfy', 'folder': 'loras'},
             {'key': rows['b.safetensors']['key'], 'root_id': 'wsl-other', 'folder': 'loras'}]
    plan = lib.inbox_plan_moves(items)  # both on one disk: room for one
    assert plan['included'] == 1 and 'Not enough free space' in plan['items'][1]['refusal']
    assert any(c['op'] == 'free' and c['path'] == other + '/loras' for c in fake.calls) or \
        any(c['op'] == 'free' and c['path'] == WSL_MODELS + '/loras' for c in fake.calls)
    fake.devs = {WSL_MODELS + '/loras': 1, other + '/loras': 2}  # two disks: room for each
    assert lib.inbox_plan_moves(items)['included'] == 2


def test_fix13_the_tensor_cache_survives_a_clear_and_save_settings_keeps_the_inbox(libs, tree, monkeypatch):
    dl = tree['dl']
    headers_make(dl / 'unet.safetensors', {'model.diffusion_model.x': ('F32', [5])})
    lib = libs()
    ready_now(lib)
    real = headers.tensor_facts

    def clearing(path, fmt):
        out = real(path, fmt)
        lib._inbox_tensor_cache.clear()
        return out

    monkeypatch.setattr(headers, 'tensor_facts', clearing)
    rec = lib.file('win:' + str(dl / 'unet.safetensors'))
    assert inbox._tensor_facts(lib, rec)['diffusion_only'] is True
    s = lib.settings()
    with pytest.raises(ValueError, match='not a source'):
        lib.save_settings(dataclasses_replace(s, roots=list(s.roots) + [
            Root('x', 'X', 'win', str(tree['dl']), 'downloads')]))
    with pytest.raises(ValueError, match='not a source'):
        lib.save_settings(dataclasses_replace(s, roots=list(s.roots) + [
            Root(inbox.ROOT_ID, 'X', 'win', str(tree['dl']), 'custom')]))
    lib.save_settings(dataclasses_replace(s, inbox_path='', inbox_target_root='nope', hash_auto=True))
    assert lib.settings().inbox_path == str(tree['dl']) and lib.settings().inbox_target_root == ''
    assert lib.settings().hash_auto is True


def test_fix14_inbox_files_must_prove_they_are_whole(libs, tree, make_gguf):
    dl = tree['dl']
    whole_gguf(dl / 'whole.gguf')
    whole_gguf(dl / 'cut.gguf', cut=8)
    make_gguf(dl / 'stub.gguf')  # header only: the tensor table is missing
    with zipfile.ZipFile(dl / 'whole.ckpt', 'w') as z:  # torch.save's zip (.pt under 1 MB is not a model)
        z.writestr('archive/data.pkl', b'\x80\x02}q\x00.')
        z.writestr('archive/data/0', b'\x00' * 2048)
    data = (dl / 'whole.ckpt').read_bytes()
    (dl / 'cut.ckpt').write_bytes(data[:-30])
    (dl / 'pickle.ckpt').write_bytes(b'\x80\x02}q\x00.' + b'\x00' * 2048)
    (dl / 'model.onnx').write_bytes(b'\x08\x07' + b'\x00' * 2048)
    for n in ('whole.gguf', 'whole.ckpt'):
        assert headers.inbox_unfinished(str(dl / n), n.split('.')[1]) == '', n
    for n in ('cut.gguf', 'stub.gguf', 'cut.ckpt', 'pickle.ckpt', 'model.onnx'):
        assert headers.inbox_unfinished(str(dl / n), n.split('.')[1]) != '', n
    lib = libs()
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    assert not rows['whole.gguf']['maybe_unfinished'] and rows['whole.gguf']['hash_state'] == 'done'
    assert not rows['whole.ckpt']['maybe_unfinished']
    for n in ('cut.gguf', 'stub.gguf', 'cut.ckpt', 'pickle.ckpt', 'model.onnx'):
        assert rows[n]['maybe_unfinished'] and not rows[n]['ticked_by_default'], n
        assert rows[n]['hash_state'] != 'done', n  # never hashed as if finished
    plan = lib.inbox_plan_moves([{'key': rows['stub.gguf']['key'], 'root_id': COMFY, 'folder': 'loras'}])
    assert plan['included'] == 0 and 'unfinished download' in plan['items'][0]['refusal']
    # a regular source judges the same stub as before (the inbox rule is the inbox's only)
    make_gguf(tree['comfy'] / 'loras' / 'stub.gguf')
    header, error = headers.inspect_file(str(tree['comfy'] / 'loras' / 'stub.gguf'), 'gguf')
    assert error == ''


def test_fix16_junction_inbox_and_reparse_point_files_are_refused(libs, tree, tmp_path, monkeypatch):
    import _winapi
    lib = libs(inbox_path='')
    (tmp_path / 'Plain').mkdir()
    _winapi.CreateJunction(str(tmp_path / 'Plain'), str(tmp_path / 'Jn'))
    with pytest.raises(ValueError, match='link or junction'):
        lib.set_inbox(str(tmp_path / 'Jn'))
    lib.set_inbox(str(tree['dl']))
    lora(tree['dl'] / 'cloud.safetensors', 3)
    lora(tree['dl'] / 'local.safetensors')
    cloud = os.path.getsize(tree['dl'] / 'cloud.safetensors')
    assert cloud != os.path.getsize(tree['dl'] / 'local.safetensors')
    real = fsops._is_reparse
    monkeypatch.setattr(fsops, '_is_reparse', lambda st: st.st_size == cloud or real(st))  # a OneDrive placeholder
    lib._inbox_poller.created = 0.0
    ready_now(lib)
    assert {r['name'] for r in lib.inbox_list()} == {'local.safetensors'}
    assert 'cloud.safetensors' not in waiting_reasons(lib)


def test_fix11_an_ss_adapter_without_known_markers_stays_a_lora(libs, tree):
    dl = tree['dl']
    headers_make(dl / 'glora.safetensors', {'lora_unet_x.a1.weight': ('F32', [2]), 'lora_unet_x.b1.weight': ('F32', [2])},
                 meta={'ss_network_module': 'lycoris.kohya'})
    lib = libs()
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    assert rows['glora.safetensors']['suggest_kind'] == 'loras'


def quant_gguf(path, cut=0):
    """A GGUF with one Q4_K tensor of 512 values: 2 blocks of 144 bytes."""
    out = b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 1, 2)
    out += _gstr('general.alignment') + struct.pack('<I', 4) + struct.pack('<I', 64)
    out += _gstr('tokenizer.ggml.tokens') + struct.pack('<I', 9) + struct.pack('<I', 8) + struct.pack('<Q', 3)
    out += _gstr('a') + _gstr('bb') + _gstr('ccc')
    out += _gstr('blk.0.w') + struct.pack('<I', 2) + struct.pack('<QQ', 256, 2) + struct.pack('<IQ', 12, 0)
    out += b'\x00' * ((-len(out)) % 64)
    out += b'\x02' * 288
    Path(path).write_bytes(out[:-cut] if cut else out)
    return Path(path)


def test_fix14_a_block_quantized_gguf_is_measured_by_its_blocks(tree):
    dl = tree['dl']
    quant_gguf(dl / 'q4k.gguf')
    quant_gguf(dl / 'q4k_cut.gguf', cut=1)
    assert headers.inbox_unfinished(str(dl / 'q4k.gguf'), 'gguf') == ''
    assert 'shorter' in headers.inbox_unfinished(str(dl / 'q4k_cut.gguf'), 'gguf')
    assert headers.GGML_TYPES[12] == (256, 144) and headers.GGML_TYPES[8] == (32, 34)


def test_fix4_hash_all_queues_other_sources_and_ready_inbox_files_together(libs, tree, monkeypatch):
    lora(tree['dl'] / 'a.safetensors')
    lora(tree['comfy'] / 'loras' / 'old.safetensors', 2)
    lib = libs()
    ready_now(lib)
    inbox_key = 'win:' + str(tree['dl'] / 'a.safetensors')
    calls = []
    monkeypatch.setattr(lib._hash, 'start', lambda keys=None, root_ids=None: calls.append((keys, root_ids)) or 0)
    monkeypatch.setattr(lib, '_hash_ok', lambda r: False)
    lib.start_hashing()
    assert calls[0] == (None, {COMFY}) and calls[1] == ([inbox_key], None)


def test_fix2_the_side_files_of_a_plan_read_as_the_stem_rule_reads_them(libs, tree):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    (dl / 'a.json').write_text('{}', encoding='utf-8')
    lib = libs()
    ready_now(lib)
    _answer, entries = inbox.plan(lib, _items(lib.inbox_list()))
    sides = inbox._stem_side_files(str(dl / 'a.safetensors'))
    assert sides and sides == inbox._side_sig(entries[0]['info'])


def _strings_gguf(path, count, strings=()):
    out = b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 0, 1)
    out += _gstr('tokenizer.ggml.tokens') + struct.pack('<I', 9) + struct.pack('<I', 8) + struct.pack('<Q', count)
    for s in strings:
        out += _gstr(s)
    Path(path).write_bytes(out + b'\x00' * 64)
    return str(path)


def test_security_a_hostile_gguf_string_count_is_refused_at_once(tree, monkeypatch):
    """Security review: a header claiming billions of strings must not keep the inbox walking the file."""
    t0 = time.monotonic()
    with pytest.raises(headers.HeaderError, match='not sane'):
        headers.gguf_data_end(_strings_gguf(tree['dl'] / 'huge.gguf', 2 ** 40))
    assert time.monotonic() - t0 < 2
    assert headers.inbox_unfinished(str(tree['dl'] / 'huge.gguf'), 'gguf') != ''  # shown as maybe unfinished
    monkeypatch.setattr(headers, 'GGUF_MAX_STRING_BYTES', 32)  # the byte cap stops a long walk too
    with pytest.raises(headers.HeaderError, match='too large'):
        headers.gguf_data_end(_strings_gguf(tree['dl'] / 'long.gguf', 5, ['x' * 20] * 5))


# ---------------------------------------------------------------- review fixes (round 3: Codex re-review)

def _gguf_one(path, ttype, dims, data_len, cut=0):
    out = b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 1, 0)
    out += _gstr('w') + struct.pack('<I', len(dims)) + struct.pack('<%dQ' % len(dims), *dims)
    out += struct.pack('<IQ', ttype, 0)
    out += b'\x00' * ((-len(out)) % 32)
    out += b'\x03' * data_len
    Path(path).write_bytes(out[:-cut] if cut else out)
    return str(path)


def test_fixA_gguf_unknown_types_odd_block_counts_and_huge_dims_are_not_whole(tree):
    dl = tree['dl']
    assert headers.inbox_unfinished(_gguf_one(dl / 'f32.gguf', 0, [8], 32), 'gguf') == ''
    # a type whose size is not known: even cut right at the start of its data it cannot pass
    why = headers.inbox_unfinished(_gguf_one(dl / 'unk.gguf', 99, [8], 0), 'gguf')
    assert why.startswith(headers.UNPROVEN) and 'type 99' in why
    why = headers.inbox_unfinished(_gguf_one(dl / 'odd.gguf', 12, [300], 288), 'gguf')  # Q4_K: 256 per block
    assert why.startswith(headers.UNPROVEN)
    why = headers.inbox_unfinished(_gguf_one(dl / 'huge.gguf', 0, [2 ** 40, 2 ** 40], 32), 'gguf')
    assert 'cut off' in why


def _zip(path):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('archive/data.pkl', b'\x80\x02}q\x00.')
        z.writestr('archive/data/0', b'\x00' * 4096)
    return bytearray(Path(path).read_bytes())


def test_fixE_the_zip_proof_checks_each_entry_and_bounds_the_directory(tree, monkeypatch):
    dl = tree['dl']
    data = _zip(dl / 'ok.ckpt')
    assert headers.inbox_unfinished(str(dl / 'ok.ckpt'), 'ckpt') == ''
    eocd = data.rfind(b'PK\x05\x06')
    cd_off = struct.unpack_from('<I', data, eocd + 16)[0]
    # an entry whose local header offset points at nothing
    bad = bytearray(data)
    struct.pack_into('<I', bad, cd_off + 42, 7)
    (dl / 'badoff.ckpt').write_bytes(bytes(bad))
    assert 'local header' in headers.inbox_unfinished(str(dl / 'badoff.ckpt'), 'ckpt')
    # an entry whose compressed size runs past the directory (its data is not all there)
    bad = bytearray(data)
    second = data.find(b'PK\x01\x02', cd_off + 4)
    struct.pack_into('<I', bad, second + 20, 10 ** 6)
    (dl / 'badsize.ckpt').write_bytes(bytes(bad))
    assert 'cut off' in headers.inbox_unfinished(str(dl / 'badsize.ckpt'), 'ckpt')
    # a directory that is too big is not read at all
    monkeypatch.setattr(headers, 'ZIP_MAX_ENTRIES', 1)
    assert headers.inbox_unfinished(str(dl / 'ok.ckpt'), 'ckpt').startswith(headers.UNPROVEN)
    monkeypatch.setattr(headers, 'ZIP_MAX_ENTRIES', 200000)
    monkeypatch.setattr(headers, 'ZIP_MAX_CD', 10)
    assert headers.inbox_unfinished(str(dl / 'ok.ckpt'), 'ckpt').startswith(headers.UNPROVEN)


def test_fixB_a_row_ready_by_the_last_poll_is_looked_at_again_before_anything_acts(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    (dl / 'old.ckpt').write_bytes(b'PK\x03\x04' + b'\x00' * 100)
    lib = libs()
    ready_now(lib)
    key = 'win:' + str(dl / 'a.safetensors')
    lib._index.set_hash('win', str(dl / 'a.safetensors'), 'cd' * 32, *[lib._index.get(key)[k] for k in ('size', 'mtime')])
    (dl / 'a.safetensors.part').write_bytes(b'x')  # it starts again between polls
    p = lib.plan_action('delete', key=key)
    assert not p['ok'] and 'not a finished download' in p['refusal']
    with pytest.raises(ValueError, match='not finished'):
        lib.civitai_lookup(key)
    (dl / 'a.safetensors.part').unlink()
    # Hash all, the pickle check and the Civitai run: one listing of the folder per pass
    lib._inbox_tick(now=200)
    lib._inbox_tick(now=300)
    wait_hash(lib)
    calls = []
    real_listdir = os.listdir

    me = threading.get_ident()

    def counting(p='.'):  # this thread only: a pickle check started in the background may list too
        if os.path.normcase(str(p)) == os.path.normcase(str(dl)) and threading.get_ident() == me:
            calls.append(p)
        return real_listdir(p)

    monkeypatch.setattr(os, 'listdir', counting)
    monkeypatch.setattr(lib, '_hash_ok', lambda r: False)
    queued = []
    monkeypatch.setattr(lib._hash, 'start', lambda keys=None, root_ids=None: queued.append(keys) or 0)
    lib.start_hashing()
    assert len(calls) == 1 and set(queued[1]) >= {key, 'win:' + str(dl / 'b.safetensors')}
    calls.clear()
    (dl / 'Unconfirmed 5.crdownload').write_bytes(b'growing')  # a browser download starts: nothing acts now
    assert [r for r in lib._pickle_candidates(set()) if r['root_id'] == inbox.ROOT_ID] == [] and len(calls) == 1
    queued.clear()
    lib.start_hashing([key])
    assert queued == [[]]


def test_fixC_whole_settings_cannot_bring_in_a_source_or_workflow_folder_over_the_inbox(libs, tree):
    lib = libs()
    s = lib.settings()
    (tree['dl'] / 'sub').mkdir()
    with pytest.raises(ValueError, match='Downloads inbox'):
        lib.save_settings(dataclasses_replace(s, roots=list(s.roots) + [
            Root('custom-1', 'Downloads', 'win', str(tree['dl']), 'custom', detected=False)]))
    with pytest.raises(ValueError, match='inside the Downloads inbox'):
        lib.update_settings(roots=list(s.roots) + [Root('custom-1', 'Sub', 'win', str(tree['dl'] / 'sub'), 'custom')])
    with pytest.raises(ValueError, match='Downloads inbox'):
        lib.update_settings(workflow_folders=[config.WorkflowFolder('wf-1', 'WF', 'win', str(tree['dl'] / 'sub'))])
    with pytest.raises(ValueError, match='not a source'):
        lib.update_settings(roots=list(s.roots) + [Root(inbox.ROOT_ID, 'X', 'win', str(tree['comfy']), 'custom')])
    assert lib.settings().roots == s.roots
    lib.update_settings(hash_auto=True)  # unchanged sources pass
    assert lib.settings().hash_auto is True


def test_fixD_another_active_download_holds_back_a_file_in_its_first_minute(libs, tree):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lib = libs()
    lib._inbox_tick(now=0)
    cr = dl / 'Unconfirmed 7.crdownload'
    cr.write_bytes(b'1')
    lib._inbox_tick(now=30)
    with open(cr, 'ab') as f:
        f.write(b'22')
    lib._inbox_tick(now=59)
    lib._inbox_tick(now=70)  # the other download stopped growing: the minute starts from 59
    assert str(dl / 'a.safetensors') not in lib._inbox_poller.ready
    assert waiting_reasons(lib)['a.safetensors'] == 'changing'
    lib._inbox_tick(now=120)
    assert str(dl / 'a.safetensors') in lib._inbox_poller.ready


def test_fixF_a_file_that_became_a_reparse_point_is_refused_on_the_fresh_look(libs, tree, monkeypatch):
    dl = tree['dl']
    lora(dl / 'cloud.safetensors', 3)
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    size = os.path.getsize(dl / 'cloud.safetensors')
    real = fsops._is_reparse
    monkeypatch.setattr(fsops, '_is_reparse', lambda st: st.st_size == size or real(st))  # OneDrive took it over
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 0 and 'cloud placeholder' in plan['items'][0]['refusal']
    assert str(dl / 'cloud.safetensors') not in lib._inbox_poller.ready


# ---------------------------------------------------------------- review fixes (round 4: Grok)

def test_fixG_an_unproven_inbox_file_is_not_moved_or_renamed_and_delete_warns(libs, tree, monkeypatch):
    dl = tree['dl']
    (dl / 'pickle.ckpt').write_bytes(b'\x80\x02}q\x00.' + b'\x00' * 2048)
    lora(dl / 'fine.safetensors')
    lib = libs()
    ready_now(lib)
    key = 'win:' + str(dl / 'pickle.ckpt')
    rec = lib.file(key)
    assert rec['move_allowed'] is False and rec['actions_allowed'] is True
    assert lib.file('win:' + str(dl / 'fine.safetensors'))['move_allowed'] is True
    hashed = []
    monkeypatch.setattr(Library, '_hash_source', lambda self, *a, **k: hashed.append(a) or (_ for _ in ()).throw(
        AssertionError('an unproven inbox file must never be hashed')))
    p = lib.plan_action('move', key=key, root_id=COMFY, folder='checkpoints')
    assert not p['ok'] and 'unfinished download' in p['refusal'] and 'Move it by hand' in p['refusal']
    p = lib.plan_action('rename', key=key, new_name='other.ckpt')
    assert not p['ok'] and 'unfinished download' in p['refusal']
    p = lib.plan_action('delete', key=key)
    assert p['ok'] and p['warnings'][0] == inbox.UNPROVEN_DELETE_WARNING
    assert hashed == [] and lib.file(key)['hash_state'] != 'done'


def test_fixH_a_same_stem_pair_to_wsl_compares_side_files_by_the_windows_look(wsl_lib, tree, tmp_path, make_gguf):
    dl = tree['dl']
    lora(dl / 'x.safetensors')
    make_gguf(dl / 'x.gguf', tensor_count=0)
    (dl / 'x.json').write_text('{}', encoding='utf-8')
    t = os.stat(dl / 'x.json').st_mtime_ns // 10 ** 9 * 10 ** 9 + 123456789  # not a whole second
    os.utime(dl / 'x.json', ns=(t, t))
    lib = wsl_lib()
    fake = FakeWsl(lib, tmp_path / 'wslfs')
    fake.whole_seconds = True  # the agent's Linux lstat of /mnt paths on drvfs
    ready_now(lib)
    rows = {r['name']: r for r in lib.inbox_list()}
    items = [{'key': rows['x.safetensors']['key'], 'root_id': 'wsl-comfy', 'folder': 'loras'},
             {'key': rows['x.gguf']['key'], 'root_id': 'wsl-comfy', 'folder': 'loras'}]
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 2, plan
    lib.inbox_move_many(items, plan['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert sorted(os.listdir(tmp_path / 'wslfs' / 'loras')) == ['x.gguf', 'x.json', 'x.safetensors']


# ---------------------------------------------------------------- 0.13.8: a list that cannot be written

def _locked(*a, **k):
    raise sqlite3.OperationalError('database is locked')


@pytest.mark.parametrize('fail_at', [1, 2])
def test_a_moved_file_whose_list_write_failed_is_not_counted_as_one_before_it(libs, tree, monkeypatch, fail_at):
    dl = tree['dl']
    lora(dl / 'a.safetensors')
    lora(dl / 'b.safetensors', 2)
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real, calls = lib._index.move_row, []

    def move_row(*a, **k):
        calls.append(1)
        return (_locked if len(calls) == fail_at else real)(*a, **k)

    monkeypatch.setattr(lib._index, 'move_row', move_row)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'index' and len(last['done']) == fail_at, last
    assert 'library list could not be updated' in last['message']
    assert ('1 file moved before this stay moved' in last['message']) == (fail_at == 2)


def test_an_original_that_stayed_in_downloads_is_never_listed_as_moved(libs, tree, monkeypatch):
    monkeypatch.setattr(fsops, 'same_fs', lambda a, b: False)
    lora(tree['dl'] / 'a.safetensors')
    lib = libs()
    ready_now(lib)
    items = _items(lib.inbox_list())
    fp = lib.inbox_plan_moves(items)['fingerprint']
    real = Library._op

    def op(self, side, req, *a, **k):
        if req.get('op') == 'hold' and self._act.get('phase') == 'holding the original':  # not the plan's look
            raise OpFailed('busy', 'a file is in use')
        return real(self, side, req, *a, **k)

    monkeypatch.setattr(Library, '_op', op)
    monkeypatch.setattr(lib._index, 'move_row', _locked)
    lib.inbox_move_many(items, fp)
    last = wait_action(lib)['last']
    assert (tree['dl'] / 'a.safetensors').exists()
    assert last['code'] == 'busy' and last['done'] == [] and len(last['not_done']) == 1, last
    assert 'Both copies are there now, but the library list could not be updated' in last['message']
