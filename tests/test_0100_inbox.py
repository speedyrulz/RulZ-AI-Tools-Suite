"""0.10.0 Downloads inbox (inbox.py and its Library methods): readiness on temp folders with a fake clock, the inbox
scan of ready files only, suggestions, and the batch move (Windows for real on temp folders, WSL through a fake
agent). The real Downloads folder, real WSL and the network are never touched."""
import json
import os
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
    lib._inbox_tick(now=120)  # unchanged since the last poll: no longer holds the others back
    assert str(dl / 'ok.safetensors') in lib._inbox_poller.ready
    with open(cr, 'ab') as f:
        f.write(b'more')
    lib._inbox_tick(now=150)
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
    make_gguf(dl / 'q.gguf')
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
    assert rows['emb.safetensors']['base_model'] == 'SDXL 1.0'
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
    make_gguf(dl / 'x.gguf')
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
                           'ident': {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'ino': 1, 'dev': 2}})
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
