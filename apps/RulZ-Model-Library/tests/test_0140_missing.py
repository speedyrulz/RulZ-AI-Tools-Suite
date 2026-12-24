"""0.14.0, the missing models: workflows.unmet_refs (pure) and Library.missing_models() with its reasons, notes, cache
and version. No network, no real WSL; the Downloads inbox case is in test_0140_inbox_needed.py."""
from __future__ import annotations

import pytest

from rulz_model_library import workflows
from rulz_model_library.config import Root, Settings, WorkflowFolder
from rulz_model_library.fileops import OpFailed
from rulz_model_library.service import Library
from test_060_space import libs, no_real_detection, wait_until  # noqa: F401
from test_070_library import no_network, scanned  # noqa: F401
from test_070_workflows import node, ui_wf, write

LORA = {'lora_unet_a.lora_down.weight': ('F32', [4, 2]), 'lora_unet_a.lora_up.weight': ('F32', [2, 4])}


def row(name, *refs, path=None):
    return {'name': name, 'side': 'win', 'path': path or '/w/' + name, 'folder_id': 'wf-1',
            'refs': [{'name': r[0], 'directory': r[1], 'url': r[2] if len(r) > 2 else '', 'node': ''} for r in refs]}


def record(path, side='win'):
    return {'key': '%s:%s' % (side, path), 'side': side, 'path': path, 'name': path.rsplit('/', 1)[-1]}


def lora_ref(name, url=None):
    return node('LoraLoader', [name], [{'name': name, 'directory': 'loras', 'url': url}] if url else None)


def idle(lib):
    wait_until(lambda: not lib.action_status()['running'] and not lib.scan_status()['running'])


def reasons(lib):
    return {i['name']: i['reason'] for i in lib.missing_models()['items']}


# ---------------------------------------------------------------- unmet_refs

def test_a_ref_is_met_by_an_exact_match_unless_it_is_only_on_the_side_without_comfyui():
    rows = [row('a.json', ('x.safetensors', 'loras'))]
    records = [record('/m/loras/x.safetensors', 'wsl')]
    assert workflows.unmet_refs(rows, records) == []
    assert workflows.unmet_refs(rows, records, ('win', 'wsl')) == []
    assert workflows.unmet_refs(rows, records, ('wsl',)) == []
    [got] = workflows.unmet_refs(rows, records, ('win',))
    assert got['exact'] == records and got['loose'] == []


def test_entries_group_by_name_and_folder_kind_and_keep_the_case_apart():
    rows = [row('b.json', ('sub\\x.safetensors', 'text_encoders')), row('a.json', ('sub/x.safetensors', 'clip')),
            row('c.json', ('sub/X.safetensors', 'clip')), row('d.json', ('sub/x.safetensors', 'vae'))]
    got = workflows.unmet_refs(rows, [])
    assert sorted((g['name'], g['directory'], [w['workflow'] for w in g['workflows']]) for g in got) == [
        ('sub/X.safetensors', 'clip', ['c']), ('sub/x.safetensors', 'text_encoders', ['a', 'b']),
        ('sub/x.safetensors', 'vae', ['d'])]


def test_a_ref_without_a_folder_joins_the_only_entry_of_its_name_that_has_one():
    url = 'https://huggingface.co/o/r/resolve/main/x.safetensors'
    rows = [row('a.json', ('x.safetensors', '', url)), row('b.json', ('x.safetensors', 'loras', 'https://evil/x')),
            row('a.json', ('x.safetensors', 'loras'), path='/other/a.json')]
    [got] = workflows.unmet_refs(rows, [])
    assert got['directory'] == 'loras' and got['url'] == url and [w['workflow'] for w in got['workflows']] == [
        'a', 'a', 'b']
    two = [row('a.json', ('x.safetensors', '')), row('b.json', ('x.safetensors', 'loras')),
           row('c.json', ('x.safetensors', 'vae'))]
    assert sorted(g['directory'] for g in workflows.unmet_refs(two, [])) == ['', 'loras', 'vae']


# ---------------------------------------------------------------- the Library

@pytest.fixture
def world(libs, tmp_path, make_st):
    """A ComfyUI folder, a plain custom folder and a workflow folder, scanned."""
    comfy, extra, wfdir = tmp_path / 'ComfyUI' / 'models', tmp_path / 'extra', tmp_path / 'workflows'
    make_st(comfy / 'loras' / 'have.safetensors', LORA)
    make_st(comfy / 'loras' / 'held.safetensors', LORA)
    make_st(extra / 'stuff' / 'loose.safetensors', LORA)
    make_st(extra / 'stuff' / 'oldheld.safetensors', LORA)
    write(wfdir / 'Beta.json', ui_wf(lora_ref('have.safetensors'), lora_ref('held.safetensors'),
                                     lora_ref('loose.safetensors'), lora_ref('oldheld.safetensors'),
                                     lora_ref('Gone.safetensors')))
    write(wfdir / 'alpha.json', ui_wf(lora_ref('held.safetensors')))
    lib = libs([Root('win-a', 'ComfyUI models', 'win', str(comfy), 'comfyui'),
                Root('win-b', 'Extra', 'win', str(extra), 'custom')],
               workflow_folders=[WorkflowFolder('wf-1', 'Workflows', 'win', str(wfdir))])
    wait_until(lib._ready.is_set)
    scanned(lib)
    return lib, comfy, extra, wfdir


def hold(lib, name):
    lib.delete(next(r['key'] for r in lib.files() if r['name'] == name))
    idle(lib)
    assert lib.action_status()['last']['ok'], lib.action_status()


def test_the_reasons_and_what_each_one_carries(world, no_network):
    lib, comfy, extra, _wf = world
    hold(lib, 'held.safetensors')
    hold(lib, 'oldheld.safetensors')
    got = lib.missing_models()
    assert [i['name'] for i in got['items']] == ['Gone.safetensors', 'held.safetensors', 'loose.safetensors',
                                                 'oldheld.safetensors']
    items = {i['name']: i for i in got['items']}
    assert got['workflow_folders'] == 1 and got['workflows_read'] == 2 and got['notes'] == []
    gone = items['Gone.safetensors']
    assert gone['reason'] == 'not_found' and gone['directory'] == 'loras' and gone['files'] == [] \
        and gone['entry'] is None and len(gone['links']) == 2
    held = items['held.safetensors']
    assert held['reason'] == 'holding' and held['links'] == [] and held['files'] == []
    assert held['entry']['files'][0]['orig_path'] == str(comfy / 'loras' / 'held.safetensors')
    assert [(w['workflow'], w['folder_label']) for w in held['workflows']] == [('alpha', 'Workflows'),
                                                                            ('Beta', 'Workflows')]
    loose = items['loose.safetensors']
    assert loose['reason'] == 'elsewhere' and loose['entry'] is None
    path = str(extra / 'stuff' / 'loose.safetensors')
    assert loose['files'] == [{'key': 'win:' + path, 'name': 'loose.safetensors', 'side': 'win', 'path': path,
                               'root_label': 'Extra'}]
    assert items['oldheld.safetensors']['reason'] == 'holding_elsewhere' and items['oldheld.safetensors']['entry']


def test_a_held_file_comes_before_a_loose_copy_and_restoring_it_takes_it_off_the_list(world, make_st):
    lib, _comfy, extra, _wf = world
    make_st(extra / 'stuff' / 'held.safetensors', LORA)
    scanned(lib)
    lib.delete(next(r['key'] for r in lib.files() if r['name'] == 'held.safetensors' and r['root_id'] == 'win-a'))
    idle(lib)
    assert reasons(lib)['held.safetensors'] == 'holding'
    before = lib.missing_version()
    entry = next(i for i in lib.missing_models()['items'] if i['name'] == 'held.safetensors')['entry']
    lib.restore(entry['entry'])  # the entry of missing_models is one restore accepts
    idle(lib)
    assert lib.action_status()['last']['ok'] and lib.missing_version() != before
    before = lib.missing_version()
    scanned(lib)
    assert 'held.safetensors' not in reasons(lib) and lib.missing_version() != before


def test_a_held_entry_that_restore_refuses_or_without_its_file_is_not_offered(world, monkeypatch):
    lib = world[0]
    hold(lib, 'held.safetensors')
    real = lib._list_held

    def broken(side):
        return [dict(e, state='damaged', problem='something is wrong') for e in real(side)]

    monkeypatch.setattr(lib, '_list_held', broken)
    assert reasons(lib)['held.safetensors'] == 'not_found'


def test_a_file_only_on_the_side_without_comfyui(libs, tmp_path, make_st):
    store, wfdir = tmp_path / 'store', tmp_path / 'workflows'
    make_st(store / 'loras' / 'x.safetensors', LORA)
    write(wfdir / 'a.json', ui_wf(lora_ref('x.safetensors')))
    lib = libs([Root('win-a', 'Store', 'win', str(store), 'custom'),
                Root('wsl-c', 'ComfyUI (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')],
               workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wfdir))])
    wait_until(lib._ready.is_set)
    scanned(lib)
    got = lib.missing_models()
    [item] = got['items']
    assert item['reason'] == 'other_side' and [f['path'] for f in item['files']] == [
        str(store / 'loras' / 'x.safetensors')]
    assert 'Holding could not be read on WSL.' in got['notes']
    assert 'WSL is not available, so what is in the WSL folders may be out of date.' in got['notes']
    lib._unanswered = True
    assert any(n.startswith('WSL did not answer') for n in lib.missing_models()['notes'])


# ---------------------------------------------------------------- notes

def test_no_workflow_folder_on(world):
    lib = world[0]
    lib.set_workflow_folder_enabled('wf-1', False)
    got = lib.missing_models()
    assert got['items'] == [] and got['workflow_folders'] == 0 and got['workflows_read'] == 0
    assert got['notes'] == ['No workflow folder is turned on: add or turn on one in Settings.']


def test_the_notes_say_what_makes_the_list_incomplete(libs, tmp_path, make_st, monkeypatch):
    comfy, wfdir = tmp_path / 'models', tmp_path / 'workflows'
    comfy.mkdir()
    write(wfdir / 'a.json', ui_wf(lora_ref('x.safetensors')))
    write(wfdir / 'bad.json', '{broken')
    write(wfdir / 'settings.json', '{"theme": "dark"}')  # other JSON: nothing is lost
    lib = libs([Root('win-a', 'A', 'win', str(comfy), 'comfyui'),
                Root('win-b', 'B', 'win', str(tmp_path / 'b'), 'custom', enabled=False),
                Root('win-c', 'C', 'win', str(tmp_path / 'absent'), 'custom')],
               workflow_folders=[WorkflowFolder('wf-1', 'Good', 'win', str(wfdir)),
                                 WorkflowFolder('wf-2', 'Gone', 'win', str(tmp_path / 'nowhere'))])
    wait_until(lib._ready.is_set)
    lib.rescan_workflow_folder('wf-1')
    idle(lib)
    got = lib.missing_models()
    assert got['workflows_read'] == 1 and got['workflow_folders'] == 2
    assert got['notes'] == ['Not completely read: Gone.', '1 workflow file could not be read.',
                            'Model folders not completely read: A, C. Rescan them.',
                            '1 model folder is turned off: the files there are not counted.']
    scanned(lib)
    notes = lib.missing_models()['notes']
    assert 'Model folders not completely read: C. Rescan them.' in notes
    lib._scan['running'] = True
    try:
        notes = lib.missing_models()['notes']
    finally:
        lib._scan['running'] = False
    assert 'A scan is running: the list may change when it ends.' in notes
    assert not any('Model folders not completely read' in n for n in notes)

    def fail(side):
        raise OpFailed('os', 'no')

    monkeypatch.setattr(lib, '_list_held', fail)
    got = lib.missing_models()
    assert 'Holding could not be read on Windows.' in got['notes']
    assert not any('WSL' in n for n in got['notes'])  # no WSL folder: nothing is said about it
    assert lib.held() == []  # held() answers as before


# ---------------------------------------------------------------- cache and version

def test_unmet_is_computed_again_only_after_a_change(world, monkeypatch):
    lib, _comfy, _extra, wfdir = world
    calls = []
    real = workflows.unmet_refs
    monkeypatch.setattr(workflows, 'unmet_refs', lambda *a: calls.append(1) or real(*a))
    first = lib._unmet()
    assert lib._unmet() is first and len(calls) == 1
    write(wfdir / 'new.json', ui_wf(lora_ref('new.safetensors')))
    scanned(lib)
    assert any(g['name'] == 'new.safetensors' for g in lib._unmet()) and len(calls) == 2
    lib.set_root_enabled('win-b', False)
    lib._unmet()
    assert len(calls) == 3
    lib.set_workflow_folder_enabled('wf-1', False)
    assert lib._unmet() == []


def test_the_version_changes_with_folders_and_scans_but_not_with_hashing(world):
    lib = world[0]
    v = lib.missing_version()
    hash(v)
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'] and all(r['hash_state'] == 'done' for r in lib.files()))
    assert lib.missing_version() == v
    for change in (lambda: lib.set_root_enabled('win-b', False),
                   lambda: lib.set_workflow_folder_enabled('wf-1', False),
                   lambda: scanned(lib)):
        before = lib.missing_version()
        change()
        assert lib.missing_version() != before
