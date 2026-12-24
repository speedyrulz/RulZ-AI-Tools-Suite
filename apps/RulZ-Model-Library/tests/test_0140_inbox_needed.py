"""0.14.0: the Downloads inbox knows which workflows need a download (inbox.ref_folder, inbox_list's needed_* fields
and suggestion) and Library.missing_models()'s 'inbox' reason. Temp folders, a fake clock, no network. Off Windows the
check that the inbox is a Windows path is replaced, the rest runs as it is."""
from __future__ import annotations

import sys

import pytest

from rulz_model_library import inbox, sources
from rulz_model_library.config import Root, Settings, WorkflowFolder
from rulz_model_library.service import Library
from test_060_space import wait_until
from test_070_library import no_network, scanned  # noqa: F401
from test_070_workflows import node, ui_wf, write

LORA = {'lora_unet_a.lora_down.weight': ('F32', [4, 2]), 'lora_unet_a.lora_up.weight': ('F32', [2, 4])}


@pytest.fixture(autouse=True)
def plain_setup(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    if not sys.platform.startswith('win'):
        monkeypatch.setattr(inbox, 'check_path', lambda lib, path, must_exist=True: path)


@pytest.fixture
def make(tmp_path, make_st):
    """make({workflow name: [(model name, directory)]}, files={download name: tensors}) -> the Library, scanned, the
    downloads ready and hashed."""
    made = []
    dl, comfy, wfdir = tmp_path / 'Downloads', tmp_path / 'ComfyUI' / 'models', tmp_path / 'workflows'
    dl.mkdir()
    (comfy / 'loras').mkdir(parents=True)
    wfdir.mkdir()

    def build(flows, files=None, roots=None):
        for name, refs in flows.items():
            write(wfdir / (name + '.json'),
                  ui_wf(*[node('Loader', [], [{'name': n, 'directory': d}]) for n, d in refs]))
        for i, (name, tensors) in enumerate((files if files is not None else {'face.safetensors': LORA}).items()):
            make_st(dl / name, tensors, {'n': str(i)})
        roots = roots or [Root('win-comfy', 'ComfyUI', 'win', str(comfy), 'comfyui')]
        lib = Library(Settings(roots=roots, hash_auto=False, inbox_path=str(dl),
                               workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wfdir))]),
                      data_dir=tmp_path / 'data')
        made.append(lib)
        assert lib._ready.wait(10)
        scanned(lib)
        lib._inbox_poller.created = 0.0
        lib._inbox_tick(now=0.0)
        lib._inbox_tick(now=61.0)
        wait_until(lambda: not lib.hash_status()['running'] and not lib.hash_status()['queue'])
        return lib

    build.dl, build.comfy = dl, comfy
    yield build
    for lib in made:
        lib.close()


def only(lib):
    [r] = lib.inbox_list()
    return r


# ---------------------------------------------------------------- ref_folder

@pytest.mark.parametrize('name, directory, parts', [
    ('x.safetensors', 'loras', ['loras']),
    ('flux\\style/x.safetensors', 'loras', ['loras', 'flux', 'style']),
    ('./flux/x.safetensors', '', ['flux']),
    ('a/b/c/d/x.safetensors', 'vae', ['vae', 'a', 'b', 'c', 'd']),
    ('a/x.safetensors', '../x', ['a']),
    ('x.safetensors', 'not-a-model-folder', []),
])
def test_ref_folder(name, directory, parts):
    assert inbox.ref_folder(name, directory) == parts


@pytest.mark.parametrize('name', [
    '../x.safetensors', 'a/../x.safetensors', 'C:\\x.safetensors', 'c:x.safetensors', '/etc/x.safetensors',
    '\\\\host\\share\\x.safetensors', './/etc/x.safetensors', 'con/x.safetensors', '.git/x.safetensors',
    'Node_Modules/x.safetensors', '.venv-a/x.safetensors', '.rulz-model-trash/x.safetensors', 'a//x.safetensors',
    'a /x.safetensors', 'a./x.safetensors', 'a:b/x.safetensors', 'a\x00/x.safetensors', 'a\udfff\ud800/x.safetensors',
    'a/b/c/d/e/x.safetensors'])
def test_ref_folder_refuses_unsafe_text(name):
    assert inbox.ref_folder(name, 'loras') is None


# ---------------------------------------------------------------- the suggestion

def test_the_workflows_folder_is_filled_in_and_a_confirmed_move_takes_the_model_off_the_list(make, no_network):
    lib = make({'One': [('flux\\face.safetensors', 'loras')], 'two': [('flux/face.safetensors', '')]})
    [item] = lib.missing_models()['items']
    assert item['reason'] == 'inbox' and [f['path'] for f in item['files']] == [str(make.dl / 'face.safetensors')]
    r = only(lib)
    assert (r['suggest_folder'], r['suggest_kind'], r['suggest_from']) == ('loras/flux', 'loras', 'workflow')
    assert r['suggest_root_id'] == 'win-comfy' and r['suggest_root_label'] == 'ComfyUI'
    assert r['needed_by'] == ['One', 'two'] and r['needed_total'] == 2
    assert r['needed_folders'] == [] and r['needed_note'] == '' and r['ticked_by_default']
    items = [{'key': r['key'], 'root_id': r['suggest_root_id'], 'folder': r['suggest_folder']}]
    plan = lib.inbox_plan_moves(items)
    assert plan['included'] == 1, plan
    before = lib.missing_version()
    lib.inbox_move_many(items, plan['fingerprint'])
    wait_until(lambda: not lib.action_status()['running'])
    assert lib.action_status()['last']['ok'], lib.action_status()
    assert (make.comfy / 'loras' / 'flux' / 'face.safetensors').is_file()
    assert lib.missing_models()['items'] == [] and lib.missing_version() != before


def test_holding_comes_before_the_inbox_and_the_inbox_before_a_loose_copy(make, make_st, tmp_path):
    make_st(tmp_path / 'extra' / 'face.safetensors', LORA, {'n': 'other'})
    make_st(make.comfy / 'vae' / 'face.safetensors', LORA, {'n': 'third'})
    lib = make({'a': [('face.safetensors', 'loras')]},
               roots=[Root('win-comfy', 'ComfyUI', 'win', str(make.comfy), 'comfyui'),
                      Root('win-b', 'Extra', 'win', str(tmp_path / 'extra'), 'custom')])
    assert [i['reason'] for i in lib.missing_models()['items']] == ['inbox']
    held = make_st(make.comfy / 'loras' / 'face.safetensors', LORA, {'n': 'held'})
    scanned(lib)
    lib.delete(next(r['key'] for r in lib.files() if r['path'] == str(held)))
    wait_until(lambda: not lib.action_status()['running'])
    assert lib.action_status()['last']['ok'], lib.action_status()
    assert [i['reason'] for i in lib.missing_models()['items']] == ['holding']


def test_a_download_nothing_needs_is_as_before(make):
    lib = make({'a': [('other.safetensors', 'loras')]})
    r = only(lib)
    assert r['needed_by'] == [] and r['needed_total'] == 0 and r['needed_folders'] == [] and r['needed_note'] == ''
    assert (r['suggest_folder'], r['suggest_from'], r['ticked_by_default']) == ('loras', 'header', True)


def test_a_ref_without_folders_leaves_the_suggestion_to_the_file(make):
    lib = make({'a': [('face.safetensors', '')]})
    r = only(lib)
    assert r['needed_by'] == ['a'] and (r['suggest_folder'], r['suggest_from']) == ('loras', 'header')


def test_at_most_ten_workflows_are_named(make):
    lib = make({'w%02d' % i: [('face.safetensors', 'loras')] for i in range(12)})
    r = only(lib)
    assert r['needed_by'] == ['w%02d' % i for i in range(10)] and r['needed_total'] == 12


def test_workflows_that_disagree_keep_todays_suggestion_unticked(make):
    lib = make({'a': [('flux/face.safetensors', 'loras')], 'b': [('sdxl/face.safetensors', 'loras')]})
    r = only(lib)
    assert (r['suggest_folder'], r['suggest_from']) == ('loras', 'header')
    assert r['needed_folders'] == [{'folder': 'loras/flux', 'workflows': ['a']},
                                   {'folder': 'loras/sdxl', 'workflows': ['b']}]
    assert not r['ticked_by_default'] and 'different folders' in r['why_not_ticked']


def test_folders_of_one_kind_and_windows_case_are_no_disagreement(make):
    lib = make({'a': [('Sub/face.safetensors', 'clip')], 'b': [('sub/face.safetensors', 'text_encoders')]},
               files={'face.safetensors': {'w': ('F32', [4])}})
    r = only(lib)
    assert r['needed_folders'] == [] and r['suggest_folder'].lower() == 'text_encoders/sub'
    assert r['suggest_from'] == 'workflow' and r['needed_note'] == ''


def test_a_kind_that_differs_is_not_ticked(make):
    lib = make({'a': [('face.safetensors', 'vae')]})
    r = only(lib)
    assert (r['suggest_folder'], r['suggest_kind'], r['suggest_from']) == ('vae', 'vae', 'workflow')
    assert not r['ticked_by_default'] and 'check the folder' in r['why_not_ticked']


def test_unet_and_diffusion_models_are_one_kind(make):
    lib = make({'a': [('face.safetensors', 'unet')], 'b': [('face.safetensors', 'diffusion_models')]},
               files={'face.safetensors': {'model.diffusion_model.input_blocks.0.weight': ('F32', [4])}})
    r = only(lib)
    assert r['needed_folders'] == [] and r['suggest_folder'] == 'diffusion_models'


def test_an_unknown_kind_takes_the_workflows_folder_but_is_not_ticked(make):
    lib = make({'a': [('face.safetensors', 'loras')]}, files={'face.safetensors': {'w': ('F32', [4])}})
    r = only(lib)
    assert (r['suggest_folder'], r['suggest_root_id'], r['suggest_from']) == ('loras', 'win-comfy', 'workflow')
    assert not r['ticked_by_default'] and 'check the folder' in r['why_not_ticked']


@pytest.mark.parametrize('bad', ['../x/face.safetensors', 'C:\\x\\face.safetensors', '/etc/x/face.safetensors',
                                 'con/face.safetensors', '.git/face.safetensors'])
def test_an_unsafe_folder_is_not_used(make, bad):
    lib = make({'a': [(bad, 'loras')]})
    r = only(lib)
    assert r['needed_by'] == ['a'] and 'could not be used' in r['needed_note']
    assert (r['suggest_folder'], r['suggest_from'], r['ticked_by_default']) == ('loras', 'header', True)


def test_a_bad_directory_is_ignored(make):
    lib = make({'a': [('face.safetensors', '../../outside')]})
    r = only(lib)
    assert (r['suggest_folder'], r['suggest_from'], r['needed_by']) == ('loras', 'header', ['a'])


def test_already_have_keeps_priority(make, make_st):
    make_st(make.comfy / 'loras' / 'renamed.safetensors', LORA, {'n': '0'})  # the same bytes as the download
    lib = make({'a': [('flux/face.safetensors', 'loras')]})
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'] and not lib.hash_status()['queue'])
    r = only(lib)
    assert r['needed_by'] == ['a'] and r['why_not_ticked'].startswith('You have this file already')


def test_a_wsl_target_warns_about_another_spelling(make):
    lib = make({'a': [('Face.safetensors', 'loras')]},
               roots=[Root('wsl-c', 'ComfyUI (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')])
    r = only(lib)
    assert r['needed_by'] == ['a'] and "workflow's spelling: Face.safetensors" in r['needed_note']
