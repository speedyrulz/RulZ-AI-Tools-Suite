"""0.14.0, what a review of the Missing view and the Inbox's "Needed by" found: one test (or more) per finding.
No network, no real WSL."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3

import pytest
from nicegui.testing import user_simulation

from rulz_model_library import config, inbox, scan, workflows
from rulz_model_library.config import Root, WorkflowFolder
from rulz_model_library.ui import missing_tab
from test_060_space import libs, no_real_detection, wait_until  # noqa: F401
from test_070_library import scanned  # noqa: F401
from test_060_ui import find_button
from test_070_workflows import ui_wf, write
from test_0140_inbox_needed import make, only, plain_setup  # noqa: F401
from test_0140_missing import LORA, hold, idle, lora_ref, reasons, row, world  # noqa: F401
from test_0140_ui import Lib140, answer, buttons, card, done, item, lib_file, open_missing
from test_ui_actions import held_entry, texts

BAD = 'a\ud800b\udcff.safetensors'


def notes(lib):
    return lib.missing_models()['notes']


def restore(lib, name):
    entry = next(i for i in lib.missing_models()['items'] if i['name'] == name)['entry']
    lib.restore(entry['entry'])
    idle(lib)
    assert lib.action_status()['last']['ok'], lib.action_status()


def patch_held(monkeypatch, lib, **fields):
    real = lib._list_held
    monkeypatch.setattr(lib, '_list_held', lambda side: [dict(e, **fields) for e in real(side)])


# ---------------------------------------------------------------- 1. lone surrogates

def test_surrogates_become_question_marks_and_break_nothing():
    rows = [row('t\udcff.json', (BAD, 'lo\ud800ras', 'https://huggingface.co/o/\ud800'))]
    [got] = workflows.unmet_refs(rows, [])
    assert (got['name'], got['directory'], got['url']) == ('a?b?.safetensors', 'lo?ras', '')
    assert [w['workflow'] for w in got['workflows']] == ['t?']
    for url in ('', 'https://huggingface.co/o/\udcff'):
        links = workflows.missing_links({'name': BAD, 'url': url})
        json.dumps(links, ensure_ascii=False).encode('utf-8')
        assert [x['label'] for x in links] == ['Search on Civitai', 'Search on Hugging Face']


@pytest.mark.parametrize('name, directory', [('sub\ud800/x.safetensors', 'loras'), ('x\udcff.safetensors', 'loras')])
def test_ref_folder_refuses_what_does_not_encode(name, directory, monkeypatch):
    monkeypatch.setattr(inbox.fsops, 'check_segment', lambda p: None)  # its own refusal is not what is tested
    assert inbox.ref_folder(name, directory) is None


def test_one_workflow_with_a_surrogate_does_not_break_the_list(world):
    lib, _comfy, _extra, wfdir = world
    write(wfdir / 'bad.json', ui_wf(lora_ref(BAD)))
    scanned(lib)
    got = lib.missing_models()
    assert 'a?b?.safetensors' in [i['name'] for i in got['items']]
    json.dumps(got['items'], ensure_ascii=False).encode('utf-8')


# ---------------------------------------------------------------- 2. a broken link

@pytest.mark.skipif(os.name == 'nt', reason='needs symlinks')
def test_a_link_without_its_target_does_not_meet_a_ref(world):
    lib, comfy, _extra, wfdir = world
    os.symlink(str(comfy / 'nowhere.safetensors'), str(comfy / 'loras' / 'Gone.safetensors'))
    scanned(lib)
    assert any(r['name'] == 'Gone.safetensors' for r in lib.files())
    assert reasons(lib)['Gone.safetensors'] == 'not_found'


# ---------------------------------------------------------------- 3 and 4. model folders not completely read

def two_folders(libs, tmp_path, make_st):
    make_st(tmp_path / 'a' / 'loras' / 'a.safetensors', LORA)
    (tmp_path / 'b').mkdir()
    write(tmp_path / 'wf' / 'w.json', ui_wf(lora_ref('x.safetensors')))
    roots = [Root('win-a', 'A', 'win', str(tmp_path / 'a'), 'comfyui'),
             Root('win-b', 'B', 'win', str(tmp_path / 'b'), 'custom')]
    flows = [WorkflowFolder('wf-1', 'W', 'win', str(tmp_path / 'wf'))]
    lib = libs(roots, workflow_folders=flows)
    wait_until(lib._ready.is_set)
    return lib, roots, flows


def folder_note(lib):
    return [n for n in notes(lib) if n.startswith('Model folders')]


def test_a_folder_is_named_until_a_complete_scan_of_it(libs, tmp_path, make_st, monkeypatch):
    lib = two_folders(libs, tmp_path, make_st)[0]
    both = ['Model folders not completely read: A, B. Rescan them.']
    assert folder_note(lib) == both
    lib.rescan(['win-a'])
    idle(lib)
    assert folder_note(lib) == ['Model folders not completely read: B. Rescan them.']
    scanned(lib)
    assert folder_note(lib) == []  # B is empty: scanned all the same
    real = scan.scan_root
    monkeypatch.setattr(scan, 'scan_root', lambda root, *a, **k: real(root, *a, **k) and root.id != 'win-b')
    scanned(lib)
    lib.rescan(workflow_ids=['wf-1'])  # resets the list of scan errors: the note stays
    idle(lib)
    assert folder_note(lib) == ['Model folders not completely read: B. Rescan them.']


def test_a_workflow_folder_error_is_not_a_model_folder_note(libs, tmp_path, make_st):
    lib = two_folders(libs, tmp_path, make_st)[0]
    lib.add_workflow_folder('win', str(tmp_path / 'b'))
    (tmp_path / 'b').rmdir()
    (tmp_path / 'b').mkdir()
    idle(lib)
    scanned(lib)
    lib._scan['errors'].append('some workflow folder: folder not found')
    assert folder_note(lib) == [] and not any('last scan had errors' in n for n in notes(lib))


def test_an_index_without_marks_counts_the_folders_a_finished_scan_listed(libs, tmp_path, make_st):
    lib, roots, flows = two_folders(libs, tmp_path, make_st)
    scanned(lib)
    lib.close()
    db = sqlite3.connect(str(config.index_path(lib._dir)))
    db.execute("DELETE FROM meta WHERE k LIKE 'root_%'")
    db.commit()
    db.close()
    (tmp_path / 'c').mkdir()
    again = libs(roots + [Root('win-c', 'C', 'win', str(tmp_path / 'c'), 'custom')], workflow_folders=flows)
    wait_until(again._ready.is_set)
    assert folder_note(again) == ['Model folders not completely read: C. Rescan them.']


def test_a_mark_is_for_one_folder_and_goes_with_it(libs, tmp_path, make_st):
    lib = two_folders(libs, tmp_path, make_st)[0]
    scanned(lib)
    assert lib._index.root_read('win-b', 'win', str(tmp_path / 'b'))
    assert not lib._index.root_read('win-b', 'win', str(tmp_path / 'other'))
    lib.remove_root('win-b')
    assert not lib._index.root_read('win-b', 'win', str(tmp_path / 'b'))


# ---------------------------------------------------------------- 5. model folders the app does not know

def test_a_ref_without_a_folder_is_met_anywhere_inside_a_comfyui_folder():
    rows = [row('a.json', ('m.safetensors', ''))]
    inside = {'key': 'k', 'side': 'win', 'path': '/c/animatediff_models/M.safetensors', 'root_id': 'comfy'}
    assert workflows.unmet_refs(rows, [inside], ('win',), ('comfy',)) == []
    assert workflows.unmet_refs(rows, [dict(inside, root_id='other')], ('win',), ('comfy',))[0]['loose']
    assert workflows.unmet_refs([row('a.json', ('m.safetensors', 'loras'))], [inside], ('win',), ('comfy',))
    wsl = dict(inside, side='wsl', path='/c/models/LLM/m.safetensors')
    assert workflows.unmet_refs(rows, [wsl], ('wsl',), ('comfy',)) == []
    [other] = workflows.unmet_refs(rows, [wsl], ('win',), ('comfy',))  # the side without ComfyUI
    assert [r['key'] for r in other['exact']] == ['k']
    deeper = dict(inside, path='/llm/models/loras/style/M.safetensors')  # ComfyUI knows it as style/M.safetensors
    assert workflows.unmet_refs(rows, [deeper], ('win',), ('comfy',))[0]['loose']


def test_check_a_workflow_hands_the_page_text_it_can_send():
    [got] = workflows.check_refs([{'name': BAD, 'node': 'n\ud800', 'directory': 'd\udcff', 'url': 'u\ud800'}], [])
    json.dumps(got, ensure_ascii=False).encode('utf-8')


def test_the_library_knows_which_folders_are_comfyui(world, make_st):
    lib, comfy, _extra, wfdir = world
    make_st(comfy / 'animatediff_models' / 'motion.safetensors', LORA)
    write(wfdir / 'm.json', ui_wf({'type': 'Loader', 'widgets_values': ['motion.safetensors']}))
    scanned(lib)
    assert 'motion.safetensors' not in reasons(lib)


def test_no_folder_no_claim_about_the_folder_the_workflows_name():
    assert 'the one the workflows name' not in missing_tab._status({'reason': 'elsewhere', 'directory': ''})[2]
    assert 'the one the workflows name' in missing_tab._status({'reason': 'elsewhere', 'directory': 'loras'})[2]


# ---------------------------------------------------------------- 6. which download counts

def test_a_download_that_is_a_copy_of_a_library_file_is_not_the_missing_one(make, make_st):
    make_st(make.comfy / 'vae' / 'other.safetensors', LORA, {'n': '0'})  # the same bytes as the download
    lib = make({'a': [('face.safetensors', 'loras')]})
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'] and not lib.hash_status()['queue'])
    assert reasons(lib)['face.safetensors'] == 'not_found'


def test_a_download_whose_header_cannot_be_read_is_not_the_missing_one(make, monkeypatch):
    lib = make({'a': [('face.safetensors', 'loras')]})
    assert reasons(lib)['face.safetensors'] == 'inbox'
    real = inbox._rows
    monkeypatch.setattr(inbox, '_rows', lambda x: [dict(r, header_ok=False) for r in real(x)])
    assert reasons(lib)['face.safetensors'] == 'not_found'


# ---------------------------------------------------------------- 7. a held file Restore would refuse

def test_an_entry_restore_accepts_now_comes_first(world, make_st):
    lib, comfy, extra, _wf = world
    make_st(extra / 'loras' / 'held.safetensors', LORA)  # a second exact match
    scanned(lib)
    for root in ('win-a', 'win-b'):  # the one of win-b is held last
        lib.delete(next(r['key'] for r in lib.files() if r['name'] == 'held.safetensors' and r['root_id'] == root))
        idle(lib)

    def entry():
        return next(i for i in lib.missing_models()['items'] if i['name'] == 'held.safetensors')['entry']

    lib.set_root_enabled('win-b', False)
    assert entry()['root_id'] == 'win-a' and not entry()['note']
    lib.set_root_enabled('win-a', False)
    assert 'to be listed and on' in entry()['note']  # still offered, with the reason on the card


def test_the_card_shows_the_note_and_keeps_restore_on_and_a_restored_file_has_no_library_button():
    async def _run() -> None:
        note = "Restore needs the source 'LLM' to be listed and on."
        lib = Lib140(answer([item('b', 'holding', entry=held_entry(1, note=note)),
                             item('r', 'elsewhere', files=[dict(lib_file(), restored=True)])]))
        async with user_simulation() as user:
            h, tab = await open_missing(user, lib)
            assert note in texts(card(tab, 'b')) and find_button(card(tab, 'b'), 'Restore').enabled
            assert buttons(card(tab, 'r')) == []
            done(h)

    asyncio.run(_run())


# ---------------------------------------------------------------- 8. spellings on WSL

@pytest.mark.parametrize('names', [('face.safetensors', 'Face.safetensors'), ('FACE.safetensors', 'Face.safetensors')])
def test_workflows_that_spell_a_name_differently_are_told_apart_on_wsl(make, names):
    lib = make({'a': [(names[0], 'loras')], 'b': [(names[1], 'loras')]},
               roots=[Root('wsl-c', 'ComfyUI (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')])
    note = only(lib)['needed_note']
    assert note == 'The workflows spell the name differently: %s.' % ', '.join(sorted(names))


# ---------------------------------------------------------------- 9. restored, not scanned yet

def test_a_restored_file_counts_as_present_until_a_scan_lists_it(world):
    lib = world[0]
    hold(lib, 'held.safetensors')
    hold(lib, 'oldheld.safetensors')
    restore(lib, 'held.safetensors')
    got = lib.missing_models()
    assert 'held.safetensors' not in [i['name'] for i in got['items']]
    assert got['notes'] == ['1 restored file counts as present: rescan to list it.']
    restore(lib, 'oldheld.safetensors')  # it goes back to a folder the workflows do not name
    item = next(i for i in lib.missing_models()['items'] if i['name'] == 'oldheld.safetensors')
    assert item['reason'] == 'elsewhere' and [f['restored'] for f in item['files']] == [True]
    assert notes(lib) == ['2 restored files count as present: rescan to list them.']
    scanned(lib)
    assert not lib._restored and notes(lib) == [] and 'held.safetensors' not in reasons(lib)


def test_a_restored_file_nothing_needs_gets_no_note(world):
    lib, _comfy, _extra, wfdir = world
    hold(lib, 'held.safetensors')
    entry = next(i for i in lib.missing_models()['items'] if i['name'] == 'held.safetensors')['entry']
    for flow in wfdir.glob('*.json'):
        flow.unlink()
    scanned(lib)
    lib.restore(entry['entry'])
    idle(lib)
    assert lib._restored and notes(lib) == []


def test_a_restored_file_is_forgotten_when_it_or_its_folder_goes(world):
    lib, comfy, _extra, _wf = world
    hold(lib, 'held.safetensors')
    hold(lib, 'oldheld.safetensors')
    restore(lib, 'held.safetensors')
    restore(lib, 'oldheld.safetensors')
    (comfy / 'loras' / 'held.safetensors').unlink()
    assert reasons(lib)['held.safetensors'] == 'not_found' and len(lib._restored) == 1
    lib.remove_root('win-b')
    assert not lib._restored and reasons(lib)['oldheld.safetensors'] == 'not_found'


# ---------------------------------------------------------------- 10. Holding entries

def test_an_entry_stuck_in_moving_still_counts(world, monkeypatch):
    lib = world[0]
    hold(lib, 'held.safetensors')
    patch_held(monkeypatch, lib, state='moving', problem='The move did not finish.')
    assert reasons(lib)['held.safetensors'] == 'holding'


def test_entries_restore_refuses_are_counted_when_one_has_a_listed_name(world, monkeypatch):
    lib = world[0]
    hold(lib, 'held.safetensors')
    patch_held(monkeypatch, lib, state='damaged', problem='bad journal')
    assert reasons(lib)['held.safetensors'] == 'not_found'
    assert '1 Holding entry could not be used.' in notes(lib)
    for flow in world[3].glob('*.json'):
        flow.unlink()
    write(world[3] / 'z.json', ui_wf(lora_ref('zzz.safetensors')))
    scanned(lib)
    assert not any('Holding entr' in n for n in notes(lib))


# ---------------------------------------------------------------- the second review

def test_a_file_in_the_folder_the_workflow_names_is_met_though_the_app_does_not_know_that_folder():
    def missing(directory, path, side='win'):
        rec = {'key': 'k', 'side': side, 'path': path, 'root_id': 'comfy'}
        return bool(workflows.unmet_refs([row('a.json', ('x.pth', directory))], [rec], (side,), ('comfy',)))
    assert not missing('frame_interpolation', 'C:\\ComfyUI\\models\\Frame_Interpolation\\x.pth')
    assert not missing('controlnet', '/c/models/t2i_adapter/x.pth')
    assert missing('frame_interpolation', '/c/models/detection/x.pth')
    assert missing('frame_interpolation', '/c/models/Frame_Interpolation/x.pth', 'wsl')
    assert missing('loras', '/c/models/t2i_adapter/x.pth')


def test_a_file_held_from_an_unknown_comfyui_folder_is_held_from_its_own_place(world, make_st):
    lib, comfy, _extra, wfdir = world
    make_st(comfy / 'animatediff_models' / 'motion.safetensors', LORA)
    write(wfdir / 'm.json', ui_wf({'type': 'Loader', 'widgets_values': ['motion.safetensors']}))
    scanned(lib)
    hold(lib, 'motion.safetensors')
    assert reasons(lib)['motion.safetensors'] == 'holding'


def test_many_files_of_one_name_are_counted_not_all_listed(world, make_st):
    lib, comfy, _extra, wfdir = world
    for i in range(8):
        make_st(comfy / 'loras' / ('d%d' % i) / 'same.safetensors', LORA)
    write(wfdir / 'm.json', ui_wf(*[{'type': 'LoraLoader', 'widgets_values': ['old%d/same.safetensors' % i]}
                                    for i in range(3)]))
    scanned(lib)
    got = [i for i in lib.missing_models()['items'] if i['name'].endswith('same.safetensors')]
    assert [(i['reason'], len(i['files']), i['files_total']) for i in got] == [('elsewhere', 5, 8)] * 3
    cached = [g for g in lib._unmet() if g['name'].endswith('same.safetensors')]
    assert cached[0]['loose'][0] is cached[1]['loose'][0]  # shared, not one per model


def test_only_the_unusable_entries_with_a_listed_name_are_counted(world, monkeypatch):
    lib = world[0]
    hold(lib, 'held.safetensors')
    real = lib._list_held
    monkeypatch.setattr(lib, '_list_held', lambda side: [
        dict(e, id=e['id'] + str(i), state='damaged', problem='bad',
             files=e['files'] if i == 0 else [dict(f, name='other%d.safetensors' % i) for f in e['files']])
        for e in real(side) for i in range(3)])
    assert '1 Holding entry could not be used.' in notes(lib)
