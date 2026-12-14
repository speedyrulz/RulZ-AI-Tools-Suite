"""0.7.0, the Library side: the settings field, the index table, scanning workflow folders (Windows directly, WSL through
the agent command), "Used by" on the records, the Never used filter, the CSV column, the plan warning, Check a
workflow, the folder methods, detection, and the inert state."""
from __future__ import annotations

import csv
import io
import json
import os
import socket
import sqlite3

import pytest

from rulz_model_library import config, index, sources, wsl, workflows
from rulz_model_library.config import Root, Settings, WorkflowFolder
from rulz_model_library.service import CSV_COLUMNS, Library
from test_060_space import libs, no_real_detection, wait_until  # noqa: F401
from test_070_workflows import chunk, text_chunk, png, node, ui_wf, write


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError('the feature made a network connection')

    monkeypatch.setattr(socket.socket, 'connect', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)


def scanned(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def workflows_scanned(lib, folder_id):
    lib.rescan_workflow_folder(folder_id)
    wait_until(lambda: not lib.scan_status()['running'])


def used(lib, name):
    rec = next(r for r in lib.files() if r['name'] == name)
    return rec['used_by']


@pytest.fixture
def world(libs, tmp_path, make_st):
    """A ComfyUI-like models folder with three files and a workflow folder with three workflows."""
    models = tmp_path / 'ComfyUI' / 'models'
    make_st(models / 'loras' / 'flux' / 'style.safetensors', {'x.lora_A.weight': ('F32', [4])})
    make_st(models / 'loras' / 'plain.safetensors', {'x.lora_A.weight': ('F32', [4])})
    make_st(models / 'checkpoints' / 'never.safetensors', {'w': ('F32', [4])})
    wfdir = tmp_path / 'workflows'
    write(wfdir / 'Alpha.json', ui_wf(node('LoraLoader', ['flux\\style.safetensors']),
                                     node('CheckpointLoaderSimple', ['missing.safetensors'])))
    write(wfdir / 'sub' / 'Beta.json', ui_wf(node('LoraLoader', ['plain.safetensors']),
                                            node('LoraLoader', ['style.safetensors'])))
    write(wfdir / 'bad.json', '{broken')
    lib = libs([Root('win-a', 'ComfyUI models', 'win', str(models), 'comfyui')],
               workflow_folders=[WorkflowFolder('wf-1', 'Workflows', 'win', str(wfdir))])
    wait_until(lib._ready.is_set)
    scanned(lib)
    return lib, models, wfdir


# ---------------------------------------------------------------- settings and index

def test_settings_round_trip_the_workflow_folders(tmp_path):
    s = Settings(workflow_folders=[WorkflowFolder('wf-1', 'A', 'win', 'C:\\w'),
                                   WorkflowFolder('wf-2', 'B', 'wsl', '/home/u/w', enabled=False, detected=False)])
    config.save_settings(s, tmp_path)
    back, status = config.read_settings(tmp_path)
    assert status.state == 'ok' and back.workflow_folders == s.workflow_folders
    raw = json.loads((tmp_path / 'settings.json').read_text(encoding='utf-8'))
    assert raw['workflow_folders'][1] == {'id': 'wf-2', 'label': 'B', 'side': 'wsl', 'path': '/home/u/w',
                                          'enabled': False, 'detected': False}


def test_a_damaged_workflow_folder_entry_is_skipped_and_reported_like_a_root(tmp_path):
    raw = {'roots': [], 'workflow_folders': [
        {'id': 'wf-1', 'label': 'ok', 'side': 'win', 'path': 'C:\\w', 'junk': 1},
        {'id': 'wf-2', 'side': 'mars', 'path': 'x'}, 'text', {'id': '', 'side': 'win', 'path': 'C:\\x'},
        {'id': 'wf-1', 'label': 'again', 'side': 'win', 'path': 'C:\\other'}]}
    (tmp_path / 'settings.json').write_text(json.dumps(raw), encoding='utf-8')
    s, status = config.read_settings(tmp_path)
    assert [f.id for f in s.workflow_folders] == ['wf-1'] and s.workflow_folders[0].label == 'ok'
    assert not hasattr(s.workflow_folders[0], 'junk')  # an unknown key stays out
    assert status.state == 'invalid' and status.invalid_fields == ['workflow_folders']
    assert status.duplicate_roots == ['wf-1'] and not status.problem  # reported, but the Library is not inert
    (tmp_path / 'settings.json').write_text(json.dumps({'workflow_folders': 'nope'}), encoding='utf-8')
    s, status = config.read_settings(tmp_path)
    assert s.workflow_folders == [] and status.invalid_fields == ['workflow_folders']
    (tmp_path / 'settings.json').write_text(json.dumps({'roots': []}), encoding='utf-8')
    assert config.read_settings(tmp_path)[0].workflow_folders == []  # an older file has none


def test_the_workflows_table_is_added_with_repair_and_not_without(tmp_path):
    idx = index.Index(tmp_path / 'a.sqlite')
    rows = [{'path': 'C:\\w\\a.json', 'size': 5, 'mtime': 1.5, 'kind': 'ui', 'refs': [{'name': 'x.safetensors'}],
             'error': ''}]
    idx.put_workflows('wf-1', 'win', rows, 7)
    out = idx.workflow_rows()
    assert out == [{'side': 'win', 'path': 'C:\\w\\a.json', 'folder_id': 'wf-1', 'name': 'a.json', 'size': 5,
                    'mtime': 1.5, 'kind': 'ui', 'refs': [{'name': 'x.safetensors'}], 'error': ''}]
    assert idx.workflow_known('wf-1') == {'C:\\w\\a.json': (5, 1.5)}
    idx.close()
    con = sqlite3.connect(tmp_path / 'a.sqlite')
    cols = [r[1] for r in con.execute('PRAGMA table_info(workflows)')]
    con.close()
    assert cols == ['side', 'path', 'folder_id', 'name', 'size', 'mtime', 'kind', 'refs', 'error', 'seen']
    # the settings-problem state: no table, no writes, nothing raises
    idle = index.Index(tmp_path / 'b.sqlite', repair=False)
    idle.put_workflows('wf-1', 'win', rows, 1)
    idle.touch_workflows('wf-1', 'win', ['x'], 1)
    assert idle.workflow_rows() == [] and idle.workflow_known('wf-1') == {}
    assert idle.finish_workflow_folder('wf-1', 1) == 0 and idle.delete_workflow_folder('wf-1') == 0
    assert idle.keep_workflow_folders([]) == 0
    idle.close()
    con = sqlite3.connect(tmp_path / 'b.sqlite')
    assert not con.execute("SELECT 1 FROM sqlite_master WHERE name='workflows'").fetchall()
    con.close()


def test_an_old_index_gets_the_table_at_the_next_open(tmp_path):
    con = sqlite3.connect(tmp_path / 'old.sqlite')
    con.executescript(index.SCHEMA_BASE)
    con.close()
    idx = index.Index(tmp_path / 'old.sqlite')
    assert idx.workflow_rows() == []
    idx.put_workflows('wf-1', 'win', [{'path': 'p', 'size': 1, 'mtime': 1.0, 'refs': []}], 1)
    assert len(idx.workflow_rows()) == 1
    idx.close()


def test_touch_and_finish_keep_what_a_scan_saw_and_forget_the_rest(tmp_path):
    idx = index.Index(tmp_path / 'a.sqlite')
    mk = lambda p: {'path': p, 'size': 1, 'mtime': 1.0, 'kind': 'ui', 'refs': [], 'error': ''}  # noqa: E731
    idx.put_workflows('wf-1', 'win', [mk('a'), mk('b'), mk('c')], 1)
    idx.put_workflows('wf-2', 'win', [mk('z')], 1)
    idx.put_workflows('wf-1', 'win', [mk('b')], 2)
    idx.touch_workflows('wf-1', 'win', ['a'], 2)
    assert idx.finish_workflow_folder('wf-1', 2) == 1  # c was not seen
    assert sorted(r['path'] for r in idx.workflow_rows()) == ['a', 'b', 'z']
    assert idx.keep_workflow_folders(['wf-2']) == 2
    assert [r['path'] for r in idx.workflow_rows()] == ['z']
    idx.close()


# ---------------------------------------------------------------- scanning and "Used by"

def test_used_by_lists_the_workflows_with_match_and_possible(world):
    lib, models, wfdir = world
    style = used(lib, 'style.safetensors')
    assert [(w['workflow'], w['match']) for w in style] == [('Alpha', 'yes'), ('Beta', 'possible')]
    assert set(style[0]) == {'workflow', 'side', 'path', 'folder_id', 'match'}
    assert style[0]['folder_id'] == 'wf-1' and style[0]['side'] == 'win'
    assert style[0]['path'] == str(wfdir / 'Alpha.json') and style[1]['path'] == str(wfdir / 'sub' / 'Beta.json')
    assert [(w['workflow'], w['match']) for w in used(lib, 'plain.safetensors')] == [('Beta', 'yes')]
    assert used(lib, 'never.safetensors') == []


def test_a_damaged_workflow_is_stored_with_its_error_and_names_nothing(world):
    lib, _, wfdir = world
    rows = {r['name']: r for r in lib._index.workflow_rows()}
    assert set(rows) == {'Alpha.json', 'Beta.json', 'bad.json'}
    assert rows['bad.json']['error'] and rows['bad.json']['refs'] == [] and rows['bad.json']['kind'] == 'unknown'
    assert rows['Alpha.json']['kind'] == 'ui' and rows['Alpha.json']['size'] == (wfdir / 'Alpha.json').stat().st_size


def test_no_workflow_folder_on_means_no_used_by_at_all(libs, tmp_path, make_st):
    models = tmp_path / 'models'
    make_st(models / 'loras' / 'x.safetensors', {'x.lora_A.weight': ('F32', [4])})
    wf = tmp_path / 'wf'
    write(wf / 'a.json', ui_wf(node('LoraLoader', ['x.safetensors'])))
    lib = libs([Root('r', 'Models', 'win', str(models), 'custom')],
               workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wf), enabled=False)])
    wait_until(lib._ready.is_set)
    scanned(lib)
    assert lib.files()[0]['used_by'] is None and 'workflows' not in lib.facets()
    assert lib.files(never_used=True) == [] and lib._index.workflow_rows() == []
    assert 'used_by' in CSV_COLUMNS


def test_a_rescan_parses_only_the_changed_files(world, monkeypatch):
    lib, _, wfdir = world
    calls = []
    real = workflows.read_workflow
    monkeypatch.setattr(workflows, 'read_workflow', lambda path, size: calls.append(os.path.basename(path)) or real(path, size))
    scanned(lib)
    assert calls == []  # nothing changed
    write(wfdir / 'Alpha.json', ui_wf(node('LoraLoader', ['flux/style.safetensors']), node('X', ['more.safetensors'])))
    write(wfdir / 'New.json', ui_wf(node('LoraLoader', ['plain.safetensors'])))
    scanned(lib)
    assert sorted(calls) == ['Alpha.json', 'New.json']
    assert [w['workflow'] for w in used(lib, 'plain.safetensors')] == ['Beta', 'New']


def test_files_gone_from_a_folder_lose_their_rows_and_their_used_by(world):
    lib, _, wfdir = world
    os.remove(wfdir / 'sub' / 'Beta.json')
    scanned(lib)
    assert sorted(r['name'] for r in lib._index.workflow_rows()) == ['Alpha.json', 'bad.json']
    assert used(lib, 'plain.safetensors') == []
    assert [w['workflow'] for w in used(lib, 'style.safetensors')] == ['Alpha']


def test_a_folder_that_cannot_be_read_keeps_its_rows(world):
    lib, _, wfdir = world
    lib._settings.workflow_folders[0] = WorkflowFolder('wf-1', 'Workflows', 'win', str(wfdir / 'gone'))
    scanned(lib)
    assert len(lib._index.workflow_rows()) == 3  # an incomplete read forgets nothing
    assert any('folder not found' in e for e in lib.scan_status()['errors'])


def test_turning_a_folder_off_or_removing_it_drops_its_rows(world):
    lib, _, wfdir = world
    ver = lib.view_version()
    lib.set_workflow_folder_enabled('wf-1', False)
    assert lib._index.workflow_rows() == [] and used(lib, 'style.safetensors') is None
    assert lib.view_version() != ver
    lib.set_workflow_folder_enabled('wf-1', True)
    workflows_scanned(lib, 'wf-1')
    assert len(lib._index.workflow_rows()) == 3 and used(lib, 'plain.safetensors')
    lib.remove_workflow_folder('wf-1')
    assert lib._index.workflow_rows() == [] and lib.workflow_folders() == []
    assert (wfdir / 'Alpha.json').exists()  # removing only forgets the folder
    assert json.loads((lib._dir / 'settings.json').read_text(encoding='utf-8'))['workflow_folders'] == []


def test_a_scan_of_all_folders_drops_rows_of_folders_that_are_off(world):
    lib, _, _ = world
    lib._settings.workflow_folders[0].enabled = False  # as if turned off without going through the setter
    scanned(lib)
    assert lib._index.workflow_rows() == []


def test_a_folders_own_rescan_reads_only_that_folder_and_no_model_folder(world, monkeypatch):
    lib, models, wfdir = world
    finished = lib._index.last_finished()
    walked = []
    monkeypatch.setattr(lib._index, 'begin_scan', lambda *a, **k: walked.append(a) or 1)
    other = tmp = wfdir.parent / 'wf2'
    write(other / 'c.json', ui_wf(node('LoraLoader', ['plain.safetensors'])))
    folder = lib.add_workflow_folder('win', str(other))
    assert folder.id == 'wf-2'
    workflows_scanned(lib, 'wf-2')
    assert walked == [] and lib._index.last_finished() == finished  # no model scan, no scan log row
    assert sorted(r['name'] for r in lib._index.workflow_rows()) == sorted(['Alpha.json', 'Beta.json', 'bad.json', 'c.json'])
    assert [w['workflow'] for w in used(lib, 'plain.safetensors')] == ['Beta', 'c']
    with pytest.raises(ValueError, match='not in the list'):
        lib.rescan_workflow_folder('wf-9')
    lib.set_workflow_folder_enabled('wf-2', False)
    with pytest.raises(ValueError, match='Turn the folder on'):
        lib.rescan_workflow_folder('wf-2')


def test_a_single_model_folder_rescan_does_not_read_workflow_folders(world, monkeypatch):
    lib, _, wfdir = world
    write(wfdir / 'Later.json', ui_wf(node('LoraLoader', ['plain.safetensors'])))
    lib.rescan(['win-a'])
    wait_until(lambda: not lib.scan_status()['running'])
    assert 'Later.json' not in [r['name'] for r in lib._index.workflow_rows()]
    scanned(lib)
    assert 'Later.json' in [r['name'] for r in lib._index.workflow_rows()]


# ---------------------------------------------------------------- the Never used filter, facets and CSV

def test_never_used_filters_files_with_no_match_and_no_possible_match(world):
    lib, _, _ = world
    assert [r['name'] for r in lib.files(never_used=True)] == ['never.safetensors']
    assert lib.facets()['workflows'] == {'never_used': 1}
    both = lib.files(never_used=True, kind='lora')
    assert both == []  # combined with another filter


def test_the_csv_has_a_used_by_column_with_the_number_of_workflows(world):
    lib, _, _ = world
    rows = list(csv.reader(io.StringIO(lib.export_csv().decode('utf-8-sig'))))
    assert rows[0][-2:] == ['used_by', 'update_version'] and tuple(rows[0]) == CSV_COLUMNS
    by = {r[0]: r[-2] for r in rows[1:]}
    assert by == {'style.safetensors': '2', 'plain.safetensors': '1', 'never.safetensors': '0'}
    only = list(csv.reader(io.StringIO(lib.export_csv(never_used=True).decode('utf-8-sig'))))
    assert [r[0] for r in only[1:]] == ['never.safetensors']
    lib.set_workflow_folder_enabled('wf-1', False)
    rows = list(csv.reader(io.StringIO(lib.export_csv().decode('utf-8-sig'))))
    assert {r[-1] for r in rows[1:]} == {''}  # nothing is known without a workflow folder


# ---------------------------------------------------------------- the plan warning

def test_the_plan_names_up_to_ten_workflows_and_says_how_many_more(world):
    lib, models, wfdir = world
    for i in range(12):
        write(wfdir / ('W%02d.json' % i), ui_wf(node('LoraLoader', ['plain.safetensors'])))
    scanned(lib)
    key = next(r['key'] for r in lib.files() if r['name'] == 'plain.safetensors')
    plan = lib.plan_action('rename', key, 'renamed.safetensors')
    assert plan['ok'], plan
    line = next(w for w in plan['warnings'] if w.startswith('These workflows'))
    assert line.startswith('These workflows use this file and will not find it after the rename: Beta, W00, W01')
    assert line.endswith('W08 (and 3 more).') and line.count(',') == 9
    assert 'need the new name' not in ' '.join(plan['warnings'])  # the specific line replaces the general one
    for op, word in (('delete', 'delete'),):
        text = next(w for w in lib.plan_action(op, key)['warnings'] if w.startswith('These workflows'))
        assert 'after the %s:' % word in text


def test_a_possible_match_is_marked_in_the_plan_and_no_match_keeps_the_general_line(world):
    lib, _, _ = world
    key = next(r['key'] for r in lib.files() if r['name'] == 'style.safetensors')
    line = next(w for w in lib.plan_action('rename', key, 'x2.safetensors')['warnings'] if w.startswith('These workflows'))
    assert line.endswith('Alpha, Beta (possible).')
    key = next(r['key'] for r in lib.files() if r['name'] == 'never.safetensors')
    warnings = lib.plan_action('rename', key, 'x3.safetensors')['warnings']
    assert 'ComfyUI workflows that name this file need the new name.' in warnings
    assert not any(w.startswith('These workflows') for w in warnings)
    assert 'will not find it' in ' '.join(lib.plan_action('delete', key)['warnings'])


def test_without_workflow_folders_the_plan_warning_is_the_old_one(libs, tmp_path, make_st):
    models = tmp_path / 'ComfyUI' / 'models'
    make_st(models / 'loras' / 'x.safetensors', {'x.lora_A.weight': ('F32', [4])})
    lib = libs([Root('r', 'M', 'win', str(models), 'comfyui')])
    wait_until(lib._ready.is_set)
    scanned(lib)
    warnings = lib.plan_action('rename', lib.files()[0]['key'], 'y.safetensors')['warnings']
    assert 'ComfyUI workflows that name this file need the new name.' in warnings


# ---------------------------------------------------------------- Check a workflow

def test_check_a_workflow_says_have_possible_and_missing(world, no_network):
    lib, _, _ = world
    data = ui_wf(node('LoraLoader', ['flux/style.safetensors']), node('LoraLoader', ['plain.safetensors']),
                 node('CheckpointLoaderSimple', ['nothing.safetensors']),
                 node('X', models=[{'name': 'nothing.safetensors', 'directory': 'checkpoints',
                                    'url': 'https://huggingface.co/a/b/resolve/main/nothing.safetensors'}]))
    out = lib.check_workflow(data, 'mine.json')
    assert out['ok'] and out['kind'] == 'ui' and out['name'] == 'mine.json' and out['error'] == ''
    assert (out['have'], out['missing']) == (2, 1)
    items = {i['name']: i for i in out['items']}
    assert items['flux/style.safetensors']['status'] == 'have' and items['plain.safetensors']['status'] == 'have'
    have = items['flux/style.safetensors']['have'][0]
    assert have['side'] == 'win' and have['path'].endswith('style.safetensors') and have['match'] == 'yes'
    miss = items['nothing.safetensors']
    assert miss['status'] == 'missing' and miss['have'] == []
    assert [l['url'] for l in miss['links']] == ['https://huggingface.co/a/b/resolve/main/nothing.safetensors']


def test_check_a_workflow_with_a_possible_match_and_search_links(world):
    lib, _, _ = world
    out = lib.check_workflow(ui_wf(node('X', ['sub/dir/style.safetensors']), node('X', ['ghost.safetensors'])), 'a.json')
    items = {i['name']: i for i in out['items']}
    assert items['sub/dir/style.safetensors']['status'] == 'possible'
    assert items['sub/dir/style.safetensors']['have'][0]['match'] == 'possible'
    assert [l['url'] for l in items['ghost.safetensors']['links']] == [
        'https://civitai.com/search/models?query=ghost', 'https://huggingface.co/models?search=ghost']


def test_check_a_workflow_reads_pngs_and_reports_unreadable_files(world):
    lib, _, _ = world
    pic = png(text_chunk('workflow', ui_wf(node('LoraLoader', ['plain.safetensors'])).decode()))
    out = lib.check_workflow(pic, 'pic.png')
    assert out['ok'] and out['kind'] == 'png' and out['items'][0]['status'] == 'have'
    for data in (b'{broken', b'', png(text_chunk('Software', 'x')), b'x' * (33 * 1024 * 1024)):
        out = lib.check_workflow(data, 'f')
        assert not out['ok'] and out['error'] and out['items'] == []


def test_check_a_workflow_says_when_the_model_is_not_where_comfyui_is(libs, tmp_path, make_st):
    win = tmp_path / 'winmodels'
    make_st(win / 'loras' / 'only-on-windows.safetensors', {'x.lora_A.weight': ('F32', [4])})
    lib = libs([Root('w', 'Win models', 'win', str(win), 'custom'),
                Root('l', 'ComfyUI WSL', 'wsl', '/home/u/ComfyUI/models', 'comfyui')])
    wait_until(lib._ready.is_set)
    lib.rescan(['w'])
    wait_until(lambda: not lib.scan_status()['running'])
    item = lib.check_workflow(ui_wf(node('LoraLoader', ['only-on-windows.safetensors'])), 'a.json')['items'][0]
    assert item['status'] == 'have' and item['not_same_place'] is True


def test_check_a_workflow_changes_nothing_and_sends_nothing(world, no_network):
    lib, models, wfdir = world
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in list(models.rglob('*.*')) + list(wfdir.rglob('*.*'))}
    rev, rows = lib._index.revision, lib._index.workflow_rows()
    lib.check_workflow(ui_wf(node('LoraLoader', ['plain.safetensors'])), 'a.json')
    scanned(lib)
    after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in list(models.rglob('*.*')) + list(wfdir.rglob('*.*'))}
    assert before == after and lib._index.workflow_rows() == rows
    assert sorted(os.listdir(wfdir)) == ['Alpha.json', 'bad.json', 'sub']  # nothing was written next to the workflows


# ---------------------------------------------------------------- WSL folders through the agent

def fake_agent(lib, monkeypatch, replies):
    """Replace wsl.run_agent: `replies(call_index, args, input_data)` returns the lines to print."""
    calls = []

    def run_agent(distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, cancel_grace=0.0,
                  input_data=None):
        calls.append({'distro': distro, 'args': list(args), 'input': input_data})
        for line in replies(len(calls) - 1, args, input_data):
            on_line(line)
        return 0

    monkeypatch.setattr(wsl, 'run_agent', run_agent)
    monkeypatch.setattr(lib, '_wsl_distro', lambda cancel=None: 'Ubuntu')
    return calls


def wf_line(path, refs, size=10, mtime=5.0, kind='ui', error=''):
    return {'type': 'workflow', 'folder': '/w', 'path': path, 'size': size, 'mtime': mtime, 'kind': kind,
            'refs': refs, 'error': error}


def test_a_wsl_folder_is_read_by_the_agent_and_only_changed_files_are_parsed_again(libs, tmp_path, monkeypatch):
    lib = libs([], workflow_folders=[WorkflowFolder('wf-1', 'WSL workflows', 'wsl', '/w')])
    wait_until(lib._ready.is_set)
    ref = {'name': 'x.safetensors', 'node': 'LoraLoader', 'directory': 'loras', 'url': ''}
    calls = fake_agent(lib, monkeypatch, lambda n, args, data: [
        wf_line('/w/a.json', [ref]), wf_line('/w/b.json', [], kind='unknown', error='bad'),
        {'type': 'progress', 'files': 2}, {'type': 'done', 'count': 2}] if n == 0 else [
        {'type': 'same', 'path': '/w/a.json'}, wf_line('/w/b.json', [ref], size=11), wf_line('/w/c.json', []),
        {'type': 'done', 'count': 3}])
    workflows_scanned(lib, 'wf-1')
    assert calls[0]['args'] == ['workflows', '/w'] and calls[0]['distro'] == 'Ubuntu' and calls[0]['input'] is None
    rows = {r['name']: r for r in lib._index.workflow_rows()}
    assert set(rows) == {'a.json', 'b.json'} and rows['a.json']['refs'] == [ref] and rows['a.json']['side'] == 'wsl'
    assert rows['b.json']['error'] == 'bad'
    workflows_scanned(lib, 'wf-1')
    sent = [json.loads(l) for l in calls[1]['input'].decode('ascii').splitlines()]
    assert sorted(s['path'] for s in sent) == ['/w/a.json', '/w/b.json'] and sent[0]['size'] == 10
    rows = {r['name']: r for r in lib._index.workflow_rows()}
    assert set(rows) == {'a.json', 'b.json', 'c.json'} and rows['b.json']['size'] == 11


def test_a_wsl_read_that_did_not_finish_forgets_nothing(libs, monkeypatch):
    lib = libs([], workflow_folders=[WorkflowFolder('wf-1', 'WSL workflows', 'wsl', '/w')])
    wait_until(lib._ready.is_set)
    fake_agent(lib, monkeypatch, lambda n, a, d: [wf_line('/w/a.json', []), wf_line('/w/b.json', []),
                                                  {'type': 'done', 'count': 2}])
    workflows_scanned(lib, 'wf-1')
    fake_agent(lib, monkeypatch, lambda n, a, d: [{'type': 'error', 'path': '/w', 'message': 'permission denied'},
                                                  {'type': 'done', 'count': 0}])
    workflows_scanned(lib, 'wf-1')
    assert sorted(r['name'] for r in lib._index.workflow_rows()) == ['a.json', 'b.json']
    assert any('permission denied' in e for e in lib.scan_status()['errors'])
    fake_agent(lib, monkeypatch, lambda n, a, d: [wf_line('/w/a.json', [])])  # no done line: the agent was cut off
    workflows_scanned(lib, 'wf-1')
    assert len(lib._index.workflow_rows()) == 2
    fake_agent(lib, monkeypatch, lambda n, a, d: [wf_line('/w/a.json', []), {'type': 'done', 'count': 1}])
    workflows_scanned(lib, 'wf-1')
    assert [r['name'] for r in lib._index.workflow_rows()] == ['a.json']  # a complete read forgets b


def test_wsl_without_a_distro_is_an_error_and_forgets_nothing(libs, monkeypatch):
    lib = libs([], workflow_folders=[WorkflowFolder('wf-1', 'WSL workflows', 'wsl', '/w')])
    wait_until(lib._ready.is_set)
    lib._index.put_workflows('wf-1', 'wsl', [{'path': '/w/a.json', 'size': 1, 'mtime': 1.0, 'refs': []}], 1)
    monkeypatch.setattr(lib, '_wsl_distro', lambda cancel=None: '')
    workflows_scanned(lib, 'wf-1')
    assert len(lib._index.workflow_rows()) == 1 and any('WSL' in e for e in lib.scan_status()['errors'])


def test_wsl_and_windows_workflows_both_feed_used_by(libs, tmp_path, make_st, monkeypatch):
    models = tmp_path / 'models'
    make_st(models / 'loras' / 'x.safetensors', {'x.lora_A.weight': ('F32', [4])})
    lib = libs([Root('r', 'M', 'win', str(models), 'custom')],
               workflow_folders=[WorkflowFolder('wf-1', 'WSL', 'wsl', '/w')])
    wait_until(lib._ready.is_set)
    fake_agent(lib, monkeypatch, lambda n, a, d: [wf_line('/w/Lin.json', [{'name': 'x.safetensors', 'directory': ''}]),
                                                  {'type': 'done', 'count': 1}])
    scanned(lib)
    only = used(lib, 'x.safetensors')
    assert [(w['workflow'], w['side'], w['match']) for w in only] == [('Lin', 'wsl', 'yes')]


# ---------------------------------------------------------------- folder methods and detection

def test_adding_a_workflow_folder_checks_it_and_refuses_overlaps(libs, tmp_path):
    lib = libs([])
    wait_until(lib._ready.is_set)
    a = tmp_path / 'wfs'
    (a / 'inner').mkdir(parents=True)
    f = lib.add_workflow_folder('win', str(a), ' Mine ')
    assert (f.id, f.label, f.side, f.enabled, f.detected) == ('wf-1', 'Mine', 'win', True, False)
    saved = json.loads((lib._dir / 'settings.json').read_text(encoding='utf-8'))['workflow_folders']
    assert saved[0]['path'] == os.path.normpath(str(a))
    for path, text in ((str(a), 'already in the list'), (str(a / 'inner'), 'is inside'), (str(tmp_path), 'contains')):
        with pytest.raises(ValueError, match=text):
            lib.add_workflow_folder('win', path)
    for args in (('win', ''), ('win', str(tmp_path / 'nope')), ('mars', 'x')):
        with pytest.raises(ValueError):
            lib.add_workflow_folder(*args)
    other = tmp_path / 'other'
    other.mkdir()
    assert lib.add_workflow_folder('win', str(other)).id == 'wf-2'
    lib.remove_workflow_folder('wf-1')
    assert lib.add_workflow_folder('win', str(a)).id == 'wf-1'  # a free id is reused


def test_adding_a_wsl_workflow_folder_needs_a_distro_and_an_existing_folder(libs, tmp_path, monkeypatch):
    lib = libs([])
    wait_until(lib._ready.is_set)
    with pytest.raises(ValueError, match='WSL is not available'):
        lib.add_workflow_folder('wsl', '/home/u/w')
    monkeypatch.setattr(lib, '_wsl_distro', lambda cancel=None: 'Ubuntu')
    with pytest.raises(ValueError, match='inside WSL'):
        lib.add_workflow_folder('wsl', 'relative/path')
    fake = tmp_path / 'wslview'
    (fake / 'home' / 'u' / 'w').mkdir(parents=True)
    monkeypatch.setattr(wsl, 'unc_path', lambda distro, posix: str(fake) + posix)
    f = lib.add_workflow_folder('wsl', '/home/u/w/')
    assert f.path == '/home/u/w' and f.side == 'wsl' and f.label == 'w (WSL)'
    with pytest.raises(ValueError, match='does not exist in Ubuntu'):
        lib.add_workflow_folder('wsl', '/home/u/missing')


def comfy_tree(base):
    for rel in ('user/default/workflows', 'user/default/subgraphs', 'user/alice/workflows', 'user/alice/other',
                'models'):
        (base / rel).mkdir(parents=True)
    (base / 'user' / 'file.txt').write_text('x')


def test_detection_finds_workflows_and_subgraphs_of_the_listed_comfyui_folders(tmp_path):
    base = tmp_path / 'ComfyUI'
    comfy_tree(base)
    roots = [Root('c', 'ComfyUI', 'win', str(base / 'models'), 'comfyui'),
             Root('x', 'Other', 'win', str(tmp_path / 'x' / 'models'), 'custom'),
             Root('n', 'No models folder', 'win', str(base / 'user'), 'comfyui')]
    found = sources.detect_workflow_folders(roots)
    assert sorted((f.label, f.path) for f in found) == sorted([
        ('ComfyUI workflows (Windows)', str(base / 'user' / 'default' / 'workflows')),
        ('ComfyUI subgraphs (Windows)', str(base / 'user' / 'default' / 'subgraphs')),
        ('ComfyUI workflows, alice (Windows)', str(base / 'user' / 'alice' / 'workflows'))])
    assert all(f.side == 'win' and f.enabled and f.detected for f in found)
    assert sources.detect_workflow_folders([Root('c', 'C', 'win', str(tmp_path / 'none' / 'models'), 'comfyui')]) == []


def test_detection_of_a_wsl_install_goes_through_its_unc_path_and_needs_the_distro(tmp_path, monkeypatch):
    fake = tmp_path / 'wslview'
    comfy_tree(fake / 'home' / 'u' / 'ComfyUI')
    monkeypatch.setattr(wsl, 'unc_path', lambda distro, posix: str(fake) + posix)
    roots = [Root('l', 'ComfyUI (WSL)', 'wsl', '/home/u/ComfyUI/models', 'comfyui')]
    assert sources.detect_workflow_folders(roots, '') == []
    found = sources.detect_workflow_folders(roots, 'Ubuntu')
    assert sorted(f.path for f in found) == ['/home/u/ComfyUI/user/alice/workflows',
                                             '/home/u/ComfyUI/user/default/subgraphs',
                                             '/home/u/ComfyUI/user/default/workflows']
    assert all(f.side == 'wsl' and 'WSL' in f.label for f in found)


def test_detection_never_looks_at_the_forbidden_install(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, 'FORBIDDEN', (os.path.normpath(str(tmp_path / 'ComfyUI')).lower(),))
    comfy_tree(tmp_path / 'ComfyUI')
    assert sources.detect_workflow_folders([Root('c', 'C', 'win', str(tmp_path / 'ComfyUI' / 'models'), 'comfyui')]) == []


def test_find_workflow_folders_adds_the_new_ones_once(libs, tmp_path):
    base = tmp_path / 'ComfyUI'
    comfy_tree(base)
    lib = libs([Root('c', 'ComfyUI', 'win', str(base / 'models'), 'comfyui')],
               workflow_folders=[WorkflowFolder('wf-1', 'mine', 'win', str(base / 'user' / 'default' / 'workflows'))])
    wait_until(lib._ready.is_set)
    found = lib.detect_workflow_folders()
    assert len(found) == 2  # the one already listed is not offered again
    assert lib.add_detected_workflow_folders(found) == 2
    assert sorted(f.id for f in lib.workflow_folders()) == ['wf-1', 'wf-2', 'wf-3']
    assert lib.add_detected_workflow_folders(found) == 0 and lib.detect_workflow_folders() == []


def test_a_start_with_folders_and_no_workflow_folders_finds_them_once(libs, tmp_path):
    base = tmp_path / 'ComfyUI'
    comfy_tree(base)
    write(base / 'user' / 'default' / 'workflows' / 'a.json', ui_wf(node('LoraLoader', ['x.safetensors'])))
    lib = libs([Root('c', 'ComfyUI', 'win', str(base / 'models'), 'comfyui')])
    wait_until(lambda: len(lib.workflow_folders()) == 3)
    assert all(f.detected for f in lib.workflow_folders())
    wait_until(lambda: not lib.scan_status()['running'] and lib._index.workflow_rows())
    assert [r['name'] for r in lib._index.workflow_rows()] == ['a.json']
    assert lib._index.get_meta('workflow_folders_detected')
    for f in list(lib.workflow_folders()):
        lib.remove_workflow_folder(f.id)
    assert lib._auto_workflow_folders() == 0  # the user removed them: they do not come back
    lib.close()
    assert lib._wf_thread is not None and not lib._wf_thread.is_alive()


def test_a_start_that_already_has_workflow_folders_does_not_look(libs, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(sources, 'detect_workflow_folders', lambda roots, distro='': seen.append(1) or [])
    lib = libs([Root('c', 'ComfyUI', 'win', str(tmp_path / 'ComfyUI' / 'models'), 'comfyui')],
               workflow_folders=[WorkflowFolder('wf-1', 'mine', 'win', str(tmp_path))])
    wait_until(lib._ready.is_set)
    assert seen == [] and lib._wf_thread is None


# ---------------------------------------------------------------- the inert state

@pytest.fixture
def inert(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'settings.json').write_text('{not json', encoding='utf-8')
    lib = Library(data_dir=data)
    yield lib
    lib.close()


def test_an_inert_library_writes_nothing_for_workflows(inert, tmp_path):
    lib = inert
    assert lib._inert
    d = tmp_path / 'w'
    d.mkdir()
    for call in (lambda: lib.add_workflow_folder('win', str(d)), lambda: lib.set_workflow_folder_enabled('wf-1', True),
                 lambda: lib.remove_workflow_folder('wf-1'), lambda: lib.rescan_workflow_folder('wf-1'),
                 lambda: lib.detect_workflow_folders(), lambda: lib.add_detected_workflow_folders([]),
                 lambda: lib.rescan(workflow_ids=['wf-1'])):
        with pytest.raises(ValueError, match='settings file could not be read'):
            call()
    assert lib.workflow_folders() == [] and lib._index.workflow_rows() == []
    assert lib._auto_workflow_folders() == 0 and lib._wf_thread is None
    assert lib._index.get_meta('workflow_folders_detected') is None
    assert lib.check_workflow(ui_wf(node('X', ['a.safetensors'])), 'a.json')['items'][0]['status'] == 'missing'  # reading is fine


# ---------------------------------------------------------------- the worker threads end

def test_close_waits_for_a_workflow_scan(world):
    lib, _, wfdir = world
    for i in range(30):
        write(wfdir / ('many%02d.json' % i), ui_wf(node('LoraLoader', ['plain.safetensors'])))
    lib.rescan_workflow_folder('wf-1')
    lib.close()
    assert not lib._scan_thread.is_alive()


# ---------------------------------------------------------------- review fixes: scanned marker, distro change
def test_a_scanned_folder_with_no_workflows_still_says_not_used(libs, tmp_path, make_st):
    models = tmp_path / 'models'
    make_st(models / 'loras' / 'x.safetensors', {'x.lora_A.weight': ('F32', [4])})
    wf = tmp_path / 'wf'
    wf.mkdir()
    lib = libs([Root('r', 'Models', 'win', str(models), 'custom')],
               workflow_folders=[WorkflowFolder('wf-1', 'W', 'win', str(wf))])
    wait_until(lib._ready.is_set)
    scanned(lib)
    assert lib._index.workflow_rows() == [] and lib.files()[0]['used_by'] == []
    assert lib.facets()['workflows'] == {'never_used': 1} and len(lib.files(never_used=True)) == 1


def test_the_last_workflow_deleted_gives_never_used_not_unknown(world):
    lib, _, wfdir = world
    for p in list(wfdir.rglob('*.json')):
        os.remove(p)
    scanned(lib)
    assert lib._index.workflow_rows() == []
    assert used(lib, 'plain.safetensors') == [] and lib.facets()['workflows']['never_used'] == 3


def test_the_scanned_marker_goes_with_off_removed_and_an_incomplete_read(world):
    lib, _, wfdir = world
    assert lib._index.workflow_scanned_ids() == {'wf-1'}
    lib._settings.workflow_folders[0] = WorkflowFolder('wf-1', 'Workflows', 'win', str(wfdir / 'gone'))
    scanned(lib)  # cannot be read: no longer "scanned", the rows stay
    assert lib._index.workflow_scanned_ids() == set()
    # 0.7.0 review: the names already read stay visible, but nothing counts as "never used" without a full read
    assert used(lib, 'plain.safetensors') is not None
    assert lib.files(never_used=True) == [] and 'workflows' not in lib.facets()
    assert not any(r['used_by_complete'] for r in lib.files())
    lib._settings.workflow_folders[0] = WorkflowFolder('wf-1', 'Workflows', 'win', str(wfdir))
    scanned(lib)
    assert lib._index.workflow_scanned_ids() == {'wf-1'}
    lib.set_workflow_folder_enabled('wf-1', False)
    assert lib._index.workflow_scanned_ids() == set()
    lib.set_workflow_folder_enabled('wf-1', True)
    workflows_scanned(lib, 'wf-1')
    assert lib._index.workflow_scanned_ids() == {'wf-1'}
    lib.remove_workflow_folder('wf-1')
    assert lib._index.workflow_scanned_ids() == set()


def test_the_scanned_marker_is_not_written_when_inert(tmp_path):
    ix = index.Index(tmp_path / 'i.db', repair=False)
    ix.set_workflow_scanned('wf-1', 'win', True)
    assert ix.workflow_scanned_ids() == set() and ix.delete_workflow_side('wsl') == 0


def test_a_distro_change_drops_the_wsl_workflows_and_their_marker(libs, monkeypatch):
    lib = libs([], workflow_folders=[WorkflowFolder('wf-1', 'WSL workflows', 'wsl', '/w'),
                                     WorkflowFolder('wf-2', 'Win workflows', 'win', 'C:\\nowhere')])
    wait_until(lib._ready.is_set)
    ref = {'name': 'x.safetensors', 'node': 'LoraLoader', 'directory': 'loras', 'url': ''}
    fake_agent(lib, monkeypatch, lambda n, a, d: [wf_line('/w/a.json', [ref]), {'type': 'done', 'count': 1}])
    workflows_scanned(lib, 'wf-1')
    lib._index.put_workflows('wf-2', 'win', [{'path': 'C:\\nowhere\\b.json', 'size': 1, 'mtime': 1.0, 'refs': []}], 1)
    assert len(lib._index.workflow_rows()) == 2 and 'wf-1' in lib._index.workflow_scanned_ids()
    lib._index.set_meta('wsl_distro', 'Old')
    lib._sync_wsl_rows('Ubuntu')
    assert [r['side'] for r in lib._index.workflow_rows()] == ['win']
    assert 'wf-1' not in lib._index.workflow_scanned_ids()
