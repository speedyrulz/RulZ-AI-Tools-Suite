"""0.13.7, fixes of an audit: writes that gave up on a lock, holding entries without files, holding folders that could not
be read, crafted model files the pickle check passed, messages of closed dialogs, and the start scripts."""
import asyncio
import binascii
import errno
import gc
import io
import os
import pickle
import socket
import sqlite3
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import warnings
import venv
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import fsops, inbox, main, picklescan, service, sources
from rulz_model_library import index as index_mod
from rulz_model_library.config import Root, Settings, WorkflowFolder
from rulz_model_library.fileops import OpFailed
from rulz_model_library.service import Library
from rulz_model_library.ui.space_tab import SpaceTab
from test_0135_launcher import WIN, copy, start  # noqa: F401  (copy is a fixture)
from test_030_wiring_ui import WiringLibrary, click
from test_ui_actions import _page

posix_only = pytest.mark.skipif(WIN, reason='needs a POSIX file system')


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, 'timed out waiting'
        time.sleep(0.02)


@pytest.fixture
def libs(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    made = []

    def make(*roots, **kw):
        lib = Library(Settings(roots=list(roots), hash_auto=False, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        wait_until(lib._ready.is_set)
        return lib

    yield make
    for lib in made:
        lib.close()


def win(path, rid='w'):
    return Root(rid, rid.upper(), 'win', str(path), 'custom')


def rescan(lib, **kw):
    lib.rescan(**kw)
    wait_until(lambda: not lib.scan_status()['running'])


# ---------------------------------------------------------------- the index: a write that gave up on a lock

WRITES = {
    'begin_scan': lambda ix: ix.begin_scan(None),
    'finish_scan': lambda ix: ix.finish_scan(1),
    'finish_root': lambda ix: ix.finish_root('r', 1),
    'delete_side': lambda ix: ix.delete_side('wsl'),
    'set_meta': lambda ix: ix.set_meta('a', 'b'),
    'delete_root': lambda ix: ix.delete_root('r'),
    'set_kind': lambda ix: ix.set_kind('k', 'lora'),
    'delete_key': lambda ix: ix.delete_key('k'),
    'set_hash_error': lambda ix: ix.set_hash_error('win', 'p', 'x'),
    'set_hash_error with a size': lambda ix: ix.set_hash_error('win', 'p', 'x', 1, 1.0),
    'set_runs': lambda ix: ix.set_runs({'k': None}),
    'put_civitai': lambda ix: ix.put_civitai('a' * 64, {}),
    'put_pickle': lambda ix: ix.put_pickle('k', 1, 1.0, 'ok', {}),
    'clear_unchecked_pickle': lambda ix: ix.clear_unchecked_pickle(),
    'prune_pickle': lambda ix: ix.prune_pickle(),
}


@pytest.mark.parametrize('name', WRITES)
def test_a_write_that_gave_up_on_a_lock_leaves_no_open_transaction(tmp_path, monkeypatch, name):
    monkeypatch.setattr(index_mod, 'CONNECT_TIMEOUT', 0.05)
    ix = index_mod.Index(tmp_path / 'index.sqlite')
    with ThreadPoolExecutor(1) as page, ThreadPoolExecutor(1) as other:
        page.submit(ix.get_meta, 'q').result()
        lock = sqlite3.connect(tmp_path / 'index.sqlite')
        lock.execute('BEGIN IMMEDIATE')
        with pytest.raises(sqlite3.OperationalError):
            page.submit(WRITES[name], ix).result()
        lock.rollback()
        lock.close()
        page.submit(ix.get_meta, 'q').result()
        other.submit(ix.set_meta, 'q', 'new').result()
        assert page.submit(ix.get_meta, 'q').result() == 'new'  # not the state at the time of the error
        page.submit(ix.set_meta, 'z', '1').result()  # and it can write again
        page.submit(ix.release_thread).result()
        other.submit(ix.release_thread).result()
    ix.close()


# ---------------------------------------------------------------- file actions that worked, with a locked index

def test_an_action_that_worked_says_so_when_the_list_cannot_be_written(libs, tmp_path, make_st, monkeypatch):
    make_st(tmp_path / 'm' / 'a.safetensors')
    make_st(tmp_path / 'm' / 'b.safetensors')
    lib = libs(win(tmp_path / 'm'))
    rescan(lib)
    keys = {Path(r['path']).name: r['key'] for r in lib._index.all_files()}

    def locked(*a, **k):
        raise sqlite3.OperationalError('database is locked')

    monkeypatch.setattr(lib._index, 'move_row', locked)
    monkeypatch.setattr(lib._index, 'delete_key', locked)
    lib.rename(keys['a.safetensors'], 'new.safetensors')
    wait_until(lambda: not lib.action_status()['running'])
    last = lib.action_status()['last']
    assert not last['ok'] and 'was renamed to' in last['message'] and 'rescan its folder' in last['message']
    assert (tmp_path / 'm' / 'new.safetensors').exists()
    lib.delete(keys['b.safetensors'])
    wait_until(lambda: not lib.action_status()['running'])
    last = lib.action_status()['last']
    assert 'is in the holding folder' in last['message'] and 'database is locked' in last['message']
    assert len(lib.held()) == 1


# ---------------------------------------------------------------- holding: an entry none of whose files moved in

@pytest.fixture
def stuck(libs, tmp_path, make_st, monkeypatch):
    """The app was stopped after the journal was written, before the first file moved."""
    model = make_st(tmp_path / 'm' / 'a.safetensors')
    lib = libs(win(tmp_path / 'm'))
    hold = Path(os.environ['RULZ_ML_HOLDING_WIN'])

    class Stopped(BaseException):
        pass

    def stop(*a, **k):
        raise Stopped()

    st = model.stat()
    with monkeypatch.context() as m:
        m.setattr(fsops, '_move_all', stop)
        m.setattr(fsops.os, 'rmdir', lambda *a, **k: (_ for _ in ()).throw(OSError('stopped')))
        with pytest.raises(Stopped):
            fsops.hold(str(model), str(hold), 'win', 'w', 'delete', None, [str(tmp_path / 'm')],
                       [str(tmp_path / 'm')], st.st_size, st.st_mtime)
    return lib, model, hold


def test_an_entry_with_none_of_its_files_can_be_taken_off_the_list(stuck):
    lib, model, hold = stuck
    (e,) = lib.held()
    assert e['state'] == 'moving' and e['emptiable'] and 'only takes this entry off the list' in e['problem']
    with pytest.raises(fsops.OpError):  # never by the automatic emptying
        fsops.empty(str(hold), 'win', e['id'], older_than=time.time() + 9)
    assert len(lib.held()) == 1
    lib.empty([e['entry']])
    wait_until(lambda: not lib.action_status()['running'])
    assert lib.held() == [] and model.exists() and list(hold.glob('*.json')) == []


def test_an_unfinished_entry_with_a_file_in_it_is_still_never_emptied(stuck):
    lib, model, hold = stuck
    (e,) = lib.held()
    (hold / e['id'] / model.name).write_bytes(model.read_bytes())
    (e,) = lib.held()
    assert not e['emptiable']
    with pytest.raises(fsops.OpError) as err:
        fsops.empty(str(hold), 'win', e['id'])
    assert err.value.code == 'incomplete' and (hold / e['id'] / model.name).exists()


# ---------------------------------------------------------------- holding folders that could not be listed

def test_a_holding_folder_that_cannot_be_listed_is_said(libs, tmp_path, monkeypatch):
    lib = libs(win(tmp_path / 'm'))
    monkeypatch.setattr(lib, '_wsl_distro', lambda cancel=None: 'Ubuntu')
    real = lib._list_held

    def listed(side):
        if side == 'wsl':
            raise OpFailed('os', 'the helper stopped')
        return real(side)

    monkeypatch.setattr(lib, '_list_held', listed)
    assert lib.held() == [] and lib.held_problems() == ['WSL: the helper stopped']
    assert lib.space()['holding']['unread'] == ['WSL: the helper stopped']
    monkeypatch.setattr(lib, '_list_held', lambda side: [])
    assert lib.held() == [] and lib.held_problems() == []


def texts(box):
    return ' '.join(str(getattr(e, 'text', '')) for e in box.descendants())


def test_the_holding_tab_does_not_say_nothing_is_held_when_it_could_not_look():
    async def go():
        lib = WiringLibrary()
        lib.unread = ['WSL: the helper stopped']
        lib.held = lambda: []
        lib.held_problems = lambda: list(lib.unread)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            assert 'the helper stopped' in texts(tab._list_box) and 'Nothing in' not in texts(tab._list_box)
            assert 'Nothing' not in tab._summary.text
            lib.unread = []
            await tab.refresh_async()
            assert 'Nothing in the holding folder.' in texts(tab._list_box)
            card = SpaceTab.__new__(SpaceTab)
            with ui.column() as box:
                card._holding_card({'unread': ['WSL: the helper stopped']})
            assert 'the helper stopped' in texts(box) and 'Nothing' not in texts(box)
            h['client'].__exit__(None, None, None)

    asyncio.run(go())


# ---------------------------------------------------------------- dialogs closed while their work still runs

def fire(el, kind):
    for listener in list(el._event_listeners.values()):
        if listener.type == kind:
            el._handle_event({'listener_id': listener.id, 'args': {}})


@pytest.mark.parametrize('which', ['reset', 'rebuild'])
def test_a_slow_failure_after_the_dialog_closed_is_shown(which):
    def fails(*a, **k):
        time.sleep(0.4)  # config tries a file held by another program again for a second
        raise ValueError('settings.json is in use by another program.')

    async def go():
        lib = WiringLibrary()
        lib.settings_reset = lib.request_index_rebuild = fails
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            h['client'].__exit__(None, None, None)
            with h['client']:
                if which == 'reset':
                    page._confirm_way_out('reset', {'state': 'damaged'})
                else:
                    page.settings_tab._index_sig = (False, '')
                    await page.settings_tab._ask_rebuild()
            els = list(h['client'].elements.values())
            click([e for e in els if isinstance(e, ui.button)
                   and e.text in ('Start with default settings', 'Rebuild at the next start')][-1])
            await asyncio.sleep(0.1)
            fire([e for e in els if isinstance(e, ui.dialog)][-1], 'hide')  # the browser says the dialog has closed
            els.clear()
            gc.collect()  # nothing else keeps the deleted dialog
            await asyncio.sleep(0.8)
            assert any('in use by another program' in str(m) for m in user.notify.messages)

    asyncio.run(go())


@pytest.mark.parametrize('error', [ValueError('The file is in use.'), RuntimeError('The file is in use.')])
def test_a_refusal_after_the_action_dialog_closed_is_shown(error):
    from rulz_model_library.ui.actions import PlanDialog

    async def refuse(inputs, plan):
        await asyncio.sleep(0.2)
        raise error

    async def go():
        async with user_simulation() as user:
            h = await _page(user, WiringLibrary())
            h['client'].__exit__(None, None, None)
            with h['client']:
                d = PlanDialog('Delete?', 'Delete', lambda: {'ok': True, 'files': []}, refuse).build()
            await d.initial
            click(d.confirm_btn)
            await asyncio.sleep(0.05)
            fire(d.dialog, 'hide')  # Cancel, while the Library still plans again
            await asyncio.sleep(0.4)
            assert any('The file is in use.' in str(m) for m in user.notify.messages)

    asyncio.run(go())


# ---------------------------------------------------------------- the pickle check goes on after a workflow rescan

def test_the_pickle_check_goes_on_after_a_workflow_folder_rescan(libs, tmp_path, monkeypatch):
    (tmp_path / 'm').mkdir()
    (tmp_path / 'wf').mkdir()
    for i in range(3):
        (tmp_path / 'm' / ('m%d.ckpt' % i)).write_bytes(pickle.dumps({'a': i}))
    real_scan, real_wf = picklescan.scan, service.workflows.scan_folder
    monkeypatch.setattr(picklescan, 'scan', lambda p: (time.sleep(0.4), real_scan(p))[1])
    monkeypatch.setattr(service.workflows, 'scan_folder', lambda *a, **k: (time.sleep(0.8), real_wf(*a, **k))[1])
    lib = libs(win(tmp_path / 'm'), workflow_folders=[WorkflowFolder(id='wf-1', label='W', side='win',
                                                                     path=str(tmp_path / 'wf'))])
    rescan(lib, root_ids=['w'])
    rescan(lib, workflow_ids=['wf-1'])
    wait_until(lambda: {r['pickle']['state'] for r in lib.files()} == {'checked'}, timeout=8)


# ---------------------------------------------------------------- crafted files the pickle check called safe

class Runs:
    def __reduce__(self):
        return os.system, ('echo never',)


EVIL, GOOD = pickle.dumps(Runs(), 2), pickle.dumps({'a': 1}, 2)


def entry(out, name, data, extra=b'', shift=0):
    n, c, at = name.encode(), binascii.crc32(data), len(out)
    out += struct.pack('<IHHHHHIIIHH', 0x04034b50, 20, 0, 0, 0, 33, c, len(data), len(data), len(n), 0) + n + data
    return struct.pack('<IHHHHHHIIIHHHHHII', 0x02014b50, 20, 20, 0, 0, 0, 33, c, len(data), len(data), len(n),
                       len(extra), 0, 0, 0, 0, at - shift) + n + extra


def end_record(n, size, offset):
    return struct.pack('<IHHHHIIH', 0x06054b50, 0, 0, n, n, size, offset, 0)


def record64(n, size, offset):
    return struct.pack('<IQHHIIQQQQ', 0x06064b50, 44, 45, 45, 0, 0, n, n, size, offset)


@pytest.mark.parametrize('name', ['archive/data.pkl', 'archive/notes.txt'])
def test_a_zip_with_a_second_directory_is_not_called_safe(tmp_path, name):
    out = bytearray()
    bad = entry(out, 'archive/data.pkl', EVIL)
    at = len(out)
    out += bad
    probe = bytearray(out)
    entry(probe, name, GOOD)
    shift = len(probe) - at  # the directory zipfile finds is this much later than the one the end record names
    good = entry(out, name, GOOD, shift=shift)
    out += good + end_record(1, len(good), at)
    path = tmp_path / 'x.pt'
    path.write_bytes(out)
    assert zipfile.ZipFile(path).namelist() == [name]  # what Python sees
    assert picklescan.verdict(picklescan.scan(path)) != 'ok'


def test_a_zip64_with_a_second_directory_is_not_called_safe(tmp_path):
    out = bytearray()
    bad = entry(out, 'archive/data.pkl', EVIL)
    at = len(out)
    out += bad
    first = len(out)
    out += record64(1, len(bad), at)
    good = entry(out, 'archive/data.pkl', GOOD)
    at = len(out)
    out += good + record64(1, len(good), at) + struct.pack('<IIQI', 0x07064b50, 0, first, 1)
    out += end_record(1, 0xffffffff, 0xffffffff)
    path = tmp_path / 'x.pt'
    path.write_bytes(out)
    assert picklescan.verdict(picklescan.scan(path)) != 'ok'


def test_a_zip_entry_with_a_second_name_is_checked(tmp_path):
    plain = 'archive/data.pkl'
    field = struct.pack('<BI', 1, binascii.crc32(plain.encode())) + b'archive/notes.txt'
    out = bytearray()
    listed = entry(out, plain, EVIL, struct.pack('<HH', 0x7075, len(field)) + field)
    at = len(out)
    out += listed + end_record(1, len(listed), at)
    path = tmp_path / 'x.pt'
    path.write_bytes(out)
    assert picklescan.verdict(picklescan.scan(path)) == 'danger'


@pytest.mark.parametrize('comment', [b'', b'a comment'])
@pytest.mark.parametrize('zip64', [False, True])
def test_a_normal_zip_is_still_ok(tmp_path, monkeypatch, zip64, comment):
    if zip64:
        monkeypatch.setattr(zipfile, 'ZIP_FILECOUNT_LIMIT', 1)
    path = tmp_path / 'x.pt'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('archive/data.pkl', GOOD)
        z.writestr('archive/version', '3\n')
        z.comment = comment
    assert (b'PK\x06\x07' in path.read_bytes()) == zip64
    res = picklescan.scan(path)
    assert picklescan.verdict(res) == 'ok' and res['error'] == '' and res['format'] == 'zip'


def make_tar(path, members, **kw):
    with tarfile.open(path, 'w:', **kw) as t:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize('first', ['readme.txt', 'archive', None])
@pytest.mark.parametrize('where', ['storages', 'tensors', 'pickle'])
def test_pytorchs_old_tar_format_is_checked(tmp_path, first, where):
    path = tmp_path / 'x.pt'
    make_tar(path, ([(first, b'hello')] if first else [])
             + [(n, EVIL if n == where else GOOD) for n in ('storages', 'tensors', 'pickle')])
    res = picklescan.scan(path)
    assert picklescan.verdict(res) == 'danger' and res['error']
    make_tar(path, [(n, GOOD) for n in ('storages', 'tensors', 'pickle')])
    assert picklescan.verdict(picklescan.scan(path)) == 'unknown'  # never called safe


def test_a_tar_that_lies_about_its_sizes_is_not_read_into_memory(tmp_path):
    info = tarfile.TarInfo('x')
    info.type, info.size = tarfile.GNUTYPE_LONGNAME, 7 * 1024 ** 3
    path = tmp_path / 'x.pt'
    path.write_bytes(info.tobuf(tarfile.GNU_FORMAT) + bytes(4096))
    started = time.monotonic()
    assert picklescan.verdict(picklescan.scan(path)) == 'unknown'
    assert time.monotonic() - started < 5


def test_a_tar_without_those_members_is_judged_as_before(tmp_path):
    path = tmp_path / 'x.pt'
    make_tar(path, [('readme.txt', b'hello')])
    assert 'tar' not in picklescan.scan(path)['error']


# ---------------------------------------------------------------- long names, junctions

def test_a_name_too_long_for_a_verified_copy_is_refused_by_the_plan(tmp_path, make_st):
    (tmp_path / 'to').mkdir()

    def plan(name):
        src = make_st(tmp_path / 'from' / name)
        st = src.stat()
        return fsops.op_copy({'src': str(src), 'dest_dir': str(tmp_path / 'to' / 'new'), 'op_id': '0' * 12,
                              'roots': [str(tmp_path / 'from')], 'dest_roots': [str(tmp_path / 'to')],
                              'expect_size': st.st_size, 'expect_mtime': st.st_mtime}, dry=True)

    with pytest.raises(fsops.OpError) as e:
        plan('x' * 240 + '.safetensors')
    assert 'too long to copy to another drive' in str(e.value)
    assert plan('y' * (255 - 26 - 12) + '.safetensors')['target']


@pytest.mark.skipif(not WIN or not os.environ.get('CI'), reason='writes to a second drive: only on a Windows CI runner')
def test_a_junction_to_another_drive_uses_that_drives_holding_folder(tmp_path):
    import _winapi
    here = os.stat(tmp_path).st_dev
    # (a warning, so that the CI log's summary says whether this ran: `-q` does not list skipped tests)
    other = next((d for d in ('C:\\', 'D:\\', 'E:\\') if os.path.isdir(d) and os.stat(d).st_dev != here), None)
    warnings.warn('junction test: temp folder on %s, second drive %s' % (os.path.splitdrive(tmp_path)[0], other))
    if other is None:
        pytest.skip('this runner has one drive')
    with tempfile.TemporaryDirectory(dir=other) as real:
        Path(real, 'm.safetensors').write_bytes(b'x')
        link = tmp_path / 'models'
        _winapi.CreateJunction(real, str(link))
        try:
            hold = other + fsops.HOLDING_NAME
            assert fsops.default_holding(str(link / 'm.safetensors')).lower() == hold.lower()
            own = os.path.splitdrive(tmp_path)[0] + '\\' + fsops.HOLDING_NAME
            assert [h.lower() for h in fsops._candidate_holdings([str(link)])] == [own.lower(), hold.lower()]
            (tmp_path / 'plain.safetensors').write_bytes(b'x')
            assert fsops.default_holding(str(tmp_path / 'plain.safetensors')).lower() == own.lower()
        finally:
            os.rmdir(link)


# ---------------------------------------------------------------- the address and the port

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def no_library(*a, **k):
    raise AssertionError('the start must stop before the library is made')


@pytest.mark.parametrize('strict', ['', '1'])
@pytest.mark.parametrize('host', ['192.0.2.77', 'no such host', 'a' * 70])
def test_an_address_that_cannot_be_used_is_named(monkeypatch, capsys, host, strict):
    monkeypatch.setenv('RULZ_STRICT_PORT', strict)
    monkeypatch.setattr(main, 'Library', no_library)
    monkeypatch.setattr(main, '_already_running', lambda port: False)
    with pytest.raises(SystemExit) as e:
        main.main(['--host', host, '--port', str(free_port()), '--no-browser'])
    err = capsys.readouterr().err
    assert e.value.code == 1 and 'cannot listen on the address ' + host in err and 'in use by another' not in err


def test_the_tray_and_an_ipv6_address(monkeypatch, capsys):
    monkeypatch.setenv('RULZ_STRICT_PORT', '1')
    monkeypatch.setattr(main, 'Library', no_library)
    with pytest.raises(SystemExit):
        main.main(['--host', '::1', '--no-browser'])
    assert 'only watch an IPv4 address' in capsys.readouterr().err


def test_an_ipv6_address_is_checked_as_one():
    error = main._bind_error('::1', free_port())
    assert error is None or error.errno in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, 10049, 10047)  # no IPv6 here


def test_a_port_in_use_is_still_called_that():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        s.listen()
        assert main._port_taken(main._bind_error('127.0.0.1', s.getsockname()[1]))


@pytest.mark.parametrize('port', ['0', '-5', '70000', 'x'])
def test_a_port_that_is_none_is_refused_in_one_line(port, capsys):
    with pytest.raises(SystemExit) as e:
        main.main(['--port=' + port])
    assert e.value.code == 2 and 'is not a port number (1 to 65535)' in capsys.readouterr().err


def test_a_copy_whose_original_stayed_is_not_called_done(libs, tmp_path, make_st, monkeypatch):
    make_st(tmp_path / 'm' / 'a.safetensors')
    (tmp_path / 'n').mkdir()
    monkeypatch.setattr(fsops, 'same_fs', lambda a, b: False)
    lib = libs(win(tmp_path / 'm'), win(tmp_path / 'n', 'n'))
    rescan(lib)
    key = lib._index.all_files()[0]['key']
    lib.start_hashing([key])
    wait_until(lambda: lib.file(key)['hash_state'] == 'done')
    real = Library._op

    def op(self, side, req, *a, **k):
        if req.get('op') == 'hold' and self._act.get('phase') == 'holding the original':  # not the plan's look
            raise OpFailed('busy', 'a file is in use')
        return real(self, side, req, *a, **k)

    def locked(*a, **k):
        raise sqlite3.OperationalError('database is locked')

    monkeypatch.setattr(Library, '_op', op)
    monkeypatch.setattr(lib._index, 'move_row', locked)
    run, codes = Library._run_one, []

    def run_one(self, *a, **k):
        out = run(self, *a, **k)
        codes.append(out[2])  # (ok, message, code, result): what the inbox and the batch go by
        return out

    monkeypatch.setattr(Library, '_run_one', run_one)
    lib.move(key, 'n', '')
    wait_until(lambda: not lib.action_status()['running'])
    last = lib.action_status()['last']
    assert (tmp_path / 'm' / 'a.safetensors').exists() and (tmp_path / 'n' / 'a.safetensors').exists()
    assert codes == ['busy'] and 'Both copies are there now, but the library list' in last['message'], (codes, last)


# ---------------------------------------------------------------- the inbox

def test_the_inbox_says_which_comfyui_folders_it_can_use(libs, tmp_path):
    lib = libs(win(tmp_path / 'm'))
    root, why = inbox.target_root(lib)
    assert root is None and 'Detect folders' in why and 'by hand' in why


# ---------------------------------------------------------------- the start scripts

def break_env(app, site, how):
    env = site.parents[1] if WIN else site.parents[2]
    if how == 'half made':  # stopped before pip was put in
        for f in (site / 'pip').iterdir():
            f.unlink()
        (site / 'pip').rmdir()
    elif WIN:
        cfg = env / 'pyvenv.cfg'
        cfg.write_text(''.join('home = C:\\gone\n' if line.startswith('home') else line
                               for line in cfg.read_text().splitlines(True) if not line.startswith('executable')))
    else:
        (env / 'bin' / 'python').unlink()
        (env / 'bin' / 'python').symlink_to('/gone/python3')
    return env


@pytest.mark.parametrize('how', ['half made', 'its Python is gone'])
def test_the_launcher_makes_a_broken_environment_again(copy, monkeypatch, how):  # noqa: F811
    app, site = copy
    env = break_env(app, site, how)
    (app / 'requirements.txt').write_text('# nothing, so that this test installs nothing\n')
    monkeypatch.setenv('PIP_NO_INDEX', '1')
    done = start(app)
    assert 'Creating virtual environment' in done.stdout, done.stdout + done.stderr
    python = env / ('Scripts/python.exe' if WIN else 'bin/python')
    assert subprocess.run([python, '-m', 'pip', '--version'], capture_output=True).returncode == 0


def test_the_launcher_refuses_an_old_python_and_leaves_the_environment(copy, monkeypatch, tmp_path):  # noqa: F811
    """An old Python stands in: a program that fails the version check."""
    app, site = copy
    env = break_env(app, site, 'half made')
    old = tmp_path / 'old'
    old.mkdir()
    if WIN:
        system = Path(os.environ['SystemRoot'], 'System32')
        (old / 'python.exe').write_bytes((system / 'where.exe').read_bytes())
        monkeypatch.setenv('PATH', '%s;%s' % (old, system))
    else:
        (old / 'python').write_text('#!/bin/sh\n[ "$1" = -V ] && echo Python 3.10.12 && exit 0\nexit 1\n')
        (old / 'python').chmod(0o755)
        monkeypatch.setenv('PYTHON', str(old / 'python'))
    done = start(app)
    assert done.returncode == 1 and 'needs Python 3.11 or newer' in done.stdout, done.stdout + done.stderr
    assert (env / 'pyvenv.cfg').exists()


@pytest.mark.skipif(not WIN, reason='start-windows.bat')
def test_the_windows_launcher_prints_the_version_without_console(copy):  # noqa: F811
    import sysconfig
    app, site = copy
    (site / 'here.pth').write_text('\n'.join({sysconfig.get_paths()['purelib'], sysconfig.get_paths()['platlib']}))
    done = subprocess.run(['cmd', '/c', str(app / 'start-windows.bat'), '--version'], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120, cwd=app)
    assert 'RulZ Model Library 0.' in done.stdout, done.stdout + done.stderr


@posix_only
def test_the_linux_launcher_can_be_run():
    assert os.access(Path(__file__).resolve().parents[1] / 'start-linux.sh', os.X_OK)
