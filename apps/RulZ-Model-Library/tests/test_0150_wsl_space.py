"""0.15.0: the true free space for WSL (wslhost.py, Library.wsl_disk and disk_space, the move and inbox warnings, the
Space card and the meter). The registry, the size on disk and the free-space figures are faked: no real WSL or
registry is read."""
from __future__ import annotations

import asyncio
import ntpath
import os
import shutil
import sys
from collections import namedtuple
from types import SimpleNamespace
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import config, fsops, inbox, sources, wsl, wslhost
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from test_060_ui import SPACE, Lib60, labels
from test_ui_actions import _page
from test_ui_new_look import new_lib, open_page

GIB = 2**30
Usage = namedtuple('Usage', 'total used free')
WSL_MODELS = '/home/u/ComfyUI/models'
IS_WIN = sys.platform.startswith('win')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=list(roots), hash_auto=False, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        assert lib._ready.wait(10)
        lib._active = 'Test'
        return lib

    yield make
    for lib in made:
        lib.close()


def fake_registry(monkeypatch, entries, size=50 * GIB):
    monkeypatch.setattr(wslhost, '_read_lxss', lambda: entries)
    monkeypatch.setattr(wslhost, '_size_on_disk', lambda path: size)


def entry(base, **kw):
    return dict({'DistributionName': 'Test', 'BasePath': str(base), 'Version': 2}, **kw)


def fake_usage(monkeypatch, inside=Usage(1000 * GIB, 30 * GIB, 970 * GIB), host=Usage(500 * GIB, 480 * GIB, 20 * GIB)):
    real = shutil.disk_usage

    def usage(path):
        text = str(path)
        if text.startswith('\\\\wsl') or text.startswith('/home/'):
            return inside
        if 'vhd-home' in text:
            return host
        return real(path)

    monkeypatch.setattr(shutil, 'disk_usage', usage)


def host_figures(monkeypatch, free):
    """Library and inbox see a Windows drive with `free` bytes; returns the list of reads."""
    reads: list[str] = []

    def disk(distro):
        reads.append(distro)
        if free is None:
            return None
        return {'vhdx': r'C:\w\ext4.vhdx', 'vhdx_bytes': 50 * GIB, 'host_label': 'C:', 'host_free': free,
                'host_total': 500 * GIB}

    monkeypatch.setattr(wslhost, 'distro_disk', disk)
    return reads


# ---------------------------------------------------------------- wslhost


def test_the_registry_entry_gives_the_disk_file_and_the_drive(tmp_path, monkeypatch):
    base = tmp_path / 'vhd-home'
    fake_registry(monkeypatch, [{'DistributionName': 'Other'}, entry(base)], size=7)
    fake_usage(monkeypatch)
    got = wslhost.distro_disk('tEsT')
    assert got['vhdx'] == os.path.join(str(base), 'ext4.vhdx') and got['vhdx_bytes'] == 7
    assert got['host_free'] == 20 * GIB and got['host_total'] == 500 * GIB
    assert got['host_label'] == (os.path.splitdrive(str(base))[0].upper() or str(base))


def test_base_path_prefix_variables_and_file_name(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_VHD', str(tmp_path / 'vhd-home'))
    fake_usage(monkeypatch)
    fake_registry(monkeypatch, [entry('%RULZ_VHD%', VhdFileName='disk.vhdx')])
    assert wslhost.distro_disk('Test')['vhdx'] == os.path.join(str(tmp_path / 'vhd-home'), 'disk.vhdx')
    fake_registry(monkeypatch, [entry('\\\\?\\' + str(tmp_path / 'vhd-home'))])
    assert wslhost.distro_disk('Test')['vhdx'] == os.path.join(str(tmp_path / 'vhd-home'), 'ext4.vhdx')


@pytest.mark.parametrize('change', [
    {'Version': 1}, {'Version': '2'}, {'BasePath': 5}, {'BasePath': None}, {'BasePath': ''}, {'BasePath': 'relative'},
    {'VhdFileName': r'sub\ext4.vhdx'}, {'VhdFileName': '../ext4.vhdx'}, {'VhdFileName': 'C:x'}, {'VhdFileName': '..'},
    {'VhdFileName': 3}, {'DistributionName': 'Another'}, {'DistributionName': 4},
])
def test_wsl1_unknown_and_odd_values_give_nothing(tmp_path, monkeypatch, change):
    fake_usage(monkeypatch)
    fake_registry(monkeypatch, [entry(tmp_path / 'vhd-home', **change)])
    assert wslhost.distro_disk('Test') is None


def test_an_odd_entry_does_not_hide_the_others_and_errors_never_raise(tmp_path, monkeypatch):
    fake_usage(monkeypatch)
    fake_registry(monkeypatch, [None, 'text', {'DistributionName': 9}, entry(tmp_path / 'vhd-home')])
    assert wslhost.distro_disk('Test') is not None
    assert wslhost.distro_disk('') is None

    def broken(*_a):
        raise OSError('no')

    monkeypatch.setattr(wslhost, '_size_on_disk', broken)
    assert wslhost.distro_disk('Test') is None
    monkeypatch.setattr(wslhost, '_read_lxss', broken)
    assert wslhost.distro_disk('Test') is None


def test_the_real_registry_is_not_read_under_the_tests():
    assert wslhost._read_lxss is wslhost._REAL_READER
    assert wslhost.distro_disk('Test') is None


@pytest.mark.skipif(not IS_WIN, reason='GetCompressedFileSizeW is Windows only')
def test_the_size_on_disk_of_a_real_file(tmp_path):
    p = tmp_path / 'f.bin'
    p.write_bytes(os.urandom(200_000))
    assert wslhost._size_on_disk(str(p)) >= 200_000
    with pytest.raises(OSError):
        wslhost._size_on_disk(str(tmp_path / 'missing'))


def test_the_shortfall_limit(monkeypatch):
    host = {'host_label': 'C:', 'host_free': 10 * GIB}
    limit = 10 * GIB - fsops.FREE_MARGIN
    assert wslhost.shortfall(limit - 1, host) == '' and wslhost.shortfall(limit, host) == ''
    text = wslhost.shortfall(limit + 1, host)
    assert 'C: has 10.0 GB free' in text and 'if this folder is on the wsl disk' in text.lower()
    assert wslhost.shortfall(10**15, None) == ''


# ---------------------------------------------------------------- Library


def test_disk_space_and_wsl_disk_use_wsls_own_disk(libs, tmp_path, monkeypatch):
    fake_usage(monkeypatch)
    fake_registry(monkeypatch, [entry(tmp_path / 'vhd-home')])
    lib = libs([Root('wsl-mnt', 'On D', 'wsl', '/mnt/d/models', 'custom'),
                Root('wsl-comfy', 'ComfyUI', 'wsl', WSL_MODELS, 'comfyui')])
    monkeypatch.setattr(lib, '_local_path', lambda side, path: path)
    monkeypatch.setattr(fsops, 'nearest_existing', lambda p: p)
    disks = [d for d in lib.disk_space() if d['label'] != 'D:']  # D: only when this machine has one
    assert [d['label'] for d in disks] == ['WSL']
    assert disks[0]['free'] == 970 * GIB and disks[0]['host_free'] == 20 * GIB and disks[0]['host_total'] == 500 * GIB
    got = lib.wsl_disk()
    assert got == {'distro': 'Test', 'vhdx': os.path.join(str(tmp_path / 'vhd-home'), 'ext4.vhdx'),
                   'vhdx_bytes': 50 * GIB, 'used': 30 * GIB, 'free_inside': 970 * GIB,
                   'host_label': got['host_label'], 'host_free': 20 * GIB, 'host_total': 500 * GIB,
                   'held_back': 20 * GIB}
    assert lib.space()['wsl_disk'] == got
    fake_registry(monkeypatch, [entry(tmp_path / 'vhd-home')], size=GIB)
    assert lib.wsl_disk()['held_back'] == 0
    fake_registry(monkeypatch, [])
    assert lib.wsl_disk() is None and 'wsl_disk' not in lib.space()
    assert not any('host_free' in d for d in lib.disk_space())


def test_only_mnt_folders_give_no_wsl_disk(libs, monkeypatch):
    reads = host_figures(monkeypatch, GIB)
    lib = libs([Root('wsl-mnt', 'On D', 'wsl', '/mnt/d/models', 'custom')])
    assert lib.wsl_disk() is None and 'wsl_disk' not in lib.space()
    asked = []
    monkeypatch.setattr(fsops, 'IS_WINDOWS', True)
    monkeypatch.setattr(fsops, 'nearest_existing', lambda p: p)
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: asked.append(p) or Usage(100, 40, 60))
    assert lib.disk_space() == [{'label': 'D:', 'free': 60, 'total': 100}]  # the meter of the drive it is on
    assert asked == ['D:\\models'] and reads == []


def test_wsls_root_is_asked_for_with_a_trailing_backslash(libs, monkeypatch):
    host_figures(monkeypatch, GIB)
    lib = libs([Root('wsl-comfy', 'ComfyUI', 'wsl', WSL_MODELS, 'comfyui')])
    asked = []
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: asked.append(p) or Usage(100, 40, 60))
    assert lib.wsl_disk()['free_inside'] == 60
    assert asked and asked[0].startswith('\\\\wsl') and asked[0].endswith('Test\\')  # GetDiskFreeSpaceEx wants it


def move_info(op='move', cross=True, side='wsl', dest_dir=WSL_MODELS):
    return {'op': op, 'cross': cross, 'dest': SimpleNamespace(side=side), 'dest_dir': dest_dir}


def test_only_a_copy_onto_wsls_own_disk_counts():
    assert Library._onto_wsl_disk(move_info())
    assert not Library._onto_wsl_disk(move_info(dest_dir='/mnt/d/models'))
    assert not Library._onto_wsl_disk(move_info(side='win', dest_dir=r'D:\m'))
    assert not Library._onto_wsl_disk(move_info(cross=False))


def planned_move(libs, tmp_path, monkeypatch, make_st, dest_dir=WSL_MODELS):
    """A library whose move plan is a cross copy of 3 bytes + 2 bytes into dest_dir (the agent is not run)."""
    a = tmp_path / 'models'
    make_st(a / 'loras' / 'face.safetensors', {'y': ('F32', [8])})
    lib = libs([Root('win-a', 'A', 'win' if IS_WIN else 'wsl', str(a), 'custom')])
    lib.rescan()
    key = None
    for _ in range(500):
        rows = lib.files()
        if rows and not lib.scan_status()['running']:
            key = rows[0]['key']
            break
        import time
        time.sleep(0.02)
    assert key

    def plan_move(info, base, root_id, folder):
        info.update(dest=SimpleNamespace(side='wsl'), dest_dir=dest_dir, kind='copy', cross=True, target=dest_dir + '/f',
                    files=[{'path': 'a', 'size': 3, 'model': True}, {'path': 'b', 'size': 2, 'model': False}])

    monkeypatch.setattr(lib, '_plan_move', plan_move)
    monkeypatch.setattr(lib, '_refusal', lambda row, look=None: '')
    return lib, key


def short_lines(warnings):
    return [w for w in warnings if 'WSL disk' in w]


def test_the_move_warns_above_the_limit_and_keeps_its_fingerprint(libs, tmp_path, monkeypatch, make_st):
    lib, key = planned_move(libs, tmp_path, monkeypatch, make_st)
    prints = []
    for free, n in ((fsops.FREE_MARGIN + 6, 0), (fsops.FREE_MARGIN + 5, 0), (fsops.FREE_MARGIN + 4, 1), (None, 0)):
        reads = host_figures(monkeypatch, free)
        got = lib.plan_action('move', key=key, root_id='x')
        assert got['ok'], got
        assert len(short_lines(got['warnings'])) == n, (free, got['warnings'])
        assert len(reads) == 1
        prints.append(got['fingerprint'])
    assert len(set(prints)) == 1
    reads = host_figures(monkeypatch, 0)
    assert lib._plan('move', key=key, root_id='x', warnings=False)['warnings'] == [] and reads == []


def test_no_move_warning_for_a_mnt_destination(libs, tmp_path, monkeypatch, make_st):
    lib, key = planned_move(libs, tmp_path, monkeypatch, make_st, dest_dir='/mnt/d/models')
    reads = host_figures(monkeypatch, 0)
    got = lib.plan_action('move', key=key, root_id='x')
    assert got['ok'] and short_lines(got['warnings']) == [] and reads == []


@pytest.mark.skipif(not IS_WIN, reason='the inbox is a Windows folder')
def test_the_inbox_plan_has_one_line_for_the_sum(tmp_path, monkeypatch, make_st):
    import test_0100_inbox as t

    dl = tmp_path / 'Downloads'
    dl.mkdir()
    t._MAKE['st'] = make_st
    t.lora(dl / 'a.safetensors')
    t.lora(dl / 'b.safetensors', 2)
    lib = Library(Settings(roots=[Root('wsl-comfy', 'ComfyUI (WSL)', 'wsl', WSL_MODELS, 'comfyui')], hash_auto=False,
                           inbox_path=str(dl)), data_dir=tmp_path / 'data')
    try:
        assert lib._ready.wait(10)
        lib._inbox_poller.created = 0.0
        lib._active = 'Test'
        t.FakeWsl(lib, tmp_path / 'wslfs')
        t.ready_now(lib)
        items = t._items(lib.inbox_list(), root_id='wsl-comfy')
        total = sum(os.path.getsize(dl / n) for n in ('a.safetensors', 'b.safetensors'))
        host_figures(monkeypatch, fsops.FREE_MARGIN + total)
        fine = lib.inbox_plan_moves(items)
        assert fine['included'] == 2 and short_lines(fine['warnings']) == []
        reads = host_figures(monkeypatch, fsops.FREE_MARGIN + total - 1)
        got = lib.inbox_plan_moves(items)
        assert got['included'] == 2 and len(short_lines(got['warnings'])) == 1 and len(reads) == 1
        assert all(short_lines(i['warnings']) == [] for i in got['items'])
        assert got['fingerprint'] == fine['fingerprint']
    finally:
        lib.close()


@pytest.mark.parametrize('spare, lines', [(0, 0), (-1, 1)])
def test_inbox_plan_sums_the_included_copies_onto_wsl_on_any_host(monkeypatch, spare, lines):
    """inbox.plan itself with the Windows-only file checks stubbed out, so that the sum also runs on Linux: two copies
    onto WSL's disk count, the one to /mnt does not, and the drive is read once."""
    sizes = {'a': 5, 'b': 7, 'c': 500}
    infos = {k: dict(move_info(dest_dir='/mnt/d/x' if k == 'c' else WSL_MODELS), target=WSL_MODELS + '/' + k,
                     files=[{'path': k, 'size': n, 'model': True}], warnings=[]) for k, n in sizes.items()}
    rows = {k: {'name': k, 'path': k, 'header_ok': True, 'sha256': k} for k in sizes}
    reads = host_figures(monkeypatch, fsops.FREE_MARGIN + 12 + spare)
    lib = SimpleNamespace(_refuse_if_inert=lambda: None, _inbox_root_obj=SimpleNamespace(path='Downloads'),
                          _index=SimpleNamespace(get=rows.get), _hash_ok=lambda row: True,
                          _plan=lambda op, key, **kw: infos[key], _onto_wsl_disk=Library._onto_wsl_disk,
                          _wsl_host=lambda: wslhost.distro_disk('Test'))
    monkeypatch.setattr(inbox, '_records', lambda _lib: ([], {}))
    monkeypatch.setattr(inbox, '_ready_row', lambda _lib, key, look=None: (rows[key], ''))
    monkeypatch.setattr(inbox, '_dest_problem', lambda _lib, rid: '')
    monkeypatch.setattr(inbox, '_dest_space', lambda _lib, d, target, cache: ('fs', 10**15))
    answer, _entries = inbox.plan(lib, [{'key': k, 'root_id': 'r', 'folder': ''} for k in sizes])
    assert answer['included'] == 3 and len(short_lines(answer['warnings'])) == lines
    assert len(reads) == 1


# ---------------------------------------------------------------- the pages


DISK = {'distro': 'Test', 'vhdx': r'C:\w\ext4.vhdx', 'vhdx_bytes': 300 * GIB, 'used': 100 * GIB,
        'free_inside': 900 * GIB, 'host_label': 'C:', 'host_free': 20 * GIB, 'host_total': 500 * GIB,
        'held_back': 200 * GIB}


@pytest.mark.parametrize('data, shown, low', [
    (dict(SPACE, wsl_disk=DISK), True, True),
    (dict(SPACE, wsl_disk=dict(DISK, host_free=50 * GIB)), True, False),
    (SPACE, False, False),
    ({'total': {'files': 0, 'bytes': 0}, 'wsl_disk': DISK}, True, True),
])
def test_the_wsl_disk_card(data, shown, low):
    async def _run() -> None:
        lib = Lib60()
        lib.space_data = data
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].space_tab
            await tab.refresh_async()
            text = labels(tab._box)
            assert ('WSL disk' in text.split('\n')) is shown
            assert ('Low space on C:' in text) is low
            if shown:
                for want in ('300.0 GB', '100.0 GB', 'about 200.0 GB', 'WSL reports 900.0 GB free',
                             'does not make the disk file smaller'):
                    assert want in text, want

    asyncio.run(_run())


def test_the_meter_shows_the_windows_drive_and_redraws_when_only_it_changes():
    async def _run() -> None:
        lib = new_lib()
        entry_ = {'label': 'WSL', 'free': 900 * GIB, 'total': 1000 * GIB, 'host_label': 'C:',
                  'host_free': 200 * GIB, 'host_total': 500 * GIB}
        lib.disk_space = lambda: [dict(entry_)]
        async with user_simulation() as user:
            h = await open_page(user, lib)
            fr = h['page'].frame

            def seen() -> tuple[list[str], int, str]:
                els = list(fr._meters.descendants())
                return ([e.text for e in els if isinstance(e, ui.label)], sum('rz-low' in e._classes for e in els),
                        ' '.join(str(e.props.get('aria-label', '')) for e in els))

            await fr.refresh_meters()
            texts, low, aria = seen()
            assert 'C: 200.0 GB free' in texts and low == 0 and 'C: 200.0 GB free' in aria
            entry_['host_free'] = 10 * GIB
            await fr.refresh_meters()
            texts, low, aria = seen()
            assert 'C: 10.0 GB free, low' in texts and low == 1 and 'C: 10.0 GB free, low' in aria

    asyncio.run(_run())
