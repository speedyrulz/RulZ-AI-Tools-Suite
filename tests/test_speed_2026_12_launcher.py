"""Speed audit 2026-12, launcher: the dependency check does not import the libraries, and start-windows.bat reads the
saved port and host with one Python call."""
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rulz_optimizer import depcheck

APP = Path(__file__).resolve().parents[1]
WIN = sys.platform == 'win32'


# ---------------------------------------------------------------------------------------------------------------------
# depcheck: files and needed packages, no import
# ---------------------------------------------------------------------------------------------------------------------

def _dist(root, name, version='1.0', requires=()):
    info = root / f'{name.replace("-", "_")}-{version}.dist-info'
    info.mkdir()
    lines = ['Metadata-Version: 2.1', f'Name: {name}', f'Version: {version}'] + [f'Requires-Dist: {r}' for r in requires]
    (info / 'METADATA').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _module(root, name):
    (root / f'{name}.py').write_text('', encoding='utf-8')


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A folder at the front of sys.path with a fake library 'fakelib' that needs 'Helper_Lib' and 'other.dep'."""
    monkeypatch.syspath_prepend(str(tmp_path))
    _module(tmp_path, 'fakelib')
    _dist(tmp_path, 'fakelib', requires=['Helper_Lib>=1', 'other.dep', 'extra-only; extra == "x"', 'winonly; sys_platform == "nothing"'])
    _dist(tmp_path, 'helper-lib', requires=['other-dep'])
    _dist(tmp_path, 'other-dep')
    importlib.invalidate_caches()
    return tmp_path


def _complete():
    return depcheck._libraries_complete(('fakelib',), ('fakelib',))


def test_a_normal_install_passes(site):
    # extra-only and winonly have a marker and are not installed here: they are not asked for
    assert _complete() is True


def test_a_missing_package_the_library_needs_is_noticed(site):
    shutil.rmtree(site / 'other_dep-1.0.dist-info')
    assert _complete() is False


def test_a_missing_module_is_noticed(site):
    (site / 'fakelib.py').unlink()
    importlib.invalidate_caches()
    assert _complete() is False


def test_an_empty_leftover_folder_counts_as_missing(site):
    (site / 'fakelib.py').unlink()
    (site / 'fakelib').mkdir()
    importlib.invalidate_caches()
    assert _complete() is False


def test_names_are_compared_like_packaging_does(site):
    # Helper_Lib, helper-lib and other.dep / other-dep are one package each: a loop through them ends
    info = next(site.glob('other_dep-1.0.dist-info'))
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: other-dep\nVersion: 1.0\nRequires-Dist: Helper.Lib\n', encoding='utf-8')
    assert _complete() is True


def test_a_package_without_metadata_means_not_complete(site):
    _dist(site, 'broken-root', requires=['not-installed-anywhere'])
    _module(site, 'brokenroot')
    assert depcheck._libraries_complete(('brokenroot',), ('broken-root',)) is False


def test_nothing_raises_when_find_spec_fails(monkeypatch):
    def boom(name):
        raise ValueError(name)
    monkeypatch.setattr(depcheck.importlib.util, 'find_spec', boom)
    assert depcheck._libraries_complete() is False


def test_a_requirement_that_cannot_be_read_means_not_complete(site):
    _dist(site, 'oddball', requires=['!!!'])
    _module(site, 'oddball')
    assert depcheck._libraries_complete(('oddball',), ('oddball',)) is False


def test_problem_names_the_missing_libraries():
    msg = depcheck.problem([], {}.get, lambda: False)
    assert msg and 'missing' in msg and 'cannot be imported' not in msg


def test_depcheck_does_not_import_nicegui(tmp_path):
    stub = tmp_path / 'stubs'
    (stub / 'nicegui').mkdir(parents=True)
    marker = tmp_path / 'imported.txt'
    (stub / 'nicegui' / '__init__.py').write_text(f'open({str(marker)!r}, "w").close()\n', encoding='utf-8')
    code = ('import sys; sys.path.insert(0, sys.argv[1]); from rulz_optimizer import depcheck; '
            'depcheck._libraries_complete(("nicegui",), ()); print("nicegui" in sys.modules)')
    done = subprocess.run([sys.executable, '-c', code, str(stub)], cwd=str(APP), capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=120, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == 'False' and not marker.exists()


def test_the_real_check_runs_without_importing_the_libraries():
    code = ('import sys; from rulz_optimizer import depcheck; rc = depcheck.main(); '
            'print(rc, [m for m in ("nicegui", "PIL", "yaml") if m in sys.modules])')
    done = subprocess.run([sys.executable, '-c', code], cwd=str(APP), capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=120, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == '0 []', done.stdout  # and this normal installation passes it


# ---------------------------------------------------------------------------------------------------------------------
# start-windows.bat: one Python call for the saved port and host
# ---------------------------------------------------------------------------------------------------------------------

COUNT = '''import os, sys
if sys.orig_argv[1:2] == ["-c"] and "settings.get" in sys.orig_argv[2]:
    with open(os.path.join(os.path.dirname(__file__), "settings-calls.txt"), "a", encoding="utf-8") as fh:
        fh.write("x\\n")
'''


@pytest.fixture
def copy(tmp_path):
    import test_audit_2026_12_r2_windows as w
    if not WIN:
        pytest.skip('start-windows.bat needs cmd.exe')
    c = w.Copy(tmp_path)
    c.add_venv()
    (c.site / 'sitecustomize.py').write_text(COUNT, encoding='utf-8')
    return c


def _settings_calls(c):
    path = c.site / 'settings-calls.txt'
    return len(path.read_text(encoding='utf-8').splitlines()) if path.exists() else 0


def _save(c, text):
    c.config.mkdir(exist_ok=True)
    (c.config / 'settings.json').write_text(text, encoding='utf-8')


def _tray(c, args):
    text = c.run(args)
    argv = c.tray_args(60)
    assert argv is not None, text
    ours, app_args = argv[:argv.index('--')], argv[argv.index('--') + 1:]
    return ours, app_args


@pytest.mark.skipif(not WIN, reason='start-windows.bat needs cmd.exe')
@pytest.mark.parametrize('args, saved, calls, port, app_port', [
    ('', {'port': 9301}, 1, '9301', ['--port', '9301']),
    ('', {}, 1, '8775', ['--port', '8775']),
    ('--port 9302', {'port': 9301}, 1, '9302', ['--port', '9302']),  # host still read: one call
    ('"--port=9303" --host 127.0.0.1', {'port': 9301, 'host': '192.0.2.7'}, 0, '9303', ['--port=9303']),
    ('"--host=localhost"', {'port': 9301}, 1, '9301', ['--port', '9301']),  # the saved port still counts
])
def test_the_saved_settings_are_read_with_one_python_call(copy, args, saved, calls, port, app_port):
    _save(copy, json.dumps(saved))
    ours, app_args = _tray(copy, args)
    assert _settings_calls(copy) == calls
    assert ours[ours.index('--port') + 1] == port
    assert all(a in app_args for a in app_port)


@pytest.mark.skipif(not WIN, reason='start-windows.bat needs cmd.exe')
def test_a_damaged_settings_file_gives_the_defaults(copy):
    _save(copy, '{"port": 99')
    ours, app_args = _tray(copy, '')
    assert _settings_calls(copy) == 1
    assert ours[ours.index('--port') + 1] == '8775'


@pytest.mark.skipif(not WIN, reason='start-windows.bat needs cmd.exe')
@pytest.mark.parametrize('host', ['::1', '0.0.0.0'])
def test_the_saved_host_still_decides_the_tray(copy, host):
    _save(copy, json.dumps({'host': host, 'port': 9304}))
    text = copy.run('--version')
    assert _settings_calls(copy) == 1
    if host == '0.0.0.0':
        assert copy.tray_args(60) is not None, text
    else:
        assert 'Listening on ::1' in text and copy.tray_args(0) is None


@pytest.mark.skipif(not WIN, reason='start-windows.bat needs cmd.exe')
def test_a_failing_python_call_leaves_the_defaults(copy):
    (copy.app / 'rulz_optimizer' / 'settings.py').write_text('raise RuntimeError("no")\n', encoding='utf-8')
    ours, app_args = _tray(copy, '')
    assert ours[ours.index('--port') + 1] == '8775'


@pytest.mark.skipif(not WIN, reason='start-windows.bat needs cmd.exe')
def test_a_line_python_prints_first_is_not_taken_for_the_host(copy):
    (copy.site / 'sitecustomize.py').write_text(COUNT + 'print("Warning: some package is old")\n', encoding='utf-8')
    _save(copy, json.dumps({'port': 9305}))
    ours, app_args = _tray(copy, '')
    assert ours[ours.index('--port') + 1] == '9305'


@pytest.mark.parametrize('need, complete', [
    ('helper-lib==1.0', True), ('helper-lib[fast]>=0.5,<2', True), ('helper-lib (>=1.0)', True), ('helper-lib==2.0', False),
    ('Helper_Lib>=1.1', False), ('helper-lib[fast]<1', False),
    ('helper-lib~=3.0', True), ('helper-lib==9.*', True), ('helper-lib>=9.0rc1', True)])  # not judged here
def test_a_needed_package_must_be_within_its_bounds(site, need, complete):
    _module(site, 'rootlib')
    _dist(site, 'rootlib', requires=[need])
    importlib.invalidate_caches()
    assert depcheck._libraries_complete(('rootlib',), ('rootlib',)) is complete


@pytest.mark.parametrize('version, bound, complete', [
    ('1.0.post1', '!=1.0', True), ('1.0rc1', '>=1.0', True), ('1.0.post1', '>=0.5', True),  # valid, or not judged here
    ('1.0.post1', '>=2.0', False), ('1.0rc1', '>=2.0', False), ('2.1.post1', '<2.0', False)])
def test_a_post_or_pre_release_of_a_needed_package(site, version, bound, complete):
    _dist(site, 'postlib', version=version)
    _module(site, 'rootlib')
    _dist(site, 'rootlib', requires=['postlib' + bound])
    importlib.invalidate_caches()
    assert depcheck._libraries_complete(('rootlib',), ('rootlib',)) is complete
