"""L1: Library._join joins like the host file system, not like Windows when the app runs on Linux."""
import ntpath
import posixpath

from rulz_model_library import fsops
from rulz_model_library.service import Library


def test_join_wsl_side_always_uses_slashes():
    assert Library._join('wsl', '/home/u/models', 'a', 'f.bin') == '/home/u/models/a/f.bin'


def test_join_win_side_follows_the_host():
    if fsops.IS_WINDOWS:
        assert Library._join('win', 'C:\\models', 'x', 'f.bin') == ntpath.join('C:\\models', 'x', 'f.bin')
        assert Library._join('win', 'C:\\models', 'x', 'f.bin') == 'C:\\models\\x\\f.bin'
    else:
        # on Linux, side "win" is this machine's own file system: no backslash may appear
        assert Library._join('win', '/data/more', 'x', 'f.bin') == posixpath.join('/data/more', 'x', 'f.bin')
        assert Library._join('win', '/data/more', 'x', 'f.bin') == '/data/more/x/f.bin'


def test_join_win_side_on_a_linux_host_with_the_flag_off(monkeypatch):
    monkeypatch.setattr(fsops, 'IS_WINDOWS', False)
    assert Library._join('win', '/data/more', 'x', 'f.bin') == '/data/more/x/f.bin'
    monkeypatch.setattr(fsops, 'IS_WINDOWS', True)
    assert Library._join('win', 'C:\\a', 'b') == 'C:\\a\\b'
