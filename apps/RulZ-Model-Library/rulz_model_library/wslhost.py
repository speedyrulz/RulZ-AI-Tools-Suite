"""The Windows side of a WSL distro's virtual disk: the ext4.vhdx file, its size on disk and the free space of the
Windows drive that holds it. Reads the registry and file sizes only: runs no wsl command and changes nothing. Used by
the Windows app; wsl_agent.py never imports it."""
from __future__ import annotations

import os
import re
import shutil

from . import fsops, wsl

LXSS = r'Software\Microsoft\Windows\CurrentVersion\Lxss'
DEFAULT_VHD = 'ext4.vhdx'


def _read_lxss() -> list[dict]:
    """The values ({name: data}) of each distro's subkey below HKCU\\...\\Lxss. A subkey that cannot be read is left
    out. Raises OSError when the key itself cannot be read."""
    import winreg

    out = []
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, LXSS) as top:
        for i in range(winreg.QueryInfoKey(top)[0]):
            try:
                with winreg.OpenKey(top, winreg.EnumKey(top, i)) as key:
                    values = {}
                    for n in range(winreg.QueryInfoKey(key)[1]):
                        name, data, _kind = winreg.EnumValue(key, n)
                        values[name] = data
                    out.append(values)
            except OSError:
                continue
    return out


_REAL_READER = _read_lxss


def _size_on_disk(path: str) -> int:
    """The bytes the file takes on its drive, which for a sparse or compressed file is less than its length. Windows
    only; raises OSError when it cannot be read."""
    import ctypes
    from ctypes import wintypes

    get = ctypes.WinDLL('kernel32', use_last_error=True).GetCompressedFileSizeW
    get.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    get.restype = wintypes.DWORD
    high = wintypes.DWORD(0)
    ctypes.set_last_error(0)
    low = get(path, ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():  # 0xFFFFFFFF is also a valid low half
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) + low


def _vhdx_of(values: dict) -> str:
    """The disk file a distro's registry values name, or '' (WSL 1, or a value that is missing or odd)."""
    base = values.get('BasePath')
    name = values.get('VhdFileName', DEFAULT_VHD)
    version = values.get('Version', 2)
    if not isinstance(base, str) or not isinstance(name, str) or type(version) is not int or version != 2:
        return ''
    if name in ('', '.', '..') or any(c in name for c in '\\/:\0'):
        return ''
    if base.startswith('\\\\?\\'):
        base = base[4:]
    base = re.sub(r'%([^%]+)%', lambda m: os.environ.get(m.group(1), m.group(0)), base)
    return os.path.join(base, name) if os.path.isabs(base) else ''


def distro_disk(distro: str) -> dict | None:
    """{'vhdx': its path, 'vhdx_bytes': its size on disk, 'host_label': the Windows drive ('C:'), 'host_free',
    'host_total'} for the WSL 2 distro of that name (compared without case). None off Windows, for an unknown or WSL 1
    distro, and whenever anything cannot be read: it never raises. Under the test suite the real registry is not
    read."""
    if not distro or (_read_lxss is _REAL_READER
                      and (not wsl.IS_WINDOWS or os.environ.get(wsl.TEST_ROOT_ENV))):
        return None
    try:
        want = distro.casefold()
        for values in _read_lxss():
            try:
                name = values.get('DistributionName')
                if not isinstance(name, str) or name.casefold() != want:
                    continue
                vhdx = _vhdx_of(values)
                if not vhdx:
                    return None
                size = _size_on_disk(vhdx)
                folder = os.path.dirname(vhdx)
                usage = shutil.disk_usage(folder)
                if size < 0 or usage.total <= 0 or usage.free < 0:
                    return None
                drive = os.path.splitdrive(folder)[0]
                return {'vhdx': vhdx, 'vhdx_bytes': int(size), 'host_label': drive.upper() if drive else folder,
                        'host_free': int(usage.free), 'host_total': int(usage.total)}
            except AttributeError:  # not a mapping: the other entries still count
                continue
    except Exception:  # a report only: an odd machine shows nothing rather than an error
        return None
    return None


def _amount(n: int) -> str:
    return '%.1f GB' % (n / 2**30) if n >= 2**30 else '%.0f MB' % (n / 2**20)


def shortfall(nbytes: int, host: dict | None, where: str = 'this folder is') -> str:
    """The warning for a plan that writes nbytes to WSL's own disk, or '' when the Windows drive has room for them
    plus fsops.FREE_MARGIN (or host is None). A warning only: WSL can reuse space already inside its disk file, so
    the write may still work. where names the destination in the sentence."""
    if host is None or nbytes + fsops.FREE_MARGIN <= host['host_free']:
        return ''
    drive = host['host_label']
    return ('%s has %s free, less than the %s to be moved plus 1 GiB spare. If %s on the WSL disk, the move may run '
            'out of room, because WSL keeps its disk file on %s. Space freed earlier inside WSL may be reused.'
            % (drive, _amount(host['host_free']), _amount(nbytes), where, drive))
