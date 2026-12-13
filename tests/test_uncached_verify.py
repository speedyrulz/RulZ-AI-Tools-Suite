"""B23: the re-read that verifies a copy to another drive must come from the disk, not the OS file cache.

Windows: the partial is re-read through FILE_FLAG_NO_BUFFERING (fsops._UncachedReader), falling back to a normal read
only when the drive refuses the flag. Elsewhere: a normal read after posix_fadvise(DONTNEED) (fsops._drop_cache)."""
import ctypes
import hashlib
import os
import sys

import pytest

from rulz_model_library import fsops

win = pytest.mark.skipif(not sys.platform.startswith('win'), reason='FILE_FLAG_NO_BUFFERING is Windows only')


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_all(f) -> bytes:
    buf = bytearray(fsops.CHUNK)
    out = bytearray()
    while True:
        n = f.readinto(buf)
        if not n:
            return bytes(out)
        out += buf[:n]


@win
@pytest.mark.parametrize('size', [0, 5, 4096, 4097, fsops.CHUNK, fsops.CHUNK + 123])
def test_the_uncached_reader_returns_every_byte(tmp_path, size):
    """Sizes that are not a sector multiple end in a short read; the bytes must still be exactly the file's."""
    p = tmp_path / 'data.bin'
    data = os.urandom(size)
    p.write_bytes(data)
    with fsops._UncachedReader(str(p)) as f:
        assert f.uncached  # a local NTFS temp folder takes the flag
        assert read_all(f) == data


@win
def test_the_verify_pass_of_a_copy_reads_past_the_cache(tmp_path, monkeypatch):
    """Fails on the old code, whose verify pass was a plain cached open() on Windows."""
    src_dir, dst = tmp_path / 'a', tmp_path / 'b'
    src_dir.mkdir()
    dst.mkdir()
    src = src_dir / 'm.safetensors'
    data = os.urandom(fsops.CHUNK + 777)
    src.write_bytes(data)
    seen = []
    real = fsops._readinto

    def spy(f, buf, phase):
        if phase == 'verify':
            seen.append(getattr(f, 'uncached', None))
        return real(f, buf, phase)

    monkeypatch.setattr(fsops, '_readinto', spy)
    st = os.stat(src)
    r = fsops.copy_verify(str(src), str(dst), 'm.safetensors', str(dst / 'm.safetensors.rulz-partial-0123456789ab'),
                          sha(data), st.st_size, st.st_mtime)
    assert seen and all(u is True for u in seen)
    assert (dst / 'm.safetensors').read_bytes() == data and r['sha256'] == sha(data)


class _RefusingK32:
    """kernel32 stand-in whose ReadFile fails with ERROR_INVALID_PARAMETER (a drive that rejects the flag's rules)."""

    def __init__(self, real):
        self.real = real

    def ReadFile(self, *a):
        ctypes.set_last_error(87)
        return 0

    def CloseHandle(self, h):
        return self.real.CloseHandle(h)


@win
def test_a_drive_that_refuses_the_flag_falls_back_to_a_normal_read(tmp_path):
    p = tmp_path / 'data.bin'
    data = os.urandom(10000)
    p.write_bytes(data)
    with fsops._UncachedReader(str(p)) as f:
        f._k32 = _RefusingK32(f._k32)
        assert read_all(f) == data
        assert f.uncached is False


@win
def test_a_read_error_after_the_first_bytes_is_raised_not_hidden(tmp_path):
    p = tmp_path / 'data.bin'
    p.write_bytes(os.urandom(fsops.CHUNK + 10))
    with fsops._UncachedReader(str(p)) as f:
        buf = bytearray(fsops.CHUNK)
        assert f.readinto(buf) == fsops.CHUNK
        f._k32 = _RefusingK32(f._k32)
        with pytest.raises(OSError):
            f.readinto(buf)


@win
def test_a_failed_buffer_setup_closes_the_handle(tmp_path, monkeypatch):
    """A leaked handle would keep the partial locked, so copy_verify could not remove it (Codex review)."""
    import mmap
    p = tmp_path / 'data.bin'
    p.write_bytes(b'x' * 100)

    def boom(*a, **k):
        raise MemoryError('no room for the buffer')

    monkeypatch.setattr(mmap, 'mmap', boom)
    with pytest.raises(MemoryError):
        fsops._UncachedReader(str(p))
    os.remove(p)  # fails with a sharing violation while a handle is still open
    assert not p.exists()


@pytest.mark.skipif(sys.platform.startswith('win'), reason='POSIX path')
def test_elsewhere_the_verify_read_drops_the_cache_first(tmp_path, monkeypatch):
    p = tmp_path / 'data.bin'
    p.write_bytes(b'abc')
    dropped = []
    monkeypatch.setattr(fsops, '_drop_cache', lambda fd: dropped.append(fd))
    with fsops._open_verify(str(p)) as f:
        assert dropped == [f.fileno()]
        assert f.read() == b'abc'
