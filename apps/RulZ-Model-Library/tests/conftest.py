import json
import struct
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

# A hard guard (0.9.0 round 3), set here at import and never through monkeypatch, so a test that undoes its
# fixtures still cannot reach this PC's real holding folders or data folder: fsops refuses any holding folder and
# config.data_dir any data folder outside the temp folder the tests' tmp_paths are made in.
import os  # noqa: E402
import tempfile  # noqa: E402

os.environ['RULZ_ML_TEST_ROOT'] = os.path.realpath(tempfile.gettempdir())


@pytest.fixture(autouse=True, scope='session')
def _ml_test_guard():
    """The guard is on for the whole session and trips on this PC's real holding folder."""
    from rulz_model_library import fsops
    assert os.environ.get('RULZ_ML_TEST_ROOT')
    real = ('C:\\' if sys.platform.startswith('win') else '/') + fsops.HOLDING_NAME
    assert fsops.outside_test_root(real)
    yield


@pytest.fixture(autouse=True)
def _ml_home(tmp_path, tmp_path_factory, monkeypatch):
    """Every test gets its own data folder and no real trainer, LLM Suite or Hugging Face settings."""
    monkeypatch.setenv('RULZ_ML_HOME', str(tmp_path / 'ml-home'))
    monkeypatch.setenv('RULZ_TRAINER_HOME', str(tmp_path / 'trainer-home'))
    monkeypatch.setenv('APPDATA', str(tmp_path / 'appdata'))
    # Never this PC's real home folder (the Hugging Face cache below it, ~/.config, ~/.rulz-model-trash).
    # (a folder of its own, not inside tmp_path: some tests list tmp_path)
    home = tmp_path_factory.mktemp('user-home')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    for var in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_HOME'):
        monkeypatch.delenv(var, raising=False)
    # The Library lists WSL distros in a background thread at start: never ask this PC's wsl.exe in tests.
    from rulz_model_library.service import Library
    monkeypatch.setattr(Library, '_list_distros', staticmethod(lambda: []))
    # Same for the distro the Library resolves once at start: no WSL unless a test says so.
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: ''))
    # File actions: never this PC's real holding folders (C:\.rulz-model-trash, ~/.rulz-model-trash), and no
    # auto-empty at start unless a test turns it on.
    hold_win = tmp_path / 'holding-win'
    hold_wsl = tmp_path / 'holding-wsl'
    monkeypatch.setenv('RULZ_ML_HOLDING_WIN', str(hold_win))
    monkeypatch.setenv('RULZ_ML_HOLDING_WSL', str(hold_wsl).replace('\\', '/'))
    monkeypatch.setattr(Library, 'AUTO_EMPTY', False)


def _make_safetensors(path, tensors=None, metadata=None, payload=None, cut=0, header_len=None):
    """A fake safetensors file. tensors: {name: (dtype, shape)}; payload: data bytes (default: zeros that fit);
    cut: bytes to chop off the end; header_len: write this length instead of the real one."""
    tensors = tensors if tensors is not None else {'w': ('F32', [2, 2])}
    header = {}
    offset = 0
    sizes = {'F32': 4, 'F16': 2, 'BF16': 2}
    for name, (dtype, shape) in tensors.items():
        n = sizes.get(dtype, 4)
        for d in shape:
            n *= d
        header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [offset, offset + n]}
        offset += n
    if metadata:
        header['__metadata__'] = metadata
    raw = json.dumps(header).encode()
    data = payload if payload is not None else bytes(offset)
    blob = struct.pack('<Q', len(raw) if header_len is None else header_len) + raw + data
    if cut:
        blob = blob[:-cut]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def _gstr(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def _make_gguf(path, kv=None, tensor_count=3, version=3, big_array=False):
    """A fake GGUF header. kv: {key: str or int}."""
    kv = kv if kv is not None else {'general.name': 'Tiny Llama', 'general.architecture': 'llama'}
    out = b'GGUF' + struct.pack('<I', version) + struct.pack('<QQ', tensor_count, len(kv) + (2 if big_array else 0))
    for k, v in kv.items():
        out += _gstr(k)
        if isinstance(v, str):
            out += struct.pack('<I', 8) + _gstr(v)
        else:
            out += struct.pack('<I', 4) + struct.pack('<I', v)
    if big_array:
        out += _gstr('tokenizer.scores') + struct.pack('<I', 9) + struct.pack('<I', 6) + struct.pack('<Q', 1000)
        out += struct.pack('<f', 0.5) * 1000
        out += _gstr('tokenizer.tokens') + struct.pack('<I', 9) + struct.pack('<I', 8) + struct.pack('<Q', 200)
        for i in range(200):
            out += _gstr('tok%d' % i)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out + b'\x00' * 64)
    return path


@pytest.fixture
def make_st():
    return _make_safetensors


@pytest.fixture
def make_gguf():
    return _make_gguf
