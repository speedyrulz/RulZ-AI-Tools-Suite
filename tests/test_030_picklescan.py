"""Pickle scan tests. The pickles here are only ever BUILT (bytes), never loaded."""
import os
import pickle
import subprocess
import zipfile
from collections import OrderedDict

import pytest

from rulz_model_library import picklescan
from rulz_model_library.picklescan import scan, verdict


def su(s: str) -> bytes:
    """SHORT_BINUNICODE + MEMOIZE for a string."""
    raw = s.encode()
    return b'\x8c' + bytes([len(raw)]) + raw + b'\x94'


def tensor_state() -> bytes:
    """A benign state-dict-like pickle written by hand: OrderedDict with one rebuilt tensor (protocol 2 GLOBALs)."""
    return (b'\x80\x02ccollections\nOrderedDict\n)Rq\x00X\x01\x00\x00\x00wq\x01'
            b'ctorch._utils\n_rebuild_tensor_v2\nq\x02)Rq\x03ctorch\nFloatStorage\nq\x04\x85Rq\x05s.')


def tensor_state_v4() -> bytes:
    """Same idea with protocol 4: STACK_GLOBAL with the names pushed as strings, one of them read back from memo."""
    return (b'\x80\x04' + su('torch._utils') + su('_rebuild_tensor_v2') + b'\x93)R'
            + su('torch') + su('FloatStorage') + b'\x93)R.')


class Evil:
    def __init__(self, target, args):
        self.target, self.args = target, args

    def __reduce__(self):
        return self.target, self.args


def test_benign_protocol2(tmp_path):
    p = tmp_path / 'ok.pt'
    p.write_bytes(tensor_state())
    r = scan(p)
    assert r['format'] == 'pickle' and r['error'] == ''
    assert r['expected'] == ['collections.OrderedDict', 'torch.FloatStorage', 'torch._utils._rebuild_tensor_v2']
    assert r['dangerous'] == [] and r['unknown'] == [] and r['unresolved'] == 0
    assert r['reduce'] >= 2 and r['checked_bytes'] == len(tensor_state())
    assert verdict(r) == 'ok'


def test_benign_stack_global_resolved(tmp_path):
    p = tmp_path / 'ok4.pth'
    p.write_bytes(tensor_state_v4())
    r = scan(p)
    assert r['error'] == '' and r['unresolved'] == 0
    assert r['expected'] == ['torch.FloatStorage', 'torch._utils._rebuild_tensor_v2']
    assert verdict(r) == 'ok'


def test_stack_global_with_memo_get(tmp_path):
    # module string pushed, memoized, then fetched again with BINGET before the name
    data = b'\x80\x04' + su('subprocess') + b'0' + b'h\x00' + su('Popen') + b'\x93.'
    p = tmp_path / 'm.bin'
    p.write_bytes(data)
    r = scan(p)
    assert r['dangerous'] == ['subprocess.Popen'] and r['unresolved'] == 0


def test_malicious_os_system_via_dumps(tmp_path):
    data = pickle.dumps(OrderedDict(a=Evil(os.system, ('echo hi',))), protocol=2)
    p = tmp_path / 'evil.ckpt'
    p.write_bytes(data)
    r = scan(p)
    assert r['dangerous'] and r['dangerous'][0].split('.')[0] in ('posix', 'nt')
    assert r['dangerous'][0].endswith('.system')
    assert 'collections.OrderedDict' in r['expected']
    assert verdict(r) == 'danger'


def test_malicious_stack_global_subprocess(tmp_path):
    data = pickle.dumps(Evil(subprocess.Popen, (['calc'],)), protocol=4)
    assert b'\x93' in data  # STACK_GLOBAL is really in there
    p = tmp_path / 'evil4.pt'
    p.write_bytes(data)
    r = scan(p)
    assert r['dangerous'] == ['subprocess.Popen']
    assert verdict(r) == 'danger'


def test_unresolved_stack_global_warns(tmp_path):
    # the names come from computed values (a tuple op between), not plain strings
    data = b'\x80\x04' + su('os') + b')' + b'\x93.'
    p = tmp_path / 'u.pt'
    p.write_bytes(data)
    r = scan(p)
    assert r['unresolved'] == 1 and r['dangerous'] == []
    assert verdict(r) == 'warn'


@pytest.mark.parametrize('ref,kind', [
    ('builtins.eval', 'dangerous'), ('builtins.getattr', 'dangerous'), ('__builtin__.open', 'dangerous'),
    ('builtins.__import__', 'dangerous'), ('os.system', 'dangerous'), ('posix.system', 'dangerous'),
    ('nt.system', 'dangerous'), ('runpy._run_code', 'dangerous'), ('importlib.import_module', 'dangerous'),
    ('socket.socket', 'dangerous'), ('shutil.rmtree', 'dangerous'), ('torch.load', 'dangerous'),
    ('types.FunctionType', 'dangerous'), ('pickle.loads', 'dangerous'), ('sys.exit', 'dangerous'),
    ('builtins.set', 'expected'), ('torch.HalfStorage', 'expected'), ('torch.float16', 'expected'),
    ('torch.bfloat16', 'expected'), ('numpy.dtype', 'expected'), ('_codecs.encode', 'expected'),
    ('collections.OrderedDict', 'expected'), ('torch.Size', 'expected'),
    ('torch.storage._load_from_bytes', 'unknown'), ('pytorch_lightning.callbacks.ModelCheckpoint', 'unknown'),
    ('functools.partial', 'unknown'), ('builtins.int', 'unknown'),
])
def test_classify(ref, kind):
    assert picklescan.classify(ref) == kind


def test_unknown_reference_warns(tmp_path):
    p = tmp_path / 'lightning.ckpt'
    p.write_bytes(b'\x80\x02cpytorch_lightning.callbacks\nModelCheckpoint\n)R.')
    r = scan(p)
    assert r['unknown'] == ['pytorch_lightning.callbacks.ModelCheckpoint'] and verdict(r) == 'warn'


def test_zip_layout(tmp_path):
    p = tmp_path / 'z.pt'
    with zipfile.ZipFile(p, 'w') as zf:
        zf.writestr('archive/data.pkl', tensor_state())
        zf.writestr('archive/data/0', b'\x00' * 64)
        zf.writestr('archive/version', b'3\n')
    r = scan(p)
    assert r['format'] == 'zip' and r['error'] == ''
    assert 'torch._utils._rebuild_tensor_v2' in r['expected'] and verdict(r) == 'ok'
    assert not [x for x in tmp_path.iterdir() if x.name != 'z.pt']  # nothing extracted


def test_zip_with_malicious_pickle(tmp_path):
    p = tmp_path / 'z.ckpt'
    with zipfile.ZipFile(p, 'w') as zf:
        zf.writestr('a/data.pkl', tensor_state())
        zf.writestr('b/extra.pkl', pickle.dumps(Evil(os.system, ('x',)), protocol=2))
    r = scan(p)
    assert r['format'] == 'zip' and verdict(r) == 'danger'


def test_zip_without_pickle_is_not_pickle(tmp_path):
    p = tmp_path / 'z.bin'
    with zipfile.ZipFile(p, 'w') as zf:
        zf.writestr('weights.npy', b'1234')
    r = scan(p)
    assert r['format'] == 'not-pickle' and r['expected'] == [] and verdict(r) == 'ok'


def test_broken_zip(tmp_path):
    p = tmp_path / 'bad.pt'
    p.write_bytes(b'PK\x03\x04' + b'garbage' * 10)
    r = scan(p)
    assert r['format'] == 'zip' and r['error'] and verdict(r) == 'unknown'


def test_old_format_magic_number_first(tmp_path):
    magic = b'\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19.'  # LONG1 magic number, STOP
    version = b'\x80\x02M\xe9\x03.'  # protocol version 1001
    sysinfo = b'\x80\x02}q\x00(X\x10\x00\x00\x00protocol_versionq\x01M\xe9\x03u.'
    keys = b'\x80\x02]q\x00X\x01\x00\x00\x000q\x01a.'
    data = magic + version + sysinfo + tensor_state() + keys + b'\x00\x01\x02\x03' * 100
    p = tmp_path / 'old.pth'
    p.write_bytes(data)
    r = scan(p)
    assert r['format'] == 'pickle' and r['error'] == ''
    assert 'torch._utils._rebuild_tensor_v2' in r['expected'] and verdict(r) == 'ok'


def test_old_format_dangerous_in_main_pickle(tmp_path):
    magic = b'\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19.'
    data = magic + b'\x80\x02M\xe9\x03.' + b'\x80\x02}.' + pickle.dumps(Evil(os.system, ('x',)), protocol=2)
    p = tmp_path / 'old-evil.pt'
    p.write_bytes(data)
    assert verdict(scan(p)) == 'danger'


def test_cut_off_file(tmp_path):
    p = tmp_path / 'cut.pt'
    p.write_bytes(tensor_state()[:-12])
    r = scan(p)
    assert r['format'] == 'pickle' and r['error'] and verdict(r) == 'unknown'
    # what was seen before the cut still counts
    assert r['expected']


def test_cut_off_after_dangerous_still_danger(tmp_path):
    data = pickle.dumps(Evil(os.system, ('x',)), protocol=2)
    p = tmp_path / 'cut-evil.pt'
    p.write_bytes(data[:-3])
    r = scan(p)
    assert r['error'] and verdict(r) == 'danger'


def test_random_bin_is_not_a_pickle(tmp_path):
    p = tmp_path / 'r.bin'
    p.write_bytes(bytes(range(1, 256)) * 20)
    r = scan(p)
    assert r == {**r, 'format': 'not-pickle', 'expected': [], 'dangerous': [], 'unknown': [], 'error': ''}
    assert verdict(r) == 'ok'


def test_safetensors_and_gguf_are_not_pickles(tmp_path):
    header = b'{"__metadata__":{}}'
    st = tmp_path / 's.bin'
    st.write_bytes(len(header).to_bytes(8, 'little') + header + b'\x00' * 8)
    assert scan(st)['format'] == 'not-pickle'
    # a header length that starts with 0x80 0x02 must still not read as a pickle
    hdr = b'{"a":' + b' ' * 634 + b'}'
    n = len(hdr)
    assert n.to_bytes(8, 'little')[:2] == b'\x80\x02'
    sf = tmp_path / 's2.pt'
    sf.write_bytes(n.to_bytes(8, 'little') + hdr)
    assert scan(sf)['format'] == 'not-pickle'
    g = tmp_path / 'g.bin'
    g.write_bytes(b'GGUF' + b'\x00' * 40)
    assert scan(g)['format'] == 'not-pickle'


def test_over_limit_raw(tmp_path, monkeypatch):
    p = tmp_path / 'big.pt'
    p.write_bytes(tensor_state())
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 20)
    r = scan(p)
    assert r['format'] == 'pickle' and 'too large' in r['error'] and verdict(r) == 'unknown'


def test_over_limit_zip_part(tmp_path, monkeypatch):
    p = tmp_path / 'bigzip.pt'
    with zipfile.ZipFile(p, 'w') as zf:
        zf.writestr('a/data.pkl', tensor_state())
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 20)
    r = scan(p)
    assert r['format'] == 'zip' and 'too large' in r['error'] and r['expected'] == []


def test_raw_reads_no_more_than_the_limit(tmp_path, monkeypatch):
    # a pickle followed by a lot of raw data: only MAX_BYTES + 1 are read, and the result is clean
    p = tmp_path / 'data.pt'
    p.write_bytes(b'\x80\x02cpytorch_lightning.callbacks\nModelCheckpoint\n)R.' + b'\x00' * 5000)
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 2000)
    r = scan(p)
    assert r['error'] == '' and r['checked_bytes'] < 100


def test_missing_and_unreadable_never_raise(tmp_path):
    r = scan(tmp_path / 'nope.pt')
    assert r['format'] == 'unreadable' and r['error'] and verdict(r) == 'unknown'
    r = scan(tmp_path)  # a folder
    assert r['format'] == 'unreadable' and r['error']


def test_internal_failure_never_raises(tmp_path, monkeypatch):
    p = tmp_path / 'x.pt'
    p.write_bytes(tensor_state())
    monkeypatch.setattr(picklescan, '_finish', lambda *a: 1 / 0)
    r = scan(p)
    assert r['format'] == 'unreadable' and r['error'] and verdict(r) == 'unknown'


def test_is_pickle_name():
    assert all(picklescan.is_pickle_name(n) for n in ('a.CKPT', 'a.pt', 'b.pth', 'c.bin'))
    assert not picklescan.is_pickle_name('a.safetensors')


def test_scan_never_loads_pickles(tmp_path, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError('a pickle was loaded')

    for name in ('load', 'loads', 'Unpickler'):
        monkeypatch.setattr(pickle, name, forbidden)
    p = tmp_path / 'e.pt'
    p.write_bytes(pickle.dumps(Evil(os.system, ('x',)), protocol=2))
    assert verdict(scan(p)) == 'danger'


# ---- review fixes (protocol 0/1, hidden later streams, one budget per file)

@pytest.mark.parametrize('protocol', [0, 1])
def test_protocol_0_and_1_pickles_are_scanned(tmp_path, protocol):
    data = pickle.dumps(Evil(os.system, ('echo hi',)), protocol=protocol)
    assert data[:1] != b'\x80'  # no PROTO opcode
    p = tmp_path / ('p%d.ckpt' % protocol)
    p.write_bytes(data)
    r = scan(p)
    assert r['format'] == 'pickle' and r['error'] == '' and verdict(r) == 'danger'
    assert r['dangerous'][0].endswith('.system')


def test_hand_written_protocol_0_global(tmp_path):
    p = tmp_path / 'p0.pt'
    p.write_bytes(b"cos\nsystem\n(S'echo hi'\ntR.")
    r = scan(p)
    assert r['dangerous'] == ['os.system'] and verdict(r) == 'danger'


def test_dangerous_reference_before_garbage_is_still_danger(tmp_path):
    p = tmp_path / 'hide.pt'
    p.write_bytes(b"cos\nsystem\n(S'x'\n\xff\xff\xff garbage")
    r = scan(p)
    assert r['format'] == 'pickle' and r['dangerous'] == ['os.system'] and r['error']
    assert verdict(r) == 'danger'


def test_garbage_that_starts_like_a_global_is_a_damaged_pickle_not_ok(tmp_path):
    # Changed in the 0.3.0 review fixes: a loader runs the opcodes up to the break, so a stream that records a
    # reference (here abc.def) before it breaks is no longer waved through as "not a pickle".
    p = tmp_path / 'noise.bin'
    p.write_bytes(b'cabc\ndef\n' + bytes(range(128, 256)) * 4)
    r = scan(p)
    assert r['format'] == 'pickle' and r['unknown'] == ['abc.def'] and r['error'] and verdict(r) == 'unknown'


def test_non_pickle_binary_with_pickle_name_stays_cheap_and_ok(tmp_path):
    p = tmp_path / 'tok.bin'
    p.write_bytes(b'\x01\x02\x03' * 100000)
    assert scan(p)['format'] == 'not-pickle'


def test_evil_stream_after_many_streams_is_found(tmp_path):
    evil = pickle.dumps(Evil(os.system, ('x',)), protocol=2)
    p = tmp_path / 'many.pt'
    p.write_bytes(tensor_state() * 8 + evil)
    r = scan(p)
    assert verdict(r) == 'danger' and r['error'] == ''


def test_evil_stream_after_a_stream_without_proto(tmp_path):
    evil = pickle.dumps(Evil(os.system, ('x',)), protocol=2)
    p = tmp_path / 'noproto.pt'
    p.write_bytes(b'N.' + evil)  # a protocol 0 style stream first, then a PROTO one
    assert verdict(scan(p)) == 'danger'
    q = tmp_path / 'noproto2.pt'
    q.write_bytes(tensor_state() + b"N." + b"cos\nsystem\n(S'x'\ntR.")
    assert verdict(scan(q)) == 'danger'


def test_stream_cap_says_coverage_is_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_RAW_STREAMS', 3)
    p = tmp_path / 'cap.pt'
    p.write_bytes(tensor_state() * 6)
    r = scan(p)
    assert r['error'] and verdict(r) == 'unknown'


def test_byte_limit_reached_inside_streams_is_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 10)
    p = tmp_path / 'lim.pt'
    p.write_bytes(b'N.' * 10)
    r = scan(p)
    assert 'too large' in r['error'] and verdict(r) == 'unknown'


def test_byte_limit_still_shows_danger_seen(tmp_path, monkeypatch):
    evil = pickle.dumps(Evil(os.system, ('x',)), protocol=2)
    p = tmp_path / 'limdanger.pt'
    p.write_bytes(evil + b'N.' * 20)
    monkeypatch.setattr(picklescan, 'MAX_BYTES', len(evil) + 4)
    r = scan(p)
    assert r['error'] and verdict(r) == 'danger'


def test_trailing_raw_data_is_the_end_of_the_pickle_part(tmp_path):
    p = tmp_path / 'raw.pth'
    p.write_bytes(tensor_state() + b'\x00\x01\x02\x03' * 500)
    r = scan(p)
    assert r['error'] == '' and r['checked_bytes'] == len(tensor_state()) and verdict(r) == 'ok'


def test_zip_byte_budget_is_per_file(tmp_path, monkeypatch):
    n = len(tensor_state())
    p = tmp_path / 'budget.pt'
    with zipfile.ZipFile(p, 'w') as zf:
        for i in range(3):
            zf.writestr('a%d/data.pkl' % i, tensor_state())
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 2 * n + 5)
    r = scan(p)
    assert 'too large' in r['error'] and verdict(r) == 'unknown'
    assert r['checked_bytes'] == 2 * n  # the third entry was not read


def test_zip_budget_exhausted_does_not_hide_danger_seen(tmp_path, monkeypatch):
    evil = pickle.dumps(Evil(os.system, ('x',)), protocol=2)
    p = tmp_path / 'budget2.pt'
    with zipfile.ZipFile(p, 'w') as zf:
        zf.writestr('a/data.pkl', evil)
        zf.writestr('b/data.pkl', tensor_state())
    monkeypatch.setattr(picklescan, 'MAX_BYTES', len(evil) + 3)
    r = scan(p)
    assert r['error'] and verdict(r) == 'danger'


def test_zip_pickle_entry_in_any_folder_is_checked(tmp_path):
    p = tmp_path / 'deep.ckpt'
    evil = pickle.dumps(Evil(os.system, ('x',)), protocol=0)
    with zipfile.ZipFile(p, 'w') as zf:
        zf.writestr('weights/data/0', b'\x00' * 8)
        zf.writestr('x/y/z/Model.PKL', evil)
    assert verdict(scan(p)) == 'danger'
