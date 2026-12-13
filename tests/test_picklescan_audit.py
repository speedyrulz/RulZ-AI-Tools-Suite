"""Audit fixes for the pickle scan (rules version 2): no header shortcut, a real stack model, (module, attr)
classification, fail closed, bounded memo and stack, zip parts in loader order.

The crafted pickles here are BUILT as bytes. The only thing that ever reads them as pickles is the oracle below: an
Unpickler whose find_class records the name and hands back a harmless stub (never the real find_class), run only on
bytes built in this file. The scanner's references must be a superset of what the oracle saw."""
import io
import json
import os
import pickle
import struct
import time
import tracemalloc
import zipfile

import pytest

from rulz_model_library import picklescan
from rulz_model_library.picklescan import scan, verdict

PAYLOAD = b"cos\nsystem\n(S'echo hi'\ntR."  # protocol 0: os.system('echo hi') when loaded


class _Stub:
    """What the oracle hands out for every global: accepts every call and every container opcode, does nothing."""

    def __new__(cls, *a, **k):
        return object.__new__(cls)

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Stub()

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, x):
        pass

    def extend(self, xs):
        pass

    def add(self, x):
        pass


def oracle_refs(data: bytes) -> set:
    """`module.name` of every find_class a real unpickler makes on data (stub classes only, nothing imported)."""
    seen = set()

    class Recorder(pickle.Unpickler):
        def find_class(self, module, name):
            seen.add('%s.%s' % (module, name))
            return _Stub

        def persistent_load(self, pid):
            return None

    for encoding in ('ASCII', 'latin1'):
        f = io.BytesIO(data)
        while f.tell() < len(data):
            try:
                Recorder(f, encoding=encoding).load()
            except Exception:  # noqa: BLE001  the oracle only records what it reached
                break
    return seen


def refs(r: dict) -> set:
    return set(r['expected']) | set(r['dangerous']) | set(r['unknown'])


def scan_bytes(tmp_path, data: bytes, name: str = 'x.pt') -> dict:
    p = tmp_path / name
    p.write_bytes(data)
    return scan(p)


def check(tmp_path, data: bytes, name: str = 'x.pt') -> dict:
    """Scan data and assert the scan saw at least every reference a real unpickler resolves."""
    r = scan_bytes(tmp_path, data, name)
    missing = oracle_refs(data) - refs(r)
    assert not missing, (missing, r)
    return r


def su(s: str) -> bytes:
    """SHORT_BINUNICODE + MEMOIZE."""
    raw = s.encode()
    return b'\x8c' + bytes([len(raw)]) + raw + b'\x94'


def sbu(s: str) -> bytes:
    """SHORT_BINUNICODE without MEMOIZE."""
    raw = s.encode()
    return b'\x8c' + bytes([len(raw)]) + raw


def safetensors_bytes(header_pad: int = 0) -> bytes:
    """A real-shaped safetensors file: 8-byte little-endian header length, JSON header, tensor data."""
    header = {'__metadata__': {'format': 'pt'}, 'w': {'dtype': 'F16', 'shape': [2, 2], 'data_offsets': [0, 8]}}
    raw = json.dumps(header).encode() + b' ' * header_pad
    return struct.pack('<Q', len(raw)) + raw + bytes(range(1, 9))


def gguf_bytes(tensor_count: int) -> bytes:
    """The start of a GGUF v3 file: magic, version, tensor count, metadata count, one string key/value."""
    key, val = b'general.architecture', b'llama'
    return (b'GGUF' + struct.pack('<IQQ', 3, tensor_count, 1) + struct.pack('<Q', len(key)) + key
            + struct.pack('<I', 8) + struct.pack('<Q', len(val)) + val + b'\x00' * 64)


# ===================================================================== B1: nothing is decided before the walk

def test_b1_safetensors_like_header_does_not_hide_a_payload(tmp_path):
    # Fails on the old code: _safetensors_like returned 'not-pickle' before any walk.
    data = b'\x58\x04\x00\x00\x00\x00\x00\x00{' + b'0' + PAYLOAD + b'\x00' * 2000
    r = check(tmp_path, data, 'a.ckpt')
    assert 'os.system' in oracle_refs(data)
    assert r['dangerous'] == ['os.system'] and verdict(r) == 'danger'


def test_b1_gguf_magic_does_not_hide_a_payload(tmp_path):
    # Fails on the old code: head[:4] == b'GGUF' returned 'not-pickle' before any walk.
    data = b'GGUF' + b'\x03\x00\x00\x00' + b'0' + PAYLOAD
    r = check(tmp_path, data, 'g.bin')
    assert 'os.system' in oracle_refs(data)
    assert r['dangerous'] == ['os.system'] and verdict(r) == 'danger'


@pytest.mark.parametrize('pad', [0, 1, 2, 7, 37, 300, 600])
def test_real_safetensors_is_still_not_a_pickle(tmp_path, pad):
    data = safetensors_bytes(pad)
    r = scan_bytes(tmp_path, data, 'model.bin')
    assert r['format'] == 'not-pickle' and verdict(r) == 'ok', (data[:9], r)


def test_safetensors_whose_header_length_reads_as_proto_is_not_a_pickle(tmp_path):
    # header length 0x0280: the file starts \x80\x02 like a protocol 2 pickle, then breaks having recorded nothing
    data = safetensors_bytes()
    pad = 0x280 - (len(data) - 8 - 8)
    data = safetensors_bytes(pad)
    assert data[:2] == b'\x80\x02'
    r = scan_bytes(tmp_path, data, 'model.pt')
    assert r['format'] == 'not-pickle' and verdict(r) == 'ok'


@pytest.mark.parametrize('count', [0, 1, 0x4E, 0x29, 291, 0x80])
def test_gguf_header_is_still_not_a_pickle(tmp_path, count):
    r = scan_bytes(tmp_path, gguf_bytes(count), 'model.bin')
    assert r['format'] == 'not-pickle' and verdict(r) == 'ok', r


def test_tiny_files_are_walked_not_waved_through(tmp_path):
    assert scan_bytes(tmp_path, b'', 'e.pt')['format'] == 'not-pickle'
    assert scan_bytes(tmp_path, b'\xff', 'f.pt')['format'] == 'not-pickle'


# ===================================================================== lenient argument reading (no early break)

@pytest.mark.parametrize('lead', [b'I0x10\n', b'L0x10L\n', b'I12\x00junk\n', b'F1e999x\n'])
def test_an_argument_pickletools_rejects_but_a_loader_accepts_does_not_end_the_walk(tmp_path, lead):
    # Fails on the old code: pickletools.genops raised on the INT/LONG/FLOAT text, so the file was 'not-pickle'.
    data = lead + b'0' + PAYLOAD
    seen = oracle_refs(data)
    r = check(tmp_path, data, 'lead.pt')
    if 'os.system' in seen:
        assert verdict(r) == 'danger'


@pytest.mark.parametrize('lead', [b'Np0\x00x\n0', b'Np0\ng0\x00zz\n0', b'Np 0 \n0', b'Np1_0\n0'])
def test_a_memo_key_the_loader_accepts_does_not_end_the_walk(tmp_path, lead):
    # Review finding: the C unpickler reads a PUT/GET key as a C string, so a NUL ends it and what follows is ignored;
    # the scanner's int() raised there, so the file was 'not-pickle' (ok) while a loader went on to the payload.
    data = lead + PAYLOAD
    assert 'os.system' in oracle_refs(data)
    assert verdict(check(tmp_path, data, 'memo.pt')) == 'danger'


def test_non_ascii_string_before_the_payload(tmp_path):
    data = b"S'\xc3\xa9'\n0" + PAYLOAD
    r = check(tmp_path, data, 's.pt')
    assert verdict(r) == 'danger'


# ===================================================================== B2: a real stack model

def test_b2_pop_before_stack_global(tmp_path):
    # Fails on the old code: unresolved=1, verdict warn.
    data = b'\x80\x04\x8c\x02os\x8c\x06system\x8c\x01x0\x93\x8c\x02id\x85R.'
    r = check(tmp_path, data)
    assert r['dangerous'] == ['os.system'] and r['unresolved'] == 0 and verdict(r) == 'danger'


def test_b2_mark_and_pop_mark_between_the_names(tmp_path):
    # Fails on the old code: the junk pushed after MARK is what it took as the module name.
    data = b'\x80\x04' + sbu('os') + b'(' + sbu('junk') + sbu('junk2') + b'1' + sbu('system') + b'\x93' + sbu('id') \
        + b'\x85R.'
    r = check(tmp_path, data)
    assert r['dangerous'] == ['os.system'] and r['unresolved'] == 0


def test_b2_many_values_between_the_names(tmp_path):
    # Fails on the old code: `del recent[:-4]` and a push list instead of a stack.
    data = b'\x80\x04' + sbu('subprocess') + b'(' + b'N' * 20 + b'l' + b'0' + sbu('Popen') + b'\x93)R.'
    r = check(tmp_path, data)
    assert r['dangerous'] == ['subprocess.Popen'] and r['unresolved'] == 0


def test_b2_dup_and_tuple_pops(tmp_path):
    data = b'\x80\x04' + sbu('os') + b'2' + b'0' + sbu('a') + sbu('b') + b'\x86' + b'0' + sbu('system') + b'\x93.'
    r = check(tmp_path, data)
    assert r['dangerous'] == ['os.system']


def test_memoize_numbering_counts_put_keys_like_the_loader(tmp_path):
    # BINPUT 5 makes the memo length 1, so the next MEMOIZE stores at key 1, not 0.
    data = (b'\x80\x04' + sbu('os') + b'q\x05' + b'0' + sbu('system') + b'\x94' + b'0' + sbu('nope') + b'\x94'
            + b'0' + b'h\x05' + b'h\x01' + b'\x93.')
    assert 'os.system' in oracle_refs(data)
    r = check(tmp_path, data)
    assert r['dangerous'] == ['os.system'] and r['unresolved'] == 0


def test_memo_slot_overwritten_by_a_non_string_is_forgotten(tmp_path):
    data = b'\x80\x04' + sbu('os') + b'q\x01' + b'0' + b'N' + b'q\x01' + b'0' + b'h\x01' + sbu('system') + b'\x93.'
    r = check(tmp_path, data)
    assert r['dangerous'] == [] and r['unresolved'] == 1 and verdict(r) == 'warn'


def test_stack_global_across_a_mark_is_unresolved(tmp_path):
    data = b'\x80\x04' + sbu('os') + b'(' + sbu('system') + b'\x93.'
    r = check(tmp_path, data)
    assert r['unresolved'] == 1 and verdict(r) != 'ok'


# ===================================================================== B3: (module, attr) kept as a pair

@pytest.mark.parametrize('module,attr', [('builtins', 'exec.__call__'), ('torch', 'load.__call__'),
                                         ('builtins', 'getattr'), ('__builtin__', 'eval.__self__'),
                                         ('torch.serialization', 'load'), ('torch', 'hub.load'),
                                         ('os', 'path.join'), ('nt', 'system')])
def test_b3_dotted_attribute_names_are_dangerous(tmp_path, module, attr):
    # Fails on the old code for exec.__call__ / load.__call__ / eval.__self__ (rpartition split them as 'unknown').
    assert picklescan.classify_pair(module, attr) == 'dangerous'
    assert picklescan.classify('%s.%s' % (module, attr)) == 'dangerous'
    data = b'\x80\x04' + sbu(module) + sbu(attr) + b'\x93)R.'
    r = check(tmp_path, data)
    assert verdict(r) == 'danger'


@pytest.mark.parametrize('module,attr,kind', [
    ('torch._utils', '_rebuild_tensor_v2', 'expected'), ('torch', '_utils._rebuild_tensor_v2', 'expected'),
    ('torch', 'FloatStorage', 'expected'), ('torch', 'FloatStorage.__init__', 'unknown'),
    ('torch', 'FloatStorage\n', 'unknown'), ('torch', 'loader', 'unknown'), ('builtins', 'execute', 'unknown'),
    ('builtins', 'set', 'expected'), ('builtins', 'set.mro', 'unknown'),
])
def test_classify_pair(module, attr, kind):
    assert picklescan.classify_pair(module, attr) == kind


@pytest.mark.parametrize('module,attr', [('torch', 'serialization.os.system'), ('builtins', 'print.__self__.exec')])
def test_known_gap_attribute_chains_through_a_module_are_warn_not_ok(tmp_path, module, attr):
    # Documented limit of rule 3: a getattr chain that reaches a dangerous object through another module is not
    # named 'dangerous', but it is never 'ok' either (fail closed: not an expected name).
    data = b'\x80\x04' + sbu(module) + sbu(attr) + b'\x93)R.'
    r = check(tmp_path, data)
    assert verdict(r) == 'warn'


def test_global_opcode_with_dotted_name(tmp_path):
    data = b'\x80\x02cbuiltins\nexec.__call__\n)R.'
    r = check(tmp_path, data)
    assert r['dangerous'] == ['builtins.exec.__call__'] and verdict(r) == 'danger'


# ===================================================================== B6: EXT opcodes are never ok

@pytest.mark.parametrize('ext', [b'\x82\x01', b'\x83\x01\x00', b'\x84\x01\x00\x00\x00'])
def test_b6_ext_opcodes_are_unresolved(tmp_path, ext):
    # Fails on the old code: verdict ok.
    r = scan_bytes(tmp_path, b'\x80\x02' + ext + b')R.')
    assert r['unresolved'] == 1 and verdict(r) == 'warn'


# ===================================================================== B5 and limits: bounded, never ok

def _zip_bytes(entries) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            z.writestr(name, data)
    return b.getvalue()


def test_b5_memoize_flood_is_bounded(tmp_path):
    # Old code: 668 MB peak and about 30 s (tracemalloc on). Now: the memo limit stops it, bounded memory.
    data = _zip_bytes([('archive/data.pkl', b'\x80\x04N' + b'\x94' * (8 * 1024 * 1024) + b'.')])
    p = tmp_path / 'flood.pt'
    p.write_bytes(data)
    tracemalloc.start()
    t = time.perf_counter()
    try:
        r = scan(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    secs = time.perf_counter() - t
    print('memoize flood: peak %.1f MB, %.1f s' % (peak / 1e6, secs))
    assert r['error'] and 'limit' in r['error'] and verdict(r) == 'unknown'
    assert peak < 64 * 1024 * 1024
    assert secs < 60


def test_memo_limit_in_a_pickle_without_proto_is_not_a_non_pickle(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_MEMO', 10)
    r = scan_bytes(tmp_path, b'N' + b'\x94' * 20 + b'0' + PAYLOAD)
    assert r['format'] == 'pickle' and r['error'] and verdict(r) == 'unknown'


def test_memo_limit_in_a_later_stream_is_not_raw_data(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_MEMO', 10)
    good = b'\x80\x02ccollections\nOrderedDict\n)R.'
    r = scan_bytes(tmp_path, good + b'N' + b'\x94' * 20 + b'0' + PAYLOAD)
    assert r['error'] and verdict(r) == 'unknown'


def test_stack_limit_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_STACK', 10)
    r = scan_bytes(tmp_path, b'N' * 20 + PAYLOAD)
    assert r['format'] == 'pickle' and r['error'] and verdict(r) == 'unknown'
    good = b'\x80\x02ccollections\nOrderedDict\n)R.'
    r = scan_bytes(tmp_path, good + b'N' * 20 + PAYLOAD, 'y.pt')
    assert r['error'] and verdict(r) == 'unknown'


def test_memo_string_limit_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_MEMO_STRINGS', 3)
    r = scan_bytes(tmp_path, b'\x80\x04' + su('a') + su('b') + su('c') + su('d') + b'.')
    assert r['error'] and verdict(r) == 'unknown'


def test_sparse_memo_limit_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_SPARSE_MEMO', 2)
    r = scan_bytes(tmp_path, b'\x80\x02N' + b'q\x05q\x07q\x09' + b'.')
    assert r['error'] and verdict(r) == 'unknown'


# ===================================================================== B4: zip parts in loader order

def test_b4_many_dummy_parts_before_data_pkl(tmp_path):
    # Fails on the old code: data.pkl was the 33rd part and was cut off by the part cap.
    entries = [('archive/%02d.pkl' % i, b'\x80\x02N.') for i in range(32)]
    entries.append(('archive/data.pkl', b'\x80\x02' + PAYLOAD))
    r = scan_bytes(tmp_path, _zip_bytes(entries))
    assert r['dangerous'] == ['os.system'] and verdict(r) == 'danger'
    assert r['error']  # still honest: one part was not checked


def test_b4_oversized_first_part_does_not_skip_data_pkl(tmp_path, monkeypatch):
    # Fails on the old code: the oversized part came first and `break` skipped data.pkl.
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 4096)
    entries = [('archive/0.pkl', b'\x00' * 10000), ('archive/data.pkl', b'\x80\x02' + PAYLOAD)]
    r = scan_bytes(tmp_path, _zip_bytes(entries))
    assert r['dangerous'] == ['os.system'] and 'too large' in r['error'] and verdict(r) == 'danger'


def test_b4_oversized_part_does_not_stop_smaller_later_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 4096)
    entries = [('archive/data.pkl', b'\x80\x02N.'), ('archive/big.pkl', b'\x00' * 10000),
               ('archive/extra.pkl', b'\x80\x02' + PAYLOAD)]
    r = scan_bytes(tmp_path, _zip_bytes(entries))
    assert r['dangerous'] == ['os.system'] and r['error'] and verdict(r) == 'danger'


# ===================================================================== legitimate checkpoints stay ok

def torch_like_v2() -> bytes:
    """A protocol 2 state dict as torch.save writes it: OrderedDict, _rebuild_tensor_v2, persistent storage ids."""
    return (b'\x80\x02ccollections\nOrderedDict\nq\x00)Rq\x01'
            b'X\x06\x00\x00\x00weightq\x02'
            b'ctorch._utils\n_rebuild_tensor_v2\nq\x03'
            b'((X\x07\x00\x00\x00storageq\x04ctorch\nFloatStorage\nq\x05X\x01\x00\x00\x000q\x06'
            b'X\x03\x00\x00\x00cpuq\x07K\x04tq\x08Q'
            b'K\x00K\x02K\x02\x86q\tK\x02K\x01\x86q\n\x89h\x00)Rq\x0btq\x0cRq\rs'
            b'X\x04\x00\x00\x00biasq\x0eh\x03((h\x04h\x05X\x01\x00\x00\x001q\x0fh\x07K\x02tq\x10Q'
            b'K\x00K\x02\x85q\x11K\x01\x85q\x12\x89h\x00)Rq\x13tq\x14Rq\x15s.')


def torch_like_v4() -> bytes:
    """Protocol 4: names pushed as memoized strings, reused through BINGET for later STACK_GLOBALs."""
    return (b'\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00'
            + su('collections') + su('OrderedDict') + b'\x93\x94)R\x94'            # keys 0,1,2,3
            + su('torch._utils') + su('_rebuild_tensor_v2') + b'\x93\x94'          # keys 4,5,6
            + su('torch') + su('FloatStorage') + b'\x93\x94'                       # keys 7,8,9
            + b'h\x04' + su('_rebuild_parameter') + b'\x93\x94'                   # torch._utils._rebuild_parameter
            + b'h\x07' + su('Size') + b'\x93\x94'                                 # torch.Size
            + b'h\x07h\x08\x93\x94'                                               # torch.FloatStorage again
            + b'h\x00h\x01\x93)R0'                                                # collections.OrderedDict again
            + b'(' + su('storage') + b'h\t' + su('0') + su('cpu') + b'K\x04t\x94Q0'
            + b'.')


def test_torch_like_protocol2_checkpoint_is_ok(tmp_path):
    data = torch_like_v2()
    seen = oracle_refs(data)
    assert {'collections.OrderedDict', 'torch._utils._rebuild_tensor_v2', 'torch.FloatStorage'} <= seen
    r = check(tmp_path, data, 'model.ckpt')
    assert r['format'] == 'pickle' and r['error'] == '' and r['unresolved'] == 0
    assert r['dangerous'] == [] and r['unknown'] == []
    assert verdict(r) == 'ok'
    # and in the zip layout
    r = check(tmp_path, data, 'model2.pt')
    z = _zip_bytes([('archive/data.pkl', data), ('archive/version', b'3\n'), ('archive/data/0', b'\x00' * 16)])
    r = scan_bytes(tmp_path, z, 'model3.pt')
    assert r['format'] == 'zip' and verdict(r) == 'ok'


def test_torch_like_protocol4_with_memo_strings_is_ok(tmp_path):
    data = torch_like_v4()
    seen = oracle_refs(data)
    assert {'torch._utils._rebuild_parameter', 'torch.Size', 'torch.FloatStorage'} <= seen
    r = check(tmp_path, data, 'model.pth')
    assert r['error'] == '' and r['unresolved'] == 0 and r['dangerous'] == [] and r['unknown'] == []
    assert r['expected'] == sorted(seen)
    assert verdict(r) == 'ok'


def test_real_pickler_output_resolves(tmp_path):
    from collections import OrderedDict
    data = pickle.dumps([OrderedDict(a=1), OrderedDict(b=set()), frozenset({1}), bytearray(b'x'), slice(1, 2)],
                        protocol=4)
    r = check(tmp_path, data, 'p4.pt')
    assert r['unresolved'] == 0 and verdict(r) == 'ok', r


def test_rules_version():
    assert picklescan.RULES_VERSION == 2


def test_oracle_never_imports(tmp_path):
    # the oracle itself: find_class is overridden, so a payload resolves to the stub and nothing runs
    marker = tmp_path / 'ran'
    data = b'cos\nsystem\n(S' + repr('echo > "%s"' % marker).encode() + b'\ntR.'
    assert oracle_refs(data) == {'os.system'}
    assert not os.path.exists(marker)
