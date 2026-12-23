"""0.13.5: the read-ahead of the hash loops, the run records kept between scans, the light rows for the run links and
the faster header walk. Same results as before, less waiting."""
import contextlib
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import blocks, hashing, headers, runs, workflows
from rulz_model_library.index import LIGHT_COLUMNS, Index

MIB = 1024 * 1024


@pytest.fixture
def small_blocks(monkeypatch):
    """Files of a few hundred KB go through the read-ahead thread."""
    monkeypatch.setattr(blocks, 'CHUNK', 64 * 1024)
    monkeypatch.setattr(blocks, 'READ_AHEAD_MIN', 1)


def readers():
    return [t for t in threading.enumerate() if t.name == 'read-ahead']


@pytest.mark.parametrize('size', [0, 1, 64 * 1024 - 1, 64 * 1024, 64 * 1024 + 1, 700_001])
@pytest.mark.parametrize('ahead', [True, False])
def test_the_blocks_are_the_file_in_order(tmp_path, monkeypatch, small_blocks, size, ahead):
    if not ahead:
        monkeypatch.setattr(blocks, 'READ_AHEAD_MIN', 1 << 40)
    p = tmp_path / 'a.bin'
    data = os.urandom(size)
    p.write_bytes(data)
    for hint in (size, 0, size * 3 + 5):  # the size is only a hint
        with open(p, 'rb', buffering=0) as f, contextlib.closing(blocks.read_blocks(f, hint)) as got:
            assert b''.join(bytes(b) for b in got) == data
        assert not readers()


class Fake:
    """A file whose reads are counted; `fail_at` raises, `hold` makes a read wait."""

    def __init__(self, blocks, fail_at=None, hold=None):
        self.left, self.reads, self.fail_at, self.hold, self.closed = blocks, 0, fail_at, hold, False

    def readinto(self, buf):
        assert not self.closed, 'read after the file was closed'
        self.reads += 1
        if self.hold is not None:
            self.hold.wait(10)
        if self.fail_at is not None and self.reads > self.fail_at:
            raise OSError(5, 'read failed')
        if self.reads > self.left:
            return 0
        buf[:] = bytes([self.reads % 256]) * len(buf)
        return len(buf)


def test_a_read_error_comes_after_the_blocks_before_it(small_blocks):
    f, got = Fake(20, fail_at=4), []
    with pytest.raises(OSError, match='read failed'):
        with contextlib.closing(blocks.read_blocks(f, 1 << 30)) as data:
            for b in data:
                got.append(b[0])
    assert got == [1, 2, 3, 4] and not readers()


def test_stopping_early_reads_little_more_and_leaves_no_thread_on_the_file(small_blocks):
    f = Fake(10_000)
    with contextlib.closing(blocks.read_blocks(f, 1 << 30)) as data:
        next(data)
        time.sleep(0.1)  # a paused queue: the thread stops when its buffers are full
        assert f.reads <= blocks.READ_AHEAD_BUFFERS
        next(data)
    f.closed = True
    assert not readers() and f.reads <= blocks.READ_AHEAD_BUFFERS + 2


def test_closing_waits_for_the_read_that_is_going(small_blocks):
    hold = threading.Event()
    hold.set()
    f = Fake(10_000, hold=hold)
    data = blocks.read_blocks(f, 1 << 30)
    next(data)
    hold.clear()
    next(data)
    threading.Timer(0.2, hold.set).start()
    data.close()
    f.closed = True
    assert not readers()


def test_without_a_second_thread_the_file_is_read_in_turns(tmp_path, monkeypatch, small_blocks):
    def no_thread(self):
        raise RuntimeError("can't start new thread")

    p = tmp_path / 'a.bin'
    data = os.urandom(300_000)
    p.write_bytes(data)
    monkeypatch.setattr(threading.Thread, 'start', no_thread)
    with open(p, 'rb', buffering=0) as f:
        assert b''.join(bytes(b) for b in blocks.read_blocks(f, len(data))) == data


def make_queue(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    return hashing.HashQueue(ix, lambda: ''), ix


def test_the_wsl_helper_hashes_without_loading_the_file_action_code(tmp_path):
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'abc' * 1000)
    code = ('import sys; sys.path.insert(0, %r); import wsl_agent; rc = wsl_agent.main(["hash", %r]); '
            'print(rc, "fsops" in sys.modules, "headers" in sys.modules)' % (str(Path(blocks.__file__).parent), str(p)))
    out = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, timeout=60).stdout.split('\n')
    assert json.loads(out[-3])['sha256'] == hashlib.sha256(b'abc' * 1000).hexdigest() and out[-2] == '0 False False'


def test_a_big_file_gets_its_right_hash_and_the_file_is_let_go(tmp_path, small_blocks):
    q, ix = make_queue(tmp_path)
    p = tmp_path / 'm.safetensors'
    data = os.urandom(1_000_003)
    p.write_bytes(data)
    sha, st = hashlib.sha256(data).hexdigest(), p.stat()
    assert q._hash_windows(str(p)) == {'sha256': sha, 'size': len(data), 'mtime': st.st_mtime}
    job = {'path': str(p), 'size': len(data), 'mtime': st.st_mtime}
    assert q._verify_windows(job)['sha256'] == sha
    assert not readers()
    os.replace(p, tmp_path / 'other.safetensors')  # Windows refuses this while a handle is open
    ix.close()


@pytest.mark.parametrize('which', ['hash', 'verify'])
def test_cancel_stops_a_job_that_is_paused(tmp_path, small_blocks, which):
    q, ix = make_queue(tmp_path)
    p = tmp_path / 'm.safetensors'
    p.write_bytes(os.urandom(1_000_000))
    q._gate.clear()
    threading.Timer(0.2, q._cancel.set).start()
    job = {'path': str(p), 'size': 1_000_000, 'mtime': p.stat().st_mtime}
    assert (q._hash_windows(str(p)) if which == 'hash' else q._verify_windows(job)) is None
    assert not readers()
    ix.close()


# ---- run records

def record(folder, name, job, age=60, **extra):
    folder.mkdir(exist_ok=True)
    p = folder / (name + '.json')
    p.write_text(json.dumps(dict({'id': name, 'job': job, 'job_dir': '/out/' + job, 'started': 5}, **extra)))
    t = time.time() - age
    os.utime(p, (t, t))
    return p


@pytest.fixture
def reads(monkeypatch):
    runs._seen.clear()
    seen, real = [], runs._read_record
    monkeypatch.setattr(runs, '_read_record', lambda f: seen.append(f.stem) or real(f))
    return seen


def test_only_new_and_changed_records_are_read_again(tmp_path, reads):
    d = tmp_path / '_history'
    record(d, 'a', 'one')
    record(d, 'b', 'two')
    (d / 'broken.json').write_text('{')
    os.utime(d / 'broken.json', (1, 1))
    first = runs.load_runs([d])
    assert sorted(reads) == ['a', 'b', 'broken'] and [r['job'] for r in first] == ['one', 'two']
    first[0]['job'] = 'changed by the caller'
    reads.clear()
    assert [r['job'] for r in runs.load_runs([d])] == ['one', 'two'] and reads == []
    record(d, 'b', 'three', age=30)
    record(d, 'c', 'new')
    (d / 'a.json').unlink()
    assert [r['job'] for r in runs.load_runs([d])] == ['three', 'new'] and sorted(reads) == ['b', 'c']
    assert str(d / 'a.json') not in runs._seen


def test_a_record_written_just_now_is_read_again_next_time(tmp_path, reads):
    d = tmp_path / '_history'
    record(d, 'a', 'one', age=0)
    runs.load_runs([d])
    runs.load_runs([d])
    assert reads == ['a', 'a']


def test_a_record_that_cannot_be_read_is_tried_again(tmp_path, monkeypatch):
    runs._seen.clear()
    d = tmp_path / '_history'
    record(d, 'a', 'one')
    real = runs._read_record
    monkeypatch.setattr(runs, '_read_record', lambda f: (_ for _ in ()).throw(PermissionError(13, 'locked')))
    assert runs.load_runs([d]) == []
    monkeypatch.setattr(runs, '_read_record', real)
    assert [r['job'] for r in runs.load_runs([d])] == ['one']


# ---- headers: the same answers as the plain way

def test_the_signature_and_the_hints_did_not_change():
    rng = random.Random(3)
    parts = ['lora_unet', 'x', 'model.diffusion_model.a', '.lora.', '_lora.up.', 'lokr_w1', 'encoder.b', 'decoder.c', 'é\n',
             'encoder.block.0.layer.0.q', 'quant_conv']
    for _ in range(400):
        names = {''.join(rng.sample(parts, rng.randint(1, 3))) for _ in range(rng.randint(0, 5))}
        tensors = {n: {'dtype': 'F16', 'shape': [1, 2]} for n in names}
        meta = {'ss_seed': '1'}
        got = headers.compact({'metadata': meta, 'tensors': tensors}, 'safetensors')
        assert got['tensor_hints']['lora'] == any(m in n for n in names for m in headers.LORA_MARKERS)
        assert got['tensor_hints']['diffusion'] == any(n.startswith('model.diffusion_model.') for n in names)
        body = [[n, 'F16', [1, 2]] for n in sorted(names)]
        assert got['sig'] == hashlib.sha1(json.dumps([meta, body]).encode()).hexdigest()


def plain_walk(data, count, budget):
    """What the string walk must answer: a read per string."""
    pos = 0
    for _ in range(count):
        if pos + 8 > len(data):
            return 'cut'
        (n,) = struct.unpack_from('<Q', data, pos)
        if n > headers.MAX_GGUF_STRING:
            return 'length'
        pos += 8 + n
        if pos > len(data):
            return 'cut'
        if pos > budget:
            return 'budget', pos
    return 'ok', pos


def test_the_string_walk_answers_like_a_read_per_string(tmp_path, monkeypatch):
    rng = random.Random(4)
    monkeypatch.setattr(headers, 'GGUF_BLOCK', 64)
    for i in range(400):
        lens = [rng.choice([0, 1, 7, 30, 63, 64, 200]) for _ in range(rng.randint(0, 20))]
        data = b''.join(struct.pack('<Q', n) + b'x' * n for n in lens)
        if i % 4 == 1:
            data = data[:rng.randint(0, len(data))]
        elif i % 4 == 2:
            data += struct.pack('<Q', headers.MAX_GGUF_STRING + 1) + b'y' * 9
        count, budget = len(lens) + (i % 4 == 2), rng.choice([10 ** 6, 100, 300])
        monkeypatch.setattr(headers, 'GGUF_BUDGET', budget)
        p = tmp_path / 'g'
        p.write_bytes(data)
        with open(p, 'rb') as raw:
            try:
                headers._gguf_skip_strings(headers._GgufFile(raw, len(data)), count)
                got = 'ok', raw.tell()
            except headers._Budget:
                got = 'budget', raw.tell()
            except headers.HeaderError as e:
                got = 'length' if 'length' in str(e) else 'cut'
        assert got == plain_walk(data, count, budget)


def fill(ix, n=4):
    for i in range(n):
        ix.upsert_file({'key': 'win:%d' % i, 'side': 'win', 'path': '/%d' % i, 'name': 'n', 'folder': '/', 'root_id': 'a',
                        'root_label': 'a', 'rel': 'n', 'size': 1, 'mtime': 2.5, 'format': 'gguf', 'kind': 'llm',
                        'is_link': i == 1, 'header_ok': i != 2, 'meta': {'title': 'M%d' % (i % 2)} if i else {}}, 1)
    ix.set_runs({'win:1': {'run_id': 'r', 'job': 'j'}})
    ix.set_hash('win', '/3', 'a' * 64, 1, 2.5)


def test_light_rows_hold_what_all_files_holds(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    fill(ix)
    assert ix.light_rows() == [{c: r[c] for c in LIGHT_COLUMNS} for r in ix.all_files()]
    ix.close()


def test_all_files_reads_only_new_metadata_and_answers_the_same(tmp_path, monkeypatch):
    ix = Index(tmp_path / 'i.sqlite')
    fill(ix)
    conn = ix._conn()
    conn.execute("UPDATE files SET hf='{broken' WHERE key='win:0'")
    conn.commit()
    plain = [ix._row(r) for r in conn.execute('SELECT * FROM files')]
    assert ix.all_files() == plain and ix.all_files() == plain
    loads = []
    real = json.loads
    monkeypatch.setattr(json, 'loads', lambda t, *a, **k: loads.append(t) or real(t, *a, **k))
    assert ix.all_files() == plain and loads == []
    conn.execute("""UPDATE files SET meta='{"title": "new"}' WHERE key='win:1'""")
    conn.execute("DELETE FROM files WHERE key='win:3'")
    conn.commit()
    assert {r['key']: r['meta'] for r in ix.all_files()}['win:1'] == {'title': 'new'}
    assert loads == ['{"title": "new"}']
    assert hashlib.sha256(b'{"title": "M1"}').digest() not in ix._parsed  # what is gone is forgotten
    assert hashlib.sha256(b'{"title": "new"}').digest() in ix._parsed
    ix.close()


# ---- which workflows use a file

def used_by_before(rows, records):
    """used_by_map as it was in 0.13.4."""
    index, found = workflows.RecordIndex(records), {}
    for row in rows:
        for ref in row.get('refs') or []:
            exact, loose = index.find(ref)
            for rec, how in [(r, 'yes') for r in exact] + [(r, 'possible') for r in loose]:
                per = found.setdefault(rec['key'], {})
                cur = per.get((row['side'], row['path']))
                if cur is None:
                    per[(row['side'], row['path'])] = {
                        'workflow': workflows.workflow_title(row.get('name') or ''), 'side': row['side'],
                        'path': row['path'], 'folder_id': row.get('folder_id') or '', 'match': how}
                elif how == 'yes':
                    cur['match'] = 'yes'
    return {k: sorted(per.values(), key=lambda w: (w['workflow'].lower(), w['workflow'], w['path']))
            for k, per in found.items()}


def test_used_by_answers_as_before():
    rng = random.Random(5)
    names = ['lora.safetensors', 'A.safetensors', 'a.safetensors', 'b/c.safetensors', '', 'gone.gguf']
    dirs = ['models/loras', 'models/loras/b', 'out/job/state', 'models/checkpoints']
    for _ in range(150):
        records = [{'key': str(i), 'side': rng.choice(['win', 'wsl']),
                    'path': '/%s/%s' % (rng.choice(dirs), rng.choice(names[:3] + ['c.safetensors']))} for i in range(25)]
        rows = [{'side': ('win', 'wsl')[i % 2], 'path': '/w/%d' % (i // 2), 'folder_id': 'f', 'name': rng.choice(
            ['x.json', 'X.json', 'y.JSON', 'z']), 'refs': [{'name': rng.choice(names), 'directory': rng.choice(
                ['', 'loras', 'lora', 'vae'])} for _ in range(rng.randint(0, 5))]} for i in range(12)]
        assert workflows.used_by_map(rows, records) == used_by_before(rows, records)
