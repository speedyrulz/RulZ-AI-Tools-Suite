"""Look inside .safetensors files (1.21.0): the header reader over real HTTP (ranged reads, a server that ignores
them, long headers, the token and the CDN), hostile headers, models split over several files, and the dialog in both
looks."""

from __future__ import annotations

import asyncio
import json
import struct
import threading

import pytest
from huggingface_hub import HfApi, errors as hf_errors
from nicegui import events, ui

from fake_hub import COMMIT, FakeHub
from rulz_hf_manager import config, hub, safetensors_info as si
from rulz_hf_manager.ui import browser, tensors
from test_audit_1213_ui import Browse, event, fresh_settings, fresh_warnings, own_slot  # noqa: F401 (fixtures)

REPO = 'u/r'


def st(entries: dict, metadata: dict | None = None, data: bool = True, pad: int = 0) -> bytes:
    """A safetensors file. ``entries``: name -> (dtype, shape, bytes per element)."""
    head: dict = {} if metadata is None else {'__metadata__': metadata}
    at = 0
    for name, (dtype, shape, width) in entries.items():
        n = width
        for d in shape:
            n *= d
        head[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [at, at + n]}
        at += n
    raw = json.dumps(head).encode() + b' ' * pad
    return struct.pack('<Q', len(raw)) + raw + (bytes(at) if data else b'')


def raw_file(header: str, data: bytes = b'') -> bytes:
    raw = header.encode()
    return struct.pack('<Q', len(raw)) + raw + data


SMALL = st({'b.weight': ('F32', [10, 4], 4), 'a.bias': ('F16', [8], 2)}, {'format': 'pt', 'ss_epoch': '3'})


def part(i: int, n: int = 2, name: str = 'model') -> str:
    return f'{name}-{i:05d}-of-{n:05d}.safetensors'


def index_of(*parts: str) -> bytes:
    return json.dumps({'metadata': {'total_size': 1}, 'weight_map': {
        f'layers.{i}.weight': p for i, p in enumerate(parts, 1)}}).encode()


def model(n: int = 2, folder: str = '') -> dict[str, bytes]:
    files = {folder + part(i, n): st({f'layers.{i}.weight': ('BF16', [100, i], 2)}, {'format': 'pt'})
             for i in range(1, n + 1)}
    files[folder + 'model.safetensors.index.json'] = index_of(*(part(i, n) for i in range(1, n + 1)))
    return files


class RepoStub:
    """What the reader needs of a RemoteFS."""

    def __init__(self, url: str, kind: str = 'model', revision: str | None = None, token: str | None = None) -> None:
        self.api = HfApi(endpoint=url, token=token or False)
        self.kind, self.repo_id, self.revision = kind, REPO, revision
        self.is_bucket = kind == 'bucket'
        self.asked_sha = 0

    def revision_sha(self) -> str:
        self.asked_sha += 1
        return COMMIT


@pytest.fixture
def server():
    made: list[FakeHub] = []

    def make(files: dict, wait: float = 0.0) -> FakeHub:
        fake = FakeHub({REPO: files}, wait)
        made.append(fake)
        return fake
    yield make
    for fake in made:
        for gate in fake.hold.values():
            gate.set()
        fake.close()


def read(fake: FakeHub, path: str = 'x.safetensors', whole: bool = False, **kw):
    fs = RepoStub(fake.url, **kw)
    return (si.read_model if whole else si.read_file)(fs, path, threading.Event(), {})


def resolved(fake: FakeHub) -> list[str]:
    return [p for _, p in fake.requests if '/resolve/' in p]


# ---------------------------------------------------------------- the reader

def test_one_ranged_request_gives_the_header(server):
    fake = server({'x.safetensors': SMALL})
    s = read(fake)
    assert [(t.name, t.dtype, t.shape, t.params, t.size) for t in s.tensors] == [
        ('a.bias', 'F16', (8,), 8, 16), ('b.weight', 'F32', (10, 4), 40, 160)]
    assert (s.params, s.size, s.short_files) == (48, 176, 0)
    assert s.dtypes == [('F32', 40, 160, 1), ('F16', 8, 16, 1)]
    assert s.metadata == {'format': 'pt', 'ss_epoch': '3'}
    assert fake.ranges == [('x.safetensors', 'bytes=0-100000')]
    assert resolved(fake) == ['/u/r/resolve/main/x.safetensors']


def test_a_long_header_takes_a_second_request_for_the_rest_only(server):
    data = st({'w': ('F32', [2], 4)}, {'long': 'x' * 300_000})
    fake = server({'x.safetensors': data})
    assert len(read(fake).metadata['long']) == 300_000
    end = 8 + int.from_bytes(data[:8], 'little') - 1
    assert [r for _, r in fake.ranges] == ['bytes=0-100000', f'bytes=100001-{end}']


@pytest.mark.parametrize('long', [0, 300_000])
def test_a_server_that_ignores_the_range_is_not_read_past_the_header(server, long):
    data = st({'w': ('F32', [2], 4)}, {'long': 'x' * long}, data=False)
    fake = server({'x.safetensors': data})
    fake.padding['x.safetensors'] = 400_000_000
    s = read(fake)
    assert s.params == 2 and len(s.metadata['long']) == long and len(fake.ranges) == 1
    assert fake.sent['x.safetensors'] < 50_000_000  # the sockets' buffers, not the file


def test_a_server_that_ignores_only_the_second_range(server):
    fake = server({'x.safetensors': st({'w': ('F32', [2], 4)}, {'long': 'x' * 300_000, 'end': 'z'})})
    fake.ignore_range = 'later'
    s = read(fake)
    assert s.metadata['long'] == 'x' * 300_000 and s.metadata['end'] == 'z'
    assert len(fake.ranges) == 2


def test_the_token_goes_to_the_hub_and_never_to_the_cdn(server):
    data = st({'w': ('F32', [2], 4)}, {'long': 'x' * 200_000})
    hub_, cdn = server({'x.safetensors': data}), server({'x.safetensors': data})
    hub_.cdn = cdn.url
    assert read(hub_, token='hf_secret').params == 2
    assert hub_.auth == {'Bearer hf_secret'} and cdn.auth == {None}
    assert [r for _, r in cdn.ranges] == [r for _, r in hub_.ranges] and len(cdn.ranges) == 2  # the range goes along


@pytest.mark.parametrize('kind, url', [('dataset', '/datasets/u/r/resolve/dev/a dir/x.safetensors'),
                                       ('space', '/spaces/u/r/resolve/dev/a dir/x.safetensors'),
                                       ('bucket', '/buckets/u/r/resolve/a dir/x.safetensors')])
def test_datasets_spaces_and_buckets(server, kind, url):
    fake = server({'a dir/x.safetensors': SMALL})
    assert read(fake, 'a dir/x.safetensors', kind=kind, revision=None if kind == 'bucket' else 'dev',
                token='hf_t').params == 48
    assert resolved(fake) == [url] and fake.auth == {'Bearer hf_t'}


@pytest.mark.parametrize('data, words', [
    (b'', 'too short'), (b'abc', 'too short'),
    (struct.pack('<Q', 26_000_000) + b'{}' * 10, 'at most 25 MB'),
    (b'<!doctype html><html>an error page</html>', 'at most 25 MB'),
    (struct.pack('<Q', 5000) + b'{}', 'cut short'),
    (struct.pack('<Q', 0), 'not valid JSON'),
])
def test_files_that_are_not_safetensors(server, data, words):
    fake = server({'x.safetensors': data})
    with pytest.raises(si.HeaderError, match=words):
        read(fake)
    assert len(fake.ranges) == 1


def test_a_compressed_answer_is_refused(server):
    fake = server({'x.safetensors': SMALL})
    fake.encoding = 'gzip'
    with pytest.raises(si.HeaderError, match='compressed'):
        read(fake)


def test_a_missing_file_and_a_busy_hub_get_plain_words(server):
    fake = server({'x.safetensors': SMALL})
    with pytest.raises(Exception) as missing:
        read(fake, 'nope.safetensors')
    assert hub.friendly_error(missing.value) == 'File not found on the Hub.'
    fake.status['x.safetensors'] = 429
    with pytest.raises(Exception) as busy:
        read(fake)
    assert hub.friendly_error(busy.value) == 'Rate limited by the Hub (429). Wait a minute and try again.'
    assert len(fake.ranges) == 2  # not asked again and again


def test_a_closed_dialog_asks_nothing(server):
    fake = server({'x.safetensors': SMALL})
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(si.Cancelled):
        si.read_file(RepoStub(fake.url), 'x.safetensors', cancel)
    assert not fake.requests


# ---------------------------------------------------------------- hostile headers

@pytest.mark.parametrize('header', [
    'not json', '[1, 2]', '"text"', '{"a": 1}', '{"a": {}}', '{"a": {"dtype": "F32"}}',
    '{"a": ' + '[' * 100_000 + ']' * 100_000 + '}',
    '{"a": ' + '9' * 100_000 + '}',
    '{"a": {"dtype": "F32", "shape": [' + '1000000000000000000,' * 50_000 + '1], "data_offsets": [0, 1]}}',
    '{"a": {"dtype": "F32", "shape": [9223372036854775807, 9223372036854775807], "data_offsets": [0, 1]}}',
    '{"a": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 1]}}',
    '{"a": {"dtype": "F32", "shape": [true], "data_offsets": [0, 1]}}',
    '{"a": {"dtype": "F32", "shape": [1.5], "data_offsets": [0, 1]}}',
    '{"a": {"dtype": "F32", "shape": "[1]", "data_offsets": [0, 1]}}',
    '{"a": {"dtype": 3, "shape": [1], "data_offsets": [0, 1]}}',
    '{"a": {"dtype": "F32", "shape": [1], "data_offsets": [5, 1]}}',
    '{"a": {"dtype": "F32", "shape": [1], "data_offsets": [-4, 1]}}',
    '{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}',
    '{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 99999999999999999999]}}',
])
def test_a_hostile_header_is_refused_with_words(header):
    with pytest.raises(si.HeaderError) as e:
        si.parse_header(header.encode())
    assert len(str(e.value)) < 300


def test_odd_names_types_and_training_info_are_kept_as_text():
    header = json.dumps({'__metadata__': {'n': 5, 'list': [1, {'a': None}], 'bad \ud800': 'half \udfff'},
                         '<img src=x onerror=alert(1)>\ud800': {'dtype': 'Q4_NEW' + 'x' * 500, 'shape': [],
                                                                'data_offsets': [0, 7]}})
    head = si.parse_header(header.encode(), data_size=7)
    name, dtype, shape, params, size = head.tensors[0]
    assert name == '<img src=x onerror=alert(1)>?' and shape == () and (params, size) == (1, 7)
    assert dtype.startswith('Q4_NEW') and len(dtype) < 50
    assert head.metadata == {'n': '5', 'list': '[1, {"a": null}]', 'bad ?': 'half ?'}
    assert not head.too_long and si.parse_header(header.encode(), data_size=6).too_long
    assert si.parse_header(b'{"__metadata__": [1]}').metadata == {'__metadata__': '[1]'}


def test_a_value_is_indented_only_as_far_as_it_is_shown():
    deep = '[' * 500 + ']' * 500
    nested = '[' + ','.join([deep] * 1000) + ']'  # indented this is half a gigabyte
    shown, is_json = si.readable(nested, 10_000)
    assert is_json and len(shown) == 10_000
    assert si.readable('{"a": [1]}', 100) == ('{\n  "a": [\n    1\n  ]\n}', True)
    assert si.readable('{broken', 100) == ('{broken', False)
    assert si.readable('x' * 500, 100) == ('x' * 100, False)
    assert si.readable('[' * 100_000, 100) == ('[' * 100, False)


def test_search_and_order():
    names = ['layers.10.w', 'layers.2.w', 'layers.2.bias', 'x' + '1' * 100_000]
    s = si.Summary(tensors=[si.Tensor(n, 'F32', (1,), 1, 4) for n in names]).finish()
    assert [t.name[:13] for t in s.tensors][:3] == ['layers.2.bias', 'layers.2.w', 'layers.10.w']
    assert si.search(s.tensors, 'LAYERS  w', 10)[0] == 2
    assert si.search(s.tensors, 'f32', 2)[0] == 4 and len(si.search(s.tensors, 'f32', 2)[1]) == 2
    assert si.search(s.tensors, '', 3) == (4, s.tensors[:3])


def test_counts_are_named_the_usual_way():
    assert [tensors.short_count(n) for n in (0, 999, 1000, 999_999, 137_022_720, 7_615_616_512, 684_531_386_000)] == [
        '0', '999', '1 K', '1 M', '137 M', '7.62 B', '685 B']


# ---------------------------------------------------------------- models split over several files

def test_names_of_parts_and_indexes():
    assert si.is_part(part(1)) and si.is_part('sub/quantized_model-00004-of-00004.safetensors')
    for name in ('model.safetensors', part(3), part(1, 1), 'a-of-b.safetensors'):
        assert not si.is_part(name)
    assert si.is_index('model.safetensors.index.json') and si.is_index('d/x.safetensors.index.fp16.json')
    assert not si.is_index('config.json') and not si.is_index('pytorch_model.bin.index.json')
    assert si.index_names('unet/m.fp16-00001-of-00002.safetensors') == [
        'unet/m.fp16.safetensors.index.json', 'unet/m.safetensors.index.fp16.json']


@pytest.mark.parametrize('start', [part(2, 3), 'model.safetensors.index.json'])
def test_the_whole_model_is_added_up_at_one_commit(server, start):
    fake = server({'sub/' + k if '/' not in k else k: v for k, v in model(3).items()})
    fs = RepoStub(fake.url, revision='dev')
    progress: dict = {}
    s = si.read_model(fs, 'sub/' + start, threading.Event(), progress)
    assert (s.parts, s.parts_read, s.missing, s.unread, s.note) == (3, 3, [], [], '')
    assert s.params == 600 and len(s.tensors) == 3 and s.metadata == {'format': 'pt'} and s.complete
    assert progress == {'done': 3, 'total': 3}
    assert fs.asked_sha == 1
    assert all(p.startswith(f'/u/r/resolve/{COMMIT}/sub/') for p in resolved(fake)) and len(resolved(fake)) == 4


def test_a_variant_index_is_found(server):
    parts = [f'm.fp16-{i:05d}-of-00002.safetensors' for i in (1, 2)]
    files = {p: st({f'layers.{i}.weight': ('F32', [1], 4)}) for i, p in enumerate(parts, 1)}
    files['m.safetensors.index.fp16.json'] = index_of(*parts)
    s = read(server(files), parts[0], whole=True)
    assert (s.parts_read, s.note) == (2, '') and s.complete


@pytest.mark.parametrize('other_index', [False, True])
def test_without_its_own_index_the_parts_come_from_the_names(server, other_index):
    files = model(3)
    del files['model.safetensors.index.json']
    if other_index:
        files['model.safetensors.index.json'] = index_of('something-else.safetensors')
    del files[part(2, 3)]
    s = read(server(files), part(1, 3), whole=True)
    assert (s.parts, s.parts_read, s.missing) == (3, 2, [part(2, 3)])
    assert 'file names' in s.note and not s.complete


def test_missing_and_damaged_parts_are_named(server):
    files = model(4)
    del files[part(2, 4)]
    files[part(3, 4)] = b'damaged'
    s = read(server(files), 'model.safetensors.index.json', whole=True)
    assert (s.parts, s.parts_read, s.missing) == (4, 2, [part(2, 4)])
    assert [(p, 'too short' in why) for p, why in s.unread] == [(part(3, 4), True)]
    assert not s.complete and s.params == 500


def test_a_429_stops_asking_and_says_so(server):
    fake = server(model(20), wait=0.05)
    for i in range(1, 21):
        if i > 4:
            fake.status[part(i, 20)] = 429
    s = read(fake, 'model.safetensors.index.json', whole=True)
    assert s.parts_read == 4 and len(s.unread) == 16
    assert {why for _, why in s.unread} == {'Rate limited by the Hub (429). Wait a minute and try again.'}
    assert len(resolved(fake)) <= 1 + 4 + 4


@pytest.mark.parametrize('status', [401, 403])
def test_a_refused_part_stops_asking(server, status):
    fake = server(model(20), wait=0.05)
    for i in range(5, 21):
        fake.status[part(i, 20)] = status
    s = read(fake, 'model.safetensors.index.json', whole=True)
    assert s.parts_read == 4 and len(s.unread) == 16 and len(resolved(fake)) <= 1 + 4 + 4


def test_tensors_of_the_index_that_no_part_has_are_named(server):
    files = model(2)
    files['model.safetensors.index.json'] = json.dumps({'weight_map': {
        'layers.1.weight': part(1), 'layers.2.weight': part(2), 'lost': part(2)}}).encode()
    s = read(server(files), part(1), whole=True)
    assert (s.parts_read, s.absent, s.complete) == (2, ['lost'], False)
    del files[part(1)]  # with a part missing they would only repeat that
    s = read(server(files), part(2), whole=True)
    assert s.missing == [part(1)] and not s.absent


def test_an_index_that_lists_too_few_parts_is_told(server):
    files = {k: v for k, v in model(3).items() if k != part(3, 3)}
    files['model.safetensors.index.json'] = index_of(part(1, 3), part(2, 3))
    s = read(server(files), 'model.safetensors.index.json', whole=True)
    assert 'there are 3, but the index lists 2' in s.odd_count and not s.complete
    assert not si._odd_count([part(1), part(2), 'extra.safetensors', part(1, 1, 'vae')])


def test_parts_named_in_capitals(server):
    files = {f'M-0000{i}-OF-00002.safetensors': SMALL for i in (1, 2)}
    assert read(server(files), 'M-00001-OF-00002.safetensors', whole=True).parts_read == 2


def test_the_training_info_of_the_first_part_is_shown_whatever_comes_first(server):
    files = model(2)
    files[part(1)] = st({'layers.1.weight': ('F32', [1], 4)}, {'epoch': 'one'})
    files[part(2)] = st({'layers.2.weight': ('F32', [1], 4)}, {'epoch': 'two'})
    fake = server(files)
    fake.hold[part(1)] = gate = threading.Event()
    threading.Timer(0.4, gate.set).start()
    assert read(fake, part(2), whole=True).metadata == {'epoch': 'one'}


def test_very_much_training_info_is_cut_and_told(server, monkeypatch):
    monkeypatch.setattr(si, 'MAX_FIELDS', 3)
    one = read(server({'x.safetensors': st({}, {f'k{i}': 'v' for i in range(4)})}))
    assert len(one.metadata) == 3 and one.more_fields
    files = model(2)
    for i in (1, 2):
        files[part(i)] = st({f'layers.{i}.weight': ('F32', [1], 4)}, {f'{i}{k}': 'v' for k in 'ab'})
    both = read(server(files), part(1), whole=True)
    assert len(both.metadata) == 3 and both.more_fields
    monkeypatch.setattr(si, 'MAX_FIELDS', 4)
    assert not read(server(files), part(1), whole=True).more_fields


def test_a_private_repo_file_in_a_folder_named_buckets(server):
    fake = server({'buckets/x.safetensors': SMALL})
    fake.status['buckets/x.safetensors'] = 401
    with pytest.raises(Exception) as e:
        read(fake, 'buckets/x.safetensors')
    assert not isinstance(e.value, hf_errors.BucketNotFoundError)
    with pytest.raises(hf_errors.BucketNotFoundError):
        read(fake, 'buckets/x.safetensors', kind='bucket')


def test_large_headers_and_an_enormous_index_are_not_read(server, monkeypatch):
    fake = server(model(4))
    monkeypatch.setattr(si, 'MAX_TOTAL_HEADER', 200)
    lengths, add = [], si.Summary.add
    monkeypatch.setattr(si.Summary, 'add', lambda self, header: (lengths.append(header.length), add(self, header))[1])
    s = read(fake, 'model.safetensors.index.json', whole=True)
    assert 0 < s.parts_read < 4 and s.parts_read + len(s.unread) == 4
    assert len(lengths) == s.parts_read and sum(lengths) <= 200
    monkeypatch.setattr(si, 'MAX_INDEX', 50)
    with pytest.raises(si.HeaderError, match='larger than 25 MB'):
        read(fake, 'model.safetensors.index.json', whole=True)


def test_a_file_that_changes_between_the_two_requests(server):
    data = st({'w': ('F32', [2], 4)}, {'long': 'x' * 300_000})
    fake = server({'x.safetensors': data})
    real, calls = si._get, []

    def get(*a):
        if calls:
            fake.files[REPO]['x.safetensors'] = data + b'more'
        calls.append(1)
        return real(*a)
    with pytest.MonkeyPatch.context() as m, pytest.raises(si.HeaderError, match='changed while'):
        m.setattr(si, '_get', get)
        read(fake)


def test_no_part_readable_is_an_error_not_a_total_of_nothing(server):
    fake = server({'model.safetensors.index.json': index_of(part(1), part(2))})
    with pytest.raises(si.HeaderError, match='None of the parts'):
        read(fake, 'model.safetensors.index.json', whole=True)


def test_at_most_four_parts_at_a_time(server):
    fake = server(model(12), wait=0.1)
    assert read(fake, 'model.safetensors.index.json', whole=True).parts_read == 12
    assert fake.most == 4


def test_headers_too_large_together_are_not_added_up(server, monkeypatch):
    monkeypatch.setattr(si, 'MAX_TOTAL_TENSORS', 3)
    s = read(server(model(8)), 'model.safetensors.index.json', whole=True)
    assert s.parts_read == 3 and len(s.tensors) == 3 and not s.complete
    assert {why for _, why in s.unread} == {"The model's headers are too large to add up."}


@pytest.mark.parametrize('name', ['../x.safetensors', 'a/../../x.safetensors', '/etc/x.safetensors',
                                  'a\\x.safetensors', 'C:/x.safetensors', './x.safetensors', 'a//x.safetensors',
                                  'weights.bin', '', 7])
def test_an_index_cannot_name_files_outside_its_folder(server, name):
    fake = server({'sub/model.safetensors.index.json': json.dumps({'weight_map': {'a': name}}).encode()})
    with pytest.raises(si.HeaderError):
        read(fake, 'sub/model.safetensors.index.json', whole=True)
    assert len(resolved(fake)) == 1  # only the index itself was read


@pytest.mark.parametrize('content', [b'nonsense', b'[]', b'{"weight_map": []}', b'{"weight_map": {}}',
                                     b'{"weight_map": {"a": {}}}', b'[' * 100_000])
def test_a_damaged_index_is_an_error(server, content):
    with pytest.raises(si.HeaderError):
        read(server({'model.safetensors.index.json': content}), 'model.safetensors.index.json', whole=True)


def test_too_many_parts(server):
    fake = server({'model.safetensors.index.json': index_of(*(part(i, 2000) for i in range(1, 1102))),
                   part(1, 99999): SMALL})
    for path in ('model.safetensors.index.json', part(1, 99999)):
        with pytest.raises(si.HeaderError, match='not added up'):
            read(fake, path, whole=True)
    assert len(resolved(fake)) <= 3


def test_closing_stops_the_remaining_parts(server):
    fake = server(model(20))
    for i in range(1, 21):
        fake.hold[part(i, 20)] = gate = threading.Event()
    cancel, out = threading.Event(), []

    def run():
        try:
            si.read_model(RepoStub(fake.url), 'model.safetensors.index.json', cancel, {})
        except si.Cancelled:
            out.append('cancelled')
    thread = threading.Thread(target=run)
    thread.start()
    assert fake.held.wait(10)
    for _ in range(200):
        if len(fake.ranges) == 5:
            break
        threading.Event().wait(0.02)
    cancel.set()
    for gate in fake.hold.values():
        gate.set()
    thread.join(20)
    assert out == ['cancelled'] and len(fake.ranges) == 5  # the index and the four that were on their way


# ---------------------------------------------------------------- the dialog

class Inside(Browse):
    """The file browser on a fake listing, whose files are read from a FakeHub over HTTP."""

    def __init__(self, monkeypatch, server, files: dict[str, bytes], look: str = 'old', wait: float = 0.0) -> None:
        config.get().ui = look
        self.hub = server(files, wait)
        entries = [hub.Entry(p, False, size=len(d), raw=True) for p, d in files.items()]
        super().__init__(monkeypatch, entries, files={p: d for p, d in files.items() if p.endswith('.json')})
        self.fs.api = HfApi(endpoint=self.hub.url, token=False)
        self.copied: list[str] = []
        monkeypatch.setattr(ui.clipboard, 'write', self.copied.append)

    async def click(self, path: str, settle: bool = True) -> None:
        with own_slot(self.table):
            await self.handler(self.table, 'open_entry')(event(self.table, next(r for r in self.rows()
                                                                                if r['path'] == path)))
        if settle:
            await self.settle()

    def texts(self) -> list[str]:
        return [e.text for e in self.find(ui.label) if not e.is_deleted]

    async def change(self, element, value) -> None:
        """Set a value as the browser does, and wait for the async handler (a test client has no loop for it)."""
        handlers, element._change_handlers = element._change_handlers, []
        try:
            with own_slot(element):
                element.set_value(value)
                for handler, _ in handlers:
                    await handler(events.ValueChangeEventArguments(sender=element, client=self.client, value=value,
                                                                   previous_value=None))
        finally:
            element._change_handlers = handlers

    def in_dialog(self, dialog: int, text: str) -> ui.button:
        return next(e for e in self.dialogs()[dialog].descendants() if isinstance(e, ui.button) and e.text == text)

    def whole_button(self) -> ui.button | None:
        return next(iter(self.find(ui.button, lambda b: b.props.get('aria-label') == 'Whole model')), None)

    def tensor_table(self) -> ui.table:
        return next(t for t in self.find(ui.table) if t.columns[0]['name'] == 'name' and len(t.columns) == 4)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_clicking_a_safetensors_file_shows_what_is_inside(monkeypatch, server, look):
    long = json.dumps({'tags': {f'tag{i}': i for i in range(100)}})
    files = {'lora.safetensors': st({f'w.{i}': ('F32', [2, 2], 4) for i in range(1200)},
                                    {'ss_tag_frequency': long, 'ss_epoch': '3', '<b>x</b>': '<script>1</script>'})}
    page = Inside(monkeypatch, server, files, look)

    async def main():
        await page.open_browser()
        assert page.rows()[0]['previewable']  # the eye button
        await page.click('lora.safetensors')
        texts = page.texts()
        for expected in ('Precision', 'Training info', 'Tensors', '4.8 K', '4,800', '1,200', '<b>x</b>',
                         '<script>1</script>',
                         'Showing the first 1,000 of 1,200 tensor(s). Search to narrow the list.'):
            assert expected in texts, expected
        assert f'{long[:200]}... ({len(long):,} characters)' in texts
        inside = list(page.dialogs()[0].descendants())  # names and values from the file are only ever plain text
        assert not [e for e in inside if isinstance(e, (ui.html, ui.markdown, ui.toggle))]
        table = page.tensor_table()
        assert len(table.rows) == 1000 and table.rows[2] == {'id': 2, 'name': 'w.2', 'dtype': 'F32',
                                                             'shape': '[2, 2]', 'size': '16 B'}
        types = next(t for t in page.find(ui.table) if t.columns[0]['name'] == 'dtype')
        assert types.rows == [{'id': 0, 'dtype': 'F32', 'params': '4,800', 'share': '100.0%', 'size': '18.8 KB',
                               'tensors': '1,200'}]
        search = next(i for i in page.find(ui.input) if 'Search tensors' in (i.props.get('placeholder') or ''))
        await page.change(search, 'w.11')  # 11, 110-119, 1100-1199
        assert len(table.rows) == 111 and '111 tensor(s) match' in page.texts()

        def labelled(text):
            return page.find(ui.button, lambda b: b.props.get('aria-label') == text)[0]
        await page.press(labelled('Copy ss_tag_frequency'))
        assert page.copied == [long]
        await page.press(labelled('Show ss_tag_frequency'))
        editor = page.find(ui.codemirror)[0]
        assert editor.value == json.dumps(json.loads(long), indent=2)
        assert len(page.dialogs()) == 2
    asyncio.run(main())


def test_a_long_value_is_cut_in_the_view_and_copied_whole(monkeypatch, server):
    monkeypatch.setattr(tensors, 'VIEW_VALUE', 500)
    page = Inside(monkeypatch, server, {'x.safetensors': st({'w': ('F32', [1], 4)}, {'notes': 'n' * 5000})})

    async def main():
        await page.open_browser()
        await page.click('x.safetensors')
        await page.press(page.button('Show'))
        assert page.find(ui.codemirror)[0].value == 'n' * 500
        assert 'Showing the start of 5,000 characters. Copy takes all of it.' in page.texts()
        await page.press(page.in_dialog(-1, 'Copy'))
        assert page.copied == ['n' * 5000]
    asyncio.run(main())


@pytest.mark.parametrize('look', ['old', 'new'])
def test_the_whole_model_of_a_part(monkeypatch, server, look):
    files = model(3)
    del files[part(2, 3)]
    page = Inside(monkeypatch, server, files, look)

    async def main():
        await page.open_browser()
        await page.click(part(1, 3))
        assert 'This file is one part of a model.' in page.texts()
        assert '100' in page.texts() and 'Parts read' not in page.texts()
        toggle = page.find(ui.toggle)[0]
        await page.change(toggle, 'whole')
        texts = page.texts()
        assert '2 of 3' in texts and 'Parameters (parts read only)' in texts and '1 part(s) missing:' in texts
        assert any(t.startswith('Not the whole model: only 2 of 3') for t in texts)
        before = len(page.hub.requests)
        await page.change(toggle, 'file')
        assert '2 of 3' not in page.texts()
        await page.change(toggle, 'whole')
        assert len(page.hub.requests) == before and '2 of 3' in page.texts()  # kept, not read again
    asyncio.run(main())


@pytest.mark.parametrize('look', ['old', 'new'])
def test_a_part_that_could_not_be_read_and_a_cut_file_are_told(monkeypatch, server, look):
    files = model(3)
    files[part(1, 3)] = b'damaged'
    files[part(2, 3)] = st({'layers.2.weight': ('F32', [500], 4)}, data=False)
    page = Inside(monkeypatch, server, files, look)

    async def main():
        await page.open_browser()
        await page.click(part(3, 3))
        await page.change(page.find(ui.toggle)[0], 'whole')
        texts = page.texts()
        assert '1 part(s) could not be read:' in texts
        assert 'The tensors need more room than the file has: it is probably cut short or damaged.' in texts
    asyncio.run(main())


@pytest.mark.parametrize('look', ['old', 'new'])
def test_a_total_that_may_leave_some_out_does_not_look_complete(monkeypatch, server, look):
    files = model(3)
    files['model.safetensors.index.json'] = json.dumps({'weight_map': {
        'gone ' + 'x' * 5000: part(2, 3), 'layers.3.weight': part(3, 3)}}).encode()
    page = Inside(monkeypatch, server, files, look)

    async def main():
        await page.open_browser()
        await page.click(part(3, 3))
        await page.change(page.find(ui.toggle)[0], 'whole')
        texts = page.texts()
        assert 'Parameters (not complete)' in texts and '2 of 2' in texts
        assert any('say that there are 3, but the index lists 2' in t for t in texts)
        assert any(t.startswith('1 tensor(s) of the index are in none of the parts') for t in texts)
        assert max(len(t) for t in texts) < 1000
    asyncio.run(main())


@pytest.mark.parametrize('look', ['old', 'new'])
def test_an_index_file_offers_the_whole_model(monkeypatch, server, look):
    page = Inside(monkeypatch, server, model(2), look)

    async def main():
        await page.open_browser()
        await page.click('model.safetensors.index.json')
        assert page.find(ui.codemirror)  # the file itself, as before
        await page.press(page.whole_button())
        await page.settle()
        assert '2 of 2' in page.texts() and '300' in page.texts()
        assert not any('Not the whole' in t for t in page.texts())
    asyncio.run(main())


def test_an_index_too_large_for_the_text_preview_opens_the_whole_model(monkeypatch, server):
    monkeypatch.setattr(browser, 'PREVIEW_LIMIT', 20)
    page = Inside(monkeypatch, server, model(2))

    async def main():
        await page.open_browser()
        await page.click('model.safetensors.index.json')
        assert '2 of 2' in page.texts() and not page.find(ui.codemirror)
    asyncio.run(main())


def test_no_whole_model_button_on_other_json(monkeypatch, server):
    page = Inside(monkeypatch, server, {'config.json': b'{}'})

    async def main():
        await page.open_browser()
        await page.click('config.json')
        assert page.find(ui.codemirror) and page.whole_button() is None
    asyncio.run(main())


def test_an_error_is_shown_in_the_dialog(monkeypatch, server):
    page = Inside(monkeypatch, server, {'x.safetensors': b'not one at all, but long enough'})

    async def main():
        await page.open_browser()
        await page.click('x.safetensors')
        assert any('not a safetensors file' in t for t in page.texts())
    asyncio.run(main())


@pytest.mark.parametrize('how', ['close', 'tab'])
def test_closing_the_dialog_stops_reading_and_leaves_nothing(monkeypatch, server, how):
    monkeypatch.setattr(tensors, '_running', set())  # not the dialogs other tests left open
    page = Inside(monkeypatch, server, model(20))
    for i in range(1, 21):
        page.hub.hold[part(i, 20)] = threading.Event()

    async def main():
        await page.open_browser()
        await page.click('model.safetensors.index.json', settle=False)  # the text preview of the index
        await page.press(page.whole_button())
        loading = asyncio.ensure_future(page.settle())
        for _ in range(300):
            if len(page.hub.ranges) >= 5:
                break
            await asyncio.sleep(0.02)
        for tick in page.repeating:
            if 'render' in tick.__qualname__:  # the dialog's progress line
                tick()
        assert 'Reading part headers: 0 of 20' in page.texts()
        dialog = next(d for d in page.dialogs()
                      if any(getattr(e, 'text', '') == 'model.safetensors.index.json' for e in d.descendants())
                      and not any(isinstance(e, ui.codemirror) for e in d.descendants()))
        asked = len(page.hub.ranges)
        assert len(tensors._running) == 1
        with page.client:
            if how == 'close':
                dialog.close()
            else:
                page.client.delete()
        for gate in page.hub.hold.values():
            gate.set()
        if how == 'close':
            await page.send(dialog, 'hide')
        await loading
        await asyncio.sleep(0.3)
        assert len(page.hub.ranges) == asked, 'parts were still asked for after the dialog was closed'
        assert not tensors._running
        if how == 'close':
            await page.settle()
            assert dialog.is_deleted
    asyncio.run(main())


def test_other_weight_files_still_have_no_preview(monkeypatch, server):
    page = Inside(monkeypatch, server, {'a.bin': b'x' * 10, 'b.SAFETENSORS': SMALL})

    async def main():
        await page.open_browser()
        assert [r['previewable'] for r in page.rows()] == [False, True]
        await page.click('a.bin')
        assert any('No preview for this file type' in t for t in page.texts()) and not page.hub.ranges
        assert browser.safetensors_info.is_index('A.SafeTensors.Index.JSON')
    asyncio.run(main())


def test_the_dialog_still_offers_the_download(monkeypatch, server):
    started: list[str] = []

    async def fits(*args):
        return True, 0, ''
    monkeypatch.setattr(browser, 'check_room', fits)
    monkeypatch.setattr(browser, 'run_download', lambda client, room, title, work, **kw: started.append(title))
    page = Inside(monkeypatch, server, {'x.safetensors': SMALL})

    async def main():
        await page.open_browser()
        await page.click('x.safetensors')
        await page.press(next(b for b in page.dialogs()[0].descendants()
                              if isinstance(b, ui.button) and b.props.get('aria-label') == 'Download'))
        assert started == ['Download x.safetensors']
    asyncio.run(main())
