import struct

import pytest

from rulz_model_library import headers
from rulz_model_library.headers import HeaderError, classify, read_gguf, read_safetensors


def test_safetensors_reads_metadata_and_tensors(tmp_path, make_st):
    p = make_st(tmp_path / 'a.safetensors', {'x.lora_A.weight': ('F16', [4, 8])},
                {'ss_base_model_version': 'flux2_klein_9b', 'ss_long': 'y' * 2000})
    h = read_safetensors(p)
    assert h['tensors']['x.lora_A.weight'] == {'dtype': 'F16', 'shape': [4, 8]}
    assert h['metadata']['ss_base_model_version'] == 'flux2_klein_9b'
    assert len(h['metadata']['ss_long']) < 600  # trimmed


def test_safetensors_refuses_bad_headers(tmp_path, make_st):
    with pytest.raises(HeaderError, match='100 MB'):
        read_safetensors(make_st(tmp_path / 'big.safetensors', header_len=200 * 1024 * 1024))
    with pytest.raises(HeaderError, match='past the end'):
        read_safetensors(make_st(tmp_path / 'past.safetensors', header_len=5000))
    with pytest.raises(HeaderError, match='cut off'):
        read_safetensors(make_st(tmp_path / 'cut.safetensors', cut=5))
    tiny = tmp_path / 'tiny.safetensors'
    tiny.write_bytes(b'abc')
    with pytest.raises(HeaderError):
        read_safetensors(tiny)
    junk = tmp_path / 'junk.safetensors'
    junk.write_bytes(struct.pack('<Q', 4) + b'nope')
    with pytest.raises(HeaderError, match='JSON'):
        read_safetensors(junk)
    with pytest.raises(HeaderError, match='cannot read'):
        read_safetensors(tmp_path / 'missing.safetensors')


def test_gguf_reads_general_keys_and_skips_big_arrays(tmp_path, make_gguf):
    p = make_gguf(tmp_path / 'm.gguf', {'general.name': 'Tiny', 'llama.context_length': 4096}, tensor_count=7,
                  big_array=True)
    h = read_gguf(p)
    assert h['tensor_count'] == 7
    assert h['metadata']['general.name'] == 'Tiny'
    assert h['metadata']['llama.context_length'] == 4096
    assert 'tokenizer.scores' not in h['metadata'] and 'tokenizer.tokens' not in h['metadata']


def test_gguf_refuses_bad_files(tmp_path, make_gguf):
    bad = tmp_path / 'x.gguf'
    bad.write_bytes(b'NOPE' + bytes(40))
    with pytest.raises(HeaderError, match='magic'):
        read_gguf(bad)
    with pytest.raises(HeaderError, match='version'):
        read_gguf(make_gguf(tmp_path / 'v1.gguf', version=1))
    short = tmp_path / 'short.gguf'
    short.write_bytes(b'GGUF' + struct.pack('<I', 3))
    with pytest.raises(HeaderError):
        read_gguf(short)


def test_gguf_budget_stops_without_error(tmp_path, make_gguf, monkeypatch):
    monkeypatch.setattr(headers, 'GGUF_BUDGET', 60)
    p = make_gguf(tmp_path / 'm.gguf', {'general.name': 'Tiny', 'a.b': 'x' * 100, 'general.architecture': 'llama'})
    h = read_gguf(p)
    assert h['metadata']['general.name'] == 'Tiny'
    assert 'general.architecture' not in h['metadata']


def test_classify_folder_first(tmp_path, make_st):
    lora = headers.compact(read_safetensors(make_st(tmp_path / 'l.safetensors', {'a.lora_down.weight': ('F32', [1])})),
                           'safetensors')
    assert classify('loras/x.safetensors', 'safetensors', lora)[0] == 'lora'
    assert classify('checkpoints/x.safetensors', 'safetensors', lora)[0] == 'checkpoint'  # the folder wins
    for folder, kind in [('diffusion_models', 'diffusion_model'), ('unet', 'diffusion_model'), ('vae', 'vae'),
                         ('text_encoders', 'text_encoder'), ('clip', 'text_encoder'), ('clip_vision', 'clip_vision'),
                         ('controlnet', 'controlnet'), ('upscale_models', 'upscaler'),
                         ('embeddings', 'embedding'), ('LLM', 'llm')]:
        assert classify('%s/sub/x.safetensors' % folder, 'safetensors', None)[0] == kind


def test_classify_by_tensors_and_format(tmp_path, make_st):
    def h(tensors, meta=None):
        return read_safetensors(make_st(tmp_path / 'f.safetensors', tensors, meta))

    assert classify('job/out.safetensors', 'safetensors', h({'blocks.0.lokr_w1': ('F32', [1])}))[0] == 'lora'
    assert classify('job/out.safetensors', 'safetensors', h({'blocks.0.oft_blocks': ('F32', [1])}))[0] == 'lora'
    assert classify('o.safetensors', 'safetensors', h({'w': ('F32', [1])}, {'ss_seed': '1'}))[0] == 'lora'
    assert classify('o.safetensors', 'safetensors',
                    h({'decoder.conv.weight': ('F32', [1]), 'encoder.conv.weight': ('F32', [1])}))[0] == 'vae'
    assert classify('o.safetensors', 'safetensors',
                    h({'decoder.conv.weight': ('F32', [1]), 'other': ('F32', [1])}))[0] == 'other'
    assert classify('o.gguf', 'gguf', {'metadata': {}})[0] == 'llm'
    assert classify('x.ckpt', 'ckpt', None)[0] == 'other'
    # the compact form (what the agent sends) classifies the same
    assert classify('o.safetensors', 'safetensors',
                    headers.compact(h({'a.lora_up.weight': ('F32', [1])}), 'safetensors'))[0] == 'lora'


def test_classify_base_model_precedence():
    meta = {'ss_base_model_version': 'sdxl_base_v1-0', 'modelspec.architecture': 'x', 'general.name': 'g'}
    assert classify('a.safetensors', 'safetensors', {'metadata': meta})[1] == 'sdxl_base_v1-0'
    assert classify('a.safetensors', 'safetensors', {'metadata': {'ss_base_model': 'org/m'}})[1] == 'org/m'
    assert classify('a.safetensors', 'safetensors', {'metadata': {'modelspec.architecture': 'flux-1'}})[1] == 'flux-1'
    assert classify('a.gguf', 'gguf', {'metadata': {'general.name': 'N', 'general.architecture': 'llama'}})[1] == 'N'
    assert classify('a.gguf', 'gguf', {'metadata': {'general.architecture': 'llama'}})[1] == 'llama'
    assert classify('a.safetensors', 'safetensors', {'metadata': {}})[1] == ''


def test_inspect_file(tmp_path, make_st):
    ok = make_st(tmp_path / 'ok.safetensors')
    h, err = headers.inspect_file(str(ok), 'safetensors', ok.stat().st_size)
    assert err == '' and h['tensor_count'] == 1 and h['sig']
    cut = make_st(tmp_path / 'cut.safetensors', cut=3)
    assert headers.inspect_file(str(cut), 'safetensors', cut.stat().st_size)[1]
    empty = tmp_path / 'e.safetensors'
    empty.write_bytes(b'')
    assert 'empty' in headers.inspect_file(str(empty), 'safetensors', 0)[1]
    zipish = tmp_path / 'z.ckpt'
    zipish.write_bytes(b'PK\x03\x04' + bytes(100))
    assert headers.inspect_file(str(zipish), 'ckpt', 104)[1] == ''
    bad = tmp_path / 'b.pt'
    bad.write_bytes(b'junk' + bytes(100))
    assert headers.inspect_file(str(bad), 'pt', 104)[1] == ''  # protocol 0/1 pickles start anyhow (audit B13)
    onnx = tmp_path / 'o.onnx'
    onnx.write_bytes(b'x' * 10)
    assert headers.inspect_file(str(onnx), 'onnx', 10) == (None, '')


def test_signature_differs_with_header_content(tmp_path, make_st):
    a = headers.compact(read_safetensors(make_st(tmp_path / 'a.safetensors', metadata={'ss_seed': '1'})), 'safetensors')
    b = headers.compact(read_safetensors(make_st(tmp_path / 'b.safetensors', metadata={'ss_seed': '2'})), 'safetensors')
    c = headers.compact(read_safetensors(make_st(tmp_path / 'c.safetensors', metadata={'ss_seed': '1'})), 'safetensors')
    assert a['sig'] != b['sig'] and a['sig'] == c['sig']


def test_iter_model_files_rules(tmp_path):
    root = tmp_path / 'models'
    big = b'x' * (1024 * 1024 + 1)
    for rel, data in {
        'loras/a.safetensors': b'x', 'loras/.hidden/b.safetensors': b'x', '.git/c.safetensors': b'x',
        '__pycache__/d.safetensors': b'x', 'node_modules/e.safetensors': b'x', '.venv-x/f.safetensors': b'x',
        '.rulz-model-trash/g.safetensors': b'x', 'k/small.bin': b'x', 'k/small.pt': b'x', 'k/big.bin': big,
        'k/notes.txt': b'x', 'k/m.GGUF': b'x', 'k/o.onnx': b'x', '_crops/h.safetensors': b'x',
    }.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    names = sorted(i['path'][len(str(root)) + 1:].replace('\\', '/') for i in headers.iter_model_files(str(root)))
    assert names == ['_crops/h.safetensors', 'k/big.bin', 'k/m.GGUF', 'k/o.onnx', 'loras/.hidden/b.safetensors',
                     'loras/a.safetensors']
    names = sorted(i['path'][len(str(root)) + 1:].replace('\\', '/')
                   for i in headers.iter_model_files(str(root), 'trainer'))
    assert '_crops/h.safetensors' not in names


def test_iter_hf_cache_lists_only_snapshots(tmp_path):
    root = tmp_path / 'hub'
    repo = root / 'models--org--name'
    (repo / 'blobs').mkdir(parents=True)
    (repo / 'blobs' / ('ab' * 32)).write_bytes(b'data')
    snap = repo / 'snapshots' / 'rev1'
    snap.mkdir(parents=True)
    (snap / 'model.safetensors').write_bytes(b'real')
    (repo / 'refs.safetensors').write_bytes(b'x')  # outside snapshots/
    items = list(headers.iter_model_files(str(root), 'hf_cache'))
    assert [i['path'].replace('\\', '/').split('/')[-1] for i in items] == ['model.safetensors']


def test_symlinks_are_marked(tmp_path):
    real = tmp_path / 'real.safetensors'
    real.write_bytes(b'x' * 10)
    link = tmp_path / 'sub' / 'link.safetensors'
    link.parent.mkdir()
    try:
        link.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks not allowed here')
    got = {i['path']: i for i in headers.iter_model_files(str(tmp_path))}
    item = got[str(link)]
    assert item['is_link'] and item['real_path'] == str(real.resolve())
    assert not got[str(real)]['is_link']
    (tmp_path / 'broken.safetensors').symlink_to(tmp_path / 'nowhere')
    got = {i['path']: i for i in headers.iter_model_files(str(tmp_path))}
    assert got[str(tmp_path / 'broken.safetensors')]['error'] == headers.BROKEN_LINK


def test_gguf_cut_off_skips_are_refused(tmp_path):
    """Seeking past the end of a file succeeds, so a skipped array or string must be checked against the size."""
    head = b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 1, 1)
    # a float array of 1000 items whose data is missing
    arr = tmp_path / 'array.gguf'
    arr.write_bytes(head + struct.pack('<Q', 3) + b'a.b' + struct.pack('<IIQ', 9, 6, 1000) + b'\x00' * 40)
    with pytest.raises(HeaderError, match='cut off'):
        read_gguf(arr)
    # a string that claims a million bytes but ends after 600
    text = tmp_path / 'string.gguf'
    text.write_bytes(head + struct.pack('<Q', 3) + b'a.b' + struct.pack('<IQ', 8, 1000000) + b'x' * 600)
    with pytest.raises(HeaderError, match='cut off'):
        read_gguf(text)
    # an array of strings whose last string is cut off
    strs = tmp_path / 'strings.gguf'
    body = struct.pack('<IIQ', 9, 8, 100) + (struct.pack('<Q', 5) + b'hello') * 3 + struct.pack('<Q', 999) + b'xy'
    strs.write_bytes(head + struct.pack('<Q', 3) + b'a.b' + body)
    with pytest.raises(HeaderError, match='cut off'):
        read_gguf(strs)


def test_gguf_complete_skips_still_pass(tmp_path, make_gguf):
    p = make_gguf(tmp_path / 'ok.gguf', {'general.name': 'Tiny'}, big_array=True)
    assert read_gguf(p)['metadata']['general.name'] == 'Tiny'
