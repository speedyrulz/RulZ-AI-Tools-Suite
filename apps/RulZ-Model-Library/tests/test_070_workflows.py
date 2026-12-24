"""0.7.0, workflows.py (pure): reading UI, API and PNG workflows, the limits, matching names to model files with the
case and directory rules, the links shown for a missing model, scanning a folder, and the WSL agent's workflows command."""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import zlib

import pytest

from rulz_model_library import headers, wsl_agent, workflows

EXT = ('.safetensors', '.sft', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.onnx')


def ui_wf(*nodes, subgraphs=None):
    data = {'nodes': list(nodes), 'links': []}
    if subgraphs is not None:
        data['definitions'] = {'subgraphs': [{'id': 'sg-%d' % i, 'nodes': list(n)} for i, n in enumerate(subgraphs)]}
    return json.dumps(data).encode()


def node(ntype, values=None, models=None):
    n = {'id': 1, 'type': ntype, 'widgets_values': values if values is not None else []}
    if models is not None:
        n['properties'] = {'models': models}
    return n


def names(parsed):
    return [r['name'] for r in parsed['refs']]


# ---------------------------------------------------------------- UI format

def test_ui_format_reads_widget_values_node_types_and_directory_hints():
    data = ui_wf(node('CheckpointLoaderSimple', ['sdxl.safetensors']), node('LoraLoader', ['flux/x.safetensors', 0.8, 1]),
                 node('KSampler', [1, 'fixed', 20, 'euler']), node('SomeCustomNode', ['thing.bin']),
                 node('VAELoader', ['ae.sft']), node('UNETLoader', ['f.gguf', 'default']))
    out = workflows.parse(data, 'a.json')
    assert out['kind'] == 'ui' and out['error'] == ''
    got = {r['name']: (r['node'], r['directory']) for r in out['refs']}
    assert got == {'sdxl.safetensors': ('CheckpointLoaderSimple', 'checkpoints'),
                   'flux/x.safetensors': ('LoraLoader', 'loras'), 'thing.bin': ('SomeCustomNode', ''),
                   'ae.sft': ('VAELoader', 'vae'), 'f.gguf': ('UNETLoader', 'diffusion_models')}


def test_every_model_extension_counts_in_any_case_and_other_strings_do_not():
    values = ['a' + e for e in EXT] + ['B.SAFETENSORS', 'c.Ckpt', 'notes.txt', 'model.safetensors.json', 'plain', '']
    out = workflows.parse(ui_wf(node('X', values)), 'a.json')
    assert sorted(names(out)) == sorted(['a' + e for e in EXT] + ['B.SAFETENSORS', 'c.Ckpt'])


def test_widget_values_may_be_a_dict_and_non_strings_are_skipped():
    out = workflows.parse(ui_wf(node('LoraLoader', {'lora_name': 'd.safetensors', 'strength': 0.5, 'x': None,
                                                    'y': ['no.safetensors']})), 'a.json')
    assert names(out) == ['d.safetensors']


def test_subgraph_definitions_are_read_and_muted_or_bypassed_nodes_count():
    muted = node('LoraLoader', ['muted.safetensors'])
    muted['mode'] = 2
    bypassed = node('LoraLoader', ['bypassed.safetensors'])
    bypassed['mode'] = 4
    inst = node('0f9c1d2e-aaaa-bbbb-cccc-1234567890ab', [])
    data = ui_wf(muted, bypassed, inst, subgraphs=[[node('CheckpointLoaderSimple', ['inside.safetensors'])],
                                                    [node('VAELoader', ['inside2.safetensors'])]])
    out = workflows.parse(data, 'a.json')
    assert sorted(names(out)) == ['bypassed.safetensors', 'inside.safetensors', 'inside2.safetensors',
                                  'muted.safetensors']


def test_properties_models_are_refs_with_their_directory_and_url():
    n = node('LoraLoader', ['x.safetensors'], models=[
        {'name': 'x.safetensors', 'directory': 'loras', 'url': 'https://huggingface.co/a/b/resolve/main/x.safetensors'},
        {'name': 'y.safetensors', 'directory': 'vae', 'url': 'https://example.com/y'}, {'directory': 'vae'}, 'junk'])
    out = workflows.parse(ui_wf(n), 'a.json')
    by = {r['name']: r for r in out['refs']}
    assert set(by) == {'x.safetensors', 'y.safetensors'}
    assert by['x.safetensors']['directory'] == 'loras' and by['x.safetensors']['url'].startswith('https://huggingface')
    assert by['y.safetensors']['directory'] == 'vae'
    assert out['refs'][0]['node'] == 'LoraLoader'


def test_duplicate_refs_are_listed_once():
    n1 = node('LoraLoader', ['x.safetensors'], models=[{'name': 'x.safetensors', 'directory': 'loras', 'url': 'u'}])
    n2 = node('LoraLoader', ['x.safetensors'])
    n3 = node('Other', ['x.safetensors'])
    out = workflows.parse(ui_wf(n1, n2, n3), 'a.json')
    # the widget ref (hint loras) and the properties ref are one; a name with no directory is a ref of its own
    assert [(r['name'], r['directory']) for r in out['refs']] == [('x.safetensors', 'loras'), ('x.safetensors', '')]
    assert out['refs'][0]['url'] == 'u'
    # two different directories for one name stay two refs
    n4 = node('X', models=[{'name': 'z.safetensors', 'directory': 'loras'}, {'name': 'z.safetensors', 'directory': 'vae'}])
    out = workflows.parse(ui_wf(n4), 'a.json')
    assert sorted(r['directory'] for r in out['refs']) == ['loras', 'vae']


def test_a_ref_with_no_directory_is_not_folded_into_one_with_a_directory():
    lora = rec('win', 'C:\\m\\models\\loras\\x.safetensors')
    ckpt = rec('win', 'C:\\m\\models\\checkpoints\\x.safetensors')
    wf = ui_wf(node('LoraLoader', ['x.safetensors']), node('SomeCustomNode', ['x.safetensors']))
    refs = workflows.parse(wf, 'a.json')['refs']
    assert [(r['name'], r['directory']) for r in refs] == [('x.safetensors', 'loras'), ('x.safetensors', '')]
    # the other order gives the same two refs
    refs2 = workflows.parse(ui_wf(node('SomeCustomNode', ['x.safetensors']), node('LoraLoader', ['x.safetensors'])),
                            'a.json')['refs']
    assert sorted(r['directory'] for r in refs2) == ['', 'loras']
    rows = [{'name': 'a.json', 'side': 'win', 'path': 'C:\\w\\a.json', 'folder_id': 'wf-1', 'refs': refs}]
    used = workflows.used_by_map(rows, [lora, ckpt])
    assert [m['workflow'] for m in used[ckpt['key']]] == ['a'] and [m['workflow'] for m in used[lora['key']]] == ['a']


def test_a_file_with_200000_distinct_names_is_read_fast_and_stops_at_the_cap():
    import time
    names = ['m%d.safetensors' % i for i in range(200000)]
    for wf in (ui_wf(node('X', names)),
               json.dumps({str(i): {'class_type': 'X', 'inputs': {'a': n}} for i, n in enumerate(names)}).encode(),
               ui_wf(node('X', models=[{'name': n, 'directory': 'loras'} for n in names]))):
        t = time.monotonic()
        out = workflows.parse(wf, 'a.json')
        assert time.monotonic() - t < 2.0
        assert len(out['refs']) == 2000 and '2000' in out['error']


def test_at_most_2000_refs_are_kept():
    out = workflows.parse(ui_wf(node('X', ['m%d.safetensors' % i for i in range(2500)])), 'a.json')
    assert len(out['refs']) == 2000 and '2000' in out['error']


def test_a_workflow_with_no_models_has_no_refs_and_no_error():
    out = workflows.parse(ui_wf(node('KSampler', [1, 2])), 'a.json')
    assert out == {'kind': 'ui', 'refs': [], 'error': ''}


# ---------------------------------------------------------------- API format

def test_api_format_reads_string_inputs_only():
    data = json.dumps({'3': {'class_type': 'KSampler', 'inputs': {'seed': 1, 'model': ['4', 0]}},
                       '4': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'sdxl.safetensors'}},
                       '5': {'class_type': 'LoraLoader', 'inputs': {'lora_name': 'sub\\l.safetensors', 'model': ['4', 0]}},
                       '6': {'class_type': 'Odd', 'inputs': 'bad'}, '7': 'bad'}).encode()
    out = workflows.parse(data, 'a.json')
    assert out['kind'] == 'api' and out['error'] == ''
    assert {r['name']: (r['node'], r['directory']) for r in out['refs']} == {
        'sdxl.safetensors': ('CheckpointLoaderSimple', 'checkpoints'), 'sub\\l.safetensors': ('LoraLoader', 'loras')}


# ---------------------------------------------------------------- PNG

def chunk(ctype: bytes, body: bytes) -> bytes:
    return struct.pack('>I', len(body)) + ctype + body + struct.pack('>I', zlib.crc32(ctype + body) & 0xffffffff)


def png(*chunks, end=True, after=()):
    ihdr = chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
    out = workflows.PNG_SIGNATURE + ihdr + b''.join(chunks)
    if end:
        out += chunk(b'IEND', b'')
    return out + b''.join(after)


def text_chunk(key, text):
    return chunk(b'tEXt', key.encode() + b'\x00' + text.encode('latin-1'))


def ztxt_chunk(key, text):
    return chunk(b'zTXt', key.encode() + b'\x00\x00' + zlib.compress(text.encode()))


def itxt_chunk(key, text, compressed=False):
    body = zlib.compress(text.encode()) if compressed else text.encode()
    return chunk(b'iTXt', key.encode() + b'\x00' + (b'\x01' if compressed else b'\x00') + b'\x00' + b'en\x00' +
                 'Übersetzt'.encode() + b'\x00' + body)


API = json.dumps({'1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': 'p.safetensors'}}})
UI = ui_wf(node('LoraLoader', ['w.safetensors'])).decode()


@pytest.mark.parametrize('make', [text_chunk, ztxt_chunk, itxt_chunk,
                                  lambda k, t: itxt_chunk(k, t, compressed=True)])
def test_png_text_chunks_of_every_kind_are_read(make):
    out = workflows.parse(png(make('workflow', UI)), 'a.png')
    assert out['kind'] == 'png' and names(out) == ['w.safetensors'] and out['error'] == ''
    out = workflows.parse(png(make('prompt', API)), 'a.png')
    assert out['kind'] == 'png' and names(out) == ['p.safetensors']


def test_png_workflow_wins_over_prompt_and_other_keywords_are_ignored():
    out = workflows.parse(png(text_chunk('prompt', API), text_chunk('Software', 'x'), text_chunk('workflow', UI)), 'a.png')
    assert names(out) == ['w.safetensors']


def test_png_is_read_only_up_to_iend_and_a_picture_without_a_workflow_says_so():
    out = workflows.parse(png(text_chunk('Software', 'x'), after=[text_chunk('workflow', UI)]), 'a.png')
    assert out['kind'] == 'png' and out['refs'] == [] and 'no ComfyUI workflow' in out['error']
    cut = png(text_chunk('workflow', UI))[:-40]
    assert workflows.parse(cut, 'a.png')['kind'] == 'png'  # a cut-off file: no crash
    out = workflows.parse(workflows.PNG_SIGNATURE, 'a.png')
    assert out['kind'] == 'png' and out['error']


def test_a_damaged_or_hostile_png_text_chunk_never_raises():
    bad_z = chunk(b'zTXt', b'workflow\x00\x00' + b'not zlib at all')
    assert workflows.parse(png(bad_z), 'a.png')['error']
    bomb = chunk(b'zTXt', b'workflow\x00\x00' + zlib.compress(b' ' * (40 * 1024 * 1024)))
    out = workflows.parse(png(bomb), 'a.png')  # inflates past the limit: not read
    assert out['kind'] == 'png' and out['refs'] == [] and out['error']
    assert workflows.parse(png(text_chunk('workflow', '{not json')), 'a.png')['error']


# ---------------------------------------------------------------- damaged input and limits

def test_damaged_json_is_an_error_not_a_crash():
    for data in (b'{"nodes": [', b'', b'\xff\xfe\x00bad', b'null', b'[1, 2]', b'"text"', b'{}'):
        out = workflows.parse(data, 'a.json')
        assert out['refs'] == [] and out['error'] and out['kind'] == 'unknown', data


def test_a_too_deep_json_gives_an_error():
    deep = b'[' * 200000 + b']' * 200000
    out = workflows.parse(deep, 'a.json')
    assert out['refs'] == [] and 'nested too deeply' in out['error']
    nested = b'{"nodes": ' + b'[' * 100000 + b']' * 100000 + b'}'
    assert 'nested too deeply' in workflows.parse(nested, 'a.json')['error']


def test_a_file_over_32_mb_is_not_read():
    big = b' ' * (32 * 1024 * 1024 + 1)
    out = workflows.parse(big, 'a.json')
    assert out['refs'] == [] and '32 MB' in out['error']
    ok = b'{"nodes": []}' + b' ' * (32 * 1024 * 1024 - 20)
    assert workflows.parse(ok, 'a.json')['error'] == ''  # exactly under the limit is read
    assert workflows.parse('not bytes', 'a.json')['error']  # type: ignore[arg-type]


def test_a_utf8_bom_is_accepted():
    out = workflows.parse(b'\xef\xbb\xbf' + ui_wf(node('LoraLoader', ['a.safetensors'])), 'a.json')
    assert names(out) == ['a.safetensors']


# ---------------------------------------------------------------- matching

def rec(side, path, key=None):
    return {'key': key or '%s:%s' % (side, path), 'side': side, 'path': path,
            'name': path.replace('\\', '/').rsplit('/', 1)[-1]}


def find(records, name, directory=''):
    return workflows.RecordIndex(records).find({'name': name, 'directory': directory})


def test_model_dirs_cover_the_header_folders_and_comfyuis_others():
    assert set(headers.FOLDER_KINDS) <= workflows.MODEL_DIRS
    for d in ('style_models', 'gligen', 'hypernetworks', 'photomaker', 'ipadapter', 'instantid', 'pulid', 'insightface',
              'sams', 'ultralytics', 'model_patches', 'audio_encoders', 'latent_upscale_models', 'vae_approx',
              'diffusers', 'configs'):
        assert d in workflows.MODEL_DIRS


def test_a_bare_name_matches_a_file_directly_under_a_model_folder():
    a = rec('wsl', '/home/u/ComfyUI/models/loras/x.safetensors')
    exact, possible = find([a], 'x.safetensors')
    assert exact == [a] and possible == []


def test_a_name_with_a_subfolder_matches_the_same_subfolder_and_backslashes_count_as_slashes():
    a = rec('wsl', '/m/models/loras/flux/x.safetensors')
    b = rec('wsl', '/m/models/loras/other/x.safetensors')
    for name in ('flux/x.safetensors', 'flux\\x.safetensors', './flux/x.safetensors', '/flux/x.safetensors'):
        exact, possible = find([a, b], name)
        assert exact == [a] and possible == [], name


def test_a_file_in_the_wrong_subfolder_or_outside_a_model_folder_is_only_a_possible_match():
    a = rec('wsl', '/m/models/loras/sub/x.safetensors')  # the ref names it with no subfolder
    c = rec('win', 'C:\\stuff\\x.safetensors')  # not under a model folder
    exact, possible = find([a, c], 'x.safetensors')
    assert exact == [] and sorted(r['key'] for r in possible) == sorted([a['key'], c['key']])
    # a possible match is given only when there is no exact one
    d = rec('win', 'C:\\ComfyUI\\models\\loras\\x.safetensors')
    exact, possible = find([a, c, d], 'x.safetensors')
    assert exact == [d] and possible == []


def test_case_is_ignored_on_windows_files_and_respected_on_wsl_files():
    w = rec('win', 'C:\\ComfyUI\\models\\Loras\\Flux\\X.SafeTensors')
    exact, _ = find([w], 'flux/x.safetensors')
    assert exact == [w]
    l = rec('wsl', '/m/models/loras/Flux/X.safetensors')
    exact, possible = find([l], 'flux/x.safetensors')
    assert exact == [] and possible == []  # case differs: not even the bare name is equal
    exact, possible = find([l], 'Flux/X.safetensors')
    assert exact == [l]
    exact, possible = find([l], 'x.safetensors')
    assert exact == [] and possible == []
    l2 = rec('wsl', '/m/models/Loras/X.safetensors')  # the model folder's own case counts on WSL
    assert find([l2], 'X.safetensors')[0] == []
    assert find([l2], 'X.safetensors')[1] == [l2]


def test_the_directory_hint_must_fit_the_folder_or_one_of_the_same_kind():
    lora = rec('wsl', '/m/models/loras/x.safetensors')
    vae = rec('wsl', '/m/models/vae/x.safetensors')
    assert find([lora, vae], 'x.safetensors', 'loras') == ([lora], [])
    assert find([lora, vae], 'x.safetensors', 'vae') == ([vae], [])
    assert find([lora, vae], 'x.safetensors') == ([lora, vae], [])  # no hint: any model folder
    clip = rec('wsl', '/m/models/clip/t.safetensors')
    te = rec('wsl', '/m/models/text_encoders/t.safetensors')
    assert find([clip], 't.safetensors', 'text_encoders')[0] == [clip]
    assert find([te], 't.safetensors', 'clip')[0] == [te]
    unet = rec('win', 'C:\\m\\models\\unet\\u.safetensors')
    assert find([unet], 'u.safetensors', 'diffusion_models')[0] == [unet]
    assert find([unet], 'u.safetensors', 'loras') == ([], [unet])  # the folder does not fit: only possible


def test_matches_on_both_sides_are_found_and_an_empty_name_matches_nothing():
    w = rec('win', 'C:\\ComfyUI\\models\\vae\\ae.safetensors')
    l = rec('wsl', '/m/models/vae/ae.safetensors')
    assert find([w, l], 'ae.safetensors')[0] == [w, l]
    assert find([w], '') == ([], []) and find([w], './') == ([], [])


def test_used_by_lists_each_workflow_once_with_yes_over_possible_and_sorts_by_name():
    a = rec('wsl', '/m/models/loras/x.safetensors', key='a')
    b = rec('wsl', '/m/models/loras/sub/y.safetensors', key='b')
    rows = [{'name': 'zeta.json', 'side': 'win', 'path': 'C:\\w\\zeta.json', 'folder_id': 'wf-1',
             'refs': [{'name': 'x.safetensors', 'directory': ''}, {'name': 'x.safetensors', 'directory': 'loras'}]},
            {'name': 'Alpha.json', 'side': 'win', 'path': 'C:\\w\\Alpha.json', 'folder_id': 'wf-1',
             'refs': [{'name': 'y.safetensors', 'directory': ''}, {'name': 'x.safetensors', 'directory': ''}]},
            {'name': 'none.json', 'side': 'win', 'path': 'C:\\w\\none.json', 'folder_id': 'wf-1',
             'refs': [{'name': 'other.safetensors', 'directory': ''}]}]
    used = workflows.used_by_map(rows, [a, b])
    assert [(w['workflow'], w['match']) for w in used['a']] == [('Alpha', 'yes'), ('zeta', 'yes')]
    assert [(w['workflow'], w['match']) for w in used['b']] == [('Alpha', 'possible')]
    assert set(used['a'][0]) == {'workflow', 'side', 'path', 'folder_id', 'match'}


# ---------------------------------------------------------------- links

def test_a_ref_url_on_an_allowed_host_over_https_is_the_link():
    for url in ('https://huggingface.co/a/b/resolve/main/x.safetensors', 'https://civitai.com/api/download/models/1',
                'https://github.com/a/b/releases/x', 'https://www.github.com/a', 'https://huggingface.co',
                'https://HuggingFace.co:443/a?download=true', 'https://huggingface.co/a/b@main/My File (1).safetensors'):
        links = workflows.missing_links({'name': 'x.safetensors', 'url': url})
        assert [l['url'] for l in links] == [url], url


def test_any_other_url_gives_the_two_search_links_with_the_stem():
    for url in ('http://huggingface.co/a', 'https://evil.example/huggingface.co', 'https://huggingface.co.evil.com/x',
                'ftp://civitai.com/x', '', 'javascript:alert(1)', 'https://user@evil.com/'):
        links = workflows.missing_links({'name': 'sub/My Model v1.safetensors', 'url': url})
        assert [l['url'] for l in links] == ['https://civitai.com/search/models?query=My%20Model%20v1',
                                              'https://huggingface.co/models?search=My%20Model%20v1'], url


def test_a_url_a_browser_opens_on_another_site_is_not_a_link():
    # Python's urlsplit names an allowed host for most of these; a browser opens evil.example or refuses the address
    for url in ('https://evil.example\\@huggingface.co/x', 'https://evil.example\\.huggingface.co/x',
                'https:\\\\evil.example\\@civitai.com/x', 'https://evil.example@huggingface.co/x',
                'https://huggingface.co@evil.example/x', 'https://huggingface.co\\@evil.example/x',
                'https://evil.example%2f.huggingface.co/x', 'https://evil.example%5c@github.com/x',
                'https://evil.example/\t@huggingface.co/x', 'https://hugging\nface.co/x', ' https://huggingface.co/x',
                'https://huggingface.co\n', 'https://huggingface.co/x\x00', 'https://huggingface.co:8443/x',
                'https://evil.example\uff0f.huggingface.co/x', 'https://evilhuggingface.co/x', 'https:///huggingface.co/x',
                'https://[huggingface.co/x'):
        links = workflows.missing_links({'name': 'x.safetensors', 'url': url})
        assert [l['label'] for l in links] == ['Search on Civitai', 'Search on Hugging Face'], repr(url)


def test_check_refs_status_possible_match_and_the_same_place_note():
    w = rec('win', 'C:\\m\\models\\loras\\x.safetensors')
    loose = rec('win', 'C:\\elsewhere\\y.safetensors')
    refs = [{'name': 'x.safetensors', 'node': 'LoraLoader', 'directory': 'loras', 'url': ''},
            {'name': 'y.safetensors', 'node': 'N', 'directory': '', 'url': ''},
            {'name': 'z.safetensors', 'node': 'N', 'directory': '', 'url': ''}]
    out = workflows.check_refs(refs, [w, loose], comfy_sides={'wsl'})
    assert [i['status'] for i in out] == ['have', 'possible', 'missing']
    assert out[0]['have'] == [{'key': w['key'], 'name': 'x.safetensors', 'side': 'win', 'path': w['path'], 'match': 'yes'}]
    assert out[1]['have'][0]['match'] == 'possible'
    assert out[0]['not_same_place'] and out[1]['not_same_place'] and not out[2]['not_same_place']
    assert out[2]['links'] and not out[0]['links']
    # ComfyUI on both sides, or not detected: no note
    assert not workflows.check_refs(refs, [w], comfy_sides={'wsl', 'win'})[0]['not_same_place']
    assert not workflows.check_refs(refs, [w], comfy_sides=set())[0]['not_same_place']
    assert not workflows.check_refs(refs, [w], comfy_sides={'win'})[0]['not_same_place']


# ---------------------------------------------------------------- scanning a folder and the agent command

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def scan(folder, known=None, cancel=None):
    rows, same, errors = [], [], []
    count, complete = workflows.scan_folder(str(folder), known or {}, rows.append, lambda p, s, m: same.append(p),
                                            lambda p, m: errors.append((p, m)), cancel)
    return rows, same, errors, count, complete


def test_scan_folder_lists_json_files_recursively_and_parses_them(tmp_path):
    write(tmp_path / 'a.json', ui_wf(node('LoraLoader', ['x.safetensors'])))
    write(tmp_path / 'sub' / 'deep' / 'B.JSON', ui_wf(node('VAELoader', ['v.safetensors'])))
    write(tmp_path / 'sub' / 'notes.txt', 'x')
    write(tmp_path / 'bad.json', '{broken')
    rows, same, errors, count, complete = scan(tmp_path)
    by = {os.path.basename(r['path']): r for r in rows}
    assert set(by) == {'a.json', 'B.JSON', 'bad.json'} and count == 3 and complete and not errors and not same
    assert [r['name'] for r in by['a.json']['refs']] == ['x.safetensors'] and by['a.json']['kind'] == 'ui'
    assert by['bad.json']['error'] and by['bad.json']['refs'] == []
    assert by['a.json']['size'] == (tmp_path / 'a.json').stat().st_size


def test_scan_folder_skips_unchanged_files_and_parses_changed_ones(tmp_path):
    a = write(tmp_path / 'a.json', ui_wf(node('LoraLoader', ['x.safetensors'])))
    b = write(tmp_path / 'b.json', ui_wf(node('LoraLoader', ['y.safetensors'])))
    rows, _, _, _, _ = scan(tmp_path)
    known = {r['path']: (r['size'], r['mtime']) for r in rows}
    rows, same, _, _, _ = scan(tmp_path, known)
    assert rows == [] and sorted(same) == sorted([str(a), str(b)])
    write(b, ui_wf(node('LoraLoader', ['y.safetensors', 'more.safetensors'])))  # size changed
    rows, same, _, _, _ = scan(tmp_path, known)
    assert [r['path'] for r in rows] == [str(b)] and same == [str(a)]
    os.utime(a, (a.stat().st_atime, a.stat().st_mtime + 100))  # only the mtime changed
    rows, same, _, _, _ = scan(tmp_path, known)
    assert str(a) in [r['path'] for r in rows]
    os.utime(a, (a.stat().st_atime, a.stat().st_mtime))
    known[str(a)] = (a.stat().st_size, a.stat().st_mtime + 0.001)  # within the 2 ms tolerance: still the same
    rows, same, _, _, _ = scan(tmp_path, {str(a): known[str(a)]})
    assert same == [str(a)]


def test_scan_folder_does_not_follow_links_and_a_missing_folder_is_an_incomplete_error(tmp_path):
    real = tmp_path / 'real'
    write(real / 'a.json', ui_wf(node('X', ['m.safetensors'])))
    folder = tmp_path / 'wf'
    folder.mkdir()
    write(folder / 'own.json', ui_wf(node('X', ['own.safetensors'])))
    try:
        os.symlink(real, folder / 'linked', target_is_directory=True)
        os.symlink(real / 'a.json', folder / 'file-link.json')
        linked = True
    except (OSError, NotImplementedError):
        linked = False
    rows, _, _, _, complete = scan(folder)
    assert [os.path.basename(r['path']) for r in rows] == ['own.json'] and complete
    if not linked:
        pytest.skip('this account cannot make symbolic links (the rest of the test ran)')


def test_a_missing_folder_and_a_cancel_are_incomplete(tmp_path):
    rows, _, errors, count, complete = scan(tmp_path / 'nope')
    assert rows == [] and not complete and errors and count == 0
    write(tmp_path / 'a.json', ui_wf())

    class Stop:
        def is_set(self):
            return True

    assert scan(tmp_path, cancel=Stop())[4] is False


def test_the_file_limit_makes_a_scan_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(workflows, 'MAX_FILES', 3)
    for i in range(5):
        write(tmp_path / ('f%d.json' % i), ui_wf())
    rows, _, errors, count, complete = scan(tmp_path)
    assert count == 3 and not complete and any('more than 3' in m for _, m in errors)


def test_a_big_file_in_a_folder_is_an_error_row_not_read(tmp_path, monkeypatch):
    monkeypatch.setattr(workflows, 'MAX_BYTES', 100)
    write(tmp_path / 'big.json', b'x' * 200)
    rows, _, _, _, complete = scan(tmp_path)
    assert complete and 'larger than' in rows[0]['error'] and rows[0]['refs'] == []


def run_agent_command(args, stdin_bytes, monkeypatch, capsys):
    class In(io.TextIOWrapper):
        def isatty(self):
            return False

    monkeypatch.setattr(sys, 'stdin', In(io.BytesIO(stdin_bytes), encoding='utf-8'))
    rc = wsl_agent.cmd_workflows(args)
    lines = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.strip()]
    return rc, [l for l in lines if l.get('type') != 'progress']


def test_the_agent_workflows_command_prints_one_line_per_parsed_file(tmp_path, monkeypatch, capsys):
    a = write(tmp_path / 'a.json', ui_wf(node('LoraLoader', ['x.safetensors'])))
    write(tmp_path / 's' / 'b.json', '{broken')
    rc, lines = run_agent_command([str(tmp_path)], b'', monkeypatch, capsys)
    assert rc == 0 and lines[-1] == {'type': 'done', 'count': 2}
    got = {os.path.basename(l['path']): l for l in lines if l['type'] == 'workflow'}
    assert set(got) == {'a.json', 'b.json'} and got['a.json']['folder'] == str(tmp_path)
    assert got['a.json']['kind'] == 'ui' and got['a.json']['refs'][0]['name'] == 'x.safetensors'
    assert got['a.json']['size'] == a.stat().st_size and got['b.json']['error']


def test_the_agent_answers_same_for_known_unchanged_files_and_parses_the_rest(tmp_path, monkeypatch, capsys):
    a = write(tmp_path / 'a.json', ui_wf(node('LoraLoader', ['x.safetensors'])))
    b = write(tmp_path / 'b.json', ui_wf(node('LoraLoader', ['y.safetensors'])))
    known = ''.join(json.dumps({'path': str(p), 'size': p.stat().st_size, 'mtime': p.stat().st_mtime}) + '\n'
                    for p in (a,)) + json.dumps({'path': str(b), 'size': 1, 'mtime': 1}) + '\nnot json\n'
    rc, lines = run_agent_command([str(tmp_path)], known.encode(), monkeypatch, capsys)
    assert [l['path'] for l in lines if l['type'] == 'same'] == [str(a)]
    assert [l['path'] for l in lines if l['type'] == 'workflow'] == [str(b)]


def test_the_agent_workflows_command_reports_a_missing_folder_and_needs_a_folder(tmp_path, monkeypatch, capsys):
    rc, lines = run_agent_command([str(tmp_path / 'nope')], b'', monkeypatch, capsys)
    assert rc == 0 and lines[0]['type'] == 'error' and lines[-1]['type'] == 'done'
    assert wsl_agent.cmd_workflows([]) == 2
    assert 'workflows' in wsl_agent.COMMANDS


def test_workflows_py_is_python_38_clean_and_stdlib_only():
    import ast
    src = open(workflows.__file__, encoding='utf-8').read()
    tree = ast.parse(src, feature_version=(3, 8))  # no match statement, no 3.9+ syntax
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported.update(a.name.split('.')[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and not n.level:
            imported.add((n.module or '').split('.')[0])
    stdlib = set(sys.stdlib_module_names) | {'headers'}
    assert imported <= stdlib, imported - stdlib
    assert 'from __future__ import annotations' in src
