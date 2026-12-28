"""The family of a LoRA from its layers: a first scan spends most of its time on it, so each module's name is reduced
once, not once per tensor. Counts, never times, and the same answers on odd names."""
import re

import pytest

from rulz_model_library import headers


class Counted:
    def __init__(self, pattern):
        self.pattern, self.seen = pattern, []

    def sub(self, repl, text):
        self.seen.append(text)
        return self.pattern.sub(repl, text)


@pytest.fixture
def reduced(monkeypatch):
    counted = Counted(headers._BLOCK_NO)
    monkeypatch.setattr(headers, '_BLOCK_NO', counted)
    return counted.seen


def _family(shapes):
    return headers._lora_family({n: {'dtype': 'F16', 'shape': s} for n, s in shapes.items()})


def _sdxl(down='.lora_down.weight', up='.lora_up.weight', prefix='lora_unet_', join='_'):
    out = {}
    for i in range(10):
        module = prefix + join.join(('down_blocks', '1', 'attentions', '0', 'transformer_blocks', str(i), 'attn2', 'to_k'))
        out[module + down] = [16, 2048]
        out[module + up] = [1280, 16]
        out[module + '.alpha'] = []
        out[module + '.dora_scale'] = [1280, 1]
    return out


def test_each_module_is_reduced_once(reduced):
    assert _family(_sdxl()) == 'SDXL'
    assert len(reduced) == len(set(reduced)) == 10  # 30 before: down, up and the DoRA scale


@pytest.mark.parametrize('ends', [
    ('.lora_down.weight', '.lora_up.weight'), ('.lora_A.weight', '.lora_B.weight'),
    ('.lora_A.default.weight', '.lora_B.default.weight'), ('.lora.down.weight', '.lora.up.weight')])
@pytest.mark.parametrize('prefix, join', [('lora_unet_', '_'), ('unet.', '.'), ('base_model.model.', '.'), ('', '.')])
def test_every_spelling_gives_the_same_family(ends, prefix, join, reduced):
    assert _family(_sdxl(*ends, prefix, join)) == 'SDXL'
    assert len(reduced) == 10


@pytest.mark.parametrize('name, module, down', [
    ('a.lora_A.weight.lora_down.weight', 'a.lora_A.weight', True),
    ('a.lora_A.default.weight', 'a', True), ('a.lora_A.default.lora_B.weight', 'a.lora_A.default', False),
    ('lora_unet_Größe_图像.lora_up.weight', 'Größe_图像', False), ('.lora_A.weight', None, None),
    ('..lora_A.weight', '.', True), ('unet..lora_A.weight', 'unet.', True), ('unet.lora_A.weight', 'unet', True),
    ('a.lora_A.weight\n', 'a', True), ('a\nb.lora_A.weight', None, None), ('a.lora_A.weight.weight', None, None),
    ('a.lora_C.weight', None, None), ('', None, None)])
def test_how_a_name_is_taken_apart(name, module, down):
    m = headers._LORA_NAME.match(name)
    assert (m and m.group(1)) == module
    assert m is None or bool(m.group(2)) == down


def test_a_name_finds_the_same_module_as_the_shortest_one_that_fits():
    lazy = re.compile(headers._LORA_NAME.pattern.replace('(.+)', '(.+?)', 1))
    assert lazy.pattern != headers._LORA_NAME.pattern
    parts = ('', 'x', '.lora_A', '.lora_B', '.default', '.weight', '.lora_down', '.lora.up', '.lora', 'unet.', '\n')
    for a in parts:
        for b in parts:
            for c in parts:
                for end in ('.weight', '.lora_A.weight', '.lora_B.default.weight', '.lora.down.weight', ''):
                    name = a + b + c + end
                    want, got = lazy.match(name), headers._LORA_NAME.match(name)
                    assert (want and want.groups()) == (got and got.groups()), name


def test_the_widths_of_all_tensors_of_a_module_still_count():
    shapes = _sdxl()
    first = next(iter(shapes))
    assert _family(dict(shapes, **{first: [16, 768]})) == ''  # one of ten says SD 1.5
    odd = dict(shapes, **{'unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight': [16, 768]})
    assert _family(odd) == ''  # the same module in another spelling
    assert _family({n: s[::-1] for n, s in shapes.items()}) == ''


@pytest.mark.parametrize('shape', [None, 'x', [], [16], [True, 2048], [16, 2048.0], ['16', 2048], [[16], 2048], {}, 5])
def test_an_odd_shape_says_nothing(shape):
    name = 'lora_unet_mid_block_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight'
    assert _family({name: shape}) == ''
    assert _family({name: [16, 2048]}) == 'SDXL'


def test_too_many_different_modules_still_say_nothing(monkeypatch):
    monkeypatch.setattr(headers, 'LORA_SHAPES_MAX', 5)
    assert _family(_sdxl()) == 'SDXL'  # ten blocks of one module
    assert _family(dict(_sdxl(), **{'part%s_x.lora_A.weight' % c: [4, 4] for c in 'abcde'})) == ''
    assert _family({}) == ''
