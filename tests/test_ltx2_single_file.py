import json
import struct
from pathlib import Path

from rulztrainer.ltx2.single_file import (config_from_metadata, diffusers_name, is_ltx23, ltx_family_problem,
                                          model_version, orig_name, read_header, split_all_in_one)

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' / 'ltx23_headers.json').read_text(encoding='utf-8'))
DEV = 'ltx-2.3-22b-dev.safetensors'


def test_accepts_23_files():
    for name in (DEV, 'ltx-2.3-22b-dev-fp8.safetensors', 'ltx-2.3-22b-dev-nvfp4.safetensors'):
        item = FIXTURE[name]
        assert model_version(item).startswith('2.3')
        assert is_ltx23(item['tensors'], item), name
        assert ltx_family_problem(name, item['tensors'], item) is None, name
    config = config_from_metadata(FIXTURE[DEV])
    assert config['num_layers'] == 48 and config['rope_type'] == 'split'
    assert config_from_metadata(FIXTURE[DEV]['config']) == config  # the bare JSON string works too


def test_refusals():
    old = FIXTURE['ltx-2-19b-dev.safetensors']
    assert not is_ltx23(old['tensors'], old)
    assert '2.0' in ltx_family_problem('ltx-2-19b-dev.safetensors', old['tensors'], old)
    lora = FIXTURE['ltx-2.3-22b-distilled-lora-384.safetensors']
    assert not is_ltx23(lora['tensors'], lora)
    assert 'LoRA' in ltx_family_problem('ltx-2.3-22b-distilled-lora-384.safetensors', lora['tensors'], lora)
    assert 'IC-LoRA' in ltx_family_problem('ltx-2.3-22b-ic-lora-union.safetensors', lora['tensors'], lora)
    dev = FIXTURE[DEV]
    assert 'distilled' in ltx_family_problem('ltx-2.3-22b-distilled.safetensors', dev['tensors'], dev)
    assert '2.5' in ltx_family_problem('ltx-2.5-dev.safetensors', dev['tensors'], {'model_version': '2.5.0'})
    # a 2.5 transformer: static prompt tables without the prompt AdaLN
    keys25 = [k for k in dev['tensors'] if 'prompt_adaln_single' not in k]
    assert '2.5' in ltx_family_problem('model.safetensors', keys25, {})
    # transformer only: refused when the all-in-one is asked for
    alone = [k for k in dev['tensors'] if k.startswith('model.diffusion_model.')]
    assert is_ltx23(alone)
    assert 'vae' in ltx_family_problem('transformer.safetensors', alone, dev)
    assert ltx_family_problem('transformer.safetensors', alone, dev, all_in_one=False) is None
    gemma = FIXTURE['gemma_3_12B_it_fp8_scaled.safetensors']
    assert ltx_family_problem('gemma.safetensors', gemma['tensors'], gemma.get('metadata'))


def test_split_and_names():
    tensors = FIXTURE[DEV]['tensors']
    parts = split_all_in_one(tensors)
    assert all(parts.values())
    assert sum(len(p) for p in parts.values()) == len(tensors)
    assert not any(k.startswith(('video_embeddings_connector', 'audio_embeddings_connector'))
                   for k in parts['transformer'])
    assert any(k.startswith('text_embedding_projection.') for k in parts['connectors'])
    assert 'conv_in.conv.weight' in parts['vae'] or any(k.startswith('decoder.') for k in parts['vae'])
    for name in parts['transformer']:
        assert orig_name(diffusers_name(name)) == name
    assert diffusers_name('model.diffusion_model.audio_patchify_proj.weight') == 'audio_proj_in.weight'
    assert diffusers_name('prompt_adaln_single.linear.weight') == 'prompt_adaln.linear.weight'
    assert diffusers_name('audio_adaln_single.linear.bias') == 'audio_time_embed.linear.bias'
    assert diffusers_name('transformer_blocks.3.audio_to_video_attn.k_norm.weight') == \
        'transformer_blocks.3.audio_to_video_attn.norm_k.weight'
    assert diffusers_name('av_ca_a2v_gate_adaln_single.linear.weight') == 'av_cross_attn_video_a2v_gate.linear.weight'


def test_read_header(tmp_path):
    header = {'__metadata__': {'model_version': '2.3.0'}, 'x': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}
    raw = json.dumps(header).encode()
    path = tmp_path / 'f.safetensors'
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0' * 4)
    assert read_header(path) == header
    # a real header's shape: tensor entries beside __metadata__
    dev = FIXTURE[DEV]
    real = {k: {'dtype': d, 'shape': s, 'data_offsets': [0, 0]} for k, (d, s) in dev['tensors'].items()}
    real['__metadata__'] = {'config': dev['config'], 'model_version': dev['model_version']}
    assert model_version(real) == '2.3.0' and is_ltx23(real, real)
    assert ltx_family_problem(DEV, real, real) is None
    assert config_from_metadata(real)['num_layers'] == 48
    real['__metadata__']['model_version'] = '2.0.0'
    assert ltx_family_problem(DEV, real, real)
