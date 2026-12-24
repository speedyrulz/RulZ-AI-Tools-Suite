"""LTX single-file checkpoints: header and metadata reading, family checks, the all-in-one split and key names.

Lightricks ship LTX-2.3 as one safetensors file holding the transformer and the two embeddings connectors (under
`model.diffusion_model.`), the connectors' text projection (`text_embedding_projection.`), the video VAE (`vae.`), the
audio VAE (`audio_vae.`) and the vocoder (`vocoder.`). The metadata carries the original config as a JSON string
(`config`, sections transformer / vae / scheduler / audio_vae / vocoder) and `model_version` ("2.3.0"; the fp8 file
says "2.3.rc1" and has no config). LoRA files (Lightricks' distilled LoRA, IC-LoRAs) name the transformer's modules
as `diffusion_model.<module>.lora_A.weight` / `.lora_B.weight`.
"""
import json
import struct
from pathlib import Path

PREFIX = 'model.diffusion_model.'
CONNECTORS = ('video_embeddings_connector.', 'audio_embeddings_connector.')
PARTS = ('vae', 'audio_vae', 'vocoder')
MAX_HEADER = 100 * 1024 * 1024  # safetensors' own limit


def read_header(path):
    """The safetensors header: {tensor name: {dtype, shape, data_offsets}, '__metadata__': {...}}. ValueError naming
    the file when it is not a safetensors file."""
    header = None
    with open(path, 'rb') as f:
        head = f.read(8)
        size = struct.unpack('<Q', head)[0] if len(head) == 8 else 0
        if 0 < size <= MAX_HEADER:  # (text read as a length asks for more memory than there is)
            try:
                header = json.loads(f.read(size))
            except ValueError:  # cut off, or not JSON
                pass
    if not isinstance(header, dict):
        raise ValueError(f'{Path(path).name} is not a .safetensors file (an unfinished download, a git-LFS pointer '
                         'or a saved web page?)')
    return header


def metadata(header):
    return header.get('__metadata__', {}) if isinstance(header, dict) else {}


def config_from_metadata(meta):
    """The transformer section of the metadata's config (a JSON string or a dict; the whole metadata, or a header
    with `__metadata__`, works too)."""
    if isinstance(meta, str):
        meta = json.loads(meta)
    if '__metadata__' in meta:
        meta = meta['__metadata__']
    config = meta.get('config', meta)
    if isinstance(config, str):
        config = json.loads(config)
    return config.get('transformer', config)


def model_version(meta):
    """The metadata's model_version ('' when absent); the whole header (with `__metadata__`) works too."""
    meta = meta or {}
    meta = meta.get('__metadata__', meta)
    return str(meta.get('model_version') or '')


def _names(header_or_keys):
    if isinstance(header_or_keys, dict):
        header_or_keys = header_or_keys.get('tensors', header_or_keys)
    return {k for k in header_or_keys if k != '__metadata__'}


def _is_lora(keys):
    return any('.lora_A.' in k or '.lora_B.' in k or '.lora_down.' in k or '.lora_up.' in k for k in keys)


def _transformer_kind(keys):
    """'2.3', '2.0', '2.5' or None (no LTX-2 transformer) from the tensor names: 2.3 has the prompt AdaLN
    (`prompt_adaln_single`) and per-modality text projections; 2.0 neither (one `aggregate_embed`); a transformer
    with the static prompt table but no prompt AdaLN (use_prompt_adaln_single false) or with the keyframe embedding
    is 2.5."""
    if not any(k.startswith((PREFIX + 'transformer_blocks.', PREFIX + 'patchify_proj.', PREFIX + 'adaln_single.'))
               for k in keys):
        return None
    if (PREFIX + 'keyframes_abs_pos_embedding') in keys:
        return '2.5'
    if any(k.startswith(PREFIX + 'prompt_adaln_single.') for k in keys):
        return '2.3'
    if any(k.endswith('.prompt_scale_shift_table') for k in keys):
        return '2.5'
    return '2.0'


def is_ltx23(header_or_keys, meta=None):
    """An LTX-2.3 transformer (full model, any storage: bf16, fp8, nvfp4), by its tensor names and, when the metadata
    says, its model_version."""
    keys = _names(header_or_keys)
    version = model_version(meta)
    return (not _is_lora(keys) and _transformer_kind(keys) == '2.3'
            and (not version or version.startswith('2.3')))


def is_distilled(name):
    return 'distilled' in str(name).lower()


def ltx_family_problem(name, keys, meta=None, all_in_one=True):
    """Why this file cannot be trained as LTX-2.3 (a plain sentence), or None. all_in_one: the caller wants the
    single file with the VAEs and the vocoder in it (not a transformer-only file)."""
    keys = _names(keys)
    lower = str(name).lower()
    version = model_version(meta)
    if _is_lora(keys):
        kind = 'an IC-LoRA' if 'ic-lora' in lower or 'ic_lora' in lower or 'iclora' in lower else 'a LoRA'
        return f'{name} is {kind}, not a full LTX model: pick the LTX-2.3 dev checkpoint as the model to train.'
    kind = _transformer_kind(keys)
    if version.startswith('2.5') or kind == '2.5' or 'ltx-2.5' in lower or 'ltx2.5' in lower:
        return ('LTX-2.5 single files are not supported (yet): train LTX-2.5 with model_arch ltx25 and model_source '
                'hf on Lightricks/LTX-2.5-Diffusers, or train on the LTX-2.3 dev checkpoint.')
    if kind is None:
        return f'{name} holds no LTX-2 transformer.'
    if kind == '2.0' or (version and not version.startswith('2.3')):
        return 'This is LTX-2.0 (or an older LTX-2); only LTX-2.3 is supported: use the LTX-2.3 dev checkpoint.'
    if is_distilled(name):
        return ('The distilled LTX-2.3 model is not trainable (its few-step schedule is baked in): train on the '
                'dev checkpoint and sample with the distilled LoRA.')
    if all_in_one:
        missing = [p for p in PARTS if not any(k.startswith(p + '.') for k in keys)]
        if missing or not any(k.startswith(PREFIX + c) for k in keys for c in CONNECTORS):
            return (f'{name} holds the LTX-2.3 transformer without '
                    f'{", ".join(missing) or "the text connectors"}: use the all-in-one LTX-2.3 dev file.')
    return None


def split_all_in_one(state):
    """The single file's tensors by component: transformer (prefix stripped, connectors out: LtxTransformer's
    names), connectors (the two embeddings connectors with the prefix stripped, and text_embedding_projection.*
    as it is), vae, audio_vae, vocoder (their prefixes stripped). Anything else is left out."""
    out = {k: {} for k in ('transformer', 'connectors') + PARTS}
    for key, value in state.items():
        if key.startswith(PREFIX):
            name = key[len(PREFIX):]
            out['connectors' if name.startswith(CONNECTORS) else 'transformer'][name] = value
        elif key.startswith('text_embedding_projection.'):
            out['connectors'][key] = value
        else:
            part = key.split('.', 1)[0]
            if part in PARTS:
                out[part][key[len(part) + 1:]] = value
    return out


def lora_key(module_name):
    """The LoRA file name of a transformer module (Lightricks' format): `diffusion_model.<module>`, followed by
    `.lora_A.weight` / `.lora_B.weight`."""
    return 'diffusion_model.' + module_name


# substring renames of diffusers' convert_ltx2_transformer_to_diffusers (single_file_utils.py 4075-4095), in its order
_RENAMES = (
    ('patchify_proj', 'proj_in'),
    ('av_ca_video_scale_shift_adaln_single', 'av_cross_attn_video_scale_shift'),
    ('av_ca_a2v_gate_adaln_single', 'av_cross_attn_video_a2v_gate'),
    ('av_ca_audio_scale_shift_adaln_single', 'av_cross_attn_audio_scale_shift'),
    ('av_ca_v2a_gate_adaln_single', 'av_cross_attn_audio_v2a_gate'),
    ('scale_shift_table_a2v_ca_video', 'video_a2v_cross_attn_scale_shift_table'),
    ('scale_shift_table_a2v_ca_audio', 'audio_a2v_cross_attn_scale_shift_table'),
    ('q_norm', 'norm_q'),
    ('k_norm', 'norm_k'),
)
# prefix renames: the converter's adaln_single special case, plus prompt_adaln_single (not in the converter)
_PREFIXES = (
    ('audio_prompt_adaln_single.', 'audio_prompt_adaln.'),
    ('prompt_adaln_single.', 'prompt_adaln.'),
    ('audio_adaln_single.', 'audio_time_embed.'),
    ('adaln_single.', 'time_embed.'),
)


def diffusers_name(orig):
    """A transformer key (with or without `model.diffusion_model.`) as diffusers' LTX2VideoTransformer3DModel names
    it."""
    key = orig[len(PREFIX):] if orig.startswith(PREFIX) else orig
    for old, new in _PREFIXES:
        if key.startswith(old):
            key = new + key[len(old):]
            break
    for old, new in _RENAMES:
        key = key.replace(old, new)
    return key


def orig_name(diffusers):
    """diffusers_name backwards (without the prefix)."""
    key = diffusers
    for old, new in reversed(_RENAMES):
        key = key.replace(new, old)
    for old, new in _PREFIXES:
        if key.startswith(new):
            return old + key[len(new):]
    return key


# ---------------------------------------------------------------- LTX-2.5

LTX25_REPO = 'Lightricks/LTX-2.5-Diffusers'
LTX25_SINGLE_FILE_MESSAGE = (f'LTX-2.5: use model_source hf with {LTX25_REPO}; the split files (Lightricks/LTX-2.5) '
                             'and single files are not supported yet')


def ltx25_single_file_problem(model_source, model_path):
    """Why this model setting cannot train LTX-2.5 (a plain sentence), or None: LTX-2.5 is read from its diffusers
    folder only, so the files source, a .safetensors file and the split ComfyUI pack `Lightricks/LTX-2.5` are refused."""
    path = str(model_path or '').strip().replace(chr(92), '/').rstrip('/')
    name = path.split('/')[-1].lower()
    split_pack = name in ('ltx-2.5', 'ltx2.5', 'ltx-2.5-comfy') and 'diffusers' not in path.lower()
    if model_source == 'files' or name.endswith('.safetensors') or split_pack:
        return LTX25_SINGLE_FILE_MESSAGE
    return None
