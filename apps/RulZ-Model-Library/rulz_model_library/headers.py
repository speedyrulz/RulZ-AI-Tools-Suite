"""Model file headers: safetensors and GGUF readers, the folder walker and the classifier.

Standard library only and Python 3.8 compatible: wsl_agent.py imports this file and runs inside WSL, where the
distro's own python3 may be old. Nothing here writes to disk.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import stat
import struct

log = logging.getLogger(__name__)

MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # a header length past this is refused
GGUF_BUDGET = 16 * 1024 * 1024  # bytes of key/value pairs read from a GGUF file
GGUF_MAX_ARRAY = 64  # longer arrays are skipped
META_VALUE_LIMIT = 500  # characters kept of a metadata value
MAX_GGUF_STRING = 64 * 1024 * 1024  # a longer string length means a damaged file
META_KEY_LIMIT = 400
SMALL_FILE = 1024 * 1024  # .bin / .pt / .pth under this are configs and optimizer bits, not models

FORMATS = {
    '.safetensors': 'safetensors', '.sft': 'sft', '.gguf': 'gguf', '.ckpt': 'ckpt',
    '.pt': 'pt', '.pth': 'pth', '.bin': 'bin', '.onnx': 'onnx',
}
SMALL_SKIPPED = ('bin', 'pt', 'pth')
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.rulz-model-trash'}
BACKUP_DIR = 'RulZ-Model-Backup'  # 0.16.0: the backup folder on another drive: nothing in it is ever listed
BACKUP_MARKER = 'rulz-backup.json'  # the file in it that says which backup it is (a renamed copy still has it)

FOLDER_KINDS = {
    'loras': 'lora', 'lora': 'lora',
    'checkpoints': 'checkpoint',
    'diffusion_models': 'diffusion_model', 'unet': 'diffusion_model',
    'vae': 'vae',
    'text_encoders': 'text_encoder', 'clip': 'text_encoder',
    'clip_vision': 'clip_vision',
    'controlnet': 'controlnet',
    'upscale_models': 'upscaler',
    'embeddings': 'embedding',
    'llm': 'llm',
    # 0.18.0
    'style_models': 'style_model', 'model_patches': 'model_patch', 'latent_upscale_models': 'latent_upscaler',
    'audio_encoders': 'audio_encoder', 'hypernetworks': 'hypernetwork', 'gligen': 'gligen',
    'photomaker': 'photomaker', 'ipadapter': 'ipadapter',
}
LORA_MARKERS = ('lora_A', 'lora_B', 'lora_down', 'lora_up', 'lokr_', 'oft_', '.lora.', 'hada_w',
                '_lora.down.', '_lora.up.')  # the last two: older diffusers files (to_k_lora.down.weight)
# transformer text encoders (T5, BERT) name their layers so; a VAE has encoder.down_blocks, encoder.mid, ...
TEXT_ENCODER_NAME = re.compile(r'(?:encoder|decoder)\.(?:block\.\d+\.layer\.|final_layer_norm\.|layer\.\d+\.attention\.)')
BASE_KEYS = ('ss_base_model_version', 'ss_base_model', 'modelspec.architecture', 'general.name',
             'general.architecture')
UNREADABLE = 'cannot read the file: '  # how the error of a file that could not be opened or read starts (not damage)
FAMILY_RULES = 1  # goes up with the rules of layer_family(): a scan then reads each header once more
OWN_PREFIX = 'rz_'  # metadata keys this app adds in compact(); the file's own keys of that name are dropped


class HeaderError(Exception):
    """The header could not be read or does not make sense (the file may be damaged)."""


def _trim(value, limit: int = META_VALUE_LIMIT):
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + '…'
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    try:
        return _trim(json.dumps(value), limit)
    except (TypeError, ValueError):
        return _trim(str(value), limit)


# ------------------------------------------------------------------ safetensors

def read_safetensors(path) -> dict:
    """{'metadata': {...}, 'tensors': {name: {'dtype', 'shape'}}}. Raises HeaderError.

    Refuses a header length over 100 MB or past the end of the file, and a file shorter than its tensors say (a
    cut-off download)."""
    try:
        with open(path, 'rb') as f:
            size = os.fstat(f.fileno()).st_size
            if size < 8:
                raise HeaderError('file is too small to be a safetensors file')
            (n,) = struct.unpack('<Q', f.read(8))
            if n > MAX_SAFETENSORS_HEADER:
                raise HeaderError('header length is %d bytes (over the 100 MB limit)' % n)
            if 8 + n > size:
                raise HeaderError('header length is past the end of the file (cut off?)')
            raw = f.read(n)
    except OSError as e:
        raise HeaderError(UNREADABLE + str(e))
    if len(raw) != n:
        raise HeaderError('header is cut off')
    try:
        # up to 100 MB: the bytes go before the JSON tree is built, the text right after
        text = raw.decode('utf-8')
        del raw
        data = json.loads(text)
        del text
    except (ValueError, UnicodeDecodeError) as e:
        raise HeaderError('header is not valid JSON: %s' % e)
    except RecursionError:
        raise HeaderError('header is not valid JSON: nested too deeply')
    if not isinstance(data, dict):
        raise HeaderError('header is not a JSON object')
    metadata = {}
    tensors = {}
    end = 0
    for name, info in data.items():
        if name == '__metadata__':
            if isinstance(info, dict):
                for i, (k, v) in enumerate(info.items()):
                    if i >= META_KEY_LIMIT:
                        break
                    metadata[str(k)] = _trim(v)
            continue
        if not isinstance(info, dict):
            raise HeaderError('tensor %r has no description' % name)
        tensors[name] = {'dtype': info.get('dtype'), 'shape': info.get('shape')}
        offsets = info.get('data_offsets')
        data[name] = None  # the parsed entry is not needed again: free it now (same keys, so items() goes on)
        if isinstance(offsets, list) and len(offsets) == 2 and isinstance(offsets[0], int) \
                and isinstance(offsets[1], int) and offsets[1] > end:
            end = offsets[1]
    if 8 + n + end > size:
        raise HeaderError('file is shorter than its header says (cut off?)')
    return {'metadata': metadata, 'tensors': tensors}


# ------------------------------------------------------------------ GGUF

_GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_FMT = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}


class _Budget(Exception):
    pass


class _GgufFile:
    """A file for the GGUF reader that knows its size, so a skip past the end is an error (a plain seek past EOF
    succeeds and would let a cut-off header pass)."""

    def __init__(self, f, size: int) -> None:
        self._f = f
        self.size = size
        self.read = f.read
        self.tell = f.tell

    def skip(self, n: int) -> None:
        if self._f.tell() + n > self.size:
            raise HeaderError('GGUF header is cut off')
        self._f.seek(n, 1)


def _gguf_read(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise HeaderError('GGUF header is cut off')
    return b


def _gguf_string(f, limit: int = META_VALUE_LIMIT) -> str:
    (n,) = struct.unpack('<Q', _gguf_read(f, 8))
    if n > MAX_GGUF_STRING:
        raise HeaderError('GGUF string length is not sane')
    keep = min(n, limit)
    s = _gguf_read(f, keep).decode('utf-8', errors='replace')
    if n > keep:
        f.skip(n - keep)
        s += '…'
    return s


def _gguf_value(f, vtype: int, in_array: bool = False):
    if vtype in _GGUF_FMT:
        return struct.unpack(_GGUF_FMT[vtype], _gguf_read(f, _GGUF_FIXED[vtype]))[0]
    if vtype == 8:
        return _gguf_string(f)
    if vtype == 9:
        (etype,) = struct.unpack('<I', _gguf_read(f, 4))
        (count,) = struct.unpack('<Q', _gguf_read(f, 8))
        if count <= GGUF_MAX_ARRAY and not in_array:
            return [_gguf_value(f, etype, True) for _ in range(count)]
        _gguf_skip_array(f, etype, count)
        return None
    raise HeaderError('unknown GGUF value type %d' % vtype)


def _gguf_skip_array(f, etype: int, count: int) -> None:
    if etype in _GGUF_FIXED:
        f.skip(count * _GGUF_FIXED[etype])
        return
    if etype == 8:
        _gguf_skip_strings(f, count)
        return
    raise HeaderError('unsupported GGUF array of type %d' % etype)


_LENGTH = struct.Struct('<Q')
GGUF_BLOCK = 1 << 20  # a string array is walked from blocks of this many bytes held in memory


def _gguf_skip_strings(f, count: int) -> None:
    """Walk `count` strings (an 8-byte length, then that many bytes) without reading their bytes one string at a
    time: the length fields are taken from a block of the file held in memory, and a new block is read only when the
    next length field is not inside the current one. Same results and errors as a seek+read per string: a string
    that ends past the end of the file, or a length field cut short, is 'GGUF header is cut off'; a string ending
    past GGUF_BUDGET raises _Budget with the file position after that string. On return the file is positioned after
    the last string."""
    raw = f._f
    pos = raw.tell()  # where the next length field starts
    buf = b''
    buf_at = pos
    size = f.size
    length_at = _LENGTH.unpack_from
    last = -8  # the last offset in buf that holds a whole length field
    fine = min(size, GGUF_BUDGET, MAX_GGUF_STRING)  # a string that ends by here passes all three checks below
    for _ in range(count):  # up to a few hundred thousand times per file (a tokenizer's tokens and merges)
        off = pos - buf_at
        if off > last:
            raw.seek(pos)
            buf = raw.read(GGUF_BLOCK)
            buf_at = pos
            off = 0
            last = len(buf) - 8
            if last < 0:
                raise HeaderError('GGUF header is cut off')
        (n,) = length_at(buf, off)
        if pos + 8 + n <= fine:
            pos += 8 + n
            continue
        if n > MAX_GGUF_STRING:
            raise HeaderError('GGUF string length is not sane')
        pos += 8 + n
        if pos > size:
            raise HeaderError('GGUF header is cut off')
        if pos > GGUF_BUDGET:
            raw.seek(pos)
            raise _Budget()
    raw.seek(pos)


def read_gguf(path) -> dict:
    """{'metadata': {...}, 'tensor_count': n}. Reads key/value pairs up to a 16 MB budget (a cut-off read keeps what
    it got), skips arrays over 64 items. Raises HeaderError."""
    try:
        with open(path, 'rb') as raw:
            f = _GgufFile(raw, os.fstat(raw.fileno()).st_size)
            if f.read(4) != b'GGUF':
                raise HeaderError('not a GGUF file (wrong magic)')
            (version,) = struct.unpack('<I', _gguf_read(f, 4))
            if version not in (2, 3):
                raise HeaderError('unsupported GGUF version %d' % version)
            tensor_count, kv_count = struct.unpack('<QQ', _gguf_read(f, 16))
            if tensor_count > 1000000:  # damaged; a count over 63 bits would not even fit the index
                raise HeaderError('GGUF tensor count is not sane')
            if kv_count > 1000000:
                raise HeaderError('GGUF key count is not sane')
            metadata = {}
            try:
                for _ in range(kv_count):
                    if f.tell() > GGUF_BUDGET:
                        break
                    (klen,) = struct.unpack('<Q', _gguf_read(f, 8))
                    if klen > 65536:
                        raise HeaderError('GGUF key length is not sane')
                    key = _gguf_read(f, klen).decode('utf-8', errors='replace')
                    (vtype,) = struct.unpack('<I', _gguf_read(f, 4))
                    value = _gguf_value(f, vtype)
                    if value is not None and len(metadata) < META_KEY_LIMIT:
                        metadata[key] = _trim(value) if not isinstance(value, list) else value
            except _Budget:
                pass
            if f.tell() > f.size:
                raise HeaderError('GGUF header is cut off')
    except OSError as e:
        raise HeaderError(UNREADABLE + str(e))
    except struct.error as e:
        raise HeaderError('GGUF header is damaged: %s' % e)
    return {'metadata': metadata, 'tensor_count': tensor_count}


# ------------------------------------------------------------------ compact header (what the index keeps)

SIG_SLICE = 1000  # tensor names per piece of text hashed for a signature

def compact(header: dict, fmt: str) -> dict:
    """A small form of a header for the agent's output and the index: metadata, tensor count, a few hints for
    classify(), and a signature of the whole header (names, dtypes, shapes, metadata) for comparing copies.

    The metadata is a new dict: the file's own, without its rz_ keys, plus rz_v (FAMILY_RULES) and, when the layers
    show it, rz_family (layer_family). The signature covers the file's own metadata only, rz_ keys included."""
    meta = dict(header.get('metadata') or {})
    if fmt == 'gguf':
        count = int(header.get('tensor_count') or 0)
        sig = hashlib.sha1(json.dumps([meta, count], sort_keys=True, default=str).encode('utf-8')).hexdigest()
        return {'metadata': _with_own(meta, ''), 'tensor_count': count, 'tensor_hints': {}, 'sig': sig}
    tensors = header.get('tensors') or {}
    names = list(tensors)
    joined = '\n'.join(names)  # no marker holds a newline, so a marker found in it is inside one name
    hints = {
        'lora': any(m in joined for m in LORA_MARKERS),
        'encdec_only': bool(names) and all(n.startswith(('decoder.', 'encoder.', 'quant_conv', 'post_quant_conv'))
                                           for n in names)
        and not any(TEXT_ENCODER_NAME.match(n) for n in names),
        'diffusion': 'model.diffusion_model.' in joined and any(n.startswith('model.diffusion_model.') for n in names),
    }
    del joined
    # the SHA-1 of json.dumps([meta, body], default=str), body = [name, dtype, shape] in name order, fed in pieces so
    # that the body list, its whole text and the text's bytes are never held
    encode = json.JSONEncoder(default=str).encode
    sha = hashlib.sha1(('[' + encode([meta])[1:-1] + ', [').encode('utf-8'))
    ordered = sorted(names)
    for at in range(0, len(ordered), SIG_SLICE):
        part = [[n, tensors[n].get('dtype'), tensors[n].get('shape')] for n in ordered[at:at + SIG_SLICE]]
        # encoded inside one more list, so a nested shape is as deep as it was inside [meta, body]
        sha.update(((', ' if at else '') + encode([part])[2:-2]).encode('utf-8'))
    sha.update(b']]')
    sig = sha.hexdigest()
    return {'metadata': _with_own(meta, layer_family(tensors, hints['lora'])), 'tensor_count': len(names),
            'tensor_hints': hints, 'sig': sig}


def _with_own(meta: dict, family: str) -> dict:
    out = file_meta(meta)
    out['rz_v'] = FAMILY_RULES
    if family:
        out['rz_family'] = family
    return out


def file_meta(meta: dict) -> dict:
    """The metadata without the keys this app added: what the file itself says, for showing it."""
    return {k: v for k, v in meta.items() if not str(k).startswith(OWN_PREFIX)}


# ------------------------------------------------------------------ the model family, from layer names and shapes
#
# Every rule here was seen to hold on a public file's real header (0.18.0; the test file has trimmed ones). A file that
# fits none, or that two families share, gives ''. Families that share all their layers get their general name:
# FLUX.1 (dev, schnell, Kontext, Krea), SDXL (Pony, Illustrious, NoobAI), Wan 14B T2V (2.1 and 2.2), ...

MODEL_PREFIXES = ('model.diffusion_model.', 'model.model.', 'diffusion_model.', 'net.')


def layer_family(tensors: dict, lora=None) -> str:
    """The family the layers of a safetensors file prove ({name: {'shape': [...]}}), one of family.FAMILIES, or ''.
    lora: the file has LoRA names (looked up when not given). Never raises on odd shapes."""
    if lora is None:
        lora = any(m in n for n in tensors for m in LORA_MARKERS)
    return _lora_family(tensors) if lora else _model_family(tensors)


_INT = frozenset((int,))


def _shape(info) -> tuple:
    shape = info.get('shape') if isinstance(info, dict) else None
    return tuple(shape) if isinstance(shape, list) and _INT.issuperset(map(type, shape)) else ()


def _model_family(tensors: dict) -> str:
    pre = next((p for p in MODEL_PREFIXES if any(n.startswith(p) for n in tensors)), '')

    def has(k):
        return pre + k in tensors

    def dim(k, i):
        shape = _shape(tensors.get(pre + k))
        return shape[i] if len(shape) > i else None

    if has('input_blocks.0.0.weight') and has('out.2.weight'):  # the UNets
        if dim('input_blocks.0.0.weight', 0) != 320:
            return ''
        if not has('label_emb.0.0.weight'):
            return {768: 'SD 1.5', 1024: 'SD 2.x'}.get(
                dim('input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight', 1), '')
        if (dim('label_emb.0.0.weight', 1) == 2816
                and dim('input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight', 1) == 2048):
            return 'SDXL'
        return ''
    if has('conv_in.weight') and has('conv_out.weight'):  # the same in diffusers names; encoder_hid_proj: Kolors
        if (dim('conv_in.weight', 0) == 320 and dim('add_embedding.linear_1.weight', 1) == 2816
                and not has('encoder_hid_proj.weight')
                and dim('down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 1) == 2048):
            return 'SDXL'
        return ''
    if has('joint_blocks.0.x_block.attn.qkv.weight') and has('x_embedder.proj.weight'):
        width = dim('joint_blocks.0.x_block.attn.qkv.weight', 1)
        if width == 2432:
            return 'SD 3.5 Large'
        return 'SD 3.5 Medium' if width == 1536 and has('joint_blocks.0.x_block.attn2.qkv.weight') else ''
    if (has('txt_in.individual_token_refiner.blocks.0.self_attn.qkv.weight')  # before FLUX: the same block names
            or has('double_blocks.0.img_attn_qkv.weight')):
        video = _shape(tensors.get(pre + 'img_in.proj.weight'))
        return 'Hunyuan Video' if len(video) == 5 and video[0] == 3072 else ''
    if has('double_blocks.0.img_attn.qkv.weight'):
        hidden, text = dim('double_blocks.0.img_attn.qkv.weight', 1), dim('txt_in.weight', 1)
        if has('distilled_guidance_layer.in_proj.weight'):
            return 'Chroma' if hidden == 3072 and text == 4096 else ''
        if has('double_stream_modulation_img.lin.weight'):
            return {(6144, 15360): 'FLUX.2 dev', (4096, 12288): 'FLUX.2 Klein 9B',
                    (3072, 7680): 'FLUX.2 Klein 4B'}.get((hidden, text), '')
        if (hidden == 3072 and text == 4096 and dim('vector_in.in_layer.weight', 1) == 768
                and has('double_blocks.18.img_attn.qkv.weight') and has('single_blocks.37.linear1.weight')):
            # 64: dev, Kontext, schnell (no guidance_in, but so would a de-distilled dev); 128: canny and depth
            return {64: 'FLUX.1', 128: 'FLUX.1', 384: 'FLUX.1 Fill'}.get(dim('img_in.weight', 1), '')
        return ''
    if has('double_stream_blocks.0.block.attn1.to_q_t.weight') and has('caption_projection.0.linear.weight'):
        return 'HiDream'
    if (has('blocks.0.cross_attn.k.weight') and has('blocks.0.self_attn.q.weight')
            and dim('text_embedding.0.weight', 1) == 4096):
        width, channels = dim('patch_embedding.weight', 0), dim('patch_embedding.weight', 1)
        if width != 5120:
            return {3072: 'Wan 2.2 5B', 1536: 'Wan 2.1 1.3B'}.get(width, '')
        other = tuple(pre + p for p in ('face_adapter.', 'motion_encoder.', 'audio_injector.'))  # animate, s2v
        if any(n.startswith(other) for n in tensors):
            return ''
        if has('img_emb.proj.1.weight'):
            return 'Wan 2.1 14B I2V'
        return {36: 'Wan 2.2 14B I2V', 16: 'Wan 14B T2V'}.get(channels, '')
    if has('transformer_blocks.0.img_mod.1.weight') and has('txt_norm.weight'):
        return 'Qwen-Image' if dim('img_in.weight', 0) == 3072 and dim('txt_in.weight', 1) == 3584 else ''
    if (has('transformer_blocks.0.img_mlp.gate_up.weight') and has('txt_in.in_layer.weight')
            and has('modulation.1.weight')):
        return 'Qwen-Image 2.1'
    if has('noise_refiner.0.attention.qkv.weight') and has('cap_embedder.0.weight'):
        return {(3840, True): 'Z-Image', (2304, False): 'Lumina 2'}.get(
            (dim('layers.0.attention.out.weight', 0), has('cap_pad_token')), '')
    if has('blocks.0.adaln_modulation_cross_attn.1.weight'):
        if has('llm_adapter.blocks.0.cross_attn.q_proj.weight'):
            return 'Anima'
        return 'Cosmos Predict2' if dim('x_embedder.proj.1.weight', 1) == 68 else ''
    if has('txtfusion.projector.weight'):
        return 'Krea 2'
    if has('shared_block_modulation.weight') and has('text_embedder.blocks.0.qkv.weight'):
        return 'MOSS-Image'
    if has('perceiver.latent_queries'):
        return 'FIBO 2.0'
    if has('embed_image_indicator.weight') and has('llm_cond_proj.weight'):
        return '' if has('ref_latent_proj.weight') else 'Ideogram 4'
    if has('video_patch_proj.weight') and has('audio_patch_proj.weight') and has('condition_proj.weight'):
        if has('adaln_t_table'):
            return 'MiniMax H3' if _shape(tensors[pre + 'adaln_t_table']) == (1025, 8) else ''
        return 'MiniMax H3' if any(n.startswith(pre + 'time_embedder.') for n in tensors) else ''
    if (has('patchify_proj.weight') and has('adaln_single.linear.weight')
            and has('transformer_blocks.0.attn2.to_k.weight')):
        width = dim('patchify_proj.weight', 0)
        if not has('audio_patchify_proj.weight'):
            return {2048: 'LTX-Video 2B', 4096: 'LTX-Video 13B'}.get(width, '')
        if has('keyframes_abs_pos_embedding'):
            return 'LTX-2.5'
        if has('prompt_adaln_single.linear.weight'):
            return 'LTX-2.3'
        return 'LTX-2' if width == 4096 else ''
    return ''


_LORA_NAME = re.compile(r'(?:base_model\.model\.|model\.diffusion_model\.|diffusion_model\.|transformer\.|unet\.'
                        r'|lora_unet_|lycoris_)?(.+)'  # greedy: no ending is part of another one, and it is at the end
                        r'\.(?:(lora_down|lora_A(?:\.default)?|lora\.down)|(lora_up|lora_B(?:\.default)?|lora\.up)'
                        r')\.weight$')
_LORA_HEAD = re.compile(r'(?:base_model\.model\.|model\.diffusion_model\.|diffusion_model\.|transformer\.|unet\.'
                        r'|lora_unet_|lycoris_)')
_LORA_TEXT = ('lora_te', 'text_encoder', 'te_', 'te1_', 'te2_', 'conditioner.')  # the text encoder's own LoRA
_BLOCK_NO = re.compile(r'((?:^|_)(?:blocks|layers)_)(\d{1,4})(?=_)')
_TOP_BLOCKS = ('double_blocks_', 'single_blocks_', 'transformer_blocks_', 'single_transformer_blocks_')
LORA_SHAPES_MAX = 20000  # different modules, block numbers aside (a real LoRA has at most a few hundred)


def _lora_family(tensors: dict) -> str:
    """LoRA files. Each name is reduced once to its module with '_' for '.', the prefix gone and '#' for the block
    numbers, so every spelling and every block gives the same few modules to look at."""
    ins, outs, top = {}, {}, {}  # module -> its input widths, its output widths; block list -> its highest number
    seen = {}  # the module as the file writes it -> its two sets of widths: a LoRA names each one two or more times
    for name, info in tensors.items():
        if name.startswith(_LORA_TEXT) or name.endswith('.alpha'):
            continue
        m = _LORA_NAME.match(name)
        if m:
            module, down = m.group(1), m.group(2)
        else:  # DoRA scales, LoKr, plain weights: only the module's name says something
            head = _LORA_HEAD.match(name)
            module, down = name[head.end() if head else 0:].rsplit('.', 1)[0], None
        widths_of = seen.get(module)
        if widths_of is None:
            written, module = module, module.replace('.', '_')
            for block in _TOP_BLOCKS:
                if module.startswith(block):
                    number = module[len(block):].split('_', 1)[0]
                    if number.isdigit() and len(number) < 5:
                        top[block] = max(top.get(block, -1), int(number))
            module = _BLOCK_NO.sub(r'\1#', module)
            widths_of = seen[written] = ins.setdefault(module, set()), outs.setdefault(module, set())
            if len(ins) > LORA_SHAPES_MAX:
                return ''
        into, out = widths_of
        shape = _shape(info) if m else ()
        if down and len(shape) > 1:
            into.add(shape[1])
        elif m and not down and shape:
            out.add(shape[0])

    def any_of(*parts):
        return any(all(p in x for p in parts) for x in ins)

    def widths(table, pattern):
        found = re.compile(pattern)
        return {w for x, sizes in table.items() if sizes and found.search(x) for w in sizes}

    def one(table, pattern):
        got = widths(table, pattern)
        return got.pop() if len(got) == 1 else None

    if any(x.startswith(('down_blocks_', 'input_blocks_', 'up_blocks_', 'output_blocks_', 'mid_block_',
                         'middle_block_')) for x in ins):
        return {768: 'SD 1.5', 2048: 'SDXL'}.get(one(ins, r'attn2_to_k$'), '')
    if any_of('joint_blocks_', '_x_block_'):
        return 'SD 3.5 Large' if one(ins, r'x_block_attn_qkv$') == 2432 else ''
    if one(ins, r'^transformer_blocks_#_attn_to_k$') == 2432:
        return 'SD 3.5 Large'
    if any_of('context_embedder', 'token_refiner_refiner_blocks'):
        return 'Hunyuan Video' if one(ins, r'^transformer_blocks_#_attn_to_[kq]$') == 3072 else ''
    original = 'double_blocks_' in top or 'single_blocks_' in top  # the published names, else those of diffusers
    if original or 'single_transformer_blocks_' in top or any_of('double_stream_modulation'):
        if any_of('distilled_guidance_layer') or any_of('_processor_'):
            return ''
        hidden = one(ins, r'^(double_blocks_#_(img|txt)_(attn_(qkv|proj)|mlp_0)|single_blocks_#_linear1)$' if original
                     else r'^(transformer_blocks_#_attn_(to_[qkv]|add_[qkv]_proj)'
                          r'|single_transformer_blocks_#_(attn_to_(q|k|v|qkv_mlp_proj)|proj_mlp))$')
        if hidden == 6144:
            return 'FLUX.2 dev'
        mlp = widths(outs, r'(img_mlp_0|txt_mlp_0|_ff_linear_in|_ff_context_linear_in)$')
        linear1 = widths(outs, r'(single_blocks_#_linear1|attn_to_qkv_mlp_proj)$')
        text = one(ins, r'^(txt_in|context_embedder)$')
        if hidden == 4096 and (mlp == {24576} or linear1 == {36864} or text == 12288):
            return 'FLUX.2 Klein 9B'
        if hidden != 3072:
            return ''
        if mlp == {18432} or linear1 == {27648} or text == 7680:
            return 'FLUX.2 Klein 4B'
        # FLUX.1, Chroma and Hunyuan Video share names and width: FLUX.1 only with a layer Chroma does not have and
        # the last of its 19 + 38 blocks (Hunyuan Video has more)
        own = any(any_of(p) for p in ('_mod_lin', '_modulation_lin', '_norm_linear', '_norm1_linear'))
        two = top.get('double_blocks_' if original else 'transformer_blocks_', -1)
        single = top.get('single_blocks_' if original else 'single_transformer_blocks_', -1)
        return 'FLUX.1' if own and two < 19 and single < 38 and (two == 18 or single == 37) else ''
    if any_of('double_stream_blocks_', '_block_attn1_to_q_t'):
        return 'HiDream'
    if any_of('blocks_', '_cross_attn_k') and any_of('blocks_', '_self_attn_q') and not any_of('_q_proj'):
        width = one(ins, r'^blocks_#_self_attn_q$')
        if width == 5120:
            if any(x.startswith(('face_adapter_', 'motion_encoder_', 'audio_injector_')) for x in ins):
                return ''  # animate, s2v
            return 'Wan 2.1 14B I2V' if any_of('_cross_attn_k_img') else 'Wan 14B'
        return {3072: 'Wan 2.2 5B', 1536: 'Wan 2.1 1.3B'}.get(width, '')
    if one(ins, r'^layers_#_attention_(to_k|qkv)$') == 3840:
        return 'Z-Image'
    if any(x.startswith(('text_fusion_', 'txtfusion_')) for x in ins):
        return 'Krea 2'
    if 'transformer_blocks_' in top:
        if any(any_of(p) for p in ('audio_attn', 'audio_to_video_attn', 'audio_adaln_single')):
            return 'LTX-2.x' if one(ins, r'^transformer_blocks_#_attn1_to_k$') == 4096 else ''  # 2, 2.3 or 2.5
        if one(ins, r'^transformer_blocks_#_attn_to_k$') == 3072 and (
                any_of('_img_mlp_') or any_of('_img_mod_') or top['transformer_blocks_'] == 59):
            return 'Qwen-Image'
    return ''


def inspect_file(path, fmt: str, size: int = -1):
    """(compact header or None, error text). An empty error means the file looks fine."""
    try:
        if size == 0:
            return None, 'file is empty'
        if fmt in ('safetensors', 'sft'):
            return compact(read_safetensors(path), 'safetensors'), ''
        if fmt == 'gguf':
            return compact(read_gguf(path), 'gguf'), ''
        if fmt in ('ckpt', 'pt', 'pth'):
            # Only that the file can be opened and read. Whether it is a safe pickle is picklescan's call, and a
            # protocol 0/1 pickle starts with neither "PK" (zip) nor 0x80 (protocol 2+).
            with open(path, 'rb') as f:
                f.read(4)
        return None, ''
    except HeaderError as e:
        return None, str(e)
    except OSError as e:
        return None, UNREADABLE + str(e)
    except Exception as e:  # noqa: BLE001 - RecursionError, MemoryError, anything odd: one bad file never aborts a scan
        log.warning('reading the header of %r failed: %r', path, e)
        return None, 'cannot read the header: %s' % (type(e).__name__ if not str(e) else '%s: %s' % (type(e).__name__, str(e)[:200]))


# ------------------------------------------------------------------ 0.10.0: the Downloads inbox

# tensor name starts that belong to a VAE or a text encoder: a file with none of them is a diffusion model only
NOT_DIFFUSION_PREFIXES = ('first_stage_model.', 'cond_stage_model.', 'conditioner.', 'vae.', 'text_encoders.',
                          'text_encoder.', 'text_encoder_2.', 'text_model.', 'encoder.', 'decoder.')


def bin_is_model(path) -> bool:
    """A .bin file whose start reads as a model: a zip holding a .pkl entry (torch.save), a pickle protocol 2-5 start
    (the older torch.save), GGUF magic, or a safetensors header with at least one tensor. Never raises."""
    try:
        with open(path, 'rb') as f:
            head = f.read(8)
        if head[:4] == b'PK\x03\x04':
            import zipfile
            with zipfile.ZipFile(path) as z:
                return any(n.endswith('.pkl') for n in z.namelist())
        if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
            return True
        if head[:4] == b'GGUF':
            return True
        return bool(read_safetensors(path)['tensors'])
    except Exception:  # noqa: BLE001 - not readable as any of them: not a model
        return False


# ggml tensor types: (elements per block, bytes per block), for the end of a GGUF file's last tensor
GGML_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
              10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
              16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
              22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
              29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18),
              42: (64, 18), 43: (1, 1)}  # checked against llama.cpp gguf-py GGML_QUANT_SIZES (2026-12-14)


GGUF_MAX_STRINGS = 10_000_000  # far above any real vocabulary (~1M); a hostile count stops here
GGUF_MAX_STRING_BYTES = 512 * 1024 * 1024  # string arrays walked per file, at most


def _skip_strings_unbounded(f, count: int) -> None:
    """_gguf_skip_strings without the 16 MB budget (gguf_data_end must reach the tensor table), but with its own
    caps on the number of strings and bytes walked, so a hostile header cannot keep the inbox busy for minutes."""
    if count > GGUF_MAX_STRINGS:
        raise HeaderError('GGUF string array is not sane')
    raw = f._f
    pos = raw.tell()
    start = pos
    buf, buf_at = b'', pos
    for _ in range(count):
        if pos - start > GGUF_MAX_STRING_BYTES:
            raise HeaderError('GGUF string arrays are too large to check')
        off = pos - buf_at
        if off + 8 > len(buf):
            raw.seek(pos)
            buf, buf_at, off = raw.read(GGUF_BLOCK), pos, 0
            if len(buf) < 8:
                raise HeaderError('GGUF header is cut off')
        (n,) = struct.unpack_from('<Q', buf, off)
        if n > MAX_GGUF_STRING:
            raise HeaderError('GGUF string length is not sane')
        pos += 8 + n
        if pos > f.size:
            raise HeaderError('GGUF header is cut off')
    raw.seek(pos)


UNPROVEN = 'it may be an unfinished download: its format does not show that the whole file is there'


class Unproven(Exception):
    """The format cannot show that the whole file is there (inbox completeness only)."""


ZIP_MAX_CD = 64 * 1024 * 1024  # a central directory larger than this is not read
ZIP_MAX_ENTRIES = 200000


def zip_whole(path) -> None:
    """A zip (torch.save) whose end record is at the very end, whose central directory is within the bounds above,
    and every entry of which has its local header signature at its offset and its data (local header, name, extra,
    compressed size) inside the file before the central directory. Reads the end of the file, the central directory
    and 30 bytes plus name/extra lengths per entry, never the data. Raises Unproven or HeaderError."""
    with open(path, 'rb') as f:
        size = os.fstat(f.fileno()).st_size
        tail_len = min(size, 22 + 65535)
        f.seek(size - tail_len)
        tail = f.read(tail_len)
        at = tail.rfind(b'PK\x05\x06')
        if at < 0 or len(tail) - at < 22:
            raise HeaderError('the zip has no end record (cut off?)')
        eocd = size - tail_len + at
        (_s, _d, _cd, _ed, entries, cd_size, cd_off, clen) = struct.unpack('<IHHHHIIH', tail[at:at + 22])
        if eocd + 22 + clen != size:
            raise HeaderError('the zip end record is not at the end of the file (cut off?)')
        cd_end_limit = eocd
        if entries == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
            if eocd < 20:
                raise HeaderError('the zip64 end record is missing (cut off?)')
            f.seek(eocd - 20)
            loc = f.read(20)
            if loc[:4] != b'PK\x06\x07':
                raise HeaderError('the zip64 end record is missing (cut off?)')
            (z64_off,) = struct.unpack_from('<Q', loc, 8)
            if z64_off + 56 > eocd - 20:
                raise HeaderError('the zip64 end record is not where it should be')
            f.seek(z64_off)
            z = f.read(56)
            if len(z) < 56 or z[:4] != b'PK\x06\x06':
                raise HeaderError('the zip64 end record is damaged')
            _on_disk, entries, cd_size, cd_off = struct.unpack_from('<QQQQ', z, 24)
            cd_end_limit = z64_off
        if cd_size > ZIP_MAX_CD or entries > ZIP_MAX_ENTRIES:
            raise Unproven('a zip directory too large to check')
        if entries == 0 or cd_off + cd_size > cd_end_limit:
            raise HeaderError('the zip directory does not fit the file (cut off?)')
        f.seek(cd_off)
        cd = f.read(cd_size)
        if len(cd) != cd_size:
            raise HeaderError('the zip directory is cut off')
        pos = 0
        for _ in range(entries):
            if pos + 46 > len(cd) or cd[pos:pos + 4] != b'PK\x01\x02':
                raise HeaderError('the zip directory is damaged')
            comp, uncomp = struct.unpack_from('<II', cd, pos + 20)
            nlen, xlen, clen2 = struct.unpack_from('<HHH', cd, pos + 28)
            (loff,) = struct.unpack_from('<I', cd, pos + 42)
            extra = cd[pos + 46 + nlen:pos + 46 + nlen + xlen]
            if 0xFFFFFFFF in (comp, uncomp, loff):
                vals = _zip64_extra(extra)
                if uncomp == 0xFFFFFFFF:
                    uncomp = vals.pop(0)
                if comp == 0xFFFFFFFF:
                    comp = vals.pop(0)
                if loff == 0xFFFFFFFF:
                    loff = vals.pop(0)
            pos += 46 + nlen + xlen + clen2
            if loff + 30 > cd_off:
                raise HeaderError('a zip entry lies past its data (cut off?)')
            f.seek(loff)
            lh = f.read(30)
            if len(lh) < 30 or lh[:4] != b'PK\x03\x04':
                raise HeaderError('a zip entry has no local header where the directory says (damaged?)')
            lnlen, lxlen = struct.unpack_from('<HH', lh, 26)
            if loff + 30 + lnlen + lxlen + comp > cd_off:
                raise HeaderError('a zip entry ends past the start of the directory (cut off?)')
        if pos > len(cd):
            raise HeaderError('the zip directory is damaged')


def _zip64_extra(extra: bytes) -> list:
    i = 0
    while i + 4 <= len(extra):
        hid, hlen = struct.unpack_from('<HH', extra, i)
        if hid == 1:
            body = extra[i + 4:i + 4 + hlen]
            return [struct.unpack_from('<Q', body, j)[0] for j in range(0, len(body) - 7, 8)]
        i += 4 + hlen
    raise HeaderError('a zip64 entry has no zip64 field')


def gguf_data_end(path) -> int:
    """Where a GGUF file's tensor data ends: the whole header and tensor info table parsed, the data section start
    aligned (general.alignment, 32 by default), plus the last tensor's offset and size. Raises Unproven for a tensor
    of a type not in GGML_TYPES or an element count that is not a whole number of blocks, HeaderError otherwise
    (a tensor that cannot fit in the file is cut off)."""
    try:
        with open(path, 'rb') as raw:
            f = _GgufFile(raw, os.fstat(raw.fileno()).st_size)
            if f.read(4) != b'GGUF':
                raise HeaderError('not a GGUF file (wrong magic)')
            (version,) = struct.unpack('<I', _gguf_read(f, 4))
            if version not in (2, 3):
                raise HeaderError('unsupported GGUF version %d' % version)
            tensor_count, kv_count = struct.unpack('<QQ', _gguf_read(f, 16))
            if kv_count > 1000000 or tensor_count > 1000000:
                raise HeaderError('GGUF counts are not sane')
            align = 32
            for _ in range(kv_count):
                (klen,) = struct.unpack('<Q', _gguf_read(f, 8))
                if klen > 65536:
                    raise HeaderError('GGUF key length is not sane')
                key = _gguf_read(f, klen).decode('utf-8', errors='replace')
                (vtype,) = struct.unpack('<I', _gguf_read(f, 4))
                if vtype == 9:
                    (etype,) = struct.unpack('<I', _gguf_read(f, 4))
                    (count,) = struct.unpack('<Q', _gguf_read(f, 8))
                    if etype == 8:
                        _skip_strings_unbounded(f, count)
                    else:
                        _gguf_skip_array(f, etype, count)
                    continue
                value = _gguf_value(f, vtype)
                if key == 'general.alignment' and isinstance(value, int) and value > 0:
                    align = value
            end = 0
            for _ in range(tensor_count):
                _gguf_string(f)
                (ndims,) = struct.unpack('<I', _gguf_read(f, 4))
                if ndims > 8:
                    raise HeaderError('GGUF tensor has too many dimensions')
                dims = struct.unpack('<%dQ' % ndims, _gguf_read(f, 8 * ndims)) if ndims else ()
                ttype, offset = struct.unpack('<IQ', _gguf_read(f, 12))
                n = 1
                for d in dims:
                    n *= d
                block = GGML_TYPES.get(ttype)
                if block is None:  # its size cannot be told: the end of the file cannot be proved
                    raise Unproven('a GGUF tensor of type %d, whose size is not known here' % ttype)
                if n % block[0]:
                    raise Unproven('a GGUF tensor whose element count does not fit its block type')
                nbytes = (n // block[0]) * block[1]
                if offset + nbytes > f.size:  # also catches nonsense dims: the file cannot hold it
                    raise HeaderError('the GGUF file is shorter than its tensors say (cut off?)')
                end = max(end, offset + nbytes)
            start = f.tell()
            start += (-start) % align
            return start + end
    except OSError as e:
        raise HeaderError(UNREADABLE + str(e))
    except (struct.error, _Budget) as e:
        raise HeaderError('GGUF header is damaged: %r' % e)


def inbox_unfinished(path, fmt: str) -> str:
    """For a Downloads inbox file only ('' = its format proves the whole payload is there): safetensors (the length
    check of read_safetensors, done already), GGUF (gguf_data_end fits in the file), a zip (torch.save .pt/.pth/.ckpt
    or a zip .bin: zip_whole), a .bin that is safetensors or GGUF inside. Anything else
    (a pickle .ckpt/.pt/.bin, .onnx, ...) cannot be proved: UNPROVEN. Never raises."""
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            head = f.read(8)
        if fmt in ('safetensors', 'sft'):
            read_safetensors(path)
            return ''
        if fmt == 'gguf' or head[:4] == b'GGUF':
            end = gguf_data_end(path)
            return '' if end <= size else 'the GGUF file is shorter than its tensors say (cut off?)'
        if head[:4] == b'PK\x03\x04':
            zip_whole(path)
            return ''
        if fmt == 'bin':
            try:
                read_safetensors(path)
                return ''
            except HeaderError:
                pass
        return UNPROVEN
    except Unproven as e:
        return '%s (%s)' % (UNPROVEN, e)
    except HeaderError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return '%s (%s)' % (UNPROVEN, type(e).__name__)


def tensor_facts(path, fmt: str) -> dict:
    """What the inbox suggestion reads from a safetensors file's tensor names: lora (a LoRA marker), diffusion (a
    diffusion hint as classify() reads it: model.diffusion_model. names, no LoRA marker) and diffusion_only.
    All False for other formats or an unreadable header, except diffusion_only for GGUF. Never raises."""
    out = {'lora': False, 'diffusion': False, 'diffusion_only': fmt == 'gguf'}
    if fmt not in ('safetensors', 'sft'):
        return out
    try:
        names = list(read_safetensors(path)['tensors'])
    except Exception:  # noqa: BLE001
        return out
    if not names:
        return out
    out['lora'] = any(m in n for n in names for m in LORA_MARKERS)
    out['diffusion_only'] = not out['lora'] and not any(n.startswith(NOT_DIFFUSION_PREFIXES) for n in names)
    # the same hint classify() uses: an adapter without a known marker (GLoRA, IA3, ...) is not taken for a model
    out['diffusion'] = not out['lora'] and any(n.startswith('model.diffusion_model.') for n in names)
    return out


# ------------------------------------------------------------------ classify

def folder_kind(rel_path: str) -> str:
    """The kind of the first ComfyUI model-type folder in the path of a file, '' when it is in none."""
    for p in rel_path.replace('\\', '/').lower().split('/')[:-1]:
        if p in FOLDER_KINDS:
            return FOLDER_KINDS[p]
    return ''


def classify(rel_path: str, fmt: str, header):
    """(kind, base_model). The ComfyUI model-type folder in rel_path decides first, then the tensor names, then GGUF
    means llm."""
    header = header or {}
    meta = header.get('metadata') or {}
    hints = header.get('tensor_hints')
    if hints is None and header.get('tensors'):
        hints = compact(header, 'safetensors')['tensor_hints']
    hints = hints or {}

    kind = folder_kind(rel_path)
    if not kind:
        if hints.get('lora') or any(str(k).startswith('ss_') for k in meta):
            kind = 'lora'
        elif hints.get('encdec_only'):
            kind = 'vae'
        elif fmt == 'gguf':
            kind = 'llm'
        elif hints.get('diffusion'):
            kind = 'checkpoint'
        else:
            kind = 'other'

    base = ''
    for key in BASE_KEYS:
        v = meta.get(key)
        if isinstance(v, str) and v.strip():
            base = v.strip()
            break
    return kind, base


# ------------------------------------------------------------------ walking folders

BROKEN_LINK = 'the link points to a file that is missing (an unfinished download?)'
_BROKEN_LINK_ERRNOS = {errno.ENOENT, errno.ENOTDIR, getattr(errno, 'ELOOP', errno.ENOENT)}


def in_backup(path) -> bool:
    """One of the path's folders (or its last part) is named like the backup folder: any case, '/' and '\\', and the
    trailing dots and spaces Windows ignores. Looks at the text only."""
    p = str(path or '').lower()
    name = BACKUP_DIR.lower()
    return name in p and any(s.rstrip(' .') == name for s in p.replace('\\', '/').split('/'))


def has_marker(folder: str) -> bool:
    """The backup marker file is directly in this folder."""
    return os.path.lexists(os.path.join(folder, BACKUP_MARKER))


def under_backup(path: str) -> bool:
    """path is a backup folder or in one: by name, or because it or a folder above it holds the marker file. Give the
    resolved path as well as the written one: links are not followed here."""
    if in_backup(path):
        return True
    p = os.path.abspath(path)
    while not has_marker(p):
        parent = os.path.dirname(p)
        if parent == p:
            return False
        p = parent
    return True


def iter_model_files(root: str, kind: str = 'custom', on_error=None):
    """Yield one dict per model file under root: path, size, mtime, fmt, is_link, real_path, error.

    Never follows folder symlinks. Skips .git, __pycache__, node_modules, .venv*, .rulz-model-trash and (trainer
    roots) _crops. Under an hf_cache root only snapshots/ entries are listed and blobs/ is not walked.
    Nothing of a backup folder is ever yielded (0.16.0): not under its name in any case, not a renamed copy (the
    marker file), not through a junction or a root that leads into one."""
    def err(path, e):
        if on_error:
            on_error(path, str(e))

    root = str(root)
    if under_backup(root):
        return
    checked = []  # the resolved root, once a folder showed that it is not in a backup
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=lambda e: err(root, e)):
        if any(n.lower() == BACKUP_MARKER for n in filenames):
            dirnames[:] = []
            continue
        keep = []
        for d in sorted(d for d in dirnames if not _skip_dir(d, kind)):
            if _bad_name(d):  # a folder name that is not valid UTF-8 (WSL): nothing under it can be stored
                err(_printable(os.path.join(dirpath, d)),
                    'the folder name is not valid UTF-8: rename it (the files in it are not listed)')
                continue
            keep.append(d)
        dirnames[:] = keep
        if kind == 'hf_cache':
            rel_parts = os.path.relpath(dirpath, root).replace('\\', '/').split('/')
            if 'snapshots' not in rel_parts:
                continue  # descend, but list nothing outside snapshots/
        real_dir = None  # realpath of this folder, resolved once for all its files
        for name in sorted(filenames):
            if _bad_name(name):
                if FORMATS.get(os.path.splitext(name)[1].lower()):
                    err(_printable(os.path.join(dirpath, name)),
                        'the file name is not valid UTF-8: rename it')
                continue
            if real_dir is None:
                real_dir = _real_dir(dirpath)
                if _leads_into_backup(checked, root, dirpath, real_dir):
                    dirnames[:] = []
                    break
            item = model_file_item(os.path.join(dirpath, name), on_error, real_dir=real_dir)
            if item is not None:
                yield item


def _leads_into_backup(checked: list, root: str, dirpath: str, real_dir: str) -> bool:
    """A walked folder is really in a backup (a junction, or a root that leads into one). The marker is looked for in
    the folders above only for the first folder and for one that is not where the walk says it is."""
    rel = os.path.normcase(os.path.normpath(os.path.relpath(dirpath, root)))
    real = os.path.normcase(real_dir)
    if in_backup(real_dir):
        return True
    if checked and real == os.path.normpath(os.path.join(checked[0], rel)):
        return False
    if under_backup(real_dir):
        return True
    if not checked:
        if rel == os.curdir:
            checked.append(real)
        elif real.endswith(os.sep + rel):
            checked.append(real[:-len(rel)])
    return False


def _bad_name(name: str) -> bool:
    """True for a name with a lone surrogate (a POSIX name that is not valid UTF-8 comes through os.walk like that):
    it cannot be written to the index or sent as UTF-8."""
    if name.isascii():
        return False
    try:
        name.encode('utf-8')
    except UnicodeEncodeError:
        return True
    return False


def _printable(path: str) -> str:
    """A path with the bytes that are not valid UTF-8 written as \\xNN, for a message (never a name to act on)."""
    try:
        return path.encode('utf-8', errors='surrogateescape').decode('utf-8', errors='backslashreplace')
    except UnicodeEncodeError:  # a lone surrogate that is not from an undecodable byte
        return path.encode('utf-8', errors='backslashreplace').decode('utf-8')


def _real_dir(dirpath: str) -> str:
    try:
        return os.path.realpath(dirpath)
    except (OSError, ValueError):
        return dirpath


def model_file_item(path: str, on_error=None, missing_ok: bool = False, real_dir: str | None = None):
    """What iter_model_files yields for the file at path, looked at now, or None when it would not list it: not a
    model format, a small .bin/.pt, not a regular file (a FIFO or device named x.safetensors: reading it could
    block), a file or link that is in or leads into a backup folder (0.16.0; for a link the marker is looked for next
    to its target and one folder up), or a file that cannot be stat'ed (reported through on_error; with missing_ok a
    file that is gone is not reported). A link whose target is missing (ENOENT, ENOTDIR, ELOOP) is listed with error
    BROKEN_LINK. The WSL helper's scan-headers uses it too, so a two-pass rescan lists exactly what one walk would.

    real_path is the fully resolved path for every file: for a link realpath(path), for any other file the resolved
    folder + the name. `real_dir` is that resolved folder when the caller has it already (iter_model_files resolves
    it once per folder); without it the folder of `path` is resolved here."""
    fmt = FORMATS.get(os.path.splitext(path)[1].lower())
    if not fmt:
        return None
    is_link = os.path.islink(path)
    error = ''
    try:
        st = os.stat(path)
        size, mtime = st.st_size, st.st_mtime
        if not stat.S_ISREG(st.st_mode):
            return None
    except OSError as e:
        if not is_link or e.errno not in _BROKEN_LINK_ERRNOS:
            if on_error and not (missing_ok and e.errno in (errno.ENOENT, errno.ENOTDIR)):
                on_error(path, str(e))
            return None
        size, mtime, error = 0, 0.0, BROKEN_LINK
    if fmt in SMALL_SKIPPED and size < SMALL_FILE and not error:
        return None
    try:
        if is_link:
            real = os.path.realpath(path)
        else:
            if real_dir is None:
                real_dir = _real_dir(os.path.dirname(path) or '.')
            real = os.path.join(real_dir, os.path.basename(path))
    except (OSError, ValueError):
        real = path
    if in_backup(path) or in_backup(real):
        return None
    if is_link:
        folder = os.path.dirname(real)
        if has_marker(folder) or has_marker(os.path.dirname(folder)):
            return None
    if _bad_name(real):  # the resolved path is not valid UTF-8 (a link or folder outside the root): not storable
        real = path
    return {'path': path, 'size': size, 'mtime': mtime, 'fmt': fmt, 'is_link': is_link, 'real_path': real,
            'error': error}


def _skip_dir(name: str, kind: str) -> bool:
    if name in SKIP_DIRS or name.startswith('.venv') or in_backup(name):
        return True
    if kind == 'trainer' and name == '_crops':
        return True
    if kind == 'hf_cache' and name == 'blobs':
        return True
    return False
