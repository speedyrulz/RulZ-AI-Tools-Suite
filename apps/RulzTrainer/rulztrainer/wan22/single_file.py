"""Key conversion and shape inspection for Wan single-file checkpoints."""
import re

_PAIRS = (
    ('condition_embedder.time_embedder.linear_1', 'time_embedding.0'),
    ('condition_embedder.time_embedder.linear_2', 'time_embedding.2'),
    ('condition_embedder.text_embedder.linear_1', 'text_embedding.0'),
    ('condition_embedder.text_embedder.linear_2', 'text_embedding.2'),
    ('condition_embedder.time_proj', 'time_projection.1'),
    ('proj_out', 'head.head'),
)


def _convert(key, reverse=False):
    if reverse:
        if key == 'head.modulation':
            return 'scale_shift_table'
        key = re.sub(r'^(blocks\.\d+)\.modulation$', r'\1.scale_shift_table', key)
        key = re.sub(r'^(blocks\.\d+)\.norm3\.', r'\1.norm2.', key)
        key = key.replace('.self_attn.', '.attn1.').replace('.cross_attn.', '.attn2.')
        key = key.replace('.ffn.0.', '.ffn.net.0.proj.').replace('.ffn.2.', '.ffn.net.2.')
        for a, b in (('.q.', '.to_q.'), ('.k.', '.to_k.'), ('.v.', '.to_v.'), ('.o.', '.to_out.0.')):
            key = key.replace(a, b)
        for a, b in _PAIRS:
            if key.startswith(b + '.'):
                return a + key[len(b):]
        return key
    if key == 'scale_shift_table':
        return 'head.modulation'
    key = re.sub(r'^(blocks\.\d+)\.scale_shift_table$', r'\1.modulation', key)
    key = re.sub(r'^(blocks\.\d+)\.norm2\.', r'\1.norm3.', key)
    key = key.replace('.attn1.', '.self_attn.').replace('.attn2.', '.cross_attn.')
    key = key.replace('.ffn.net.0.proj.', '.ffn.0.').replace('.ffn.net.2.', '.ffn.2.')
    for a, b in (('.to_q.', '.q.'), ('.to_k.', '.k.'), ('.to_v.', '.v.'), ('.to_out.0.', '.o.')):
        key = key.replace(a, b)
    for a, b in _PAIRS:
        if key.startswith(a + '.'):
            return b + key[len(a):]
    return key


def is_fp32_key(key):
    """A tensor the port keeps in fp32 (ComfyUI's names): the time embedding and projection, the blocks' and the
    head's modulation tables and the cross-attention norm (norm3), which the model computes in fp32 and diffusers
    keeps in fp32 (_keep_in_fp32_modules: time_embedder, scale_shift_table, norm1/2/3)."""
    return (key.startswith(('time_embedding.', 'time_projection.')) or key == 'head.modulation'
            or re.fullmatch(r'blocks\.\d+\.(?:modulation|norm3\.(?:weight|bias))', key) is not None)


def diffusers_to_comfy(sd):
    return {_convert(k): v for k, v in sd.items()}


def comfy_to_diffusers(sd):
    return {_convert(k, True): v for k, v in sd.items()}


def _shape(value):
    if hasattr(value, 'orig_shape'):
        return tuple(value.orig_shape)
    if hasattr(value, 'shape'):
        return tuple(value.shape)
    return tuple(value)


def _facts(state):
    keys = list(state)
    patch = next((state[k] for k in keys if k.endswith('patch_embedding.weight')), None)
    channels = _shape(patch)[1] if patch is not None else None
    blocks = {int(m.group(1)) for k in keys if (m := re.search(r'(?:^|\.)blocks\.(\d+)\.', k))}
    image = any('img_emb' in k or 'image_embedder' in k or 'k_img' in k or 'add_k_proj' in k for k in keys)
    # VACE / Fun control add their own blocks and patch embedding (vace_blocks.N., vace_patch_embedding)
    image = image or any('vace_' in k for k in keys)
    width = _shape(patch)[0] if patch is not None else None
    ffn = next((state[k] for k in keys if re.search(r'(?:^|\.)blocks\.0\.(?:ffn\.0|ffn\.net\.0\.proj)\.weight$', k)),
               None)
    ffn_width = _shape(ffn)[0] if ffn is not None else None
    return channels, blocks, image, width, ffn_width


def looks_like_wan(names):
    """True when the key names are a Wan DiT's (any version or variant, ComfyUI's or diffusers' names): the gate
    before is_wan22_5b / wan_family_problem, which read every other file as an unsupported Wan variant."""
    names = {k.split('diffusion_model.', 1)[-1] for k in names}
    return 'patch_embedding.weight' in names and ('blocks.0.self_attn.q.weight' in names
                                                  or 'blocks.0.attn1.to_q.weight' in names)


def is_wan22_5b(sd_or_keys_and_shapes):
    channels, blocks, image, width, ffn_width = _facts(sd_or_keys_and_shapes)
    # TI2V-5B: 48 latent channels, 30 blocks 3072 wide with a 14336 feed-forward, no image or control branch (Wan 2.1's
    # 1.3B Fun models also read 48 channels with 30 blocks, but 1536 wide)
    return (channels == 48 and blocks == set(range(30)) and not image and width in (3072, None)
            and ffn_width in (14336, None))


# ---- Wan 2.2 A14B (T2V-A14B and I2V-A14B): two experts of 40 blocks, 5120 wide, a 13824 feed-forward
A14B_FAMILIES = ('wan22_14b', 'wan22_14b_i2v')
A14B_WIDTH, A14B_BLOCKS, A14B_FFN = 5120, 40, 13824
A14B_LABELS = {'wan22_14b': 'Wan 2.2 T2V-A14B', 'wan22_14b_i2v': 'Wan 2.2 I2V-A14B'}
_A14B_BRANCH = re.compile(r'(?:^|\.)(?:cam_|camera|audio|s2v|motion|face_adapter|pose_patch|control_adapter|casual_audio'
                          r'|patch_embedding_|vace_|img_emb|trainable_cond_mask|frame_packer|adapter)')
_WAN21_NAME = re.compile(r'wan[-_ ]?2[._-]?1(?![0-9])')
# Wan 2.2's Fun (InP / Control / Camera), VACE, Animate and S2V models: the same blocks and sizes as the plain I2V / T2V
# experts, or close, but other models (no key or shape tells a Fun-A14B-InP expert from I2V-A14B): refused by name
_OTHER_WAN_NAME = re.compile(r'(?<![a-z0-9])(fun|vace|animate|s2v|camera|inpaint|control)(?![a-z0-9])')


def wan_name_problem(name):
    """Why a file or folder name (its last two parts: the folder and the file) says it is not a plain Wan 2.2 A14B
    expert (Wan 2.1, Fun, VACE, Animate, S2V, Camera, inpaint, control), else None."""
    parts = [p for p in str(name or '').replace('\\', '/').split('/') if p]
    hint = '/'.join(parts[-2:]).lower()
    if _WAN21_NAME.search(hint):
        return f'{name} is Wan 2.1 14B, not a Wan 2.2 A14B expert; RulZ AI Trainer trains Wan 2.2 A14B (high- and low-noise experts)'
    found = _OTHER_WAN_NAME.search(hint)
    if found:
        return (f'{name} is a {found.group(1).upper()} model, not a plain Wan 2.2 A14B expert; RulZ AI Trainer trains '
                f'the T2V-A14B and I2V-A14B experts')
    return None


def wan_a14b_family(state):
    """'wan22_14b' (16 in-channels) or 'wan22_14b_i2v' (36) when the shapes are one expert of Wan 2.2 A14B: 40 blocks
    5120 wide with a 13824 feed-forward and no image or control branch; None otherwise (Wan 2.1 I2V, Fun, VACE,
    Animate, S2V and Camera files have a branch or other shapes). `state` is a state dict or {name: shape}. (Wan 2.1
    14B's text-to-video file has the same shapes: wan_family_problem refuses it by its name.)"""
    channels, blocks, image, width, ffn_width = _facts(state)
    if image or blocks != set(range(A14B_BLOCKS)) or width != A14B_WIDTH or ffn_width not in (A14B_FFN, None):
        return None
    if any(_A14B_BRANCH.search(k.split('diffusion_model.', 1)[-1]) for k in state):
        return None
    return {16: 'wan22_14b', 36: 'wan22_14b_i2v'}.get(channels)


def wan_family_of_shapes(state):
    """The family a Wan DiT's shapes make: 'wan22_5b', 'wan22_14b' / 'wan22_14b_i2v' (an A14B expert), or None (a Wan
    variant this trainer does not read: wan_family_problem says which)."""
    return 'wan22_5b' if is_wan22_5b(state) else wan_a14b_family(state)


def wan_family_problem(state, family=None, name=''):
    """Why a Wan DiT cannot be trained as `family` (None for the TI2V-5B, which is what the plain call asks), else
    None. For an A14B family the shapes must be that family's expert (T2V 16 in-channels, I2V 36), and the file's
    name must not say Wan 2.1 (its 14B text-to-video file reads the same)."""
    if family in A14B_FAMILIES:
        found = wan_a14b_family(state)
        if found == family:
            return wan_name_problem(name)
        label = A14B_LABELS[family]
        if found in A14B_FAMILIES:
            return f'this is an expert of {A14B_LABELS[found]}, not {label}'
        if is_wan22_5b(state):
            return f'this is Wan 2.2 TI2V-5B, not {label}'
        return f'this is {_variant(state)}; RulZ AI Trainer trains {label} from its 40-block, {A14B_WIDTH}-wide experts only'
    if is_wan22_5b(state):
        return None
    return (f'this is {_variant(state)}; RulZ AI Trainer trains Wan 2.2 TI2V-5B only (the Wan models it supports are '
            f'TI2V-5B, T2V-A14B and I2V-A14B)')


def _variant(state):
    channels, blocks, image, width, ffn_width = _facts(state)
    # (Wan 2.2 A14B text-to-video reads Wan 2.1's 16-channel latents with 40 blocks, as Wan 2.1 14B does: the shapes
    # cannot tell the two apart)
    return ('an image variant' if image else
            'Wan 2.1 14B or Wan 2.2 A14B' if channels == 16 and len(blocks) == 40 else
            'Wan 2.1' if channels == 16 else
            'Wan 2.2 A14B' if len(blocks) == 40 else 'a Fun or unsupported Wan variant')


def config_from_state(sd):
    sd = diffusers_to_comfy(sd)
    def shape(key):
        return _shape(sd[key])
    dim, channels, *patch = shape('patch_embedding.weight')
    blocks = {int(m.group(1)) for k in sd if (m := re.match(r'blocks\.(\d+)\.', k))}
    # Across-head RMSNorm stores dim, so head count is not encoded in the weights.
    head_dim = 128
    return dict(patch_size=patch, in_channels=channels, out_channels=shape('head.head.weight')[0] // __import__('math').prod(patch),
                num_attention_heads=dim // head_dim, attention_head_dim=head_dim, num_layers=max(blocks) + 1,
                ffn_dim=shape('blocks.0.ffn.0.weight')[0], freq_dim=shape('time_embedding.0.weight')[1],
                text_dim=shape('text_embedding.0.weight')[1], cross_attn_norm='blocks.0.norm3.weight' in sd)
