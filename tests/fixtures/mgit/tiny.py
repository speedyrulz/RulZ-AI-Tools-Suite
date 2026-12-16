"""A tiny Ostris MGIT checkpoint with the real file's tensor names, for the tests and make_mgit_golden.py.

Its sizes are NOT the released model's (digit levels 4, 3, 5 in 3 slots instead of 8, 8, 8, 5, 5, 5 in 8), so a
hard-coded 8, 39 or 64000 fails. The heads stay 128 wide: the rope's three sections only fit that. Weights come from a
seed per tensor name, so a golden file holds outputs only."""
import zlib
from pathlib import Path

import torch

LEVELS = (4, 3, 5)  # one code: 60 values
CODEBOOK = 60
GROUPS = 3  # codes per 16 px position
SIDE = 2  # positions per image token side
DIM, HEADS, KV_HEADS, HEAD_DIM, HIDDEN, DEPTH, STATE, VOCAB = 256, 2, 1, 128, 96, 2, 24, 50
GRID = (4, 6)  # code positions (h, w): 64 x 96 px, h != w on purpose
BIG_GRID = (32, 48)  # 4608 codes a picture: more than the sampler draws in one chunk
TEXT_LENS = (7, 4)
SHARES = (0.45, 0.7)  # the share hidden of each row: with the cutoff 0.4 only the first takes part in the feature loss
CUTOFF = 0.4


def seeded(name: str, shape) -> torch.Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    if "norm" in name:
        return 1.0 + 0.1 * torch.randn(shape, generator=g)
    if "embed" in name:
        return torch.randn(shape, generator=g)
    fan_in = shape[1] * (shape[2] * shape[3] if len(shape) == 4 else 1) if len(shape) > 1 else 100
    return torch.randn(shape, generator=g) * (1.5 / fan_in ** 0.5)


def transformer_shapes() -> dict:
    cells = SIDE * SIDE * GROUPS
    out = {"model.language_model.embed_tokens.weight": (VOCAB, DIM), "model.language_model.norm.weight": (DIM,),
           "model.code_in.weight": (DIM, cells * (sum(LEVELS) + 1)), "model.code_in.bias": (DIM,),
           "model.code_proj.weight": (cells * STATE, DIM), "model.code_proj.bias": (cells * STATE,),
           "model.code_head.weight": (CODEBOOK, STATE)}
    for i in range(DEPTH):
        p = f"model.language_model.layers.{i}."
        out.update({p + "self_attn.q_proj.weight": (HEADS * HEAD_DIM, DIM),
                    p + "self_attn.k_proj.weight": (KV_HEADS * HEAD_DIM, DIM),
                    p + "self_attn.v_proj.weight": (KV_HEADS * HEAD_DIM, DIM),
                    p + "self_attn.o_proj.weight": (DIM, HEADS * HEAD_DIM),
                    p + "self_attn.q_norm.weight": (HEAD_DIM,), p + "self_attn.k_norm.weight": (HEAD_DIM,),
                    p + "mlp.gate_proj.weight": (HIDDEN, DIM), p + "mlp.up_proj.weight": (HIDDEN, DIM),
                    p + "mlp.down_proj.weight": (DIM, HIDDEN), p + "input_layernorm.weight": (DIM,),
                    p + "post_attention_layernorm.weight": (DIM,)})
    return out


def tokenizer_shapes() -> dict:
    """The image tokenizer's tensors, by the module that holds them (the golden maker loads them into ostris' own)."""
    from rulztrainer.mgit import tokenizer as T

    cfg = T.LatentDIConfig(latent_channels=4, patch=2, levels=LEVELS, groups=GROUPS, enc_width=64, enc_depth=1,
                           dec_width=128, dec_depth=2, mlp_ratio=2, midblock_gn=True)
    with torch.random.fork_rng(devices=[]):  # (a module's random start would move the global stream of a test)
        return dict(T.LatentDI(cfg).state_dict())


def state(dtype=torch.float32) -> dict:
    """The whole checkpoint, with a few tensors of the parts that are not read."""
    out = {k: seeded(k, s).to(dtype) for k, s in transformer_shapes().items()}
    out["model.code_levels"] = torch.tensor(LEVELS, dtype=torch.int64)
    out["model.code_groups"] = torch.tensor(GROUPS, dtype=torch.int64)
    for k, v in tokenizer_shapes().items():
        k = "tokenizer_di." + k
        out[k] = seeded(k, v.shape).to(dtype) if v.is_floating_point() else v.clone()
    for k in ("model.visual.blocks.0.attn.qkv.weight", "model.final_layer2.linear.weight", "lm_head.weight"):
        out[k] = torch.ones(2, 2, dtype=dtype)
    return out


def write(path: Path, dtype=torch.float32) -> Path:
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in state(dtype).items()}, str(path), metadata={"format": "pt"})
    return Path(path)


def inputs() -> dict:
    """Ostris' layout: codes (B, h, w, groups), token ids right padded and their mask, two pictures [-1, 1]."""
    g = torch.Generator().manual_seed(5)
    h, w = GRID
    ids = torch.randint(1, VOCAB, (2, max(TEXT_LENS)), generator=g)
    valid = torch.arange(max(TEXT_LENS))[None] < torch.tensor(TEXT_LENS)[:, None]
    ys, xs = torch.linspace(-1, 1, h * 16), torch.linspace(-1, 1, w * 16)
    wave = torch.stack([torch.sin(3 * ys)[:, None] * torch.cos(5 * xs)[None], ys[:, None] * xs[None],
                        torch.cos(7 * ys)[:, None].expand(-1, w * 16)])
    images = torch.stack([wave, wave.flip(0)]) * 0.8 + 0.05 * torch.randn(2, 3, h * 16, w * 16, generator=g)
    return {"indices": torch.randint(0, CODEBOOK, (2, h, w, GROUPS), generator=g), "ids": ids.masked_fill(~valid, 0),
            "valid": valid, "images": images.clamp(-1, 1)}


def siglip():
    """A tiny random SigLIP 2 vision model (fp32)."""
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    cfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2,
                              num_patches=16, patch_size=16)
    with torch.random.fork_rng(devices=[]):
        model = Siglip2VisionModel(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(seeded("siglip." + n.removeprefix("vision_model."), p.shape))
    return model
