"""The golden output of Anima's DiT from sd-scripts' own code, which tests/test_anima_model.py::test_matches_sd_scripts
runs the facade against (rulztrainer/anima/model.py is a port of it).

To (re)write anima_golden.pt, from apps/RulzTrainer:
    python tests/fixtures/make_anima_golden.py PATH_TO_sd-scripts
(a kohya-ss/sd-scripts checkout; the fixture was made from commit 88ff6b5). sd-scripts' library package needs its
backends, so this puts small stand-ins for library.utils / custom_offloading_utils / attention (plain SDPA, which is its
"torch" backend) in a temporary folder next to a copy of library/anima_models.py and imports that. A tiny model with
weights from a per-name seed (the test makes the same weights), fp32, on the CPU. Needs einops and torchvision."""
import sys
import tempfile
import zlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

TINY = dict(model_channels=48, num_blocks=2, num_heads=2, crossattn_emb_channels=16, adaln_lora_dim=8, max_img_h=64,
            max_img_w=64, max_frames=8)
LAT = (6, 8)  # latent height, width (the VAE's, before the 2x2 patches)
SIGMAS = (0.37, 0.91)
CTX_LENS = (16, 9)


def seeded(name: str, shape) -> torch.Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    return torch.randn(shape, generator=g) * 0.1 + (1.0 if "norm" in name else 0.0)


ADAPTER = dict(source=12, target=16, model=16, layers=1, heads=2, vocab=40)


def adapter_inputs():
    g = torch.Generator().manual_seed(11)
    qwen = torch.randn(2, 9, ADAPTER["source"], generator=g)
    ids = torch.randint(0, ADAPTER["vocab"], (2, 7), generator=g)
    t5_mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3])
    q_mask = torch.tensor([[1] * 9, [1] * 5 + [0] * 4])
    return qwen, ids, t5_mask, q_mask


def make_inputs():
    g = torch.Generator().manual_seed(7)
    lat = torch.randn(2, 16, 1, *LAT, generator=g)
    ctx = torch.randn(2, max(CTX_LENS), TINY["crossattn_emb_channels"], generator=g)
    return lat, ctx


def main(sd_scripts: Path) -> None:
    from rulztrainer.anima.model import patchify

    tmp = Path(tempfile.mkdtemp())
    lib = tmp / "library"
    lib.mkdir()
    (lib / "__init__.py").write_text("")
    (lib / "utils.py").write_text("def setup_logging(*a, **k):\n    pass\n")
    (lib / "custom_offloading_utils.py").write_text(
        "class UnslothOffloadedGradientCheckpointer: pass\ndef detach_variable(*a, **k): pass\n"
        "def unsloth_checkpoint(*a, **k): pass\nclass ModelOffloader: pass\nclass BlockSwapConfig: pass\n"
        "def create_offloader(*a, **k): pass\n")
    (lib / "attention.py").write_text(
        "import torch.nn.functional as F\n"
        "class AttentionParams:\n    supports_fp32 = True\n    requires_same_dtype = False\n"
        "    @staticmethod\n    def create_attention_params(mode, split):\n        return AttentionParams()\n"
        "def attention(qkv, attn_params=None):\n    q, k, v = qkv\n"
        "    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))\n"
        "    return o.transpose(1, 2).flatten(2)\n")
    (lib / "anima_models.py").write_text((sd_scripts / "library" / "anima_models.py").read_text(encoding="utf-8"),
                                         encoding="utf-8")
    sys.path.insert(0, str(tmp))
    from library import anima_models as O

    model = O.Anima(max_img_h=64, max_img_w=64, max_frames=8, in_channels=16, out_channels=16, patch_spatial=2,
                    patch_temporal=1, concat_padding_mask=True, model_channels=TINY["model_channels"],
                    num_blocks=TINY["num_blocks"], num_heads=TINY["num_heads"], mlp_ratio=4.0,
                    crossattn_emb_channels=TINY["crossattn_emb_channels"], pos_emb_cls="rope3d",
                    pos_emb_learnable=True, pos_emb_interpolation="crop", use_adaln_lora=True,
                    adaln_lora_dim=TINY["adaln_lora_dim"], rope_h_extrapolation_ratio=4.0,
                    rope_w_extrapolation_ratio=4.0, rope_t_extrapolation_ratio=1.0, rope_enable_fps_modulation=False,
                    use_llm_adapter=False).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(seeded(n, p.shape))
    lat, ctx = make_inputs()
    sigma = torch.tensor(SIGMAS)
    outs = []
    with torch.no_grad():
        for i, n in enumerate(CTX_LENS):  # each row alone, its context zero-padded to the DiT's 512 rows
            padded = torch.zeros(1, 512, ctx.shape[2])
            padded[0, :n] = ctx[i, :n]
            out = model.forward_mini_train_dit(lat[i:i + 1], sigma[i:i + 1], padded,
                                               padding_mask=torch.zeros(1, 1, *LAT))
            outs.append(patchify(out[:, :, 0]))
    # the LLM adapter alone (the cached text context's maker): two captions, the second shorter in both its Qwen features
    # and its T5 ids, masks as sd-scripts' _preprocess_text_embeds takes them, the masked rows zeroed
    adapter = O.LLMAdapter(source_dim=ADAPTER["source"], target_dim=ADAPTER["target"], model_dim=ADAPTER["model"],
                           num_layers=ADAPTER["layers"], num_heads=ADAPTER["heads"], self_attn=True).eval()
    adapter.embed = torch.nn.Embedding(ADAPTER["vocab"], ADAPTER["target"])
    with torch.no_grad():
        for n, p in adapter.named_parameters():
            p.copy_(seeded("llm_adapter." + n, p.shape))
        qwen, ids, t5_mask, q_mask = adapter_inputs()
        ctx = adapter(qwen, ids, target_attention_mask=t5_mask, source_attention_mask=q_mask)
        ctx[~t5_mask.bool()] = 0
    torch.save({"out": torch.cat(outs), "adapter_out": ctx, "source": "kohya-ss/sd-scripts library/anima_models.py 88ff6b5",
                "torch": str(torch.__version__)}, HERE / "anima_golden.pt")
    print("wrote", HERE / "anima_golden.pt", torch.cat(outs).shape)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
