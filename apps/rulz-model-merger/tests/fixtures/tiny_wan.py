"""Makes two tiny Wan 2.1 text-to-video models (A, and B = A with some weights changed) as safetensors files, with ComfyUI's
own model class, on the CPU. Used by the real-run test (extract-real.test.ts); nothing is loaded onto a GPU.

    python tiny_wan.py <ComfyUI folder> <A.safetensors> <B.safetensors> [<engine folder>]

dim 128 (one head), 1 block, ffn 256: about 1.2 million weights, so both files are a few MB.

With the app's engine folder (the one that holds mqo/), the model is twice as wide (w6a8 needs 256 columns) and the large
matrices of the block in A are stored in w6a8, written by the engine's own quantizer. B stays unquantized.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
root, path_a, path_b = sys.argv[1:4]
engine = sys.argv[4] if len(sys.argv) > 4 else None
sys.argv = ["main.py", "--cpu"]
sys.path.insert(0, root)
if engine:
    sys.dont_write_bytecode = True
    sys.path.insert(0, engine)
    from mqo import comfy_env, formats  # noqa: E402

    comfy_env.setup(root, "cpu")  # the engine sets ComfyUI's arguments itself, before anything imports comfy

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import comfy.ops  # noqa: E402
from comfy.ldm.wan.model import WanModel  # noqa: E402

torch.manual_seed(1234)
model = WanModel(
    model_type="t2v", patch_size=(1, 2, 2), text_len=512, in_dim=16, dim=256 if engine else 128, ffn_dim=512 if engine else 256, freq_dim=256, text_dim=4096,
    out_dim=16, num_heads=1, num_layers=1, window_size=(-1, -1), qk_norm=True, cross_attn_norm=True, eps=1e-6,
    device=torch.device("cpu"), dtype=torch.float32, operations=comfy.ops.disable_weight_init,
)
a = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
if engine:
    # disable_weight_init leaves the memory as it was; quantizing needs real numbers
    for v in a.values():
        v.copy_(0.02 * torch.randn(v.shape))
b = {k: v.clone() for k, v in a.items()}
changed = 0
for k in sorted(b):
    # a low-rank change in a few 2-D weights, and one bias, so there is something to extract and to compare
    if k.startswith("blocks.0.") and k.endswith(".weight") and b[k].ndim == 2 and changed < 4:
        rows, cols = b[k].shape
        b[k] = b[k] + 0.05 * torch.randn(rows, 2) @ torch.randn(2, cols)
        changed += 1
b["head.head.bias"] = b["head.head.bias"] + 0.1
if engine:
    packed = 0
    for k in sorted(a):
        if k.startswith("blocks.0.") and k.endswith(".weight") and a[k].ndim == 2 and a[k].shape[1] % 256 == 0 and a[k].shape[0] >= 64:
            name = k[: -len(".weight")]
            for suffix, t in formats.quantize_weight(a.pop(k), "w6a8", None).tensors.items():
                a["{}.{}".format(name, suffix)] = t.detach().cpu().contiguous()
            packed += 1
    print("w6a8 layers", packed)
for path, sd in ((path_a, a), (path_b, b)):
    save_file(sd, path)
print("made", len(a), "weights,", changed, "matrices changed")
