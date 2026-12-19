"""Shared setup for the core tests: CPU-only ComfyUI, synthetic models, contract checks."""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # no GPU, ever, in tests ("" is dropped on Windows)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from mqo import comfy_env  # noqa: E402  (does not import torch)

COMFY_ROOT = str(comfy_env.default_root())  # $MQO_COMFY_ROOT, else the platform default

import torch  # noqa: E402


def setup_cpu(nodes: bool = False) -> None:
    """Start ComfyUI on the CPU (idempotent across test modules)."""
    comfy_env.setup(COMFY_ROOT, "cpu", init_nodes=nodes)


def synthetic_tensors(seed: int = 0) -> dict:
    """A small DiT-like state dict: 3 blocks x 4 Linear, plus layers that must stay bf16."""
    g = torch.Generator().manual_seed(seed)

    def w(*shape):
        return (torch.randn(*shape, generator=g) * 0.05).to(torch.bfloat16)

    t = {}
    for b in (0, 1, 10):
        p = f"blocks.{b}"
        t[f"{p}.attn.qkv.weight"] = w(768, 256)
        t[f"{p}.attn.qkv.bias"] = w(768)
        t[f"{p}.attn.proj.weight"] = w(256, 768)
        t[f"{p}.attn.proj.bias"] = w(256)
        t[f"{p}.mlp.fc1.weight"] = w(1024, 256)
        t[f"{p}.mlp.fc2.weight"] = w(256, 1024)
        t[f"{p}.norm1.weight"] = w(256)
    t["final_layer.linear.weight"] = w(64, 256)
    t["img_in.weight"] = w(256, 64)
    t["token_embedding.weight"] = w(100, 256)
    t["scale_shift_table"] = w(2, 256)
    return t


def write_synthetic_model(path, seed: int = 0, metadata=None) -> dict:
    from safetensors.torch import save_file

    t = synthetic_tensors(seed)
    save_file(t, str(path), metadata=metadata or {"format": "pt", "note": "synthetic"})
    return t


def validate_report(tc, report: dict) -> None:
    """Assert ``report`` follows docs/CONTRACTS.md (report.json)."""
    tc.assertEqual(report["schema"], "mqo/1")
    tc.assertEqual(report["kind"], "report")
    for k in ("created", "job_name", "model", "run", "formats", "non_quantizable_bytes",
              "baseline_step_ms", "layers", "notes"):
        tc.assertIn(k, report)
    tc.assertIn("baseline_offloaded_bytes", report)  # new reports always carry it (null if unknown)
    for k in ("name", "source", "sha256", "arch", "total_params", "orig_dtype"):
        tc.assertIn(k, report["model"])
    for k in ("target", "gpu", "compute_capability", "torch", "comfy_version", "comfy_kitchen",
              "duration_s", "cost_usd"):
        tc.assertIn(k, report["run"])
    tc.assertEqual(report["formats"][0], "bf16")
    tc.assertTrue(report["layers"])
    for l in report["layers"]:
        for k in ("name", "block", "kind", "shape", "params", "calls_per_step", "allowed", "bytes",
                  "error", "time_ms"):
            tc.assertIn(k, l)
        tc.assertIn(l["kind"], ("attn_qkv", "attn_out", "mlp_in", "mlp_out", "mod", "embed", "other"))
        tc.assertEqual(l["params"], l["shape"][0] * l["shape"][1])
        tc.assertEqual(l["allowed"][0], "bf16")
        tc.assertEqual(set(l["bytes"]), set(l["allowed"]))
        tc.assertEqual(set(l["error"]), set(l["allowed"]))
        bf16 = dict(l["error"]["bf16"])
        if "model_mse" in bf16:  # the model-output test ran for this layer's group
            tc.assertEqual(bf16.pop("model_mse"), 0.0)
        tc.assertEqual(bf16, {"rel_mse": 0.0, "cosine": 1.0})
        for f in l["allowed"]:
            tc.assertTrue(set(l["error"][f]) >= {"rel_mse", "cosine"})
            tc.assertTrue(set(l["error"][f]) <= {"rel_mse", "cosine", "model_mse"})
        if any("model_mse" in e for e in l["error"].values()):
            tc.assertEqual(l.get("model_status"), "measured")
        if "model_status" in l:
            tc.assertIn(l["model_status"], ("measured", "not_called", "failed"))
            tc.assertIn("model_group", l)
        if l["time_ms"] is not None:
            tc.assertEqual(set(l["time_ms"]), set(l["allowed"]))
    s = report.get("sensitivity")
    if s is not None:
        for k in ("granularity", "formats", "steps", "total_steps", "runs", "parts", "output", "real_kernel",
                  "evaluations", "duration_s", "groups", "notes"):
            tc.assertIn(k, s)
        tc.assertIn(s["output"], ("diffusion_model", "apply_model"))
        for g in s["groups"]:
            tc.assertIn(g["status"], ("measured", "not_called", "failed"))
            for f in s["formats"]:
                if f in g:
                    tc.assertEqual(g["status"], "measured")
                    tc.assertEqual(len(g[f]["by_step"]), len(s["steps"]))
                    tc.assertEqual(len(g[f]["by_part"]), len(s["parts"]))


FAKE_WORKFLOW = {
    "1": {"class_type": "MQOFakeUNETLoader", "inputs": {"unet_name": "placeholder.safetensors"}},
    "2": {"class_type": "MQOFakeText", "inputs": {"text": "orig"}},
    "3": {"class_type": "MQOFakeSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "seed": 0, "steps": 99}},
    "4": {"class_type": "MQOFakeSave", "inputs": {"latent": ["3", 0], "filename_prefix": "mqo_test"}},
}


# Knobs and observations of the fake nodes below (reset by ``reset_fake_state``).
FAKE_STATE = {"patcher": None, "hook_counts": [], "samples": 0, "fail_on_sample": None, "on_sample": None,
              "latents": []}


def reset_fake_state(patcher=None, fail_on_sample=None, on_sample=None) -> dict:
    """``patcher``: object put on the fake model as ``current_patcher``; ``fail_on_sample``: the
    1-based sampler execution that raises. ``hook_counts`` collects the number of forward-pre-hooks
    on the model each time the sampler starts; ``on_sample(n)`` is called at the start of the n-th one.
    ``latents`` collects (a copy of) each finished sampler's output latent."""
    FAKE_STATE.update(patcher=patcher, hook_counts=[], samples=0, fail_on_sample=fail_on_sample,
                      on_sample=on_sample, latents=[])
    return FAKE_STATE


class FakePatcher:
    """Stands in for ComfyUI's ModelPatcher (``model_size`` / ``loaded_size``)."""

    def __init__(self, size=1000, loaded=1000):
        self.size, self.loaded = size, loaded

    def model_size(self):
        return self.size

    def loaded_size(self):
        return self.loaded


def install_fake_nodes():
    """Register tiny fake ComfyUI nodes (loader, text, sampler) and make ``BaseModel.apply_model``
    run a tiny net, so the real executor and the mqo hooks run on the CPU without any model.

    The fake loader builds a net holding the ``blocks.*`` Linear layers of the file it is
    pointed at (resolved through ComfyUI's ``diffusion_models`` folders); only block 0 runs. The
    sampler calls ``apply_model`` twice per step (cond + uncond). Returns a function that undoes everything.
    """
    import comfy.model_base as mb
    import folder_paths
    import nodes
    from safetensors.torch import load_file

    class Net(torch.nn.Module):
        """Nested modules named like the file keys (blocks.0.attn.qkv ...)."""

        def __init__(self, sd):
            super().__init__()
            for k, v in sd.items():
                if k.endswith(".weight") and v.dim() == 2 and k.startswith("blocks."):
                    parts = k[:-7].split(".")
                    cur = self
                    for p in parts[:-1]:
                        if not hasattr(cur, p):
                            setattr(cur, p, torch.nn.Module())
                        cur = getattr(cur, p)
                    lin = torch.nn.Linear(v.shape[1], v.shape[0], bias=False)
                    lin.weight.data = v.float()
                    setattr(cur, parts[-1], lin)

        def forward(self, x):
            b = self.blocks._modules["0"]
            h = b.attn.proj(b.attn.qkv(x))
            return b.mlp.fc2(b.mlp.fc1(h))

    class FakeLoader:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"unet_name": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "mqo/test"

        def load(self, unet_name):
            path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
            obj = object.__new__(mb.BaseModel)
            torch.nn.Module.__init__(obj)
            obj.diffusion_model = Net(load_file(path))
            obj.current_patcher = FAKE_STATE["patcher"]
            return (obj,)

    class FakeText:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"text": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("COND",)
        FUNCTION = "enc"
        CATEGORY = "mqo/test"

        def enc(self, text):
            return (text,)

    class FakeSampler:
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"model": ("MODEL",), "positive": ("COND",), "seed": ("INT", {"default": 0}),
                                 "steps": ("INT", {"default": 4})}}
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "sample"
        CATEGORY = "mqo/test"

        def sample(self, model, positive, seed, steps):
            FAKE_STATE["samples"] += 1
            FAKE_STATE["hook_counts"].append(sum(len(m._forward_pre_hooks) for m in model.diffusion_model.modules()))
            if FAKE_STATE["on_sample"] is not None:
                FAKE_STATE["on_sample"](FAKE_STATE["samples"])
            if FAKE_STATE["fail_on_sample"] == FAKE_STATE["samples"]:
                raise RuntimeError("boom in the sampler")
            g = torch.Generator().manual_seed(seed)
            x = torch.randn(1, 8, 256, generator=g)
            for i in range(steps):
                t = torch.tensor([1.0 - i / steps])
                for _ in range(2):  # cond + uncond
                    with torch.inference_mode():
                        x = x + 0.2 * torch.tanh(model.apply_model(x, t))
            FAKE_STATE.setdefault("latents", []).append(x.clone())
            return ({"samples": x},)

    class FakeSave:
        """Writes a 16x16 PNG made from the latent into ComfyUI's output folder (like SaveImage)."""
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"latent": ("LATENT",), "filename_prefix": ("STRING", {"default": "x"})}}
        RETURN_TYPES = ()
        FUNCTION = "save"
        CATEGORY = "mqo/test"

        def save(self, latent, filename_prefix):
            import numpy as np
            from PIL import Image

            x = latent["samples"].flatten()[:768].float()
            x = (x - x.min()) / (x.max() - x.min() + 1e-6)
            arr = (x.reshape(16, 16, 3) * 255).round().byte().numpy()
            out = folder_paths.get_output_directory()
            n = len([f for f in os.listdir(out) if f.startswith(filename_prefix)])
            name = f"{filename_prefix}_{n:05d}.png"
            Image.fromarray(np.asarray(arr)).save(os.path.join(out, name))
            return {"ui": {"images": [{"filename": name, "subfolder": "", "type": "output"}]}}

    added = {"MQOFakeUNETLoader": FakeLoader, "MQOFakeText": FakeText, "MQOFakeSampler": FakeSampler,
             "MQOFakeSave": FakeSave}
    nodes.NODE_CLASS_MAPPINGS.update(added)
    orig_apply = mb.BaseModel.apply_model
    mb.BaseModel.apply_model = lambda self, x, t, *a, **k: self.diffusion_model(x)

    def restore():
        mb.BaseModel.apply_model = orig_apply
        for k in added:
            nodes.NODE_CLASS_MAPPINGS.pop(k, None)

    return restore


# --- a tiny Flux2-shaped model for the REAL UNETLoader / CFGGuider / SamplerCustomAdvanced path ---
FLUX2_HIDDEN = 256  # head dim 128 -> 2 heads
FLUX2_CTX = 12288   # Flux2 text-conditioning width (txt_in input)


def flux2_tiny_tensors(double: int = 2, single: int = 2, seed: int = 0) -> dict:
    """Keys and shapes of a Flux 2 (Klein-like) checkpoint at hidden size 256."""
    h = FLUX2_HIDDEN
    g = torch.Generator().manual_seed(seed)
    t = {}

    def w(k, o, i):
        t[k + ".weight"] = (torch.randn(o, i, generator=g) * 0.01).to(torch.bfloat16)

    def norm(k):
        t[k] = torch.ones(128, dtype=torch.bfloat16)

    for b in range(double):
        for s in ("img", "txt"):
            p = f"double_blocks.{b}.{s}"
            w(p + "_attn.proj", h, h)
            w(p + "_attn.qkv", 3 * h, h)
            w(p + "_mlp.0", 6 * h, h)
            w(p + "_mlp.2", h, 3 * h)
            for n in ("key", "query"):
                norm(f"{p}_attn.norm.{n}_norm.scale")
    for b in range(single):
        p = f"single_blocks.{b}."
        w(p + "linear1", 9 * h, h)
        w(p + "linear2", h, 4 * h)
        for n in ("key", "query"):
            norm(f"{p}norm.{n}_norm.scale")
    for n, o in (("double_stream_modulation_img.lin", 6), ("double_stream_modulation_txt.lin", 6),
                 ("single_stream_modulation.lin", 3), ("final_layer.adaLN_modulation.1", 2)):
        w(n, o * h, h)
    w("final_layer.linear", 128, h)
    w("img_in", h, 128)
    w("time_in.in_layer", h, 256)
    w("time_in.out_layer", h, h)
    w("txt_in", h, FLUX2_CTX)
    return t


def write_flux2_tiny(path, **kw) -> dict:
    from safetensors.torch import save_file

    t = flux2_tiny_tensors(**kw)
    save_file(t, str(path), metadata={"format": "pt"})
    return t


def flux2_workflow(model_name: str, with_clip: bool = False) -> dict:
    """API workflow: UNETLoader -> CFGGuider -> SamplerCustomAdvanced -> fake output node.

    With ``with_clip`` the conditioning comes from a CLIP-style loader node (id 3) and an encode
    node (id 4) that holds the encoder object, like a real text-encoder workflow.
    """
    wf = _flux2_workflow(model_name)
    if with_clip:
        wf["3"] = {"class_type": "MQOFlux2CLIPLoader", "inputs": {"clip_name": "fake_encoder"}}
        wf["4"] = {"class_type": "MQOFlux2Encode", "inputs": {"clip": ["3", 0], "text": "a"}}
    return wf


def _flux2_workflow(model_name: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model_name, "weight_dtype": "default"}},
        "4": {"class_type": "MQOFlux2Cond", "inputs": {"text": "a"}},
        "6": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0],
                                                    "negative": ["4", 0], "cfg": 1.0}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple",
                                                         "steps": 1, "denoise": 1.0}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "10": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["6", 0], "sampler": ["7", 0], "sigmas": ["8", 0],
            "latent_image": ["10", 0]}},
        "12": {"class_type": "MQOFlux2Out", "inputs": {"x": ["11", 0]}},
    }


def install_flux2_fakes(fail_on_run: int | None = None):
    """Fake conditioning and output nodes for :func:`flux2_workflow`.

    The output node raises on its ``fail_on_run``-th execution (1-based) when given, which is
    after the model was loaded and sampled. Returns ``(restore, state)``; ``state["outputs"]``
    counts output-node executions.
    """
    import nodes

    state = {"outputs": 0, "encoders_created": 0, "encoders": []}

    class Encoder(torch.nn.Module):
        """Stands in for a loaded text encoder: a module in a reference cycle, like a real CLIP."""

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)
            self.me = [self]  # cycle: only the cyclic collector can free it
            state["encoders_created"] += 1
            import weakref

            state["encoders"].append(weakref.ref(self))

    class CLIPLoader:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"clip_name": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("CLIP",)
        FUNCTION = "f"
        CATEGORY = "mqo/test"

        def f(self, clip_name):
            return (Encoder(),)

    class Encode:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"clip": ("CLIP",), "text": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "f"
        CATEGORY = "mqo/test"

        def f(self, clip, text):
            return ([[torch.randn(1, 8, FLUX2_CTX, generator=torch.Generator().manual_seed(0)), {}]],)

    class Cond:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"text": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "f"
        CATEGORY = "mqo/test"

        def f(self, text):
            return ([[torch.randn(1, 8, FLUX2_CTX, generator=torch.Generator().manual_seed(0)), {}]],)

    class Out:
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"x": ("LATENT",)}}
        RETURN_TYPES = ()
        FUNCTION = "f"
        CATEGORY = "mqo/test"

        def f(self, x):
            import folder_paths
            import numpy as np
            from PIL import Image

            state["outputs"] += 1
            if fail_on_run is not None and state["outputs"] == fail_on_run:
                raise RuntimeError("boom in the output node")
            v = x["samples"].flatten()[:768].float()  # an image that depends on model and seed
            v = (v - v.min()) / (v.max() - v.min() + 1e-6)
            arr = (v.reshape(16, 16, 3) * 255).round().byte().numpy()
            name = f"mqo_flux2_{state['outputs']:05d}.png"
            Image.fromarray(np.asarray(arr)).save(os.path.join(folder_paths.get_output_directory(), name))
            return {"ui": {"images": [{"filename": name, "subfolder": "", "type": "output"}]}}

    added = {"MQOFlux2Cond": Cond, "MQOFlux2Out": Out, "MQOFlux2CLIPLoader": CLIPLoader,
             "MQOFlux2Encode": Encode}
    nodes.NODE_CLASS_MAPPINGS.update(added)

    def restore():
        for k in added:
            nodes.NODE_CLASS_MAPPINGS.pop(k, None)

    return restore, state


class BaseModelCounter:
    """Counts live ``comfy.model_base.BaseModel`` objects (weak references, no strong ones)."""

    def __init__(self):
        import weakref

        import comfy.model_base as mb

        self._mb, self._weakref = mb, weakref
        self.refs = []
        self._orig = mb.BaseModel.__init__
        counter = self

        def init(model, *a, **k):
            counter._orig(model, *a, **k)
            counter.refs.append(counter._weakref.ref(model))

        mb.BaseModel.__init__ = init

    @property
    def live(self) -> int:
        return sum(r() is not None for r in self.refs)

    def close(self) -> None:
        self._mb.BaseModel.__init__ = self._orig
