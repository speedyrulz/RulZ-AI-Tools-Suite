"""The golden outputs of Ostris MGIT from ostris' own code, which tests/test_mgit_*.py run rulztrainer/mgit against.

To (re)write mgit_golden.pt, from apps/RulzTrainer:
    python tests/fixtures/mgit/make_mgit_golden.py PATH_TO/modeling_ostris_mgit.py PATH_TO_ai-toolkit
(the model card's file from huggingface.co/ostris/ostris_mgit_preview, and an ostris/ai-toolkit checkout). ai-toolkit's
package needs its whole trainer, so small stand-ins take the place of `toolkit.*`; the model's own files run as they
are, its get_llm_loss included. The tiny checkpoint of tiny.py on the CPU: the transformer in fp32, the tiny decoder's
pictures and the feature loss in fp64. That random decoder magnifies fp32's rounding (by 0.003 of a picture's range), which
changes with the number of CPU threads."""
import importlib.util
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import tiny  # noqa: E402

GOLDEN = HERE / "mgit_golden.pt"
SEED = 42
SAMPLE = dict(num_inference_steps=7, guidance_scale=3.5, temperature=1.0, temperature_end=0.2, seed=SEED)


def load_card(path: Path):
    spec = importlib.util.spec_from_file_location("modeling_ostris_mgit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Stub(types.ModuleType):
    """A toolkit module: every name in it is an empty class (the model's files only name them at import)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


def load_aitk(root: Path):
    """ai-toolkit's ostris_mgit package -> its module ostris_mgit.py (codes, latent_di, siglip_loss, transformer in
    .src)."""
    for name in ("toolkit", "toolkit.accelerator", "toolkit.advanced_prompt_embeds", "toolkit.basic",
                 "toolkit.config_modules", "toolkit.metadata", "toolkit.models", "toolkit.models.base_model",
                 "toolkit.models.FakeVAE", "toolkit.models.v2", "toolkit.models.v2._mixin",
                 "toolkit.models.v2.resolver", "toolkit.samplers", "toolkit.samplers.custom_flowmatch_sampler",
                 "toolkit.util", "toolkit.util.quantize", "toolkit.util.streamed_safetensors"):
        module = _Stub(name)
        module.__path__ = []
        sys.modules[name] = module
    folder = root / "extensions_built_in" / "diffusion_models" / "ostris_mgit"
    package = types.ModuleType("aitk_mgit")
    package.__path__ = [str(folder)]
    sys.modules["aitk_mgit"] = package
    return importlib.import_module("aitk_mgit.ostris_mgit")


def card_model(card):
    state = {k: v for k, v in tiny.state().items() if not k.startswith((*card.SKIPPED, card.VISION_PREFIX))}
    tok = {k[len("tokenizer_di."):]: v for k, v in state.items() if k.startswith("tokenizer_di.")}
    shapes = {k[len("model."):]: tuple(v.shape) for k, v in state.items() if k.startswith("model.")}
    model = card.OstrisMGIT(shapes, card.tokenizer_config_from_state(tok), True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def aitk_model(aitk, checkpoint: Path):
    """(the trainer's model object without its trainer, with the tiny transformer, tokenizer and SigLIP in it)"""
    from aitk_mgit.src.latent_di import load_latent_di
    from aitk_mgit.src.siglip_loss import SiglipFeatureLoss
    from aitk_mgit.src.transformer import SKIPPED_PREFIXES, MGITTransformer

    state = {k: v for k, v in tiny.state().items() if not k.startswith(SKIPPED_PREFIXES)}
    net = MGITTransformer.from_state(state).eval().requires_grad_(False)
    loss = SiglipFeatureLoss.__new__(SiglipFeatureLoss)
    loss.encoder = tiny.siglip().requires_grad_(False)
    loss.patch = 16
    m = aitk.OstrisMGITModel.__new__(aitk.OstrisMGITModel)
    m.__dict__.update(device_torch=torch.device("cpu"), model=net, model_unwrapped=net, siglip_loss=loss,
                      code_tokenizer=load_latent_di(str(checkpoint), "cpu", "tokenizer_di."),
                      tokenizer=types.SimpleNamespace(pad_token_id=0), vision_state={}, vision_tower=None,
                      _vision_ids={}, timestep_shift=1.0, first_timestep_chance=0.0, code_siglip_loss_weight=1.0,
                      siglip_loss_cutoff=tiny.CUTOFF, use_as_control_chance=0.0, additional_loss_logs={})
    return m


def aitk_loss(m, data, masked, weight: float = 1.0):
    """get_llm_loss itself on tiny's pictures and prompts, with the hidden codes given -> (loss, logs, {name: grad})"""
    names = ("layers.0.self_attn.q_proj.weight", "layers.1.self_attn.v_proj.weight", "layers.0.mlp.down_proj.weight")
    params = {n: m.model.get_submodule("model.language_model." + n[: -len(".weight")]).weight for n in names}
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    m._train_code_mask = lambda indices: masked
    m.code_siglip_loss_weight = weight
    rows = [ids[:n] for ids, n in zip(data["ids"], tiny.TEXT_LENS)]
    batch = types.SimpleNamespace(tensor=data["images"], prompt_embeds=types.SimpleNamespace(text_embeds=rows))
    loss = m.get_llm_loss(batch)
    loss.backward()
    # (a part of each gradient is enough, and keeps the file small)
    return loss.detach(), dict(m.additional_loss_logs), {n: p.grad[::4, ::4].clone() for n, p in params.items()}


def make(card_path: Path, aitk_root: Path, checkpoint: Path) -> dict:
    card, aitk = load_card(card_path), load_aitk(aitk_root)
    data, (h, w), g = tiny.inputs(), tiny.GRID, tiny.GROUPS
    theirs = card_model(card)
    m = aitk_model(aitk, checkpoint)
    out = {}
    from aitk_mgit.src.codes import halton_mask, halton_rank, straight_through_digits
    from aitk_mgit.src.latent_di import FSQuantizer

    # the checkpoint's own quantizer buffers are ostris' (tiny.py gets them from the port)
    for name, value in FSQuantizer(tiny.LEVELS, tiny.GROUPS).state_dict().items():
        assert torch.equal(value, tiny.state()["tokenizer_di.quantizer." + name]), name
    logits = torch.randn(5, tiny.CODEBOOK, generator=torch.Generator().manual_seed(3)).requires_grad_(True)
    pull = torch.randn(5, sum(tiny.LEVELS), generator=torch.Generator().manual_seed(4))
    digits = straight_through_digits(logits, tiny.LEVELS)
    (digits * pull).sum().backward()
    out["digits"], out["digits_grad"] = digits.detach(), logits.grad.clone()
    with torch.no_grad():
        # the tokenizer
        codes = m.code_tokenizer.encode(data["images"])
        assert torch.equal(codes, theirs.tokenizer_di.encode(data["images"]))
        out["codes"] = codes
        m.code_tokenizer.double()
        m.siglip_loss.encoder.double()
        m.code_tokenizer.encode = lambda images: codes  # (get_llm_loss gives it fp32 pictures; the codes are these)
        out["decoded"] = m.code_tokenizer.decode(codes)[:, :, ::3, ::3]
        # the order and the mask
        gen = torch.Generator().manual_seed(SEED)
        out["place"] = halton_rank(h, w, g, 2, gen).argsort(1).argsort(1)
        torch.manual_seed(SEED)
        masked = halton_mask(torch.tensor(tiny.SHARES)[:, None], h, w, g, torch.device("cpu"))
        out["masked"] = masked
        # the model: as one sequence, and over the cached text
        known = ~masked.view_as(codes)
        out["states"] = m.model.forward_joint(codes, known, data["ids"], data["valid"])
        out["states_cached"] = theirs(codes, known, theirs.encode_text(data["ids"], data["valid"]))
        out["features"] = m.siglip_loss.features(data["images"])
    out["loss"], out["logs"], out["grads"] = aitk_loss(m, data, masked)
    out["loss_ce"], out["logs_ce"], out["grads_ce"] = aitk_loss(m, data, masked, weight=0.0)
    # the sampler: the model card's generate, two pictures of one seed, the second prompt padded
    theirs.encode_prompt = lambda prompts, image=None, max_text_tokens=256: (
        theirs.encode_text(data["ids"], data["valid"]) if prompts[0] else theirs.encode_text(data["ids"][:, :3]))
    out["sampled"] = theirs.generate(["a", "b"], "", height=h * 16, width=w * 16, output_type="codes", **SAMPLE)
    out["sampled_no_cfg"] = theirs.generate(["a", "b"], "", height=h * 16, width=w * 16, output_type="codes",
                                            **{**SAMPLE, "guidance_scale": 1.0})
    # a grid whose draws of a step fill several logits chunks (2048 codes): the order the draws are handed out in counts
    (big_h, big_w), big = tiny.BIG_GRID, {**SAMPLE, "num_inference_steps": 3}
    out["sampled_big"] = theirs.generate(["a", "b"], "", height=big_h * 16, width=big_w * 16, output_type="codes",
                                         **big).to(torch.uint8)
    return out


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        golden = make(Path(sys.argv[1]), Path(sys.argv[2]), tiny.write(Path(tmp) / "tiny.safetensors"))
    import transformers

    golden["torch"], golden["transformers"] = str(torch.__version__), transformers.__version__
    torch.save(golden, GOLDEN)
    print("wrote", GOLDEN, GOLDEN.stat().st_size, {k: tuple(v.shape) for k, v in golden.items() if hasattr(v, "shape")},
          golden["logs"], golden["logs_ce"])
