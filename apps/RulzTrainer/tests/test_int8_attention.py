"""sample_int8_attention: INT8 attention for MiniMax-H3-Image renders. Off by default and then nothing changes; on, only
a render (never a training step) runs it, a missing or failing kernel falls back to normal attention with one warning,
and the switch costs the compiled training graphs nothing. The kernel (comfy-kitchen, CUDA) is stood in for on CPU by
the pure-torch reference."""
import logging
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import int8_attention as I8  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.h3 import model as M  # noqa: E402
from rulztrainer.h3 import single_file as HSF  # noqa: E402
from rulztrainer.h3image.sampler import sample  # noqa: E402

from test_h3image import HEADS, pair  # noqa: E402


@pytest.fixture(autouse=True)
def _reset():
    I8.configure(False)
    I8._STATE.update(fn=None, broken=False)
    I8._WARNED.clear()
    yield
    I8.configure(False)
    I8._STATE.update(fn=None, broken=False)
    I8._WARNED.clear()


class FakeKernel:
    """Stands in for comfy_kitchen.int8_attention: the pure-torch reference, counting its calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, q, k, v, scale=None, attn_mask=None):
        self.calls += 1
        return I8.reference(q, k, v, mask=attn_mask, scale=scale)


def with_kernel(monkeypatch, fn):
    monkeypatch.setattr(I8, "_load_kernel", lambda device: (fn, "") if fn is not None else (None, "no kernel here"))


def render(model, seed=3, steps=HEADS):
    enc, mask = torch.randn(1, 5, 40, generator=torch.Generator().manual_seed(1)), torch.ones(1, 5, dtype=torch.bool)
    return sample(model, enc, mask, None, None, width=64, height=96, steps=steps, seed=seed, device="cpu")


def int8_model(seed=9):
    model = pair(seed)[0]
    # as load_transformer_file sets it for a file whose blocks ask for INT8 attention (not the token refiner's)
    model.comfy_int8_attention = frozenset(f"blocks.{i}.attn" for i in range(len(model.blocks)))
    return model


def flags(model):
    """The blocks' attention flags, then the token refiner's."""
    return [b.attn.int8_attn for b in model.blocks] + [b.attn.int8_attn for b in model.token_refiner.blocks][:1]


def rel_err(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


# ---------------------------------------------------------------- the reference maths
@pytest.mark.parametrize("dim,length", [(128, 200), (64, 130), (32, 50)])
def test_reference_is_close_to_exact_attention(dim, length):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, length, dim) for _ in range(3))
    got, want = I8.reference(q, k, v), F.scaled_dot_product_attention(q, k, v)
    assert got.shape == want.shape and 0 < rel_err(got, want) < 0.04  # int8 Q/K/V, uint8 P: ~1-2%, never exact


def test_reference_honours_a_key_mask_and_dtype():
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 40, 64, dtype=torch.bfloat16) for _ in range(3))
    mask = torch.ones(1, 1, 1, 40, dtype=torch.bool)
    mask[..., -9:] = False
    got = I8.reference(q, k, v, mask=mask)
    want = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask)
    assert got.dtype == torch.bfloat16 and rel_err(got, want) < 0.05
    # the masked keys are out of the softmax: the result is near attention over the first 31 keys alone
    short = F.scaled_dot_product_attention(q[:, :, :, :].float(), k[:, :, :31].float(), v[:, :, :31].float())
    assert rel_err(got, short) < 0.05


# ---------------------------------------------------------------- off by default: nothing changes
def test_setting_is_off_by_default_and_travels_with_remote_renders():
    from rulztrainer import remoterender

    assert TrainConfig().sample_int8_attention is False
    assert TrainConfig.from_dict({"sample_int8_attention": True}).sample_int8_attention is True
    assert "sample_int8_attention" in remoterender.RECIPE_FIELDS
    assert "int8_attention.py" in remoterender.RENDER_SOURCES
    assert M.Attention.int8_attn is False


def test_off_never_touches_the_kernel_and_the_render_is_the_same(monkeypatch):
    def boom(device):
        raise AssertionError("the kernel was looked up with the setting off")

    monkeypatch.setattr(I8, "_load_kernel", boom)
    model = int8_model()
    first = render(model)
    assert flags(model) == [False] * 3 and render(model).equal(first)


# ---------------------------------------------------------------- on: renders only
def test_on_runs_the_kernel_for_a_render_and_restores_the_flags(monkeypatch):
    fake = FakeKernel()
    with_kernel(monkeypatch, fake)
    model = int8_model()
    plain = render(model)
    I8.configure(True)
    got = render(model)
    assert fake.calls == len(model.blocks) * HEADS  # every block's attention, every step, the refiner's not
    assert flags(model) == [False] * 3  # back off after the render
    assert not got.equal(plain) and rel_err(got, plain) < 0.1  # int8 numerics: close, not equal


def test_flags_are_on_inside_the_scope_and_a_training_step_never_uses_it(monkeypatch):
    fake = FakeKernel()
    with_kernel(monkeypatch, fake)
    I8.configure(True)
    model = int8_model()
    x, enc = torch.randn(1, 24, 4, 4), torch.randn(1, 6, 40)
    with I8.sample_scope(model, "cpu") as active:
        assert active and flags(model) == [True, True, False]
        with torch.enable_grad():  # a step with gradients inside a render's scope: still normal attention
            model(x, 500.0, enc, None)
        assert fake.calls == 0
        with torch.no_grad():
            model(x, 500.0, enc, None)
        assert fake.calls > 0
    assert flags(model) == [False] * 3
    calls = fake.calls
    with torch.no_grad():  # outside the scope (a no-grad step of the training process): normal attention
        model(x, 500.0, enc, None)
    assert fake.calls == calls


def test_a_render_that_raises_leaves_the_flags_off(monkeypatch):
    with_kernel(monkeypatch, FakeKernel())
    I8.configure(True)
    model = int8_model()
    with pytest.raises(RuntimeError, match="stop"):
        with I8.sample_scope(model, "cpu"):
            raise RuntimeError("stop")
    assert flags(model) == [False] * 3


# ---------------------------------------------------------------- fallbacks: one warning, never a failure
def test_missing_kernel_falls_back_with_one_warning(monkeypatch, caplog):
    with_kernel(monkeypatch, None)
    model = int8_model()
    plain = render(model)
    I8.configure(True)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        first, second = render(model), render(model)
    assert first.equal(plain) and second.equal(plain)  # normal attention, exactly
    warned = [r for r in caplog.records if "sample_int8_attention" in r.getMessage()]
    assert len(warned) == 1 and "no kernel here" in warned[0].getMessage()
    assert flags(model) == [False] * 3


def test_comfy_kitchen_not_installed_is_a_fallback_too(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy_kitchen", None)  # import raises ImportError
    fn, why = I8._load_kernel("cpu")
    assert fn is None and "pip install comfy-kitchen" in why
    I8.configure(True)
    model = int8_model()
    with I8.sample_scope(model, "cpu") as active:
        assert active is False and flags(model) == [False] * 3


def test_a_kernel_error_at_run_time_falls_back_for_the_rest_of_the_process(monkeypatch, caplog):
    def broken(q, k, v, scale=None, attn_mask=None):
        raise RuntimeError("CUDA error: invalid configuration")

    with_kernel(monkeypatch, broken)
    model = int8_model()
    plain = render(model)
    I8.configure(True)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert render(model).equal(plain)
        assert render(model).equal(plain)
    assert len([r for r in caplog.records if "kernel failed" in r.getMessage()]) == 1
    assert I8._STATE["broken"] is True and I8.kernel_for("cpu") is None


def test_a_model_without_the_files_attention_config_stays_on_normal_attention(monkeypatch, caplog):
    fake = FakeKernel()
    with_kernel(monkeypatch, fake)
    I8.configure(True)
    model = pair(9)[0]  # no comfy_int8_attention: a folder or a bf16 file ComfyUI would not run with INT8 attention
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        render(model)
        render(model)
    assert fake.calls == 0
    assert len([r for r in caplog.records if "does not come from a file whose blocks" in r.getMessage()]) == 1


# ---------------------------------------------------------------- reading the file
def test_the_file_header_tells_whether_it_asks_for_int8_attention(tmp_path):
    import json

    from safetensors.torch import save_file

    def cfg_tensor(obj):
        return torch.tensor(list(json.dumps(obj).encode()), dtype=torch.uint8)

    key = "diffusion_model.blocks.0.attn.comfy_attention.config"
    yes = tmp_path / "yes.safetensors"
    save_file({key: cfg_tensor({"attention": "comfy_kitchen_int8"}), "x": torch.zeros(1)}, str(yes))
    as_list = tmp_path / "list.safetensors"
    save_file({key: cfg_tensor([{"attention": "comfy_kitchen_sol"}, {"attention": "comfy_kitchen_int8"}])}, str(as_list))
    other = tmp_path / "other.safetensors"
    save_file({key: cfg_tensor({"attention": "comfy_kitchen_sol"})}, str(other))
    none = tmp_path / "none.safetensors"
    save_file({"x": torch.zeros(1)}, str(none))
    junk = tmp_path / "junk.safetensors"
    save_file({key: torch.zeros(37, dtype=torch.uint8)}, str(junk))  # (the test fixtures' placeholder)
    assert HSF.int8_attention_modules(yes) == {"blocks.0.attn"} and HSF.int8_attention_modules(as_list) == {"blocks.0.attn"}
    assert not any(HSF.int8_attention_modules(p) for p in (other, none, junk, tmp_path / "missing.safetensors"))


# ---------------------------------------------------------------- torch.compile
def test_switching_does_not_recompile_the_training_graph(monkeypatch):
    import torch._dynamo as dynamo
    from torch._dynamo.testing import CompileCounter

    dynamo.reset()
    I8._STATE["fn"] = lambda q, k, v, attn_mask=None: I8.reference(q, k, v, mask=attn_mask)  # (no call counter: a
    torch.manual_seed(0)                                                                      # counter would recompile)
    attn = M.Attention(48, 2, 32).float()
    counter = CompileCounter()
    run = torch.compile(attn, backend=counter)
    x = torch.randn(1, 24, 48)
    train = lambda: run(x).sum().backward()  # noqa: E731
    render_ = lambda: run(x)  # noqa: E731
    train()
    base = counter.frame_count
    assert base >= 1
    train()
    assert counter.frame_count == base  # nothing new for a second training step
    with torch.no_grad():
        plain = render_()
    after_plain_render = counter.frame_count  # the no-grad graph, setting off
    attn.int8_attn = True
    with torch.no_grad():
        int8 = render_()
    after_int8_render = counter.frame_count
    assert after_int8_render > after_plain_render and not torch.equal(int8, plain)  # a render with INT8 attention takes its own graph...
    attn.int8_attn = False
    train()
    with torch.no_grad():
        render_()
    attn.int8_attn = True
    with torch.no_grad():
        render_()
    attn.int8_attn = False
    train()
    assert counter.frame_count == after_int8_render  # ...and switching back and forth reuses the graphs from before
    dynamo.reset()


# ---------------------------------------------------------------- scripts/check_int8_attention.py
def _script():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_int8_attention.py"
    spec = importlib.util.spec_from_file_location("check_int8_attention", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # nothing may run at import: no model, no GPU, no argument parsing
    return mod


def test_check_script_imports_quietly_and_computes_psnr(capsys):
    import numpy as np

    mod = _script()
    assert capsys.readouterr().out == ""
    a = np.full((8, 8, 3), 100, dtype=np.uint8)
    assert mod.psnr(a, a) == float("inf")
    b = a.copy()
    b[:] = 110  # MSE 100: 10 * log10(255^2 / 100) = 28.13 dB
    assert mod.psnr(a, b) == pytest.approx(28.1308, abs=1e-3)
    with pytest.raises(ValueError, match="differ in size"):
        mod.psnr(a, a[:4])
    args = mod.parse_args(["model.safetensors", "--prompt", "x", "--seed", "7", "--comfy-image", "c.png"])
    assert (args.seed, args.width, args.steps, args.lora, args.comfy_image) == (7, 1024, 6, "", "c.png")
    cfg = mod.build_config(args)
    assert cfg.arch_name() == "minimax_h3_image" and cfg.sample_int8_attention is False


def test_a_failure_outside_attend_drops_the_kernel_and_renders_again_plainly(monkeypatch, caplog):
    # In a compiled block the kernel runs inside the graph, outside attend()'s try: here a kernel that "succeeds" with
    # a wrong-shaped result makes the block fail after attend() returned, as such an error would surface.
    def bad_shape(q, k, v, scale=None, attn_mask=None):
        return q[..., :1]

    with_kernel(monkeypatch, bad_shape)
    model = int8_model()
    plain = render(model)
    I8.configure(True)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        assert render(model).equal(plain)  # the same start noise, normal attention
    assert I8._STATE["broken"] is True and flags(model) == [False] * 3
    assert len([r for r in caplog.records if "kernel failed" in r.getMessage()]) == 1


def test_an_error_with_the_setting_off_is_not_swallowed(monkeypatch):
    model = int8_model()
    monkeypatch.setattr(model, "forward", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("model broke")))
    with pytest.raises(RuntimeError, match="model broke"):
        render(model)
