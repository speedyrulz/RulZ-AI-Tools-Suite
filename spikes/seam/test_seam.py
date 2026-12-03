"""Layer seam (plan 5.3) on tiny random models of each family, CPU fp32. See layerseam.py for the mechanism.

Run (from the worktree root):
  CUDA_VISIBLE_DEVICES=-1 apps/rulz-llm-trainer/.venv/Scripts/python -m pytest apps/rulz-llm-trainer/spikes/seam -q
"""
from __future__ import annotations

import os

import pytest
import torch
from torch import nn

import checks as C
import families as F
from layerseam import (DeviceMover, LayerSeam, SeamBlockSwap, SeamOwner, assert_plain, expert_params, find_decoder,
                       foreign_tensors, kernel_state, linear_names, plain_tensor_attributes, tail_modules,
                       tied_embeddings)
from rulzllm.common.blockswap import BlockSwap, frozen_block_gb
from rulzllm.common.checkpointing import set_kept_blocks

ALL = list(F.FAMILIES)
MOE = [k for k, f in F.FAMILIES.items() if f.moe]
HYBRID = [k for k, f in F.FAMILIES.items() if f.hybrid]
TOL = 1e-5  # largest gradient difference allowed, relative to the tensor's largest gradient (fp32, CPU)


@pytest.fixture(autouse=True)
def _cpu_only():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    assert not torch.cuda.is_available()


def _baseline(fam, b, **kw):
    model = F.build(fam, **kw)
    loss = C.step(model, b)
    return loss, C.grads(model)


# ------------------------------------------------------------------------------------------------- (a) layer list
@pytest.mark.parametrize("fam", ALL)
def test_find_decoder_layers(fam):
    model = F.build(fam)
    decoder, layers, path = find_decoder(model)
    assert path == "model.layers"
    assert isinstance(layers, nn.ModuleList) and len(layers) == model.config.num_hidden_layers
    names = [n for n, _ in tail_modules(model, decoder)]
    assert names == ["norm", "lm_head"]
    # Gemma 4 and Granite tie the LM head to the input embedding: head and embedding must share a card
    assert tied_embeddings(model) == bool(model.config.tie_word_embeddings)
    if tied_embeddings(model):
        seam = LayerSeam(model)
        with pytest.raises(ValueError, match="tied"):
            DeviceMover(seam, ["cpu"] * len(layers), tail_device="cuda:1").install()
    assert not any("mtp" in n for n, _ in model.named_modules())  # MTP heads are not built (keys ignored on load)


# ------------------------------------------------------------------------------- (b) our checkpoint, grads equal
@pytest.mark.parametrize("fam", ALL)
def test_checkpoint_all_layers_same_grads(fam):
    b = F.batch()
    loss0, g0 = _baseline(fam, b)
    model, seam = C.seam_model(fam)
    loss1 = C.step(model, b)
    g1 = C.grads(model)
    n = len(seam.layers)
    assert seam.calls == {i: 1 for i in range(n)}  # our function was used for every layer
    assert seam.runs == {i: 2 for i in range(n)}  # forward + recomputation in the backward
    assert torch.equal(loss0, loss1)
    d, where = C.max_diff(g0, g1)
    assert d <= TOL, (d, where)
    assert set(g1) == set(C.trainable(model))  # every trainable tensor got a gradient
    assert C.zero_grads(g1) == []


@pytest.mark.parametrize("fam", ["qwen3", "gemma4", "qwen36_27b", "qwen36_35b_a3b", "gemma4_e2b"])
def test_kept_layers_run_once(fam):
    b = F.batch()
    _, g0 = _baseline(fam, b)
    model, seam = C.seam_model(fam)
    n = len(seam.layers)
    kept = set_kept_blocks(seam.decoder, [n - 2, n - 1])
    assert kept == 2
    C.step(model, b)
    assert seam.runs == {i: (1 if i >= n - 2 else 2) for i in range(n)}
    d, where = C.max_diff(g0, C.grads(model))
    assert d <= TOL, (d, where)


@pytest.mark.parametrize("fam", ["qwen3", "gemma4", "granite41", "qwen36_27b"])
def test_save_attention_same_grads(fam):
    b = F.batch()
    _, g0 = _baseline(fam, b)
    model, seam = C.seam_model(fam, SeamOwner(save_attention=True))
    C.step(model, b)
    assert seam.runs == {i: 2 for i in range(len(seam.layers))}
    d, where = C.max_diff(g0, C.grads(model))
    assert d <= TOL, (d, where)


@pytest.mark.parametrize("fam", ALL)
def test_offload_hooks_see_only_positional_inputs(fam):
    """ActivationOffload's saved-tensor hooks sit around checkpoint(); they must see the layer's positional inputs
    (hidden states, plus Gemma E2B's per-layer input) and nothing else: masks and rotary tables stay put."""
    rec = C.RecordingOffload()
    model, seam = C.seam_model(fam, SeamOwner(activation_offload=rec))
    positional: dict[int, list[int]] = {}
    seam.on_enter = lambda i, fn, args: positional.setdefault(i, []).extend(
        id(a) for a in args if isinstance(a, torch.Tensor))
    C.step(model, F.batch())
    seen = [id(t) for t in rec.packed]
    want = [x for i in sorted(positional) for x in positional[i]]
    assert seen == want


@pytest.mark.parametrize("fam", ALL)
def test_eval_and_no_grad_bypass_the_seam(fam):
    model, seam = C.seam_model(fam)
    b = F.batch()
    with torch.no_grad():
        model(**b)
    model.eval()
    model(**b)
    assert seam.calls == {}


# ------------------------------------------------------------------------------- (d) per-layer hooks and block swap
@pytest.mark.parametrize("fam", ["qwen3", "gemma4", "qwen36_35b_a3b"])
def test_module_hooks_do_not_run_in_recomputation(fam):
    """The reason BlockSwap cannot keep its plain module hooks: transformers checkpoints `forward`, inside
    `__call__`, so module hooks fire once per step while the layer body runs twice."""
    for use_seam in (False, True):
        model = F.build(fam)
        _, layers, _ = find_decoder(model)
        counts = [0] * len(layers)
        for i, layer in enumerate(layers):
            layer.register_forward_pre_hook(lambda m, a, i=i: counts.__setitem__(i, counts[i] + 1))
        if use_seam:
            seam = LayerSeam(model).enable_checkpointing()
            C.step(model, F.batch())
            assert seam.runs == {i: 2 for i in range(len(layers))}
        else:
            with C.hf_default_checkpointing(model):
                C.step(model, F.batch())
        assert counts == [1] * len(layers)


def _poisoned(cls):
    """A block swap whose release installs NaN weights instead of the RAM copies. On the CPU a real swap is a no-op
    (cpu -> cpu), so this is what makes a missed swap-in visible: a layer that runs without its _pre gets NaN weights
    and the gradients turn NaN."""

    class Poisoned(cls):
        def _release(self, i):
            for mod, name, is_buf, cpu in self.entries[i]:
                from rulzllm.common.blockswap import _set

                _set(mod, name, is_buf, torch.full_like(cpu, float("nan")))
            self.installed.discard(i)

    return Poisoned


@pytest.mark.parametrize("fam", ["qwen3", "gemma4", "granite41", "qwen36_27b", "qwen36_35b_a3b", "gemma4_26b_a4b"])
def test_blockswap_through_seam(fam):
    b = F.batch()
    ref = F.build(fam)
    C.attach_lora_like(ref)
    C.step(ref, b)
    g0 = C.grads(ref)

    model = F.build(fam)
    C.attach_lora_like(model)
    seam = LayerSeam(model).enable_checkpointing()
    assert frozen_block_gb(seam.decoder)[0] > 0  # RulZ AI Trainer's helper reads the HF decoder's .layers
    swap = _poisoned(SeamBlockSwap)(seam, [0, 1], "cpu")
    assert swap.bytes > 0  # frozen weights of layers 0 and 1 are held by the swap
    for i in (0, 1):
        swap._release(i)  # start poisoned: every run of layers 0-1 must swap in first
    C.step(model, b)
    assert swap.pre_calls == 4  # 2 swapped layers x (forward + recomputation)
    d, where = C.max_diff(g0, C.grads(model))
    assert d <= TOL, (d, where)
    swap.pre_calls = 0
    with torch.no_grad():
        out = model(**b)
    assert torch.isfinite(out.logits).all()
    assert swap.pre_calls == 2  # eval path: the module-hook twin streams the weights in once
    assert seam.calls == {i: 1 for i in range(len(seam.layers))}  # (from the training step only)


def test_plain_blockswap_hooks_miss_the_recomputation():
    """Control for the test above: RulZ AI Trainer's BlockSwap with its own module hooks, under the seam, leaves the
    recomputation with released (here: NaN) weights."""
    model = F.build("qwen3")
    C.attach_lora_like(model)
    seam = LayerSeam(model).enable_checkpointing()
    swap = _poisoned(BlockSwap)(seam.decoder, [0, 1], "cpu")
    for i in (0, 1):
        swap._release(i)
    loss = C.step(model, F.batch())
    assert torch.isfinite(loss)  # the forward itself swapped in
    g = C.grads(model)
    assert any(torch.isnan(v).any() for v in g.values())


# ----------------------------------------------------------------------------------------- (c) device pre-hooks
@pytest.mark.parametrize("fam", ALL)
def test_device_hook_replaces_every_tensor(fam):
    """With a transform that copies (clone), the layer must only ever see the hook's copies, and grads still match:
    the hook can replace every tensor argument, and the model reads no tensor it was not handed."""
    b = F.batch()
    _, g0 = _baseline(fam, b)
    model, seam = C.seam_model(fam)
    n = len(seam.layers)
    copies = []

    def clone(t, dev):
        copies.append(t)
        return t.clone()

    mover = DeviceMover(seam, ["cpu"] * n, transform=clone).install()
    stray, checked = [], []

    def check(i, fn, args):
        for path, t in _all_tensors(args, fn.keywords):
            checked.append(path)
            if id(t) not in mover.produced:
                stray.append((i, path, list(t.shape)))

    seam.on_enter = check
    C.step(model, b)
    assert stray == []
    d, where = C.max_diff(g0, C.grads(model))
    assert d <= TOL, (d, where)
    # every source tensor is copied exactly once per forward: shared kwargs once per device, not once per layer
    assert len(copies) == len({id(t) for t in copies})
    assert any("position_embeddings" in p for p in checked)
    if fam == "gemma4_e2b":  # the reuse layers read K/V from the shared mapping; those went through the hook too
        assert any("shared_kv_states" in p for p in checked)


def _all_tensors(args, kwargs):
    from layerseam import _tensors

    return _tensors(args, "args") + _tensors(kwargs, "kwargs")


@pytest.mark.parametrize("fam", ALL)
def test_no_hidden_tensors(fam):
    """Every tensor a layer's ops read is its own parameter/buffer, reachable from its arguments, or made in the
    call: nothing a device hook could miss."""
    model = F.build(fam)
    calls = C.capture_layer_calls(model, F.batch())
    _, layers, _ = find_decoder(model)
    for i, (args, kwargs) in enumerate(calls):
        assert foreign_tensors(layers[i], args, kwargs) == [], i
    assert plain_tensor_attributes(model) == []


# ----------------------------------------------------------------------------------------------- module structure
@pytest.mark.parametrize("fam", MOE)
def test_moe_experts_fused_3d_and_routed(fam):
    model = F.build(fam)
    _, layers, _ = find_decoder(model)
    ex = expert_params(layers[0])
    names = {n.split("experts.")[-1]: s for n, s, _ in ex if "experts." in n}
    cfg = model.config
    e, h = cfg.num_experts, cfg.hidden_size
    i = cfg.moe_intermediate_size
    assert names == {"gate_up_proj": [e, 2 * i, h], "down_proj": [e, h, i]}
    hits = C.experts_hit(model, F.batch())
    assert hits and min(hits) >= 4  # routing spreads over several of the 8 experts
    assert not any("experts" in n for n, _ in linear_names(layers[0]))  # routed experts are not nn.Linear


@pytest.mark.parametrize("fam", MOE)
@pytest.mark.parametrize("impl", ["eager", "grouped_mm"])
def test_moe_experts_implementation_grads(fam, impl):
    """The seam gives the same grads as no checkpointing under either experts implementation. (eager and grouped_mm
    differ from each other by float summation order; that gap is recorded in the report, not tested here.)"""
    b = F.batch()
    _, g0 = _baseline(fam, b, experts_implementation=impl)
    model, seam = C.seam_model(fam, experts_implementation=impl)
    assert model.config._experts_implementation == impl
    C.step(model, b)
    d, where = C.max_diff(g0, C.grads(model))
    assert d <= TOL, (d, where)


# ------------------------------------------------------------------------------------------------- use_kernels
def _save_tiny(fam, tmp_path):
    model = F.build(fam)
    model.save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.parametrize("fam", ["qwen3", "qwen36_27b", "qwen36_35b_a3b", "gemma4_26b_a4b"])
def test_use_kernels_false_leaves_plain_modules(fam, tmp_path):
    import transformers

    path = _save_tiny(fam, tmp_path)
    cls = getattr(transformers, F.FAMILIES[fam].causal_lm)
    m = cls.from_pretrained(path, use_kernels=False, dtype=torch.float32)
    m.train()  # train() re-kernelizes when use_kernels is on; must not here
    assert_plain(m)
    s = kernel_state(m)
    assert s["use_kernels"] is False and s["instance_forward_replaced"] == []


def test_use_kernels_default_is_on(tmp_path):
    """Without use_kernels, from_pretrained kernelizes (the `kernels` package is installed). On the CPU the default
    mapping has no entries, so nothing is replaced; on CUDA the hub kernels would be loaded (GPU run to confirm)."""
    import transformers

    path = _save_tiny("qwen3", tmp_path)
    m = transformers.Qwen3ForCausalLM.from_pretrained(path, dtype=torch.float32)
    s = kernel_state(m)
    assert s["use_kernels"] is True
    assert s["instance_forward_replaced"] == []  # CPU: no mapping, original forward kept
    with pytest.raises(RuntimeError):
        assert_plain(m)  # the check flags it anyway: use_kernels is on


def test_use_hub_kernels_env_turns_default_off(tmp_path, monkeypatch):
    """USE_HUB_KERNELS=NO is read at load time and overrides the default (belt and braces next to use_kernels=False)."""
    import transformers

    path = _save_tiny("qwen3", tmp_path)
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    m = transformers.Qwen3ForCausalLM.from_pretrained(path, dtype=torch.float32)
    assert_plain(m)


def test_kernel_check_positive_control():
    """A local kernel mapped to the CPU replaces Qwen3RMSNorm.forward the way a hub kernel would on CUDA; the M1
    check (assert_plain) must catch it."""
    from kernels import Mode, kernelize, use_kernel_mapping

    class MarkerRMSNorm(nn.Module):
        def forward(self, hidden_states):
            v = hidden_states.float().pow(2).mean(-1, keepdim=True)
            return (self.weight * (hidden_states.float() * torch.rsqrt(v + self.variance_epsilon))).to(
                hidden_states.dtype)

    class LocalRepo:
        def load(self):
            return MarkerRMSNorm

    model = F.build("qwen3")
    assert_plain(model)
    with use_kernel_mapping({"RMSNorm": {"cpu": LocalRepo()}}, inherit_mapping=False):
        kernelize(model, mode=Mode.TRAINING, device="cpu")
    s = kernel_state(model)
    assert s["instance_forward_replaced"] and s["kernel_repos"]
    with pytest.raises(RuntimeError):
        assert_plain(model)
    C.step(model, F.batch())  # still trains: the replaced forward is the same math


# ------------------------------------------------------------------------------------------- Gated DeltaNet / fla
@pytest.mark.parametrize("fam", HYBRID)
def test_gated_deltanet_uses_fla_on_cuda_torch_on_cpu(fam):
    import importlib

    from layerseam import resolved_kernel_functions

    mod = importlib.import_module(type(F.build(fam)).__module__)
    r = resolved_kernel_functions(mod)
    assert r["torch_chunk_gated_delta_rule"].startswith("fla.") and "cuda" in r["torch_chunk_gated_delta_rule"]
    assert "torch reference" in r["causal_conv1d_fn"] or "no package" in r["causal_conv1d_fn"]
    # forward + backward through the torch reference on the CPU (covered with grads by the tests above)
    model = F.build(fam)
    loss = C.step(model, F.batch(seq=F.SEQ))
    assert torch.isfinite(loss)
