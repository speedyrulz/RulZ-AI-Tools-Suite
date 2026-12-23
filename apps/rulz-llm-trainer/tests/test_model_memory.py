"""rulzllm.model.memory / seam / tiled: per-layer checkpointing, kept layers, tiled MLP and block swap give the
plain model's gradients; SeamBlockSwap.remove() leaves nothing behind; shrink_kept_blocks; calibrate. CPU, fp32;
float64 where a tiled model is compared with the plain one (see TOL)."""
from __future__ import annotations

import pytest
import torch

from test_model_common import Info, load_tiny, lora_cfg, memory_cfg, model_dir, randomize, tiny_model  # noqa: F401

# Plain checkpointing and block swap redo the same operations: their gradients are bit-identical (== 0.0 below, fp32).
# Tiling changes the row counts of the matmuls, so the BLAS rounds their sums differently and the rest of the model
# grows that difference. In fp32 it is not one number: the same in every run on one machine, it depends on the
# kernels MKL picks for the CPU's instruction set and, with all but the AVX-512 ones, on the thread count (the
# Qwen3.6 MoE test: 3.2e-6 with the AVX-512 kernels, 2.1e-6 to 5.1e-5 with the AVX2 and SSE4.2 ones; the dense tests
# 2.1e-7 to 2.1e-6). CI's Windows runners evidently differ in that: against 1e-5 the MoE test failed with the
# identical 2.202149721618631e-05 in two runs and passed in the others. fp32 cannot carry a tolerance that tight
# anyway: measured against float64, the fp32 gradients of these models are themselves only good to about 1e-5
# (dense) and 1e-4 (MoE). So a tiled model is compared with the plain one in float64 (model and LoRA factors), where
# the same rounding is at most 1.4e-15 (60 seeds x AVX-512 / AVX2 / SSE4.2 kernels, both models): TOL sits between
# that and anything a real difference would give, on every CPU.
TOL = 1e-9  # float64: largest gradient difference, relative to the tensor's largest gradient
# fp32 is still run where float64 cannot be: the experts of Qwen3.6's MoE block go through torch's grouped matmul,
# which has no float64 kernel. TOL32 is set from what was measured there, over the same seeds and kernels: at most
# 5.5e-5 in the gradients (2.2e-5 in the two CI runs above) and 2.0e-7 in the loss.
TOL32 = 1e-3  # fp32 gradients, same measure as TOL
TOL32_LOSS = 1e-5  # fp32 loss, relative
SEQ = 40  # longer than the tile below: the MLP really runs in slices
TILE = 16


def _model_with_lora(model_dir, raw=None, dtype=torch.float32):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir, "bf16", dtype=dtype)
    ls = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    loaded.model.to(dtype)  # the LoRA factors too: inject_lora makes them fp32 whatever the base is
    if raw is None:
        randomize(ls, seed=5)
    else:
        ls.load_raw(raw)
    return loaded, ls


def _step(loaded, ls, ids, labels) -> tuple[float, dict]:
    from rulzllm.model import hidden_states, loss_sum

    m = loaded.model
    m.train()
    for p in ls.parameters():
        p.grad = None
    loss, n = loss_sum(m, loaded.info, hidden_states(m, ids, None), labels, loss="chunked", chunk=16)
    (loss / n).backward()
    return float(loss.detach()), {k: p.grad.detach().clone() for k, p in ls.named_parameters()}


def _max_rel(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) / max(float(a[k].abs().max()), 1e-12) for k in a)


def _batch(vocab):
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(0, vocab, (1, SEQ), generator=g)
    labels = ids.clone()
    labels[:, :10] = -100
    return ids, labels


def _reference(model_dir, dtype):
    loaded, ls = _model_with_lora(model_dir, dtype=dtype)
    ids, labels = _batch(loaded.info.vocab)
    loss, grads = _step(loaded, ls, ids, labels)
    assert all(g.dtype == dtype and float(g.abs().max()) > 0 for g in grads.values())
    return {"raw": ls.raw_state(), "loss": loss, "grads": grads, "ids": ids, "labels": labels}


@pytest.fixture
def reference(model_dir):
    """Loss and LoRA gradients of the plain model (no seam, no tiling) and the LoRA factors used. fp32."""
    return _reference(model_dir, torch.float32)


@pytest.fixture
def reference64(model_dir):
    """The same model, batch and LoRA factors in float64: what a tiled model is compared with (see TOL)."""
    return _reference(model_dir, torch.float64)


def test_seam_checkpoint_gives_identical_gradients(model_dir, reference):
    from rulzllm.model import apply_memory

    loaded, ls = _model_with_lora(model_dir, reference["raw"])
    state = apply_memory(loaded.model, memory_cfg(), loaded.info)
    assert loaded.model.training and state.offload is None  # CPU: no activation offload
    loss, grads = _step(loaded, ls, reference["ids"], reference["labels"])
    assert state.seam.calls == {0: 1, 1: 1}  # our function ran for every layer
    assert state.seam.runs == {0: 2, 1: 2}  # forward + recomputation
    assert loss == reference["loss"]
    assert _max_rel(reference["grads"], grads) == 0.0


@pytest.mark.parametrize("keep", [0, 1, 2])
def test_tiled_mlp_and_kept_layers_same_gradients(model_dir, reference64, keep):
    from rulzllm.model import apply_memory
    from rulzllm.model.tiled import is_tiled

    ref = reference64
    loaded, ls = _model_with_lora(model_dir, ref["raw"], torch.float64)
    state = apply_memory(loaded.model, memory_cfg(tile_mlp=TILE, keep_blocks=keep), loaded.info)
    assert state.kept == keep and state.tiled == [0, 1]
    assert all(is_tiled(layer.mlp) for layer in state.seam.layers)
    loss, grads = _step(loaded, ls, ref["ids"], ref["labels"])
    assert state.seam.runs == {i: (1 if i >= 2 - keep else 2) for i in range(2)}
    assert all(layer.mlp._rz_slices == 3 for layer in state.seam.layers)  # 40 tokens in tiles of 16
    assert abs(loss - ref["loss"]) <= TOL * abs(ref["loss"])
    assert _max_rel(ref["grads"], grads) <= TOL


def test_tiled_moe_block_with_a_batch_of_two(tiny_tokenizer):
    """Qwen3.6's sparse MoE block flattens its input with .view(-1, H): with two rows, a sequence slice is a strided
    view, so the tiles must be made contiguous. Same loss and LoRA gradients as untiled: to rounding in float64 (the
    experts as transformers' plain loop, "eager": the grouped matmul it uses by default has no float64 kernel), and
    within the measured fp32 bound through that grouped matmul, which is what trains."""
    from rulzllm.model import apply_memory, hidden_states, inject_lora, loss_sum

    from test_model_common import tiny_qwen36

    vocab = len(tiny_tokenizer)
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, vocab, (2, 10), generator=g)

    def run(dtype, experts=None, raw=None, tile=0):
        m = tiny_qwen36(vocab, moe=True)
        if experts is not None:
            m.set_experts_implementation(experts)
        ls = inject_lora(m, lora_cfg(rank=4, alpha=8.0), Info())
        m.to(dtype)  # the LoRA factors too
        if raw is None:
            randomize(ls, seed=5)
        else:
            ls.load_raw(raw)
        if tile:
            apply_memory(m, memory_cfg(tile_mlp=tile), Info(vocab=vocab))
        m.train()
        loss, n = loss_sum(m, Info(), hidden_states(m, ids), ids, loss="chunked", chunk=16)
        (loss / n).backward()
        grads = {k: p.grad.detach().clone() for k, p in ls.named_parameters()}
        assert all(v.dtype == dtype for v in grads.values())
        if tile:
            assert all(layer.mlp._rz_slices == 3 for layer in m.model.layers)  # 10 tokens in tiles of 4
        return float(loss.detach()), grads, ls.raw_state()

    loss0, g0, raw = run(torch.float64, "eager")
    loss1, g1, _ = run(torch.float64, "eager", raw, tile=4)
    assert abs(loss1 - loss0) <= TOL * abs(loss0)
    assert _max_rel(g0, g1) <= TOL

    loss0, g0, raw = run(torch.float32)
    loss1, g1, _ = run(torch.float32, raw=raw, tile=4)
    assert abs(loss1 - loss0) <= TOL32_LOSS * abs(loss0)
    assert _max_rel(g0, g1) <= TOL32


def test_eval_under_no_grad_bypasses_the_seam(model_dir, reference):
    from rulzllm.model import apply_memory, hidden_states

    loaded, ls = _model_with_lora(model_dir, reference["raw"])
    state = apply_memory(loaded.model, memory_cfg(tile_mlp=TILE), loaded.info)
    loaded.model.eval()  # a held-out pass may leave the model in eval mode
    with torch.no_grad():
        hidden_states(loaded.model, reference["ids"])
    assert state.seam.calls == {} and not loaded.model.training
    hidden_states(loaded.model, reference["ids"])  # a training forward puts it back in training mode
    assert loaded.model.training and state.seam.calls == {0: 1, 1: 1}


def test_tiling_keeps_module_paths(model_dir):
    """Tiling swaps the MLP's class, not its place: LoRA names, state dict keys and the use_kernels check are the
    same whichever comes first."""
    from rulzllm.model import apply_memory, inject_lora
    from rulzllm.model.seam import assert_plain

    a = load_tiny(model_dir, "int8")
    keys_before = list(a.model.state_dict())
    apply_memory(a.model, memory_cfg(tile_mlp=TILE), a.info)
    assert list(a.model.state_dict()) == keys_before
    assert_plain(a.model)
    la = inject_lora(a.model, lora_cfg(), a.info)

    b = load_tiny(model_dir, "int8")
    lb = inject_lora(b.model, lora_cfg(), b.info)
    apply_memory(b.model, memory_cfg(tile_mlp=TILE), b.info)
    assert list(la.layers) == list(lb.layers) and la.peft_exclude == lb.peft_exclude == []


def test_block_swap_through_the_seam_and_remove(model_dir, reference):
    """Block swap's hooks run inside our checkpoint function (forward + recomputation) and as module hooks under
    no_grad; remove() takes out both kinds (M0 fix 7a item 4). On the CPU the swap itself moves nothing, so the
    gradients equal the plain model's."""
    from rulzllm.model import apply_memory

    loaded, ls = _model_with_lora(model_dir, reference["raw"])
    state = apply_memory(loaded.model, memory_cfg(block_swap=1, keep_blocks=2), loaded.info)
    swap = state.block_swap
    layer0 = state.seam.layers[0]
    assert swap.indices == [0] and state.candidates == [1] and state.kept == 1  # a swapped layer is never kept
    assert layer0._forward_pre_hooks and layer0._forward_hooks and state.seam.inner_pre[0] and state.seam.inner_post[0]
    _, grads = _step(loaded, ls, reference["ids"], reference["labels"])
    assert swap.pre_calls == 2  # forward + recomputation
    assert _max_rel(reference["grads"], grads) == 0.0
    swap.pre_calls = 0
    with torch.no_grad():
        loaded.model(input_ids=reference["ids"])
    assert swap.pre_calls == 1  # the no-grad route uses the module-hook twin

    hooks_before = {i: (len(l._forward_pre_hooks), len(l._forward_hooks)) for i, l in enumerate(state.seam.layers)}
    swap.remove()
    swap.pre_calls = 0
    assert len(layer0._forward_pre_hooks) == 0 and len(layer0._forward_hooks) == 0
    assert 0 not in state.seam.inner_pre and 0 not in state.seam.inner_post
    assert "_rz_swap_index" not in layer0.__dict__
    assert hooks_before[1] == (len(state.seam.layers[1]._forward_pre_hooks), len(state.seam.layers[1]._forward_hooks))
    _, after = _step(loaded, ls, reference["ids"], reference["labels"])
    assert swap.pre_calls == 0 and _max_rel(reference["grads"], after) == 0.0


def test_block_swap_streams_weights_into_the_recomputation(model_dir, reference, monkeypatch):
    """M0's poisoned-swap check: released weights are NaN instead of the RAM copies (on the CPU a real swap moves
    nothing), so a layer that ever ran without its swap-in, forward or recomputation, would give NaN gradients."""
    from rulzllm.common.blockswap import _set
    from rulzllm.model import apply_memory, memory
    from rulzllm.model.seam import SeamBlockSwap

    class Poisoned(SeamBlockSwap):
        def _release(self, i):
            for mod, name, is_buf, cpu in self.entries[i]:
                _set(mod, name, is_buf, torch.full_like(cpu, float("nan")))
            self.installed.discard(i)

    monkeypatch.setattr(memory, "SeamBlockSwap", Poisoned)
    loaded, ls = _model_with_lora(model_dir, reference["raw"])
    state = apply_memory(loaded.model, memory_cfg(block_swap=2), loaded.info)
    for i in (0, 1):
        state.block_swap._release(i)  # start poisoned
    _, grads = _step(loaded, ls, reference["ids"], reference["labels"])
    assert state.block_swap.pre_calls == 4  # 2 swapped layers x (forward + recomputation)
    assert _max_rel(reference["grads"], grads) == 0.0


def test_activation_offload_hooks_wrap_each_layer_checkpoint(model_dir, reference64):
    """ActivationOffload is CUDA-only; a recording stand-in installed where checkpointed() puts the real one shows
    that each checkpointed layer's saved input (the hidden states) goes through it, and only that."""
    from rulzllm.model import apply_memory

    class RecordingOffload:
        enabled = True

        def __init__(self):
            self.packed = []

        def hooks(self):
            return torch.autograd.graph.saved_tensors_hooks(self._pack, lambda t: t)

        def _pack(self, t):
            self.packed.append(tuple(t.shape))
            return t

    ref = reference64  # the MLPs are tiled
    loaded, ls = _model_with_lora(model_dir, ref["raw"], torch.float64)
    state = apply_memory(loaded.model, memory_cfg(keep_blocks=1, tile_mlp=TILE), loaded.info)
    rec = RecordingOffload()
    state.owner.activation_offload = rec
    _, grads = _step(loaded, ls, ref["ids"], ref["labels"])
    assert rec.packed == [(1, SEQ, 64)]  # layer 0's input only (layer 1 keeps its activations)
    assert _max_rel(ref["grads"], grads) <= TOL


def test_block_swap_layers_stay_in_ram_at_load(model_dir):
    """With block_swap on a GPU, load leaves the first layers' frozen weights in RAM (the rest moves); on the CPU
    nothing is held back. (The GPU move itself is not run in tests; the choice of layers is.)"""
    import importlib

    load_mod = importlib.import_module("rulzllm.model.load")
    loaded = load_tiny(model_dir, "bf16", block_swap=1)
    m = loaded.model
    assert load_mod.ram_resident_prefixes(m, torch.device("cuda:0"), 1) == ("model.layers.0.",)
    assert load_mod.ram_resident_prefixes(m, torch.device("cuda:0"), 5) == ("model.layers.0.", "model.layers.1.")
    assert load_mod.ram_resident_prefixes(m, torch.device("cpu"), 1) == ()
    assert all(p.device.type == "cpu" for p in m.parameters())


def test_memory_state_remove_restores_plain_model(model_dir, reference):
    from rulzllm.model import apply_memory
    from rulzllm.model.tiled import is_tiled

    loaded, ls = _model_with_lora(model_dir, reference["raw"])
    state = apply_memory(loaded.model, memory_cfg(block_swap=1, tile_mlp=TILE, keep_blocks=1), loaded.info)
    state.remove()
    assert not hasattr(loaded.model, "_rulz_memory")
    for layer in state.seam.layers:
        assert not is_tiled(layer.mlp) and not layer._forward_pre_hooks and not layer._forward_hooks
        assert not getattr(layer, "gradient_checkpointing", False) and not getattr(layer, "keep_activations", False)
    _, grads = _step(loaded, ls, reference["ids"], reference["labels"])
    assert state.seam.calls == {} and _max_rel(reference["grads"], grads) == 0.0


def test_shrink_kept_blocks_steps_down_to_zero(tiny_tokenizer):
    from rulzllm.model import apply_memory, set_kept_blocks, shrink_kept_blocks

    m = tiny_model(len(tiny_tokenizer), num_hidden_layers=6)
    state = apply_memory(m, memory_cfg(keep_blocks="auto"), Info(vocab=len(tiny_tokenizer)))
    assert state.kept == 0  # auto: the trainer calibrates
    assert set_kept_blocks(state, 9) == 6  # at most every layer
    seen = [state.kept]
    while shrink_kept_blocks(state):
        seen.append(state.kept)
    assert seen == [6, 3, 1, 0]
    assert shrink_kept_blocks(state) is False
    assert [getattr(layer, "keep_activations", False) for layer in m.model.layers] == [False] * 6
    set_kept_blocks(state, 2)
    assert [getattr(layer, "keep_activations", False) for layer in m.model.layers] == [False] * 4 + [True] * 2


def test_calibrate_is_cuda_only_and_the_synthetic_step_runs(model_dir):
    """calibrate returns None on the CPU; the step it measures (a synthetic sample of the given length through hidden_states and
    loss_sum) runs here, clears every gradient and leaves the kept count and the run's RNG untouched."""
    from rulzllm.model import apply_memory, calibrate
    from rulzllm.model.memory import synthetic_step

    loaded, ls = _model_with_lora(model_dir)
    state = apply_memory(loaded.model, memory_cfg(tile_mlp=TILE, keep_blocks=1), loaded.info)
    assert calibrate(loaded.model, 64) is None
    rng = torch.get_rng_state()
    loss = synthetic_step(loaded.model, state, 64)
    assert loss > 0 and torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in loaded.model.parameters()) and state.kept == 1
    assert state.seam.runs == {0: 2, 1: 1}
    assert state.loss_head == "chunked"  # what really ran is recorded (a GPU run must show "liger")
