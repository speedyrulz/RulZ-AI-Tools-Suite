"""Selective gradient checkpointing (rulztrainer.checkpointing): kept blocks change speed and memory, never results."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs  # noqa: E402
from rulztrainer import checkpointing as C  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer.fibo.model import FiboTransformer  # noqa: E402
from rulztrainer.krea2.model import Krea2Transformer  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402


def moss():
    m = MOSSImageTransformer(dim=256, ffn_dim=256, num_heads=4, num_layers=4, text_dim=32, freq_dim=16,
                             latent_channels=128)
    x, t = torch.randn(1, 128, 4, 4), torch.tensor([300.0])
    return m, "moss_image", (x, t, torch.randn(1, 5, 32), torch.ones(1, 5, dtype=torch.bool))


def fibo():
    m = FiboTransformer(dim=64, n_layers=4, n_refiner_layers=1, n_heads=2, cap_feat_dim=48, injection_layer_ids=(1, 3),
                        perceiver_num_layers=1, min_num_gist_tokens=4, max_num_gist_tokens=8, gist_step=2,
                        gist_min_text_len=4, gist_max_text_len=16, axes_dims=(8, 12, 12), axes_lens=(64, 32, 32))
    return m, "fibo2", (torch.randn(1, 128, 4, 6), torch.tensor([600.0]), torch.randn(1, 3, 9, 48), None)


def krea():
    m = Krea2Transformer(in_channels=64, num_layers=4, attention_head_dim=16, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=96, timestep_embed_dim=32, text_hidden_dim=40,
                         num_text_layers=3, text_num_attention_heads=4, text_num_key_value_heads=4,
                         text_intermediate_size=56, num_layerwise_text_blocks=1, num_refiner_text_blocks=1,
                         axes_dims_rope=(4, 6, 6))
    return m, "krea2", (torch.randn(1, 64, 3, 4), torch.tensor([400.0]), torch.randn(1, 5, 3, 40), None)


@pytest.mark.parametrize("build", [moss, fibo, krea])
def test_kept_blocks_give_identical_loss_and_grads(build):
    torch.manual_seed(0)
    model, arch_name, inputs = build()
    arch = archs.arch_by_name(arch_name)
    names = arch.lora_module_names(model, arch.default_targets, [1, 2, 3])
    inj = L.inject_lora(model, 4, 4.0, list(arch.default_targets), names=names)
    with torch.no_grad():
        for mod in inj.values():
            mod.lora_up.weight.normal_(0, 0.05)
    model.train()
    params = list(L.lora_parameters(inj))

    def run(checkpointing: bool, keep: list[int]):
        model.gradient_checkpointing = checkpointing
        C.set_kept_blocks(model, keep)
        for p in params:
            p.grad = None
        loss = model(*inputs).float().pow(2).mean()
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in params]

    loss_ref, grads_ref = run(False, [])
    for checkpointing, keep in ((True, []), (True, [2, 3]), (True, [1, 2, 3])):
        loss, grads = run(checkpointing, keep)
        assert torch.equal(loss, loss_ref)
        assert all(torch.equal(a, b) for a, b in zip(grads, grads_ref)), (arch_name, keep)
    assert C.kept_blocks(model) == [1, 2, 3]


def test_block_selection_and_budget():
    assert C.trained_block_indices(6, None) == [0, 1, 2, 3, 4, 5]
    assert C.trained_block_indices(6, [3, 5]) == [3, 4, 5]  # everything after the first trained block backprops
    assert C.trained_block_indices(6, []) == []
    assert C.kept_indices([3, 4, 5], 2) == [4, 5] and C.kept_indices([3, 4, 5], 0) == []
    assert C.kept_indices([3, 4, 5], 9) == [3, 4, 5]
    gb = C.GB
    # the first kept block costs nothing extra (peak_one is measured with it kept); each further one costs per_block
    assert C.choose_kept_blocks(10, 8 * gb, 1 * gb, 11.5 * gb) == 4
    assert C.choose_kept_blocks(10, 8 * gb, 1 * gb, 8 * gb) == 1
    assert C.choose_kept_blocks(10, 8 * gb, 1 * gb, 7 * gb) == 0  # even one kept block is above the budget
    assert C.choose_kept_blocks(4, 8 * gb, 1 * gb, 30 * gb) == 4  # clamped to the candidates
    assert C.choose_kept_blocks(4, 8 * gb, 0, 9 * gb) == 4  # further blocks measured free
    assert C.choose_kept_blocks(0, 1, 1, 10) == 0
    assert C.memory_margin(16 * gb) == pytest.approx(1.5 * gb)
    assert C.memory_margin(80 * gb) == pytest.approx(6.4 * gb)
    assert C.memory_margin(16 * gb, identity_loss=True) == pytest.approx(3.0 * gb)


def test_out_of_memory_fallback_halves_the_kept_blocks():
    from rulztrainer.trainer import Trainer

    torch.manual_seed(0)
    model, _, _ = moss()
    trainer = Trainer.__new__(Trainer)
    trainer.replicas = [(model, {}, "cpu")]
    trainer.kept = {id(model): [0, 1, 2, 3]}
    C.set_kept_blocks(model, [0, 1, 2, 3])
    assert trainer._shrink_kept_blocks() and C.kept_blocks(model) == [2, 3]
    assert trainer._shrink_kept_blocks() and C.kept_blocks(model) == [3]
    assert trainer._shrink_kept_blocks() and C.kept_blocks(model) == []
    assert not trainer._shrink_kept_blocks()  # nothing left to give back: the error is raised as before


def test_allocator_retries_give_back_one_kept_block_per_gpu():
    from rulztrainer.trainer import Trainer

    torch.manual_seed(0)
    model, _, _ = moss()
    model.split_assignment = ["cuda:1", "cuda:1", "cuda:0", "cuda:0"]
    trainer = Trainer.__new__(Trainer)
    trainer.replicas = [(model, {}, "cuda:1")]
    trainer.devices = ["cuda:1", "cuda:0"]
    trainer.kept = {id(model): [0, 1, 2, 3]}
    C.set_kept_blocks(model, [0, 1, 2, 3])
    counts = {"cuda:1": 5, "cuda:0": 2}
    trainer._alloc_retries = lambda: dict(counts)
    trainer._ease_memory_pressure({"cuda:1": 5, "cuda:0": 2})  # no new retries: nothing changes
    assert C.kept_blocks(model) == [0, 1, 2, 3]
    counts["cuda:0"] = 3  # only the second GPU retried: its earliest kept block goes
    trainer._ease_memory_pressure({"cuda:1": 5, "cuda:0": 2})
    assert C.kept_blocks(model) == [0, 1, 3]


def test_allocator_retries_on_a_data_parallel_copy_ease_that_copy():
    """Data parallel: each copy's blocks are on its own GPU, so retries on cuda:1 give back cuda:1's copy's block
    (they changed nothing before, while retries on cuda:0 took a block from both copies)."""
    from rulztrainer.trainer import Trainer

    torch.manual_seed(0)
    first, _, _ = moss()
    second, _, _ = moss()
    trainer = Trainer.__new__(Trainer)
    trainer.replicas = [(first, {}, "cuda:0"), (second, {}, "cuda:1")]
    trainer.devices = ["cuda:0", "cuda:1"]
    trainer.kept = {id(first): [0, 1, 2, 3], id(second): [0, 1, 2, 3]}
    C.set_kept_blocks(first, [0, 1, 2, 3])
    C.set_kept_blocks(second, [0, 1, 2, 3])
    trainer._alloc_retries = lambda: {"cuda:0": 0, "cuda:1": 4}
    trainer._ease_memory_pressure({"cuda:0": 0, "cuda:1": 1})
    assert C.kept_blocks(first) == [0, 1, 2, 3] and C.kept_blocks(second) == [1, 2, 3]


def test_calibration_uses_the_longest_caption(tmp_path):
    """The blocks see text and image tokens, so the activation memory is measured with the longest cached caption
    (for each family's own embeds layout)."""
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from rulztrainer.trainer import _longest_text_path

    for name, shape in (("krea2", lambda s: (s, 12, 8)), ("moss_image", lambda s: (s, 8)),
                        ("fibo2", lambda s: (6, s, 8))):
        items = []
        for i, s in enumerate((5, 40, 12)):
            p = tmp_path / f"{name}_{i}.safetensors"
            save_file({"embeds": torch.zeros(shape(s))}, str(p))
            items += [SimpleNamespace(text_path=p)] * 2
        assert _longest_text_path(items, archs.arch_by_name(name).pad_embeds).name == f"{name}_1.safetensors"


def test_allocator_config_and_rendering_frees_training_memory(monkeypatch):
    """Linux runs use expandable segments (a user setting wins; Windows has no support), and samples / probes start
    without the finished step's gradients."""
    from types import SimpleNamespace

    from rulztrainer import train
    from rulztrainer.trainer import Trainer

    for var in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(train.sys, "platform", "linux")
    train._allocator_config()
    assert train.os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
    train._allocator_config()
    assert train.os.environ["PYTORCH_ALLOC_CONF"] == "backend:cudaMallocAsync"
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    monkeypatch.setattr(train.sys, "platform", "win32")
    train._allocator_config()
    assert "PYTORCH_ALLOC_CONF" not in train.os.environ

    a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    for m in (a, b):
        m(torch.randn(2, 4)).sum().backward()
    Trainer._free_for_rendering(SimpleNamespace(replicas=[(a, None, "cpu"), (b, None, "cpu")]))
    assert all(p.grad is None for m in (a, b) for p in m.parameters())


def test_atomic_writes_clear_temporaries_killed_writers_left(tmp_path, monkeypatch):
    """Each writer names its own temporary file, so a killed one's is not overwritten by the next save: it goes once
    it is old and its process has ended; a live writer's and a fresh one stay."""
    import os
    import time as _time

    from rulztrainer import atomic

    target = tmp_path / "faces.json"
    dead = tmp_path / "faces.json.999999-0123abcd.tmp"
    live = tmp_path / f"faces.json.{os.getppid()}-0123abcd.tmp"
    old_style = tmp_path / "faces.json.tmp"
    fresh = tmp_path / "faces.json.999998-0123abcd.tmp"
    for p in (dead, live, old_style, fresh):
        p.write_text("half")
    old = _time.time() - 2 * atomic.STALE_TMP_SECONDS
    for p in (dead, live, old_style):
        os.utime(p, (old, old))
    monkeypatch.setattr("psutil.pid_exists", lambda pid: pid == os.getppid())
    with atomic.writing(target) as tmp:
        tmp.write_text("{}")
    assert target.read_text() == "{}"
    assert not dead.exists() and not old_style.exists() and live.exists() and fresh.exists()


def _fake_round(fits: dict, log: list):
    """A verify round over a fake card: `fits[d]` is the highest kept count that holds on GPU d."""
    def run(counts, searching):
        log.append(dict(counts))
        return {d: counts[d] <= fits[d] for d in searching}
    return run


def test_verify_margin_and_pass_rule():
    gb = C.GB
    assert C.verify_margin(32 * gb) == pytest.approx(0.64 * gb)
    assert C.verify_margin(16 * gb) == pytest.approx(0.5 * gb)
    assert C.verify_margin(16 * gb, identity_loss=True) == pytest.approx(2.0 * gb)
    assert C.verify_passes(False, 0, 31.0 * gb, 32 * gb)
    assert not C.verify_passes(False, 0, 31.5 * gb, 32 * gb)  # over total - margin
    assert not C.verify_passes(False, 1, 20 * gb, 32 * gb)  # an allocator retry
    assert not C.verify_passes(True, 0, 20 * gb, 32 * gb)  # out of memory


def test_verify_outcomes_attribute_an_oom_by_each_gpus_own_oom_count():
    gb = C.GB
    # (max reserved, retries, capacity, rise of the allocator's out-of-memory count)
    stats = {"cuda:0": (20 * gb, 0, 32 * gb, 1), "cuda:1": (20 * gb, 0, 32 * gb, 0)}
    both = ["cuda:0", "cuda:1"]
    # only cuda:0's count rose: it failed; cuda:1's step was aborted with it, so nothing is proven for it
    assert C.verify_outcomes(both, stats, oom=True) == {"cuda:0": False, "cuda:1": None}
    none_rose = {"cuda:0": (20 * gb, 0, 32 * gb, 0), "cuda:1": (31.9 * gb, 0, 32 * gb, 0)}
    assert C.verify_outcomes(both, none_rose, oom=True) == {"cuda:0": False, "cuda:1": False}  # all fail
    assert C.verify_outcomes(both, stats, oom=False) == {"cuda:0": True, "cuda:1": True}  # no error: the pass test
    over = {"cuda:0": (31.9 * gb, 0, 32 * gb, 0), "cuda:1": (20 * gb, 0, 32 * gb, 0)}
    assert C.verify_outcomes(both, over, oom=False) == {"cuda:0": False, "cuda:1": True}
    retried = {"cuda:0": (20 * gb, 2, 32 * gb, 0)}
    assert C.verify_outcomes(["cuda:0"], retried, oom=False) == {"cuda:0": False}


def test_verify_limit_uses_the_capacity_not_the_cards_total():
    gb = C.GB
    # another program holds 8 GB of a 32 GB card: the capacity is 24 GB, so a 25 GB peak fails although it is below
    # the raw total minus the margin
    assert C.verify_passes(False, 0, 25 * gb, 24 * gb) is False
    assert C.verify_passes(False, 0, 23 * gb, 24 * gb) is True
    stats = {"cuda:0": (25 * gb, 0, 24 * gb, 0)}
    assert C.verify_outcomes(["cuda:0"], stats, oom=False) == {"cuda:0": False}


def test_an_undetermined_search_changes_nothing():
    s = C.VerifySearch(10, 3)
    s.record(None)
    assert s.candidate == 10 and s.lo == 3 and s.fail is None and not s.done
    s.record(False)
    s.record(None)
    assert s.candidate == 6 and s.fail == 10 and not s.done


def test_verify_retries_an_undetermined_gpu_at_the_same_count():
    gb = C.GB
    log = []

    def run(counts, searching):
        log.append(dict(counts))
        if len(log) == 1:  # round 1: the joint step ran out; only cuda:0's own count rose
            stats = {"cuda:0": (20 * gb, 0, 32 * gb, 1), "cuda:1": (20 * gb, 0, 32 * gb, 0)}
            return C.verify_outcomes(searching, stats, oom=True)
        return {d: True for d in searching}

    final = C.verify_kept_counts({"cuda:0": 12, "cuda:1": 9}, {"cuda:0": 3, "cuda:1": 3}, run)
    assert log[0] == {"cuda:0": 12, "cuda:1": 9}
    assert log[1] == {"cuda:0": 7, "cuda:1": 9}  # cuda:0 stepped down; cuda:1 is tried again at the same count
    assert final["cuda:1"] == 9 and final["cuda:0"] >= 7
    # rounds that run out leave an undetermined GPU at its highest proven count
    assert C.verify_kept_counts({"a": 9}, {"a": 3}, lambda counts, searching: {"a": None}) == {"a": 3}


def test_verify_keeps_a_prediction_that_holds():
    log = []
    assert C.verify_kept_counts({"a": 20}, {"a": 3}, _fake_round({"a": 25}, log)) == {"a": 20}
    assert log == [{"a": 20}]  # one round


def test_verify_bisects_down_to_the_count_that_fits():
    log = []
    final = C.verify_kept_counts({"a": 20}, {"a": 3}, _fake_round({"a": 15}, log))
    assert final == {"a": 15}
    assert [r["a"] for r in log] == [20, 11, 15]  # fails, passes, passes (the cap of three rounds ends it)
    # every candidate is below the last failure and never above the prediction
    assert max(r["a"] for r in log) == 20


def test_verify_stops_after_three_rounds_with_the_highest_passing_count():
    log = []
    final = C.verify_kept_counts({"a": 40}, {"a": 3}, _fake_round({"a": 3}, log))  # nothing above 3 fits
    assert len(log) == 3 and [r["a"] for r in log] == [40, 21, 12]
    assert final == {"a": 3}  # the measured count
    log.clear()
    final = C.verify_kept_counts({"a": 40}, {"a": 3}, _fake_round({"a": 30}, log))
    assert [r["a"] for r in log] == [40, 21, 30] and final == {"a": 30}


def test_verify_never_goes_above_the_prediction_or_searches_measured_counts():
    log = []
    assert C.verify_kept_counts({"a": 3, "b": 2}, {"a": 3, "b": 2}, _fake_round({"a": 0, "b": 0}, log)) == \
        {"a": 3, "b": 2}
    assert log == []  # nothing above the measured points: no round at all
    s = C.VerifySearch(6, 3)
    s.record(False)
    assert s.candidate == 4 and not s.done
    s.record(False)
    assert s.done and s.result == 3
    s = C.VerifySearch(5, 3)
    s.record(False)  # 5 failed, 4 is next
    s.record(True)
    assert s.done and s.result == 4


def test_verify_with_model_split_steps_down_only_the_failing_gpu():
    log = []
    final = C.verify_kept_counts({"cuda:0": 12, "cuda:1": 20}, {"cuda:0": 3, "cuda:1": 3},
                                 _fake_round({"cuda:0": 12, "cuda:1": 14}, log))
    assert final == {"cuda:0": 12, "cuda:1": 11}  # 20 fails, 11 holds, 15 fails: the cap of three rounds
    assert log[0] == {"cuda:0": 12, "cuda:1": 20}
    assert all(r["cuda:0"] == 12 for r in log)  # the passing GPU keeps its count in every round
    assert [r["cuda:1"] for r in log] == [20, 11, 15]
