"""The step profile's kernel groups and which profiler events count as GPU work (rulztrainer/profiling.py)."""
from types import SimpleNamespace

import torch

from rulztrainer import profiling


def event(name, device_time=1000, cuda=True, annotation=False):
    kind = torch.autograd.DeviceType.CUDA if cuda else torch.autograd.DeviceType.CPU
    return SimpleNamespace(name=name, device_type=kind, device_time_total=device_time, is_user_annotation=annotation)


def test_int8_grad_kernel_counts_as_a_matmul():
    assert profiling.group_of("_i8_grad_mm_kernel") == "matmul"
    assert profiling.group_of("_rescale_kernel") == "ours"
    assert profiling.group_of("_rescale_lora_kernel") == "ours"  # (fused_lora's forward: the rescale with a LoRA)
    assert profiling.group_of("void cutlass::Kernel2<cutlass_80_tensorop_i16832gemm_s8_128x128_64x6_tn_align16>") == \
        "matmul"


def test_annotation_ranges_are_not_counted_as_kernels():
    # a record_function range spans the optimizer's kernels: counting it would count them twice
    assert not profiling.is_kernel(event("Optimizer.step#Keel.step", annotation=True))
    assert not profiling.is_kernel(event("Optimizer.step#AdamW8bit.step"))  # builds without the flag: by name
    assert not profiling.is_kernel(event("ProfilerStep#40"))
    assert profiling.is_kernel(event("_i8_grad_mm_kernel"))
    assert not profiling.is_kernel(event("_i8_grad_mm_kernel", device_time=0))
    assert not profiling.is_kernel(event("aten::mm", cuda=False))


def test_summary_idle_is_wall_minus_kernels():
    per_dev, lines = profiling.summarize([("_i8_grad_mm_kernel", 0, 0.2), ("flash_bwd", 0, 0.3)], wall=1.0)
    groups = per_dev[0]
    assert abs(groups["matmul"] - 0.2) < 1e-9 and abs(groups["attention"] - 0.3) < 1e-9
    assert abs(groups["idle"] - 0.5) < 1e-9
    assert any("idle" in line for line in lines)
