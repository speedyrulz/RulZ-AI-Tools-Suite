"""Part 1 of M0.3: our LoRA (llm_lora.py) on a tiny random Qwen3, exported as a PEFT folder, gives PEFT's logits;
on a RulZ int8 base too; and PEFT-made adapters load into our LoRA. CPU, fp32."""
from __future__ import annotations

import copy
import json

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open

from common import DENSE_TARGETS, WORK, build_model, logits, sample_ids, tiny_dense_config, write_json
from llm_lora import export_peft, inject_lora, load_peft, randomize
from rulzllm.common.quant import QuantLinear, quantize_module_linears

FP32_ATOL = 2e-5  # fp32, same op order as PEFT: observed max |diff| ~1e-6 on logits of magnitude ~10
INT8_DEQ_ATOL = 2e-5  # CPU QuantLinear = dequantize then F.linear: same numbers as PEFT on the dequantized weights
BF16_ATOL = FP32_ATOL  # bf16 base: same bf16 matmuls and one rounding of base + fp32 LoRA sum (measured 0.0)
RANK, ALPHA = 8, 16.0
RESULTS = WORK / "results_part1.json"


def _record(key: str, value) -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    data[key] = value
    write_json(RESULTS, data)


@pytest.fixture(scope="module")
def cfg():
    return tiny_dense_config()


@pytest.fixture(scope="module")
def ids():
    return sample_ids()


def _ours(cfg, rslora: bool, seed: int = 0, dtype=torch.float32):
    model = build_model(cfg).to(dtype)
    inj = inject_lora(model, RANK, ALPHA, DENSE_TARGETS, rslora=rslora)
    randomize(inj, seed=seed)
    return model, inj


def _peft_on(base, folder):
    return PeftModel.from_pretrained(base, str(folder)).eval()


def _maxdiff(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


def test_models_are_deterministic(cfg, ids):
    assert _maxdiff(logits(build_model(cfg), ids), logits(build_model(cfg), ids)) == 0.0


def test_keys_and_config_match_peft(cfg, tmp_path):
    """Same tensor names, shapes and dtype as a PEFT 0.22 save_pretrained; same adapter_config.json key set."""
    model, inj = _ours(cfg, rslora=True)
    ours = export_peft(inj, tmp_path / "ours", model=model)
    pm = get_peft_model(build_model(cfg), LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS),
                                                     use_rslora=True, task_type="CAUSAL_LM"))
    pm.save_pretrained(tmp_path / "peft")

    def shapes(folder):
        with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
            return {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in f.keys()}

    assert shapes(ours) == shapes(tmp_path / "peft")
    a = json.loads((ours / "adapter_config.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "peft" / "adapter_config.json").read_text(encoding="utf-8"))
    assert set(a) == set(b)
    differ = {k for k in a if a[k] != b[k] and k not in ("base_model_name_or_path", "target_modules")}
    assert differ == set(), {k: (a[k], b[k]) for k in differ}
    assert sorted(a["target_modules"]) == sorted(b["target_modules"])


@pytest.mark.parametrize("rslora", [False, True])
def test_fp32_export_loads_in_peft(cfg, ids, tmp_path, rslora):
    model, inj = _ours(cfg, rslora)
    folder = export_peft(inj, tmp_path / "a", model=model)
    ours = logits(model, ids)
    base = logits(build_model(cfg), ids)
    peft = logits(_peft_on(build_model(cfg), folder), ids)
    gap, effect = _maxdiff(ours, peft), _maxdiff(ours, base)
    _record(f"fp32_rslora={rslora}", {"max_abs_diff_vs_peft": gap, "adapter_effect_max_abs": effect})
    assert gap < FP32_ATOL
    assert effect > 1000 * FP32_ATOL  # the adapter really changes the outputs


def test_plain_scale_folder_is_equivalent(cfg, ids, tmp_path):
    """rsLoRA written as plain LoRA (B pre-scaled by sqrt(r)): PEFT gives the same logits (the GGUF-safe form)."""
    model, inj = _ours(cfg, rslora=True)
    folder = export_peft(inj, tmp_path / "plain", model=model, plain_scale=True)
    cfgj = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfgj["use_rslora"] is False and cfgj["lora_alpha"] == ALPHA
    assert _maxdiff(logits(model, ids), logits(_peft_on(build_model(cfg), folder), ids)) < FP32_ATOL


def test_bf16_export_dtype(cfg, ids, tmp_path):
    """A bf16 adapter file (half the size) still loads in PEFT; the gap is the bf16 rounding of A and B only."""
    model, inj = _ours(cfg, rslora=False)
    folder = export_peft(inj, tmp_path / "bf16", model=model, dtype=torch.bfloat16)
    peft = logits(_peft_on(build_model(cfg), folder), ids)
    rounding = _maxdiff(logits(model, ids), peft)
    with torch.no_grad():  # our adapter rounded to bf16 the same way: then the logits must agree exactly
        for m in inj.values():
            m.lora_A.copy_(m.lora_A.to(torch.bfloat16).float())
            m.lora_B.copy_(m.lora_B.to(torch.bfloat16).float())
    gap = _maxdiff(logits(model, ids), peft)
    _record("bf16_adapter_file_fp32_base", {"max_abs_diff_vs_peft_after_same_rounding": gap,
                                            "max_abs_diff_from_bf16_rounding_of_A_B": rounding})
    assert gap < FP32_ATOL


def test_bf16_base(cfg, ids, tmp_path):
    model, inj = _ours(cfg, rslora=False, dtype=torch.bfloat16)
    folder = export_peft(inj, tmp_path / "b", model=model)
    ours = logits(model, ids)
    peft = logits(_peft_on(build_model(cfg).to(torch.bfloat16), folder), ids)
    gap = _maxdiff(ours, peft)
    _record("bf16_base", {"max_abs_diff_vs_peft": gap, "logit_abs_max": ours.abs().max().item()})
    assert gap < BF16_ATOL


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_int8_base(cfg, ids, tmp_path, fmt):
    qmodel = build_model(cfg)
    n = quantize_module_linears(qmodel, fmt, min_dim=64, name_filter=lambda name: name != "lm_head")
    assert n == 7 * cfg.num_hidden_layers
    qls = {name: m for name, m in qmodel.named_modules() if isinstance(m, QuantLinear)}
    assert {m.fmt for m in qls.values()} == {fmt}  # convrot really rotates (in_features 256 / 512)
    inj = inject_lora(qmodel, RANK, ALPHA, DENSE_TARGETS)
    randomize(inj, seed=3)
    assert all(isinstance(m.base, QuantLinear) for m in inj.values())
    folder = export_peft(inj, tmp_path / fmt, model=qmodel)
    ours = logits(qmodel, ids)

    deq = build_model(cfg)  # the same base with each quantized weight replaced by its dequantized value
    with torch.no_grad():
        for name, ql in qls.items():
            deq.get_submodule(name).weight.copy_(ql.dequantized(torch.float32))
    peft_deq = logits(_peft_on(deq, folder), ids)
    peft_fp32 = logits(_peft_on(build_model(cfg), folder), ids)
    gap_deq, gap_fp32 = _maxdiff(ours, peft_deq), _maxdiff(ours, peft_fp32)
    lp = torch.log_softmax(ours, -1)
    kl = (lp.exp() * (lp - torch.log_softmax(peft_fp32, -1))).sum(-1).mean().item()
    _record(f"{fmt}_base", {"max_abs_diff_vs_peft_on_dequantized": gap_deq,
                            "max_abs_diff_vs_peft_on_fp32 (quantization error)": gap_fp32,
                            "mean_kl_vs_fp32_nats": kl, "logit_abs_max": ours.abs().max().item()})
    assert gap_deq < INT8_DEQ_ATOL
    assert gap_fp32 > gap_deq  # the fp32 gap is quantization error, reported, not asserted small


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_int8_w8a8_base(cfg, ids, tmp_path, fmt, monkeypatch):
    """The W8A8 path (int8 activations per token x int8 weight, torch._int_mm) forced on the CPU: quant.py gates it
    on CUDA in w8a8_supported only, and its eager kernels run on the CPU. The gap to PEFT on the dequantized weights
    is the activation-quantization error (reported; asserted only to stay in the same range as the weight error)."""
    from rulzllm.common import quant

    monkeypatch.setattr(quant, "w8a8_supported",
                        lambda x, qw: qw.fmt in ("int8", "int8_convrot") and x.shape[-1] == qw.qdata.shape[1])
    monkeypatch.setattr(quant, "_W8A8_WARNED", False)
    qmodel = build_model(cfg)
    quantize_module_linears(qmodel, fmt, min_dim=64, name_filter=lambda name: name != "lm_head")
    assert quant.configure_int8(qmodel, True) == 7 * cfg.num_hidden_layers
    qls = {name: m for name, m in qmodel.named_modules() if isinstance(m, QuantLinear)}
    inj = inject_lora(qmodel, RANK, ALPHA, DENSE_TARGETS)
    randomize(inj, seed=3)
    folder = export_peft(inj, tmp_path / fmt, model=qmodel)
    x = torch.randn(4, 256)
    q = next(iter(qls.values()))
    assert q.uses_w8a8(x)
    ours = logits(qmodel, ids)
    assert quant._W8A8_WARNED is False  # no silent fallback to the dequantized matmul
    deq = build_model(cfg)
    with torch.no_grad():
        for name, ql in qls.items():
            deq.get_submodule(name).weight.copy_(ql.dequantized(torch.float32))
    peft_deq = logits(_peft_on(deq, folder), ids)
    gap = _maxdiff(ours, peft_deq)
    lp = torch.log_softmax(ours, -1)
    kl = (lp.exp() * (lp - torch.log_softmax(peft_deq, -1))).sum(-1).mean().item()
    _record(f"{fmt}_w8a8_cpu", {"max_abs_diff_vs_peft_on_dequantized": gap, "mean_kl_nats": kl})
    assert 0.0 < gap < 1.0  # nonzero: the int8 activation path really ran


@pytest.mark.parametrize("rslora", [False, True])
def test_peft_made_adapter_loads_into_ours(cfg, ids, tmp_path, rslora):
    """Round trip: a PEFT-made adapter (random nonzero B) loaded by load_peft gives PEFT's logits."""
    pm = get_peft_model(build_model(cfg), LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS),
                                                     use_rslora=rslora, task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    pm.eval()
    pm.save_pretrained(tmp_path / "peft")
    want = logits(pm, ids)
    ours_model = build_model(cfg)
    inj = load_peft(ours_model, tmp_path / "peft")
    assert len(inj) == 7 * cfg.num_hidden_layers and all(m.rslora == rslora for m in inj.values())
    got = logits(ours_model, ids)
    assert _maxdiff(got, want) < FP32_ATOL
    assert _maxdiff(got, logits(build_model(cfg), ids)) > 1000 * FP32_ATOL


def test_load_refuses_dora(cfg, tmp_path):
    pm = get_peft_model(build_model(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], use_dora=True))
    pm.save_pretrained(tmp_path / "dora")
    with pytest.raises(ValueError, match="use_dora"):
        load_peft(build_model(cfg), tmp_path / "dora")


def test_export_does_not_touch_base(cfg, ids, tmp_path):
    """deepcopy sanity: exporting leaves the model's logits unchanged."""
    model, inj = _ours(cfg, rslora=False)
    before = logits(model, ids)
    export_peft(inj, tmp_path / "x", model=copy.deepcopy(model))
    assert _maxdiff(before, logits(model, ids)) == 0.0
