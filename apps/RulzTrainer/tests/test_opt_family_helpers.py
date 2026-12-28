"""The helpers the model families used to copy one by one (resolve_quant and its GPU lookup, _module_device, _wdtype, the
block runner _run, pad_embeds) are one definition each (rulztrainer/familycommon.py, multigpu.module_device,
quant.linear_compute_dtype), and what the families answer did not change.

tests/golden/opt_families_resolve_quant.json holds what every family's resolve_quant answered, and logged, on a made-up
machine of 20 GPUs before the copies were merged; the table is run again here."""
import ast
import importlib
import inspect
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "golden" / "opt_families_resolve_quant.json"

FAMILIES = ["anima", "fibo", "flux2", "flux3", "h3", "ideogram4", "krea2", "ltx2", "mgit", "qwen21", "wan22", "zimage"]
GB = [4, 6, 8, 9.5, 10, 11, 12, 14, 15, 16, 18, 20, 22, 24, 30, 32, 40, 48, 64, 80]  # the made-up machine's GPUs


# ---------------------------------------------------------------- the table


def _specs():
    """(label, make) of the `devices` argument: a device, a list, the CPU, nothing, a torch.device, a tuple."""
    out = [(f"cuda:{i}", lambda i=i: f"cuda:{i}") for i in range(len(GB))]
    out += [(f"cuda:{i}+cuda:{i + 1}", lambda i=i: [f"cuda:{i}", f"cuda:{i + 1}"]) for i in range(0, len(GB) - 1, 3)]
    out += [("cuda:0+cuda:0", lambda: ["cuda:0", "cuda:0"]), ("3x cuda:19", lambda: ["cuda:19"] * 3),
            ("cpu", lambda: "cpu"), ("[cpu]", lambda: ["cpu"]), ("cuda:3+cpu", lambda: ["cuda:3", "cpu"]),
            ("[]", lambda: []), ("[device cuda:5]", lambda: [torch.device("cuda:5")]),
            ("device cuda:7", lambda: torch.device("cuda:7")), ("(cuda:2, cuda:4)", lambda: ("cuda:2", "cuda:4")),
            ("cuda", lambda: "cuda")]
    return out


def _variants(family, mod):
    """(label, extra positional arguments) of the family's resolve_quant."""
    if family == "flux2":
        return [("size=9b", ("9b",)), ("size=4b", ("4b",))]
    if family == "h3":
        return [(f"bf16_gb={b},quantized={q}", (b, q)) for b in (10, 40, 100) for q in (False, True)]
    if family == "wan22":
        return [("default", ()), ("14b", (mod.AUTO_BF16_FROM_GB_14B, mod.AUTO_INT8_FROM_GB_14B)), ("50/25", (50, 25))]
    return [("", ())]


def run_table():
    """{family|variant: {cuda available: {quant: {devices: [answer, log lines]}}}} on a machine of GB's GPUs. It only
    reads what the families have always had, so it also runs on the code before they shared a helper."""
    state = {"avail": True}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: state["avail"])
        mp.setattr(torch.cuda, "device_count", lambda: len(GB))
        mp.setattr(torch.cuda, "get_device_properties",
                   lambda i: SimpleNamespace(total_memory=int(GB[i if isinstance(i, int) else i.index or 0] * 2**30)))
        lines = []

        class Cap(logging.Handler):
            def emit(self, record):
                lines.append(record.getMessage())

        logger, cap = logging.getLogger("rulztrainer"), Cap()
        level, prop = logger.level, logger.propagate
        logger.addHandler(cap)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        table = {}
        try:
            for family in FAMILIES:
                mod = importlib.import_module(f"rulztrainer.{family}.loading")
                for vname, extra in _variants(family, mod):
                    rows = table.setdefault(f"{family}|{vname}", {})
                    for avail in (True, False):
                        state["avail"] = avail
                        for quant in ("auto", "none", "int8", "nvfp4", "int8_convrot", "bf16"):
                            cell = rows.setdefault(str(avail), {}).setdefault(quant, {})
                            for label, make in _specs():
                                if quant != "auto" and label not in ("cuda:0", "cpu", "cuda:0+cuda:1"):
                                    continue
                                if not avail and quant == "auto" and label not in ("cuda:3", "cuda:5", "cpu", "[]"):
                                    continue
                                lines.clear()
                                cell[label] = [mod.resolve_quant(quant, make(), *extra), list(lines)]
            state["avail"] = True
        finally:
            logger.removeHandler(cap)
            logger.setLevel(level)
            logger.propagate = prop
    return table


def _golden():
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    pool = data["messages"]
    return {fam: {avail: {quant: {label: [ans, [pool[i] for i in idx]] for label, (ans, idx) in cell.items()}
                          for quant, cell in quants.items()}
                  for avail, quants in avails.items()}
            for fam, avails in data["table"].items()}


def test_resolve_quant_answers_and_log_lines_are_those_of_the_separate_copies():
    got, want = run_table(), _golden()
    assert got.keys() == want.keys()
    for fam in want:
        assert got[fam] == want[fam], fam
    sizes = sum(len(cell) for avails in want.values() for quants in avails.values() for cell in quants.values())
    assert sizes == 1420  # (the whole recorded matrix)


# ---------------------------------------------------------------- one definition each


def _defs(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]


def _family_files(kind):
    return [REPO / "rulztrainer" / f / f"{kind}.py" for f in
            ("anima", "fibo", "flux2", "flux3", "h3", "ideogram4", "krea2", "ltx2", "mgit", "moss", "pan2", "qwen21",
             "wan22", "zimage", "sdxl")]


def test_the_gpu_lookup_the_device_helper_and_the_compute_dtype_are_defined_once():
    for name in ("_gpu_gb", "_gpu_total"):
        assert [str(p.name) for p in _family_files("loading") if _defs(p, name)] == [], name
    for name in ("_module_device", "_wdtype"):
        assert [p.parent.name for p in _family_files("model") if _defs(p, name)] == [], name


def test_the_block_runner_and_the_text_row_padding_are_one_body():
    """_run is one call, and the pad_embeds that were the same loop are one call each (the ones that differ stay)."""
    for p in _family_files("model"):
        for fn in _defs(p, "_run"):
            body = [n for n in fn.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
            assert len(body) == 1 and isinstance(body[0], ast.Return), f"{p.parent.name}._run is {len(body)} statements"
    looping = sorted(p.parent.name for p in _family_files("loading") for fn in _defs(p, "pad_embeds")
                     if any(isinstance(n, ast.For) for n in ast.walk(fn)))
    assert looping == ["fibo", "krea2", "sdxl", "wan22"]  # (their own layouts, or a check of the rows)


def test_no_family_sums_gpu_memory_by_itself_any_more():
    for p in _family_files("loading"):
        for fn in _defs(p, "resolve_quant"):
            assert "device_count" not in ast.unparse(fn), p.parent.name


def test_the_shared_names_are_the_one_function():
    from rulztrainer import familycommon, multigpu, quant

    for family in ("fibo", "flux3", "h3", "ideogram4", "krea2", "qwen21"):
        assert importlib.import_module(f"rulztrainer.{family}.loading")._gpu_gb is familycommon.gpu_gb, family
    for family in ("anima", "fibo", "flux3", "h3", "ideogram4", "krea2", "moss", "pan2", "qwen21", "zimage"):
        mod = importlib.import_module(f"rulztrainer.{family}.model")
        assert mod._module_device is multigpu.module_device and mod._wdtype is quant.linear_compute_dtype, family
    # the ones that borrow them from another family's file still reach the same functions
    assert importlib.import_module("rulztrainer.flux2.model")._wdtype is quant.linear_compute_dtype
    assert importlib.import_module("rulztrainer.wan22.model")._module_device is multigpu.module_device
    assert importlib.import_module("rulztrainer.ltx2.model")._wdtype is quant.linear_compute_dtype


# ---------------------------------------------------------------- what the shared pieces do


def test_a_patched_flux3_gpu_lookup_still_reaches_the_families_that_borrow_it(monkeypatch):
    """anima, ltx2, mgit, wan22 and zimage read the GPU's memory through flux3.loading, as before; the tests (and any
    caller) that replace it there steer them."""
    flux3 = importlib.import_module("rulztrainer.flux3.loading")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    asked = []
    monkeypatch.setattr(flux3, "_gpu_gb", lambda d: asked.append(str(d)) or 100.0)
    for family in ("anima", "ltx2", "mgit", "wan22", "zimage"):
        mod = importlib.import_module(f"rulztrainer.{family}.loading")
        assert mod.resolve_quant("auto", "cuda:0") == "none", family
    assert asked == ["cuda:0"] * 5
    monkeypatch.setattr(flux3, "_gpu_gb", lambda d: 1.0)
    assert importlib.import_module("rulztrainer.zimage.loading").resolve_quant("auto", "cuda:0") == "nvfp4"


def test_a_family_replacing_its_own_gpu_lookup_steers_only_itself(monkeypatch):
    krea2, qwen21 = (importlib.import_module(f"rulztrainer.{f}.loading") for f in ("krea2", "qwen21"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=100 * 2**30))
    monkeypatch.setattr(krea2, "_gpu_gb", lambda d: 1.0)
    assert krea2.resolve_quant("auto", "cuda:0") == "nvfp4"
    assert qwen21.resolve_quant("auto", "cuda:0") == "none"  # (its own lookup reads the 100 GB card)


def _run_classes():
    out = []
    for family in ("anima", "fibo", "flux2", "flux3", "h3", "ideogram4", "krea2", "ltx2", "mgit", "pan2", "qwen21", "wan22",
                   "zimage"):
        mod = importlib.import_module(f"rulztrainer.{family}.model")
        cls = {c for _, c in inspect.getmembers(mod, inspect.isclass) if c.__module__ == mod.__name__ and "_run" in vars(c)}
        assert len(cls) == 1, family
        out.append(pytest.param(mod, cls.pop(), id=family))
    return out


@pytest.mark.parametrize("mod, cls", _run_classes())
def test_a_block_is_checkpointed_only_while_training_with_checkpointing_and_not_kept(mod, cls, monkeypatch):
    from rulztrainer import familycommon

    prepared, checkpointed = [], []
    monkeypatch.setattr(familycommon, "thread_prepare", lambda: prepared.append(1))
    monkeypatch.setattr(mod, "checkpointed", lambda owner, block, *a: checkpointed.append((owner, block, a)) or "ckpt")
    block = lambda *a: ("plain", a)  # noqa: E731
    owner = SimpleNamespace(gradient_checkpointing=True, training=True)
    run = cls._run

    assert run(owner, block, 1, 2) == "ckpt" and checkpointed == [(owner, block, (1, 2))]
    block.keep_activations = True  # a kept block runs as it is
    assert run(owner, block, 1, 2) == ("plain", (1, 2)) and len(checkpointed) == 1
    del block.keep_activations
    with torch.no_grad():
        assert run(owner, block, 3) == ("plain", (3,))
    owner.training = False
    assert run(owner, block, 4) == ("plain", (4,))
    owner.training, owner.gradient_checkpointing = True, False
    assert run(owner, block, 5) == ("plain", (5,))
    assert len(checkpointed) == 1 and len(prepared) == 5  # thread_prepare ran for every block, checkpointed or not


def test_the_module_helpers_read_what_they_always_read():
    from rulztrainer.krea2.model import _module_device, _wdtype

    lin = nn.Linear(2, 2).to(torch.bfloat16)
    assert _wdtype(lin) == torch.bfloat16
    lin.compute_dtype = torch.float16  # a quantized or LoRA-wrapped layer names its compute dtype
    assert _wdtype(lin) == torch.float16
    assert _module_device(lin) == torch.device("cpu")
    assert _module_device(nn.Module()) is None
    holder = nn.Module()
    holder.register_buffer("b", torch.zeros(1))
    assert _module_device(holder) == torch.device("cpu")


def _reference_pad(rows):
    length = max(r.shape[0] for r in rows)
    embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, r in enumerate(rows):
        embeds[i, : r.shape[0]] = r
        mask[i, : r.shape[0]] = True
    return embeds, mask


@pytest.mark.parametrize("module", ["moss", "flux3", "h3", "ltx2", "qwen21", "ideogram4"])
def test_the_text_rows_are_padded_as_they_were(module):
    pad = importlib.import_module(f"rulztrainer.{module}.loading").pad_embeds
    g = torch.Generator().manual_seed(3)
    for dtype in (torch.float32, torch.bfloat16):
        rows = [torch.randn(n, 6, generator=g).to(dtype) for n in (3, 7, 1)]
        embeds, mask = pad(rows)
        want_embeds, want_mask = _reference_pad(rows)
        assert embeds.dtype == dtype and embeds.shape == (3, 7, 6) and torch.equal(embeds, want_embeds)
        assert mask.dtype == torch.bool and torch.equal(mask, want_mask) and mask.sum(1).tolist() == [3, 7, 1]
    embeds, mask = pad([torch.zeros(0, 4), torch.ones(2, 4)])  # an empty row (Ideogram's unconditional prompt)
    assert embeds.shape == (2, 2, 4) and mask.tolist() == [[False, False], [True, True]]


# ---------------------------------------------------------------- what was deleted, and what stays

REMOVED = {
    "fibo.loading": ["is_fibo_dir"], "flux2.loading": ["is_flux2_dir"], "flux3.loading": ["is_flux3_dir"],
    "ideogram4.loading": ["is_ideogram4_dir"], "krea2.loading": ["is_krea2_dir"], "qwen21.loading": ["is_qwen21_dir"],
    "flux2.single_file": ["is_flux2_state", "SIZES"], "wan22.pair": ["check_boundary"], "zimage.single_file": ["read_shapes"],
    "ltx2.loading": ["gemma_gb", "FP8_REPO", "AUDIO_OUT_RATE", "_gpu_total"], "ltx2.loading25": ["SINGLE_FILE_MESSAGE"],
    "ltx2.model": ["LTXTransformer"], "h3.audio": ["VIDEO_CHANNELS"], "sdxl.loading": ["SCALING_FACTOR"],
    "delora": ["init_tensors"], "lycoris_kinds": ["is_kind"], "elementboost": ["DEFAULT_WEIGHT", "DEFAULT_AREAS"],
    "config": ["WAN22_14B_BOUNDARY", "WAN22_14B_FULL_SHIFT"],
    "lora": ["OFT_PREFIX", "LORA_PREFIX", "OFTLORA_LAYOUT", "is_oftlora_key", "oftlora_file_error", "split_oftlora",
             "combined_parts", "oftlora_views"],
    "renderpool": ["WorkerFailed"], "capabilities": ["unsupported_keys", "allowed_values"],
    "ckptnames": ["checkpoint_files", "first_existing"], "h3.loading": ["is_h3_dir"], "quant": ["stabilizer_bytes"],
    "regions": ["_stale", "_parts_stale"],
}


@pytest.mark.parametrize("module", sorted(REMOVED))
def test_the_names_nothing_used_are_gone(module):
    mod = importlib.import_module(f"rulztrainer.{module}")
    assert [n for n in REMOVED[module] if hasattr(mod, n)] == []


def test_the_documented_tables_and_the_optimizer_hooks_stay():
    from rulztrainer import config

    assert config.LTX2_MEMORY_GB["transformer"]["bf16"] == 38.0 and config.LTX25_MEMORY_GB["vae"] == 2.0
    assert config.LTX2_PARAMS == 22.0e9
    assert "def get_additional_logs" in (REPO / "rulztrainer" / "optimizers" / "automagic5.py").read_text(encoding="utf-8")
    prodigy = (REPO / "rulztrainer" / "optimizers" / "prodigy_plus.py").read_text(encoding="utf-8")
    assert "def supports_fused_back_pass" in prodigy and "def step_parameter" in prodigy
