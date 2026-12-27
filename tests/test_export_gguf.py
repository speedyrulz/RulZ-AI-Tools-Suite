"""GGUF export: llama.cpp discovery, refusals before the converter runs, .part / no-overwrite, real conversion."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import rulzllm.export.gguf as G
from rulzllm.export import ExportError, ExportRefused, find_llama_cpp, gguf_tensors, to_gguf, unique_path
from test_export_support import (build_real_tok_base, edit_adapter_config, have_converters, keep_only_lora_factors,
                                 make_peft_adapter, real_tokenizer_dir, write_fake_llama)

# ---------------------------------------------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------------------------------------------


def _settings(appdata: Path, engine: Path) -> None:
    d = appdata / "RulZ LLM Suite"
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps({"enginePath": str(engine)}), encoding="utf-8")


def test_discovery_app_clone_comes_after_config_before_suite(tmp_path, monkeypatch):
    import rulzllm.export.gguf as g

    app_clone = write_fake_llama(tmp_path / "app-llama.cpp")
    engine = write_fake_llama(tmp_path / "engine")
    appdata = tmp_path / "appdata"
    _settings(appdata, engine)
    monkeypatch.setattr(g, "APP_LLAMA_CPP", app_clone)
    lc = find_llama_cpp(None, appdata=appdata, fallback=None)
    assert [s for s, _ in lc.candidates] == ["app llama.cpp (installer)", "LLM Suite enginePath"]
    assert lc.scripts_dir == app_clone
    cfg_dir = write_fake_llama(tmp_path / "from-config")
    assert find_llama_cpp(cfg_dir, appdata=appdata, fallback=None).scripts_dir == cfg_dir
    monkeypatch.setattr(g, "APP_LLAMA_CPP", tmp_path / "not-installed")
    assert find_llama_cpp(None, appdata=appdata, fallback=None).scripts_dir == engine


def test_discovery_order_config_then_suite_then_fallback(tmp_path, monkeypatch):
    import rulzllm.export.gguf as g

    monkeypatch.setattr(g, "APP_LLAMA_CPP", None)  # no installer clone in this test
    cfg_dir = write_fake_llama(tmp_path / "from-config", binary=True)
    engine = write_fake_llama(tmp_path / "engine")
    fallback = write_fake_llama(tmp_path / "fallback")
    appdata = tmp_path / "appdata"
    _settings(appdata, engine)

    lc = find_llama_cpp(cfg_dir, appdata=appdata, fallback=fallback)
    assert [s for s, _ in lc.candidates] == ["config export.llama_cpp_dir", "LLM Suite enginePath", "fallback"]
    assert lc.scripts_dir == cfg_dir and lc.convert_lora == cfg_dir / "convert_lora_to_gguf.py"

    lc = find_llama_cpp(None, appdata=appdata, fallback=fallback)
    assert lc.scripts_dir == engine  # LLM Suite's settings beat the fallback

    lc = find_llama_cpp(None, appdata=tmp_path / "no-such-appdata", fallback=fallback)
    assert lc.scripts_dir == fallback

    # a configured folder without scripts (an engine folder of binaries) does not stop the search for scripts
    bare = tmp_path / "bare"
    bare.mkdir()
    lc = find_llama_cpp(bare, appdata=appdata, fallback=fallback)
    assert lc.scripts_dir == engine


def test_discovery_binary_search_and_report(tmp_path):
    ck = write_fake_llama(tmp_path / "checkout")
    rel = ck / "build" / "bin" / "Release"
    rel.mkdir(parents=True)
    (rel / "llama-perplexity.exe").write_bytes(b"")
    lc = find_llama_cpp(ck, appdata=tmp_path / "x", fallback=None)
    assert lc.find_binary("llama-perplexity") == rel / "llama-perplexity.exe"
    assert "MISSING" not in lc.report().split("llama-perplexity:")[1]

    empty = tmp_path / "empty"
    empty.mkdir()
    lc = find_llama_cpp(empty, appdata=tmp_path / "x", fallback=None)
    rep = lc.report()
    assert lc.convert_lora is None and lc.convert_hf is None
    assert rep.count("MISSING") >= 2 and str(empty) in rep
    assert lc.find_binary("llama-no-such-tool") is None


def test_suite_settings_unreadable_is_ignored(tmp_path):
    d = tmp_path / "RulZ LLM Suite"
    d.mkdir()
    (d / "settings.json").write_text("{not json", encoding="utf-8")
    assert G.suite_engine_path(tmp_path) is None


# ---------------------------------------------------------------------------------------------------------------
# refusals (the converter must not run)
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def no_converter(monkeypatch):
    """Any subprocess run fails the test: a refusal must come before the converter."""
    def boom(*a, **k):
        raise AssertionError("the converter was started for a refused adapter")
    monkeypatch.setattr(G.subprocess, "run", boom)


def _tied_tiny_dir(tmp_path, tiny_tokenizer):
    from transformers import Qwen3ForCausalLM

    from conftest import tiny_qwen3_config

    out = tmp_path / "tied"
    torch.manual_seed(0)
    Qwen3ForCausalLM(tiny_qwen3_config(len(tiny_tokenizer), tie_word_embeddings=True)).save_pretrained(out)
    return out


def test_refuses_dora(tiny_model_dir, tmp_path, no_converter):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "dora", use_dora=True)
    with pytest.raises(ExportRefused, match="DoRA"):
        to_gguf(peft, tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=write_fake_llama(tmp_path / "ll"))


def test_refuses_unfolded_rslora(tiny_model_dir, tmp_path, no_converter):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "rs", use_rslora=True)
    with pytest.raises(ExportRefused, match="rsLoRA"):
        to_gguf(peft, tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=write_fake_llama(tmp_path / "ll"))


def test_refuses_lokr_and_alpha_pattern_and_foreign_tensors(tiny_model_dir, tmp_path, no_converter):
    from peft import LoKrConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir), dtype=torch.float32)
    lokr = get_peft_model(model, LoKrConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    lokr.save_pretrained(str(tmp_path / "lokr"))
    ll = write_fake_llama(tmp_path / "ll")
    with pytest.raises(ExportRefused, match="LOKR"):
        to_gguf(tmp_path / "lokr", tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=ll)

    peft = make_peft_adapter(tiny_model_dir, tmp_path / "ap")
    edit_adapter_config(peft, alpha_pattern={"q_proj": 4})
    with pytest.raises(ExportRefused, match="alpha_pattern"):
        to_gguf(peft, tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=ll)

    # full copies of a module (what PEFT writes for modules_to_save) are not LoRA factors
    plain = make_peft_adapter(tiny_model_dir, tmp_path / "ms", modules_to_save=["lm_head"])
    with pytest.raises(ExportRefused, match="not LoRA factors"):
        to_gguf(plain, tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=ll)


def test_refuses_lm_head_lora_on_tied_base_but_not_untied(tiny_model_dir, tiny_tokenizer, tmp_path, no_converter):
    tied = _tied_tiny_dir(tmp_path, tiny_tokenizer)
    peft = make_peft_adapter(tied, tmp_path / "head", targets=["q_proj", "lm_head"])
    with pytest.raises(ExportRefused, match="lm_head"):
        to_gguf(peft, tied, tmp_path / "o.gguf", llama_cpp_dir=write_fake_llama(tmp_path / "ll"))
    # the same adapter kind on an untied base passes the checks (check_adapter only, no converter here)
    peft2 = keep_only_lora_factors(make_peft_adapter(tiny_model_dir, tmp_path / "head2", targets=["q_proj", "lm_head"]))
    assert G.check_adapter(peft2, tiny_model_dir)["r"] == 4


def test_refuses_non_peft_folder(tmp_path, tiny_model_dir):
    with pytest.raises(ExportError, match="not a PEFT adapter folder"):
        to_gguf(tmp_path, tiny_model_dir, tmp_path / "o.gguf")


# ---------------------------------------------------------------------------------------------------------------
# .part, no overwrite, failures (fake converter)
# ---------------------------------------------------------------------------------------------------------------


def test_refuses_lora_bias(tiny_model_dir, tmp_path, no_converter):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "lb")
    edit_adapter_config(peft, lora_bias=True)
    with pytest.raises(ExportRefused, match="lora_bias"):
        to_gguf(peft, tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=write_fake_llama(tmp_path / "ll"))
    # a bias tensor alone (config says nothing) is refused too
    from safetensors.torch import load_file, save_file

    peft2 = make_peft_adapter(tiny_model_dir, tmp_path / "lb2")
    f = peft2 / "adapter_model.safetensors"
    t = load_file(str(f))
    k = next(k for k in t if ".lora_B." in k)
    t[k.replace("lora_B.weight", "lora_B.bias")] = torch.zeros(t[k].shape[0])
    save_file(t, str(f), metadata={"format": "pt"})
    with pytest.raises(ExportRefused, match="bias"):
        to_gguf(peft2, tiny_model_dir, tmp_path / "o.gguf", llama_cpp_dir=write_fake_llama(tmp_path / "ll"))


def test_converter_runs_in_its_own_process_group(tiny_model_dir, tmp_path, monkeypatch):
    import subprocess
    import sys

    seen = {}
    real_run = subprocess.run

    def spy(cmd, **kw):
        seen.update(kw)
        return real_run(cmd, **kw)

    monkeypatch.setattr(G.subprocess, "run", spy)
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    to_gguf(peft, tiny_model_dir, tmp_path / "a.gguf", llama_cpp_dir=write_fake_llama(tmp_path / "ll"))
    if sys.platform == "win32":
        assert seen["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert seen["start_new_session"] is True


def test_unique_path(tmp_path):
    p = tmp_path / "a.gguf"
    assert unique_path(p) == p
    p.write_bytes(b"1")
    assert unique_path(p) == tmp_path / "a-2.gguf"
    (tmp_path / "a-2.gguf").write_bytes(b"2")
    assert unique_path(p) == tmp_path / "a-3.gguf"


def test_to_gguf_part_rename_and_no_overwrite_with_fake_converter(tiny_model_dir, tmp_path):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    ll = write_fake_llama(tmp_path / "ll")
    out = tmp_path / "exp" / "a.gguf"
    first = to_gguf(peft, tiny_model_dir, out, llama_cpp_dir=ll)
    assert first == out and out.read_bytes() == b"GGUF-stub"
    out.write_bytes(b"precious")
    second = to_gguf(peft, tiny_model_dir, out, llama_cpp_dir=ll)
    assert second == tmp_path / "exp" / "a-2.gguf"
    assert out.read_bytes() == b"precious"  # never overwritten
    assert not list((tmp_path / "exp").glob("*.part"))


def _reader_for(monkeypatch, os_module, wanted, seconds=1.2):
    """The first os.replace of a path `wanted` accepts finds a file of it open for `seconds`, as a scanner has it."""
    import threading
    from pathlib import Path

    real, held = os_module.replace, []

    def replace(src, dst):
        if not held and wanted(str(src)):
            path = Path(src)
            held.append(open(next(p for p in sorted(path.rglob("*")) if p.is_file()) if path.is_dir() else path, "rb"))
            threading.Timer(seconds, held[0].close).start()
        return real(src, dst)

    monkeypatch.setattr(os_module, "replace", replace)
    return held


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to rename an open file")
def test_a_real_reader_of_the_new_file_is_waited_out(tiny_model_dir, tmp_path, monkeypatch):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    out = tmp_path / "exp" / "a.gguf"
    held = _reader_for(monkeypatch, os, lambda src: src.endswith(".part"))
    assert to_gguf(peft, tiny_model_dir, out, llama_cpp_dir=write_fake_llama(tmp_path / "ll")) == out
    assert held and out.read_bytes() == b"GGUF-stub" and not list((tmp_path / "exp").glob("*.part"))


@pytest.mark.parametrize("fails", [3, 10**6])
def test_a_locked_file_does_not_cost_the_conversion(tiny_model_dir, tmp_path, monkeypatch, fails):
    """A virus scanner that still reads the new file makes Windows refuse its rename for a moment. When it never lets
    go, no half-named file stays."""
    from rulzllm import keep

    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    ll = write_fake_llama(tmp_path / "ll")
    out = tmp_path / "exp" / "a.gguf"
    real, left = os.replace, [fails]

    def locked(src, dst):
        if str(src).endswith(".part") and str(dst).endswith(".gguf") and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Access is denied", str(src))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(keep.time, "sleep", lambda s: None)
    if fails == 3:
        assert to_gguf(peft, tiny_model_dir, out, llama_cpp_dir=ll) == out and out.read_bytes() == b"GGUF-stub"
    else:
        with pytest.raises(PermissionError):
            to_gguf(peft, tiny_model_dir, out, llama_cpp_dir=ll)
        assert not out.exists()
    assert not list((tmp_path / "exp").glob("*.part"))


def test_converter_failure_leaves_no_files_and_shows_the_log(tiny_model_dir, tmp_path):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    ll = write_fake_llama(tmp_path / "ll", convert_ok=False)
    with pytest.raises(ExportError, match="boom"):
        to_gguf(peft, tiny_model_dir, tmp_path / "exp" / "a.gguf", llama_cpp_dir=ll)
    assert not list((tmp_path / "exp").glob("*"))


def test_missing_converter_says_what_is_missing(tiny_model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(G, "FALLBACK_LLAMA_CPP", tmp_path / "no-fallback")
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ExportError, match="MISSING|not found"):
        to_gguf(peft, tiny_model_dir, tmp_path / "a.gguf", llama_cpp_dir=empty, appdata=tmp_path / "none")


def test_base_gguf_is_cached_and_keyed_by_content(tiny_model_dir, tmp_path):
    ll = write_fake_llama(tmp_path / "ll")
    cache = tmp_path / "cache"
    a = G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache)
    assert a.name.endswith("-f32.gguf") and a.is_file()  # tiny: f32
    a.write_bytes(b"marker")
    assert G.base_gguf(tiny_model_dir, llama_cpp_dir=ll, cache_dir=cache) == a
    assert a.read_bytes() == b"marker"  # reused, not converted again
    other = tmp_path / "other"
    shutil.copytree(tiny_model_dir, other)
    cfg = json.loads((other / "config.json").read_text(encoding="utf-8"))
    cfg["rms_norm_eps"] = 1e-5
    (other / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert G.base_gguf(other, llama_cpp_dir=ll, cache_dir=cache) != a  # config changed: new key


# ---------------------------------------------------------------------------------------------------------------
# real conversion (needs llama.cpp's converters and the real Qwen3 tokenizer files)
# ---------------------------------------------------------------------------------------------------------------

_HF_TO_GGUF = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
               "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


def _expected_gguf_names(peft: Path) -> dict[str, tuple[int, ...]]:
    """GGUF tensor name -> shape (PyTorch order) for every LoRA tensor of a PEFT folder holding dense Qwen3 layers."""
    out = {}
    with safe_open(str(peft / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            m = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight", k)
            assert m, k
            out[f"blk.{m.group(1)}.{_HF_TO_GGUF[m.group(2)]}.weight.lora_{m.group(3).lower()}"] = \
                tuple(f.get_tensor(k).shape)
    return out


@pytest.fixture(scope="session")
def real_base(tmp_path_factory):
    tok = real_tokenizer_dir()
    if tok is None or not have_converters():
        pytest.skip("needs llama.cpp's converters and the real Qwen3 tokenizer files (RULZ_QWEN3_TOKENIZER)")
    return build_real_tok_base(tmp_path_factory.mktemp("real_base"), tok)


@pytest.fixture(scope="session")
def real_peft(real_base, tmp_path_factory):
    return make_peft_adapter(real_base, tmp_path_factory.mktemp("real_peft") / "peft", rank=4, alpha=8)


def test_real_conversion_matches_the_adapter_tensors(real_base, real_peft, tmp_path):
    out = to_gguf(real_peft, real_base, tmp_path / "adapter.gguf", llama_cpp_dir=None)
    assert out.is_file() and not (tmp_path / "adapter.gguf.part").exists()
    expected = _expected_gguf_names(real_peft)
    got = gguf_tensors(out)
    assert len(expected) == 2 * 7 * 2 and set(got) == set(expected)
    assert all(got[k] == expected[k] for k in expected)
    # a second export next to it does not overwrite
    again = to_gguf(real_peft, real_base, tmp_path / "adapter.gguf", llama_cpp_dir=None)
    assert again.name == "adapter-2.gguf" and out.is_file()


def test_base_gguf_key_includes_tokenizer_and_metadata_files(tiny_model_dir, tmp_path):
    a = tmp_path / "a"
    shutil.copytree(tiny_model_dir, a)
    before = G.base_fingerprint(a)
    for name in ("tokenizer_config.json", "generation_config.json", "tokenizer.json"):
        f = a / name
        if not f.is_file():
            continue
        orig = f.read_bytes()
        f.write_bytes(orig + b" ")
        assert G.base_fingerprint(a) != before, name
        f.write_bytes(orig)
        assert G.base_fingerprint(a) == before
    (a / "chat_template.jinja").write_text("{{ x }}", encoding="utf-8")
    assert G.base_fingerprint(a) != before
