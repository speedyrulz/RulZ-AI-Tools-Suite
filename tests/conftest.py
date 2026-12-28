"""Shared test fixtures: no GPU, no network.

- `tiny_tokenizer`: a small byte-level BPE tokenizer trained on the fly, with Qwen3's special tokens and Qwen3's real
  chat template (tests/fixtures/qwen3_chat_template.jinja, from Qwen/Qwen3-8B, Apache-2.0), so tool calls, reasoning
  and the template's re-rendering of earlier turns behave as with the real model.
- `tiny_model_dir`: a saved random Qwen3 causal LM (2 layers, hidden 64) plus that tokenizer, loadable with
  from_pretrained like a real model folder.
- `make_re_sample` / `write_jsonl`: synthetic RE-style sessions in LLM Suite's export format
  ({"messages", "tools", "meta"}).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value does not hide the GPUs on Windows
os.environ["RULZ_EVENTS_DIR"] = ""  # job notes (rulz_events.py): none into the real %APPDATA%; a test of notes sets a folder
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import pytest

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))


@pytest.fixture(scope="session", autouse=True)
def _no_real_cache(tmp_path_factory):
    """The folder of the prepared data that all runs share (rulzllm.data.cache) and of the base GGUFs: never this
    PC's own. The trainers the tests start inherit it."""
    os.environ["RULZ_LLM_TRAINER_CACHE"] = str(tmp_path_factory.mktemp("app-cache"))


@pytest.fixture(autouse=True)
def _no_job_notes(monkeypatch):
    monkeypatch.setenv("RULZ_EVENTS_DIR", "")


@pytest.fixture(autouse=True)
def _no_real_saved_form(monkeypatch, tmp_path):
    """A test that leaves the app folder alone neither reads nor writes the saved form and presets of this install."""
    try:
        from rulzllm.webui import presets, settings
    except ImportError:
        return

    def folder(given):
        if given is not None:
            return Path(given)
        app = settings.app_dir()
        return tmp_path / "_saved_form" if app == settings.package_root() else app

    monkeypatch.setattr(presets, "_folder", folder)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>"]

TOOLS = [{"type": "function", "function": {
    "name": "rea__decompile", "description": "Decompile a function of the opened binary.",
    "parameters": {"type": "object", "properties": {"address": {"type": "string"}}, "required": ["address"]}}},
    {"type": "function", "function": {
        "name": "calc__calc", "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}}]

_CORPUS = [
    "The key is derived from the user name by xoring every byte with 0x5A and adding the index.",
    "Decompiled function at 0x401000 reads argv[1] and compares it with a stack string.",
    "def check(s): return sum(ord(c) for c in s) % 97 == 13",
    "The answer is DIAG=1. Run the binary with that environment variable set.",
    "Plain prose for the text windows: the river ran past the mill and the miller counted sacks of grain.",
    "{\"address\": \"0x401000\"} {\"expr\": \"0x5A ^ 0x13\"} tool call arguments JSON",
] * 20


def _train_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(_CORPUS, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=SPECIALS[1:])
    fast.chat_template = (FIXTURES / "qwen3_chat_template.jinja").read_text(encoding="utf-8")
    return fast


def pytest_sessionstart(session):
    """The CPU this run is on, first and with -q too. fp32 results depend on its instruction set (torch, MKL and
    oneDNN pick their kernels by it; see TOL in test_model_memory.py) and CI's runners are not all alike: one run
    there died of an illegal instruction, and a run that dies prints no summary."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        import platform

        # (Windows sets PROCESSOR_IDENTIFIER: no WMI query through platform)
        cpu = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()
        reporter.write_line(f"CPU: {cpu}, {os.cpu_count()} logical cores")


def pytest_terminal_summary(terminalreporter):
    """What torch ran the numeric tests with, to match a failing comparison to its kernels."""
    torch = sys.modules.get("torch")
    if torch is None:  # no test of this run imported it
        return
    terminalreporter.write_line(f"torch {torch.__version__}, {torch.get_num_threads()} threads, CPU capability "
                                f"{torch.backends.cpu.get_cpu_capability()}")


@pytest.fixture(scope="session")
def tiny_tokenizer():
    return _train_tokenizer()


def tiny_qwen3_config(vocab_size: int, **over):
    from transformers import Qwen3Config

    kw = dict(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, tie_word_embeddings=False,
              rms_norm_eps=1e-6, rope_theta=10000.0)
    kw.update(over)
    return Qwen3Config(**kw)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, tiny_tokenizer):
    """A saved tiny random Qwen3 model folder (safetensors + config + tokenizer), fp32 weights, seed 0."""
    import torch
    from transformers import Qwen3ForCausalLM

    out = tmp_path_factory.mktemp("tiny_qwen3")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_qwen3_config(len(tiny_tokenizer)))
    model.save_pretrained(out)
    tiny_tokenizer.save_pretrained(out)
    return out


def make_re_sample(task: str = "s1-keygen-000", turns: int = 3, *, reasoning: bool = True, bad_args: bool = False,
                   filler: int = 1) -> dict:
    """An LLM Suite RE export row: system, user task, `turns` assistant tool calls with tool results, final answer."""
    msgs = [{"role": "system", "content": "You are a reverse engineer. Use the tools."},
            {"role": "user", "content": f"Task {task}: find the license key for user 'alice'. " * filler}]
    for i in range(turns):
        args = "{not json" if (bad_args and i == 0) else {"address": f"0x40{i}000"}
        m = {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": "rea__decompile", "arguments": args}}]}
        if reasoning:
            m["reasoning_content"] = f"Step {i}: look at the function at 0x40{i}000. " * filler
        msgs.append(m)
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}",
                     "content": f"int check(char *s) {{ return s[{i}] ^ 0x5A; }} " * filler})
    final = {"role": "assistant", "content": "The key is ALICE-5A13."}
    if reasoning:
        final["reasoning_content"] = "All checks combine into the key."
    msgs.append(final)
    return {"messages": msgs, "tools": TOOLS,
            "meta": {"task": task, "family": task.split("-")[1] if "-" in task else "x", "graded": True,
                     "outcome": "pass", "tier": "easy", "model": "test", "conversation": "c1"}}


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def re_jsonl(tmp_path):
    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3) for i in range(12)]
    return write_jsonl(tmp_path / "train.jsonl", rows)
