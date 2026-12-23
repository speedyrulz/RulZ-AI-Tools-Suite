"""The speed-ups of 0.9.4 give the same results as the code they replace: tokenizing in pieces, quantizing in blocks,
hashing several files at a time, the GGUF header reader, the base model without its LoRA branch, the run list."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import APP, SPECIALS, TOOLS, _train_tokenizer, make_re_sample

BITS = ["key ", " the", "\n", "\n\n", "  ", "0x5A", "é", "e\u0301", "鍵", "\U0001f511", "\x00", "\u2581", "\r\n", "<", "|>", "<|im_",
        "<|im_start", "<think", "</", "_", "a", *SPECIALS]


def _text(r: random.Random, n: int = 12) -> str:
    return "".join(r.choice(BITS) for _ in range(r.randrange(n)))


def _conversation(r: random.Random) -> list[dict]:
    msgs = [{"role": "system", "content": _text(r)}] if r.random() < 0.5 else []
    for i in range(r.randrange(1, 6)):
        msgs.append({"role": "user", "content": "Q" + _text(r)})
        for k in range(r.randrange(3)):
            msgs.append({"role": "assistant", "content": _text(r), "tool_calls": [
                {"id": f"c{i}{k}", "type": "function", "function": {"name": "calc__calc",
                                                                    "arguments": {"expr": _text(r)}}}]})
            if r.random() < 0.5:
                msgs[-1]["reasoning_content"] = _text(r)
            msgs.append({"role": "tool", "tool_call_id": f"c{i}{k}", "content": _text(r, 30)})
        msgs.append({"role": "assistant", "content": "A" + _text(r)})
        if r.random() < 0.5:
            msgs[-1]["reasoning_content"] = _text(r)
    return msgs


def _real_tokenizer():
    from transformers import AutoTokenizer

    folder = os.environ.get("RULZ_QWEN3_TOKENIZER")
    if not folder:
        pytest.skip("RULZ_QWEN3_TOKENIZER is not set")
    return AutoTokenizer.from_pretrained(folder)


@pytest.mark.parametrize("which", ["tiny", "qwen3"])
def test_pieces_give_the_whole_texts_tokens(which, tiny_tokenizer):
    from rulzllm.data import cutting, template

    tok = tiny_tokenizer if which == "tiny" else _real_tokenizer()
    r = random.Random(7)
    pieces = template.Pieces(tok)
    assert "<|im_start|>" in pieces.cuts
    whole = template.Pieces(tok)
    whole.cuts = ()  # the whole text each time, as before 0.9.4
    for _ in range(150):
        text = _text(r, 40)
        assert list(pieces.ids(text)) == tok(text, add_special_tokens=False)["input_ids"], repr(text)
    kept = 0
    for n in range(60):
        msgs, tools = _conversation(r), TOOLS if r.random() < 0.5 else None
        limit, mode = r.choice([60, 200, 600, 4000]), ("cut", "drop", "middle")[n % 3]
        new = cutting.encode_conversation(tok, msgs, tools, max_tokens=limit, long_sessions=mode, pieces=pieces)
        old = cutting.encode_conversation(tok, msgs, tools, max_tokens=limit, long_sessions=mode, pieces=whole)
        assert new == old
        kept += isinstance(new, cutting.Encoded)
    assert kept > 15


def test_a_long_session_is_tokenized_once(tiny_tokenizer, monkeypatch):
    from rulzllm.data import cutting, template

    row = make_re_sample(turns=30, filler=4)
    seen = []
    real = type(tiny_tokenizer)._encode_plus

    def counting(self, text, *a, **kw):
        seen.append(sum(map(len, text)) if isinstance(text, list) else len(text))
        return real(self, text, *a, **kw)

    pieces = template.Pieces(tiny_tokenizer)
    text = tiny_tokenizer.apply_chat_template(row["messages"], tools=row["tools"], tokenize=False)
    monkeypatch.setattr(type(tiny_tokenizer), "_encode_plus", counting)
    enc = cutting.encode_conversation(tiny_tokenizer, row["messages"], row["tools"], max_tokens=10**6, pieces=pieces)
    assert enc.turns_trained == 31
    assert sum(seen) < 1.5 * len(text)  # it was about 31 times the text


def test_pieces_stay_bounded_when_the_cuts_do_not_separate_the_turns(tiny_tokenizer):
    from rulzllm.data.template import Pieces

    pieces = Pieces(tiny_tokenizer)
    for n in range(1, 60):
        text = "### user: find the key " * n
        assert list(pieces.ids(text)) == tiny_tokenizer(text, add_special_tokens=False)["input_ids"]
        assert sum(map(len, pieces._ids.values())) <= Pieces.KEEP * len(pieces.ids(text))


def test_no_cut_where_a_token_could_change(tiny_tokenizer):
    from tokenizers import AddedToken, normalizers

    from rulzllm.data.template import cut_tokens

    def with_token(*tokens, **kw):
        tok = _train_tokenizer()
        tok.backend_tokenizer.add_special_tokens([AddedToken(t, normalized=False, **kw) for t in tokens])
        return cut_tokens(tok)

    assert set(cut_tokens(tiny_tokenizer)) >= {"<|im_start|>", "<|im_end|>"}
    assert "<|im_start|>" not in with_token("x<|im_start|>")  # contains it
    assert "<|im_start|>" not in with_token("ab<|im")  # can end inside it
    assert "<|im_start|>" not in with_token("<|im_start|>user", lstrip=True)  # starts there and strips to the left
    assert "<|im_start|>" in with_token("<|im_start|>user")
    tok = _train_tokenizer()
    tok.backend_tokenizer.add_special_tokens([AddedToken("\u0301x", normalized=False)])
    tok.chat_template += "{# \u0301x #}"
    assert "\u0301x" not in cut_tokens(tok) and "<|im_start|>" in cut_tokens(tok)  # a combining mark joins a word

    class Own(type(tiny_tokenizer)):
        def __call__(self, *a, **kw):
            return super().__call__(*a, **kw)

    tok = _train_tokenizer()
    tok.__class__ = Own
    assert cut_tokens(tok) == ()  # a class with rules of its own
    tok = _train_tokenizer()
    tok.chat_template = None
    assert cut_tokens(tok) == ()
    tok = _train_tokenizer()
    tok.backend_tokenizer.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.BertNormalizer()])
    assert cut_tokens(tok) == ()  # a normalizer that is not on the list


def test_the_data_check_does_not_load_the_model_code():
    code = ("import sys\nfrom rulzllm import prepare, source\nimport rulzllm.train\n"
            "try:\n    source.resolve_source(sys.argv[1], weights=False)\nexcept source.LoadError:\n    pass\n"
            "assert 'rulzllm.model' not in sys.modules and 'rulzllm.common.quant' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent)], cwd=APP, check=True, timeout=120)
    from rulzllm import source
    from rulzllm.model import LoadError, prepared

    assert LoadError is source.LoadError and prepared.Source is source.Source


@pytest.mark.parametrize("fmt", ["int8", "nvfp4"])
def test_quantize_blocks(fmt):
    """The blocks' bytes are quant.quantize_weight's."""
    import torch

    from rulzllm.common import quant
    from rulzllm.model.quantize import ThreadPoolExecutor, quantize_weight

    torch.manual_seed(3)
    ties = torch.tensor([0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6])
    weights = [torch.randn(512, 256), torch.randn(300, 130).to(torch.bfloat16) * 0.02, torch.zeros(130, 32),
               torch.cat([ties, -ties]).repeat(200, 4) * torch.logspace(-9, 3, 200).unsqueeze(1),
               torch.randn(260, 64) * (torch.arange(260) % 3 > 0).unsqueeze(1)]
    weights[0][5, 7] = -0.0
    with ThreadPoolExecutor(3) as pool:
        for w in weights:
            a, b = quant.quantize_weight(w, fmt), quantize_weight(w, fmt, pool)
            assert (a.fmt, a.orig_shape, a.group) == (b.fmt, b.orig_shape, b.group)
            for x, y in ((a.qdata, b.qdata), (a.scale, b.scale), (a.scale2, b.scale2)):
                assert (x is None) == (y is None)
                if x is not None:
                    assert x.dtype == y.dtype and x.shape == y.shape
                    assert x.reshape(-1).view(torch.uint8).equal(y.reshape(-1).view(torch.uint8))


def test_quantize_decoder_keeps_the_thread_count():
    import torch
    from conftest import tiny_qwen3_config
    from transformers import Qwen3ForCausalLM

    from rulzllm.model.quantize import quantize_decoder, quantized_modules

    model = Qwen3ForCausalLM(tiny_qwen3_config(600))
    before = torch.get_num_threads()
    assert quantize_decoder(model, "4bit", min_dim=16) == 14 == len(quantized_modules(model))
    assert torch.get_num_threads() == before


def test_shards_hashed_together_are_reported_in_order(tmp_path, monkeypatch):
    import hashlib

    from rulzllm.model import prepared

    data = {f"model-{i}.safetensors": bytes([i]) * (700_000 * i) for i in range(5)}
    for name, b in data.items():
        (tmp_path / name).write_bytes(b)
    sha = {name: hashlib.sha256(b).hexdigest() for name, b in data.items()}
    assert list(prepared.sha256_files(tmp_path / n for n in data)) == list(sha.values())
    assert list(prepared.sha256_files([])) == []
    manifest = {"shards": {n: {"sha256": s} for n, s in sha.items()}}
    prepared.verify_shards(tmp_path, manifest)
    (tmp_path / "model-3.safetensors").unlink()
    with pytest.raises(prepared.PreparedBaseError, match="model-3.safetensors is missing"):
        prepared.verify_shards(tmp_path, manifest)
    for i in (1, 2, 4):
        (tmp_path / f"model-{i}.safetensors").write_bytes(b"damaged")
    with pytest.raises(prepared.PreparedBaseError, match="model-1.safetensors fails its sha256"):
        prepared.verify_shards(tmp_path, manifest)
    real = prepared.sha256_file

    def unreadable(path):
        if path.name == "model-2.safetensors":
            raise PermissionError(path)
        return real(path)

    monkeypatch.setattr(prepared, "sha256_file", unreadable)
    with pytest.raises(prepared.PreparedBaseError, match="model-1.safetensors fails its sha256"):
        prepared.verify_shards(tmp_path, manifest)  # the damaged shard before the unreadable one


@pytest.mark.parametrize("add,bos,want", [(True, 7, 7), (False, 7, None), (None, 7, None), (True, None, None)])
def test_gguf_bos_from_the_header(tmp_path, monkeypatch, add, bos, want):
    gguf = pytest.importorskip("gguf")
    import numpy as np

    from rulzllm.export import logits

    path = tmp_path / "m.gguf"
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_token_list(["a", "é", "<s>"] * 50)
    w.add_token_types([1, 1, 3] * 50)
    w.add_float32("general.x", 1.5)
    w.add_array("general.tags", ["one", "two"])
    if bos is not None:
        w.add_bos_token_id(bos)
    if add is not None:
        w.add_add_bos_token(add)
    w.add_tensor("t", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with monkeypatch.context() as m:
        m.setattr(gguf, "GGUFReader", None)  # not used for this file
        assert logits._gguf_bos_id(path) == want
    monkeypatch.setattr(logits, "_gguf_scalars", lambda *a: (_ for _ in ()).throw(ValueError("unknown")))
    assert logits._gguf_bos_id(path) == want  # gguf's own reader agrees


def test_alpha_zero_skips_the_lora_branch_only_without_gradients():
    import torch

    from rulzllm.model.lora import LoraEmbedding, LoraLinear

    for m, x in ((LoraLinear(torch.nn.Linear(8, 6), 2, 4.0), torch.randn(3, 8)),
                 (LoraEmbedding(torch.nn.Embedding(9, 6), 2, 4.0), torch.tensor([[1, 2, 8]]))):
        torch.nn.init.normal_(m.lora_A)
        torch.nn.init.normal_(m.lora_B)
        with torch.no_grad():
            assert not torch.equal(m(x), m.base(x))
        m.alpha = 0.0
        assert m(x).requires_grad  # the graph is still there when gradients are on
        with torch.no_grad():
            assert torch.equal(m(x), m.base(x))


def test_list_runs_parses_a_status_file_once(tmp_path, monkeypatch):
    from rulzllm.webui import jobs

    def write(name, **status):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        tmp = d / "new"
        tmp.write_text(json.dumps(status), encoding="utf-8")
        os.replace(tmp, d / "status.json")

    write("a", state="done", step=5, steps=5, updated=10.0, checkpoints=["checkpoints/step-5"])
    write("b", state="training", step=1, steps=9, updated=20.0)
    reads = []
    real = jobs.read_status
    monkeypatch.setattr(jobs, "read_status", lambda d: reads.append(Path(d).name) or real(d))
    first = jobs.list_runs(tmp_path)
    assert [(r["name"], r["state"], r["step"]) for r in first] == [("b", "training", 1), ("a", "done", 5)]
    assert first[1]["status"] == {"state": "done", "updated": 10.0, "checkpoints": ["checkpoints/step-5"]}
    first[0]["state"] = "changed by the caller"
    assert jobs.list_runs(tmp_path)[0]["state"] == "training" and sorted(reads) == ["a", "b"]
    write("b", state="training", step=2, steps=9, updated=20.0)  # same size, another file
    assert jobs.list_runs(tmp_path)[0]["step"] == 2 and sorted(reads) == ["a", "b", "b"]
    (tmp_path / "a" / "status.json").write_text("{half", encoding="utf-8")
    assert [r["name"] for r in jobs.list_runs(tmp_path)] == ["b"]
    (tmp_path / "b" / "status.json").unlink()
    assert jobs.list_runs(tmp_path) == []


def test_keep_blocks_auto_measures_at_the_longest_sample(monkeypatch):
    """Every place that measures or verifies the kept layers uses the longest sample's length, never past max_tokens."""
    from types import SimpleNamespace as NS

    import rulzllm.model as model_pkg
    from rulzllm import train

    def sample(n):
        return NS(input_ids=range(n))

    t = object.__new__(train.Trainer)
    t.cfg = NS(data=NS(max_tokens=100), memory=NS(vram_limit_gb=None))
    for tr, held, want in (([30, 60], [10], 60), ([30], [70], 70), ([100], [5], 100), ([300], [], 100), ([], [], 100)):
        t.build = NS(train=[sample(n) for n in tr], held_out=[sample(n) for n in held])
        assert t.calibration_tokens() == want
    t.build = None
    assert t.calibration_tokens() == 100

    t.build = NS(train=[sample(60)], held_out=[])
    card, asked = NS(verified=None), []
    t.cards, t.copies, t.lora = [card], [], None
    monkeypatch.setattr(t, "copy_on", lambda pos: NS(model=None, mem=None), raising=False)
    monkeypatch.setattr(t, "_settle_card_calibration", lambda *a: None, raising=False)
    monkeypatch.setattr(t, "capacity", lambda pos: 0, raising=False)
    monkeypatch.setattr(train, "plan_kept_blocks", lambda *a, **kw: (0, {}))
    monkeypatch.setattr(train, "free_cuda", lambda: None)
    monkeypatch.setattr(model_pkg, "calibrate", lambda m, n, state=None: asked.append(n))
    t._calibrate_card(0)
    assert asked == [60]
