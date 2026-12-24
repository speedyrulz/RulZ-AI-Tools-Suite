"""Runs made with earlier versions keep resuming: data fingerprints pinned for every way of fitting samples, and a real
checkpoint written by 0.9.6. A failure here means an update would refuse (or silently change) the user's existing runs:
leave a new setting out of `fingerprint` / `training_hash` at its default instead of updating a pin.

tests/fixtures/run_0_9_6 was written by 0.9.6 itself: a tiny random Qwen3 model with its tokenizer, twelve synthetic RE
sessions and the checkpoint of a run stopped after step 2 of 4. The tokenizer is a stored file, so the pins do not
depend on the tokenizers version that trains one."""
from __future__ import annotations

import json
import shutil

import pytest

from conftest import FIXTURES, make_re_sample, write_jsonl

RUN = FIXTURES / "run_0_9_6"

# From 0.9.6's own code: (data settings, fingerprint).
PINNED = {
    "cut": ({"long_sessions": "cut"}, "09f4707cf369cdee10c72f23145d2dae29ef6b0dea2baed934fcd1e8a1600bff"),
    "drop": ({"long_sessions": "drop"}, "93ec047844941e7ef44d36eeb2671c66aeae8078f4fa53515f80d036cda42190"),
    "middle": ({"long_sessions": "middle"}, "383a6285a7702a2ef7528b04b2d37b1adf7dbe46fa9cb3c570b044a20f39e4cc"),
    "held_out_ids": ({"held_out": {"every": 0, "ids": ["s1-keygen-003"]}},
                     "399316ca17a2c4b5ca5c307041099ff51fad3c5d35f8ebcea7b60227e549dbd6"),
    "chat": ({"held_out": {"every": 3}}, "63321b50da78f14244463d4ecdd4331d1e01f035a8ce1993ec97ed130e746f66"),
    "text": ({"text_window": 64, "text_overlap": 8, "held_out": {"every": 2}},
             "89ad14bf261dacc8e42cb3f20de10b53b73a31b3234d760fd1834534e5325ad5"),
}


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(RUN / "model")


def _sources(folder, case: str) -> list[dict]:
    if case == "text":
        folder = folder / "docs"  # sample ids use the folder's name
        folder.mkdir()
        for i in range(3):
            (folder / f"doc{i}.txt").write_bytes((f"Document {i}. The river ran past the mill. " * 20).encode())
        return [{"path": str(folder), "kind": "text"}]
    if case == "chat":
        rows = [{"messages": [{"role": "user", "content": f"Question {i}?"},
                              {"role": "assistant", "content": f"Answer {i}."}]} for i in range(12)]
        return [{"path": str(write_jsonl(folder / "chat.jsonl", rows))}]
    rows = [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 4, filler=1 + i % 3) for i in range(12)]
    return [{"path": str(write_jsonl(folder / "train.jsonl", rows))}]


@pytest.mark.parametrize("case", PINNED)
def test_data_fingerprints_are_those_of_0_9_6(tmp_path, tokenizer, case):
    from rulzllm import config
    from rulzllm.data import build_dataset

    over, want = PINNED[case]
    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"},
                            "data": {"sources": _sources(tmp_path, case), "max_tokens": 900, **over}})
    build = build_dataset(cfg.data, tokenizer, max_tokens=cfg.data.max_tokens)
    assert build.train and build.held_out
    if case in ("cut", "middle"):  # the pin covers sessions that were really shortened
        assert any(s.cut for s in build.train)
    assert build.fingerprint == want


def test_a_checkpoint_of_0_9_6_resumes(tmp_path):
    from rulzllm import train
    from test_train_support import make_cfg, status

    run = tmp_path / "run"
    shutil.copytree(RUN, run)
    job = tmp_path / "job"
    shutil.copytree(run / "checkpoints", job / "checkpoints")
    before = json.loads((job / "checkpoints" / "step-2" / "trainer_state.json").read_text(encoding="utf-8"))
    cfg = make_cfg(job, run / "model", run / "train.jsonl", train={"max_steps": 4, "eval_every": 2})
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and res["resumed_from"] == 2 and res["step"] == 4
    assert res["losses"][:2] == before["losses"] and res["held_out"][:2] == before["held_out"]
    assert status(job)["data"]["fingerprint"] == before["data_fingerprint"]
