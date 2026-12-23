"""What the run holds in RAM and when it lets go of it: shared token numbers, JSONL read line by line, one page-locked
copy of block-swapped weights for two cards, the model and dataset gone before the export, a helper that does not keep
the dataset. The results are the same either way; these tests watch the memory and the equality. CPU only."""
from __future__ import annotations

import gc
import json
import tracemalloc
import weakref

import pytest
import torch
from torch import nn

from rulzllm import train
from rulzllm.data import SharedInts, build_dataset, formats
from test_train_support import make_cfg, stop_at


# ------------------------------------------------------------------------------------------------ token numbers
def test_shared_ints_equal_plain_tuples_and_take_a_fraction_of_the_ram():
    values = [(i * 7919) % 150_000 for i in range(400_000)]
    raw = torch.tensor(values, dtype=torch.int32).numpy()
    tracemalloc.start()
    plain = [tuple(raw.tolist()) for _ in range(2)]
    a = tracemalloc.get_traced_memory()[0]
    ints = SharedInts()
    shared = [ints(raw.tolist()) for _ in range(2)]
    b = tracemalloc.get_traced_memory()[0] - a
    tracemalloc.stop()
    assert shared == plain and hash(shared[0]) == hash(plain[0]) and type(shared[0]) is tuple
    assert all(type(x) is int for x in shared[0][:10]) and shared[0][5] is shared[1][5]
    assert b < 0.65 * a  # (small here because the table of 150,000 numbers counts; its share shrinks with the data)


def test_a_built_and_a_cached_dataset_share_their_numbers(tmp_path, tiny_model_dir, tiny_tokenizer, re_jsonl):
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    first = build_dataset(cfg.data, tiny_tokenizer, max_tokens=2048, cache_dir=tmp_path / "cache")
    again = build_dataset(cfg.data, tiny_tokenizer, max_tokens=2048, cache_dir=tmp_path / "cache")
    assert (first.report["cache"], again.report["cache"]) == ("miss", "hit")
    assert first.fingerprint == again.fingerprint
    for b in (first, again):
        rows = b.train + b.held_out
        flat = [t for s in rows for t in (*s.input_ids, *s.labels)]
        assert len({id(t) for t in flat}) == len(set(flat)) < len(flat)
    assert [(s.input_ids, s.labels) for s in first.train] == [(s.input_ids, s.labels) for s in again.train]


# ------------------------------------------------------------------------------------------------ JSONL
def _old_rows(file):
    """iter_json_rows as it was: the whole text at once."""
    try:
        text = file.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise formats.DataError(formats.REFUSE_NOT_UTF8) from None
    if text.lstrip().startswith("["):
        try:
            items = json.loads(text)
        except ValueError:
            rows = list(formats._json_lines(text.split("\n")))
            if any(err is None for _, _, err in rows):
                yield from rows
            else:
                yield 1, None, formats.REFUSE_JSON
            return
        for i, obj in enumerate(items, 1):
            yield i, obj, None
        return
    yield from formats._json_lines(text.split("\n"))


@pytest.mark.parametrize("raw", [
    b"", b"\n", b" \n\t\n", b'{"a": 1}', b'{"a": 1}\n', b'{"a": 1}\r\n{"b": 2}\r\n', b'{"a": 1}\r{"b": 2}',
    b'\xef\xbb\xbf{"a": 1}\n\n  \n{"b": 2}\n', '{"a": "x\u2028y\u0085z\x0cw"}\n{"b": 2}'.encode(),
    b'{"a": 1}\nnot json\n{"b": 2}\n', b'5\n"x"\nnull\n', b'[{"a": 1}, {"b": 2}]', b'\n\n  [{"a": 1}]\n',
    b'\xef\xbb\xbf[\n{"a": 1},\n{"b": 2}\n]\n', b'[1, 2]\n[3]\n', b"[broken", b"[broken\nworse\n",
    '\u00a0[{"a": 1}]'.encode(), '\u2028{"a": 1}\n'.encode(), b"\x1c\n[1]\n",
])
def test_jsonl_line_by_line_gives_the_rows_the_whole_text_gave(tmp_path, raw):
    f = tmp_path / "x.jsonl"
    f.write_bytes(raw)
    assert list(formats.iter_json_rows(f)) == list(_old_rows(f))


@pytest.mark.parametrize("raw", [b"\xff\xfe{", b'{"a": 1}\n' * 20_000 + b"\xff\n", b"[1,\n\xff]"])
def test_a_file_that_is_not_utf8_is_still_refused(tmp_path, raw):
    f = tmp_path / "x.jsonl"
    f.write_bytes(raw)
    with pytest.raises(formats.DataError, match="UTF-8"):
        list(formats.iter_json_rows(f))


def test_jsonl_is_not_held_whole(tmp_path):
    f = tmp_path / "x.jsonl"
    row = json.dumps({"text": "a" * 2000 + "\U0001f600"}, ensure_ascii=False)
    f.write_text("\n".join([row] * 4000), encoding="utf-8")  # 8 MB
    tracemalloc.start()
    n = sum(1 for _ in formats.iter_json_rows(f))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert n == 4000 and peak < 1_000_000  # (it was 8 bytes a character: 64 MB)


# ------------------------------------------------------------------------------------------------ two copies
def test_two_copies_stream_from_one_page_locked_copy(monkeypatch):
    from rulzllm.common.blockswap import BlockSwap
    from rulzllm.model.seam import share_swapped

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)) for _ in range(3))
            self.layers.requires_grad_(False)
            for i, m in enumerate(self.layers):
                m.register_buffer("scale", torch.full((4,), float(i)))

    pinned = []

    def pin(t, *a, **k):  # as CUDA's: a tensor that is page-locked already comes back as it is
        if any(t.data_ptr() == p.data_ptr() for p in pinned):
            return t
        pinned.append(t.clone())
        return pinned[-1]

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(BlockSwap, "_enough_ram_to_pin", lambda self: True)

    def swap(net):  # the page-locking part of a CUDA block swap (its GPU part cannot run here)
        s = BlockSwap(net, [0, 1], "cpu", pin=False)
        for i, rows in s.entries.items():
            s.entries[i] = [(m, n, b, t.pin_memory()) for m, n, b, t in rows]
        return s

    a, b = Net(), Net()
    b.load_state_dict(a.state_dict())
    sa = swap(a)
    once = len(pinned)
    share_swapped(sa, a, b)
    sb = swap(b)
    assert once == len(pinned) == 10  # nothing page-locked twice
    for i in (0, 1):
        for (ma, na, _, ta), (mb, nb, _, tb) in zip(sa.entries[i], sb.entries[i]):
            assert na == nb and ma is not mb and ta.data_ptr() == tb.data_ptr() and torch.equal(ta, tb)
    assert a.layers[2][0].weight.data_ptr() != b.layers[2][0].weight.data_ptr()  # not swapped: each its own
    a.layers[0][0].weight.data = torch.zeros(8, 8)  # one copy's swap rebinding its weight leaves the other alone
    assert b.layers[0][0].weight.abs().sum() > 0


def test_a_two_copies_run_shares_the_swapped_weights(tmp_path, tiny_model_dir, re_jsonl):
    """The trainer's own call: on the real model with LoRA, tiles and lean norms, every swapped tensor of the second
    copy is the first copy's."""
    seen = []

    def on_step(trainer, step):
        a, b = (c.mem.block_swap.entries for c in trainer.copies)
        assert a.keys() == b.keys()
        for i in a:
            assert [r[1] for r in a[i]] == [r[1] for r in b[i]]
            seen.extend(x[3].data_ptr() == y[3].data_ptr() for x, y in zip(a[i], b[i]))

    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, gpus={"mode": "two_copies", "devices": [0, 1]},
                   train={"max_steps": 1, "tokens_per_step": 4096}, memory={"block_swap": 2, "tile_mlp": 8})
    assert train.run(cfg, devices=["cpu", "cpu"], on_step=on_step)["state"] == "done"
    assert len(seen) > 10 and all(seen)


# ------------------------------------------------------------------------------------------------ the export
@pytest.mark.parametrize("resumed", [False, True])
def test_the_model_and_the_dataset_are_gone_when_the_export_starts(tmp_path, tiny_model_dir, re_jsonl, monkeypatch,
                                                                   resumed):
    import rulzllm.export.__main__ as exporter

    probes = tmp_path / "probes.jsonl"
    probes.write_text(json.dumps({"id": "p", "messages": [{"role": "user", "content": "hi"}]}) + "\n", "utf-8")
    refs, alive = {}, []

    def on_step(trainer, *a):
        refs.update(model=weakref.ref(trainer.model), build=weakref.ref(trainer.build))

    real = exporter.export_job

    def export_job(*a, **k):
        gc.collect()
        alive.append([n for n, r in refs.items() if r() is not None])
        return real(*a, **k)

    monkeypatch.setattr(exporter, "export_job", export_job)
    over = {"eval": {"probes": str(probes), "max_new_tokens": 2}}
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, train={"max_steps": 2}, **over)
    if resumed:
        assert train.run(cfg, device="cpu", on_step=stop_at(1))["state"] == "stopped"
        (tmp_path / "job" / "STOP").unlink(missing_ok=True)
        alive.clear()
    res = train.run(cfg, device="cpu", on_step=on_step, resume=resumed)
    assert res["state"] == "done" and refs and alive and alive[0] == []


# ------------------------------------------------------------------------------------------------ the helper
@pytest.mark.parametrize("pairs_on", [False, True])
def test_the_helper_builds_the_dataset_only_for_pairs_and_does_not_keep_it(tmp_path, tiny_model_dir, monkeypatch,
                                                                            pairs_on):
    from test_helper import drain, make_job, new_helper

    job, _, add, _ = make_job(tmp_path, tiny_model_dir, pairs_on=pairs_on)
    add(5)
    calls = []
    real = train.build_data
    monkeypatch.setattr(train, "build_data", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    h = new_helper(job)
    drain(job)
    assert h.run() == 0
    assert len(calls) == int(pairs_on) and h.evaluator.build is None
