"""Audit fixes in the data paths: duplicate scoring (P3), the ACE-Step render's text-encoder cache (P2), a damaged audio
file (B10), a non-finite BPM (B13) and export names (B14). CPU only, no weights."""
from __future__ import annotations

import json
import struct
import types
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)
from rulzmusic import prepare
from rulzmusic.prep import duplicates
from rulzmusic.families.acestep15 import stage as ace_stage
from test_acestep15_stage import FakeTextEncoder, FakeTokenizer, tiny_stage
from test_prepare import World, fields, run, song


# ---- P3: duplicate scoring

def old_score(a, b, ref):
    """score() as it was before the fix: a Python loop of traces over the offsets."""
    ref = duplicates._unit(ref)
    ca, cb = duplicates._centred(a, ref), duplicates._centred(b, ref)
    short, long = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    sim = short @ long.T
    n, m = sim.shape
    value = max(float(np.trace(sim, offset=k)) / n for k in range(m - n + 1))
    if n >= duplicates.SIMILAR_LENGTH * m:
        value = max(value, float(duplicates._unit(ca.mean(axis=0)) @ duplicates._unit(cb.mean(axis=0))))
    return value


def old_find_pairs(embeddings, threshold, ref):
    names = sorted(embeddings)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            value = old_score(embeddings[a], embeddings[b], ref)
            if value >= threshold:
                pairs.append({"a": a, "b": b, "score": round(value, 4)})
    return sorted(pairs, key=lambda p: (-p["score"], p["a"], p["b"]))


def random_songs(count: int, seed: int = 3, dim: int = 24):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=dim).astype(np.float32)
    songs = {}
    for i in range(count):
        x = rng.normal(size=(int(rng.integers(3, 9)), dim)).astype(np.float32) + base * 1.5
        songs[f"s{i:02d}"] = x
    songs["copy"] = songs["s01"][1:] + rng.normal(size=songs["s01"][1:].shape).astype(np.float32) * 0.01
    return songs, base


def test_the_diagonal_means_match_the_trace_loop_on_hand_made_matrices():
    # sim[i, j] = 10 * i + j: the diagonal at offset k sums to n * k + 10 * (0 + 1 + .. + n - 1) + ...
    short = np.eye(3, 5, dtype=np.float32)  # n = 3 windows
    long = np.eye(5, 5, dtype=np.float32)
    sim = short @ long.T
    expected = max(float(np.trace(sim, offset=k)) / 3 for k in range(3))
    assert duplicates._aligned_best(short, long) == pytest.approx(expected) == pytest.approx(1.0)
    # the best offset is not the first one: rows 0-1 of `short` match rows 2-3 of `long`
    long = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    short = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    sim = short @ long.T
    loop = max(float(np.trace(sim, offset=k)) / 2 for k in range(4))
    assert loop == 1.0 and duplicates._aligned_best(short, long) == 1.0
    # equal lengths: one offset only
    both = np.array([[1, 0], [0, 1]], dtype=np.float32)
    assert duplicates._aligned_best(both, both) == 1.0
    # a single-window song against a longer one: the best single window
    one = np.array([[0, 1, 0]], dtype=np.float32)
    assert duplicates._aligned_best(one, long) == 1.0


def test_find_pairs_gives_the_same_pairs_and_scores_as_the_old_loop():
    songs, ref = random_songs(14)
    for threshold in (-1.0, 0.0, 0.5, 0.86):
        assert duplicates.find_pairs(songs, threshold, ref) == old_find_pairs(songs, threshold, ref)
    new = duplicates.find_pairs(songs, -1.0, ref)
    assert any(p["a"] == "copy" or p["b"] == "copy" for p in new) and len(new) == 15 * 14 // 2
    names = sorted(songs)
    unit = duplicates._unit(ref)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert abs(duplicates.score(songs[a], songs[b], unit) - old_score(songs[a], songs[b], ref)) < 1e-5


def test_find_pairs_centres_each_song_once(monkeypatch):
    songs, ref = random_songs(6)
    calls = []
    real = duplicates._centred
    monkeypatch.setattr(duplicates, "_centred", lambda w, r: calls.append(1) or real(w, r))
    duplicates.find_pairs(songs, 0.5, ref)
    assert len(calls) == len(songs)  # it was twice per pair before


def test_find_pairs_uses_one_blas_thread_and_puts_the_count_back(monkeypatch):
    # a thread per visible CPU for a tiny matrix stalled the comparison where fewer CPUs may be used
    threadpoolctl = pytest.importorskip("threadpoolctl")

    def blas_threads():
        return [p["num_threads"] for p in threadpoolctl.threadpool_info() if p["user_api"] == "blas"]

    songs, ref = random_songs(4)
    seen = []
    real = duplicates._score_centred
    monkeypatch.setattr(duplicates, "_score_centred", lambda *a: seen.append(max(blas_threads())) or real(*a))
    with threadpoolctl.threadpool_limits(2, "blas"):
        before = blas_threads()
        if max(before, default=1) < 2:
            pytest.skip("numpy's BLAS has one thread here")
        duplicates.find_pairs(songs, 0.5, ref)
        assert seen and set(seen) == {1}
        assert blas_threads() == before


def test_a_bad_song_only_fails_when_a_pair_needs_it():
    songs = {"a": np.ones((2, 4), dtype=np.float32)}
    assert duplicates.find_pairs(songs, 0.5, np.array([1.0, 0, 0, 0])) == []  # one song: no pair, no centring


# ---- P2: the render caches the prompts' encodings

class Recorder:
    """Stands in for model.generate_audio: keeps what the render handed over."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append({k: v.clone() for k, v in kw.items() if isinstance(v, torch.Tensor)} | {"seed": kw["seed"]})
        return {"target_latents": kw["src_latents"]}


def render_stage(tmp_path, encoder, tokenizer, loads, cache_size=64):
    stage = tiny_stage()
    stage.files = types.SimpleNamespace(text_encoder_dir="enc")  # reloadable: a render frees the encoders
    stage._silence = torch.zeros(1, 20, 64)
    stage.PROMPT_CACHE_SIZE = cache_size

    def load(device, dtype):
        loads.append(1)
        return tokenizer, encoder

    stage._tokenizer_and_text_encoder = load
    stage.get_codec = lambda: types.SimpleNamespace(decode=lambda latents: torch.zeros(1, 2, 480))
    nets = stage.load_trainable(None)
    recorder = Recorder()
    nets["dit"].generate_audio = recorder
    return stage, nets, recorder


PROMPTS = [{"name": "a", "caption": "lofi rain", "lyrics": "la la"}, {"name": "b", "caption": "metal"}]


def render_seeds(stage, nets, prompts, seeds, tmp_path):
    for seed in seeds:
        stage.render_all(nets, prompts, 0.4, seed, 8, 5.0, tmp_path / f"s{seed}", 0)


def test_four_seeds_of_one_prompt_set_load_the_text_encoder_once(tmp_path):
    torch.manual_seed(0)
    encoder, tokenizer = FakeTextEncoder().eval(), FakeTokenizer()
    loads, plain_loads = [], []
    cached, nets, rec = render_stage(tmp_path, encoder, tokenizer, loads)
    plain, plain_nets, plain_rec = render_stage(tmp_path, encoder, tokenizer, plain_loads, cache_size=0)
    render_seeds(cached, nets, PROMPTS, [1, 2, 3, 4], tmp_path / "c")
    render_seeds(plain, plain_nets, PROMPTS, [1, 2, 3, 4], tmp_path / "p")
    assert len(loads) == 1 and len(plain_loads) == 4  # the cache off is the old behaviour
    assert len(rec.calls) == len(plain_rec.calls) == 8
    for got, want in zip(rec.calls, plain_rec.calls):
        assert got.keys() == want.keys()
        for key in got:
            if isinstance(got[key], torch.Tensor):
                assert got[key].dtype == want[key].dtype and torch.equal(got[key], want[key]), key
            else:
                assert got[key] == want[key]
    cached.render_all(nets, PROMPTS + [{"name": "c", "caption": "a new prompt"}], 0.4, 5, 8, 5.0, tmp_path / "n", 0)
    assert len(loads) == 2  # a new prompt loads it again
    cached.render_all(nets, PROMPTS, 0.4, 6, 8, 5.0, tmp_path / "m", 0)
    assert len(loads) == 2


def test_a_different_length_is_a_different_prompt_and_the_cache_is_bounded(tmp_path):
    encoder, tokenizer = FakeTextEncoder().eval(), FakeTokenizer()
    loads = []
    stage, nets, rec = render_stage(tmp_path, encoder, tokenizer, loads, cache_size=2)
    stage.render_all(nets, PROMPTS[:1], 0.4, 1, 8, 5.0, tmp_path / "a", 0)
    stage.render_all(nets, PROMPTS[:1], 2.0, 1, 8, 5.0, tmp_path / "b", 0)  # the prompt text names the duration
    assert len(loads) == 2
    three = [{"name": f"p{i}", "caption": f"c{i}"} for i in range(3)]
    stage.render_all(nets, three, 2.0, 1, 8, 5.0, tmp_path / "c", 0)  # more prompts than the cache holds
    assert len(rec.calls) == 5 and len(stage._prompt_encodings) == 2


# ---- B10: a damaged audio file

def tiny_png() -> bytes:
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00")) + chunk(b"IEND", b""))


@pytest.mark.parametrize("content", [b"", b"this is not audio at all" * 10, tiny_png()],
                         ids=["empty", "corrupt", "no-audio-stream"])
def test_a_damaged_audio_file_raises_a_clear_error(tmp_path, content):
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=r"Could not read .*bad\.wav as audio .*replace or remove the file"):
        ace_stage.load_audio_stereo(path)


# ---- B13: a non-finite BPM

@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_non_finite_bpm_fails_that_songs_field_only(tmp_path, world, value):
    first, second = song(tmp_path, "a"), song(tmp_path, "b")
    seen = []

    def bpm(wave, sr):
        seen.append(1)
        return value if len(seen) == 1 else 90.0

    prepare.get_analysis().bpm = bpm  # the World's fake analysis object
    run(tmp_path, captions="none", lyrics="none")
    a, b = fields(tmp_path, first), fields(tmp_path, second)
    assert a["bpm"]["status"] == "failed" and a["keyscale"]["status"] == "written"
    assert b["bpm"]["status"] == "written" and b["bpm"]["value"] == 90


# ---- B14: export names

BAD_NAMES = ["x:stream", "a:b", "..", ".", "a/b", "a\\b", "", "x\n", "x\ty", "a<b", "a>b", 'a"b', "a|b", "a?b", "a*b",
             "x.", "x ", "CON", "nul", "Com1", "LPT9.txt", "aux.safetensors", "x" * 121]
GOOD_NAMES = ["song", "my run", "My Run (v2)-chosen", "-x", ".x", "n\u00e4me", "x" * 120, "console", "COM10", "A" * 64 + "-chosen"]


@pytest.mark.parametrize("name", GOOD_NAMES)
def test_a_plain_name_with_spaces_or_odd_characters_passes(name):
    from rulzmusic.export_checkpoint import check_export_name

    assert check_export_name(name) == name


@pytest.mark.parametrize("name", BAD_NAMES)
def test_a_bad_export_name_is_refused_everywhere(tmp_path, name):
    from rulzmusic.export_checkpoint import check_export_name

    with pytest.raises(ValueError, match="plain file name"):
        check_export_name(name)


def test_ace_keep_refuses_a_stream_name_before_writing(tmp_path):
    from rulzmusic.core.loop import save_checkpoint, trainable_parameters
    from rulzmusic.export_checkpoint import export_checkpoint

    stage = tiny_stage(seed=7)
    nets = stage.load_trainable(None)
    params = trainable_parameters(nets)
    optimizer = torch.optim.AdamW(list(params.values()))
    save_checkpoint(tmp_path / "checkpoints" / "checkpoint-000003", 3, params, optimizer,
                    torch.Generator().manual_seed(1), np.random.default_rng(1))
    cfg = {"family": "acestep15", "dataset": str(tmp_path), "output_dir": str(tmp_path), "name": "song",
           "model": {"rank": 4, "alpha": 8}, "rights": {"source": "own", "note": "test"}}
    (tmp_path / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(ValueError, match="plain file name"):
        export_checkpoint(tmp_path, 3, "x:stream")
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert Path(export_checkpoint(tmp_path, 3)["lora"]).name == "song-chosen.safetensors"  # the default still works


def test_sa3_keep_and_write_exports_refuse_a_stream_name(tmp_path):
    from rulzmusic.families.stableaudio3 import export, keep
    from rulzmusic.families.stableaudio3.stage import SA3Settings

    key = "dit.model.layer.parametrizations.weight.0.lora_A"
    folder = tmp_path / "checkpoints" / "checkpoint-000001"
    folder.mkdir(parents=True)
    (folder / "state.json").write_text("{}", encoding="utf-8")
    save_file({key: torch.zeros(2, 2)}, str(folder / "trainable.safetensors"))
    cfg = types.SimpleNamespace(name="run", model={"variant": "small-music-base"})
    with pytest.raises(ValueError, match="plain file name"):
        keep.export_from_checkpoint(tmp_path, 1, "x:stream", cfg)
    tensors = {"model.layer.parametrizations.weight.0.lora_A": torch.zeros(2, 2)}
    with pytest.raises(ValueError, match="plain file name"):
        export.write_exports(tmp_path, "x:stream", tensors, {}, {}, SA3Settings(variant="small-music-base"), {},
                             tmp_path / "LICENSE.md")
    assert not any(":" in p.name for p in tmp_path.rglob("*"))
