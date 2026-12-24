"""Probes and scores: the held-out pick, the probe list, the summary maths, the resume state, the Scorer on fake scorer
models, and a whole `run` with probes on a fake stage (no model weights, no GPU, no downloads)."""
from __future__ import annotations

import json
import logging
import types
from pathlib import Path

import numpy as np
import pytest

from fakes import FakeFlowStage  # noqa: F401  (sets up sys.path)
from rulzmusic import probes
from rulzmusic import train as cli
from test_cli import _song
from test_samples import RenderingStage

D = 4


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------------- the pick

def _name(i: int, want_pick: bool | None = None) -> str:
    """The i-th file name whose hash is (or is not) held out, or any name when `want_pick` is None."""
    n = 0
    while True:
        name = f"song{i}_{n}.wav"
        picked = probes._hash(name) % probes.HELD_OUT_MODULO == 0
        if want_pick is None or picked == want_pick:
            return name
        n += 1


def _folder(tmp_path: Path, names: list[str]) -> Path:
    root = tmp_path / "ds"
    root.mkdir(parents=True, exist_ok=True)
    for n in names:
        (root / n).write_bytes(b"x")
    return root


def test_choose_held_out_is_stable_when_a_song_is_added(tmp_path):
    names = [_name(i, False) for i in range(10)] + [_name(10, True), _name(11, True)]
    root = _folder(tmp_path, names)
    before = probes.choose_held_out(root)
    assert before == sorted(n for n in names if probes._hash(n) % 8 == 0) and len(before) == 2
    extra = _folder(tmp_path, [_name(20, False), _name(21, False)])  # same folder: two more songs
    assert extra == root
    assert probes.choose_held_out(root) == before  # the others never move
    (root / _name(30, True)).write_bytes(b"x")  # a new song that is itself picked adds only itself
    assert set(probes.choose_held_out(root)) == set(before) | {_name(30, True)}


def test_choose_held_out_skips_duplicate_songs_and_small_folders(tmp_path):
    picked_a, picked_b = _name(0, True), _name(1, True)
    names = [picked_a, picked_b] + [_name(i, False) for i in range(2, 9)]
    root = _folder(tmp_path, names)
    assert probes.choose_held_out(root) == sorted([picked_a, picked_b])
    from rulzmusic.prep import duplicates

    duplicates.save_report(root, [{"a": picked_a, "b": names[2], "score": 0.9}], 0.85)
    assert probes.choose_held_out(root) == [picked_b]  # a song in a visible pair is never held out
    assert probes.choose_held_out(_folder(tmp_path / "small", names[:5])) == []  # fewer than 6 songs: none


def test_choose_held_out_without_report_or_with_a_broken_one(tmp_path):
    names = [_name(0, True)] + [_name(i, False) for i in range(1, 8)]
    root = _folder(tmp_path, names)
    store = root / ".rulz_prep"
    from rulzmusic.prep.store import STORE_DIR

    (root / STORE_DIR).mkdir(exist_ok=True)
    (root / STORE_DIR / "duplicates.json").write_text("{not json", encoding="utf-8")
    assert probes.choose_held_out(root) == [names[0]]
    assert not store.exists() or True


def test_choose_held_out_falls_back_to_the_smallest_hash_and_never_takes_all(tmp_path):
    names = [_name(i, False) for i in range(7)]
    root = _folder(tmp_path, names)
    assert probes.choose_held_out(root) == [min(names, key=probes._hash)]
    every = _folder(tmp_path / "all", [_name(i, True) for i in range(6)])
    assert len(probes.choose_held_out(every)) == 5  # one song always stays for training


def test_held_out_songs_resolution_order(tmp_path):
    names = [_name(0, True)] + [_name(i, False) for i in range(1, 8)]
    root = _folder(tmp_path, names)
    assert probes.held_out_songs(root, None) == [names[0]]  # automatic
    (root / probes.DATASET_FILE).write_text(json.dumps({"held_out": [names[3], "gone.wav"], "rights": {}}),
                                            encoding="utf-8")
    assert probes.held_out_songs(root, None) == [names[3]]  # the dataset file; a missing path is ignored
    assert probes.held_out_songs(root, [names[5]]) == [names[5]]  # the config list wins
    assert probes.held_out_songs(root, []) == []  # an empty list holds none out
    (root / probes.DATASET_FILE).write_text(json.dumps({"held_out": []}), encoding="utf-8")
    assert probes.held_out_songs(root, None) == []
    assert probes.held_out_explicit(root, None) and not probes.held_out_explicit(tmp_path, None)


def test_settings_validation():
    s = probes.ProbeSettings.from_dict({})
    assert s.seeds == [42, 7, 1234, 99] and s.scores == list(probes.SCORES) and s.device == "auto"
    for bad in ({"seeds": []}, {"seeds": [1, 1]}, {"seeds": ["a"]}, {"scores": ["clap", "loud"]}, {"neutral": " "},
                {"device": "cuda"}, {"held_out": "a.wav"}, {"nope": 1}):
        with pytest.raises(ValueError):
            probes.ProbeSettings.from_dict(bad)
    with pytest.raises(ValueError, match="samples"):
        cli.RunConfig.from_dict({"family": "f", "dataset": "d", "output_dir": "o", "probes": {}})
    ok = cli.RunConfig.from_dict({"family": "f", "dataset": "d", "output_dir": "o", "samples": {}, "probes": {}})
    assert ok.probes == {}
    assert cli.RunConfig.from_dict({"family": "f", "dataset": "d", "output_dir": "o"}).probes is None


# ---------------------------------------------------------------------------------------------------- the probe list

def test_probe_prompts_use_the_first_training_song_held_out_songs_and_custom_prompts(tmp_path):
    root = tmp_path / "ds"
    _song(root, "a", caption="held caption", lyrics="held words")
    _song(root, "b", caption="train caption", lyrics="train words")
    _song(root, "c", caption="third", lyrics="third words")
    settings = probes.ProbeSettings.from_dict({"neutral": "plain caption"})
    stage = types.SimpleNamespace(sample_caption=lambda item: item["caption"].upper())
    prompts = probes.probe_prompts(root, stage, settings, ["b.wav", "c.wav"], ["a.wav"], "mix",
                                   [{"name": "mine", "caption": "my caption", "lyrics": "my words"}])
    assert [p["name"] for p in prompts] == ["in_style", "instrumental", "neutral", "held_out_1", "custom_mine"]
    by = {p["name"]: p for p in prompts}
    assert by["in_style"]["caption"] == "TRAIN CAPTION" and by["in_style"]["lyrics"] == "train words"
    assert by["instrumental"]["caption"] == "TRAIN CAPTION" and by["instrumental"]["lyrics"] == "[Instrumental]"
    assert by["neutral"] == {"name": "neutral", "id": "neutral", "caption": "plain caption",
                             "lyrics": "[Instrumental]", "own": None}
    assert by["held_out_1"]["id"] == "held_out:a.wav"  # the baseline is keyed by the song, not the number
    assert by["held_out_1"]["own"] == "a.wav" and by["held_out_1"]["lyrics"] == "held words"
    assert by["held_out_1"]["caption"] == "HELD CAPTION"
    assert by["custom_mine"]["lyrics"] == "my words"
    inst = probes.probe_prompts(root, stage, settings, ["b.wav"], ["a.wav"], "instrumental")
    assert {p["lyrics"] for p in inst} == {"[Instrumental]"}  # instrumental audio: no lyrics anywhere


def test_default_sample_prompts_take_the_first_training_song_when_probes_are_on(tmp_path):
    _song(tmp_path / "data", "a", caption="held out one", lyrics="x")
    _song(tmp_path / "data", "b", caption="the training one", lyrics="y")
    base = {"family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "o"), "samples": {}}
    plain = cli.default_sample_prompts(cli.RunConfig.from_dict(base), None)
    assert plain[0]["caption"] == "held out one"  # 0.3.0: files[0]
    with_probes = cli.RunConfig.from_dict({**base, "probes": {"held_out": ["a.wav"]}})
    assert cli.default_sample_prompts(with_probes, None)[0]["caption"] == "the training one"


# ---------------------------------------------------------------------------------------------------- the maths

def _rec(step, probe, seed, **kw):
    base = {"step": step, "probe": probe, "seed": seed, "style_train": None, "style_held_out": None,
            "prompt_match": None, "from_start": None, "melody": None, "melody_track": None, "lyrics": None,
            "lyrics_track": None, "flagged": False, "wer": None, "aesthetics": None}
    return {**base, **kw}


def test_summary_maths_on_fake_scores():
    baseline = {"neutral": {"1": {"style_train": 0.50}, "2": {"style_train": 0.40}},
                "in_style": {"1": {"wer": 0.30}, "2": {"wer": 0.40}},
                "held_out_1": {"1": {"wer": 0.50}, "2": {"wer": 0.50}}}
    scores = [
        _rec(10, "neutral", 1, style_train=0.60), _rec(10, "neutral", 2, style_train=0.60),  # drift 0.10, 0.20
        _rec(10, "held_out_1", 1, style_held_out=0.30, wer=0.40), _rec(10, "held_out_1", 2, style_held_out=0.50, wer=0.40),
        _rec(10, "held_out_2", 1, style_held_out=0.50), _rec(10, "held_out_2", 2, style_held_out=0.70),
        _rec(10, "in_style", 1, wer=0.20, aesthetics={"PQ": 6.0}), _rec(10, "in_style", 2, wer=0.30, aesthetics={"PQ": 8.0}),
        _rec(10, "instrumental", 1, flagged=True, melody=0.95, melody_track="a.wav"),
        _rec(10, "custom_x", 2, flagged=True, lyrics=0.5, lyrics_track="b.wav", melody=0.1, melody_track="c.wav"),
    ]
    s = probes.summarize(10, scores, baseline)
    assert s["step"] == 10
    assert s["drift"] == pytest.approx(0.15) and s["drift_spread"] == pytest.approx(np.std([0.1, 0.2], ddof=1))
    # per seed: mean of held_out_1 and held_out_2 -> (0.3 + 0.5) / 2 = 0.4 and (0.5 + 0.7) / 2 = 0.6
    assert s["held_out"] == pytest.approx(0.5) and s["held_out_spread"] == pytest.approx(np.std([0.4, 0.6], ddof=1))
    # wer change per seed: seed 1 mean(0.2-0.3, 0.4-0.5) = -0.1; seed 2 mean(0.3-0.4, 0.4-0.5) = -0.1
    assert s["wer_change"] == pytest.approx(-0.1) and s["wer_change_spread"] == pytest.approx(0.0, abs=1e-9)
    assert s["pq"] == pytest.approx(7.0) and s["pq_spread"] == pytest.approx(np.std([6.0, 8.0], ddof=1))
    assert s["flagged"] == [{"probe": "instrumental", "seed": 1, "track": "a.wav"},
                            {"probe": "custom_x", "seed": 2, "track": "b.wav"}]  # the lyrics track when lyrics flagged


def test_summary_with_nothing_to_compare_is_null_and_step_zero_is_zero_drift():
    s = probes.summarize(0, [_rec(0, "in_style", 1)], {})
    assert s["drift"] is None and s["held_out"] is None and s["wer_change"] is None and s["pq"] is None
    assert s["flagged"] == []
    base = {"neutral": {"1": {"style_train": 0.4}}}
    s0 = probes.summarize(0, [_rec(0, "neutral", 1, style_train=0.4)], base)
    assert s0["drift"] == 0.0 and s0["drift_spread"] == 0.0  # one seed: spread 0


def test_plain_makes_numpy_json_safe():
    out = probes._plain({"a": np.float32(1.5), "b": [np.int64(2), np.array([1.0, 2.0])], "c": float("nan")})
    assert out == {"a": 1.5, "b": [2, [1.0, 2.0]], "c": None}
    json.dumps(out)


# ---------------------------------------------------------------------------------------------------- the state file

def test_state_round_trip_and_resume_lookup(tmp_path):
    out = tmp_path / "run"
    state = {"version": 1, "held_out": ["a.wav"], "seeds": [1, 2], "neutral": "n",
             "baseline": {"neutral": {"1": {"vector": np.array([0.5, 0.5], dtype=np.float32), "wer": None,
                                           "style_train": np.float32(0.25)}}}}
    path = probes.state_path(out)
    assert path == out / "checkpoints" / "probes_state.json"
    probes.write_state(path, state)
    back = probes.read_state(path)
    assert back["held_out"] == ["a.wav"] and back["seeds"] == [1, 2]
    assert back["baseline"]["neutral"]["1"]["vector"] == [0.5, 0.5] and back["baseline"]["neutral"]["1"]["style_train"] == 0.25
    ckpt = out / "checkpoints" / "checkpoint-000010"
    assert probes.resume_state_path(ckpt) is None  # the output folder's own file does not count for a checkpoint
    probes.write_state(probes.checkpoint_state_path(ckpt), state)
    assert probes.resume_state_path(ckpt) == ckpt / "probes_state.json"
    path.write_text("{broken", encoding="utf-8")
    assert probes.read_state(path) is None
    path.write_text(json.dumps({"held_out": "no"}), encoding="utf-8")
    assert probes.read_state(path) is None


# ---------------------------------------------------------------------------------------------------- fakes for the scorer

class World:
    """Fake audio: a file's name gives its 4-number "embedding"; renders drift toward the training songs with the step."""

    TRAIN = np.array([1.0, 0.2, 0.0, 0.0])
    SONGS = {"s0": [0.0, 1.0, 0.0, 0.0], "s1": [1.0, 0.0, 0.0, 0.0], "s2": [0.9, 0.1, 0.0, 0.0],
             "s3": [0.0, 0.0, 1.0, 0.0]}

    def __init__(self):
        self.step = 0
        self.loaded: list[str] = []

    def load_audio(self, path: Path):
        path = Path(path)
        self.loaded.append(path.name)
        if path.parent.name.startswith("step-"):
            self.step = int(path.parent.name.split("-")[1])
            stem = path.stem.rsplit("_s", 1)[0]
            base = np.array([0.1, 0.1, 1.0, 0.0]) if stem == "neutral" else np.array([0.3, 0.3, 0.5, 0.2])
            wave = unit(base + 0.05 * self.step * self.TRAIN)
        else:
            wave = unit(self.SONGS[path.stem.split(".")[0]])
        return wave.astype(np.float32), 48000


class FakeClapModel:
    def __init__(self, device, log):
        self.device, self.log = device, log

    def windows(self, wave, sr):
        return np.asarray(wave, dtype=np.float32)[None, :]

    def texts(self, captions):
        return np.stack([unit([1.0, 1.0, 1.0, 1.0])] * len(captions))

    def to(self, device):
        self.log.append(("clap", device))

    def close(self):
        self.log.append(("clap", "closed"))


class FakeLyricModel:
    def __init__(self, device, log, world):
        self.log, self.world = log, world

    def score(self, wave, sr, expected):
        wer = None if expected.strip() in ("", "[Instrumental]") else 0.40 - 0.01 * self.world.step
        return {"wer": wer, "transcript": "la la la"}

    def to(self, device):
        self.log.append(("lyrics", device))

    def close(self):
        pass


class FakeAesModel:
    def __init__(self, device, log, world):
        self.log, self.world = log, world

    def score(self, wave, sr):
        return {"CE": 5.0, "CU": 5.0, "PC": 4.0, "PQ": 6.0 + 0.1 * self.world.step}

    def to(self, device):
        self.log.append(("aesthetics", device))

    def close(self):
        pass


CLAP_FUNCS = types.SimpleNamespace(
    song_vector=lambda windows, ref=None: unit(np.mean(windows, axis=0)),
    style_similarity=lambda windows, vectors, ref=None: float(
        unit(np.mean(windows, axis=0)) @ unit(np.mean(np.stack(vectors), axis=0))),
    prompt_match=lambda windows, vec: float(unit(np.mean(windows, axis=0)) @ unit(vec)))


class FakeMemorization:
    LYRIC_THRESHOLD = 0.3

    def __init__(self, flag_everything=False):
        self.flag_everything = flag_everything
        self.calls: list[tuple] = []

    def chroma(self, wave, sr):
        return np.asarray(wave)

    def check(self, render_chroma, tracks, transcript, lyrics, prompt_lyrics=""):
        self.calls.append((sorted(tracks), transcript, sorted(lyrics), prompt_lyrics))
        flagged = self.flag_everything
        return {"melody": 0.95 if flagged else 0.1, "melody_track": sorted(tracks)[0], "lyrics": None if transcript is None else 0.0,
                "lyrics_track": None, "flagged": flagged}


class Fakes:
    def __init__(self, memorization=None):
        self.world = World()
        self.log: list[tuple] = []
        self.memorization = memorization or FakeMemorization()
        self.factories = {"clap": lambda device: FakeClapModel(device, self.log),
                          "lyrics": lambda device: FakeLyricModel(device, self.log, self.world),
                          "aesthetics": lambda device: FakeAesModel(device, self.log, self.world)}

    def scorer(self, tmp_path, scores=None, held_out=("s2.wav",), instrumental=False, **kw):
        root = tmp_path / "data"
        for name in ("s0", "s1", "s2", "s3"):
            _song(root, name, caption=name, lyrics=f"words of {name}")
        settings = probes.ProbeSettings.from_dict({"seeds": [1, 2], "scores": scores or list(probes.SCORES)})
        train_rels = [r for r in ("s0.wav", "s1.wav", "s3.wav") if r not in held_out]
        return probes.Scorer(root, settings, train_rels=train_rels, held_out=list(held_out),
                             audio_source="instrumental" if instrumental else "mix", device="cuda:0",
                             factories=self.factories, memorization=self.memorization, clap_module=CLAP_FUNCS,
                             load_audio=self.world.load_audio, **kw)


def _render(step, probe, seed, own=None, lyrics="words", folder=Path("run/samples")):
    d = folder / f"step-{step:06d}"
    return {"probe": probe, "seed": seed, "path": str(d / f"{probe}_s{seed}.wav"), "caption": f"{probe} caption",
            "lyrics": lyrics, "own": own}


def test_scorer_scores_a_set_and_keeps_the_step_zero_baseline(tmp_path):
    fakes = Fakes()
    scorer = fakes.scorer(tmp_path)
    zero = scorer.score_set(0, [_render(0, "neutral", 1, lyrics="[Instrumental]"), _render(0, "in_style", 1),
                                _render(0, "held_out_1", 1, own="s2.wav")])
    by = {r["probe"]: r for r in zero}
    n = by["neutral"]
    assert n["step"] == 0 and n["from_start"] is None and n["wer"] is None and n["aesthetics"]["PQ"] == pytest.approx(6.0)
    train_mean = unit(np.mean([unit(World.SONGS[s]) for s in ("s0", "s1", "s3")], axis=0))
    assert n["style_train"] == pytest.approx(float(unit(World().load_audio(Path("x/step-000000/neutral_s1.wav"))[0]) @ train_mean),
                                             abs=1e-5)
    assert n["prompt_match"] is not None
    assert by["in_style"]["wer"] == pytest.approx(0.40)
    ho = by["held_out_1"]
    own = unit(World.SONGS["s2"])  # the held-out render is compared with its own song
    assert ho["style_held_out"] == pytest.approx(float(unit(World().load_audio(Path("x/step-000000/held_out_1_s1.wav"))[0]) @ own),
                                                 abs=1e-5)
    assert n["style_held_out"] == pytest.approx(float(unit(World().load_audio(Path("x/step-000000/neutral_s1.wav"))[0]) @ own),
                                                abs=1e-5)  # no own song: all held-out songs (here one)
    assert "1" in scorer.baseline["neutral"] and len(scorer.baseline["neutral"]["1"]["vector"]) == D
    assert scorer.baseline["in_style"]["1"]["wer"] == pytest.approx(0.40)
    later = scorer.score_set(20, [_render(20, "neutral", 1, lyrics="[Instrumental]"), _render(20, "in_style", 1)])
    assert later[0]["from_start"] is not None and 0.0 < later[0]["from_start"] < 1.0
    assert later[1]["wer"] == pytest.approx(0.20)
    summary = probes.summarize(20, later, scorer.baseline)
    assert summary["drift"] > 0  # the neutral render moved toward the training songs
    assert summary["wer_change"] == pytest.approx(-0.20)


def test_scorer_moves_models_to_the_gpu_for_a_set_and_back_to_the_cpu_after(tmp_path):
    fakes = Fakes()
    scorer = fakes.scorer(tmp_path)
    scorer.score_set(0, [_render(0, "in_style", 1)])
    moves = [m for m in fakes.log if m[1] in ("cpu", "cuda:0")]
    assert moves and all(m[1] == "cpu" for m in moves[-3:])  # the last thing done to every model is the offload
    assert {m[0] for m in moves[-3:]} == {"clap", "lyrics", "aesthetics"}
    fakes.log.clear()
    scorer.score_set(10, [_render(10, "in_style", 1)])
    assert ("clap", "cuda:0") in fakes.log and fakes.log[-1][1] == "cpu"
    scorer.close()
    assert ("clap", "closed") in fakes.log and not scorer.models


def test_scorer_loads_only_the_models_its_scores_need(tmp_path):
    fakes = Fakes()
    built = []
    for name, make in list(fakes.factories.items()):
        fakes.factories[name] = (lambda device, name=name, make=make: (built.append(name), make(device))[1])
    scorer = fakes.scorer(tmp_path, scores=["aesthetics"])
    out = scorer.score_set(0, [_render(0, "in_style", 1)])
    assert built == ["aesthetics"] and out[0]["style_train"] is None and out[0]["wer"] is None
    assert out[0]["aesthetics"]["PQ"] == pytest.approx(6.0) and fakes.memorization.calls == []


def test_a_failing_scorer_logs_and_leaves_nulls_and_the_others_still_run(tmp_path, caplog):
    fakes = Fakes()

    def bad_aesthetics(device):
        raise RuntimeError("weights missing")

    fakes.factories["aesthetics"] = bad_aesthetics

    class BrokenLyrics(FakeLyricModel):
        def score(self, wave, sr, expected):
            raise ValueError("whisper blew up")

    fakes.factories["lyrics"] = lambda device: BrokenLyrics(device, fakes.log, fakes.world)
    scorer = fakes.scorer(tmp_path)
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        out = scorer.score_set(0, [_render(0, "in_style", 1), _render(0, "in_style", 2)])
    assert all(r["aesthetics"] is None and r["wer"] is None for r in out)
    assert all(r["style_train"] is not None and r["melody"] is not None for r in out)  # clap and memorization worked
    text = caplog.text
    assert "weights missing" in text and "whisper blew up" in text


def test_clap_failing_to_load_leaves_the_clap_fields_null(tmp_path):
    fakes = Fakes()

    def no_clap(device):
        raise OSError("no model")

    fakes.factories["clap"] = no_clap
    out = fakes.scorer(tmp_path).score_set(0, [_render(0, "in_style", 1)])[0]
    assert out["style_train"] is None and out["prompt_match"] is None and out["from_start"] is None
    assert out["wer"] is not None and out["aesthetics"] is not None


def test_a_broken_audio_file_leaves_that_render_empty(tmp_path):
    fakes = Fakes()
    scorer = fakes.scorer(tmp_path)

    def unreadable(path):
        if "in_style" in str(path):
            raise RuntimeError("cannot read")
        return fakes.world.load_audio(path)

    scorer._load_audio = unreadable
    out = scorer.score_set(0, [_render(0, "in_style", 1), _render(0, "neutral", 1)])
    assert out[0]["style_train"] is None and out[1]["style_train"] is not None


def test_memorization_gets_training_tracks_only_and_a_step_zero_flag_warns_and_stays(tmp_path, caplog):
    fakes = Fakes(FakeMemorization(flag_everything=True))
    scorer = fakes.scorer(tmp_path)
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        out = scorer.score_set(0, [_render(0, "in_style", 1, lyrics="la la")])
    tracks, transcript, lyric_songs, prompt_lyrics = fakes.memorization.calls[0]
    assert tracks == ["s0.wav", "s1.wav", "s3.wav"] and lyric_songs == tracks  # no held-out song (s2) anywhere
    assert transcript == "la la la" and prompt_lyrics == "la la"
    assert out[0]["flagged"] is True and out[0]["melody_track"] == "s0.wav"
    assert "false positive" in caplog.text


def test_instrumental_audio_uses_stems_for_references_and_leaves_wer_null(tmp_path):
    fakes = Fakes()
    seen = []
    base = fakes.world.load_audio

    def loader(path):
        seen.append(Path(path))
        p = Path(path)
        if ".rulz_stems" in p.parts:  # the stem of a song: its embedding is the song's
            return base(p.parent / p.name.split(".")[0])  # "s0.wav.instrumental.flac" -> s0
        return base(p)

    scorer = fakes.scorer(tmp_path, instrumental=True)
    scorer._load_audio = loader
    out = scorer.score_set(0, [_render(0, "in_style", 1, lyrics="[Instrumental]")])[0]
    assert out["wer"] is None and fakes.memorization.calls[0][1] is None  # no transcript for the memorization check
    assert fakes.memorization.calls[0][2] == []  # no lyrics to compare with
    refs = [p for p in seen if ".rulz_stems" in p.parts]
    assert {p.name for p in refs} == {"s0.wav.instrumental.flac", "s1.wav.instrumental.flac",
                                      "s2.wav.instrumental.flac", "s3.wav.instrumental.flac"}
    assert out["style_train"] is not None


# ---------------------------------------------------------------------------------------------------- a whole run

class ProbeStage(RenderingStage):
    """The fake rendering stage, writing a placeholder file per prompt and recording each render call."""

    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []
        self.off_calls = 0
        self.lora_off = False

    def render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        self.calls.append({"step": step, "seed": seed, "names": [p["name"] for p in prompts],
                           "captions": [p["caption"] for p in prompts], "lora_off": self.lora_off})
        return super().render(nets, prompts, seconds, seed, steps, guidance, out_dir, step)

    def adapters_off(self):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            self.lora_off = True
            try:
                yield
            finally:
                self.lora_off = False

        self.off_calls += 1
        return ctx()


@pytest.fixture
def fake_models(monkeypatch):
    fakes = Fakes()
    monkeypatch.setattr(probes, "default_factories", lambda hf=None: fakes.factories)
    monkeypatch.setattr(probes.Scorer, "_clap_module", lambda self: CLAP_FUNCS)
    monkeypatch.setattr(probes.Scorer, "_mem", lambda self: fakes.memorization)
    import rulzmusic.prepare as prepare

    monkeypatch.setattr(prepare, "load_audio", fakes.world.load_audio)
    return fakes


def _probe_run(tmp_path, stage, steps=4, probes_cfg=None, samples=None, name="job", extra=None):
    job = tmp_path / name
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(job), "name": "test",
        "train": {"steps": steps, "lr": 3e-3, "seed": 1, "timestep_mode": "uniform", "save_every": 2},
        "samples": {"every": 2, "seconds": 1.0, **(samples or {})},
        "probes": {"seeds": [42, 7], "held_out": ["s2.wav"], **(probes_cfg or {})}, **(extra or {})})
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    written = cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    return written, job, json.loads((job / "status.json").read_text(encoding="utf-8"))


@pytest.fixture
def songs(tmp_path):
    for n in ("s0", "s1", "s2", "s3"):
        _song(tmp_path / "data", n, caption=f"caption {n}", lyrics=f"words of {n}")
    return tmp_path


@pytest.fixture
def state_log(monkeypatch):
    from rulzmusic.status import StatusWriter

    log: list[str] = []
    real = StatusWriter.set_state

    def spy(self, state, **fields):
        if not log or log[-1] != state:
            log.append(state)
        return real(self, state, **fields)

    monkeypatch.setattr(StatusWriter, "set_state", spy)
    return log


def test_a_probe_run_leaves_out_the_held_out_song_renders_each_seed_and_scores(songs, fake_models, state_log):
    stage = ProbeStage()
    written, job, status = _probe_run(songs, stage)
    # the held-out song s2 is no training item: it is encoded last, only for its loss
    assert stage.built == ["s0.wav", "s1.wav", "s3.wav", "s2.wav"] and status["encode"]["total"] == 3
    steps = sorted({c["step"] for c in stage.calls})
    assert steps == [0, 2, 4]  # step 0 baseline, every 2, and no extra end set (step 4 is already a multiple)
    first = [c for c in stage.calls if c["step"] == 0]
    assert [c["seed"] for c in first] == [42, 7]  # one render call per seed
    assert first[0]["names"] == ["in_style_s42", "instrumental_s42", "neutral_s42", "held_out_1_s42"]
    assert first[0]["captions"][0] == "caption s0"  # the first training song, not the held-out one
    assert state_log.count("scoring") == 3 and state_log[-1] == "done"
    i = state_log.index("scoring")
    assert state_log[i - 1] == "sampling" and state_log[i + 1] in ("training", "sampling")
    # status.json
    assert status["held_out"] == ["s2.wav"]
    assert len(status["scores"]) == 3 * 2 * 4 and len(status["samples"]) == 3 * 2 * 4  # the renders are samples too
    assert len(status["probe_summary"]) == 3
    row = next(r for r in status["scores"] if r["step"] == 4 and r["probe"] == "neutral" and r["seed"] == 42)
    assert row["path"] == "samples/step-000004/neutral_s42.wav" and row["from_start"] is not None
    assert set(row) == {"step", "probe", "seed", "path", "style_train", "style_held_out", "prompt_match", "from_start",
                        "melody", "melody_track", "lyrics", "lyrics_track", "flagged", "wer", "aesthetics", "transcript",
                        "probe_id", "rendered_on"}  # 0.10.0: where the row's song was rendered
    assert row["rendered_on"] == "instance"
    s0, s4 = status["probe_summary"][0], status["probe_summary"][-1]
    assert s0["step"] == 0 and s0["drift"] == 0.0 and s4["step"] == 4 and s4["drift"] > 0
    assert s4["wer_change"] == pytest.approx(-0.04) and s4["pq"] == pytest.approx(6.4)
    assert written["probe_summary"] == status["probe_summary"] and written["held_out"] == ["s2.wav"]
    # the state file for resume
    state = json.loads((job / "checkpoints" / "probes_state.json").read_text(encoding="utf-8"))
    assert state["held_out"] == ["s2.wav"] and state["seeds"] == [42, 7]
    assert state["baseline"]["neutral"]["42"]["vector"] and "7" in state["baseline"]["in_style"]
    assert status["state"] == "done"


def test_probes_force_a_step_zero_even_without_at_start(songs, fake_models):
    stage = ProbeStage()
    _, _, status = _probe_run(songs, stage, samples={"at_start": False})
    assert 0 in {c["step"] for c in stage.calls} and status["probe_summary"][0]["drift"] == 0.0


def test_scoring_failure_never_fails_the_run_and_leaves_nulls(songs, fake_models, monkeypatch):
    def boom(self, step, renders):
        raise RuntimeError("scorer exploded")

    monkeypatch.setattr(probes.Scorer, "score_set", boom)
    stage = ProbeStage()
    written, _, status = _probe_run(songs, stage)
    assert status["state"] == "done" and written["stopped"] is False
    assert len(status["samples"]) == 3 * 2 * 4 and status.get("scores") in (None, [])


def test_a_failing_model_inside_a_run_gives_null_fields_and_the_run_finishes(songs, fake_models):
    def bad(device):
        raise RuntimeError("no weights")

    fake_models.factories["aesthetics"] = bad
    fake_models.factories["lyrics"] = bad
    _, _, status = _probe_run(songs, ProbeStage())
    assert status["state"] == "done"
    assert all(r["aesthetics"] is None and r["wer"] is None for r in status["scores"])
    assert all(r["style_train"] is not None for r in status["scores"])
    assert status["probe_summary"][-1]["pq"] is None and status["probe_summary"][-1]["drift"] > 0


def test_custom_prompts_are_rendered_and_scored_as_custom(songs, fake_models):
    stage = ProbeStage()
    _, _, status = _probe_run(songs, stage, samples={"prompts": [{"name": "mine", "caption": "my caption", "lyrics": "la"}]})
    assert "custom_mine_s42" in stage.calls[0]["names"]
    assert any(r["probe"] == "custom_mine" for r in status["scores"])


def test_a_run_with_no_training_song_left_is_refused(songs, fake_models):
    stage = ProbeStage()
    all_songs = ["s0.wav", "s1.wav", "s2.wav", "s3.wav"]
    with pytest.raises(ValueError, match="no training song is left"):
        _probe_run(songs, stage, probes_cfg={"held_out": all_songs})
    assert stage.built == []
    assert json.loads((songs / "job" / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


def test_without_a_probes_section_the_run_is_the_plain_030_one(songs):
    stage = RenderingStage()
    written, job, status = run_job_plain(songs, stage)
    assert sorted(stage.built) == ["s0.wav", "s1.wav", "s2.wav", "s3.wav"]  # nothing held out
    assert "scores" not in status and "held_out" not in status and "probe_summary" not in status
    assert "probe_summary" not in written and not (job / "checkpoints" / "probes_state.json").exists()
    assert [r[0] for r in stage.renders] == [0, 2, 4]
    assert [p["name"] for p in stage.renders[0][3]] == ["in_style", "instrumental"]
    assert stage.renders[0][3][0]["caption"] == "caption s0" and stage.renders[0][5] == 42  # samples.seed


def run_job_plain(tmp_path, stage):
    job = tmp_path / "job"
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(job), "name": "test",
        "train": {"steps": 4, "lr": 3e-3, "seed": 1, "timestep_mode": "uniform", "save_every": 2},
        "samples": {"every": 2, "seconds": 1.0}})
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    written = cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    return written, job, json.loads((job / "status.json").read_text(encoding="utf-8"))


# ---- resume

def _first_run(songs, fake_models):
    """A finished run whose checkpoint-000002 and probes_state.json a second run can continue from."""
    stage = ProbeStage()
    _probe_run(songs, stage, steps=2, samples={"every": 0})
    return songs / "job" / "checkpoints" / "checkpoint-000002"


def test_a_resumed_run_reuses_the_baseline_and_renders_no_new_step_zero(songs, fake_models):
    checkpoint = _first_run(songs, fake_models)
    stage = ProbeStage()
    _, _, status = _probe_run(songs, stage, steps=4, samples={"every": 0}, name="again", extra={
        "resume_from": str(checkpoint)})
    assert 0 not in {c["step"] for c in stage.calls} and {c["step"] for c in stage.calls} == {4}
    assert stage.built == [] and stage.off_calls == 0  # the cache of the first run is reused
    assert status["encode"] == {"done": 3, "total": 3}  # the held-out song is not among the items
    last = status["probe_summary"][-1]
    assert last["step"] == 4 and last["drift"] is not None and last["drift"] > 0  # measured against the old step 0
    assert all(r["from_start"] is not None for r in status["scores"] if r["probe"] == "neutral")
    assert (songs / "again" / "checkpoints" / "probes_state.json").is_file()


def test_a_resumed_run_keeps_the_held_out_songs_seeds_and_neutral_of_the_run_it_continues(songs, fake_models):
    checkpoint = _first_run(songs, fake_models)
    stage = ProbeStage()
    # no held_out given: the earlier run's list (s2) is used, not a fresh pick; other seeds are not used
    job = songs / "again"
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(songs / "data"), "output_dir": str(job), "name": "test",
        "train": {"steps": 4, "lr": 3e-3, "seed": 1, "timestep_mode": "uniform", "save_every": 2},
        "samples": {"every": 0, "seconds": 1.0}, "resume_from": str(checkpoint),
        "probes": {"seeds": [1, 2, 3], "neutral": "something else", "held_out": None}})
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    cli.run(cfg, family_factory=lambda c: (family, stage), job_dir=job)
    assert json.loads((job / "status.json").read_text(encoding="utf-8"))["encode"]["total"] == 3
    assert [c["seed"] for c in stage.calls] == [42, 7]
    assert "acoustic folk song" in stage.calls[0]["captions"][2]  # the neutral caption of the first run


def test_a_resume_that_would_train_on_a_held_out_song_is_refused(songs, fake_models):
    checkpoint = _first_run(songs, fake_models)
    stage = ProbeStage()
    with pytest.raises(ValueError, match="s2.wav"):
        _probe_run(songs, stage, steps=4, samples={"every": 0}, name="again",
                   probes_cfg={"held_out": ["s1.wav"]}, extra={"resume_from": str(checkpoint)})
    assert stage.built == [] and stage.calls == []


def test_a_resume_without_a_state_file_renders_a_baseline_with_the_lora_off_when_the_stage_can(songs, fake_models):
    checkpoint = _first_run(songs, fake_models)
    (checkpoint / "probes_state.json").unlink()
    stage = ProbeStage()
    _, _, status = _probe_run(songs, stage, steps=4, samples={"every": 0}, name="again",
                              extra={"resume_from": str(checkpoint)})
    zero = [c for c in stage.calls if c["step"] == 0]
    assert zero and all(c["lora_off"] for c in zero) and stage.off_calls == 1
    assert not any(c["lora_off"] for c in stage.calls if c["step"] != 0)
    assert status["probe_summary"][-1]["drift"] is not None


def test_a_resume_without_a_state_file_and_no_lora_switch_leaves_drift_null(songs, fake_models, caplog):
    checkpoint = _first_run(songs, fake_models)
    (checkpoint / "probes_state.json").unlink()

    class NoSwitch(ProbeStage):
        adapters_off = None

    stage = NoSwitch()
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        _, _, status = _probe_run(songs, stage, steps=4, samples={"every": 0}, name="again",
                                  extra={"resume_from": str(checkpoint)})
    assert {c["step"] for c in stage.calls} == {4}
    last = status["probe_summary"][-1]
    assert last["drift"] is None and last["wer_change"] is None
    assert all(r["from_start"] is None for r in status["scores"])
    assert "no step-0 baseline" in caplog.text


# ---- review fixes

def test_each_checkpoint_carries_its_own_state_and_resume_reads_only_that_one(songs, fake_models):
    checkpoint = _first_run(songs, fake_models)
    inside = json.loads((checkpoint / "probes_state.json").read_text(encoding="utf-8"))
    assert inside["held_out"] == ["s2.wav"] and inside["baseline"]["neutral"]["42"]["vector"]
    assert [p["name"] for p in inside["prompts"]][:3] == ["in_style", "instrumental", "neutral"]
    # another run replaced the output folder's own file: it must not matter to this checkpoint
    probes.write_state(probes.state_path(songs / "job"), {"held_out": ["s0.wav"], "seeds": [5], "neutral": "x",
                                                         "baseline": {}})
    stage = ProbeStage()
    _, _, status = _probe_run(songs, stage, steps=4, samples={"every": 0}, name="again",
                              extra={"resume_from": str(checkpoint)})
    assert [c["seed"] for c in stage.calls] == [42, 7] and status["held_out"] == ["s2.wav"]
    assert status["probe_summary"][-1]["drift"] is not None
    # the checkpoint written by the resumed run has the state too, baseline carried on
    again = json.loads((songs / "again" / "checkpoints" / "checkpoint-000004" / "probes_state.json").read_text(
        encoding="utf-8"))
    assert again["baseline"] == inside["baseline"]


def test_baseline_is_keyed_by_the_song_so_a_vanished_held_out_song_never_renumbers_onto_another(songs, fake_models):
    stage = ProbeStage()
    _probe_run(songs, stage, steps=2, samples={"every": 0}, probes_cfg={"held_out": ["s1.wav", "s2.wav"]})
    checkpoint = songs / "job" / "checkpoints" / "checkpoint-000002"
    state = json.loads((checkpoint / "probes_state.json").read_text(encoding="utf-8"))
    assert set(state["baseline"]) >= {"held_out:s1.wav", "held_out:s2.wav", "neutral"}
    for suffix in (".wav", ".caption.txt", ".lyrics.txt"):
        (songs / "data" / f"s1{suffix}").unlink()  # held_out_1 (s1) disappears
    stage2 = ProbeStage()
    _, _, status = _probe_run(songs, stage2, steps=4, samples={"every": 0}, name="again",
                              probes_cfg={"held_out": None}, extra={"resume_from": str(checkpoint)})
    assert "held_out_2_s42" in stage2.calls[0]["names"] and "held_out_1_s42" not in stage2.calls[0]["names"]
    row = next(r for r in status["scores"] if r["probe"] == "held_out_2" and r["seed"] == 42)
    assert row["probe_id"] == "held_out:s2.wav" and row["from_start"] is not None  # its own baseline
    assert row["style_held_out"] is not None
    assert status["probe_summary"][-1]["wer_change"] is not None


def test_a_resumed_run_reuses_the_probe_captions_of_the_baseline(songs, fake_models):
    checkpoint = _first_run(songs, fake_models)
    (songs / "data" / "s0.caption.txt").write_text("a different caption now", encoding="utf-8")
    stage = ProbeStage()
    _probe_run(songs, stage, steps=4, samples={"every": 0}, name="again", extra={"resume_from": str(checkpoint)})
    assert stage.calls[0]["captions"][0] == "caption s0"  # not rebuilt from the edited sidecar


def test_prompts_from_state_drops_probes_of_gone_songs_and_refuses_junk():
    state = {"prompts": [{"name": "in_style", "id": "in_style", "caption": "c", "lyrics": "l", "own": None},
                         {"name": "held_out_1", "id": "held_out:a.wav", "caption": "c", "lyrics": "l", "own": "a.wav"},
                         {"name": "held_out_2", "id": "held_out:b.wav", "caption": "c", "lyrics": "l", "own": "b.wav"}]}
    got = probes.prompts_from_state(state, ["b.wav"])
    assert [p["name"] for p in got] == ["in_style", "held_out_2"] and got[1]["id"] == "held_out:b.wav"
    assert probes.prompts_from_state({}, []) is None and probes.prompts_from_state({"prompts": [{"name": 1}]}, []) is None


def test_instrumental_run_checks_stems_only_for_songs_it_encodes(tmp_path, monkeypatch, caplog):
    from rulzmusic.prep import stems

    data = tmp_path / "data"
    for n in ("s0", "s1", "s2"):
        audio = _song(data, n, caption=n)
        if n != "s2":  # the held-out song has no stem
            sp = stems.stem_path(data, audio, "instrumental")
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_bytes(b"stem")
    monkeypatch.setattr(stems, "stems_current", lambda dataset, audio: Path(audio).stem != "s2")
    cfg = cli.RunConfig.from_dict({"family": "fake", "dataset": str(data), "output_dir": str(tmp_path / "o"),
                                   "model": {"audio_source": "instrumental"}, "samples": {},
                                   "probes": {"held_out": ["s2.wav"]}})
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    from test_cli import CliFakeStage

    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        items = cli.encode_dataset(cfg, family, CliFakeStage())
    assert len(items) == 2 and "s2.wav" in caplog.text and "no reference" in caplog.text
    plain = cli.RunConfig.from_dict({"family": "fake", "dataset": str(data), "output_dir": str(tmp_path / "o"),
                                     "model": {"audio_source": "instrumental"}})
    with pytest.raises(ValueError, match="no current instrumental stem"):
        cli.encode_dataset(plain, family, CliFakeStage())  # without probes every song needs its stem, as in 0.3.0


def test_one_unreadable_reference_song_is_skipped_not_the_whole_score(tmp_path, caplog):
    fakes = Fakes()
    scorer = fakes.scorer(tmp_path)
    base = fakes.world.load_audio

    def loader(path):
        if Path(path).name == "s1.wav":
            raise RuntimeError("corrupt song")
        return base(path)

    scorer._load_audio = loader
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        out = scorer.score_set(0, [_render(0, "in_style", 1)])[0]
    assert len(scorer.train_vectors) == 2 and set(scorer.held_vectors) == {"s2.wav"}  # s0 and s3 remain
    assert sorted(scorer.tracks) == ["s0.wav", "s3.wav"] and "clap" not in scorer.broken
    assert out["style_train"] is not None and out["melody"] is not None and "s1.wav skipped" in caplog.text
    # nothing readable at all: the score is switched off (null), the others go on
    fakes2 = Fakes()
    scorer2 = fakes2.scorer(tmp_path / "two")

    def unreadable(path):
        if Path(path).parent.name.startswith("step-"):
            return fakes2.world.load_audio(path)
        raise RuntimeError("nothing readable")

    scorer2._load_audio = unreadable
    out2 = scorer2.score_set(0, [_render(0, "in_style", 1)])[0]
    assert out2["style_train"] is None and out2["melody"] is None and out2["aesthetics"] is not None
    assert {"clap", "memorization"} <= scorer2.broken
