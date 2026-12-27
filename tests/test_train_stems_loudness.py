"""Training on instrumental stems and loudness matching at encode time (M3 part 2, section 3)."""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)
from rulzmusic import train as cli
from rulzmusic.families.acestep15.stage import SAMPLE_RATE, AceStepAcousticStage, AceStepSettings
from rulzmusic.webui import runconfig as rc
from test_acestep15_stage import FakeTextEncoder, FakeTokenizer, tiny_model
from test_cli import CliFakeStage, _song


@pytest.fixture
def fake_loudness(monkeypatch):
    """Install a fake `rulzmusic.prep.loudness` module in `sys.modules` so tests do not depend on section 2."""
    calls: list[tuple[tuple[int, ...], str, int, float]] = []

    def match_loudness(wave: np.ndarray, sr: int, target_lufs: float, peak_ceiling_db: float = -1.0):
        lo, hi = mod.LUFS_RANGE
        if not (lo <= target_lufs <= hi):
            raise ValueError(f"target_lufs {target_lufs} outside {mod.LUFS_RANGE}")
        calls.append((wave.shape, str(wave.dtype), sr, target_lufs))
        return (wave * 0.5).astype(wave.dtype), {"measured": -10.0, "gain_db": -6.0, "limited": False}

    mod = types.ModuleType("rulzmusic.prep.loudness")
    mod.LUFS_RANGE = (-40.0, -5.0)
    mod.match_loudness = match_loudness
    mod.calls = calls
    monkeypatch.setitem(sys.modules, "rulzmusic.prep.loudness", mod)
    return mod


@pytest.fixture
def fake_stems(monkeypatch):
    """Install a fake `rulzmusic.prep.stems` module in `sys.modules` so tests do not depend on section 1."""
    current: set[str] = set()

    def stem_path(dataset, audio, stem: str) -> Path:
        root = Path(dataset)
        rel = Path(audio).relative_to(root)
        return root / ".rulz_stems" / f"{rel.as_posix()}.{stem}.flac"

    def stems_current(dataset, audio) -> bool:
        root = Path(dataset)
        rel = Path(audio).relative_to(root).as_posix()
        return rel in current and stem_path(root, audio, "instrumental").is_file()

    def make_stem(dataset: Path, audio: Path, payload: bytes = b"fLaC instrumental") -> Path:
        path = stem_path(dataset, audio, "instrumental")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        current.add(audio.relative_to(dataset).as_posix())
        return path

    mod = types.ModuleType("rulzmusic.prep.stems")
    mod.STEMS_DIR = ".rulz_stems"
    mod.stem_path = stem_path
    mod.stems_current = stems_current
    mod.quiet_mono_stems = lambda dataset, audio: False
    mod.current = current
    mod.make_stem = make_stem
    monkeypatch.setitem(sys.modules, "rulzmusic.prep.stems", mod)
    return mod


class RecordingCodec:
    def __init__(self) -> None:
        self.waves: list[torch.Tensor] = []

    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        self.waves.append(wave.detach().clone())
        return torch.zeros(1, max(1, wave.shape[-1] // 1920), 64)


class ItemRecordingStage(CliFakeStage):
    def __init__(self, settings: AceStepSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or AceStepSettings()
        self.items_seen: list[dict] = []

    def cache_settings(self) -> dict:
        s = self.settings
        return {"loudness_lufs": s.loudness_lufs, "audio_source": s.audio_source}

    def build_cache(self, item: dict) -> dict:
        self.items_seen.append(dict(item))
        return super().build_cache(item)


# ---- 1. AceStepSettings and cache_settings ----------------------------------------------------------------------

def test_acestep_settings_validate_audio_source_and_loudness_lufs(fake_loudness):
    default = AceStepSettings()
    assert default.loudness_lufs is None and default.audio_source == "mix"
    assert AceStepSettings(audio_source="instrumental", loudness_lufs=-14).loudness_lufs == -14.0
    assert AceStepSettings(loudness_lufs=-40.0).loudness_lufs == -40.0
    assert AceStepSettings(loudness_lufs=-5.0).loudness_lufs == -5.0

    for bad_source in ("vocals", "stems", ""):
        with pytest.raises(ValueError, match="audio_source"):
            AceStepSettings(audio_source=bad_source)

    for bad_lufs in (-40.1, -4.9, 0.0, 5.0, float("nan"), float("inf"), True, "loud"):
        with pytest.raises(ValueError, match="loudness_lufs"):
            AceStepSettings(loudness_lufs=bad_lufs)  # type: ignore[arg-type]

    fake_loudness.LUFS_RANGE = (-24.0, -9.0)
    with pytest.raises(ValueError, match="loudness_lufs"):
        AceStepSettings(loudness_lufs=-30.0)


def test_cache_settings_include_loudness_and_audio_source():
    stage = AceStepAcousticStage(AceStepSettings(loudness_lufs=-14.0, audio_source="instrumental"))
    cs = stage.cache_settings()
    assert cs["loudness_lufs"] == -14.0 and cs["audio_source"] == "instrumental"


# ---- 2. build_cache loudness matching ---------------------------------------------------------------------------

def _cache_stage(loudness_lufs: float | None) -> tuple[AceStepAcousticStage, RecordingCodec]:
    codec = RecordingCodec()
    silence = torch.zeros(1, 20, 64)
    stage = AceStepAcousticStage(
        AceStepSettings(model_dtype="float32", device="cpu", loudness_lufs=loudness_lufs),
        codec=codec, text_encoder=FakeTextEncoder(), tokenizer=FakeTokenizer(),
        condition_model=tiny_model(), silence_latent=silence,
    )
    return stage, codec


def test_build_cache_matches_loudness_before_vae_when_configured(fake_loudness):
    wave = torch.ones(2, 1920 * 4, dtype=torch.float32) * 0.8

    stage_off, codec_off = _cache_stage(None)
    stage_off.build_cache({"waveform": wave, "caption": "pad", "lyrics": ""})
    assert fake_loudness.calls == []
    assert torch.allclose(codec_off.waves[0], wave.unsqueeze(0))

    stage_on, codec_on = _cache_stage(-14.0)
    stage_on.build_cache({"waveform": wave, "caption": "pad", "lyrics": ""})
    assert fake_loudness.calls == [((2, 1920 * 4), "float32", SAMPLE_RATE, -14.0)]
    assert torch.allclose(codec_on.waves[0], (wave * 0.5).unsqueeze(0))


def test_build_cache_expands_mono_before_matching_loudness(fake_loudness):
    mono = torch.ones(1920 * 2, dtype=torch.float32) * 0.4
    stage, codec = _cache_stage(-16.0)
    stage.build_cache({"waveform": mono, "caption": "mono", "lyrics": ""})
    assert fake_loudness.calls == [((2, 1920 * 2), "float32", SAMPLE_RATE, -16.0)]
    assert codec.waves[0].shape == (1, 2, 1920 * 2)


# ---- 3. encode_dataset with instrumental stems ------------------------------------------------------------------

def _cfg(dataset: Path, out: Path, **model) -> cli.RunConfig:
    return cli.RunConfig.from_dict({
        "family": "acestep15", "dataset": str(dataset), "output_dir": str(out), "name": "inst",
        "model": model,
    })


def test_encode_dataset_instrumental_refuses_when_stems_are_missing_and_lists_up_to_five(tmp_path, fake_stems):
    ds = tmp_path / "data"
    songs = [_song(ds, f"s{i}", caption=f"c{i}", lyrics="words") for i in range(7)]
    fake_stems.make_stem(ds, songs[0])  # 1 current, 6 missing
    stage = ItemRecordingStage(AceStepSettings(audio_source="instrumental"))
    family = types.SimpleNamespace(settings=stage.settings)

    with pytest.raises(ValueError) as exc:
        cli.encode_dataset(_cfg(ds, tmp_path / "out", audio_source="instrumental"), family, stage)
    msg = str(exc.value)
    assert "6" in msg and "Prepare" in msg and "Stems" in msg
    for shown in ("s1.wav", "s2.wav", "s3.wav", "s4.wav", "s5.wav"):
        assert shown in msg
    assert "s6.wav" not in msg  # capped at 5 paths
    assert stage.items_seen == []  # nothing was encoded


def test_encode_dataset_instrumental_uses_stem_file_and_instrumental_lyrics(tmp_path, fake_stems):
    ds = tmp_path / "data"
    s0 = _song(ds, "a", caption="warm keys", lyrics="[Verse]\nsung words", meta={"bpm": 110, "keyscale": "D minor"})
    s1 = _song(ds, "sub/b", caption="bass", lyrics="[Chorus]\nmore words")
    stem0 = fake_stems.make_stem(ds, s0, b"stem-0-bytes")
    stem1 = fake_stems.make_stem(ds, s1, b"stem-1-bytes")

    stage = ItemRecordingStage(AceStepSettings(audio_source="instrumental"))
    family = types.SimpleNamespace(settings=stage.settings)
    cfg = _cfg(ds, tmp_path / "out", audio_source="instrumental")
    cli.encode_dataset(cfg, family, stage)

    assert [Path(it["audio_path"]) for it in stage.items_seen] == [stem0, stem1]
    assert [it["lyrics"] for it in stage.items_seen] == ["[Instrumental]", "[Instrumental]"]
    assert stage.items_seen[0]["caption"] == "warm keys" and stage.items_seen[0]["bpm"] == 110
    cache_dir = ds / ".rulz_cache" / "acestep15-base"
    expected_names = sorted([cli._cache_name(s0, ds), cli._cache_name(s1, ds)])
    assert sorted(p.name for p in cache_dir.glob("*.pt")) == expected_names

    # Cache hit on a second pass; editing the original song's lyrics does not invalidate the instrumental cache.
    (ds / "sub" / "b.lyrics.txt").write_text("[Chorus]\nchanged words", encoding="utf-8")
    second = ItemRecordingStage(AceStepSettings(audio_source="instrumental"))
    cli.encode_dataset(cfg, family, second)
    assert second.items_seen == []

    # Updating the stem file's size/mtime invalidates that song's cache entry.
    time.sleep(0.02)
    stem1.write_bytes(b"stem-1-newer-bytes")
    os.utime(stem1, None)
    third = ItemRecordingStage(AceStepSettings(audio_source="instrumental"))
    cli.encode_dataset(cfg, family, third)
    assert [Path(it["audio_path"]) for it in third.items_seen] == [stem1]

    # Switching loudness_lufs changes cache_settings and re-encodes every song.
    louder = ItemRecordingStage(AceStepSettings(audio_source="instrumental", loudness_lufs=-14.0))
    cli.encode_dataset(_cfg(ds, tmp_path / "out", audio_source="instrumental", loudness_lufs=-14.0),
                       types.SimpleNamespace(settings=louder.settings), louder)
    assert len(louder.items_seen) == 2


# ---- 4. default_sample_prompts ----------------------------------------------------------------------------------

def test_default_sample_prompts_use_instrumental_lyrics_when_training_on_instrumental(tmp_path):
    ds = tmp_path / "data"
    _song(ds, "a", caption="lofi beats", lyrics="[Verse]\nhello", meta={"custom_tag": "mytag"})
    mix_stage = AceStepAcousticStage(AceStepSettings(audio_source="mix"))
    inst_stage = AceStepAcousticStage(AceStepSettings(audio_source="instrumental"))

    mix_prompts = cli.default_sample_prompts(_cfg(ds, tmp_path / "out", audio_source="mix"), mix_stage)
    assert mix_prompts == [
        {"name": "in_style", "caption": "mytag, lofi beats", "lyrics": "[Verse]\nhello"},
        {"name": "instrumental", "caption": "mytag, lofi beats", "lyrics": "[Instrumental]"},
    ]

    inst_prompts = cli.default_sample_prompts(_cfg(ds, tmp_path / "out", audio_source="instrumental"), inst_stage)
    assert inst_prompts == [
        {"name": "in_style", "caption": "mytag, lofi beats", "lyrics": "[Instrumental]"},
        {"name": "instrumental", "caption": "mytag, lofi beats", "lyrics": "[Instrumental]"},
    ]


# ---- 5. WebUI runconfig, example YAML and train_page ------------------------------------------------------------

def test_runconfig_and_example_yaml_handle_audio_source_and_loudness_lufs(tmp_path, fake_loudness):
    ds = tmp_path / "ds"
    ds.mkdir()
    defaults = rc.form_defaults(str(tmp_path / "out"), str(ds))
    assert defaults["audio_source"] == "mix" and defaults["loudness_lufs"] is None
    assert rc.AUDIO_SOURCES == {"mix": "Full songs", "instrumental": "Instrumental stems"}

    errors, cfg = rc.validate(defaults)
    assert errors == [] and cfg is not None
    assert cfg["model"]["audio_source"] == "mix" and cfg["model"]["loudness_lufs"] is None

    # Empty string from a cleared field also means off (None).
    errors, cfg = rc.validate({**defaults, "loudness_lufs": "  ", "audio_source": "instrumental"})
    assert errors == [] and cfg is not None
    assert cfg["model"]["audio_source"] == "instrumental" and cfg["model"]["loudness_lufs"] is None

    errors, cfg = rc.validate({**defaults, "loudness_lufs": "-14", "audio_source": "instrumental"})
    assert errors == [] and cfg is not None
    assert cfg["model"]["loudness_lufs"] == -14.0 and cfg["model"]["audio_source"] == "instrumental"

    for bad in ({"audio_source": "vocals"}, {"loudness_lufs": -2.0}, {"loudness_lufs": -50.0},
                {"loudness_lufs": "not-a-number"}):
        errs, _ = rc.validate({**defaults, **bad})
        assert errs, bad

    example = Path(__file__).resolve().parents[1] / "configs" / "acestep15-example.yaml"
    loaded = cli.RunConfig.from_yaml(example)
    assert loaded.model["audio_source"] == "mix" and loaded.model["loudness_lufs"] is None
    assert rc.validate_config({"family": loaded.family, "dataset": loaded.dataset, "output_dir": loaded.output_dir,
                               "name": loaded.name, "model": loaded.model, "train": loaded.train}) == []


def test_train_page_renders_train_on_and_loudness_target_fields(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    from nicegui import Client, ui
    from rulzmusic.webui import state, train_page

    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path))
    st = state.reset()
    ds = tmp_path / "ds"
    ds.mkdir()
    st.form.update(dataset=str(ds), output_root=str(tmp_path / "out"))

    with Client(ui.page("/_test_train"), request=None) as client:
        with client.content:
            train_page.build()
        selects = [el for el in client.elements.values() if isinstance(el, ui.select) and el._props.get("label") == "Train on"]
        numbers = [el for el in client.elements.values()
                   if isinstance(el, ui.number) and el._props.get("label") == "Loudness target (LUFS)"]
        assert len(selects) == 1 and len(numbers) == 1
        train_on = selects[0]
        loudness = numbers[0]
        assert train_on.value == "mix"
        assert loudness.value is None and loudness._props.get("placeholder") == "-14"

        train_on.set_value("instrumental")
        loudness.set_value(-14.0)
        assert st.form["audio_source"] == "instrumental" and st.form["loudness_lufs"] == -14.0

