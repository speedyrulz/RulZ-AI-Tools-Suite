"""The places where two parts meet: the trainer asks a stage about its cached songs, and the send dialog offers to install
on a stopped machine only when the send manager says it is needed."""
from test_cli import CliFakeStage, _job_cfg, _song

from rulzmusic import train
from rulzmusic.families.acestep15.stage import AceStepAcousticStage
from rulzmusic.webui import vastui as v


def test_a_cached_song_the_stage_calls_outdated_is_encoded_again(tmp_path):
    cfg = _job_cfg(tmp_path)
    for name in ("old", "good"):
        _song(tmp_path / "data", name)
    encoded = []

    class Stage(CliFakeStage):
        def build_cache(self, item):
            encoded.append(item["audio_path"].replace("\\", "/").rsplit("/", 1)[1])
            return super().build_cache(item)

    stage = Stage()
    train.encode_dataset(cfg, None, stage)
    count = len(encoded)
    train.encode_dataset(cfg, None, stage)
    assert len(encoded) == count, "valid entries are reused"
    stage.entry_current = lambda entry, item: "old" not in item["audio_path"].replace("\\", "/").rsplit("/", 1)[1]
    encoded.clear()
    train.encode_dataset(cfg, None, stage)
    assert encoded == ["old.wav"]


def test_section_crops_encoded_with_other_windows_are_outdated():
    class Settings:
        section_crops, max_seconds, loudness_lufs = True, 30.0, None

    stage = AceStepAcousticStage.__new__(AceStepAcousticStage)
    stage.settings = Settings()
    stage.section_windows = lambda item, length: [(0, "[Verse]\na"), (900, "[Chorus]\nb")]
    item = {"timing": [{"start": 1.0}], "lyrics": "x"}
    entry = {"song_length": 3000, "audio_rule": 1, "segment_lyrics": ["[Verse]\na", "[Chorus]\nb"]}
    assert stage.entry_current(entry, item)
    assert not stage.entry_current({**entry, "segment_lyrics": ["[Instrumental]", "[Chorus]\nb"]}, item)
    assert stage.entry_current({"song_length": 3000, "audio_rule": 1}, {"lyrics": "x"})


def test_a_stopped_machine_needs_an_install_only_when_the_manager_says_so():
    row = {"id": 1, "status": "exited", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.4}
    assert not v.instance_needs_install(row) and not v.instance_needs_install({**row, "install": False})
    assert v.instance_needs_install({**row, "install": True})
    assert v.INSTALL_TEXT in v.instance_row_text({**row, "install": True})
