"""MiniMax H3 voices in the interface (experimental, not run on the real weights): the Audio loss weight field for H3,
uploads and folder copies that take sound recordings, the recordings count beside the video clips, a folder of
recordings only that does not read as empty, and the start-check notes about silent samples and recordings that a
model leaves out."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import capabilities  # noqa: E402
from rulztrainer.app import rules  # noqa: E402
from rulztrainer.config import AUDIO_EXTS, TrainConfig  # noqa: E402


def _recording(folder: Path, name: str = "line.wav", words: str | None = "hello there") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"RIFF")
    if words is not None:
        path.with_suffix(".txt").write_text(words, encoding="utf-8")
    return path


def _cfg(folder: Path, family="minimax_h3", **kw) -> TrainConfig:
    return TrainConfig(model_arch=family, model_path="x", dataset_dir=str(folder), **kw)


def test_the_audio_weight_shows_for_h3_and_ltx_only():
    for family, shown in (("minimax_h3", True), ("ltx2", True), ("ltx25", True), ("minimax_h3_image", False),
                          ("p_h3_image", False), ("flux", False), ("wan22_5b", False)):
        assert rules.visible("audio_loss_weight", {"model_arch": family}, None, family) is shown, family
    assert capabilities.trains_sound("minimax_h3") and capabilities.trains_recordings("minimax_h3")
    assert not capabilities.trains_recordings("ltx2")


def test_uploads_and_copies_take_every_recording_ending(tmp_path):
    ds = tmp_path / "ds"
    for ext in AUDIO_EXTS:
        assert webui.upload_target(ds, "voice" + ext.upper()) == ds / ("voice" + ext.upper()), ext
        assert ext in webui.DATASET_FILE_EXTS
    src = tmp_path / "src"
    _recording(src, "a.mp3")
    _recording(src / "sub", "b.flac")
    (src / "notes.docx").write_text("skip")
    out = webui.copy_into_dataset(src, ds)
    assert out["copied"] == 4 and out["ignored"] == 1  # two recordings and their two captions
    assert (ds / "a.mp3").is_file() and (ds / "sub" / "b.flac").is_file()


def test_the_dataset_lists_count_recordings_beside_the_video_clips(tmp_path):
    ds = tmp_path / "voices"
    _recording(ds, "one.wav")
    _recording(ds, "two.ogg")
    (ds / "clip.mp4").write_bytes(b"x")
    images, clips, sounds, unread = webui._ds_media(ds)
    assert (len(images), len(clips), len(sounds), len(unread)) == (0, 1, 2, 0)
    card = webui.dataset_cards_counts([str(ds)])[0][0]
    assert card["images"] == 0 and card["recordings"] == 2
    info = webui.dataset_summary(str(ds))
    assert info["images"] == 0 and info["recordings"] == 2
    assert webui.datasets_summary([str(ds)])["recordings"] == 2
    assert webui.recordings_text(1) == "1 recording" and webui.recordings_text(2) == "2 recordings"


def test_a_folder_of_recordings_only_is_not_empty_for_h3(tmp_path):
    ds = tmp_path / "voices"
    _recording(ds)
    data = webui.datasets_summary([str(ds)])
    texts = [t for _, t in webui.review_issues(_cfg(ds), "character", data, 1)]
    assert not any("no images" in t for t in texts)
    other = [t for _, t in webui.review_issues(_cfg(ds, "flux"), "character", data, 1)]
    assert any("no images" in t for t in other)  # a model that leaves recordings out still has nothing to train


def test_h3_samples_that_cannot_be_heard_are_said_before_the_run(tmp_path):
    ds = tmp_path / "voices"
    _recording(ds)
    notes = webui.sound_start_notes(_cfg(ds, sample_frames=1))
    assert len(notes) == 1 and "silent pictures" in notes[0] and "56" in notes[0]
    assert webui.sound_start_notes(_cfg(ds, sample_frames=56)) == []  # clip samples carry the sound
    assert webui.sound_start_notes(_cfg(ds, sample_frames=1, audio_loss_weight=0.0)) == []  # no sound trains
    quiet = tmp_path / "pictures"
    quiet.mkdir()
    (quiet / "a.png").write_bytes(b"x")
    assert webui.sound_start_notes(_cfg(quiet, sample_frames=1)) == []


def test_other_models_say_that_recordings_are_left_out(tmp_path):
    ds = tmp_path / "mixed"
    _recording(ds, "voice.wav")
    notes = webui.sound_start_notes(_cfg(ds, "flux"))
    assert len(notes) == 1 and "voice.wav" in notes[0] and "leaves them out" in notes[0]
    assert webui.sound_start_notes(_cfg(tmp_path / "missing", "flux")) == []
