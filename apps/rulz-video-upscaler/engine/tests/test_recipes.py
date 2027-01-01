"""How the model is asked to work: the settings of each kind of render, and the parts of the patches that need no WanGP."""
import types

import numpy as np
import pytest

from upscaler.refine import ltx_tiled, recipes


@pytest.mark.parametrize("frames, spare, length", [
    (1, 0, 1), (17, 0, 17), (18, 0, 25), (30, 0, 33), (30, 8, 41), (33, 8, 41), (34, 8, 49), (78, 8, 89),
    (473, 8, 481), (474, 8, 481), (481, 8, 481),  # spare frames never cost one more pass of the model
    (482, 8, 497),
])
def test_length(frames, spare, length):
    assert recipes.length(frames, spare) == length


def test_fast_starts_from_the_clip():
    settings, how = recipes.room_settings("clip.mp4", 78, 1920, 1088, "fast", spare=8)
    sigmas = [float(sigma) for sigma in settings["custom_sigmas"].split(",")]
    assert len(sigmas) == 3 and 1 > sigmas[0] > sigmas[1] > sigmas[2] > 0
    assert settings["guidance_phases"] == 1 and settings["video_prompt_type"] == "|VG"
    assert how == {"kind": "room", "tiles": "quality", "plain": True, "from_video": True, "spare": 8}


def test_full_starts_from_noise():
    settings, how = recipes.room_settings("clip.mp4", 78, 1920, 1088, "full", spare=8)
    assert settings["custom_sigmas"] == "" and settings["num_inference_steps"] == 8 and settings["guidance_phases"] == 1
    assert how["plain"] and not how["from_video"] and settings["config"] == ""


def test_hdr_keeps_its_two_phases_and_its_decoder():
    settings, how = recipes.room_settings("clip.mp4", 78, 1920, 1088, "fast", hdr=True, spare=8)
    assert settings["guidance_phases"] == 2 and settings["video_prompt_type"] == "|VG&" and settings["custom_sigmas"] == ""
    assert "NAD" in settings["config"]
    assert settings["video_length"] == 81 and how == {"kind": "room", "tiles": "quality"}


def test_a_box_is_one_window():
    settings, how = recipes.area_settings("box.mp4", "a face", 78, 0.1, spare=8)
    assert settings["resolution"] == "1024x576" and settings["denoising_strength"] == 0.4 and settings["custom_sigmas"] == ""
    assert how == {"kind": "area", "plain": True, "spare": 8}


def test_windows_overlap_by_half():
    assert recipes.windows_of(1920, 1088) == recipes.windows_of(1088, 1920) == 9 and recipes.windows_of(1024, 576) == 1


# ---- the patches ----

@pytest.mark.parametrize("frames, limit, spare, length", [(30, 41, 8, 41), (30, 33, 8, 33), (33, 33, 8, 33), (30, 481, None, 33), (477, 481, 8, 481)])
def test_spare_frames_only_when_they_fit(monkeypatch, frames, limit, spare, length):
    monkeypatch.setattr(ltx_tiled, "own_job", {"spare": spare} if spare else {})
    assert ltx_tiled._whole_length(frames, limit, 8, 1) == length


class Latent(np.ndarray):
    def new_zeros(self, shape):
        return np.zeros(shape).view(Latent)


def guide(count, at, size=(18, 32), pictures=None):
    """count latents of a clip, each filled with its own number"""
    latent = np.broadcast_to(np.arange(1, count + 1)[None, None, :, None, None], (1, 128, count, *size)).view(Latent)
    return types.SimpleNamespace(keyframes=latent, frame_idx=at, num_pixel_frames=pictures)


def start(frames, *items):
    made = ltx_tiled._start_from_the_clip(types.SimpleNamespace(frames=frames, height=576, width=1024), items)
    assert made.shape == (1, 128, (frames - 1) // 8 + 1, 18, 32)
    return made[0, 0, :, 0, 0].tolist()


@pytest.fixture
def no_torch(monkeypatch):
    monkeypatch.setattr(ltx_tiled, "torch", types.SimpleNamespace(is_tensor=lambda thing: isinstance(thing, Latent)))


def test_the_start_is_the_clip(no_torch):
    assert start(33, guide(5, 0)) == [1, 2, 3, 4, 5]
    held = types.SimpleNamespace(latent=guide(3, 0).keyframes, latent_idx=0)
    photo = guide(1, 0, pictures=1)
    assert start(33, held, photo, guide(5, 0)) == [1, 2, 3, 4, 5]


def test_the_start_of_a_later_window(no_torch):
    """17 frames (3 latents) are carried over. The guide begins with one of those again, and here ends after the video."""
    assert start(49, guide(7, -17)) == [0, 0, 0, 2, 3, 4, 5]
    assert start(49, guide(5, -17)) == [0, 0, 0, 2, 3, 4, 5]


def test_a_clip_that_does_not_fit_is_no_start(no_torch):
    for items in ((), (guide(4, 0),), (guide(5, 0, (9, 16)),), (guide(4, -17),)):
        with pytest.raises(RuntimeError, match="does not fit"):
            start(49 if items and items[0].frame_idx < 0 else 33, *items)


def test_the_compare_view_knows_every_turn_of_a_box():
    keys = {frame: (300 + 200 * (frame // 10 % 2), 200) for frame in range(0, 100, 10)}
    points = recipes.spots(1000, 600, 100, {"name": "A", "size": 0.2, "moves": True, "keys": keys})["points"]
    assert {(round(key / 99, 4), x / 1000) for key, (x, _) in keys.items()} <= {(time, x) for time, x, _ in points}
    many = recipes.spots(1000, 600, 5000, {"name": "A", "size": 0.2, "moves": True, "keys": {frame: (300, 200) for frame in range(5000)}})
    assert len(many["points"]) < 230
    assert len(recipes.spots(1000, 600, 100, {"name": "A", "size": 0.2, "moves": False, "keys": {50: (300, 200)}})["points"]) < 15
