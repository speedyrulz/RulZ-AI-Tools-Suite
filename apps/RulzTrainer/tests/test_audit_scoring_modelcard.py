"""Model card bugs found by the audit: folders with the names a card says itself, and every video family's tag."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_modelcard import _opts, job  # noqa: E402,F401  (job is the fixture)

from rulztrainer import archs, modelcard  # noqa: E402


@pytest.mark.parametrize("folder", ["ComfyUI", "RulZ AI Trainer", "rulz-ai-trainer", "Civitai", "Hugging Face"])
def test_a_folder_the_card_names_itself_does_not_block_it(job, folder):  # noqa: F811
    parent = job.parent / folder
    parent.mkdir()
    moved = job.rename(parent / job.name)
    card = modelcard.write_card(moved, _opts(moved))
    assert modelcard.privacy_scan(card, moved) == []


def test_another_folder_name_still_blocks(job):  # noqa: F811
    parent = job.parent / "Secretproject"
    parent.mkdir()
    moved = job.rename(parent / job.name)
    with pytest.raises(modelcard.CardError, match="Secretproject"):
        modelcard.write_card(moved, _opts(moved, description="from Secretproject"))


def test_every_video_family_is_a_video_card():
    assert {n: modelcard._is_video({"name": n}) for n in archs._ARCHS} \
        == {n: bool(a.supports_video) for n, a in archs._ARCHS.items()}


def test_a_card_with_a_hundred_images_can_be_written_and_uploaded(job):  # noqa: F811
    card = modelcard.write_card(job, _opts(job, images=[job / "probes" / "step001000_face_1.png"] * 101))
    upload = modelcard.read_manifest(card)["upload"]
    assert upload[-1] == "images/sample_101.png" and all(map(modelcard.allowed_upload, upload))
    assert not modelcard.allowed_upload("images/sample_1.png") and not modelcard.allowed_upload("images/x_01.png")
