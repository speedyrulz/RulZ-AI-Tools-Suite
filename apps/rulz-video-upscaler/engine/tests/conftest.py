import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import pytest  # noqa: E402

from pictures import make_video  # noqa: E402


@pytest.fixture
def video(tmp_path):
    def make(scenes=(30,), name="clip.mp4", **facts):
        return make_video(tmp_path / name, scenes, **facts)
    return make


@pytest.fixture
def work(tmp_path):
    from upscaler.work import Work
    return Work(tmp_path / "work")
