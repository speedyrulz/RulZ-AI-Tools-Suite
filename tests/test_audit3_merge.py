"""Where the audit's checks meet the features of 0.25 to 0.31 (0.31.1)."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("nicegui")
from test_tryit import make_run  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate  # noqa: E402,F401  (pytest fixtures)

from rulzmusic import comfy_workflow, publish  # noqa: E402
from rulzmusic.families.stableaudio3.settings import prompt_text  # noqa: E402
from rulzmusic.runsettings import read_sidecars  # noqa: E402
from rulzmusic.webui import audio, bulkedit, dataset, jobs  # noqa: E402
from rulzmusic.webui import runconfig as rc  # noqa: E402


@pytest.mark.parametrize("name", ["my-style.", "aux", "NUL", "con.v2"])
def test_the_webui_refuses_the_names_the_trainer_refuses(name):
    assert jobs.job_name_error(name)


@pytest.mark.parametrize("name", ["my-style", "my-style-2", "v1.2", "a" * 64])
def test_ordinary_run_names_are_fine(name):
    assert jobs.job_name_error(name) is None


def test_a_run_with_many_probe_seeds_still_loads(tmp_path):
    form = {**rc.form_defaults(str(tmp_path / "out"), str(tmp_path)), "name": "x", "probes_enabled": True}
    cfg = rc.to_config(form)
    cfg["probes"]["seeds"] = list(range(100))
    loaded, notes = rc.form_from_config(cfg)
    assert loaded["probes_seeds"] == rc.MAX_PROBE_SEEDS and any("seeds" in n for n in notes)


def test_a_list_in_a_songs_json_reads_the_same_everywhere(tmp_path):
    sf.write(tmp_path / "s.wav", np.zeros(8000, dtype="float32"), 8000)
    (tmp_path / "s.json").write_text(json.dumps({"caption": ["pop", "rock"], "custom_tag": ["a", "b"]}))
    side = read_sidecars(tmp_path / "s.wav")
    assert (side["caption"], side["custom_tag"]) == ("pop, rock", "a, b")
    assert dataset.song_row(tmp_path / "s.wav", tmp_path)["caption"] == "pop, rock"
    assert [c.new for c in bulkedit.plan_captions(tmp_path, "start", "foo").changes] == ["foo, pop, rock"]


@pytest.mark.parametrize("bpm", [float("inf"), 10 ** 400, float("nan"), "x", None])
def test_a_bpm_that_is_no_tempo_is_left_out(bpm):
    assert prompt_text({"caption": "pop", "bpm": bpm}) == "pop"
    assert comfy_workflow._int(bpm, 120, 10, 300) == 120


@pytest.mark.parametrize("path", [5, "//server/share/x.wav", "../x.wav", ["a"]])
def test_publish_skips_sample_paths_outside_the_run(tmp_path, monkeypatch, path):
    (tmp_path / "status.json").write_text(json.dumps({"samples": [{"step": 10, "path": path}]}))
    monkeypatch.setattr(Path, "resolve", lambda self, *a: pytest.fail(f"touched {self}"))
    assert publish.sample_files(tmp_path, 10) == []


@pytest.mark.anyio
async def test_try_it_does_not_open_a_render_outside_the_run(env, tmp_path, monkeypatch):  # noqa: F811
    run = make_run(env["state"].output_root())
    outside = tmp_path / "outside.wav"
    sf.write(outside, np.zeros((800, 2), dtype="float32"), 8000)
    job = run / "tryit" / "20261224-000001"
    job.mkdir(parents=True)
    (job / "status.json").write_text(json.dumps({"state": "done", "step": 5, "renders": [
        {"name": "p", "strength": 1.0, "label": "s1", "path": str(outside)}]}))
    seen, real = [], audio.compute_peaks
    monkeypatch.setattr(audio, "compute_peaks", lambda p, *a: (seen.append(str(p)), real(p, *a))[1])
    env["state"].link_jobs()
    async with simulate() as user:
        await user.open("/tryit")
        await user.should_see("names a file outside the run", retries=150)
    assert not seen
