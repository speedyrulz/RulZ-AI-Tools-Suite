"""The H3 panels keep their models in a project or in one JSON text, not in widgets."""
import json

import pytest

from wf2bucket import nodes as N
from wf2bucket.plan import analyze, build_plan, default_selection

PID = "my_song-9f49d9"
SETTINGS = {
    "model_file": "minimax\\h3_ref.safetensors", "clip_file": "qwen.safetensors", "vae_file": "video_vae.safetensors",
    "vae_audio_file": "audio_vae.safetensors", "upscale_model": "up.safetensors",
    "loras": [{"name": "style.safetensors", "enabled": True}, {"name": "off.safetensors", "enabled": False},
              {"name": "(none)"}, {"name": ""}],
}
CHOSEN = {("minimax/h3_ref.safetensors", "diffusion_models"), ("qwen.safetensors", "text_encoders"),
          ("video_vae.safetensors", "vae"), ("audio_vae.safetensors", "vae"), ("style.safetensors", "loras"),
          ("up.safetensors", "latent_upscale_models")}


def run(comfy, panel, node="MiniMaxH3MusicVideo", api=False, extra=()):
    text = json.dumps(panel)
    wf = {"1": {"class_type": node, "inputs": {"music_video_ui": text}}} if api else {
        "nodes": [{"id": 1, "type": node, "widgets_values": [text],
                   "properties": {"aux_id": "speedyrulz/ComfyUI-H3-Motion-Context"}}, *extra]}
    return analyze(wf, "mv", str(comfy), resolver=N.Resolver(str(comfy), fetch=lambda *a, **k: None), offline=True)


def project(comfy, settings=SETTINGS):
    d = comfy / "user" / "h3_motion_context" / "music_video" / PID
    d.mkdir(parents=True)
    (d / "project.json").write_text(json.dumps({"id": PID, "name": "Søng", "settings": settings}), encoding="utf-8")
    return d / "project.json"


def rows(an):
    return {(m["name"], m["folder"]) for m in an["models"]}


@pytest.mark.parametrize("api", [False, True])
def test_music_video_models_come_from_its_project(comfy, api):
    project(comfy)
    an = run(comfy, {"project": PID, "job": None}, api=api)
    assert rows(an) == CHOSEN
    assert {m["folder_source"] for m in an["models"]} == {"project"}
    assert not [w for w in an["warnings"] if w.startswith("H3")]


def test_nexus_models_come_from_its_own_settings(comfy):
    assert rows(run(comfy, {"execState": SETTINGS}, node="MiniMaxH3MotionContextNexus")) == CHOSEN


def test_upscaler_and_smoothing_follow_the_settings(comfy):
    project(comfy, {"upscale_model": "up.safetensors", "scale": "1x", "frame_rate": "48"})
    assert rows(run(comfy, {"project": PID})) == {("rife_v4.26_heavy.safetensors", "frame_interpolation")}


def test_a_local_file_can_be_planned(comfy):
    project(comfy, {"vae_file": "ae.safetensors"})
    an = run(comfy, {"project": PID})
    plan = build_plan(an, default_selection(an), "b", "me")
    assert "ComfyUI/models/vae/ae.safetensors" in [i["dest"] for i in plan["items"]] and not plan["errors"]


def test_audio_models_are_listed_whole_when_installed(comfy):
    project(comfy)
    d = comfy / "models" / "h3_music_video" / "vocals_kj"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"m")
    (d / "config.yaml").write_bytes(b"c")
    an = run(comfy, {"project": PID})
    audio = {m["name"]: m for m in an["models"] if m["folder"] == "h3_music_video"}
    assert set(audio) == {"vocals_kj/config.yaml", "vocals_kj/model.safetensors"}
    assert all(m["local_path"] and m["url"].startswith("https://huggingface.co/") for m in audio.values())


def test_a_model_a_loader_names_too_is_one_row(comfy):
    project(comfy, {"vae_file": "ae.safetensors"})
    an = run(comfy, {"project": PID}, extra=[{"id": 2, "type": "VAELoader", "widgets_values": ["ae.safetensors"]}])
    assert [m["nodes"] for m in an["models"]] == [["VAELoader", "MiniMaxH3MusicVideo"]]


@pytest.mark.parametrize("panel, says", [
    ({"project": PID}, "not in this ComfyUI folder"),
    ({"project": "../../secret-9f49d9"}, "not valid"),
    ({"project": ""}, "no project is open"),
    ({}, "no project is open"),
])
def test_the_page_says_why_no_models_are_listed(comfy, panel, says):
    an = run(comfy, panel)
    assert an["models"] == [] and any("H3 Music Video" in w and says in w for w in an["warnings"])


def test_damaged_and_empty_projects(comfy):
    p = project(comfy, {})
    assert any("no models are chosen" in w for w in run(comfy, {"project": PID})["warnings"])
    for bad in ("{", "[]"):
        p.write_text(bad)
        assert any("cannot be read" in w for w in run(comfy, {"project": PID})["warnings"])


def test_unsafe_names_are_refused(comfy):
    an = run(comfy, {"execState": {"vae_file": "../../x.safetensors"}}, node="MiniMaxH3MotionContextNexus")
    assert an["models"][0]["invalid"] and an["models"][0]["local_path"] is None


@pytest.mark.parametrize("settings, packs", [
    ({"patches": {"spectrum": {"enabled": True}, "chunk_feedforward": {"enabled": True}, "attention": {"enabled": False},
                  "sparse": {"enabled": True}}}, {"ComfyUI-Spectrum-MiniMax-H3", "ComfyUI-KJNodes"}),
    ({"patches": {"spectrum": {"enabled": False}, "attention": {}}}, set()),
    ({"patches": None, "model_file": "h3.Q4.gguf", "clip_file": "qwen.gguf"}, {"ComfyUI-GGUF"}),
])
def test_packs_that_are_switched_on_are_listed(comfy, settings, packs):
    project(comfy, settings)
    an = run(comfy, {"project": PID})
    assert {p["name"] for p in an["packs"]} == packs | {"ComfyUI-H3-Motion-Context"}
    assert all(p["repo"] for p in an["packs"])
