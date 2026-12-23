import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from rulzmusic import comfy_workflow as cw


def node(graph, kind):
    found = [n for n in graph["nodes"] if n["type"] == kind]
    assert len(found) == 1, kind
    return found[0]


def check_links(graph):
    """Every link's ends agree with the nodes' input and output slots, every non-widget input is linked."""
    by_id = {n["id"]: n for n in graph["nodes"]}
    for lid, src, src_slot, dst, dst_slot, kind in graph["links"]:
        assert lid in by_id[src]["outputs"][src_slot]["links"]
        assert by_id[dst]["inputs"][dst_slot]["link"] == lid
        assert by_id[src]["outputs"][src_slot]["type"] == kind == by_id[dst]["inputs"][dst_slot]["type"]
    for n in graph["nodes"]:
        for i in n["inputs"]:
            assert i["link"] is not None, (n["type"], i["name"])
    assert graph["last_node_id"] == len(graph["nodes"]) and graph["last_link_id"] == len(graph["links"])


def upstream(graph, nid, input_name):
    n = next(n for n in graph["nodes"] if n["id"] == nid)
    lid = next(i["link"] for i in n["inputs"] if i["name"] == input_name)
    link = next(link for link in graph["links"] if link[0] == lid)
    return next(n for n in graph["nodes"] if n["id"] == link[1])


@pytest.mark.parametrize("variant,dit,lm", [
    ("base", "acestep_v1.5_base.safetensors", "qwen_1.7b_ace15.safetensors"),
    ("xl-base", "acestep_v1.5_xl_base_bf16.safetensors", "qwen_4b_ace15.safetensors"),
    ("xl-sft", "acestep_v1.5_xl_sft_bf16.safetensors", "qwen_4b_ace15.safetensors"),
])
def test_ace_graph(variant, dit, lm):
    g = cw.ace_workflow(variant, "mine.safetensors", "pop, synth", "[Verse]\nla", bpm=128.4, keyscale="F# minor",
                        seconds=90, seed=7, strength=0.8)
    check_links(g)
    assert node(g, "UNETLoader")["widgets_values"][0] == dit
    assert node(g, "DualCLIPLoader")["widgets_values"] == ["qwen_0.6b_ace15.safetensors", lm, "ace", "default"]
    assert node(g, "LoraLoaderModelOnly")["widgets_values"] == ["mine.safetensors", 0.8]
    text = node(g, "TextEncodeAceStepAudio1.5")["widgets_values"]
    assert len(text) == 15  # the template's widget count (tags ... min_p)
    assert text[:6] == ["pop, synth", "[Verse]\nla", 7, "fixed", 128, 90.0] and text[8] == "F# minor"
    sampler = node(g, "KSampler")
    assert sampler["widgets_values"][2:6] == [50, 6.0, "euler", "simple"]
    # the LoRA sits between the model loader and the sampler's model
    assert upstream(g, upstream(g, sampler["id"], "model")["id"], "model")["type"] == "LoraLoaderModelOnly"
    assert node(g, "SaveAudioAdvanced")["widgets_values"][1] == "mp3"
    json.dumps(g)


def test_ace_sft_note_and_defaults():
    g = cw.ace_workflow("sft", "x.safetensors", "", "", bpm="fast", keyscale="H dorian")
    note = node(g, "MarkdownNote")["widgets_values"][0]
    assert "sft" in note and "acestep_v1.5_base.safetensors" in note
    text = node(g, "TextEncodeAceStepAudio1.5")["widgets_values"]
    assert text[1] == "[Instrumental]" and text[4] == 120 and text[8] == "C major"


def test_sa3_graph():
    g = cw.sa3_workflow("medium-base", "s.safetensors", "lofi piano", seconds=200, seed=3)
    check_links(g)
    assert node(g, "CheckpointLoaderSimple")["widgets_values"] == ["stable_audio_3_medium_base.safetensors"]
    assert node(g, "CLIPLoader")["widgets_values"] == ["t5gemma_b_b_ul2.safetensors", "stable_audio", "default"]
    vae_from = upstream(g, node(g, "VAEDecodeAudio")["id"], "vae")
    assert vae_from["type"] == "CheckpointLoaderSimple"
    assert node(g, "KSampler")["widgets_values"][2:6] == [50, 7.0, "lcm", "simple"]
    assert "Stability AI" in node(g, "MarkdownNote")["widgets_values"][0]


def make_dataset(root):
    root.mkdir(parents=True)
    for name in ("a", "b"):
        sf.write(str(root / f"{name}.wav"), np.zeros((8000, 2), dtype="float32"), 8000)
    (root / "a.caption.txt").write_text("warm pad", encoding="utf-8")
    (root / "a.lyrics.txt").write_text("[Verse]\nhello", encoding="utf-8")
    (root / "a.json").write_text(json.dumps({"bpm": 90, "keyscale": "D minor", "language": "de"}), encoding="utf-8")
    return root


def test_write_workflow_from_a_run_config(tmp_path):
    ds = make_dataset(tmp_path / "ds")
    cfg = SimpleNamespace(family="acestep15", dataset=str(ds), probes=None, samples={"seed": 5},
                          model={"variant": "xl-base", "custom_tag": "rulzstyle"})
    lora = tmp_path / "run" / "mine.safetensors"
    lora.parent.mkdir()
    path = cw.write_workflow(cfg, lora)
    assert path == tmp_path / "run" / "mine.workflow.json"
    g = json.loads(path.read_text(encoding="utf-8"))
    text = node(g, "TextEncodeAceStepAudio1.5")["widgets_values"]
    assert text[0] == "rulzstyle, warm pad" and text[1] == "[Verse]\nhello" and text[2] == 5
    assert text[4] == 90 and text[7] == "de" and text[8] == "D minor"

    cfg.model["audio_source"] = "instrumental"
    cfg.samples = {"prompts": [{"name": "x", "caption": "my prompt"}]}
    g = cw.workflow_for(cfg, lora)
    assert node(g, "TextEncodeAceStepAudio1.5")["widgets_values"][:2] == ["my prompt", "[Instrumental]"]

    sa3 = SimpleNamespace(family="stableaudio3", dataset=str(tmp_path / "gone"), probes=None, samples=None,
                          model={"variant": "small-music-base"})
    g = cw.workflow_for(sa3, lora)  # the dataset is not on this machine: an empty prompt
    assert node(g, "EmptyLatentAudio")["widgets_values"][0] <= 120.7
    assert cw.workflow_for(SimpleNamespace(family="other", dataset="", model={}), lora) is None


def test_train_writes_workflows_for_the_lora_and_fine_tune_ranks(tmp_path, monkeypatch):
    from rulzmusic import train

    ds = make_dataset(tmp_path / "ds")
    cfg = SimpleNamespace(family="acestep15", dataset=str(ds), probes=None, samples=None, model={"variant": "base"})
    out = tmp_path / "run"
    out.mkdir()
    paths = {"lora": out / "n.safetensors", "peft_folder": out / "n_peft", "n-ft-r64.safetensors": out / "n-ft-r64.safetensors",
             "delta": out / "finetune-delta.safetensors"}
    got = train.comfy_workflows(cfg, paths)
    assert got == {"workflow": out / "n.workflow.json", "n-ft-r64.workflow": out / "n-ft-r64.workflow.json"}
    assert all(p.is_file() for p in got.values())

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(cw, "write_workflow", boom)
    assert train.comfy_workflows(cfg, paths) == {}
