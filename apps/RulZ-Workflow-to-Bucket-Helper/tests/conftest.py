import subprocess
from pathlib import Path

import pytest

LOCAL = "http://127.0.0.1:7865"   # the API answers only its own page, at localhost (see app.own_page_only)


@pytest.fixture
def comfy(tmp_path, monkeypatch):
    """A fake ComfyUI install: core nodes, models and a few custom node packs."""
    monkeypatch.setenv("WF2BUCKET_CACHE", str(tmp_path / "cache"))
    import wf2bucket.config as cfg
    monkeypatch.setattr(cfg, "CACHE_DIR", tmp_path / "cache")
    root = tmp_path / "ComfyUI"
    (root / "comfy_extras").mkdir(parents=True)
    (root / "comfy_api_nodes").mkdir()
    (root / "nodes.py").write_text('NODE_CLASS_MAPPINGS = {"KSampler": 1, "LoraLoader": 2, "VAELoader": 3, "CheckpointLoaderSimple": 4, "LoraLoaderModelOnly": 5}\n')
    (root / "comfy_extras" / "nodes_x.py").write_text(
        'class N:\n    def define_schema(cls):\n        return io.Schema(node_id="CLIPTextEncodeFlux")\n'
        'NODE_CLASS_MAPPINGS = {"SamplerCustomAdvanced": 1}\n')
    (root / "comfy_api_nodes" / "nodes_api.py").write_text('io.Schema(node_id="SomeApiNode")\n')
    for folder, name, size in [("loras", "flux/foo.safetensors", 10), ("vae", "ae.safetensors", 20),
                               ("checkpoints", "ckpt.safetensors", 30), ("text_encoders", "te.safetensors", 40)]:
        p = root / "models" / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
    cn = root / "custom_nodes"
    # pack with a git repo
    gitpack = cn / "ComfyUI-GitPack"
    gitpack.mkdir(parents=True)
    (gitpack / "__init__.py").write_text('NODE_CLASS_MAPPINGS = {"GitNode": 1}\n')
    subprocess.run(["git", "-C", str(gitpack), "init", "-q"], check=True)
    # pack without any git repo
    lonely = cn / "LonelyPack"
    (lonely / "sub").mkdir(parents=True)
    (lonely / "__init__.py").write_text('NODE_CLASS_MAPPINGS = {"LonelyNode": 1}\n')
    (lonely / "requirements.txt").write_text("numpy\n")
    (lonely / "sub" / "a.py").write_text("x=1\n")
    (lonely / "__pycache__").mkdir()
    (lonely / "__pycache__" / "a.pyc").write_bytes(b"0")
    return root


def ui_workflow():
    return {
        "nodes": [
            {"id": 1, "type": "LoraLoader", "widgets_values": ["flux/foo.safetensors", 1.0, 1.0],
             "properties": {"cnr_id": "comfy-core", "ver": "0.4"}},
            {"id": 2, "type": "VAELoader", "widgets_values": ["ae.safetensors"],
             "properties": {"models": [{"name": "ae.safetensors", "url": "https://huggingface.co/o/r/resolve/main/split/ae.safetensors",
                                        "directory": "vae"}]}},
            {"id": 3, "type": "CustomLoaderX", "widgets_values": ["te.safetensors", "other.pt", 5],
             "properties": {"cnr_id": "some-pack", "ver": "abcdef1234567"}},
            {"id": 4, "type": "KSampler", "widgets_values": [1, "fixed", 20], "properties": {"cnr_id": "comfy-core"}},
            {"id": 5, "type": "GitNode", "widgets_values": [], "properties": {}},
            {"id": 6, "type": "LonelyNode", "widgets_values": [], "properties": {}},
            {"id": 7, "type": "Note", "widgets_values": ["hi"]},
            {"id": 8, "type": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "widgets_values": []},
        ],
        "definitions": {"subgraphs": [{"id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "nodes": [
            {"id": 10, "type": "CheckpointLoaderSimple", "widgets_values": ["ckpt.safetensors"], "properties": {}},
            {"id": 11, "type": "AuxNode", "widgets_values": [], "properties": {"aux_id": "owner/Aux-Repo", "ver": "1.2.3"}},
        ]}]},
    }


def api_workflow():
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ckpt.safetensors"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "flux/foo.safetensors", "strength": 1}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 1, "model": ["2", 0]}},
    }
