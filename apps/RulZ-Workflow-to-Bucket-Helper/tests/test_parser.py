from wf2bucket.parser import extract_models, parse_nodes
from .conftest import api_workflow, ui_workflow


def by_name(models):
    return {m.name: m for m in models}


def test_ui_and_subgraph_format():
    nodes, sg = parse_nodes(ui_workflow())
    assert "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee" in sg
    types = {n.type for n in nodes}
    assert {"LoraLoader", "CheckpointLoaderSimple", "AuxNode"} <= types  # subgraph nodes are included
    m = by_name(extract_models(nodes))
    assert set(m) == {"flux/foo.safetensors", "ae.safetensors", "te.safetensors", "other.pt", "ckpt.safetensors"}


def test_api_format():
    nodes, sg = parse_nodes(api_workflow())
    m = by_name(extract_models(nodes))
    assert m["ckpt.safetensors"].folder == "checkpoints"
    assert m["flux/foo.safetensors"].folder == "loras"  # subfolder of the widget value is kept
    assert not sg


def test_folder_precedence():
    nodes, _ = parse_nodes(ui_workflow())
    local = {"te.safetensors": "text_encoders", "other.pt": "misc"}
    m = by_name(extract_models(nodes, local.get))
    assert (m["ae.safetensors"].folder, m["ae.safetensors"].folder_source) == ("vae", "properties")
    assert m["ae.safetensors"].url.endswith("split/ae.safetensors")
    assert (m["flux/foo.safetensors"].folder, m["flux/foo.safetensors"].folder_source) == ("loras", "loader")
    assert (m["te.safetensors"].folder, m["te.safetensors"].folder_source) == ("text_encoders", "local")
    # nothing known and not found locally -> unknown
    m2 = by_name(extract_models(nodes))
    assert (m2["other.pt"].folder, m2["other.pt"].folder_source) == (None, "unknown")


def test_properties_directory_beats_loader_table():
    wf = {"nodes": [{"id": 1, "type": "VAELoader", "widgets_values": ["x.safetensors"],
                     "properties": {"models": [{"name": "x.safetensors", "url": "u", "directory": "vae_approx"}]}}]}
    nodes, _ = parse_nodes(wf)
    assert extract_models(nodes)[0].folder == "vae_approx"


def test_dedupe_and_node_list():
    wf = {"nodes": [
        {"id": 1, "type": "LoraLoader", "widgets_values": ["a.safetensors", 1, 1]},
        {"id": 2, "type": "LoraLoaderModelOnly", "widgets_values": ["a.safetensors", 1]},
        {"id": 3, "type": "Mystery", "widgets_values": ["a.safetensors"]},  # unknown folder folds into the known one
    ]}
    nodes, _ = parse_nodes(wf)
    ms = extract_models(nodes)
    assert len(ms) == 1 and ms[0].folder == "loras"
    assert set(ms[0].nodes) == {"LoraLoader", "LoraLoaderModelOnly", "Mystery"}


def test_declared_but_unused_model_is_listed():
    wf = {"nodes": [{"id": 1, "type": "SomeNode", "widgets_values": [],
                     "properties": {"models": [{"name": "decl.safetensors", "directory": "loras", "url": "u"}]}}]}
    nodes, _ = parse_nodes(wf)
    assert [(m.name, m.folder) for m in extract_models(nodes)] == [("decl.safetensors", "loras")]


def test_rejects_non_workflow():
    import pytest
    with pytest.raises(ValueError):
        parse_nodes({"hello": "world"})
