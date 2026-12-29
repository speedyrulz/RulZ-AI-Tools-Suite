import os
from types import SimpleNamespace as NS

import pytest

from wf2bucket.models import CandidateFinder, LocalModels, auto_pick, parse_hf_url, search_terms
from wf2bucket.parser import ModelRef


class FakeApi:
    def __init__(self, files, search_hits=()):
        self.files = files            # (repo, path) -> (size, xet)
        self.search_hits = search_hits  # list of (repo, [paths], downloads, gated)

    def repo_info(self, repo, **k):
        return NS(downloads=5, gated=False)

    def get_paths_info(self, repo, paths, **k):
        out = []
        for p in paths:
            if (repo, p) in self.files:
                size, xet = self.files[(repo, p)]
                out.append(NS(path=p, size=size, lfs=NS(sha256="ab" * 32), xet_hash="h" if xet else None))
        return out

    def list_models(self, **k):
        return [NS(id=r, downloads=d, gated=g, siblings=[NS(rfilename=p) for p in ps]) for r, ps, d, g in self.search_hits]


def test_parse_hf_url():
    u = "https://huggingface.co/Comfy-Org/flux/resolve/main/split_files/vae/ae.safetensors?download=true"
    assert parse_hf_url(u) == ("model", "Comfy-Org/flux", "main", "split_files/vae/ae.safetensors")
    assert parse_hf_url("https://huggingface.co/datasets/a/b/blob/v1/x/y.bin") == ("dataset", "a/b", "v1", "x/y.bin")
    assert parse_hf_url("https://example.com/a/b/resolve/main/x.bin") is None


def test_search_terms():
    t = search_terms("flux/flux-2-klein-9b-fp8_scaled.safetensors")
    assert t[0] == "flux-2-klein-9b-fp8_scaled" and len(t) <= 4 and "flux-2-klein-9b" in t


def test_local_models(comfy):
    lm = LocalModels(str(comfy))
    assert lm.find("flux/foo.safetensors", "loras").stat().st_size == 10
    assert lm.find("ae.safetensors").parent.name == "vae"
    assert lm.folder_of("te.safetensors") == "text_encoders"
    assert lm.find("missing.safetensors") is None


def put(comfy, rel, size):
    p = comfy / "models" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)
    return p


def test_another_model_with_the_same_file_name_is_not_taken(comfy):
    # many repositories call their file model.safetensors or diffusion_pytorch_model.safetensors: a depth ControlNet
    # was uploaded as the union one the workflow asks for
    put(comfy, "controlnet/depth/diffusion_pytorch_model.safetensors", 50)
    put(comfy, "ipadapter/model.safetensors", 60)
    put(comfy, "loras/one/style.safetensors", 70)
    put(comfy, "loras/two/style.safetensors", 80)
    lm = LocalModels(str(comfy))
    assert lm.find("union/diffusion_pytorch_model.safetensors", "controlnet") is None
    assert lm.find("diffusion_pytorch_model.safetensors", "controlnet") is None
    assert lm.find("sdxl/model.safetensors", "clip_vision") is None
    assert lm.find("model.safetensors", "clip_vision") is None
    assert lm.find("style.safetensors", "loras") is None                        # two different files: which one?
    assert lm.find("two/style.safetensors", "loras").stat().st_size == 80


def test_a_file_in_another_subfolder_or_the_other_name_of_a_folder_is_found(comfy):
    put(comfy, "unet/flux/dev.safetensors", 50)
    put(comfy, "clip_vision/sdxl/model.safetensors", 60)
    lm = LocalModels(str(comfy))
    assert lm.find("foo.safetensors", "loras").stat().st_size == 10             # it is in loras/flux
    assert lm.find("other/foo.safetensors", "loras").stat().st_size == 10
    assert lm.find("dev.safetensors", "diffusion_models").stat().st_size == 50  # ComfyUI reads unet as well
    assert lm.find("flux/dev.safetensors", "diffusion_models").stat().st_size == 50
    assert lm.find("model.safetensors", "clip_vision/sdxl").stat().st_size == 60


@pytest.mark.skipif(os.name == "nt", reason="making a link needs extra rights on Windows")
def test_a_link_whose_file_is_gone_is_not_a_local_model(comfy):
    (comfy / "models" / "loras" / "gone.safetensors").symlink_to(comfy / "deleted.safetensors")
    lm = LocalModels(str(comfy))
    assert lm.find("gone.safetensors", "loras") is None and lm.folder_of("gone.safetensors") is None


def test_url_candidate_is_auto_selected_without_local_file():
    api = FakeApi({("o/r", "split/ae.safetensors"): (123, True)})
    ref = ModelRef("ae.safetensors", "vae", "properties", url="https://huggingface.co/o/r/resolve/main/split/ae.safetensors")
    cands = CandidateFinder(api, fetch=lambda *a, **k: None).find(ref, None)
    assert cands[0]["source"] == "workflow-url" and cands[0]["xet"] and auto_pick(cands) == 0


def test_search_auto_pick_needs_exact_name_and_equal_size():
    files = {("a/big", "w/foo.safetensors"): (100, True), ("b/small", "foo.safetensors"): (50, True),
             ("c/other", "foo2.safetensors"): (50, True)}
    hits = [("a/big", ["w/foo.safetensors", "README.md"], 10, False), ("b/small", ["foo.safetensors"], 99, True),
            ("c/other", ["foo2.safetensors"], 500, False)]
    f = CandidateFinder(FakeApi(files, hits), fetch=lambda *a, **k: None)
    ref = ModelRef("foo.safetensors", "loras", "loader")
    cands = f.find(ref, 100)
    assert [c["repo"] for c in cands] == ["a/big", "b/small"]  # foo2 is not an exact filename match
    assert cands[0]["size_match"] and not cands[1]["size_match"] and cands[1]["gated"]
    assert auto_pick(cands) == 0
    assert auto_pick(f.find(ModelRef("foo.safetensors", "loras", "loader"), 77)) is None  # size differs -> user decides
    assert auto_pick(CandidateFinder(FakeApi(files, hits), fetch=lambda *a, **k: None)
                     .find(ModelRef("foo.safetensors", "loras", "loader"), None)) is None


def test_manager_list_candidate():
    mgr = {"models": [{"filename": "ae.safetensors", "url": "https://huggingface.co/m/r/resolve/main/ae.safetensors"},
                      {"filename": "ae.safetensors", "url": "https://civitai.com/x"}]}
    api = FakeApi({("m/r", "ae.safetensors"): (7, False)})
    cands = CandidateFinder(api, fetch=lambda *a, **k: mgr).find(ModelRef("ae.safetensors", "vae", "loader"), 7)
    assert cands[0]["source"] == "manager" and cands[0]["xet"] is False and auto_pick(cands) == 0


def test_a_file_of_comfy_org_is_found_whatever_its_repository_is_called():
    """The Hub's search knows names of repositories, not of files: nothing in this file name leads to MiniMax-H3."""
    name, repo = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "Comfy-Org/MiniMax-H3"
    path, asked = "text_encoders/" + name, []

    class Api(FakeApi):
        def list_models(self, **k):
            if "author" not in k:
                return []
            asked.append(k)
            if len(asked) == 1:
                raise OSError("no answer")
            return super().list_models(**k)

    f = CandidateFinder(Api({(repo, path): (15, True)}, [(repo, [path], 9, False)]), fetch=lambda *a, **k: None)
    assert f.find(ModelRef("other.safetensors", "vae", "loader"), 1) == []   # the first question fails, the next asks again
    cands = f.find(ModelRef(name, "text_encoders", "project"), 15)
    assert [(c["repo"], c["path"]) for c in cands] == [(repo, path)] and auto_pick(cands) == 0
    f.find(ModelRef("more.safetensors", "vae", "loader"), 1)
    assert len(asked) == 2 and "limit" not in asked[1]   # all repositories, asked once
