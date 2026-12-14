from types import SimpleNamespace as NS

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
