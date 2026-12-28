"""Analyze asks the node registry and git several things at a time, and looks for the packs and the models together. The
fakes here answer only when the others have been asked as well (a barrier, not a clock)."""
import threading
from types import SimpleNamespace as NS

import pytest

from wf2bucket import models as M
from wf2bucket import nodes as N
from wf2bucket import plan

WAIT = 20   # seconds a question waits for the others: only a one-by-one Analyze waits that long


def nothing(*a, **k):
    return None


class Hub:
    """`hits`: {(search, author): [(repo, [files], downloads)]}. `met` is called at the start of each question."""

    def __init__(self, hits, met=lambda what: None, files_gone=()):
        self.hits, self.met, self.files_gone = hits, met, files_gone
        self.asked = []

    def list_models(self, search=None, author=None, **k):
        self.asked.append(("search", search, author))
        self.met("search")
        found = self.hits.get((search, author), [])
        if isinstance(found, Exception):
            raise found
        return iter([NS(id=r, downloads=d, gated=None, siblings=[NS(rfilename=f) for f in fs] if fs else None)
                     for r, fs, d in found])

    def repo_info(self, repo, **k):
        return NS(downloads=5, gated=False)

    def get_paths_info(self, repo, paths, **k):
        self.asked.append(("file", repo, paths[0]))
        self.met("file")
        if repo in self.files_gone:
            raise OSError("gated")
        return [NS(path=p, size=len(repo), lfs=None, xet_hash=None) for p in paths]


NAME = "some-model-with-parts_fp8.safetensors"
TERMS = M.search_terms(NAME)
HITS = {(TERMS[0], None): [("a/one", [NAME, "x/" + NAME], 10), ("b/two", ["other.bin"], 99), ("c/none", None, 1)],
        (TERMS[1], None): OSError("the Hub hung up"),
        (TERMS[2], None): [("a/one", [NAME], 7), ("d/four", ["d/" + NAME], 10)],
        (TERMS[0], "Comfy-Org"): [("Comfy-Org/x", ["split/" + NAME], 500), ("e/gone", [NAME], 400)]}


def pack_nodes(n):
    return {"nodes": [{"id": i, "type": f"T{i}", "widgets_values": [], "properties": {"cnr_id": f"pack-{i}"}}
                      for i in range(n)] + [{"id": 90, "type": "GitNode", "widgets_values": []},
                                            {"id": 91, "type": "LonelyNode", "widgets_values": []}]}


def test_the_registry_and_git_are_asked_about_all_packs_together(comfy):
    meet = threading.Barrier(6)   # 4 packs in the registry, 2 folders for git

    def fetch(url, *a, **k):
        if url == N.MANAGER_MAP_URL:
            return {}
        meet.wait(WAIT)
        return {"repository": "https://github.com/me/" + url.rsplit("/", 1)[1]}

    def git(path):
        meet.wait(WAIT)
        return {"remote": None, "head": None}
    an = plan.analyze(pack_nodes(4), "w.json", str(comfy), resolver=N.Resolver(str(comfy), fetch=fetch, git=git))
    assert [(p["name"], p["resolved_by"]) for p in an["packs"]] == [
        ("pack-0", "registry"), ("pack-1", "registry"), ("pack-2", "registry"), ("pack-3", "registry"),
        ("ComfyUI-GitPack", "local-scan"), ("LonelyPack", "local-scan")]


def test_only_what_the_packs_need_is_asked(comfy):
    """A pack with aux_id is not looked up in the registry, and a workflow of core nodes asks nothing at all."""
    asked = []

    def fetch(url, *a, **k):
        asked.append(url)
        return None
    wf = {"nodes": [{"id": 1, "type": "T", "widgets_values": [], "properties": {"cnr_id": "p", "aux_id": "me/Repo"}},
                    {"id": 2, "type": "KSampler", "widgets_values": [], "properties": {"cnr_id": "q"}},
                    {"id": 3, "type": "Any", "widgets_values": [], "properties": {"cnr_id": "comfy-core"}}]}
    an = plan.analyze(wf, "w.json", str(comfy), resolver=N.Resolver(str(comfy), fetch=fetch))
    assert [p["repo"] for p in an["packs"]] == ["https://github.com/me/Repo"] and asked == []
    wf["nodes"] = wf["nodes"][1:]
    rs = N.Resolver(str(comfy), fetch=fetch)
    assert plan.analyze(wf, "w.json", str(comfy), resolver=rs)["packs"] == [] and asked == [] and rs._local is None


def test_models_and_packs_are_looked_up_at_the_same_time(comfy):
    hub_asked, registry_asked = threading.Event(), threading.Event()

    def met(what):
        hub_asked.set()
        assert registry_asked.wait(WAIT)

    def fetch(url, *a, **k):
        if "api.comfy.org" in url:
            registry_asked.set()
            assert hub_asked.wait(WAIT)
        return None
    wf = pack_nodes(1)
    wf["nodes"].append({"id": 50, "type": "LoraLoader", "widgets_values": [NAME]})
    an = plan.analyze(wf, "w.json", str(comfy), finder=M.CandidateFinder(Hub(HITS, met), fetch=nothing),
                      resolver=N.Resolver(str(comfy), fetch=fetch))
    assert an["models"][0]["error"] is None and len(an["models"][0]["candidates"]) == 5
    assert "T0" in an["warnings"][0]


def test_an_error_while_the_packs_are_resolved_still_reaches_the_page(comfy):
    def git(path):
        raise RuntimeError("git fell over")
    with pytest.raises(RuntimeError, match="fell over"):
        plan.analyze(pack_nodes(0), "w.json", str(comfy), resolver=N.Resolver(str(comfy), fetch=nothing, git=git))
