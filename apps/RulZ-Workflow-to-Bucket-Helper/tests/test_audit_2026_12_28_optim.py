"""Optimization audit of 2026-12-28: the Hugging Face look-ups of a model run side by side with the same answer, the list of
ComfyUI-Manager is fetched once and never seen half read, and a second Analyze does not read the custom nodes again."""
import os
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from wf2bucket import models as M
from wf2bucket import nodes as N
from wf2bucket.parser import ModelRef

NAME = "big_style_model_v2_final.safetensors"
QUERIES = len(M.search_terms(NAME)) + len(M.search_terms(NAME)[:2]) * len(M.KNOWN_ORGS)
WAIT = 20   # seconds before a test gives up on another thread; nothing waits so long when all is well
NO_LOCAL = NS(find=lambda *a: None)


def nothing(*a, **k):
    return None


def test_the_lookups_of_one_model_run_side_by_side():
    # each group of look-ups goes on only when all of the group have begun
    searches, files = threading.Barrier(QUERIES), threading.Barrier(4)

    class Api:
        def list_models(self, **k):
            searches.wait(WAIT)
            return [NS(id=f"o/r{i}", downloads=i, gated=False, siblings=[NS(rfilename=NAME)]) for i in range(4)]

        def get_paths_info(self, repo, paths, **k):
            files.wait(WAIT)
            return [NS(size=5, lfs=None, xet_hash="h")]

    out = M.find_all(M.CandidateFinder(Api(), fetch=nothing), [ModelRef(NAME, "loras", "loader")], NO_LOCAL)
    assert QUERIES >= 5
    assert [(c["repo"], c["size"]) for c in out[0]["candidates"]] == [("o/r3", 5), ("o/r2", 5), ("o/r1", 5), ("o/r0", 5)]


def test_the_answers_are_put_together_in_the_order_of_the_questions():
    """The last question is answered first, repositories come back with other numbers, one search and one file fail."""
    class Api:
        def __init__(self, backwards):
            self.asked, self.lock = 0, threading.Lock()
            self.answered = [threading.Event() for _ in range(QUERIES + 1)]
            self.answered[QUERIES].set()
            self.backwards = backwards

        def list_models(self, **k):
            terms = M.search_terms(NAME)
            i = terms.index(k["search"]) + (len(terms) if "author" in k else 0)
            if self.backwards:
                self.answered[i + 1].wait(WAIT)
                self.answered[i].set()
            if i == 1:
                raise OSError("no answer")
            return [NS(id=f"o/{r}", downloads=10 * i + r % 3, gated=i % 2 == 0, siblings=[NS(rfilename=f"{r}/{NAME}"), NS(rfilename="x")])
                    for r in range(i, i + 6)]

        def get_paths_info(self, repo, paths, **k):
            if repo == "o/3":
                raise OSError("gated")
            return [] if repo == "o/4" else [NS(size=int(repo[2:]), lfs=NS(sha256="ab"), xet_hash=None)]

    ref = ModelRef(NAME, "loras", "loader")
    one_by_one = M.CandidateFinder(Api(backwards=False), fetch=nothing).find(ref, None)
    finder = M.CandidateFinder(Api(backwards=True), fetch=nothing)
    assert M.find_all(finder, [ref], NO_LOCAL)[0] == {"local_path": None, "local_size": None, "candidates": one_by_one, "error": None}
    assert len(one_by_one) > 5
    assert finder.find(ModelRef(NAME, "vae", "loader"), None) == one_by_one   # the pool is closed; the finder still works


def test_the_manager_list_is_fetched_once_and_never_seen_half_read():
    names = [f"model_{i}.safetensors" for i in range(8)]
    fetched, second = [], threading.Event()

    class Slow(list):
        """The list, read so slowly that another thread would come by."""
        def __iter__(self):
            for m in super().__iter__():
                yield m
                second.wait(0.05)

    def fetch(url, *a):
        fetched.append(url)
        if len(fetched) > 1:
            second.set()
        second.wait(0.5)
        return {"models": Slow({"filename": n, "url": f"https://huggingface.co/o/r/resolve/main/{n}"} for n in names)}

    api = NS(list_models=lambda **k: [], repo_info=lambda *a, **k: NS(downloads=1, gated=False),
             get_paths_info=lambda *a, **k: [NS(size=5, lfs=None, xet_hash=None)])
    out = M.find_all(M.CandidateFinder(api, fetch=fetch), [ModelRef(n, "loras", "loader") for n in names], NO_LOCAL)
    assert fetched == [M.MANAGER_MODELS_URL]
    assert [[c["source"] for c in o["candidates"]] for o in out] == [["manager"]] * len(names)


@pytest.mark.parametrize("data", [None, [], {"models": None}, {"other": 1},
                                  {"models": ["odd", {"filename": NAME}, {"filename": [NAME], "url": "u"}, {"filename": NAME, "url": 1},
                                              {"filename": NAME, "url": "https://huggingface.co/o/r/resolve/main/x"}, None]}])
def test_an_odd_manager_list_stops_no_model(data):
    finder = M.CandidateFinder(NS(list_models=lambda **k: []), fetch=lambda *a: data)
    urls = [finder._manager_urls(NAME) for _ in range(2)]
    assert urls == [["https://huggingface.co/o/r/resolve/main/x"] if isinstance(data, dict) and data.get("models") else []] * 2


def test_a_second_scan_reads_only_new_and_changed_files(comfy, monkeypatch):
    read = []
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (read.append(self.name), read_text(self, *a, **k))[1])
    packs = comfy / "custom_nodes"

    def scan():
        read.clear()
        return N.scan_local_packs(str(comfy)), sorted(read)

    assert scan() == ({"GitNode": "ComfyUI-GitPack", "LonelyNode": "LonelyPack"}, ["__init__.py", "__init__.py", "a.py"])
    assert scan() == ({"GitNode": "ComfyUI-GitPack", "LonelyNode": "LonelyPack"}, [])

    (packs / "LonelyPack" / "sub" / "a.py").write_text('NODE_CLASS_MAPPINGS = {"SubNode": 1}\n')
    (packs / "LonelyPack" / "new.py").write_text('NODE_CLASS_MAPPINGS = {"NewNode": 1}\n')
    (packs / "ComfyUI-GitPack" / "__init__.py").unlink()
    changed = {"LonelyNode": "LonelyPack", "SubNode": "LonelyPack", "NewNode": "LonelyPack"}
    assert scan() == (changed, ["a.py", "new.py"])
    assert scan() == (changed, [])
    # a file of the same size with another time counts as changed
    (packs / "LonelyPack" / "new.py").write_text('NODE_CLASS_MAPPINGS = {"NowNode": 1}\n')
    os.utime(packs / "LonelyPack" / "new.py", (1_600_000_000, 1_600_000_000))
    assert scan() == ({"LonelyNode": "LonelyPack", "SubNode": "LonelyPack", "NowNode": "LonelyPack"}, ["new.py"])
    # what is gone is not kept
    assert sorted(Path(p).name for p in N._SCANNED[str(packs)]) == ["__init__.py", "a.py", "new.py"]


def test_a_new_analysis_uses_the_scan_of_the_one_before(comfy, monkeypatch):
    N.Resolver(str(comfy)).local_index()
    monkeypatch.setattr(N, "_mapping_keys", lambda text: pytest.fail("a file was parsed again"))
    assert N.Resolver(str(comfy)).local_index() == {"GitNode": "ComfyUI-GitPack", "LonelyNode": "LonelyPack"}
