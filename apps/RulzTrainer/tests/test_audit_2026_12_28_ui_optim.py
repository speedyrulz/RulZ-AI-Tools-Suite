"""Work the WebUI did more often than it had to, with the answers unchanged: whole pictures sent for small tiles and
sent again at every visit, every picture of a dataset named (and paired with its control picture) for one page of 24,
classic pages without a browser kept without limit. And the helpers that had several copies: one reader of a maps
folder, one check of a request's body. Counted, never timed."""
import importlib
import io
import json
import os
import pathlib
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from test_app_datasets import World, anna, img  # noqa: E402
from test_test_routes import isolated_home, world  # noqa: E402, F401  (fixtures: the demo's runs and LoRA tests)

from rulztrainer import trainmaps  # noqa: E402
from rulztrainer.app import datasets, runview  # noqa: E402
from rulztrainer.app.security import ApiError  # noqa: E402

ENV = {**{k: v for k, v in os.environ.items() if k not in ("RULZ_TAILSCALE", "PYTEST_CURRENT_TEST")},
       "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}


def child(tmp_path, script: str, **env) -> dict:
    """What a script in a process of its own printed after "RESULT "."""
    f = tmp_path / "child.py"
    f.write_text(f"ROOT = {str(ROOT)!r}\n" + script, encoding="utf-8")
    done = subprocess.run([sys.executable, str(f)], cwd=str(tmp_path), capture_output=True, text=True, timeout=600,
                          env={**ENV, **env}, encoding="utf-8", errors="replace")
    line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(line[len("RESULT "):])


# ---------------------------------------------------------------- pictures: a small copy for a grid, kept by the browser


def big(path: Path, size=(1200, 900), mode="RGB", **save) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.linear_gradient("L").resize(size).convert(mode)
    if mode == "RGBA":
        im.putalpha(Image.linear_gradient("L").resize(size))
    im.save(path, **save)
    return path


@pytest.fixture
def run(world):  # noqa: F811
    folder = Path(world.info["runs"]["finished"]["folder"])
    return SimpleNamespace(folder=folder, url=f"/api/v1/runs/{world.a}/files/samples", client=world.client)


def opened(r) -> Image.Image:
    return Image.open(io.BytesIO(r.content))


def test_a_grid_gets_a_small_copy_of_a_large_picture(run):
    src = big(run.folder / "samples" / "big.png")
    r = run.client.get(f"{run.url}/big.png?w=640")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert opened(r).size == (640, 480)
    assert [p.suffix for p in (run.folder / ".rulz_cache" / "thumbs").iterdir()] == [".jpg"]
    whole = run.client.get(f"{run.url}/big.png")
    assert whole.content == src.read_bytes() and whole.headers["content-type"] == "image/png"
    big(src, (900, 1200))  # the run wrote the picture again: its copy is made again
    os.utime(src, (1_700_000_000, 1_700_000_000))
    assert opened(run.client.get(f"{run.url}/big.png?w=640")).size == (480, 640)


def test_the_file_itself_is_sent_when_there_is_no_small_copy(run):
    samples = run.folder / "samples"
    frames = [Image.new("RGB", (900, 700), c) for c in ("red", "blue")]
    frames[0].save(samples / "clip.webp", save_all=True, append_images=frames[1:], duration=100)
    big(samples / "small.png", (600, 400))
    big(samples / "see-through.png", mode="RGBA")
    big(samples / "big.png")
    (samples / "broken.png").write_bytes(b"not a picture")
    for name in ("clip.webp", "small.png", "see-through.png", "broken.png"):
        assert run.client.get(f"{run.url}/{name}?w=640").content == (samples / name).read_bytes(), name
    for w in (0, 1, 639, 4000, -640):  # (one size only: nobody can fill the disk with copies)
        assert run.client.get(f"{run.url}/big.png?w={w}").content == (samples / "big.png").read_bytes(), w
    assert not (run.folder / ".rulz_cache" / "thumbs").exists()


def test_a_test_picture_has_a_small_copy_too(world):  # noqa: F811
    tid = next(d.name for d in sorted((world.root / "output" / "_tests").iterdir()) if any(d.glob("images/*/*.png")))
    folder = world.root / "output" / "_tests" / tid
    pic = next(iter(sorted(folder.glob("images/*/*.png"))))
    big(pic)
    url = f"/api/v1/tests/pc/{tid}/img/{pic.relative_to(folder).as_posix()}"
    small = world.client.get(url + "?w=640")
    assert small.headers["content-type"] == "image/jpeg" and opened(small).size == (640, 480)
    assert len(list((folder / ".rulz_cache" / "thumbs").iterdir())) == 1
    assert world.client.get(url).content == pic.read_bytes()
    for r in (small, world.client.get(url)):
        assert r.headers["cache-control"] == "private, no-cache"


def test_the_browser_keeps_pictures_and_asks_whether_they_changed(run):
    src = big(run.folder / "samples" / "big.png")
    for url in (f"{run.url}/big.png", f"{run.url}/big.png?w=640"):
        first = run.client.get(url)
        assert first.headers["cache-control"] == "private, no-cache"
        again = run.client.get(url, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and again.content == b"" and again.headers["cache-control"] == "private, no-cache"
        big(src, (1000, 1000 + len(url)))
        new = run.client.get(url, headers={"If-None-Match": first.headers["etag"]})
        assert new.status_code == 200 and new.headers["etag"] != first.headers["etag"]


def test_other_run_files_are_still_never_kept(run):
    base = run.url.rsplit("/", 1)[0]
    (run.folder / "page.html").write_text("<b>x</b>", encoding="utf-8")
    for name in ("status.json", "train.log", "config.yaml", "page.html"):
        r = run.client.get(f"{base}/{name}")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store", name


def test_an_instance_keeps_the_copies_out_of_its_runs(run, tmp_path, monkeypatch):
    """Before an instance is deleted, every file in its runs' folders has to be on the PC (rulz_proof.py)."""
    monkeypatch.setattr(webui, "VAST_INSTANCE", 4242)
    monkeypatch.setattr(webui, "ROOT", tmp_path / "app")
    before = sorted(p for p in run.folder.rglob("*"))
    big(run.folder / "samples" / "big.png")
    r = run.client.get(f"{run.url}/big.png?w=640")
    assert opened(r).size == (640, 480)
    assert sorted(p for p in run.folder.rglob("*")) == sorted([*before, run.folder / "samples" / "big.png"])
    assert len(list((tmp_path / "app" / "output" / "_crops" / "thumbs").iterdir())) == 1


def test_a_grid_of_pictures_is_decoded_a_few_at_a_time(tmp_path, monkeypatch):
    entered = []

    class Gate:
        def __enter__(self):
            entered.append(1)

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(webui, "THUMBS_AT_ONCE", Gate())
    src = big(tmp_path / "a.png")
    one = webui.sample_thumb(src, tmp_path / "t", 640)
    assert webui.sample_thumb(src, tmp_path / "t", 640) == one and len(entered) == 1  # (a kept copy waits for nobody)
    assert webui.sample_thumb(src, tmp_path / "t") != one and len(entered) == 2  # (another size: another copy)


# ---------------------------------------------------------------- datasets: one page's work for one page


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return World(tmp_path, monkeypatch)


def counted(monkeypatch, owner, name: str) -> list:
    calls, real = [], getattr(owner, name)

    def fn(*a, **k):
        calls.append(a)
        return real(*a, **k)

    monkeypatch.setattr(owner, name, fn)
    return calls


def page(w, ident, offset=0, limit=3, **more) -> dict:
    query = "&".join(f"{k}={v}" for k, v in {"offset": offset, "limit": limit, **more}.items())
    return w.call("GET", f"/datasets/{ident}/pictures?{query}").json()


def dataset_of(w, n: int) -> Path:
    ds = anna(w)
    for i in range(n):
        img(ds / "more" / f"p{i:03}.png", f"caption {i}")
    return ds


def test_a_page_of_pictures_does_not_work_out_every_name(w, monkeypatch):
    ds = dataset_of(w, 40)
    ident = w.ident(ds)
    page(w, ident)
    named = counted(monkeypatch, datasets, "rel_name")
    slow = counted(monkeypatch, pathlib.PurePath, "relative_to")
    assert page(w, ident, 6)["matching"] == 43
    assert len(named) < 20 and len(slow) < 20  # (3 pictures of 43)
    found = page(w, ident, 0, 3, q="caption")  # a search reads every caption, but never through relative_to
    assert found["matching"] == 40 and len(slow) < 40
    del slow[:]
    w.call("GET", f"/datasets/{ident}/check")
    assert len(slow) < 40


def test_every_page_and_filter_gives_the_same_pictures(w):
    ds = dataset_of(w, 7)
    (ds / "more" / "p003.txt").unlink()
    ident = w.ident(ds)
    whole = page(w, ident, 0, 96)
    names = [p["name"] for p in whole["pictures"]]
    assert names == ["a.png", "b.png", *(f"more/p{i:03}.png" for i in range(7)), "sub/c.png"]
    assert (whole["total"], whole["matching"]) == (10, 10)
    for offset in (0, 3, 6, 9, 12):
        part = page(w, ident, offset)
        assert part["pictures"] == whole["pictures"][offset:offset + 3] and part["matching"] == 10
    bare = page(w, ident, 1, 1, show="no_caption")
    assert bare["matching"] == 2 and [p["name"] for p in bare["pictures"]] == ["more/p003.png"]
    hit = page(w, ident, 0, 2, q="CAPTION")
    assert hit["matching"] == 6 and [p["name"] for p in hit["pictures"]] == names[2:4]


def test_rel_name_answers_as_pathlib_does(tmp_path):
    folder = tmp_path / "set"
    pic = folder / "sub dir" / "ä.png"
    old = lambda p, d: Path(p).relative_to(d).as_posix()  # noqa: E731
    for d in (str(folder), folder, str(folder) + os.sep, str(folder) + "/", os.path.join(str(folder), ".")):
        assert datasets.rel_name(pic, d) == old(pic, d) == "sub dir/ä.png"
    assert datasets.rel_name(Path("sub") / "a.png", "") == "sub/a.png"
    top = Path(tmp_path.anchor)
    assert datasets.rel_name(top / "a.png", str(top)) == "a.png"
    for d in (str(tmp_path / "se"), str(tmp_path / "other")):  # (a neighbour whose name starts the same)
        with pytest.raises(ValueError):
            datasets.rel_name(pic, d)
    if os.name == "nt":
        assert datasets.rel_name(pic, str(folder).upper()) == "sub dir/ä.png"
        assert datasets.rel_name(pic, folder.as_posix()) == "sub dir/ä.png"


def pairs_the_old_way(root: Path, images: list, control: Path) -> dict:
    """dataset_edit_pairs' rule, spelled with pathlib."""
    have: dict = {}
    for ref in control.rglob("*"):
        if ref.suffix.lower() in webui.IMAGE_EXTS:
            rel = ref.relative_to(control)
            have.setdefault((rel.parent, rel.stem), []).append(ref)
    n = {p.relative_to(root).as_posix(): len(have.get((p.relative_to(root).parent, p.stem), [])) for p in images}
    return {"control_dir": control.name, "pairs": sum(v == 1 for v in n.values()), "total": len(images),
            "missing": [k for k, v in n.items() if not v], "duplicates": [k for k, v in n.items() if v > 1]}


def test_edit_pairs_are_the_same_without_a_pathlib_call_per_picture(tmp_path, monkeypatch):
    ds, rnd = tmp_path / "edit", random.Random(4)
    for i in range(60):
        where, name = Path(rnd.choice(["", "x", "x/y", "z.d"])), f"p{i}.v{i % 3}"
        img(ds / where / f"{name}.png")
        for ext in rnd.sample([".png", ".jpg", ".webp"], rnd.choice([0, 1, 1, 2])):
            img(ds / "control" / where / f"{name}{ext}")
    images = webui.list_dataset_images(str(ds), "control")
    want = pairs_the_old_way(ds, images, ds / "control")
    assert want["pairs"] and want["missing"] and want["duplicates"] and want["total"] == 60
    assert webui.dataset_edit_pairs(str(ds), "control") == want
    slow = counted(monkeypatch, pathlib.PurePath, "relative_to")
    assert webui.dataset_edit_pairs(str(ds), "control", images) == want
    assert not [a for a in slow if a[0].name.startswith("p")]


def edit_set(w) -> tuple[Path, str, list]:
    ds = anna(w)
    img(ds / "control" / "a.png")
    w.change({"datasets": [{"path": str(ds), "control_dir": "control"}]})
    return ds, w.ident(ds)


def test_the_pairs_are_worked_out_once_until_a_file_changes(w, monkeypatch):
    ds, ident = edit_set(w)
    calls = counted(monkeypatch, w.svc().api, "edit_pairs")
    seen = [page(w, ident, o, 1)["pairs"] for o in (0, 1, 2, 0)]
    assert len(calls) == 1 and seen == [{"control_dir": "control", "missing": ["b.png", "sub/c.png"], "duplicates": []}] * 4
    img(ds / "control" / "b.png")  # only the control folder changed: the pictures of the dataset are the same
    assert page(w, ident)["pairs"]["missing"] == ["sub/c.png"] and len(calls) == 2
    img(ds / "control" / "b.jpg")
    assert page(w, ident)["pairs"]["duplicates"] == ["b.png"]
    (ds / "control" / "b.jpg").unlink()
    (ds / "sub" / "c.png").unlink()
    assert page(w, ident)["pairs"] == {"control_dir": "control", "missing": [], "duplicates": []}
    assert len(calls) == 4 and page(w, ident)["pairs"]["missing"] == [] and len(calls) == 4


def test_a_folder_that_cannot_be_stamped_gets_no_kept_pairs(w, monkeypatch):
    """_folder_stamp is None while a subfolder cannot be read: whether the kept pairs still hold is unknown then."""
    ds, ident = edit_set(w)
    assert page(w, ident)["pairs"]["missing"] == ["b.png", "sub/c.png"]
    monkeypatch.setattr(w.svc().api, "folder_stamp", lambda folder: None)
    img(ds / "control" / "b.png")
    assert page(w, ident)["pairs"]["missing"] == ["sub/c.png"]


def test_the_kept_pairs_are_never_shared(w):
    ds, ident = edit_set(w)
    svc = w.svc()
    entry = svc.resolve(ident)
    imgs = svc._media_of(entry, "control")[0]
    svc._pairs_of(entry, "control", imgs)["missing"].clear()
    svc._pairs_of(entry, "control", imgs)["missing"].append("x")
    assert svc._pairs_of(entry, "control", imgs)["missing"] == ["b.png", "sub/c.png"]
    # pictures that are not the kept ones (a folder that changed in between) are paired for this request alone
    assert svc._pairs_of(entry, "control", imgs[:2])["missing"] == ["b.png"]
    assert svc._pairs_of(entry, "control", imgs)["missing"] == ["b.png", "sub/c.png"]


# ---------------------------------------------------------------- the classic page: few pages without a browser

PAGES = r'''
import asyncio, json, sys
sys.path.insert(0, ROOT)
import webui
from nicegui import Client, ui
from nicegui.testing.user_simulation import user_simulation

async def main():
    out, errors = {}, []
    async with user_simulation(root=lambda: ui.label("root")) as user:
        from nicegui import app
        app.on_exception(lambda e: errors.append(repr(e)))

        @ui.page("/classic", reconnect_timeout=webui.PAGE_KEEP_SECONDS)
        def index():
            webui.keep_few_pages(ui.context.client)
            ui.label("page")

        def leave(c):
            for sid in list(c._socket_to_document_id):
                c.handle_disconnect(sid)

        async def load():
            await user.open("/classic")
            return user.client

        pages = []
        for _ in range(8):  # opened and closed (or loaded again) one after the other
            pages.append(await load())
            leave(pages[-1])
        out["closed"] = [p.is_deleted for p in pages]
        out["waiting"] = [sum(not t.done() for t in p._delete_tasks.values()) for p in pages[-3:]]
        # every tab lost the server for a moment: all of them come back, none is loaded again
        more = [await load() for _ in range(4)]
        alive = [p for p in [*pages, *more] if not p.is_deleted]
        for p in more:
            leave(p)
        for n, p in enumerate(more):
            await p.handle_handshake(f"test-again-{n}", p._pinned_tab_id, None, "again", None)
        out["back"] = [p.is_deleted for p in alive]
        # a page whose browser has not connected yet, and the ones that are open, are never let go
        response = await user.http_client.get("/classic")
        new = [c for c in Client.instances.values() if c not in alive and c.page.path == "/classic"]
        await load()
        out["connecting"] = [response.status_code, len(new), new[0].is_deleted]
        out["open"] = [p.is_deleted for p in more]
        # NiceGUI 3 calls an open page unconnected when its old connection ends after its browser is back already
        back = more[0]
        await back.handle_handshake("test-twice", back._pinned_tab_id, None, "again", None)
        back.handle_disconnect("test-again-0")
        back.tab_id = None
        for _ in range(webui.PAGES_KEPT + 2):
            leave(await load())
        out["back early"] = back.is_deleted
    out["errors"] = errors
    print("RESULT " + json.dumps(out))

asyncio.run(main())
'''


def test_few_classic_pages_without_a_browser_are_kept(tmp_path):
    out = child(tmp_path, PAGES, PYTEST_CURRENT_TEST="pages (call)", NICEGUI_STORAGE_PATH=str(tmp_path / "nicegui"))
    # (the last one is only let go of when the next page has its browser: 1 + PAGES_KEPT)
    assert out["closed"] == [True] * 4 + [False] * 4 and out["waiting"] == [1, 1, 1], out
    assert out["back"] == [False] * len(out["back"]) and out["open"] == [False] * 4
    assert out["connecting"] == [200, 1, False] and out["back early"] is False and out["errors"] == []


# ---------------------------------------------------------------- one reader of a maps folder


def maps_folder(tmp_path) -> Path:
    d = tmp_path / trainmaps.DIRNAME
    d.mkdir()
    (d / "probes.json").write_text(json.dumps({"probes": [{"id": "0"}], "sigma_labels": {"0.5": "mid"}}), encoding="utf-8")
    lines = ['{"step": 5, "epoch": 1, "maps": {"0": {}}, "bleed": 0.25}', "[1, 2]", "null", '{"step": "x"}',
             '{"step": null}', "", '{"step": 2, "maps": {"0": {"a": 1.5}}}', '{"step": 5, "epoch": 2}', '{"step": 7, "ma']
    (d / "maps.jsonl").write_text("\n".join(lines), encoding="utf-8")
    return d


def test_every_page_reads_a_maps_folder_the_same_way(tmp_path):
    d = maps_folder(tmp_path)
    want = {"probes": [{"id": "0"}], "sigmas": [0.25, 0.5, 0.75], "words": [], "sigma_labels": {"0.5": "mid"},
            "captures": [{"step": 2, "epoch": None, "maps": {"0": {"a": 1.5}}, "bleed": None},
                         {"step": 5, "epoch": 2, "maps": {}, "bleed": None}]}
    assert runview._read_maps(d) == want  # (never with the folder's path: this one goes to the browser)
    assert trainmaps.read(tmp_path) == trainmaps.read_dir(str(d)) == webui.read_maps_dir(d) == {**want, "dir": str(d)}
    for read in (trainmaps.read, trainmaps.read_dir, webui.read_maps_dir, runview._read_maps):
        assert read(tmp_path / "none") is None
    (d / "maps.jsonl").unlink()
    assert trainmaps.read(tmp_path)["captures"] == []


# ---------------------------------------------------------------- the helpers the routes share


@pytest.mark.parametrize("module, names", [
    ("blind", "as_dict"), ("cardroutes", "as_dict"), ("compareroutes", "as_dict need_confirm"),
    ("fleetroutes", "as_dict"), ("intruderroutes", "as_dict need_confirm"), ("runroutes", "as_dict"),
    ("scoreroutes", "as_dict"), ("sendroutes", "as_dict"), ("testroutes", "as_dict need_confirm"),
    ("vastroutes", "as_dict need_confirm")])
def test_the_routes_check_a_body_with_one_function(module, names):
    from rulztrainer.app import common

    m = importlib.import_module(f"rulztrainer.app.{module}")
    assert all(getattr(m, n) is getattr(common, n) for n in names.split())


def test_the_shared_helpers_answer_as_the_copies_did():
    from rulztrainer.app import common, compareroutes, fleetroutes, remoterun, runactions, runlist, testroutes

    body = {"confirm": True}
    assert common.as_dict(body) is body and common.need_confirm(body, "go") is None
    for bad in (None, [], "x", 1):
        with pytest.raises(ApiError) as e:
            common.as_dict(bad)
        assert (e.value.status, e.value.code, e.value.message) == (400, "bad_request", "The body must be a JSON object.")
    for bad in ({}, {"confirm": 1}, {"confirm": "true"}):
        with pytest.raises(ApiError) as e:
            common.need_confirm(bad, "start it")
        assert (e.value.status, e.value.code, e.value.message) == (400, "bad_request", 'Send {"confirm": true} to start it.')
    huge = 10 ** 400
    for fn in (remoterun._num, runlist._num, fleetroutes.number_or_none):
        assert [fn(v) for v in (3, 2.5, True, "3", None, float("nan"), float("inf"), huge)] == [3, 2.5] + [None] * 6
        assert type(fn(3)) is int
    for fn in (testroutes._num, compareroutes._num):
        assert [fn(v) for v in (3, 2.5, True, "3", None, float("nan"), huge)] == [3.0, 2.5] + [None] * 5
        assert type(fn(3)) is float
    clock = [0.0]
    for store, plan in ((fleetroutes.Plans(cap=2, keep_for=10, clock=lambda: clock[0]), ([{"id": "a", "job": "j"}], [])),
                        (runactions.FleetPlans(cap=2, keep_for=10, clock=lambda: clock[0]), ([], [{"run": "r"}]))):
        ids = [store.put(*plan) for _ in range(3)]
        assert store.get(ids[0][0]) is None and store.get(None) is None and store.get(["x"]) is None
        kept = store.get(ids[2][0])
        assert kept["hash"] == ids[2][1] and kept["at"] == clock[0] and list(plan) == list(kept.values())[:2]
        store.drop(ids[2][0])
        assert store.get(ids[2][0]) is None and store.get(ids[1][0]) is not None
        clock[0] += 11
        assert store.get(ids[1][0]) is None


def test_names_without_a_use_are_gone(world):  # noqa: F811
    from rulztrainer import vastui
    from rulztrainer.app import rules

    assert not hasattr(rules, "FORM_FAMILY_KEYS")
    assert [n for n in ("CREATE_URL", "BEFORE_QUEUE") if hasattr(vastui, n)] == []
    assert [n for n in ("score_keys", "soup_run_keys") if hasattr(world.ui, n)] == []
