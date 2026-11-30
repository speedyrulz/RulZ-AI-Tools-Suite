"""Blind compare in the WebUI, without a browser: the pair builders, each run's default step, the opaque picture tokens
and the /rz-blind route."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import HTTPException  # noqa: E402

import webui  # noqa: E402
from rulztrainer import votes  # noqa: E402


def _img(root: Path, rel: str) -> dict:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\xff\xd8x")
    return {"file": rel}


def _run(root: Path, rid: str, label: str, steps, combined=None, kinds=(("face", 0), ("face", 1), ("body", 0))):
    imgs = []
    for s in steps:
        for kind, seed in kinds:
            imgs.append({"step": s, "kind": kind, "seed": seed, "racer": "", "face": 50.0 + s / 100,
                         "body": 40.0, "combined": 45.0, **_img(root, f"{rid}/{s}_{kind}_{seed}.jpg")})
    return {"id": rid, "label": label, "job": rid, "probe_images": imgs,
            "probes": {"combined": combined if combined is not None else []}}


def test_default_blind_step_is_the_best_snapped_to_a_step_with_images(tmp_path):
    rec = _run(tmp_path, "r", "R", [500, 1000, 1500], combined=[[250, 10.0], [750, 80.0], [1250, 30.0]])
    # best probe step 750: 500 and 1000 are as near, the lower wins
    assert webui.default_blind_step(rec) == 500
    rec["probes"]["combined"] = [[1100, 90.0], [500, 10.0]]
    assert webui.default_blind_step(rec) == 1000
    rec["probes"]["combined"] = [[1500, 90.0]]
    assert webui.default_blind_step(rec) == 1500


def test_default_blind_step_without_scores_or_images(tmp_path):
    rec = _run(tmp_path, "r", "R", [500, 1000])
    assert webui.default_blind_step(rec) == 1000  # no combined scores: the last step with images
    assert webui.default_blind_step({"id": "x", "probes": {"combined": [[1, 2.0]]}}) is None
    assert webui.blind_steps(rec) == [500, 1000]


def test_pairs_from_two_runs_share_kind_and_seed(tmp_path):
    a = _run(tmp_path, "ra", "Run A", [1000])
    b = _run(tmp_path, "rb", "Run B", [2000], kinds=(("face", 0), ("body", 0), ("body", 1)))
    pairs = webui.blind_pairs_from_history(a, 1000, b, 2000, root=tmp_path)
    assert [(p["prompt"], p["seed"]) for p in pairs] == [("body", 0), ("face", 0)]
    p = pairs[1]
    assert p["a"]["item"] == votes.probe_item("ra", 1000) and p["b"]["item"] == votes.probe_item("rb", 2000)
    assert p["a"]["label"] == "Run A step 1,000" and p["b"]["label"] == "Run B step 2,000"
    assert p["a"]["path"] == tmp_path / "ra" / "1000_face_0.jpg"
    assert p["a"]["scores"] == {"face": 60.0, "body": 40.0, "gold": None, "combined": 45.0}


def test_pairs_from_two_steps_of_one_run(tmp_path):
    r = _run(tmp_path, "r", "R", [500, 1000])
    pairs = webui.blind_pairs_from_history(r, 500, r, 1000, root=tmp_path)
    assert len(pairs) == 3
    assert {p["a"]["item"]["step"] for p in pairs} == {500} and {p["b"]["item"]["step"] for p in pairs} == {1000}
    assert webui.blind_pairs_from_history(r, 500, r, 500, root=tmp_path) == []  # the same picture twice


def test_pairs_skip_missing_files_and_missing_steps(tmp_path):
    a = _run(tmp_path, "ra", "A", [1000])
    b = _run(tmp_path, "rb", "B", [1000])
    (tmp_path / "rb" / "1000_face_1.jpg").unlink()
    pairs = webui.blind_pairs_from_history(a, 1000, b, 1000, root=tmp_path)
    assert [(p["prompt"], p["seed"]) for p in pairs] == [("body", 0), ("face", 0)]
    assert webui.blind_pairs_from_history(a, 1000, b, 999, root=tmp_path) == []


def test_pairs_prefer_the_winners_images_of_a_race(tmp_path):
    a = _run(tmp_path, "ra", "A", [1000], kinds=(("face", 0),))
    b = _run(tmp_path, "rb", "B", [1000], kinds=(("face", 0),))
    extra = {"step": 1000, "kind": "face", "seed": 0, "racer": "lora16", "face": 1.0, "body": 1.0, "combined": 1.0,
             **_img(tmp_path, "rb/racer.jpg")}
    b["probe_images"].insert(0, extra)
    pairs = webui.blind_pairs_from_history(a, 1000, b, 1000, root=tmp_path)
    assert len(pairs) == 1 and pairs[0]["b"]["path"].name == "1000_face_0.jpg"


def _test_folder(tmp_path):
    d = tmp_path / "_tests" / "t9"
    cells = []
    for c, s in (("c1", 0.8), ("c1", 1.0), ("c2", 1.0)):
        for prompt, seed in (("p one", 1), ("p one", 2), ("p two", 1)):
            if (c, s, prompt, seed) == ("c2", 1.0, "p one", 2):
                continue  # no picture for this one
            rel = f"images/{c}_{s}_{prompt.replace(' ', '_')}_{seed}.png"
            _img(d, rel)
            cells.append({"contestant": c, "strength": s, "prompt": prompt, "seed": seed, "image": rel,
                          "face": 60.0, "body": 50.0, "gold": 70.0, "combined": 55.0})
    results = {"contestants": [{"id": "c1", "label": "First LoRA"}, {"id": "c2", "label": "Second LoRA"}],
               "cells": cells}
    return d, results


def test_pairs_from_test_columns(tmp_path):
    d, results = _test_folder(tmp_path)
    a, b = {"contestant": "c1", "strength": 0.8}, {"contestant": "c2", "strength": 1.0}
    pairs = webui.blind_pairs_from_test(results, a, b, d)
    assert sorted((p["prompt"], p["seed"]) for p in pairs) == [("p one", 1), ("p two", 1)]  # the missing cell is out
    p = pairs[0]
    assert p["a"]["item"] == votes.test_item("t9", "c1", 0.8) and p["b"]["item"] == votes.test_item("t9", "c2", 1.0)
    assert p["a"]["label"] == "First LoRA at strength 0.80" and p["b"]["label"] == "Second LoRA at strength 1.00"
    assert p["a"]["path"].is_file() and p["a"]["scores"] == {"face": 60.0, "body": 50.0, "gold": 70.0, "combined": 55.0}
    # one LoRA at two strengths; the same column twice gives nothing
    assert len(webui.blind_pairs_from_test(results, a, {"contestant": "c1", "strength": 1.0}, d)) == 3
    assert webui.blind_pairs_from_test(results, a, a, d) == []


# ---- tokens

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_token_issue_and_lookup():
    t = webui.BlindTokens()
    tok = t.issue("a/b.png")
    assert len(tok) >= 20 and "b.png" not in tok and "/" not in tok
    assert t.lookup(tok) == Path("a/b.png")
    assert t.lookup("nope") is None
    assert t.issue("a/b.png") != tok  # a new token each time


def test_token_expiry_with_an_injected_clock():
    clock = Clock()
    t = webui.BlindTokens(ttl=7200, clock=clock)
    tok = t.issue("x.png")
    clock.now += 7199
    assert t.lookup(tok) == Path("x.png")
    clock.now += 2
    assert t.lookup(tok) is None
    assert len(t._items) == 0  # purged


def test_token_cap_drops_the_oldest():
    t = webui.BlindTokens(cap=3)
    toks = [t.issue(f"{i}.png") for i in range(5)]
    assert [t.lookup(x) for x in toks] == [None, None, Path("2.png"), Path("3.png"), Path("4.png")]


def test_the_defaults_are_two_hours_and_2000():
    t = webui.BlindTokens()
    assert (t.ttl, t.cap) == (7200, 2000)


def test_blind_url_has_no_path_in_it(tmp_path):
    p = tmp_path / "secret_run_name" / "face.png"
    p.parent.mkdir()
    p.write_bytes(b"x")
    url = webui.blind_url(p)
    assert url.startswith("/rz-blind/") and "secret" not in url and "face" not in url and "path=" not in url
    assert webui.BLIND_TOKENS.lookup(url.rsplit("/", 1)[1]) == p.resolve()


# ---- route

def test_route_serves_an_image_by_token(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"png")
    resp = webui._serve_blind(webui.BLIND_TOKENS.issue(p))
    assert Path(resp.path) == p


def test_route_refuses_an_unknown_token_and_non_images(tmp_path):
    with pytest.raises(HTTPException) as e:
        webui._serve_blind("not-a-token")
    assert e.value.status_code == 404
    txt = tmp_path / "secret.txt"
    txt.write_text("x", encoding="utf-8")
    with pytest.raises(HTTPException) as e:
        webui._serve_blind(webui.BLIND_TOKENS.issue(txt))
    assert e.value.status_code == 404
    with pytest.raises(HTTPException):  # an image token whose file is gone
        webui._serve_blind(webui.BLIND_TOKENS.issue(tmp_path / "gone.png"))
    with pytest.raises(HTTPException):  # the token is not a path
        webui._serve_blind(str(txt))
