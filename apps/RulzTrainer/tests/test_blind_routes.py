"""Phase 4, release 4b: Blind compare and Your votes on the new UI (rulztrainer/app/blind.py). The sessions, the side flip
kept on the server, the opaque picture tokens, the vote mapping (and that it writes the very records the classic page
writes), the votes summary and Forget all votes, on the fake runs of scripts/demo_runs.py in a temporary folder."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import demo_runs  # noqa: E402

from rulztrainer import votes  # noqa: E402
from rulztrainer.app import api, blind, blindpairs, live, runs, security  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, queue_every=0.05, run_status_every=0.05,
                                      run_log_every=0.05, run_images_every=0.05, gpus_every=0.05, current_every=0.05,
                                      machine_every=0.5, ping_every=0.2))
    client = TestClient(app, base_url=BASE, client=HERE)
    w = SimpleNamespace(info=info, ui=ui, client=client, hist=root / "history", tmp=tmp_path,
                        head={security.TOKEN_HEADER: ui.tokens.issue()})
    w.a = w_id(info, "finished")  # Elena: probes every 100 steps
    w.b = w_id(info, "finished_b")  # Mia: probes every 50 steps
    return w


def w_id(info, name):
    r = info["runs"][name]
    return r.get("id") or runs.local_id(r["folder"])


def post(w, path, body=None):
    return w.client.post("/api/v1" + path, json=body if body is not None else {}, headers=w.head)


def start(w, x=None, y=None, sx=100, sy=100):
    return post(w, "/compare/blind", {"x": {"run": x or w.a, "step": sx}, "y": {"run": y or w.b, "step": sy}})


def flips(monkeypatch, *values):
    it = iter(values)
    monkeypatch.setattr(blind, "coin", lambda: next(it, False))


def votes_file(w):
    return votes.load(w.hist)


def bytes_of(w, url):
    r = w.client.get(url)
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/")
    return r.content


# ---- the chooser's data

def test_options_list_the_steps_with_kept_pictures_and_refuse_a_run_without_a_record(world):
    local = w_id(world.info, "local")
    body = world.client.get("/api/v1/compare/blind/options", params={"runs": ",".join([world.a, world.b, local])}).json()
    a, b, loc = body["runs"]
    assert a["ok"] and {100, 200, 300} <= set(a["steps"]) and a["default"] in a["steps"]
    assert b["ok"] and {50, 100, 150, 200, 250, 300, 350, 400} <= set(b["steps"])
    assert not loc["ok"] and loc["steps"] == [] and loc["note"] == blind.NO_RECORD
    assert world.client.get("/api/v1/compare/blind/options").status_code == 400


# ---- a session

def test_a_session_gives_the_pairs_one_at_a_time_with_nothing_that_names_a_run(world, monkeypatch):
    flips(monkeypatch, False, True, False)
    r = start(world)
    assert r.status_code == 200
    s = r.json()
    assert set(s) >= {"session", "total", "index", "pair", "counts"} and s["index"] == 0 and s["total"] == 2
    assert set(s["pair"]) == {"id", "label", "x_img", "y_img"}
    text = json.dumps(s)
    for secret in ("elena", "mia", "Finished", "history", str(world.tmp), "flip", "step000100", ".jpg", ".png"):
        assert secret not in text, secret
    assert s["pair"]["label"] in ("Body probe, seed 1", "Face probe, seed 1")
    for key in ("x_img", "y_img"):
        assert s["pair"][key].startswith("/api/v1/compare/blind/img/")
        token = s["pair"][key].rsplit("/", 1)[1]
        assert len(token) >= 24 and "/" not in token and "." not in token
    assert s["pair"]["x_img"] != s["pair"]["y_img"]
    # the picture comes by its token
    assert len(bytes_of(world, s["pair"]["x_img"])) > 100
    assert world.client.get("/api/v1/compare/blind/img/not-a-token").status_code == 404


def test_the_state_route_gives_the_same_current_pair_again(world):
    s = start(world).json()
    again = world.client.get(f"/api/v1/compare/blind/{s['session']}").json()
    assert again["pair"] == s["pair"] and again["total"] == s["total"] and again["index"] == 0


def test_x_and_y_show_the_sides_you_chose_and_the_flip_swaps_them(world, monkeypatch):
    flips(monkeypatch, False, False, True, True)  # (two pairs a session)
    for flipped in (False, True):
        s = start(world).json()
        pair = world.ui.blind.get(s["session"]).pairs[0]
        assert pair.flip is flipped
        x_bytes, y_bytes = bytes_of(world, s["pair"]["x_img"]), bytes_of(world, s["pair"]["y_img"])
        first = (world.hist / pair.a["rel"]).read_bytes()  # the first side you named: X-run at its step
        second = (world.hist / pair.b["rel"]).read_bytes()
        assert first != second
        assert (x_bytes, y_bytes) == ((second, first) if flipped else (first, second))


def test_the_same_run_at_the_same_step_is_refused_and_one_run_at_two_steps_is_allowed(world):
    r = start(world, x=world.a, y=world.a, sx=100, sy=100)
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    r = start(world, x=world.a, y=world.a, sx=100, sy=200)
    assert r.status_code == 200 and r.json()["total"] == 2


def test_no_pairs_in_common_is_a_409_with_its_message(world):
    r = start(world, sx=150, sy=100)  # Elena has no pictures at 150
    assert r.status_code == 409 and r.json() == {"error": "no_pairs", "message": blind.NO_PAIRS}


def test_a_run_without_a_record_is_refused_with_its_note(world):
    r = start(world, y=w_id(world.info, "local"))
    assert r.status_code == 409 and r.json()["error"] == "no_record" and r.json()["message"] == blind.NO_RECORD
    assert start(world, y="history:nope").status_code == 404
    assert post(world, "/compare/blind", {"x": {"run": world.a}, "y": {"run": world.b, "step": 1}}).status_code == 400
    assert post(world, "/compare/blind", {"x": {"run": world.a, "step": True}, "y": {"run": world.b, "step": 1}}
                ).status_code == 400
    assert post(world, "/compare/blind", []).status_code == 400


def test_a_post_needs_the_page_token(world):
    r = world.client.post("/api/v1/compare/blind", json={})
    assert r.status_code == 401


# ---- voting

def test_a_vote_is_mapped_through_the_flip_to_the_side_you_chose(world, monkeypatch):
    for flipped in (False, True):
        flips(monkeypatch, *([flipped] * 4))
        for choice in ("x", "y"):
            s = start(world).json()
            pair = world.ui.blind.get(s["session"]).pairs[0]
            before = len(votes_file(world))
            r = post(world, f"/compare/blind/{s['session']}/vote", {"pair": s["pair"]["id"], "choice": choice})
            assert r.status_code == 200
            v = votes_file(world)[-1]
            assert len(votes_file(world)) == before + 1
            # X shows the first side unless flipped; the vote names the side whose picture you chose
            first_side = (choice == "x") != flipped
            assert v["winner"] == ("a" if first_side else "b"), (flipped, choice)
            assert v["a"] == pair.a["item"] and v["b"] == pair.b["item"]
            assert v["blind"] is True and v["probe"] == pair.prompt and v["seed"] == pair.seed
            assert v["scores"]["a"] and v["scores"]["b"]


def test_same_is_a_tie_and_both_bad_is_bad_and_skip_records_nothing(world, monkeypatch):
    flips(monkeypatch, False, False)
    s = start(world).json()
    sid = s["session"]
    r1 = post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "same"}).json()
    assert votes_file(world)[-1]["winner"] == "tie"
    assert set(r1["names"]) == {"x", "y"} and r1["names"]["x"].startswith("Finished with probes step")
    assert r1["pair"]["id"] == "p2" and r1["index"] == 1 and r1["done"] is False
    r2 = post(world, f"/compare/blind/{sid}/vote", {"pair": "p2", "choice": "bad"}).json()
    assert votes_file(world)[-1]["winner"] == "bad" and len(votes_file(world)) == 2
    assert r2["done"] is True and r2["pair"] is None and r2["counts"] == {"x": 0, "y": 0, "same": 1, "bad": 1, "skip": 0}
    s = start(world).json()
    r = post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p1", "choice": "skip"}).json()
    assert len(votes_file(world)) == 2 and r["names"] is None and r["voted"] is False and r["counts"]["skip"] == 1
    done = world.client.get(f"/api/v1/compare/blind/{s['session']}")
    assert done.status_code == 200 and done.json()["done"] is False
    post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p2", "choice": "skip"})
    done = world.client.get(f"/api/v1/compare/blind/{s['session']}").json()
    assert done["done"] is True and done["counts"]["skip"] == 2 and done["pair"] is None


def test_a_revealed_pair_is_recorded_as_not_blind_even_though_names_may_be_hidden_again(world):
    s = start(world).json()
    sid = s["session"]
    names = post(world, f"/compare/blind/{sid}/reveal", {"pair": "p1"}).json()
    assert names["x"].endswith("step 100") and names["y"].endswith("step 100") and names["x"] != names["y"]
    # a lost reply: the state says the pair was revealed, with its names
    state = world.client.get(f"/api/v1/compare/blind/{sid}").json()
    assert state["revealed"] is True and state["names"] == names
    post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "x"})
    assert votes_file(world)[-1]["blind"] is False
    post(world, f"/compare/blind/{sid}/vote", {"pair": "p2", "choice": "y"})  # not revealed: blind
    assert votes_file(world)[-1]["blind"] is True
    # an unblind vote is not counted in the tally
    tally = votes.tally(votes_file(world))
    assert sum(t["wins"] + t["losses"] for t in tally.values()) == 2  # only the blind vote: one win, one loss
    assert post(world, f"/compare/blind/{sid}/reveal", {"pair": "p1"}).status_code == 409  # not the current pair


def test_a_retry_of_the_answer_just_given_is_answered_again_and_records_once(world):
    s = start(world).json()
    sid = s["session"]
    first = post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "x"})
    again = post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "x"})
    assert again.status_code == 200 and again.json() == first.json()
    assert len(votes_file(world)) == 1
    other = post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "y"})  # another answer for p1
    assert other.status_code == 409 and other.json()["error"] == "stale"
    assert other.json()["pair"]["id"] == "p2" and other.json()["index"] == 1  # the current pair, to resync
    assert len(votes_file(world)) == 1


def test_a_stale_or_unknown_pair_is_a_409_with_the_current_pair(world):
    s = start(world).json()
    sid = s["session"]
    r = post(world, f"/compare/blind/{sid}/vote", {"pair": "p2", "choice": "x"})  # not yet current
    assert r.status_code == 409 and r.json()["pair"] == s["pair"]
    r = post(world, f"/compare/blind/{sid}/vote", {"pair": "zzz", "choice": "x"})
    assert r.status_code == 409
    assert post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "maybe"}).status_code == 400
    assert votes_file(world) == []


def test_an_unknown_session_is_gone(world):
    for method, path, body in (("get", "/compare/blind/nope", None), ("post", "/compare/blind/nope/vote",
                                                                      {"pair": "p1", "choice": "x"}),
                               ("post", "/compare/blind/nope/reveal", {"pair": "p1"})):
        r = world.client.get("/api/v1" + path) if method == "get" else post(world, path, body)
        assert r.status_code == 404 and r.json()["error"] == "session_gone"


# ---- limits, expiry and pictures

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_session_expires_after_two_hours_without_use_and_its_pictures_with_it(world):
    clock = Clock()
    world.ui.blind.clock = clock
    s = start(world).json()
    sid, img = s["session"], s["pair"]["x_img"]
    clock.now += 7199
    assert world.client.get(img).status_code == 200  # a picture fetched counts as use
    clock.now += 7199
    assert world.client.get(f"/api/v1/compare/blind/{sid}").status_code == 200
    clock.now += 7201
    assert world.client.get(f"/api/v1/compare/blind/{sid}").status_code == 404
    assert world.client.get(img).status_code == 404
    assert post(world, f"/compare/blind/{sid}/vote", {"pair": "p1", "choice": "x"}).json()["error"] == "session_gone"


def test_at_most_twenty_sessions_the_oldest_is_dropped(world):
    clock = Clock()
    world.ui.blind.clock = clock
    first = start(world).json()
    others = []
    for _ in range(blind.SESSION_MAX - 1):
        clock.now += 1
        others.append(start(world).json()["session"])
    assert world.ui.blind.count() == 20
    assert world.client.get(f"/api/v1/compare/blind/{first['session']}").status_code == 200  # it is the newest now
    clock.now += 1
    newest = start(world).json()["session"]  # the 21st: the least recently used goes, which is others[0]
    assert world.ui.blind.count() == 20
    assert world.client.get(f"/api/v1/compare/blind/{others[0]}").status_code == 404
    assert world.client.get(f"/api/v1/compare/blind/{newest}").status_code == 200
    assert world.client.get(f"/api/v1/compare/blind/{first['session']}").status_code == 200


def test_a_file_name_that_leaves_the_history_folder_is_never_a_pair(world):
    outside = world.tmp / "outside.jpg"
    outside.write_bytes(b"\xff\xd8x")
    rec_a = copy.deepcopy(world.ui.resolver.resolve(world.a).record)
    rec_b = copy.deepcopy(world.ui.resolver.resolve(world.b).record)
    for e in rec_a["probe_images"]:
        e["file"] = "../../outside.jpg"
    with pytest.raises(blind.BlindError) as e:
        world.ui.blind.create(rec_a, 100, rec_b, 100)
    assert e.value.status == 409 and e.value.code == "no_pairs"
    # a name with a drive, a backslash or a device name is refused the same way
    for bad in ("C:/x.jpg", "a\\b.jpg", "NUL"):
        for e2 in rec_a["probe_images"]:
            e2["file"] = bad
        with pytest.raises(blind.BlindError):
            world.ui.blind.create(rec_a, 100, rec_b, 100)


def test_a_changed_history_folder_ends_the_session_and_serves_nothing(world, tmp_path):
    s = start(world).json()
    sid, img = s["session"], s["pair"]["x_img"]
    assert world.client.get(img).status_code == 200
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "x.jpg").write_bytes(b"\xff\xd8x")
    world.ui.blind.history_root = lambda: other  # the Previous Runs folder was changed mid-session
    r = world.client.get(img)  # the token is bound to the folder it was built from: nothing is served
    assert r.status_code == 404 and r.json()["error"] == "session_gone" and "folder was changed" in r.json()["message"]
    again = world.client.get(f"/api/v1/compare/blind/{sid}")
    assert again.status_code == 404 and again.json()["error"] == "session_gone"
    world.ui.blind.history_root = lambda: world.hist
    assert world.client.get(img).status_code == 404  # and the session stays ended
    # votes of a session in a changed folder are refused too, and nothing is written in either folder
    s2 = start(world).json()
    world.ui.blind.history_root = lambda: other
    r2 = post(world, f"/compare/blind/{s2['session']}/vote", {"pair": "p1", "choice": "x"})
    assert r2.status_code == 404 and r2.json()["error"] == "session_gone"
    assert votes_file(world) == [] and not (other / "_votes.json").exists()


def test_a_session_serves_the_file_of_the_folder_it_was_built_from(world, tmp_path):
    s = start(world).json()
    token = s["pair"]["x_img"].rsplit("/", 1)[1]
    sess = world.ui.blind._sessions[s["session"]]
    assert sess.root == world.hist
    # the same folder reached by another spelling is the same folder
    world.ui.blind.history_root = lambda: Path(str(world.hist) + "/.")
    assert world.client.get(f"/api/v1/compare/blind/img/{token}").status_code == 200


def test_ending_a_session_stops_its_pictures_and_is_safe_to_repeat(world):
    s = start(world).json()
    sid, img = s["session"], s["pair"]["x_img"]
    assert world.client.get(img).status_code == 200
    r = world.client.delete(f"/api/v1/compare/blind/{sid}", headers=world.head)
    assert r.status_code == 200 and r.json() == {"ended": True}
    assert world.client.get(img).status_code == 404
    assert world.client.get(f"/api/v1/compare/blind/{sid}").status_code == 404
    again = world.client.delete(f"/api/v1/compare/blind/{sid}", headers=world.head)
    assert again.status_code == 200 and again.json() == {"ended": False}
    assert world.client.delete(f"/api/v1/compare/blind/{sid}").status_code == 401  # a DELETE needs the page token


def test_the_picture_route_serves_nothing_but_a_live_sessions_pictures(world):
    s = start(world).json()
    sid = s["session"]
    token = s["pair"]["y_img"].rsplit("/", 1)[1]
    assert world.client.get(f"/api/v1/compare/blind/img/{token}").status_code == 200
    for bad in ("..%2F..%2Fx", "history", "history%3Afinished", "%2e%2e"):
        assert world.client.get(f"/api/v1/compare/blind/img/{bad}").status_code == 404
    world.ui.blind._drop(sid)
    assert world.client.get(f"/api/v1/compare/blind/img/{token}").status_code == 404


# ---- the same records as the classic page

def test_the_new_route_writes_the_very_vote_the_classic_page_writes(world, monkeypatch, tmp_path):
    import webui

    flips(monkeypatch, False, True)
    rec_x = world.ui.resolver.resolve(world.a).record
    rec_y = world.ui.resolver.resolve(world.b).record
    s = start(world, sx=200, sy=300).json()
    for choice in ("x", "y"):
        post(world, f"/compare/blind/{s['session']}/vote",
             {"pair": world.client.get(f"/api/v1/compare/blind/{s['session']}").json()["pair"]["id"], "choice": choice})
    new = votes_file(world)
    assert len(new) == 2
    # classic: the same two runs at the same steps, its builder, its record call, its winner mapping
    classic_root = tmp_path / "classic"
    classic_root.mkdir()
    pairs = webui.blind_pairs_from_history(rec_x, 200, rec_y, 300, root=world.hist)
    assert len(pairs) == 2
    for pair, flip, choice in zip(pairs, (False, True), ("x", "y")):
        slots = ("b", "a") if flip else ("a", "b")  # webui.open_blind_dialog's slots()
        winner = slots[0 if choice == "x" else 1]
        votes.record(pair["a"]["item"], pair["b"]["item"], pair["prompt"], pair["seed"], winner, True,
                     {"a": pair["a"].get("scores"), "b": pair["b"].get("scores")}, root=classic_root)
    old = votes.load(classic_root)
    assert len(old) == 2
    for n, o in zip(new, old):
        assert (n["a"], n["b"], n["probe"], n["seed"], n["winner"], n["blind"]) == \
               (o["a"], o["b"], o["probe"], o["seed"], o["winner"], o["blind"])
        assert n["scores"] == o["scores"]
        assert votes.comparison_key(n) == votes.comparison_key(o)
    # the record id has no `history:` prefix and the probe kind is a plain string, the seed as the entry has it
    assert new[0]["a"] == {"kind": "probe", "run": rec_x["id"], "step": 200} and "history:" not in json.dumps(new)
    assert isinstance(new[0]["probe"], str) and new[0]["seed"] == pairs[0]["seed"]


def test_the_two_pages_share_one_pair_builder():
    import webui

    assert webui.blind_pairs_from_history is blindpairs.blind_pairs_from_history
    assert webui.blind_steps is blindpairs.blind_steps and webui.default_blind_step is blindpairs.default_blind_step
    assert webui.vote_item_text is blind.vote_item_text


# ---- Your votes

def summary(w, runs_=None):
    params = {"runs": ",".join(runs_)} if runs_ else {}
    r = w.client.get("/api/v1/compare/votes", params=params)
    assert r.status_code == 200
    return r.json()


def test_the_summary_filters_to_the_compared_runs_and_shows_everything_with_no_runs(world, monkeypatch):
    flips(monkeypatch, False, False)
    s = start(world).json()
    post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p1", "choice": "x"})
    post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p2", "choice": "bad"})
    votes.record(votes.test_item("t1", "c1", 0.8), votes.test_item("t1", "c2", 1.0), "p one", 1, "a", True,
                 root=world.hist)  # a Test LoRAs vote
    everything = summary(world)
    assert everything["all"] is True and everything["total"] == 3 and everything["counted"] == 3
    assert any(r["item"].startswith("Test t1") and r["run"] is None for r in everything["rows"])
    mine = summary(world, [world.a])
    assert mine["all"] is False and mine["total"] == 3 and mine["counted"] == 2
    assert not any(r["item"].startswith("Test") for r in mine["rows"])
    elena = next(r for r in mine["rows"] if r["step"] == 100 and r["item"].startswith("Finished with probes"))
    assert elena["wins"] == 1 and elena["losses"] == 1 and elena["bad"] == 1 and elena["ties"] == 0
    assert elena["share"] == 0.5 and elena["share_text"] == "50%" and elena["run"] == world.a.split(":", 1)[1]
    assert len(mine["rows"]) == 1  # only the compared run's own rows, as the classic panel does
    both = summary(world, [world.a, world.b])
    mia = next(r for r in both["rows"] if r["item"].startswith("Finished, probes every 50"))
    assert (mia["wins"], mia["losses"], mia["bad"]) == (0, 2, 1)
    # a run with no votes, and an id with no record, show nothing
    assert summary(world, [w_id(world.info, "big")])["rows"] == []
    assert summary(world, [w_id(world.info, "local")])["rows"] == []
    assert summary(world, ["history:nope"])["rows"] == []
    assert mine["agreement"]["combined"]["n"] == 1 and mine["combined_sentence"].startswith("Combined agreed")
    assert mine["unreadable"] is None and mine["unblind"] == 0
    assert world.client.get("/api/v1/compare/votes", params={"runs": ",".join(f"history:r{i}" for i in range(13))}
                            ).status_code == 400


def test_forgetting_needs_a_confirm_and_says_how_many(world):
    s = start(world).json()
    post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p1", "choice": "same"})
    assert post(world, "/compare/votes/clear", {}).status_code == 400
    assert post(world, "/compare/votes/clear", {"confirm": "yes"}).status_code == 400
    assert len(votes_file(world)) == 1
    r = post(world, "/compare/votes/clear", {"confirm": True})
    assert r.status_code == 200 and r.json() == {"forgotten": 1, "kept": None} and votes_file(world) == []
    assert summary(world)["rows"] == []


def test_a_vote_is_refused_as_busy_when_the_lock_was_not_really_taken(world, monkeypatch):
    from rulztrainer import train_queue

    s = start(world).json()

    def no_lock(f):
        raise OSError("locked by another program")

    real_lock = train_queue._lock_file
    monkeypatch.setattr(train_queue, "_lock_file", no_lock)
    r = post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p1", "choice": "x"})
    assert r.status_code == 503 and r.json()["error"] == "votes_busy"
    assert r.json()["message"] == "Your votes file is busy; nothing was saved."
    assert votes_file(world) == []  # nothing was written
    cleared = post(world, "/compare/votes/clear", {"confirm": True})
    assert cleared.status_code == 503 and cleared.json()["error"] == "votes_busy"
    monkeypatch.setattr(train_queue, "_lock_file", real_lock)
    # the lock works again: the same pair can be voted (it was not consumed)
    ok = post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p1", "choice": "x"})
    assert ok.status_code == 200 and len(votes_file(world)) == 1


def test_an_unreadable_file_is_said_not_shown_as_no_votes_and_is_kept_by_the_next_vote(world):
    path = world.hist / "_votes.json"
    path.write_text("{broken", encoding="utf-8")
    sm = summary(world)
    assert sm["rows"] == [] and sm["unreadable"]["reason"] == "corrupt" and "could not be read" in sm["unreadable"]["message"]
    assert path.read_text(encoding="utf-8") == "{broken"  # a read changes nothing
    s = start(world).json()
    r = post(world, f"/compare/blind/{s['session']}/vote", {"pair": "p1", "choice": "x"}).json()
    assert r["kept"] and r["kept"].startswith("_votes.unreadable-")
    assert (world.hist / r["kept"]).read_text(encoding="utf-8") == "{broken"
    assert len(votes_file(world)) == 1
    after = summary(world)
    assert after["unreadable"] is None and after["kept_aside"] == r["kept"]
    # Forget all votes on an unreadable file keeps it too
    (world.hist / "_votes.json").write_text("[", encoding="utf-8")
    cleared = post(world, "/compare/votes/clear", {"confirm": True}).json()
    assert cleared["forgotten"] == 0 and cleared["kept"].startswith("_votes.unreadable-")
    assert votes_file(world) == []
