"""What a rented machine may be and what is said before it is rented: the models, `check`, the offers, the proof
(captioner/jobs_vast.py, captioner/jobs_rent.py), and that the scripts of the vast.ai window stay as they were."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).with_name("caption_vast")))
import caption_kit as ck  # noqa: E402
import caption_world as cw  # noqa: E402
import test_jobs as tj  # noqa: E402

from captioner import jobs_rent as jr, jobs_vast as jv, rulz_job as rj, vast  # noqa: E402

PROMPT = {**tj.PROMPT}
BY_KEY = {m["key"]: o for m, o in zip(vast.MODELS, jv.model_options())}


# ---- the models ---------------------------------------------------------------------------------------------------------------
def test_the_names_say_what_a_model_needs():
    names = [o["name"] for o in jv.model_options()]
    assert names[0] == "Qwen3.5 9B, Q8 (16 GB card, about 31 GB disk)"
    for m, name in zip(vast.MODELS, names):
        # (the card is reckoned by the fit rule: it agrees with what the vast.ai window says)
        assert name.endswith(f"({m['level']} GB card, about {vast.disk_gb(m, 300)} GB disk)")
    assert len(set(names)) == len(names) == 7
    assert all(set(o["value"]) == {"key", "repo", "file", "mmproj", "size", "mmprojSize"} for o in jv.model_options())


def test_only_the_value_of_a_model_counts():
    o = jv.model_options()[1]
    assert jv.the_model({"model": {"name": "Qwen3.6 27B, Q4 (24 GB card or larger)", "value": dict(o["value"])}}) is vast.MODELS[1]
    for wrong in ({**o["value"], "size": 1}, {**o["value"], "repo": "someone/else"}, {**o["value"], "url": "https://example.com/x"},
                  {k: v for k, v in o["value"].items() if k != "file"}, "9b-q8", ["9b-q8"], {}, {**o["value"], "key": "9b-q8"}):
        with pytest.raises(rj.JobError) as e:
            jv.the_model({"model": {"name": o["name"], "value": wrong}})
        assert e.value.code == "missing"


def request(place, kind="caption", **more):
    r = {"contract": 1, "kind": kind, "workflow": "w", "input": "later", "where": {"place": "vast", "rental": place},
         "settings": {"prompt": {"name": "p", "value": PROMPT}, "trigger": "mira_v1"}}
    return {**r, **more}


def test_the_model_is_part_of_the_approval_of_a_caption_step():
    place = {**ck.APPROVAL, "model": jv.model_options()[0]}
    assert rj.request_ok("check", request(place))
    assert not rj.request_ok("check", request(ck.APPROVAL)) and not rj.request_ok("check", request({**place, "then": "hold"}))
    train = {"kind": "train", "settings": {"config": {"name": "c", "value": {}}, "name": "n", "trigger": "t"}}
    assert rj.request_ok("check", request(ck.APPROVAL, **train)) and not rj.request_ok("check", request(place, **train))


# ---- check --------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def said(monkeypatch):
    """check() with an account that is in order; answers the notes too."""
    notes = []
    monkeypatch.setattr(jv, "account_problems", lambda key: [])
    monkeypatch.setattr(jv.rj, "_say", lambda event, **f: notes.append(f.get("message", "")) or True)
    return notes


class Source:
    def __init__(self, folder, n):
        self.folder, self.items = Path(folder), [rj.Item(f"{i:04d}", f"{i:04d}.png", "0" * 64, None) for i in range(1, n + 1)]


def problems(said, model="9b-q8", source=None, prompt=PROMPT, **approval):
    r = request({**ck.APPROVAL, "model": BY_KEY[model], **approval})
    return [(c, m) for c, m in jv.check(r, source, prompt, {}).problems]


def test_check_the_disk(said, tmp_path):
    need = vast.disk_gb(vast.MODELS[0], 300, 512)
    assert problems(said, diskGb=need) == []
    [(code, message)] = problems(said, diskGb=need - 1)
    assert code == "over-limit" and f"about {need} GB" in message and f"has {need - 1} GB" in message and "300 pictures" in message
    # with the pictures at hand their real number counts
    many = vast.disk_gb(vast.MODELS[0], 20000, 512)
    assert many > need and problems(said, source=Source(tmp_path, 20000), diskGb=many) == []
    [(code, message)] = problems(said, source=Source(tmp_path, 20000), diskGb=need)
    assert code == "over-limit" and f"about {many} GB" in message and f"has {need} GB" in message and "counted for" not in message


def test_check_the_cards(said):
    assert problems(said, "27b-q4", gpus=["RTX 3060", "RTX 4090"]) == []
    [(code, message)] = problems(said, "27b-q6", gpus=["RTX 3090", "RTX 4090"])
    assert code == "over-limit" and "32 GB" in message and "none of the approved cards" in message
    assert problems(said, "27b-q6", gpus=["RTX 4090", "A card nobody knows"]) == [], "what is not known is not judged"
    [(code, message)] = problems(said, "122b-q4", gpus=["H100 SXM"], diskGb=200)
    assert code == "over-limit" and "96 GB" in message
    both = problems(said, "27b-q8", gpus=["RTX 4090"], diskGb=10)
    assert len(both) == 2


def test_check_says_what_leaves_this_pc(said):
    problems(said)
    assert any("Leaves this PC" in x and "No names of your files" in x and "name of the workflow" in x for x in said)
    said.clear()
    problems(said, prompt={**PROMPT, "system": "Caption this.", "user": "Now."})
    assert any("Leaves this PC" in x and "name of the workflow" not in x for x in said)


@tj.win_only
def test_check_as_a_program(tmp_path_factory):
    def make(name, change=lambda r: None, **kw):
        r = ck.Rented(tmp_path_factory.mktemp(name), 2, **kw)
        change(r)
        r.go(verb="check")
        r.w.close()
        assert r.codes == [0] and r.w.rents == 0, r.why()
        return r, [(p["code"], p["message"]) for p in r.events("check")[0]["problems"]]

    r, found = make("fine")
    assert found == [] and r.events("check")[0]["needs"]["vramMb"] == 0 and not r.folders()
    old = {"name": "Qwen3.6 27B, Q4 (24 GB card or larger)", "value": BY_KEY["27b-q4"]["value"]}
    assert make("an-older-name", approval={"model": old})[1] == []
    r, found = make("not-in-the-list", approval={"model": {"name": "Mine", "value": {**old["value"], "file": "other.gguf"}}})
    assert [c for c, _ in found] == ["missing"] and "not in the Captioner's list" in found[0][1]
    r.go()
    assert r.codes[-1] == 2 and r.error() == "missing" and not (r.out / "job.json").exists()
    assert [c for c, _ in make("small", approval={"diskGb": 5, "gpus": ["RTX 3060"]})[1]] == ["over-limit", "over-limit"]
    found = make("no-key", lambda r: r.env.update(VAST_API_KEY=""))[1]
    assert found and found[0][0] == "missing" and "launcher" in found[0][1]
    assert "ssh" in make("no-ssh", lambda r: r.cfg.update(no_ssh=True))[1][0][1]
    found = make("no-ssh-key", lambda r: (r.tmp / "home" / ".ssh" / "id_ed25519.pub").write_text("ssh-ed25519 AAAAother", encoding="utf-8"))[1]
    assert "not on your vast.ai account" in found[0][1]
    r, found = make("down", lambda r: setattr(r.w, "down", True))
    assert found == [] and "could not be checked" in r.notes(), "no answer is no problem yet"
    r, found = make("another-key", lambda r: (r.data / "settings.json").write_text('{"vast_api_key": "SECRET-VAST-2"}', encoding="utf-8"))
    assert found == [] and "another vast.ai key" in r.notes() and "SECRET" not in r.notes() + r.stderr()


# ---- the offers ---------------------------------------------------------------------------------------------------------------
def want(**approval):
    return jv.Want({**ck.APPROVAL, **approval}, vast.MODELS[0], {**jv_prompt(), **{}}, 300)


def jv_prompt():
    from captioner import jobs
    return jobs.prompt_value(PROMPT)


@pytest.mark.parametrize("change", [
    {"id": None, "ask_contract_id": None}, {"rentable": False}, {"rented": True}, {"is_bid": True}, {"num_gpus": 2}, {"num_gpus": None},
    {"gpu_name": "RTX 4090 D"}, {"machine_id": 0}, {"machine_id": 7}, {"gpu_ram": 12000}, {"gpu_ram": None}, {"disk_space": 20},
    {"duration": 9000 - 1}, {"cuda_max_good": 12.4}, {"cpu_arch": "arm64"}, {"reliability2": 0.5}, {"inet_down": 100},
    {"verification": "unverified"}, {"geolocation": "Shanghai, CN"}, {"geolocation": None}, {"storage_cost": None},
    {"inet_down_cost": None}, {"inet_up_cost": None}, {"inet_down_cost": 0.05}, {"dph_total": 0.81}, {"dph_total": None}, {"dph_total": 0},
    {"dph_total": float("nan")}, {"dph_total": "free"}])
def test_an_offer_that_does_not_fit(change):
    w = want()
    assert w.problem(cw.offer(1), {7}) == ""
    assert w.problem(cw.offer(1, **change), {7})


def test_the_price_that_counts():
    w = want()
    assert w.worst(0.8) == pytest.approx(0.8 * 2.5 + 0.5), "the 30 minutes of the timer and the traffic are in it"
    assert w.query()["num_gpus"] == {"eq": 1} and w.query()["gpu_name"] == {"in": ["RTX 4090"]}
    assert jv.rounded(1.001) == "1.01" and jv.rounded(1.75) == "1.75"


def test_the_context_has_room_for_the_whole_answer():
    p = jv_prompt()
    assert jv.context(p) == 4096
    long = {**p, "max_tokens": 8192, "max_image_side": 2048, "disable_thinking": False, "thinking_budget": 4096}
    assert jv.context(long) >= 2048 ** 2 / 784 + 8192 + 4096 and jv.context(long) % 1024 == 0


class Offers:
    """An account that shows these offers, and then, right before the rent, `later`."""

    def __init__(self, first, later):
        self.first, self.later = first, later

    def offers(self, query):
        want = (query.get("ask_contract_id") or {}).get("eq")
        return [o for o in (self.first if want is None else self.later) if want in (None, o["id"])]


@pytest.mark.parametrize("found, later, taken", [
    (0.575, 0.575, True), (0.575, 0.5755, False), (0.57, 0.5725, True), (0.50, 0.502, True), (0.55, 0.56, False)])
def test_a_favorite_stays_within_15_percent(monkeypatch, found, later, taken):
    """0.575 is 15% more than the cheapest one that fits. It may not get dearer than that until it is rented."""
    monkeypatch.setattr(jv, "marks", lambda: (set(), {1002}))
    account = Offers([cw.offer(1, 0.5), cw.offer(2, found), cw.offer(3, 0.4, gpu="RTX 3090")], [cw.offer(2, later)])
    best, _ = jv.choose(account, want())
    assert best.id == 2 or found == 0.5
    if best.id == 2:
        assert jv.again(account, want(), best) is taken


# ---- vast.ai's list -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("answer", [None, {}, {"instances": "x"}, {"instances": [1]}, {"instances": [{"id": None}]}, {"instances": [], "total_instances": 1},
                                    {"instances": [], "total_instances": float("nan")}, {"instances": [], "next_token": "same"}])
def test_a_list_that_is_not_whole_says_nothing(monkeypatch, answer):
    monkeypatch.setattr(jr.Account, "call", lambda self, *a, **k: (200, answer))
    with pytest.raises(jr.NoAnswer):
        jr.Account("k").machines()


@pytest.mark.parametrize("status, answer, said", [
    (200, {"success": True, "new_contract": 5}, ("rented", 5)), (200, {"success": False}, ("refused", None)), (400, {"error": "x"}, ("refused", None)),
    (404, {}, ("refused", None)), (404, None, ("unclear", None)), (408, {}, ("unclear", None)), (500, {"success": False}, ("unclear", None)),
    (None, None, ("unclear", None)), (200, {"success": True}, ("unclear", None)), (200, {"new_contract": 5}, ("unclear", None)),
    (200, {"success": True, "new_contract": True}, ("unclear", None)), (200, [], ("unclear", None)), (302, {}, ("unclear", None))])
def test_the_answer_to_a_rent(monkeypatch, status, answer, said):
    monkeypatch.setattr(jr.Account, "call", lambda self, *a, **k: (status, answer))
    assert jr.Account("k").rent(1, {}) == said


# ---- the proof ----------------------------------------------------------------------------------------------------------------
SHA, EMPTY = "a" * 64, hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("out, here, bad", [
    ("@F results.jsonl\n@H results.jsonl {s} 0\n@E", {"results.jsonl": SHA}, []),
    ("@E", {"results.jsonl": ""}, []),  # nothing made there, nothing here
    ("@F results.jsonl\n@H results.jsonl {e} 0\n@E", {"results.jsonl": ""}, []),
    ("@F results.jsonl\n@H results.jsonl {s} 0", {"results.jsonl": SHA}, None),  # cut off
    ("", {}, None),
    ("@E", {"results.jsonl": SHA}, ["results.jsonl"]),  # it is gone there
    ("@F results.jsonl\n@E", {"results.jsonl": SHA}, ["results.jsonl"]),
    ("@F results.jsonl\n@H results.jsonl {s} 1\n@E", {"results.jsonl": SHA}, ["results.jsonl"]),  # a line more
    ("@F results.jsonl\n@H results.jsonl {e} 0\n@E", {"results.jsonl": SHA}, ["results.jsonl"]),
    ("@F results.jsonl\n@H results.jsonl {s} 0\n@H results.jsonl {s} 0\n@E", {"results.jsonl": SHA}, ["results.jsonl"]),
    ("@F results.jsonl\n@F results.jsonl\n@H results.jsonl {s} 0\n@E", {"results.jsonl": SHA}, ["results.jsonl"]),
    ("@F results.jsonl\n@F r9/$(x).jsonl\n@H results.jsonl {s} 0\n@E", {"results.jsonl": SHA}, ["r9/__x_.jsonl"])])
def test_the_proof(out, here, bad):
    assert jr.unproven(out.replace("{s}", SHA).replace("{e}", EMPTY).encode(), here) == bad


# ---- the window's own runs ----------------------------------------------------------------------------------------------------
def test_the_window_sends_what_it_always_sent():
    """The scripts of a run that the window starts, byte for byte. (Change these only together with the window's own rules.)"""
    def sha(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    s = {"disable_thinking": True, "thinking_budget": 1024}
    assert sha(vast.bootstrap(21600)) == "2be48325b8e697563b027c038e5b14810c9899e344ce163657299e5c676a7794"
    assert sha(vast.poll_command()) == "280338d0e3ac733ffb219aaa96eceedecceef89f9a4e4cd475b75234a33cbcec"
    assert sha(vast.poll_command(0)) == "4568c4698d15dbe5ada8ae39db4cd2a508c843b4f8da82724b3890915ea7c85a"
    assert sha(vast.poll_command(5)) == "7b9246bc275bf13252ee9a632c0307ff0ebefbc790da8e85a54cc449be8e7756"
    assert sha(vast.setup_script(vast.MODELS[0], 2, 4, 4096, s)) == "9f9f9741f861c62f845ae40aef58288d06c9c8dcb205c8f7725156cdd3fe9469"


def test_nothing_begins_on_a_machine_that_is_told_to_end_its_work():
    """Whatever the background shells do first is to look for `closed`, and HALT makes that before it looks for them."""
    first = f"[ ! -f {vast.REMOTE}/closed ]||exit 0\n"
    assert jr.go_script(jr.Round(2, "again", {})).startswith(first + "cd ")
    assert 0 < jr.HALT.index("touch closed") < jr.HALT.index("setup.pid") < jr.HALT.index("while live")


def test_the_scripts_of_a_rental():
    text = vast.bootstrap(9000, 1800)
    assert "date +%s)+1800" in text and "date +%s)+9000" in text and text.index("echo $D>deadline") < text.index("wd.py run $D")
    assert len(vast.onstart(168 * 3600 + 1800, 1800)) < 4000
    with pytest.raises(ValueError):
        vast.poll_command(0, "../x")


# ---- the tests themselves -------------------------------------------------------------------------------------------------------
@tj.win_only
def test_no_test_can_reach_the_real_thing(tmp_path):
    code = ("import socket, subprocess\n"
            "for act in (lambda: socket.create_connection(('192.0.2.1', 80), 1), lambda: socket.getaddrinfo('console.vast.ai', 443),\n"
            "            lambda: subprocess.Popen(['ssh', 'x']), lambda: subprocess.Popen('scp a b')):\n"
            "    try:\n        act()\n    except AssertionError as e:\n        print('blocked', e)\n")
    r = ck.Rented(tmp_path, 1)
    env = {**r.env, "CAPTIONER_VAST_TEST": json.dumps(r.cfg)}
    p = subprocess.run([sys.executable, "-c", code], env=env, cwd=tj.APP, capture_output=True, text=True, timeout=60, creationflags=0x08000000)
    r.w.close()
    assert p.stdout.count("blocked") == 4, p.stdout + p.stderr
