"""The go or no-go test of the image check (tools/try_vision_check.py), against a server that answers as told."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from captioner import vision_check as vc
from captioner.vision_check import Finding

from test_two_prompts import _image, _quick_retries, model  # noqa: F401  fixtures

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "try_vision_check.py"
spec = importlib.util.spec_from_file_location("try_vision_check", SCRIPT)
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)

WORDS = ["red", "two", "man", "sitting", "outdoors", "car"]


@pytest.fixture
def source(tmp_path):
    """Seventy images in two folders: 40 with a caption that has a word to swap, 22 without one, 8 without a caption."""
    folder = tmp_path / "set"
    for i in range(70):
        p = Path(_image(folder / ("more" if i % 3 else "") / f"img {i}.png", i))
        if i < 62:
            text = f"ohwx, scene {i} with a {WORDS[i % 6]} thing" if i < 40 else f"Scene {i} with\nsomething"
            p.with_suffix(".txt").write_bytes(text.encode())
    return folder


def _state(folder):
    return {str(p): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in [folder, *folder.rglob("*")]}


def _listed(folder):
    return kit.read_list(folder)


def _server(model, say):
    """A model that answers with say(caption) -> [(text, why)]."""
    def answer(n, user):
        caption = re.fullmatch(r"<(\w+)>\n(.*)\n</\1>.*", user, re.S).group(2)
        got = say(caption)
        return got if isinstance(got, (int, str)) else json.dumps(
            {"wrong": [{"text": t, "why": w} for t, w in got], "missing": []})
    return model(answer)


# ------------------------------------------------------------------ the wrong details
def test_swaps_leave_the_trigger_and_ambiguous_words_alone():
    def words(caption, fixed=""):
        return [(old, new) for _, old, new in kit.swaps(caption, fixed)]
    assert words("A Red car, sharp") == [("Red", "Blue"), ("car", "bicycle")]
    assert words("a red car", "red style, ") == [("car", "bicycle")]
    assert words("a red hat and a red bag") == [("hat", "helmet")]  # one of the two would still be right
    assert words("red and blue lines") == []
    assert words("bored") == [] and words("an old thing") == []
    assert words("an orange bag") == []  # "an blue bag" would give it away


def test_every_swap_can_be_planted_and_changes_the_caption():
    for table in kit.SWAPS.values():
        for old, new in table.items():
            assert kit.plant(f"x {old} y", old, new) == (f"x {new} y", 2, 2 + len(new)) and old != new
    assert kit.plant("bored red", "red", "blue") == ("bored blue", 6, 10) and kit.plant("bored", "red", "blue") is None


# ------------------------------------------------------------------ prepare
def test_prepare_copies_sixty_and_never_touches_the_source(tmp_path, source, capsys):
    before, target = _state(source), tmp_path / "test"
    kit.prepare(source, target)
    assert _state(source) == before
    pictures = kit.images_in(target)
    listed = _listed(target)
    assert len(pictures) == 60 and len(listed) == 30 and set(listed) < {p.name for p in pictures}
    good = {(p.read_bytes(), (p.with_suffix(".txt").read_text(encoding="utf-8"))) for p in source.rglob("*.png")
            if p.with_suffix(".txt").exists()}
    for p in pictures:
        text = p.with_suffix(".txt").read_text(encoding="utf-8")
        assert (p.read_bytes(), text) in good  # the right caption: the wrong detail is only in the list
        if p.name in listed:
            assert kit.check.has_word(text, listed[p.name][0])
    assert len({kind for kind in (next(k for k, t in kit.SWAPS.items() if old in t) for old, _ in listed.values())}) >= 5
    assert "look over" in capsys.readouterr().out


def test_the_same_seed_gives_the_same_test(tmp_path, source):
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        kit.prepare(source, tmp_path / name, 20, seed)
    a, b, c = (_listed(tmp_path / n) for n in "abc")
    assert a == b != c and len(a) == 10


def test_prepare_refuses_the_source_a_folder_in_it_and_a_full_one(tmp_path, source, monkeypatch):
    before = _state(source)
    monkeypatch.chdir(source)
    for target in (source, source / "new", source / "more" / "x" / "y", "new", source / ".." / "set" / "new"):
        with pytest.raises(SystemExit, match="never written to"):
            kit.prepare(source, target)
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_bytes(b"")
    for target in (full, full / "x"):
        with pytest.raises(SystemExit, match="not empty"):
            kit.prepare(source, target)
    with pytest.raises(SystemExit, match="It needs 40 of each"):
        kit.prepare(source, tmp_path / "test", 80)
    with pytest.raises(SystemExit, match="no folder"):
        kit.prepare(tmp_path / "nothing", tmp_path / "test")
    assert _state(source) == before and not (tmp_path / "test").exists()


@pytest.mark.skipif(os.name == "nt", reason="making a link needs a right on Windows")
def test_a_link_into_the_source_is_the_source(tmp_path, source):
    (tmp_path / "link").symlink_to(source)
    with pytest.raises(SystemExit, match="never written to"):
        kit.prepare(source, tmp_path / "link" / "new")


# ------------------------------------------------------------------ run
def _run(target, m, **kw):
    return kit.run(target, m.ep()["url"], yes=True, trigger="ohwx", **kw)


def test_a_model_that_finds_them_is_a_go(tmp_path, source, model, capsys):
    target = tmp_path / "test"
    kit.prepare(source, target)
    before, wrong = (_state(source), _state(target)), {new for _, new in _listed(target).values()}
    m = _server(model, lambda c: [(w, "no") for w in wrong if kit.check.has_word(c, w)])
    assert _run(target, m, slots=3) == 0
    out = capsys.readouterr().out
    assert "Wrong details found: 30 of 30" in out and "wrongly flagged: 0 of 30" in out and "\nGO" in out
    assert len(m.raw) == 60 and all('["ohwx"]' in u for u in m.users)
    results = (target / kit.RESULTS).read_text(encoding="utf-8-sig")
    assert results.strip() in out
    (target / kit.RESULTS).unlink()
    after = (_state(source), _state(target))
    after[1].pop(str(target)), before[1].pop(str(target))  # the folder's own time: results.txt was made in it
    assert after == before  # the copies' caption files too


def test_flagging_everything_or_nothing_is_a_no_go(tmp_path, source, model, capsys):
    target = tmp_path / "test"
    kit.prepare(source, target, 40)
    assert _run(target, _server(model, lambda c: [(c, "all of it")])) == 1
    out = capsys.readouterr().out
    assert "wrongly flagged: 20 of 20" in out and "NO-GO" in out
    assert _run(target, _server(model, lambda c: [])) == 1
    out = capsys.readouterr().out
    assert "found: 0 of 20" in out and "Missed: 20 (0 of them" in out and "NO-GO" in out


def test_failures_and_a_dead_server_are_no_verdict(tmp_path, source, model, capsys):
    target = tmp_path / "test"
    kit.prepare(source, target, 10)
    seen = []
    assert _run(target, _server(model, lambda c: seen.append(c) or (400 if len(seen) == 1 else []))) == 2
    assert "NOT COMPLETE" in capsys.readouterr().out
    assert kit.run(target, "127.0.0.1:9", yes=True) == 2
    out = capsys.readouterr().out
    assert "No server is responding" in out and "NOT COMPLETE" in out and out.count("not asked") == 10


def _rows(planted, good):
    return ([(f"w{i}", "a blue car", (2, 6, "red", "blue")) for i in range(planted)]
            + [(f"g{i}", "a red car", None) for i in range(good)])


@pytest.mark.parametrize("found,false,go", [(18, 6, True), (17, 6, False), (18, 7, False), (30, 0, True)])
def test_the_limits_are_6_and_2_of_10(found, false, go):
    hit, none = Finding((("blue", "x"),)), Finding((), ("a dog",))
    got = {f"w{i}": hit if i < found else none for i in range(30)}
    got.update({f"g{i}": Finding((("red", "x"),)) if i < false else none for i in range(30)})
    lines, verdict = kit.judge(_rows(30, 30), got, {})
    assert verdict is go and f"found: {found} of 30" in lines[0] and f"{false} of 30" in lines[2]


@pytest.mark.parametrize("unread,go", [(6, True), (7, False), (29, False)])
def test_false_alarms_cannot_hide_among_answers_that_cannot_be_read(unread, go):
    got = {f"w{i}": Finding((("blue", "x"),)) for i in range(30)}
    got.update({f"g{i}": None if i < unread else Finding() for i in range(30)})
    lines, verdict = kit.judge(_rows(30, 30), got, {})
    assert verdict is go and lines[-1].startswith("GO" if go else f"NO-GO: {unread} of 60 answers")


@pytest.mark.parametrize("planted,good", [(1, 59), (19, 41), (41, 19)])
def test_a_small_test_gives_no_verdict(planted, good):
    rows = _rows(planted, good)
    got = {path: Finding((("blue", "x"),)) if swap else Finding() for path, _, swap in rows}
    lines, verdict = kit.judge(rows, got, {})
    assert verdict is None and lines[-1].startswith("NOT COMPLETE: this needs at least 20")


def test_only_the_planted_words_count_and_unread_answers_help_nobody(monkeypatch):
    monkeypatch.setattr(kit, "LEAST", 1)
    rows = _rows(4, 4)
    got = {"w0": Finding((("a blue car", "x"),)), "w1": Finding((("car", "x"),)), "w2": None, "w3": Finding(),
           "g0": None, "g1": None, "g2": None, "g3": Finding((("red", "x"),))}
    lines, go = kit.judge(rows, got, {})
    assert "found: 1 of 4" in lines[0] and lines[1].startswith("Missed: 3 (1 of them flagged for something else, 1 ")
    assert "1 of 1" in lines[2] and "3 more couldn't be read" in lines[2] and go is False
    assert kit.judge(rows, {r[0]: None for r in rows}, {})[1] is None  # nothing could be read


# ------------------------------------------------------------------ the list the user corrects
def test_a_corrected_list_and_caption_are_what_is_sent(tmp_path, source, model):
    target = tmp_path / "test"
    kit.prepare(source, target, 10)
    text = (target / kit.LIST).read_text(encoding="utf-8-sig")
    lines = [n for n, line in enumerate(text.split("\n")) if line and not line.startswith("#")]
    rows = text.split("\n")
    name, old, _ = [part.strip() for part in rows[lines[0]].split("|")]
    rows[lines[0]] = f"{name} | {old} thing | Green hat"
    dropped = rows.pop(lines[1]).split(" | ")[0]
    (target / kit.LIST).write_bytes("\r\n".join(rows).encode("utf-8"))  # as Notepad saves it, without a mark
    (target / dropped).with_suffix(".txt").write_text("my own words", encoding="utf-8")
    sent = []
    _run(target, _server(model, lambda c: sent.append(c) or []))
    assert sum("a Green hat" in c for c in sent) == 1 and "my own words" in sent and len(sent) == 10


@pytest.mark.parametrize("line,why", [
    ("{0} | {1}", "line 1"), ("{0} | {1} | ", "line 1"), ("{0} | no such words | x", "not in the caption"),
    ("{0} | {1} | {1}", "nothing changes"), ("other.png | red | blue", "not in the folder: other.png"),
    ("{0} | {1} | x\n{0} | {1} | y", "listed twice")])
def test_a_list_with_a_mistake_sends_nothing(tmp_path, source, model, line, why):
    target = tmp_path / "test"
    kit.prepare(source, target, 4)
    name, (old, _) = next(iter(_listed(target).items()))
    (target / kit.LIST).write_text(line.format(name, old), encoding="utf-8")
    m = _server(model, lambda c: [])
    with pytest.raises(SystemExit, match=why):
        _run(target, m)
    assert not m.raw


def test_nothing_is_sent_without_a_yes(tmp_path, source, model, monkeypatch):
    target = tmp_path / "test"
    kit.prepare(source, target, 4)
    m = _server(model, lambda c: [])
    monkeypatch.setattr("builtins.input", lambda text: "")
    with pytest.raises(SystemExit, match="Nothing was sent"):
        kit.run(target, m.ep()["url"])
    assert not m.raw and not (target / kit.RESULTS).exists()


def test_from_the_command_line(tmp_path, source, model):
    def call(*args, **kw):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                              encoding="utf-8", cwd=tmp_path, timeout=120, **kw)
    before = _state(source)
    r = call("prepare", source, "new test")
    assert r.returncode == 0 and "Copied 60 images" in r.stdout, r.stderr
    m = _server(model, lambda c: [])
    r = call("run", "new test", "--url", m.ep()["url"].removesuffix("/v1"), "--model", "abc", input="y\n")
    assert r.returncode == 1 and "Checked 60/60" in r.stdout and "NO-GO" in r.stdout, r.stderr
    assert {b["model"] for b in m.bodies} == {"abc"} and all(vc.RESPONSE_FORMAT == b["response_format"] for b in m.bodies)
    assert _state(source) == before
    assert call("run", source, "--url", "x").returncode == 1 and _state(source) == before
