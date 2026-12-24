"""The Compare page's Knockout: the bracket, the songs of a match, the saved state (webui/knockout.py) and the card.

The browser side (compare.js: playback and the keys) cannot run here and is not tested."""
from __future__ import annotations

import asyncio
import json
import random
import sys

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from test_webui_compare import (  # noqa: E402  (the compare page's runs, fake renders and simulation)
    env, make_run, open_page, page_module, present, score, simulate, wait_until, write_fake_exporter)

from rulzmusic.webui import knockout, votes  # noqa: E402

pytestmark = pytest.mark.anyio
__all__ = ["env"]

SONGS = [("in_style", 1), ("in_style", 2), ("neutral", 1), ("neutral", 2)]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def entrants(n: int) -> list[dict]:
    return [{"run": "r", "step": 100 * (i + 1)} for i in range(n)]


def fresh(n: int, songs=SONGS, seed: int = 5) -> dict:
    return knockout.new(entrants(n), lambda a, b: list(songs), random.Random(seed))


def play(root, decide) -> dict:
    """Vote `decide(leg)` until the end; the progress then."""
    for _ in range(50):
        now = knockout.progress(knockout.load(root))
        if now["leg"] is None:
            return now
        knockout.vote(root, now["leg"], decide(now["leg"]))
    raise AssertionError("the knockout did not end")


def later_wins(leg: dict) -> str:
    return "a" if leg["a"]["step"] > leg["b"]["step"] else "b"


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_every_size_has_one_champion_after_n_minus_1_matches(tmp_path, n):
    for seed in range(4):
        knockout.discard(tmp_path)
        votes.votes_path(tmp_path).unlink(missing_ok=True)
        knockout.start(tmp_path, fresh(n, seed=seed))
        end = play(tmp_path, later_wins)
        state = knockout.load(tmp_path)
        assert state["entrants"][end["champion"]]["step"] == 100 * n  # the best always gets through, byes or not
        assert len(end["matches"]) == end["total"] == n - 1
        assert len(state["legs"]) == 2 * (n - 1)  # 2 : 0 ends a match early
        losers = [m["a"] if m["winner"] == m["b"] else m["b"] for m in end["matches"]]
        assert len(set(losers)) == n - 1 and end["champion"] not in losers
        assert len(votes.load(tmp_path)) == len(state["legs"])


def test_eight_entrants_need_at_most_21_comparisons(tmp_path):
    knockout.start(tmp_path, fresh(8))
    turn = iter([("a", "b", "tie")[i % 3] for i in range(100)])
    end = play(tmp_path, lambda leg: next(turn))
    assert end["champion"] is not None and len(knockout.load(tmp_path)["legs"]) <= 21


def test_different_probes_come_first_and_seeds_only_after_them():
    assert knockout.pick_songs(SONGS) == [("in_style", 1), ("neutral", 1), ("in_style", 2)]
    assert knockout.pick_songs([("p", 1)]) == [("p", 1)]


def test_first_to_2_ends_a_match_and_a_level_match_goes_to_the_earlier_step(tmp_path):
    knockout.start(tmp_path, fresh(2))
    leg = knockout.progress(knockout.load(tmp_path))["leg"]
    assert (leg["song"], leg["songs"]) == (1, 3)
    later = later_wins(leg)
    knockout.vote(tmp_path, leg, later)
    second = knockout.progress(knockout.load(tmp_path))["leg"]
    assert second["song"] == 2 and (second["probe"], second["seed"]) != (leg["probe"], leg["seed"])
    knockout.vote(tmp_path, second, "tie")  # 1 : 0 with one song left can still become level
    third = knockout.progress(knockout.load(tmp_path))["leg"]
    assert third["song"] == 3
    knockout.vote(tmp_path, third, "a" if later == "b" else "b")  # 1 : 1
    end = knockout.progress(knockout.load(tmp_path))
    state = knockout.load(tmp_path)
    assert end["matches"][0]["tie_break"] is True and state["entrants"][end["champion"]]["step"] == 100


def test_all_ties_and_a_match_with_one_song(tmp_path):
    knockout.start(tmp_path, fresh(2, songs=[("p", 1)]))
    end = play(tmp_path, lambda leg: "tie")
    assert end["matches"][0] == {"a": end["matches"][0]["a"], "b": end["matches"][0]["b"], "wins_a": 0, "wins_b": 0,
                                 "ties": 1, "skipped": 0, "winner": 0, "tie_break": True}


def test_at_the_same_step_the_run_given_first_wins_a_tie():
    field = [{"run": "z", "step": 100}, {"run": "a", "step": 100}]
    state = knockout.new(field, lambda a, b: [("p", 1)])
    assert [e["run"] for e in state["entrants"]] == ["z", "a"]


def test_skipped_songs_count_for_nobody_and_a_match_with_no_song_is_stuck(tmp_path):
    knockout.start(tmp_path, fresh(2))
    end = play(tmp_path, lambda leg: "skip" if leg["song"] < 3 else later_wins(leg))
    assert knockout.load(tmp_path)["entrants"][end["champion"]]["step"] == 200
    assert end["matches"][0]["skipped"] == 2 and len(votes.load(tmp_path)) == 1  # a skip is not a vote
    knockout.discard(tmp_path)
    knockout.start(tmp_path, fresh(2))
    end = play(tmp_path, lambda leg: "skip")
    assert end["stuck"] and end["champion"] is None and knockout.unfinished(tmp_path)


@pytest.mark.parametrize("field, says", [
    (entrants(1), "Tick 2 to 8"),
    (entrants(9), "Tick 2 to 8"),
    ([{"run": "r", "step": 0}, {"run": "r", "step": 100}], "untrained"),
    ([{"run": "r", "step": 100}, {"run": "r", "step": 100}], "twice"),
])
def test_who_cannot_play(field, says):
    with pytest.raises(ValueError, match=says):
        knockout.new(field, lambda a, b: list(SONGS))


def test_two_entrants_without_a_common_render_cannot_play():
    with pytest.raises(ValueError, match="r - step 100 and r - step 200 have no probe render in common"):
        knockout.new(entrants(2), lambda a, b: [])


def test_one_knockout_is_saved_and_an_old_leg_counts_once(tmp_path):
    knockout.start(tmp_path, fresh(4))
    assert knockout.unfinished(tmp_path)
    with pytest.raises(ValueError, match="already saved"):
        knockout.start(tmp_path, fresh(2))
    leg = knockout.progress(knockout.load(tmp_path))["leg"]
    knockout.vote(tmp_path, leg, "a")
    knockout.vote(tmp_path, leg, "b")  # a double click, or a second tab: not the leg any more
    assert [v["winner"] for v in knockout.load(tmp_path)["legs"]] == ["a"]
    assert [v["winner"] for v in votes.load(tmp_path)] == ["a"]
    vote = votes.load(tmp_path)[0]
    assert vote["blind"] is True and (vote["a"], vote["b"]) == (leg["a"], leg["b"])
    assert play(tmp_path, later_wins)["champion"] is not None and not knockout.unfinished(tmp_path)


def test_a_vote_that_cannot_be_saved_leaves_the_knockout_where_it_was(tmp_path, monkeypatch):
    knockout.start(tmp_path, fresh(2))
    leg = knockout.progress(knockout.load(tmp_path))["leg"]
    votes.votes_path(tmp_path).mkdir()  # cannot be read
    with pytest.raises(OSError):
        knockout.vote(tmp_path, leg, "a")
    assert knockout.load(tmp_path)["legs"] == []


def test_discard_leaves_a_knockout_that_took_the_shown_ones_place(tmp_path):
    knockout.start(tmp_path, fresh(2))
    first = knockout.load(tmp_path)["id"]
    assert knockout.discard(tmp_path, first) and knockout.load(tmp_path) is None
    assert knockout.discard(tmp_path, first)  # gone already: nothing to do
    knockout.start(tmp_path, fresh(2))  # the same entrants and draw, still another knockout
    assert not knockout.discard(tmp_path, first) and knockout.load(tmp_path)["id"] != first


@pytest.mark.parametrize("damage", ["{not json", '{"version": 1}', '{"version": 9}',
                                    '{"version": 1, "entrants": [], "order": [], "pairs": {}, "legs": []}'])
def test_a_damaged_file_is_kept_aside(tmp_path, damage):
    knockout.path(tmp_path).write_text(damage, encoding="utf-8")
    assert not knockout.unfinished(tmp_path) and knockout.path(tmp_path).exists()  # asking changes nothing
    notes: list[str] = []
    assert knockout.load(tmp_path, notes) is None and "damaged" in notes[0]
    kept = list(tmp_path.glob(".rulz_knockout.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == damage


def test_the_default_ticks_are_spread_and_include_the_ends():
    steps = list(range(100, 2100, 100))
    picked = knockout.spread(steps)
    assert len(picked) == 8 == len(set(picked)) and picked[0] == 100 and picked[-1] == 2000
    assert knockout.spread([5, 6]) == [5, 6]


# ---- the card ---------------------------------------------------------------------------------------------------

def one(user, marker: str):
    return next(iter(user.find(marker=marker).elements))


def shown_text(user) -> str:
    """Every text, value, option and address of the elements the user can see."""
    def visible(el) -> bool:
        while el is not None:
            if not el.visible:
                return False
            el = el.parent_slot.parent if el.parent_slot else None
        return True

    found = []
    for el in list(user.client.elements.values()):
        if visible(el):
            found += [str(getattr(el, "text", "")), json.dumps(el._props, default=str)]
    return "\n".join(found)


def saved(env) -> dict | None:
    return knockout.load(env["root"])


async def click(user, marker: str) -> None:
    assert await wait_until(lambda: present(user, marker=marker)), marker
    user.find(marker=marker).click()


async def answer(user, env, marker: str) -> None:
    """Click a vote button and wait until the next song (or the end) is there."""
    before = len(saved(env)["legs"])
    old = one(user, "ko-player").id
    await click(user, marker)
    assert await wait_until(lambda: len(saved(env)["legs"]) == before + 1)
    assert await wait_until(lambda: present(user, marker="ko-winner")
                            or (present(user, marker="ko-player") and one(user, "ko-player").id != old))


async def tick(user, run: str, steps=(100,)) -> None:
    one(user, "ko-source").set_value(f"run:{run}")
    await asyncio.sleep(0.2)
    for step in steps:
        one(user, f"ko-{run}-{step}").set_value(True)


async def start_x_against_y(user) -> None:
    """run-x step 100 against run-y step 100 (two runs: entrants can come from different ones)."""
    assert await wait_until(lambda: present(user, marker="ko-source"))
    await click(user, "ko-clear")
    await tick(user, "run-x")
    await tick(user, "run-y")
    await click(user, "ko-start")
    assert await wait_until(lambda: present(user, marker="ko-player"))


NAMES = ("run-x", "run-y", "step 100", "step 0", ".wav", "samples")


async def test_setup_leaves_out_step_0_and_marks_steps_without_a_checkpoint(env, monkeypatch):
    make_run(env["root"], "run-z", [score(s, "p1", 1) for s in (0, 100, 200)], checkpoint_steps=(200,))
    async with simulate() as user:
        await open_page(user, monkeypatch)
        assert await wait_until(lambda: present(user, marker="ko-source"))
        one(user, "ko-source").set_value("run:run-z")
        assert await wait_until(lambda: present(user, marker="ko-run-z-200"))
        assert not present(user, marker="ko-run-z-0")
        assert one(user, "ko-run-z-100").text == "step 100 (no checkpoint on this PC)"
        assert one(user, "ko-run-z-200").text == "step 200"
        # untouched ticks are the steps that can be kept
        assert one(user, "ko-run-z-200").value is True and one(user, "ko-run-z-100").value is False
        await click(user, "ko-start")
        await user.should_see("Tick 2 to 8 to start.")
        assert saved(env) is None


async def test_no_name_is_shown_until_the_end_and_the_winner_can_be_kept(env, monkeypatch):
    script, log = write_fake_exporter(env["tmp"])
    export = lambda run_dir, step: [sys.executable, str(script), str(run_dir), str(step)]  # noqa: E731
    async with simulate() as user:
        await open_page(user, monkeypatch, export=export)
        await start_x_against_y(user)
        cp = page_module()
        await user.should_see("Match 1 of 1, song 1 of up to 2")
        for hidden in ("Choose two renders", "Votes"):
            await user.should_not_see(hidden)
        assert not present(user, marker="compare-player")
        assert "Match 1 of 1" in shown_text(user) and "X is better" in shown_text(user)  # it does read the page
        for name in NAMES:
            assert name not in shown_text(user), name
        urls = one(user, "ko-player")._props["urls"]
        assert all(u.startswith(cp.AUDIO_ROUTE + "/") and cp.TOKENS.resolve(u.rsplit("/", 1)[1]) for u in urls)
        assert one(user, "ko-player")._props["labels"] == ["X", "Y"]
        # the coin is True, so X is side b: choosing X both times gives that side 2 : 0
        leg = knockout.progress(saved(env))["leg"]
        await answer(user, env, "ko-x")
        for name in NAMES:
            assert name not in shown_text(user), name
        await answer(user, env, "ko-x")
        winner = leg["b"]
        await user.should_see(f"Winner: {winner['run']} - step 100", retries=50)
        await user.should_see("Match 1:")
        await user.should_see("Choose two renders")
        assert await wait_until(lambda: present(user, marker=f"tally-{winner['run']}-100"))
        assert [v["winner"] for v in votes.load(env["root"])] == ["b", "b"]
        await click(user, "ko-keep")
        await user.should_see("chosen_peft", retries=100)
        calls = log.read_text(encoding="utf-8").splitlines()
        assert len(calls) == 1 and str(env["root"] / winner["run"]) in calls[0]
        await click(user, "ko-new")
        assert await wait_until(lambda: present(user, marker="ko-start"))
        assert saved(env) is None


async def test_leave_resume_and_discard(env, monkeypatch):
    async with simulate() as user:
        await open_page(user, monkeypatch)
        await start_x_against_y(user)
        await answer(user, env, "ko-same")
        await click(user, "ko-leave")
        await user.should_see("A knockout is saved at match 1 of 1.", retries=50)
        await user.should_see("Votes are hidden while a knockout is unfinished")
        await user.should_see("Choose two renders")
    async with simulate() as user:  # the page again, as after a restart
        await open_page(user, monkeypatch)
        await click(user, "ko-resume")
        await user.should_see("Match 1 of 1, song 2 of up to 2", retries=50)
        await click(user, "ko-discard")
        await user.should_see("Discard this knockout?")
        next(iter(user.find(kind=ui.dialog).elements)).submit(True)
        assert await wait_until(lambda: saved(env) is None and present(user, marker="ko-start"))
        await user.should_see("Wins 0  Losses 0  Ties 1", retries=50)  # the given vote stays


async def test_resume_is_refused_when_a_run_is_gone(env, monkeypatch):
    async with simulate() as user:
        await open_page(user, monkeypatch)
        await start_x_against_y(user)
        await click(user, "ko-leave")
        assert await wait_until(lambda: present(user, marker="ko-resume"))
        (env["root"] / "run-y").rename(env["root"] / "run-renamed")
        await click(user, "ko-resume")
        await user.should_see("Cannot resume: run-y - step 100 is not there any more", retries=50)
        assert not present(user, marker="ko-resume") and not present(user, marker="ko-player")
        assert saved(env)["legs"] == []


@pytest.mark.parametrize("broken", ["missing", "unreadable"])
async def test_a_render_that_cannot_be_played_skips_the_song_without_naming_it(env, monkeypatch, broken):
    async with simulate() as user:
        await open_page(user, monkeypatch)
        await start_x_against_y(user)
        await click(user, "ko-leave")
        assert await wait_until(lambda: present(user, marker="ko-resume"))
        leg = knockout.progress(saved(env))["leg"]
        wav = env["root"] / "run-x" / "samples" / "step-000100" / f"{leg['probe']}_s{leg['seed']}.wav"
        if broken == "missing":
            wav.unlink()
        else:
            wav.write_bytes(b"not a sound file")  # the reader's error text holds the run's folder
        await click(user, "ko-resume")
        await user.should_see("so that song was skipped", retries=50)
        assert await wait_until(lambda: present(user, marker="ko-player"))
        # the other song is still to be voted on: neither the page nor a message names anyone
        for name in NAMES:
            assert name not in shown_text(user), name
            assert not user.notify.contains(name), name
        await answer(user, env, "ko-same")
        await user.should_see("Winner: run-x - step 100", retries=50)
        await user.should_see("tie-break: level, so the run that comes first by name went on")
        assert [v["winner"] for v in saved(env)["legs"]] == ["skip", "tie"]


async def test_new_knockout_does_not_delete_one_started_in_another_tab(env, monkeypatch):
    async with simulate() as user:
        await open_page(user, monkeypatch)
        await start_x_against_y(user)
        await answer(user, env, "ko-same")
        await answer(user, env, "ko-same")
        assert await wait_until(lambda: present(user, marker="ko-new"))
        knockout.discard(env["root"])  # another tab starts the next one while this tab shows the result
        knockout.start(env["root"], fresh(2))
        other = saved(env)["id"]
        await click(user, "ko-new")
        await user.should_see("It was left as it is.", retries=50)
        assert saved(env)["id"] == other


async def test_after_a_changed_tick_the_ticks_stay_and_no_more_are_made(env, monkeypatch):
    make_run(env["root"], "run-m", [score(s, "p1", 1) for s in (100, 200, 300)], checkpoint_steps=(100, 200, 300))
    async with simulate() as user:
        await open_page(user, monkeypatch)
        assert await wait_until(lambda: present(user, marker="ko-source"))
        one(user, "ko-source").set_value("run:run-m")
        assert await wait_until(lambda: present(user, marker="ko-run-m-200"))
        one(user, "ko-run-m-200").set_value(False)
        one(user, "ko-source").set_value("run:run-x")
        assert await wait_until(lambda: present(user, marker="ko-run-x-100"))
        assert one(user, "ko-run-x-100").value is False
        assert one(user, "ko-entrants").text == "2 ticked: run-m - step 100, run-m - step 300"


async def test_a_race_offers_its_runs_at_the_latest_step_they_all_have(env, monkeypatch):
    for name, steps in (("race-b", (100, 200)), ("race-a", (100, 200, 300))):
        make_run(env["root"], name, [score(s, "p1", 1) for s in steps], checkpoint_steps=(100, 200))
    folder = env["root"] / "lr-race"
    folder.mkdir()
    (folder / "race.json").write_text(json.dumps({"state": "done", "runs": [{"name": "race-b"}, {"name": "race-a"}]}),
                                      encoding="utf-8")
    async with simulate() as user:
        await open_page(user, monkeypatch)
        assert await wait_until(lambda: present(user, marker="ko-source"))
        one(user, "ko-source").set_value("race:lr-race")
        assert await wait_until(lambda: present(user, marker="ko-race-a-200"))
        assert one(user, "ko-step").value == 200
        assert one(user, "ko-race-a-200").value is True and one(user, "ko-race-b-200").value is True
        one(user, "ko-step").set_value(300)  # only one run of the race got that far
        assert await wait_until(lambda: present(user, marker="ko-race-a-300"))
        assert not present(user, marker="ko-race-b-300")
        one(user, "ko-step").set_value(200)
        assert await wait_until(lambda: present(user, marker="ko-race-b-200"))
        await click(user, "ko-start")
        assert await wait_until(lambda: present(user, marker="ko-player"))
        # the same step: the race's order decides a tie
        assert [e["run"] for e in saved(env)["entrants"]] == ["race-b", "race-a"]
        await answer(user, env, "ko-same")
        await user.should_see("Winner: race-b - step 200", retries=50)
        await user.should_see("run listed first in the race")
