"""Compare page tests: pairs, opaque audio URLs, loudness levelling, blind voting, the vote tally and Keep this one.

Everything is tested on the server side with NiceGUI's user simulation. The browser side (compare.js: synced
playback, the A/B switch, the keys) cannot run here and is not tested."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzmusic.webui import audio, compare_page, state, votes  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def present(user, **find) -> bool:
    """Whether the page has an element matching `find` (user.find raises when there is none)."""
    try:
        return bool(user.find(**find).elements)
    except AssertionError:
        return False


def make_wav(path: Path, amplitude: float = 0.25, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 8000
    data = (amplitude * np.sin(np.arange(int(rate * seconds)) / 20)).astype("float32")
    sf.write(str(path), data, rate)
    return path


def score(step: int, probe: str, seed: int, *, probe_id: bool = True, **extra) -> dict:
    rec = {"step": step, "probe": probe, "seed": seed, "path": f"samples/step-{step:06d}/{probe}_s{seed}.wav",
           "style_train": 0.61, "style_held_out": 0.52, "prompt_match": 0.64, "from_start": 0.8, "wer": 0.2}
    if probe_id:
        rec["probe_id"] = probe
    rec.update(extra)
    return rec


def make_run(root: Path, name: str, records: list[dict], summary: list[dict] | None = None, amplitude: float = 0.25,
             checkpoint_steps: tuple[int, ...] = ()) -> Path:
    """A run folder with a status.json (scores, probe_summary), the render WAVs and checkpoint folders."""
    run_dir = root / name
    for r in records:
        make_wav(run_dir / r["path"], amplitude)
    rows = summary if summary is not None else [{"step": s, "drift": 0.05, "drift_spread": 0.01, "held_out": 0.5,
                                                 "held_out_spread": 0.02, "wer_change": 0.0, "wer_change_spread": 0.0,
                                                 "pq": 7.0, "pq_spread": 0.1} for s in sorted({r["step"] for r in records})]
    for row in rows:
        if int(row["step"]) in checkpoint_steps:
            folder = run_dir / "checkpoints" / f"checkpoint-{int(row['step']):06d}"
            folder.mkdir(parents=True)
            (folder / "state.json").write_text("{}", encoding="utf-8")
            row["checkpoint"] = f"checkpoints/checkpoint-{int(row['step']):06d}"
    (run_dir / "status.json").write_text(json.dumps({"state": "done", "step": 100, "steps": 100, "started": 1.0,
                                                    "updated": 2.0, "scores": records, "probe_summary": rows}),
                                         encoding="utf-8")
    return run_dir


@pytest.fixture
def env(tmp_path, monkeypatch):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    compare_page.TOKENS.clear()
    root = st.output_root()
    root.mkdir(parents=True, exist_ok=True)
    # run-x: probes p1 and p2 at steps 0 and 100. run-y: p1 (two seeds) and p2, whose records have no probe_id.
    make_run(root, "run-x", [score(0, "p1", 1), score(0, "p2", 1), score(100, "p1", 1), score(100, "p2", 1)],
             checkpoint_steps=(100,))
    make_run(root, "run-y", [score(100, "p1", 1, style_train=0.9), score(100, "p1", 2),
                             score(100, "p2", 1, probe_id=False, style_train=0.9)],
             checkpoint_steps=(100,))
    monkeypatch.setattr(state, "active_run", lambda st: (None, False), raising=False)
    yield {"root": root, "state": st, "tmp": tmp_path}


def page_module():
    """The page's current compare_page module. A finished simulation drops the page modules from sys.modules and
    the next one imports them again, so patches must go to this module, not to the one imported at the top."""
    return sys.modules["rulzmusic.webui.compare_page"]


async def open_page(user, monkeypatch, coin: bool = True, export=None):
    """Open /compare, make the blind shuffle fixed (`coin`) and, when given, replace the export command."""
    await user.open("/compare")
    cp = page_module()
    monkeypatch.setattr(cp, "coin", lambda: coin)
    if export is not None:
        monkeypatch.setattr(cp, "export_command", export)
    return cp


async def choose(user, a=("run-x", 100), b=("run-y", 100), blind: bool = False) -> None:
    """Set the A and B selects and the blind switch (the simulation cannot open a Quasar select's menu)."""
    for side, (run_name, step) in (("a", a), ("b", b)):
        next(iter(user.find(marker=f"{side}-run").elements)).set_value(run_name)
        await asyncio.sleep(0.2)
        next(iter(user.find(marker=f"{side}-step").elements)).set_value(step)
        await asyncio.sleep(0.2)
    next(iter(user.find(marker="blind").elements)).set_value(blind)

    def player_ready() -> bool:
        if not present(user, marker="compare-player"):
            return False
        player = next(iter(user.find(marker="compare-player").elements))
        return player._props["voting"] is blind  # the player of the blind (or the open) view, not the one before

    assert await wait_until(player_ready)


# ---- pure helpers -----------------------------------------------------------------------------------------------

def test_common_pairs_use_probe_id_then_probe(env):
    runs = compare_page.compare_runs(env["root"])
    assert set(runs) == {"run-x", "run-y"} and runs["run-x"]["steps"] == [0, 100]
    # run-y's p2 record has no probe_id: its `probe` is used, so it meets run-x's p2 (probe_id "p2"). Seed 2 is only in y.
    assert compare_page.common_pairs(runs["run-x"], 100, runs["run-y"], 100) == [("p1", 1), ("p2", 1)]
    assert compare_page.common_pairs(runs["run-x"], 0, runs["run-y"], 100) == [("p1", 1), ("p2", 1)]
    assert compare_page.common_pairs(runs["run-y"], 100, runs["run-y"], 100) == [("p1", 1), ("p1", 2), ("p2", 1)]


def test_runs_without_scores_are_not_listed(env):
    plain = env["root"] / "plain"
    plain.mkdir()
    (plain / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    assert "plain" not in compare_page.compare_runs(env["root"])


def test_audio_urls_are_opaque_and_only_serve_wavs_inside_runs(env):
    runs = compare_page.compare_runs(env["root"])
    tokens = compare_page.TOKENS
    for r in runs.values():
        tokens.allow_root(r["path"])
    wav = runs["run-x"]["path"] / "samples" / "step-000100" / "p1_s1.wav"
    url = tokens.url(tokens.issue(wav))
    assert url.startswith("/compare/audio/")
    for secret in ("run-x", "samples", "p1", "step", ".wav", str(env["root"])):
        assert secret not in url
    assert tokens.resolve(url.rsplit("/", 1)[1]) == wav.resolve()
    assert tokens.issue(wav) != tokens.issue(wav)  # a new token every time
    assert tokens.resolve("nonsense") is None
    outside = make_wav(env["tmp"] / "elsewhere" / "x.wav")
    assert tokens.resolve(tokens.issue(outside)) is None
    not_wav = runs["run-x"]["path"] / "status.json"
    assert tokens.resolve(tokens.issue(not_wav)) is None


def test_level_gains_turn_down_the_louder_render(env):
    quiet = make_wav(env["tmp"] / "q.wav", 0.05, seconds=2.0)
    loud = make_wav(env["tmp"] / "l.wav", 0.5, seconds=2.0)
    lq, ll = compare_page.file_lufs(quiet), compare_page.file_lufs(loud)
    assert ll > lq
    gain_loud, gain_quiet = compare_page.level_gains(ll, lq)[0], compare_page.level_gains(ll, lq)[1]
    assert gain_quiet == 1.0 and gain_loud == pytest.approx(10 ** (-(ll - lq) / 20))
    assert compare_page.level_gains(lq, ll)[0] == 1.0
    assert compare_page.level_gains(float("-inf"), -20.0) == (1.0, 1.0)  # silence cannot be levelled


# ---- votes ------------------------------------------------------------------------------------------------------

def test_tally_counts_blind_votes_only_and_the_latest_per_comparison(env):
    root = env["root"]
    x, y = {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}
    votes.record(root, x, y, "p1", 1, "a", blind=True)
    votes.record(root, x, y, "p2", 1, "b", blind=False)  # not blind: ignored
    assert votes.tally(root) == {("run-x", 100): {"wins": 1, "losses": 0, "ties": 0},
                                 ("run-y", 100): {"wins": 0, "losses": 1, "ties": 0}}
    # the same comparison again, sides swapped, other winner: it replaces the first vote
    votes.record(root, y, x, "p1", 1, "a", blind=True)
    assert votes.tally(root) == {("run-x", 100): {"wins": 0, "losses": 1, "ties": 0},
                                 ("run-y", 100): {"wins": 1, "losses": 0, "ties": 0}}
    votes.record(root, x, y, "p1", 2, "tie", blind=True)  # another seed is another comparison
    t = votes.tally(root)
    assert t[("run-x", 100)] == {"wins": 0, "losses": 1, "ties": 1} and t[("run-y", 100)]["ties"] == 1
    with pytest.raises(ValueError):
        votes.record(root, x, y, "p1", 1, "x", blind=True)
    saved = json.loads(votes.votes_path(root).read_text(encoding="utf-8"))
    assert saved[0]["a"] == x and saved[0]["probe"] == "p1" and saved[0]["blind"] is True and "time" in saved[0]


def test_votes_file_that_is_broken_counts_as_empty(env):
    votes.votes_path(env["root"]).write_text("{not json", encoding="utf-8")
    assert votes.load(env["root"]) == [] and votes.tally(env["root"]) == {}


# ---- the page ---------------------------------------------------------------------------------------------------

async def test_page_shows_side_by_side_scores_when_not_blind(env, monkeypatch):
    async with simulate() as user:
        cp = await open_page(user, monkeypatch)
        await choose(user)
        await user.should_see("p1 (seed 1)")
        await user.should_see("A: run-x - step 100")
        await user.should_see("B: run-y - step 100")
        await user.should_see("Style (train): 0.610")
        await user.should_see("Style (train): 0.900")
        await user.should_see("Style drift: 0.050 \u00b1 0.010")
        await user.should_see(compare_page.LEVEL_NOTE)
        player = next(iter(user.find(marker="compare-player").elements))
        assert player._props["labels"] == ["A", "B"] and player._props["voting"] is False
        for url in player._props["urls"]:
            assert url.startswith("/compare/audio/") and "run-" not in url and "samples" not in url
        await user.should_see("No blind votes yet.")
        await user.should_not_see("X is better")


async def test_two_identical_renders_are_refused(env, monkeypatch):
    async with simulate() as user:
        cp = await open_page(user, monkeypatch)
        for side in ("a", "b"):
            next(iter(user.find(marker=f"{side}-run").elements)).set_value("run-x")
            await asyncio.sleep(0.2)
            next(iter(user.find(marker=f"{side}-step").elements)).set_value(100)
            await asyncio.sleep(0.2)
        await user.should_see("Pick two different renders")


async def test_blind_mode_hides_labels_and_scores_and_records_the_right_winner(env, monkeypatch):
    root = env["root"]
    async with simulate() as user:
        cp = await open_page(user, monkeypatch)
        await choose(user, blind=True)
        player = next(iter(user.find(marker="compare-player").elements))
        assert player._props["labels"] == ["X", "Y"] and player._props["voting"] is True
        await user.should_see("X is better")
        await user.should_see("Y is better")
        await user.should_see("Same")
        # hidden while blind: scores, step summaries, the run and step labels of the renders, the tally
        for hidden in ("Style (train)", "Step summary", "A: run-x", "B: run-y", "Votes", "No blind votes yet."):
            await user.should_not_see(hidden)
        # the coin is True, so X is B (run-y). Choosing X means B wins.
        user.find(marker="vote-x").click()
        await user.should_see("You voted: B is better", retries=50)
        await user.should_see("X was run-y - step 100")
        await user.should_see("Y was run-x - step 100")
        assert await wait_until(lambda: bool(votes.load(root)))
        v = votes.load(root)[0]
        assert v["winner"] == "b" and v["blind"] is True and (v["probe"], v["seed"]) == ("p1", 1)
        assert v["a"] == {"run": "run-x", "step": 100} and v["b"] == {"run": "run-y", "step": 100}
        # a second click for the same pair does not add another vote
        user.find(marker="vote-y").click()
        await asyncio.sleep(0.3)
        assert len(votes.load(root)) == 1
        # the next pair keeps A and B and moves on; with the coin False, Y is B and "Y is better" means B again
        monkeypatch.setattr(cp, "coin", lambda: False)
        user.find(marker="next-pair").click()
        await user.should_see("p2 (seed 1)", retries=50)
        assert await wait_until(lambda: present(user, marker="vote-y"))
        user.find(marker="vote-y").click()
        assert await wait_until(lambda: len(votes.load(root)) == 2)
        assert votes.load(root)[1]["winner"] == "b" and votes.load(root)[1]["probe"] == "p2"
        await user.should_see("That was the last pair.")
        # leaving blind mode shows the tally
        next(iter(user.find(marker="blind").elements)).set_value(False)
        await user.should_see("Wins 2  Losses 0  Ties 0", retries=50)
        await user.should_see("Wins 0  Losses 2  Ties 0")


async def test_same_vote_is_a_tie(env, monkeypatch):
    async with simulate() as user:
        cp = await open_page(user, monkeypatch)
        await choose(user, blind=True)
        user.find(marker="vote-same").click()
        await user.should_see("You voted: same", retries=50)
        assert votes.load(env["root"])[0]["winner"] == "tie"


def write_fake_exporter(tmp: Path) -> tuple[Path, Path]:
    log = tmp / "export-calls.txt"
    script = tmp / "fake_export.py"
    script.write_text(
        "import json, sys\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "print(json.dumps({'lora': sys.argv[1] + '/chosen.safetensors', 'peft_folder': sys.argv[1] + '/chosen_peft',"
        " 'step': int(sys.argv[2])}))\n", encoding="utf-8")
    return script, log


async def test_keep_this_one_runs_the_export_and_shows_the_paths(env, monkeypatch):
    root = env["root"]
    script, log = write_fake_exporter(env["tmp"])
    export = lambda run_dir, step: [sys.executable, str(script), str(run_dir), str(step)]  # noqa: E731
    x, y = {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}
    votes.record(root, x, y, "p1", 1, "a", blind=True)
    async with simulate() as user:
        cp = await open_page(user, monkeypatch, export=export)
        await choose(user)
        await user.should_see("Wins 1  Losses 0  Ties 0", retries=50)
        # the step-0 render of run-x has no checkpoint; only steps whose folder holds state.json get a button
        user.find(marker="keep-run-x-100").click()
        await user.should_see("chosen_peft", retries=100)
        calls = log.read_text(encoding="utf-8").splitlines()
        assert len(calls) == 1 and calls[0].endswith(" 100") and str(root / "run-x") in calls[0]
        btn = next(iter(user.find(marker="keep-run-x-100").elements))
        assert btn.enabled


async def test_keep_shows_the_error_of_a_failed_export(env, monkeypatch):
    script = env["tmp"] / "bad_export.py"
    script.write_text("import sys\nprint('no state.json in that checkpoint', file=sys.stderr)\nsys.exit(1)\n",
                      encoding="utf-8")
    export = lambda run_dir, step: [sys.executable, str(script)]  # noqa: E731
    votes.record(env["root"], {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}, "p1", 1, "b", blind=True)
    async with simulate() as user:
        cp = await open_page(user, monkeypatch, export=export)
        await choose(user)
        await user.should_see("Wins 1", retries=50)
        user.find(marker="keep-run-y-100").click()
        await user.should_see("Export failed: no state.json in that checkpoint", retries=100)


async def test_keep_refuses_while_the_run_is_training(env, monkeypatch):
    script, log = write_fake_exporter(env["tmp"])
    export = lambda run_dir, step: [sys.executable, str(script), str(run_dir), str(step)]  # noqa: E731
    monkeypatch.setattr(state, "active_run", lambda st: (env["root"] / "run-x", True), raising=False)
    votes.record(env["root"], {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}, "p1", 1, "a", blind=True)
    async with simulate() as user:
        cp = await open_page(user, monkeypatch, export=export)
        await choose(user)
        await user.should_see("Wins 1", retries=50)
        user.find(marker="keep-run-x-100").click()
        await user.should_see("This run is still training", retries=50)
        assert not log.exists()
        # the other run is not the one training: it can be kept
        user.find(marker="keep-run-y-100").click()
        await user.should_see("chosen_peft", retries=100)
        assert len(log.read_text(encoding="utf-8").splitlines()) == 1


async def test_only_the_top_keepable_row_is_primary_and_a_long_error_has_its_own_line(env, monkeypatch):
    root = env["root"]
    script = env["tmp"] / "bad_export.py"
    long_path = "C:/" + "very_long_folder_name/" * 12 + "checkpoint"
    script.write_text(f"import sys\nprint('cannot read {long_path}', file=sys.stderr)\nsys.exit(1)\n", encoding="utf-8")
    export = lambda run_dir, step: [sys.executable, str(script)]  # noqa: E731
    x, y = {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}
    votes.record(root, x, y, "p1", 1, "b", blind=True)  # run-y ranks first
    async with simulate() as user:
        cp = await open_page(user, monkeypatch, export=export)
        await choose(user)
        await user.should_see("Wins 1", retries=50)
        first = next(iter(user.find(marker="keep-run-y-100").elements))
        second = next(iter(user.find(marker="keep-run-x-100").elements))
        assert first._props.get("color") == "primary" and "rz-secondary" not in first.classes
        assert "rz-secondary" in second.classes
        user.find(marker="keep-run-y-100").click()
        await user.should_see("Export failed: cannot read", retries=100)
        note = next(iter(user.find(marker="keep-note-run-y-100").elements))
        assert "rz-err" in note.classes and note._style.get("overflow-wrap") == "anywhere"
        # the note sits in its own row under the tally row, not beside the run name
        row = note.parent_slot.parent
        assert "w-full" in row.classes
