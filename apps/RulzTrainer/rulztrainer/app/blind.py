"""Blind compare and Your votes for the new UI (docs/new-ui-contract.md, "Phase 4, release 4b").

The pairs come from the same builder the classic page uses (blindpairs.blind_pairs_from_history), and a vote is written
with votes.record_ex under the same items (the history record id and the step), the same probe kind and seed, so both
pages read and tally one file. A session lives in this server process only (2 hours without use, at most 20); the side
flip of each pair, the run names and every path stay on the server. The pictures are served by opaque tokens.

The logic is plain classes (BlindSessions, votes_summary) so tests can run it without HTTP; `register` adds the routes.
Every route is a plain def (the worker pool): building pairs and the votes file are disk reads."""
from __future__ import annotations

import os
import random
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from rulztrainer import votes

from .answers import JSONResponse
from . import blindpairs
from .runs import contained
from .security import ApiError

SESSION_TTL = 2 * 3600  # seconds without use before a session is dropped
SESSION_MAX = 20  # sessions kept; the oldest (by last use) is dropped for a new one
CHOICES = ("x", "y", "same", "bad", "skip")
COMPARE_MAX = 12
IMG_PATH = "/api/v1/compare/blind/img/"
NO_RECORD = "Blind compare needs the run's kept pictures in its run record"
NO_PAIRS = "These two have no probe pictures in common"
NO_TEST_PAIRS = "These two columns have no picture of the same prompt and seed in common."
MOVED_GONE = ("This blind compare ended because the run records folder was changed. Votes already cast are kept.")
BUSY_TEXT = votes.VotesBusy.BUSY
SESSION_GONE = ("This blind compare ended (the Trainer restarted or it sat unused). Votes already cast are kept.")


def coin() -> bool:
    """Whether a pair's second picture is shown as X (tests replace this)."""
    return random.SystemRandom().random() < 0.5


class BlindError(Exception):
    """An answer instead of a result: status, code, message, and extra keys for the body (the current pair, say)."""

    def __init__(self, status: int, code: str, message: str, extra: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.extra = status, code, message, extra or {}


class Pair:
    def __init__(self, n: int, raw: dict, flip: bool):
        self.id = f"p{n + 1}"
        self.a, self.b = raw["a"], raw["b"]  # a = the first side the caller named (X-side before the flip)
        self.prompt, self.seed = raw["prompt"], raw["seed"]
        self.flip = flip  # True: X shows b, Y shows a
        self.revealed = False
        self.tokens: tuple[str, str] | None = None
        self.title = raw.get("title")  # a Test LoRAs pair's own text ("Prompt 2, seed 1"), else None

    def side(self, which: str) -> dict:
        """The side shown as "x" or "y"."""
        return self.b if (which == "x") == self.flip else self.a

    def label(self) -> str:
        """The text under a picture before the vote: the probe's kind and seed (a test pair: its prompt's number and
        seed), never a run name or path."""
        if self.title:
            return str(self.title)
        kind = str(self.prompt or "probe")
        return f"{kind[:1].upper()}{kind[1:]} probe" + ("" if self.seed is None else f", seed {self.seed}")


class Answer:
    def __init__(self, pair_id: str, choice: str, body: dict):
        self.pair_id, self.choice, self.body = pair_id, choice, body


class Session:
    def __init__(self, sid: str, pairs: list[Pair], root: Path, now: float, resolve=None):
        self.id, self.pairs, self.root = sid, pairs, root  # root: the history folder captured when it was built
        # resolve(rel) -> Path | None: where a test session's pictures are found (webui.lt_confined_file bound to the
        # test folder); None: under root, the history folder (a run session). The votes go under root either way.
        self.resolve = resolve
        self.root_key = BlindSessions._key(root)
        self.index = 0
        self.last = now
        self.counts = {"x": 0, "y": 0, "same": 0, "bad": 0, "skip": 0}
        self.previous: Answer | None = None
        self.lock = threading.Lock()

    @property
    def total(self) -> int:
        return len(self.pairs)

    def current(self) -> Pair | None:
        return self.pairs[self.index] if self.index < len(self.pairs) else None


class BlindSessions:
    """The sessions of one server process, with their picture tokens. `clock` is injectable for tests."""

    def __init__(self, history_root, clock=time.time, ttl: int = SESSION_TTL, cap: int = SESSION_MAX):
        self.history_root = history_root  # a callable: the Previous Runs folder
        self.clock, self.ttl, self.cap = clock, ttl, cap
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._tokens: dict[str, tuple[str, str]] = {}  # token -> (session id, the picture's path under the history folder)

    # ---- the table of sessions

    def _purge(self, now: float) -> None:
        for sid in [s for s, v in self._sessions.items() if now - v.last > self.ttl]:
            self._drop(sid)

    def _drop(self, sid: str) -> None:
        self._sessions.pop(sid, None)
        for t in [t for t, (s, _) in self._tokens.items() if s == sid]:
            del self._tokens[t]

    @staticmethod
    def _key(root) -> str:
        try:
            return os.path.normcase(str(Path(root).resolve()))
        except (OSError, RuntimeError):
            return os.path.normcase(str(root))

    def _moved(self, s: Session) -> bool:
        """The Previous Runs folder is no longer the one this session was built from (callers hold the lock)."""
        try:
            return self._key(self.history_root()) != s.root_key
        except Exception:  # noqa: BLE001
            return True

    def get(self, sid: str) -> Session:
        with self._lock:
            now = self.clock()
            self._purge(now)
            s = self._sessions.get(str(sid))
            if s is None:
                raise BlindError(404, "session_gone", SESSION_GONE)
            if self._moved(s):  # the pictures and votes belong to the folder it was built from: end it
                self._drop(s.id)
                raise BlindError(404, "session_gone", MOVED_GONE)
            s.last = now
            self._sessions.move_to_end(s.id)
            return s

    def end(self, sid: str) -> bool:
        """End a session (Stop, Done, the view closed): its pictures stop being served. True if there was one."""
        with self._lock:
            had = str(sid) in self._sessions
            self._drop(str(sid))
            return had

    def count(self) -> int:
        with self._lock:
            self._purge(self.clock())
            return len(self._sessions)

    def picture(self, token: str) -> Path | None:
        """The picture file of a live session's token (it counts as the session's use), else None. The file is found
        under the history folder the session was BUILT from (never the current setting) with the run-file safety; if
        the Previous Runs folder has changed since, the session ends (BlindError session_gone) and nothing is served."""
        with self._lock:
            now = self.clock()
            self._purge(now)
            found = self._tokens.get(str(token))
            if found is None:
                return None
            s = self._sessions.get(found[0])
            if s is None:
                return None
            if self._moved(s):
                self._drop(s.id)
                raise BlindError(404, "session_gone", MOVED_GONE)
            s.last = now
            if s.resolve is not None:
                return s.resolve(found[1])
            return contained(s.root, found[1])

    # ---- building

    def create(self, rec_x: dict, step_x: int, rec_y: dict, step_y: int) -> dict:
        """A session over the two sides' kept probe pictures (the records are Previous Runs records). Returns the
        first answer {session, total, index, pair, counts}."""
        if rec_x.get("id") == rec_y.get("id") and step_x == step_y:
            raise BlindError(400, "bad_request", "Pick two different runs or two different steps.")
        root = Path(self.history_root())
        raw = []
        for p in blindpairs.blind_pairs_from_history(rec_x, step_x, rec_y, step_y, root=root):
            rels = []
            for side in ("a", "b"):  # a record's file name never leaves the history folder (links followed)
                try:
                    rel = Path(p[side]["path"]).relative_to(root).as_posix()
                except ValueError:
                    break
                if contained(root, rel) is None:
                    break
                rels.append(rel)
            if len(rels) == 2:
                p["a"] = {**p["a"], "rel": rels[0]}
                p["b"] = {**p["b"], "rel": rels[1]}
                raw.append(p)
        if not raw:
            raise BlindError(409, "no_pairs", NO_PAIRS)
        return self._open(raw, root, None)

    def create_test(self, results: dict, col_x: dict, col_y: dict, test_dir, test_id: str, resolve) -> dict:
        """A session over two columns ({"contestant", "strength"}) of one Test LoRAs test: the pairs of
        blindpairs.blind_pairs_from_test (the classic tab's), one per (prompt index, seed) both columns have a picture
        of. The votes are votes.test_item(test_id, contestant, strength) with the prompt as str(index), written to the
        Previous Runs folder like the run votes. resolve(rel): the picture file of `rel` (images/...) in the test folder,
        else None (webui.lt_confined_file bound to that folder); a picture it refuses never becomes a pair."""
        if blindpairs.test_strength_key(col_x["strength"]) == blindpairs.test_strength_key(col_y["strength"]) \
                and col_x["contestant"] == col_y["contestant"]:
            raise BlindError(400, "bad_request", "Pick two different columns.")
        root = Path(self.history_root())
        raw = []
        for p in blindpairs.blind_pairs_from_test(results, col_x, col_y, test_dir, test_id=test_id):
            if resolve(p["a"]["rel"]) is None or resolve(p["b"]["rel"]) is None:
                continue
            try:
                n = int(p["prompt"]) + 1
            except (TypeError, ValueError):
                n = None
            p["title"] = (f"Prompt {n}" if n is not None else "Prompt") + \
                ("" if p["seed"] is None else f", seed {p['seed']}")
            raw.append(p)
        if not raw:
            raise BlindError(409, "no_pairs", NO_TEST_PAIRS)
        return self._open(raw, root, resolve)

    def _open(self, raw: list[dict], root: Path, resolve) -> dict:
        pairs = [Pair(i, p, bool(coin())) for i, p in enumerate(raw)]
        with self._lock:
            now = self.clock()
            self._purge(now)
            while len(self._sessions) >= self.cap:
                self._drop(next(iter(self._sessions)))
            sid = secrets.token_urlsafe(18)
            s = Session(sid, pairs, root, now, resolve)
            self._sessions[sid] = s
        with s.lock:
            return {"session": sid, **self._state(s)}

    # ---- what a client sees

    def _tokens_of(self, s: Session, pair: Pair) -> tuple[str, str]:
        if pair.tokens is None:
            toks = []
            with self._lock:
                for which in ("x", "y"):
                    t = secrets.token_urlsafe(24)
                    self._tokens[t] = (s.id, pair.side(which)["rel"])
                    toks.append(t)
            pair.tokens = (toks[0], toks[1])
        return pair.tokens

    def _pair_view(self, s: Session, pair: Pair) -> dict:
        x, y = self._tokens_of(s, pair)
        return {"id": pair.id, "label": pair.label(), "x_img": IMG_PATH + x, "y_img": IMG_PATH + y}

    def _state(self, s: Session) -> dict:
        """The answer a client needs to continue: {total, index, counts, pair} or, when done, {total, index, counts,
        done: true}. A revealed current pair also carries its names."""
        cur = s.current()
        out = {"total": s.total, "index": s.index, "counts": dict(s.counts)}
        if cur is None:
            return {**out, "done": True, "pair": None}
        out.update(done=False, pair=self._pair_view(s, cur), revealed=cur.revealed)
        if cur.revealed:
            out["names"] = {"x": cur.side("x")["label"], "y": cur.side("y")["label"]}
        return out

    def state(self, sid: str) -> dict:
        s = self.get(sid)
        with s.lock:
            return self._state(s)

    # ---- acting

    def _stale(self, s: Session) -> BlindError:
        return BlindError(409, "stale", "That pair is not the current one.", self._state(s))

    def reveal(self, sid: str, pair_id) -> dict:
        s = self.get(sid)
        with s.lock:
            cur = s.current()
            if cur is None or cur.id != pair_id:
                raise self._stale(s)
            cur.revealed = True  # any reveal makes this pair's vote unblind, even when the names are hidden again
            return {"x": cur.side("x")["label"], "y": cur.side("y")["label"]}

    def vote(self, sid: str, pair_id, choice) -> dict:
        if choice not in CHOICES:
            raise BlindError(400, "bad_request", f"choice must be one of {', '.join(CHOICES)}.")
        s = self.get(sid)
        with s.lock:
            cur = s.current()
            if cur is None or cur.id != pair_id:
                prev = s.previous
                if prev is not None and prev.pair_id == pair_id and prev.choice == choice:
                    return prev.body  # a retry of the answer already given
                raise self._stale(s)
            kept = None
            names = None
            if choice != "skip":
                winner = {"same": "tie", "bad": "bad"}.get(choice)
                if winner is None:  # X shows the first side unless the pair is flipped; Y the other
                    winner = "a" if (choice == "x") != cur.flip else "b"
                try:
                    _, kept = votes.record_ex(cur.a["item"], cur.b["item"], cur.prompt, cur.seed, winner,
                                              not cur.revealed,
                                              {"a": cur.a.get("scores"), "b": cur.b.get("scores")}, root=s.root)
                except votes.VotesBusy as e:
                    raise BlindError(503, "votes_busy", BUSY_TEXT) from e
                except votes.VotesUnreadable as e:
                    raise BlindError(503, "votes_unreadable",
                                     f"Your votes file could not be read, so this vote was not saved. {e.detail}".strip()
                                     ) from e
                except OSError as e:
                    raise BlindError(500, "votes_write", f"The vote could not be saved: {e}") from e
                names = {"x": cur.side("x")["label"], "y": cur.side("y")["label"]}
            s.counts[choice] += 1
            s.index += 1
            body = {**self._state(s), "names": names, "kept": kept.name if kept is not None else None,
                    "voted": choice != "skip"}
            # the names of the answered pair belong to that answer; the next pair's own `names` (only when revealed) is
            # replaced here by the answered pair's
            s.previous = Answer(cur.id, choice, body)
            return body


# ---------------------------------------------------------------- Your votes


def vote_item_text(item: dict, names: dict, test_label=None) -> str:
    """What a vote's item is called in the tables (the classic's text): a run at a step, or a Test LoRAs column.
    test_label(item): a readable name for a Test LoRAs column (testroutes.vote_test_labeler: the test's name, the
    LoRA's label and the strength, from the test's folder here), or None when the test is gone: the classic text."""
    if item.get("kind") == "test":
        if test_label is not None:
            try:
                got = test_label(item)
            except Exception:  # noqa: BLE001  (a broken test folder: the classic text)
                got = None
            if got:
                return got
        return f"Test {item.get('test')} · {item.get('contestant')} at strength {float(item.get('strength', 0)):.2f}"
    run = item.get("run")
    name = names.get(run)
    if name is None:  # a race configuration's vote key (`<race record id>~<name>`): "<race label>: <name>"
        from .subruns import vote_parent

        got = vote_parent(run)
        if got is not None and got[0] in names:
            name = f"{names[got[0]]}: {got[1]}"
    return f"{name or 'a removed run'} step {int(item.get('step', 0)):,}"


def _pct(share) -> str:
    return "-" if share is None else f"{share:.0%}"


def votes_summary(root, record_ids: set[str] | None, names: dict, test_label=None) -> dict:
    """Your votes as the classic panel shows them. record_ids: the history record ids whose votes to show (None: all
    votes, Test LoRAs votes included). Rows: {"key", "item" (text), "run" (record id or None), "step", "wins",
    "losses", "ties", "bad", "share" (0-1 or None), "share_text"}, sorted by wins minus losses, then wins."""
    base = Path(root)
    try:
        everything = votes.load_strict(base)
        unreadable = None
    except votes.VotesUnreadable as e:
        everything = []
        unreadable = {"reason": "corrupt" if e.corrupt else "locked",
                      "message": "Your votes file could not be read, so no votes are shown."}
    kept_aside = votes.moved_aside(base)

    def mine(item: dict) -> bool:
        return record_ids is not None and item.get("kind") == "probe" and item.get("run") in record_ids

    shown = everything if record_ids is None else [v for v in everything
                                                   if mine(v.get("a") or {}) or mine(v.get("b") or {})]
    rows = []
    for key, t in votes.tally(shown).items():
        if record_ids is not None and not mine(t["item"]):
            continue
        total = t["wins"] + t["losses"] + t["ties"]
        item = t["item"]
        share = t["wins"] / total if total else None
        rows.append({"key": key, "item": vote_item_text(item, names, test_label),
                     "run": item.get("run") if item.get("kind") == "probe" else None,
                     "step": item.get("step") if item.get("kind") == "probe" else None,
                     "wins": t["wins"], "losses": t["losses"], "ties": t["ties"], "bad": t["bad"], "share": share,
                     "share_text": _pct(share)})
    rows.sort(key=lambda r: (-(r["wins"] - r["losses"]), -r["wins"], r["item"]))
    agree = votes.agreement(shown)
    comb = agree["combined"]
    return {"rows": rows, "counted": len(votes.latest_blind(shown)),
            "unblind": sum(1 for v in shown if v.get("blind") is not True), "total": len(everything),
            "all": record_ids is None,
            "agreement": {k: {**a, "share_text": _pct(a["share"])} for k, a in agree.items()},
            "combined_sentence": (f"Combined agreed with you on {comb['agree']} of {comb['n']} votes "
                                  f"({comb['share']:.0%})." if comb["n"] else ""),
            "unreadable": unreadable, "kept_aside": kept_aside}


# ---------------------------------------------------------------- the routes


def register(api, ui, *, json_body, error, send_file, inline_types: dict, file_headers: dict, no_store: dict) -> None:
    sessions = BlindSessions(ui.resolver.history_root)
    ui.blind = sessions

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def failed(e: BlindError) -> Response:
        return reply({"error": e.code, "message": e.message, **e.extra}, e.status)

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return body

    def record_of(run_id) -> dict | None:
        """The Previous Runs record of a run id (`history:<id>`, or a `local:` id a record holds), else None. A race
        configuration's (release 4e): its own view of the record (its kept pictures only, subruns.py) with "id" its
        vote key (`<race record id>~<name>`), so its pairs and votes are its own and two configurations of one race
        at one step are two sides. That copy is used for the pairs only and never written."""
        if not isinstance(run_id, str):
            return None
        run = ui.resolver.resolve_any(run_id)
        if run is None or not isinstance(run.record, dict):
            return None
        if getattr(run, "subrun", False):
            key = run.vote_key
            return {**run.record, "id": key} if key else None
        return run.record

    def side_of(body, name: str) -> tuple[dict, int]:
        s = body.get(name)
        if not isinstance(s, dict):
            raise ApiError(400, "bad_request", f"Give {name}: {{run, step}}.")
        step = s.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            raise ApiError(400, "bad_request", f"{name}.step must be a whole number.")
        rec = record_of(s.get("run"))
        if rec is None:
            if ui.resolver.resolve_any(s.get("run")) is None:
                raise ApiError(404, "run", "No such run.")
            raise ApiError(409, "no_record", NO_RECORD)
        return rec, step

    @api.get("/compare/blind/options")
    def api_blind_options(runs: str = "") -> Response:
        """The runs a Blind compare chooser offers: per id {id, ok, note, steps (with kept probe pictures), default}."""
        ids = list(dict.fromkeys(p.strip() for p in str(runs).split(",") if p.strip()))
        if not ids:
            raise ApiError(400, "bad_request", "Give the runs: ?runs=id1,id2.")
        if len(ids) > COMPARE_MAX:
            raise ApiError(400, "bad_request", f"At most {COMPARE_MAX} runs.")
        out = []
        for rid in ids:
            rec = record_of(rid)
            steps = blindpairs.blind_steps(rec) if rec else []
            note = "" if steps else (NO_RECORD if rec is None else "No kept probe pictures")
            out.append({"id": rid, "ok": bool(steps), "note": note, "steps": steps,
                        "default": blindpairs.default_blind_step(rec) if rec else None})
        return reply({"runs": out})

    @api.get("/compare/blind/img/{token}")
    def api_blind_img(token: str, request: Request) -> Response:
        try:
            real = sessions.picture(token)
        except BlindError as e:
            return failed(e)
        media = inline_types.get(real.suffix.lower()) if real is not None else None
        if real is None or media is None or not media.startswith("image/"):
            return error(404, "not_found", "No such picture.")
        return send_file(real, request, media, file_headers)

    @api.post("/compare/blind")
    def api_blind_start(body=Depends(json_body)) -> Response:
        b = as_dict(body)
        rec_x, step_x = side_of(b, "x")
        rec_y, step_y = side_of(b, "y")
        try:
            return reply(sessions.create(rec_x, step_x, rec_y, step_y))
        except BlindError as e:
            return failed(e)

    @api.get("/compare/blind/{session}")
    def api_blind_state(session: str) -> Response:
        try:
            return reply(sessions.state(session))
        except BlindError as e:
            return failed(e)

    @api.delete("/compare/blind/{session}")
    def api_blind_end(session: str) -> Response:
        """End a session (Stop, Done, the view closed): its picture tokens stop working. Safe to repeat."""
        return reply({"ended": sessions.end(session)})

    @api.post("/compare/blind/{session}/reveal")
    def api_blind_reveal(session: str, body=Depends(json_body)) -> Response:
        try:
            return reply(sessions.reveal(session, as_dict(body).get("pair")))
        except BlindError as e:
            return failed(e)

    @api.post("/compare/blind/{session}/vote")
    def api_blind_vote(session: str, body=Depends(json_body)) -> Response:
        b = as_dict(body)
        try:
            return reply(sessions.vote(session, b.get("pair"), b.get("choice")))
        except BlindError as e:
            return failed(e)

    @api.get("/compare/votes")
    def api_votes(runs: str = "") -> Response:
        ids = list(dict.fromkeys(p.strip() for p in str(runs).split(",") if p.strip()))
        if len(ids) > COMPARE_MAX:
            raise ApiError(400, "bad_request", f"At most {COMPARE_MAX} runs.")
        record_ids = None
        if ids:
            record_ids = {r["id"] for r in (record_of(i) for i in ids) if r is not None}
        index_records = ui.resolver.history()[0]
        from .comparescale import history_label

        names = {r.get("id"): history_label(r) for r in index_records}
        from .testroutes import vote_test_labeler

        return reply(votes_summary(ui.resolver.history_root(), record_ids, names,
                                   vote_test_labeler(getattr(ui.hooks, "tester", None))))

    @api.post("/compare/votes/clear")
    def api_votes_clear(body=Depends(json_body)) -> Response:
        if as_dict(body).get("confirm") is not True:
            raise ApiError(400, "bad_request", "Send {\"confirm\": true} to forget every vote.")
        try:
            n, kept = votes.clear_ex(ui.resolver.history_root())
        except votes.VotesBusy as e:
            raise ApiError(503, "votes_busy", BUSY_TEXT) from e
        except votes.VotesUnreadable as e:
            raise ApiError(503, "votes_unreadable",
                           f"Your votes file could not be read, so nothing was changed. {e.detail}".strip()) from e
        return reply({"forgotten": n, "kept": kept.name if kept is not None else None})
