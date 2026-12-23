"""Copies that are kept on purpose (the standard-library scripts and the stdin watch of the score command must not import
the app) give the same answers as the code they copy. test_safe_names.py checks each safe-name copy against one table
of names; these tests set the copies against each other, on more inputs than that table, so a change to one shows up
here when the other is not changed with it."""
import ast
import itertools
import os
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files as files  # noqa: E402
import rulz_remote as remote  # noqa: E402

from rulztrainer import hfzip, renderhelper, safenames, scorecli  # noqa: E402


def _body_without_docstring(fn: ast.FunctionDef) -> str:
    body = fn.body[1:] if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) else fn.body
    return "\n".join(ast.dump(n) for n in body)


def _function(module, name: str) -> ast.FunctionDef:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


# ---------------------------------------------------------------- scorecli.watch_stdin and renderhelper.watch_stdin


def test_the_two_stdin_watches_are_the_same_code():
    assert scorecli.STDIN_POLL == renderhelper.STDIN_POLL
    for name in ("watch_stdin", "_win_pipe_state"):
        assert _body_without_docstring(_function(scorecli, name)) == _body_without_docstring(_function(renderhelper, name)), name


def _watch(fn, stdin, *, stop_first=False):
    """(returned in time, stop set) after fn(stop, poll) ran against `stdin` for at most 10 s."""
    stop = threading.Event()
    if stop_first:
        stop.set()
    t = threading.Thread(target=fn, args=(stop, 0.01), daemon=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "stdin", stdin)
        t.start()
        t.join(10)
        return not t.is_alive(), stop.is_set()


def _scenario(name, tmp_path):
    """(stdin, after) for one way stdin can be; `after` runs while the watch looks (closes the pipe), `cleanup` frees it."""
    if name == "no stdin":
        def fileno():
            raise ValueError("I/O operation on closed file")
        return SimpleNamespace(fileno=fileno), None, lambda: None
    if name == "a file":
        f = open(tmp_path / "in.txt", "wb+")
        f.write(b"x")
        f.seek(0)
        return f, None, f.close
    r, w = os.pipe()
    if name == "pipe closed before":
        os.close(w)
        return SimpleNamespace(fileno=lambda: r), None, lambda: os.close(r)
    if name == "pipe with data then closed":
        os.write(w, b"abc")
        os.close(w)
        return SimpleNamespace(fileno=lambda: r), None, lambda: os.close(r)
    assert name == "pipe closed later"
    closer = threading.Timer(0.2, os.close, args=(w,))
    return SimpleNamespace(fileno=lambda: r), closer, lambda: os.close(r)


@pytest.mark.parametrize("scenario", ["no stdin", "a file", "pipe closed before", "pipe with data then closed",
                                      "pipe closed later"])
def test_the_two_stdin_watches_do_the_same_with_the_same_stdin(scenario, tmp_path):
    answers = []
    for fn in (scorecli.watch_stdin, renderhelper.watch_stdin):
        stdin, closer, cleanup = _scenario(scenario, tmp_path)
        try:
            if closer:
                closer.start()
            answers.append(_watch(fn, stdin))
        finally:
            cleanup()
    assert answers[0] == answers[1], answers
    # a closed pipe stops it; no stdin and (on Windows) a file that is no pipe leave it running, as there is nothing to watch
    stops = {"no stdin": False, "a file": sys.platform != "win32"}
    assert answers[0] == (True, stops.get(scenario, True))


@pytest.mark.skipif(sys.platform != "win32", reason="the polling loop is the Windows branch")
def test_the_two_stdin_watches_stop_polling_when_asked_to():
    answers = []
    for fn in (scorecli.watch_stdin, renderhelper.watch_stdin):
        r, w = os.pipe()  # a pipe that stays open and silent
        try:
            answers.append(_watch(fn, SimpleNamespace(fileno=lambda: r), stop_first=True))
        finally:
            os.close(r)
            os.close(w)
    assert answers == [(True, True), (True, True)]


# ---------------------------------------------------------------- safenames.py and scripts/vast/rulz_remote.py

PARTS = ["a", "run", "CON", "con.txt", "Nul.png", "COM1", "com10", "lpt" + chr(0xB3), "a.", "a ", "x:y", "..", ".", "",
         "A\x01", "ok name (2)", "NUL.tar.gz", "aux ", "C:", "conin$", "..."]
SEPARATORS = ["/", "\\"]


def _names():
    out = [None, 3, b"a", "", "/", "\\", "//server/share/x", "\\\\server\\share\\x", "\\\\?\\C:\\x", "C:x", "C:/x",
           "/etc/passwd", "run/a\nb", "run/a\0b"]
    for n in (1, 2, 3):
        for combo in itertools.product(PARTS, repeat=n):
            out.append("/".join(combo))
    for combo in itertools.product(PARTS, repeat=2):
        out.append("\\".join(combo))
        out.append("/" + "/".join(combo))
    return out


def test_the_device_names_are_the_same_in_both_copies():
    assert safenames.WINDOWS_DEVICES == remote.WINDOWS_DEVICES
    assert safenames._SUPERSCRIPTS == remote._SUPERSCRIPTS


def test_both_copies_judge_every_part_and_path_alike():
    names = _names()
    assert len(names) > 9000
    for part in PARTS + [None, 3]:
        assert safenames.windows_safe_part(part) is remote.windows_safe_part(part), part
    differ = [n for n in names if safenames.safe_relative(n) is not remote.safe_relative(n)]
    assert differ == []
    assert sum(1 for n in names if safenames.safe_relative(n)) > 100  # (and the table has plain names in it)


def test_both_copies_refuse_a_listing_with_the_same_words():
    listings = [[], "a list", None, {"path": "a", "size": 1}, [3], [None], [{"size": 1}], [{"path": 3, "size": 1}]]
    for name in _names()[::23]:
        listings.append([{"path": name, "size": 1}])
        listings.append([{"path": "run/a.png", "size": 2}, {"path": name, "size": 1}])
    for size in (True, False, "1", None, 1.5, 0, -1, 10**12):
        listings.append([{"path": "run/a.png", "size": size}])
    for under in (None, "run", "other", "Run"):
        for listing in listings:
            assert safenames.listing_problem(listing, under) == remote.listing_problem(listing, under), (listing, under)


# ---------------------------------------------------------------- hfzip.hf_token and scripts/vast/rulz_files.py


def _hf_module(get_token):
    mod = types.ModuleType("huggingface_hub")
    mod.get_token = get_token
    return mod


def _raise():
    raise RuntimeError("no store")


@pytest.mark.parametrize("env", [None, "", "   ", "hf_env", "  hf_spaced \n"])
@pytest.mark.parametrize("stored", ["hf_saved", "", None, "  ", _raise, "missing"])
def test_both_hf_token_readers_pick_the_same_token(env, stored, monkeypatch):
    if env is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", env)
    if stored == "missing":  # huggingface_hub not installed
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    else:
        monkeypatch.setitem(sys.modules, "huggingface_hub", _hf_module(stored if callable(stored) else lambda: stored))
    assert hfzip.hf_token() == files.hf_token()
    if (env or "").strip():
        assert hfzip.hf_token() == env.strip()
