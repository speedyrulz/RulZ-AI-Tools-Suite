"""Worker processes that render, tokenize and label the conversations of a large source, a group of rows at a time.

    if n := workers(src):  # worth it?
        for encoded, later in encode(groups, tokenizer, n, max_tokens=..., long_sessions=..., messages=False): ...

What takes the time of a data build is cutting.encode_conversation and later_parts, row by row and each on its own, in
Python. So they can run anywhere; everything that depends on the order of the rows (ids already seen, copies, the
split, the report) stays in the process that builds. The results come in the order of the rows and are those of the same
two functions with the same tokenizer (pickled), so a build is the same with and without workers.

They are plain processes (`python -m rulzllm.data.pool`) that talk over their stdin and stdout, not multiprocessing's:
those import the main module again, which for the trainer means torch in each of them. A worker never imports torch
(here transformers needs it for nothing), so it takes about 70 MB and the tokenizer.

A worker ends when its stdin does. That is also what happens when the building process is killed, in whatever way, so
no worker is left behind; it is noticed while a group is being worked on too. Anything that goes wrong here is a
PoolError, and the caller goes on in its own process with the rows it has no answer for.
"""
from __future__ import annotations

import dataclasses
import os
import pickle
import queue
import subprocess
import sys
import threading
from array import array
from collections import deque
from concurrent.futures import Future, wait
from pathlib import Path

from .. import system
from . import cutting, formats

LEAST_BYTES = 8 * 1024 ** 2  # a smaller source is done before the workers would have paid for their start
MOST_WORKERS = 6
WORKER_BYTES = 1024 ** 3  # free RAM per worker (it takes 0.2 to 0.3 GB with a tokenizer of 150,000 tokens or more)
START_SECONDS = 120.0  # a worker that has not loaded the tokenizer by then is given up
APP_DIR = Path(__file__).resolve().parents[2]  # the folder that holds the rulzllm package


class PoolError(RuntimeError):
    """The workers could not be started or one of them failed (the message says why)."""


def workers(src) -> int:
    """How many workers to start for a source (formats.SourceRead); 0 when it is too small, or the PC has not the cores
    (one stays free for the building process) or the free RAM for two."""
    n = min((os.cpu_count() or 1) - 1, MOST_WORKERS)
    try:
        if n < 2 or Path(src.file).stat().st_size < LEAST_BYTES:
            return 0
        if system.psutil is not None:
            n = min(n, system.psutil.virtual_memory().available // WORKER_BYTES)
    except (OSError, RuntimeError):  # (psutil's own errors are among these)
        return 0
    return n if n >= 2 else 0


# ------------------------------------------------------------------------------------------------ the building process
class _Workers:
    """Up to `n` worker processes, each with a thread here that starts it with its first group of rows, sends it one
    group at a time and waits for the answer."""

    def __init__(self, n: int, tokenizer, settings: dict):
        try:
            self._hello = pickle.dumps((tokenizer, settings), protocol=5)
        except Exception as e:  # noqa: BLE001  (a tokenizer that cannot be pickled)
            raise PoolError(f"the tokenizer cannot be passed on: {type(e).__name__}: {e}") from None
        self.procs: list[subprocess.Popen] = []
        self._closed = False
        self._lock = threading.Lock()
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        # (daemons: a build that ends in an error does not keep the process from ending)
        self._threads = [threading.Thread(target=self._serve, name="data-worker", daemon=True) for _ in range(n)]
        for t in self._threads:
            t.start()

    def submit(self, rows: list) -> Future:
        future: Future = Future()
        self._jobs.put((future, rows))
        return future

    def _serve(self) -> None:
        proc = None
        while (job := self._jobs.get()) is not None:
            future, rows = job
            try:
                proc = proc or self._start()
                future.set_result(self._ask(proc, pickle.dumps(rows, protocol=5)))
            except BaseException as e:  # noqa: BLE001  (_result says it to the builder)
                future.set_exception(e)

    def _start(self) -> subprocess.Popen:
        env = {**os.environ, "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
               "PYTHONPATH": os.pathsep.join(p for p in (str(APP_DIR), os.environ.get("PYTHONPATH", "")) if p)}
        # a Ctrl+C in the console is for the trainer alone (Windows: a console of its own, without a window)
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else \
            {"start_new_session": True}
        with self._lock:
            if self._closed:
                raise PoolError("closed")
            proc = subprocess.Popen([sys.executable, "-m", "rulzllm.data.pool"], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, **kwargs)
            self.procs.append(proc)
        late = threading.Timer(START_SECONDS, proc.kill)  # (its answer then ends)
        late.daemon = True
        late.start()
        try:
            self._ask(proc, self._hello)
        finally:
            late.cancel()
        return proc

    @staticmethod
    def _ask(proc: subprocess.Popen, message: bytes):
        try:
            proc.stdin.write(message)
            proc.stdin.flush()
            ok, answer = pickle.load(proc.stdout)
        except (EOFError, OSError, pickle.UnpicklingError) as e:
            raise PoolError(f"a worker process ended ({type(e).__name__}, exit code {proc.poll()})") from None
        if not ok:
            raise PoolError(answer)
        return answer

    def close(self) -> None:
        """End the workers, whatever they are doing. (They would end with this process as well.)"""
        with self._lock:
            self._closed = True
        for proc in self.procs:
            proc.kill()
        for _ in self._threads:
            self._jobs.put(None)
        for t in self._threads:
            t.join(10)
        for proc in self.procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:  # what was still to be sent to it
                    pass


def encode(groups, tokenizer, n: int, *, max_tokens: int, long_sessions: str, messages: bool):
    """Per row of the `groups` (lists of formats.Row), in order: (Encoded or Refusal, (later parts, turns_unstable) or
    None), as cutting.encode_conversation gives it and, with `parts`, later_parts for a conversation that was cut.
    Encoded.messages is empty without `messages`. Raises PoolError; close() of the generator ends the `n` workers."""
    pool = _Workers(n, tokenizer, {"max_tokens": max_tokens, "long_sessions": long_sessions, "messages": messages})
    groups = iter(groups)
    waiting: deque[Future] = deque()
    try:
        while True:
            while len(waiting) < 2 * n:  # enough that no worker waits, and no more than that in memory
                group = next(groups, None)
                if group is None:
                    break
                waiting.append(pool.submit([(r.messages, r.tools, formats.is_chat_export(r.meta)) for r in group]))
            if not waiting:
                return
            for encoded, later in _result(waiting.popleft()):
                yield _unpacked(encoded), None if later is None else ([_unpacked(e) for e in later[0]], later[1])
    finally:
        pool.close()


def _result(future: Future):
    while not wait([future], timeout=0.5).done:  # (a wait without an end would not see a Ctrl+C on Windows)
        pass
    try:
        return future.result()
    except PoolError:
        raise
    except Exception as e:  # noqa: BLE001  (OSError: it could not be started, or its pipe broke)
        raise PoolError(f"{type(e).__name__}: {e}") from None


def _packed(enc, messages: bool):
    """An answer as it travels: four bytes a token."""
    if isinstance(enc, cutting.Refusal):
        return enc
    return dataclasses.replace(enc, input_ids=array("i", enc.input_ids), labels=array("i", enc.labels),
                               messages=enc.messages if messages else [])


def _unpacked(enc):
    if isinstance(enc, cutting.Refusal):
        return enc
    return dataclasses.replace(enc, input_ids=enc.input_ids.tolist(), labels=enc.labels.tolist())


# ------------------------------------------------------------------------------------------------ a worker process
def work(rows: list, tokenizer, pieces, *, max_tokens: int, long_sessions: str, messages: bool) -> list:
    """The answers for one group of (messages, tools, whether only the last reply counts)."""
    out = []
    pieces.look_ahead([(m, tools) for m, tools, _ in rows])
    for m, tools, last_reply in rows:
        enc = cutting.encode_conversation(tokenizer, m, tools, max_tokens=max_tokens, long_sessions=long_sessions,
                                          pieces=pieces)
        later = None
        if long_sessions == "parts" and not isinstance(enc, cutting.Refusal) and enc.cut is not None:
            parts, unstable = cutting.later_parts(tokenizer, m, tools, enc, max_tokens=max_tokens,
                                                  last_reply=last_reply, pieces=pieces)
            later = [_packed(e, messages) for e in parts], unstable
        out.append((_packed(enc, messages), later))
    pieces.look_ahead([])
    return out


def main() -> None:
    given, tasks = sys.stdin.buffer, queue.SimpleQueue()
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # nothing a library prints gets between the answers
    sys.modules["torch"] = None  # transformers then does without it

    def read() -> None:
        try:
            while True:
                tasks.put(pickle.load(given))
        except (EOFError, OSError, pickle.UnpicklingError):
            os._exit(0)  # the building process closed the pipe, or is gone: nobody waits for what is under way
        except BaseException as e:  # noqa: BLE001  (a tokenizer that needs what this process does not have)
            tasks.put(e)

    def answer(ok: bool, what) -> None:
        try:
            pickle.dump((ok, what), answers, protocol=5)
            answers.flush()
        except OSError:
            os._exit(1)

    threading.Thread(target=read, daemon=True).start()
    try:
        hello = tasks.get()
        if isinstance(hello, BaseException):
            raise hello
        from .template import Pieces

        tokenizer, settings = hello
        pieces = Pieces(tokenizer)
        answer(True, None)
        while True:
            rows = tasks.get()
            if isinstance(rows, BaseException):
                raise rows
            answer(True, work(rows, tokenizer, pieces, **settings))
    except Exception as e:  # noqa: BLE001
        answer(False, f"{type(e).__name__}: {e}")
        os._exit(1)


if __name__ == "__main__":
    main()
