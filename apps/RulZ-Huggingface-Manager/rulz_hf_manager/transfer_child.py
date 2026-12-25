"""One transfer in a process of its own: ``python -m rulz_hf_manager.transfer_child``, started by ``transfers``.

stdin: a line with the token, a line with the work, then "cancel" or the end (also when the app is gone): both end this
process at once. stdout: events, one JSON object a line. It reads no settings and no saved login."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

EVERY = 0.2  # seconds between two progress events


def _own_pipes() -> tuple[int, int]:
    """Take stdin and stdout away from everything else here: what a library prints must not get between the events. And
    on Windows a DLL that loads looks at the standard handles, which hangs while a thread waits on that pipe."""
    source, out = os.dup(0), os.dup(1)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return source, out


class Events:
    def __init__(self, out: int) -> None:
        self.out, self.lock = out, threading.Lock()

    def send(self, event: str, **data: Any) -> None:
        rest = json.dumps({'event': event, **data}).encode() + b'\n'
        with self.lock:
            try:
                while rest:
                    rest = rest[os.write(self.out, rest):]
            except OSError:  # nobody reads any more: the app is gone
                os._exit(3)


class Report:
    """What hub.py knows of a Job. Changes go out a few times a second at most; the last one always does, and the first
    finished file at once: a cancel says whether files stay."""

    def __init__(self, events: Events, mark: str) -> None:
        self.events, self.mark = events, mark
        self.progress: float | None = None
        self.message: str | None = None
        self.detail: str | None = None
        self.written_bytes = self.files_done = 0
        self.told_of_files = False
        self.changed, self.lock = threading.Event(), threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def set(self, progress: float | None = None, message: str | None = None, detail: str | None = None) -> None:
        if progress is not None:
            self.progress = progress
        if message is not None:
            self.message = message
        if detail is not None:
            self.detail = detail
        self.changed.set()
        if self.files_done and not self.told_of_files:
            self.told_of_files = True
            self.flush()

    def writing(self, paths: list[str]) -> None:
        self.events.send('writing', paths=paths)  # at once: this process can be killed as soon as the files are there

    def will_write(self, parts: dict[str, list[str]]) -> None:
        self.events.send('parts', parts=parts)

    def _loop(self) -> None:
        while True:
            self.changed.wait()
            self.flush()
            time.sleep(EVERY)

    def flush(self) -> None:
        with self.lock:  # or an older state could follow the last one
            if self.changed.is_set():
                self.changed.clear()
                self.events.send('state', progress=self.progress, message=self.message, detail=self.detail,
                                 written_bytes=self.written_bytes, files_done=self.files_done)


def make_api(events: Events, token: str | None, several: bool) -> Any:
    """The Hub client of this transfer. It says when the Hub may have saved something, which decides what a cancel can
    promise. ``several``: a push commits in parts at moments the library chooses, so it always may have."""
    from huggingface_hub import HfApi

    from . import __version__

    class Api(HfApi):
        may_have_saved = several

        def _saving(self, now: bool) -> None:
            events.send('saving', saving=now or self.may_have_saved)

        def create_commit(self, *args: Any, **kwargs: Any) -> Any:
            self._saving(True)
            result = super().create_commit(*args, **kwargs)
            self.may_have_saved = True
            return result

        def preupload_lfs_files(self, *args: Any, **kwargs: Any) -> Any:
            """create_commit's first and longest step: files that no commit names yet."""
            self._saving(False)
            result = super().preupload_lfs_files(*args, **kwargs)
            self._saving(True)
            return result

        def batch_bucket_files(self, *args: Any, **kwargs: Any) -> Any:
            """Up to 1,000 files at a time are uploaded and saved, and the library does not say when."""
            self.may_have_saved = True
            self._saving(True)
            return super().batch_bucket_files(*args, **kwargs)

    # False, not None: without a token of the app's the library must not look for another one.
    return Api(token=token or False, library_name='rulz-hf-manager', library_version=__version__)


def main() -> None:
    source, out = _own_pipes()
    events = Events(out)
    stdin = os.fdopen(source, 'rb')
    try:
        token = json.loads(stdin.readline())['token']
        work = json.loads(stdin.readline())
    except ValueError:  # the app went before it had said what to do
        os._exit(2)

    def stop() -> None:
        stdin.readline()  # "cancel", or the end
        os._exit(0)  # at once: nothing more goes to the Hub, and the app clears up
    threading.Thread(target=stop, daemon=True).start()

    from . import hub, repo_guard, transfers

    spec, report = work['spec'], Report(events, work['mark'])
    api = make_api(events, token, several=spec['op'] == 'push')
    hub.use_api(api)
    events.send('ready')
    if api.may_have_saved:
        events.send('saving', saving=True)
    try:
        result = transfers.perform(spec, report, Path(work['tmp']) if work['tmp'] else None)
        report.flush()
        events.send('done', result=[str(result[0]), result[1]] if result else None)
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()  # stderr: the app's log
        report.flush()
        # (A push repeats a commit that got no answer: the no can be to the second one, and the first still at work.)
        events.send('error', text=hub.friendly_error(e), clear_no=spec['op'] != 'push' and repo_guard.clear_no(e))
    sys.stderr.flush()
    os._exit(0)  # not a normal exit, which can wait for threads of the library


if __name__ == '__main__':
    main()
