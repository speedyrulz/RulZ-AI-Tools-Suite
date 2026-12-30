"""Search a whole repo or bucket: the matcher, and the scan of a recursive listing that can be stopped.

Nothing is kept between searches, and only the matches are kept at all. This module does not import NiceGUI."""

from __future__ import annotations

import threading
from collections.abc import Callable

from huggingface_hub import errors as hf_errors

from . import hub, vast

SCAN_LIMIT = 200_000  # files looked at in one search (1,000 per request)
SHOW_LIMIT = 5_000  # matches kept; the others are only counted


def matcher(query: str, folder: str = '') -> Callable[[str], bool]:
    """Whether a file's path is one the query asks for, in any letter case. Every plain word must be in the path below
    ``folder`` (all files in "loras" have "lora" in the whole one). Of the words with * or ?, one must match the path or
    the name, as in the app's other filters."""
    parts = vast.split_patterns(query)
    patterns = [p for p in parts if '*' in p or '?' in p]
    words = [p.lower() for p in parts if p not in patterns]
    above = f'{folder}/' if folder else ''

    def match(path: str) -> bool:
        below = path.removeprefix(above).lower()
        return all(w in below for w in words) and (not patterns or vast.matches(path, patterns))
    return match


class Search:
    """One search. ``run`` is for a worker thread; ``stop`` and reading can be done by any other one meanwhile. Once
    ``ended`` is set, nothing here changes any more, also when the thread still waits for the Hub."""

    def __init__(self, fs: hub.RemoteFS, query: str, folder: str = '', hidden: bool = False) -> None:
        self.fs, self.query, self.folder, self.show_hidden = fs, query, folder, hidden
        self.found: list[hub.Entry] = []  # the first SHOW_LIMIT matches, in the order of the listing
        self.scanned = self.matched = self.hidden = 0  # files; hidden: matches left out as the settings say
        self.ended = ''  # 'all', 'limit', 'stopped' or 'failed'
        self.error: Exception | None = None
        self.outdated = False  # the repo changed since, and new files were not looked for
        self.unchecked = False  # nor could those in the list be looked at
        self._lock = threading.Lock()
        self._go = threading.Event()  # not set: paused
        self._go.set()

    def stop(self) -> None:
        self._end('stopped')
        self._go.set()

    def pause(self, on: bool) -> None:
        """Make no more requests until ``pause(False)`` or ``stop``."""
        if on and not self.ended:
            self._go.clear()
        else:
            self._go.set()

    def _end(self, how: str, error: Exception | None = None) -> None:
        with self._lock:
            if not self.ended:
                self.ended, self.error = how, error

    def run(self) -> None:
        match, skip = matcher(self.query, self.folder), len(self.folder) + 1 if self.folder else 0
        try:
            for entry in self.fs.iter_files(self.folder):
                if not self._go.wait(60):  # not for ever: this thread is one of the few that all pages share
                    self.stop()
                with self._lock:
                    if self.scanned >= SCAN_LIMIT:  # (one more than that is there)
                        self.ended = self.ended or 'limit'
                    if self.ended:
                        return
                    self.scanned += 1
                    if not match(entry.path):
                        continue
                    if not self.show_hidden and '/.' in '/' + entry.path[skip:]:  # in a hidden folder too
                        self.hidden += 1
                        continue
                    self.matched += 1
                    if len(self.found) < SHOW_LIMIT:
                        self.found.append(entry)
        except Exception as e:  # noqa: BLE001
            # A folder that is not on the Hub (yet) has no files.
            if isinstance(e, hf_errors.EntryNotFoundError) and not isinstance(e, hf_errors.LocalEntryNotFoundError):
                self._end('all')
            else:
                self._end('failed', e)
        else:
            self._end('all')

    @property
    def complete(self) -> bool:
        return self.ended == 'all' and self.matched == len(self.found) and not self.outdated

    def looked_at_again(self) -> Search:
        """The same matches as they are now, without a new search: 10 requests for the 5,000 it can hold, where a search
        can take 200. Files that are new since are not in it. Asks the Hub; raises when that fails."""
        now = Search(self.fs, self.query, self.folder, self.show_hidden)
        now.found = self.fs.chosen_now([e.path for e in self.found])[0] if self.found else []
        now.scanned, now.hidden, now.ended, now.error = self.scanned, self.hidden, self.ended, self.error
        now.matched = self.matched - (len(self.found) - len(now.found))
        now.outdated = True
        return now


def deleted_text(done: hub.Deleted, create_pr: bool = False) -> tuple[str, str]:
    """(what was deleted, what was left and why) after ``delete_as_listed``."""
    n = len(done.files)
    text = f'Deleted {hub.plural(n, "file")}' if n else 'Nothing was deleted'
    if n and create_pr:
        text = f'Opened a pull request that deletes {hub.plural(n, "file")}'
    left = []
    if done.changed:
        left.append(f'{hub.plural(len(done.changed), "file")} changed on the Hub since the search and '
                    f'{"was" if len(done.changed) == 1 else "were"} left, e.g. '
                    f'"{done.changed[0].path}".')
    if done.gone:
        left.append(f'{hub.plural(len(done.gone), "file")} {"was" if len(done.gone) == 1 else "were"} gone already, e.g. "{done.gone[0].path}".')
    return text, ' '.join(left)
