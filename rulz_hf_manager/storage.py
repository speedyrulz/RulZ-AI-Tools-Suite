"""Large files that a repo still stores although no branch, tag or pull request has them any more. Reads only, and no
NiceGUI here; the page is ui/storage_page.py, and what deletes them is purge.py.

Files are going to be deleted for good on the strength of this list, so a file in use must never be on it. What is in
use is read file by file from the commit of every ref there is, and whatever cannot be read, or is not understood, ends
it with ``NoReport``: there is no such thing as a part of a report.

The Hub is asked here and not through the library's ``list_lfs_files`` and the like, because those wait out a "too many
requests" and then go on, fail over a file without a name (the Hub's own description of its API allows that) or with an
odd date, and take an entry of an unknown type for a folder. Everything goes through ``_Check._get``: GET, nothing
else."""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from huggingface_hub.errors import RevisionNotFoundError
from huggingface_hub.utils import build_hf_headers, hf_raise_for_status, http_backoff, parse_datetime

from . import bulk, hub, repo_guard

KINDS = ('model', 'dataset', 'space')  # buckets keep no old versions
MIN_AGE = timedelta(days=7)  # a younger one may belong to an upload whose commit is still to come
COMMITS_AT_ONCE = 4
RETRY_WAITS = (1.0, 2.0)  # seconds before a failing Hub is asked once more, and then a last time

Stop = Callable[[], bool]
Tell = Callable[[str, int, int], None]  # what is read now, and how many commits of how many are done

_COMMIT = re.compile(r'[0-9a-f]{40}([0-9a-f]{24})?')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_PULL = re.compile(r'refs/pr/(\d+)')
_REF_GROUPS = ('branches', 'tags', 'converts', 'pullRequests')


class NoReport(Exception):
    """The check could not be finished. Its text says why."""


class Stopped(Exception):
    """Nobody waits for the report any more."""


@dataclass(frozen=True)
class BigFile:
    """One large file as the Hub stores it: once per content, whatever its names are."""
    sha: str  # its sha256, the Hub's "fileOid"
    name: str  # one name that it has or had, '' when the Hub gives none
    size: int
    pushed: datetime | None  # None: the Hub gave no date that can be read


@dataclass(frozen=True)
class Amount:
    files: int
    bytes: int

    @classmethod
    def of(cls, files: list[BigFile]) -> Amount:
        return cls(len(files), sum(f.size for f in files))


@dataclass(frozen=True)
class Report:
    kind: str
    repo_id: str  # as the Hub calls it now
    uid: str  # the Hub's own id: a repo that is made anew under this name has another one
    at: datetime  # by the Hub's clock, when the check began
    refs: dict[str, str]  # every ref ('refs/heads/main', 'refs/pr/3') -> the commit whose files count as in use
    counts: dict[str, int]  # how many of them are branches, tags, converts, pullRequests
    gone: int  # pull requests whose files were deleted from the Hub with their ref: they use nothing
    old: list[BigFile]  # in no ref, and pushed more than MIN_AGE ago; the largest first
    total: Amount  # = used + young + what is in ``old``
    used: Amount
    young: Amount  # in no ref, but younger than that or without a date
    undated: int  # how many of the young ones have no date that can be read
    missing: int  # files in use that are not in the Hub's list of large files
    stored: int | None  # what the Hub itself says the repo takes, with its small files
    # For a deletion and the look after it (see purge.py):
    listed: frozenset[str]  # every name that the Hub's list of large files knows: the sha256 and what else it says
    places: dict[str, tuple[str, str]]  # sha256 of every large file in use -> one (ref, path) that has it

    @property
    def in_use(self) -> frozenset[str]:
        return frozenset(self.places)

    @property
    def unused(self) -> Amount:
        return Amount.of(self.old)

    @property
    def trusted(self) -> bool:
        """The two lists agree. If not, the same file may be called differently in them, and then a file in use looks
        like one that is not: nothing may be deleted by such a report."""
        return not self.missing


def why_not(namespace: str, namespaces: list[str]) -> str:
    """Why there is no report for repos of ``namespace``; '' when the Hub can be asked. (A token that can only read
    will do here, as long as the Hub takes it.)"""
    if not namespaces:
        return 'Add your Hugging Face token in Settings first.'
    return bulk.why_not(namespace, namespaces, '')


def hub_size(n: int) -> str:
    """A size as huggingface.co writes it: 1 GB is 1000 MB there, and 1024 MB in this app."""
    size, units = float(n), ['B', 'kB', 'MB', 'GB', 'TB']
    while size >= 999.5 and len(units) > 1:  # (999.6 kB would be written as 1000 kB)
        size, units = size / 1000, units[1:]
    return f'{size:.3g} {units[0]}' if size < 999.5 else f'{size:,.0f} {units[0]}'


def _too_often(check: _Check | None) -> str:
    """The Hub's "too many requests", with how far the check got. The usual "wait a minute" would be no help for a repo
    that needs more requests than the Hub allows: every check begins at the first commit."""
    far = f' after the files of {len(check.done):,} of {check.commits:,} commits' if check and check.commits else ''
    return (f'Rate limited by the Hub (429){far}. Wait a few minutes and check again. A repo with very many branches, '
            'tags or pull requests can need more requests than the Hub allows: then there is no report for it.')


@contextlib.contextmanager
def _reading(what: str, check: _Check | None = None) -> Iterator[None]:
    """Every error in here is a ``NoReport`` that says what could not be read."""
    try:
        yield
    except (NoReport, Stopped):
        raise
    except Exception as e:  # noqa: BLE001
        if getattr(e, 'response', None) is None and isinstance(e, (LookupError, TypeError, ValueError)):
            raise NoReport(f'{what} could not be read: the Hub answered in a way that this app does not know.') from e
        why = _too_often(check) if bulk._status(e) == 429 else bulk.ends_all(e) or bulk.reason(e)
        raise NoReport(f'{what} could not be read. {why}') from e


def _known(pattern: re.Pattern, text: Any, what: str) -> str:
    if isinstance(text, str) and pattern.fullmatch(text.lower()):
        return text.lower()
    raise NoReport(what)


def _size(n: Any, name: Any) -> int:
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n >= 0 and n == int(n):
        return int(n)
    raise NoReport(f'The Hub gives no size for "{name}".')


def _date(text: Any) -> datetime | None:
    try:
        when = parse_datetime(text)
        return when if when.timestamp() > 0 else None  # (1970 is how "no date" looks when it is written as a date)
    except Exception:  # noqa: BLE001
        return None


class _Check:
    def __init__(self, kind: str, repo_id: str, stop: Stop, tell: Tell) -> None:
        a = hub.api()
        self.headers = build_hf_headers(token=a.token, library_name=a.library_name, library_version=a.library_version)
        self.base = f'{a.endpoint}/api/{kind}s/{repo_id}'
        self.stop, self.tell = stop, tell
        self.failed: list[Exception] = []  # the first one is the reason; the other threads stop when there is one
        self.also: dict[str, set[str]] = {}  # sha256 -> what else the Hub's list of large files calls it
        self.xet: set[str] = set()  # the Xet hashes of the files in use
        self.done: list[str] = []  # the commits whose files are read, of so many:
        self.commits = 0

    def _go_on(self) -> None:
        if self.failed or self.stop():
            raise Stopped

    def _get(self, url: str, params: dict | None = None) -> Any:
        """The one place where the Hub is asked. A failing Hub is asked twice more, but not after "too many requests":
        that would make it worse, and the wait can be minutes. The library could do that too, but nothing ends its
        waits, and they are as long as the answer says ("Retry-After"), which can be an hour."""
        for wait in (*RETRY_WAITS, None):
            self._go_on()
            try:
                r = http_backoff('GET', url, params=params, headers=self.headers, timeout=None, max_retries=0,
                                 retry_on_status_codes=())
            except (*hub.HTTP_TIMEOUTS, *hub._HTTP_NETWORK):
                if wait is None:
                    raise
            else:
                if wait is None or r.status_code not in (500, 502, 503, 504):
                    hf_raise_for_status(r)
                    return r
            until = time.monotonic() + wait
            while (left := until - time.monotonic()) > 0:
                self._go_on()
                time.sleep(min(left, 0.1))

    def _rows(self, what: str, params: dict | None = None) -> Iterator[dict]:
        """All rows of a listing that comes in pages, each with a link to the next one."""
        url, seen = f'{self.base}/{what}', set()
        while url:
            seen.add(url)
            r = self._get(url, params)
            rows = r.json()
            if not isinstance(rows, list):
                raise TypeError('not a list')
            yield from rows
            url, params = r.links.get('next', {}).get('url'), None  # (the link has the parameters in it)
            if url in seen:
                raise ValueError('the pages go round in a circle')

    # ---------------------------------------------------------------- what is there

    def pulls(self) -> set[int]:
        """The numbers of the pull requests on the Community page, whatever became of them. Hidden ones are not there,
        so this only proves that the refs are complete, it does not replace them."""
        found: set[int] = set()
        page = 0
        while True:
            try:
                data = self._get(f'{self.base}/discussions',
                                 {'type': 'pull_request', 'status': 'all', 'p': page}).json()
            except Exception as e:  # noqa: BLE001
                said = (getattr(e, 'server_message', None) or '').strip().lower()
                if page == 0 and bulk._status(e) == 403 and said.startswith('discussions are disabled'):
                    return found  # switched off in the repo's settings; the refs still have its pull requests
                raise
            rows = data['discussions']
            found |= {int(d['num']) for d in rows if d['isPullRequest']}
            if data['start'] + len(rows) >= data['count']:
                if len(found) < data['count']:
                    raise NoReport('The list of pull requests is not complete. Check again.')
                return found
            if not rows:
                raise NoReport('The list of pull requests broke off.')
            page += 1

    def refs(self) -> tuple[dict[str, str], dict[str, int]]:
        r = self._get(f'{self.base}/refs', {'include_prs': 1})
        if 'next' in r.links:  # never seen, but the files of a ref on a second page would look like unused ones
            raise ValueError('the refs come in pages')
        data = r.json()
        for group in _REF_GROUPS:
            if not isinstance(data[group], list):
                raise TypeError(group)
        refs: dict[str, str] = {}
        n = 0
        for rows in data.values():  # also a group that is new on the Hub: its files are in use too
            for row in rows if isinstance(rows, list) else []:
                n += 1
                refs[row['ref']] = _known(_COMMIT, row['targetCommit'], f'The Hub gives no commit for {row["ref"]}.')
        counts = {group: len(data[group]) for group in _REF_GROUPS}
        if len(refs) < n:
            raise ValueError('a ref is there twice')
        if not data['branches']:
            raise NoReport('The Hub lists no branch for this repo.')
        return refs, counts

    def is_gone(self, pull: int) -> bool:
        """Whether the Hub says itself that it has no files of this pull request any more: its ref can be deleted when
        it is merged or closed. Only that clear answer counts; any other is no proof."""
        try:
            self._get(f'{self.base}/tree/refs%2Fpr%2F{pull}', {'limit': 1})
        except RevisionNotFoundError:
            return True
        return False  # it has files, but its ref is not in the list

    def files(self) -> list[BigFile]:
        """The Hub's list of all large files it stores for the repo, each content once."""
        found: dict[str, BigFile] = {}
        for row in self._rows('lfs-files'):
            name = row.get('filename') or ''
            sha = _known(_SHA256, row['fileOid'], f'The Hub gives no checksum for "{name}" in its list of large files.')
            f = BigFile(sha, name, _size(row.get('size'), name or sha), _date(row.get('pushedAt')))
            self.also.setdefault(sha, set()).update(str(row.get(k) or '').lower() for k in ('oid', 'xetHash'))
            if before := found.get(sha):
                if before.size != f.size:
                    raise NoReport(f'The Hub gives two sizes for "{name or sha}".')
                # The youngest date counts, and none counts as young.
                pushed = max(before.pushed, f.pushed) if before.pushed and f.pushed else None
                f = BigFile(sha, before.name or f.name, f.size, pushed)
            found[sha] = f
        return list(found.values())

    def names(self) -> frozenset[str]:
        """All that the list, once read, calls its files: the sha256 and what else it says."""
        return frozenset(self.also).union(*self.also.values()) - {''}

    def in_use(self, commit: str) -> Iterator[tuple[str, str]]:
        """(sha256, path) of every large file in this commit."""
        for row in self._rows(f'tree/{commit}', {'recursive': 'true', 'expand': 'false'}):
            kind, path = row['type'], row['path']
            if kind == 'directory':
                continue
            if kind != 'file':
                raise NoReport(f'The Hub does not say what "{path}" is.')
            lfs, xet = row.get('lfs'), row.get('xetHash')
            if xet:  # it names the same content as the sha256: one more way to see that a file is in use
                self.xet.add(str(xet).lower())
            no_sha = f'The Hub gives no checksum for the large file "{path}".'
            if lfs is not None:
                sha = _known(_SHA256, lfs.get('oid'), no_sha)
                _size(lfs.get('size'), path)
                yield sha, path
            elif xet or _size(row.get('size'), path) > hub.SMALL_FILE:  # git takes no file that big
                raise NoReport(no_sha)

    def all_in_use(self, refs: dict[str, str]) -> dict[str, tuple[str, str]]:
        """sha256 -> one (ref, path) that has it."""
        names = {commit: ref for ref, commit in refs.items()}  # each commit once, with one of its refs
        used: dict[str, tuple[str, str]] = {}
        self.commits = len(names)

        def one(commit: str) -> None:
            try:
                with _reading(f'The files of {names[commit]}', self):
                    found = {sha: (names[commit], path) for sha, path in self.in_use(commit)}
            except Exception as e:  # noqa: BLE001
                self.failed.append(e)
                raise
            used.update(found)  # (one step: no lock needed)
            self.done.append(commit)
            self.tell('Reading what is in use', len(self.done), len(names))
        self.tell('Reading what is in use', 0, len(names))
        try:
            hub.each(one, names, COMMITS_AT_ONCE)
        except Exception:
            raise self.failed[0]  # (``each`` raises that of the first commit, which can be a mere ``Stopped``)
        return used


def look(kind: str, repo_id: str, stop: Stop, tell: Tell) -> Report:
    """The report for one repo, from the Hub as it is now. Raises ``NoReport`` or ``Stopped``. For a worker thread."""
    if kind not in KINDS:
        raise NoReport('There is no storage report for buckets: they keep no old versions.')
    if stop():
        raise Stopped
    tell('Looking at the repo', 0, 0)
    with _reading('The repo'):
        seen = hub.look_at(kind, repo_id)
    if not seen.uid:
        raise NoReport('The Hub did not say which repo this is.')
    if hub._hub_clock is None:  # hub_time would go by this PC's clock, which can be years off
        raise NoReport('The Hub did not say what time it is, so the age of the files is not known.')
    now = datetime.fromtimestamp(hub.hub_time(time.monotonic()), timezone.utc)
    check = _Check(kind, seen.id, stop, tell)
    tell('Reading the branches, tags and pull requests', 0, 0)
    with _reading('The list of pull requests'):
        pulls = check.pulls()  # before the refs, so that one opened in between is no reason to give up
    with _reading('The list of branches, tags and pull requests'):
        refs, counts = check.refs()
    gone = sorted(pulls - {int(m[1]) for ref in refs if (m := _PULL.fullmatch(ref))})
    for pull in gone:
        with _reading(f'The files of pull request {pull}'):
            if not check.is_gone(pull):
                raise NoReport(f'Pull request {pull} is missing from the Hub\'s list, but it has files. Check again.')
    tell('Reading the list of large files', 0, 0)
    with _reading('The list of large files'):
        files = check.files()
    places = check.all_in_use(refs)
    commits = len(set(refs.values()))
    tell('Looking whether anything changed meanwhile', commits, commits)
    with _reading('The list of branches, tags and pull requests', check):
        refs_now = check.refs()[0]
    if stop():
        raise Stopped
    with _reading('The repo', check):
        again = hub.look_at(kind, seen.id)
    if refs_now != refs or (again.id, again.uid) != (seen.id, seen.uid):
        raise NoReport('The repo changed while it was looked at. Check again.')

    also_in_use = check.xet.union(places)
    used: list[BigFile] = []
    young: list[BigFile] = []
    old: list[BigFile] = []
    for f in files:
        if f.sha in places or check.also[f.sha] & also_in_use:
            used.append(f)
        elif f.pushed is None or f.pushed >= now - MIN_AGE:
            young.append(f)
        else:
            old.append(f)
    listed = check.names()
    missing = len(places.keys() - listed)
    if not missing:
        repo_guard.looked(kind, seen.uid, listed)
    old.sort(key=lambda f: (-f.size, f.name, f.sha))
    return Report(kind, seen.id, seen.uid, now, refs, counts, len(gone), old, Amount.of(files), Amount.of(used),
                  Amount.of(young), sum(f.pushed is None for f in young), missing, again.size,
                  listed, places)


# --------------------------------------------------------------------------------------------------
# Small looks at a repo that a report was made of: right before its old files are deleted, and after that
# --------------------------------------------------------------------------------------------------

def refs_now(kind: str, repo_id: str, stop: Stop) -> tuple[str, str, dict[str, str]]:
    """(its name, the Hub's own id for it, the commit of every ref), the refs last. ``NoReport`` or ``Stopped`` here
    and below, as in ``look``."""
    if stop():
        raise Stopped
    with _reading('The repo'):
        seen = hub.look_at(kind, repo_id)
    with _reading('The list of branches, tags and pull requests'):
        return seen.id, seen.uid, _Check(kind, seen.id, stop, _nobody).refs()[0]


def listed_now(kind: str, repo_id: str, stop: Stop) -> frozenset[str]:
    """``Report.listed`` as it is now."""
    check = _Check(kind, repo_id, stop, _nobody)
    with _reading('The list of large files'):
        check.files()
    return check.names()


def large_files_of(kind: str, repo_id: str, ref: str, commit: str, stop: Stop) -> list[tuple[str, str]]:
    """(sha256, path) of every large file in one commit."""
    with _reading(f'The files of {ref}'):
        return list(_Check(kind, repo_id, stop, _nobody).in_use(commit))


def _nobody(what: str, n: int, m: int) -> None:
    """A ``Tell`` that nobody listens to."""
