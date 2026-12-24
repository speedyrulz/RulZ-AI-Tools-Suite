"""The Retry button of a transfer that failed, was cancelled or was interrupted by the end of the app.

A Retry is a new start: what the job was to do comes from ``Job.redo``, but the Hub and the disk are looked at again,
and the questions are those of a first start (from browser.py). Then a new job takes the place of the old one. It works
in every tab, whatever page is open."""

from __future__ import annotations

import logging
import posixpath
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import errors as hf_errors
from nicegui import Client, run, ui

from .. import hub, space, transfers, unfinished
from ..jobs import Job, manager, token_mark
from .browser import (card_helpers_note, check_room, confirm_upload, nothing_to_push_text, overwrite_check_warning,
                      public_warning, push_confirm_text, repo_privacy, resolve_push_folder, run_download, show_plan)
from .common import OnceGuard, await_dialog, confirm, notify_error, warning_row

log = logging.getLogger('rulz_hf_manager')

_once = OnceGuard()  # for all tabs together: two clicks, or two tabs, make one job

SECOND_PR = 'The first try may already have opened a pull request. This can open a second one: check the repo first.'
CLOCKS_APART = 300  # seconds this computer's clock and the Hub's may differ


class Refused(Exception):
    """Why this cannot be tried again, or not now."""


async def retry(job: Job) -> None:
    client = ui.context.client  # the button is gone as soon as the list is drawn anew
    await _once.run(job.mark, lambda: _retry(client, job))


async def _retry(client: Client, job: Job) -> None:
    if not job.can_retry or not any(j is job for j in manager.jobs):  # an old card in another tab
        return
    look, ask = _STEPS[job.redo['op']]
    try:
        with client.content:
            notice = ui.notification('Checking what is there now...', spinner=True, timeout=None)
        try:
            await run.io_bound(check_account, job)
            found = await run.io_bound(look, job)
        finally:
            if not client.is_deleted:
                notice.dismiss()
        if client.is_deleted:  # nobody left to ask
            return
        with client.content:
            await ask(client, job, found)
    except Exception as e:  # noqa: BLE001
        if not isinstance(e, (Refused, ValueError)):
            log.info('Retry of "%s" not started: %s', job.title, hub.friendly_error(e))
        if not client.is_deleted:
            with client.content:
                notify_error(str(e) if isinstance(e, Refused) else e, prefix='Not started. ')


# --------------------------------------------------------------------------------------------------
# The account
# --------------------------------------------------------------------------------------------------

def check_account(job: Job) -> None:
    """Refuse when the transfer would run as somebody else than the first time: a repo with the same name could be
    another one to them, and a private file could go to the wrong place. May ask the Hub."""
    if job.redo['op'] == 'download' and job.account == '':  # public files, without a token then
        return
    token = hub.current_token()
    if job.token_mark is not None and job.token_mark == token_mark(token):
        return
    if job.account is None:
        raise Refused('It is not known which Hugging Face account this ran with. Start it again yourself.')
    now = hub.account(token)
    if now is None:
        raise Refused('Could not check which Hugging Face account you use now. Try again later.')
    if now != job.account:
        before = f'as {job.account}' if job.account else 'without a token'
        here = f'you are signed in as {now} now' if now else 'there is no token now'
        raise Refused(f'This ran {before}, and {here}. Change that back to retry it, or start it again yourself.')


# --------------------------------------------------------------------------------------------------
# What there is now, looked up in a worker thread
# --------------------------------------------------------------------------------------------------

@dataclass
class Found:
    fs: hub.RemoteFS
    entries: list[hub.Entry] = field(default_factory=list)  # what is chosen on the Hub
    files: list[hub.Entry] = field(default_factory=list)  # and the files in it
    pairs: list[tuple[Path, str]] = field(default_factory=list)  # local files and where they go
    replaced: list[str] = field(default_factory=list)  # files on the Hub that are there already
    cautions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    card: list[str] | None = None  # the problems of a model card; None: it is none
    public: str | None = None  # the public-repo warning
    plan: Any = None
    plan_file: str = ''
    size: int = 0
    digest: str = ''


def _fs(redo: dict) -> hub.RemoteFS:
    return hub.open_fs(redo['kind'], redo['repo_id'], redo['revision'])


def _public_note(kind: str, repo_id: str) -> str | None:
    try:
        private = repo_privacy(hub.repo_summary(kind, repo_id))
    except (hf_errors.RepositoryNotFoundError, hf_errors.BucketNotFoundError):
        raise
    except Exception:  # noqa: BLE001  (not known reads as public)
        private = None
    return public_warning(private, 'bucket' if kind == 'bucket' else 'repo')


def _note_replaced(found: Found, fs: hub.RemoteFS, paths: list[str]) -> None:
    failed = False
    try:
        there = fs.existing(paths)
        found.replaced = [p for p in paths if p in there]
    except Exception:  # noqa: BLE001  (the question says that nothing was checked)
        failed = True
    found.cautions.append(overwrite_check_warning(failed, fs.is_bucket) or '')


def _note_pr(found: Found, job: Job) -> None:
    if job.redo['create_pr'] and job.started:
        found.cautions.append(SECOND_PR)


def look_download(job: Job) -> Found:
    transfers.clear_after_crash(job)  # what could not be removed when the app started
    redo = job.redo
    found = Found(_fs(redo))
    found.entries = found.fs.entries_now(redo['paths'])
    found.files = found.fs.files_for_download(found.entries)
    if not found.files:
        raise Refused('There are no files there on the Hub any more.')
    if found.fs.is_bucket and redo['since']:
        # A repo's finished files are known to the library. A bucket's are fetched again without asking: leave out the
        # ones the first try finished (they get their name only when they are whole) if the Hub's are still the same.
        rest = [f for f in found.files if not _finished(f, Path(redo['target']), redo['since'])]
        if len(rest) < len(found.files):
            found.entries = found.files = rest
    return found


def _finished(f: hub.Entry, target: Path, since: float) -> bool:
    size, changed = hub.file_state(hub.local_target(target, f.path))
    return (size is not None and size == f.size and changed >= since * 1e9
            and f.uploaded is not None and f.uploaded.timestamp() < since - CLOCKS_APART)


def look_upload(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo))
    before = {dest: (src, size, changed) for src, dest, size, changed in redo['files']}
    if redo['card']:
        try:
            manifest = hub.read_card_manifest(redo['card'])
        except ValueError as e:
            raise Refused(f'The model card cannot be uploaded: {e}') from e
        found.pairs = hub.card_upload_pairs(redo['card'], manifest)
        found.card = hub.card_warnings(redo['card'], manifest)
    else:
        found.pairs, dropped = hub.drop_card_helpers([(Path(src), dest) for src, dest, *_ in redo['files']])
        if dropped:
            found.notes.append(card_helpers_note(len(dropped)))
    now = {dest: (str(src), *hub.file_state(src)) for src, dest in found.pairs}
    found.pairs = [(src, dest) for src, dest in found.pairs if now[dest][1] is not None]
    if not found.pairs:
        raise Refused('None of its files is on this computer any more.')
    listed = set(now) if redo['card'] is None else {*before, *now}
    if gone := sorted(d for d in listed if now.get(d, (None, None))[1] is None):
        found.cautions.append(f'{len(gone)} file(s) are gone from this computer and are left out, e.g. "{gone[0]}".')
    if changed := sorted(d for _, d in found.pairs if d in before and now[d][1:] != before[d][1:]):
        found.cautions.append(f'{len(changed)} file(s) changed since the first try, e.g. "{changed[0]}". They are '
                              'uploaded as they are now.')
    _note_pr(found, job)
    found.public = _public_note(redo['kind'], redo['repo_id'])
    return found


def look_push(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo))
    folder = resolve_push_folder(redo['local_dir'])
    files, found.size, found.digest = hub.push_state(folder)
    if not files:
        raise Refused(nothing_to_push_text(folder, False))
    found.pairs = [(folder, hub.join(redo['dest'], f)) for f in files]
    if found.digest != redo['digest']:
        found.cautions.append(f'The folder has changed since the first try: it had {redo["count"]} file(s), '
                              f'{hub.human_size(redo["size"])}. It is pushed as it is now.')
    _note_replaced(found, found.fs, [dest for _, dest in found.pairs])
    _note_pr(found, job)
    found.public = _public_note(redo['kind'], redo['repo_id'])
    return found


def look_sync(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo), public=_public_note(redo['kind'], redo['repo_id']))
    folder = tempfile.mkdtemp(prefix='rulz-hf-plan-')
    try:
        found.plan_file = str(Path(folder) / 'plan.jsonl')
        found.plan = found.fs.sync(redo['local_dir'], redo['remote'], 'up', False, redo['include'], redo['exclude'],
                                   found.plan_file)
        if any(op.action not in ('upload', 'skip') for op in found.plan.operations):
            raise Refused('This sync would now delete files. Open Sync and preview it again.')
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return found


def look_copy(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo))
    found.entries = found.fs.entries_now(redo['paths'])
    found.files = found.fs.files_for_download(found.entries)
    dest = hub.open_fs(redo['dest_kind'], redo['dest_id'], redo['dest_revision'])
    paths = found.fs.copy_targets(found.entries, found.files, redo['dest_kind'], redo['dest_folder'])
    if not paths:
        raise Refused('There are no files there on the Hub any more.')
    _note_replaced(found, dest, paths)
    found.public = _public_note(redo['dest_kind'], redo['dest_id'])
    return found


# --------------------------------------------------------------------------------------------------
# The questions, and the start
# --------------------------------------------------------------------------------------------------

def _spec(redo: dict, op: str, **args: Any) -> dict:
    return transfers.make(op, redo['kind'], redo['repo_id'], redo['revision'], **args)


async def _start(client: Client, job: Job, what: dict, *, success: str, title: str = '', redo: dict | None = None,
                 room: tuple[int, str] = (0, ''), changes: tuple[str, str] | None = None, result: Path | None = None,
                 clear: Callable[[], None] = lambda: None) -> None:
    try:
        await run.io_bound(check_account, job)  # again: the question can have been open for long
    except BaseException:
        clear()
        raise

    def work(new: Job) -> Path | None:
        try:
            transfers.run(what, new)
        finally:
            clear()
        return result
    run_download(client, room, title or job.title, work, icon=job.icon, stoppable=True, dropped=clear,
                 success=success, changes=changes, redo=redo or job.redo, instead_of=job)


async def ask_download(client: Client, job: Job, found: Found) -> None:
    redo, target = job.redo, Path(job.redo['target'])
    if not found.files:
        manager.dismiss(job)
        ui.notify('Nothing left to download: every file is in the folder.', type='positive')
        return
    measure = space.bucket_need if found.fs.is_bucket else space.repo_need
    go_on, *room = await check_room(client, job.title, target, lambda: measure(found.files, target))
    if go_on:
        await _start(client, job, _spec(redo, 'download', entries=found.entries, target=target), room=tuple(room),
                     result=target, success=f'Saved to {target}')


async def ask_upload(client: Client, job: Job, found: Found) -> None:
    redo = job.redo
    folder = posixpath.commonpath([posixpath.dirname(dest) for _, dest in found.pairs])
    ok, message, create_pr = await confirm_upload(
        found.fs, found.pairs, 'this computer' if found.card is None else 'a model card', folder or '(root)',
        found.public, found.card, found.notes, title='Retry this upload?', cautions=found.cautions,
        message=redo['message'], create_pr=redo['create_pr'])
    if not ok:
        return
    n = len(found.pairs)
    files = await run.io_bound(unfinished.files_of, found.pairs)
    again = unfinished.make('upload', redo['kind'], redo['repo_id'], redo['revision'], files=files, message=message,
                            create_pr=create_pr, card=redo['card'])
    await _start(client, job, _spec(redo, 'upload', pairs=found.pairs, message=message, create_pr=create_pr),
                 title=f'Upload {n} file(s) to {redo["repo_id"]}', redo=again,
                 success=f'Uploaded {n} file(s) to {redo["repo_id"]}', changes=(redo['kind'], redo['repo_id']))


async def ask_push(client: Client, job: Job, found: Found) -> None:
    redo, folder = job.redo, found.pairs[0][0]
    _title, text, label, color, _none = push_confirm_text(folder, len(found.pairs), found.size, redo['repo_id'],
                                                          redo['dest'], False)
    if redo['create_pr']:
        text += '\nAs a pull request'
    if found.replaced:
        text += f'\n{len(found.replaced)} file(s) are there already. Those that differ are replaced:'
    if not await confirm('Retry this push?', text, ok_label=label, ok_color=color, items=found.replaced,
                         warning=[found.public or '', *found.cautions]):
        return
    again = {**redo, 'count': len(found.pairs), 'size': found.size, 'digest': found.digest}
    await _start(client, job, _spec(redo, 'push', local_dir=folder, dest=redo['dest'], message=redo['message'],
                                    mirror=False, create_pr=redo['create_pr']),
                 redo=again, success='Folder pushed', changes=(redo['kind'], redo['repo_id']))


async def ask_sync(client: Client, job: Job, found: Found) -> None:
    redo = job.redo

    def clear() -> None:
        shutil.rmtree(Path(found.plan_file).parent, ignore_errors=True)

    ok = False
    try:
        if all(op.action == 'skip' for op in found.plan.operations):
            manager.dismiss(job)
            ui.notify('Nothing left to sync: everything is in the bucket.', type='positive')
            return
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[760px] max-w-[96vw] gap-3'):
            ui.label('Retry this sync?').classes('text-lg font-semibold')
            ui.label(f'From: {redo["local_dir"]}\nTo: {redo["repo_id"]} / {redo["remote"] or "(root)"}') \
                .classes('whitespace-pre-line')
            ops = show_plan(found.plan)
            if replaced := sum(op.reason != 'new file' for op in ops):
                warning_row(f'{replaced} file(s) are there already and are replaced. A bucket keeps no earlier '
                            'version.')
            if found.public:
                warning_row(found.public)
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                ui.button('Run sync', icon='sync', on_click=lambda: dialog.submit(True))
        ok = bool(await await_dialog(dialog))
    finally:
        if not ok:
            await run.io_bound(clear)
    if ok:
        await _start(client, job, _spec(redo, 'sync_up', plan_file=found.plan_file), success='Sync finished',
                     changes=(redo['kind'], redo['repo_id']), clear=clear)


async def ask_copy(client: Client, job: Job, found: Found) -> None:
    redo, room = job.redo, (0, '')
    kind, repo_id = redo['dest_kind'], redo['dest_id']
    size = hub.human_size(sum(f.size or 0 for f in found.files))
    text = (f'From: {redo["repo_id"]}\n{len(found.files)} file(s), {size}\n'
            f'To: {hub.KIND_LABEL[kind].lower()} {repo_id} / {redo["dest_folder"] or "(root)"}')
    if found.replaced:
        text += f'\n{len(found.replaced)} file(s) are there already and are replaced:'
    if not await confirm('Retry this copy?', text, ok_label='Copy', items=found.replaced,
                         warning=[found.public or '', *found.cautions]):
        return
    if found.fs.is_bucket and kind != 'bucket':  # through the temp folder on this computer
        go_on, *room = await check_room(client, job.title, Path(tempfile.gettempdir()),
                                        lambda: space.temp_need(found.files))
        if not go_on:
            return
    await _start(client, job, _spec(redo, 'copy_to', entries=found.entries, dest_kind=kind, dest_id=repo_id,
                                    dest_folder=redo['dest_folder'], dest_revision=redo['dest_revision']),
                 room=tuple(room), success=f'Copied to {hub.KIND_LABEL[kind].lower()} {repo_id}',
                 changes=(kind, repo_id))


_STEPS: dict[str, tuple[Callable[[Job], Found], Callable]] = {
    'download': (look_download, ask_download), 'upload': (look_upload, ask_upload), 'push': (look_push, ask_push),
    'sync_up': (look_sync, ask_sync), 'copy_to': (look_copy, ask_copy)}
