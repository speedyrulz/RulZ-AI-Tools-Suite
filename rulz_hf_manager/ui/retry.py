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
from .common import Caution, OnceGuard, await_dialog, confirm, notify_error, warning_row

log = logging.getLogger('rulz_hf_manager')

_once = OnceGuard()  # for all tabs together: two clicks, or two tabs, make one job
_asking: dict[str, str] = {}  # a job's mark -> the id of the tab where its Retry is open

SECOND_PR = 'An earlier try may already have opened a pull request. This can open a second one: check the repo first.'
CLOCKS_APART = 300  # seconds this computer's clock and the Hub's may differ


class Refused(Exception):
    """Why this cannot be tried again, or not now."""


async def retry(job: Job) -> None:
    client = ui.context.client  # the button is gone as soon as the list is drawn anew
    if _asking.get(job.mark, client.id) != client.id:
        ui.notify('Its Retry is already open in another tab.', type='info')
        return
    await _once.run(job.mark, lambda: _retry(client, job))


async def _retry(client: Client, job: Job) -> None:
    if not job.can_retry or not any(j is job for j in manager.jobs):  # an old card in another tab
        return
    look, ask = _STEPS[job.redo['op']]
    _asking[job.mark] = client.id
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
            await run.io_bound(found.clear)
            return
        with client.content:
            await ask(client, job, found)
    except Exception as e:  # noqa: BLE001
        if not isinstance(e, (Refused, ValueError)):
            log.info('Retry of "%s" not started: %s', job.title, hub.friendly_error(e))
        if not client.is_deleted:
            with client.content:
                notify_error(str(e) if isinstance(e, Refused) else e, prefix='Not started. ')
    finally:
        del _asking[job.mark]


# --------------------------------------------------------------------------------------------------
# The account
# --------------------------------------------------------------------------------------------------

def check_account(job: Job) -> tuple[str | None, str] | None:
    """Refuse when the transfer would run as somebody else than the first time: a repo with the same name could be
    another one to them, and a private file could go to the wrong place. May ask the Hub. Returns what the new job is
    pinned to (see ``JobManager.submit``), None when anyone may run it."""
    if job.redo['op'] == 'download' and job.account == '':  # public files, without a token then
        return None
    token = hub.current_token()
    if job.token_mark is not None and job.token_mark == token_mark(token):
        return job.account, job.token_mark
    if job.account is None:
        raise Refused('It is not known which Hugging Face account this ran with. Start it again yourself.')
    now = hub.account(token)
    if now is None:
        raise Refused('Could not check which Hugging Face account you use now. Try again later.')
    if now != job.account:
        before = f'as {job.account}' if job.account else 'without a token'
        here = f'you are signed in as {now} now' if now else 'there is no token now'
        raise Refused(f'This ran {before}, and {here}. Change that back to retry it, or start it again yourself.')
    return now, token_mark(token)


# --------------------------------------------------------------------------------------------------
# What there is now, looked up in a worker thread
# --------------------------------------------------------------------------------------------------

@dataclass
class Found:
    fs: hub.RemoteFS
    entries: list[hub.Entry] = field(default_factory=list)  # what is chosen on the Hub
    files: list[hub.Entry] = field(default_factory=list)  # and the files in it
    pairs: list[tuple[Path, str]] = field(default_factory=list)  # local files and where they go
    gone: list[str] = field(default_factory=list)  # what was chosen, on the Hub or here, and is not there any more
    kept: list[list] = field(default_factory=list)  # rows of the files gone from here, for the next Retry
    replaced: list[str] = field(default_factory=list)  # files on the Hub that are there already
    cautions: list[Caution] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    card: list[str] | None = None  # the problems of a model card; None: it is none
    public: str | None = None  # the public-repo warning
    plan: Any = None
    plan_file: str = ''
    count: int = 0  # the local folder of a push or a sync, as it is now
    size: int = 0
    digest: str = ''

    def clear(self) -> None:
        if self.plan_file:
            shutil.rmtree(Path(self.plan_file).parent, ignore_errors=True)

    def state(self) -> dict:
        return {'count': self.count, 'size': self.size, 'digest': self.digest}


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
    if job.redo['create_pr'] and job.was_tried:
        found.cautions.append(SECOND_PR)


def _note_changed(found: Found, redo: dict, what: str) -> None:
    if found.digest != redo['digest']:
        found.cautions.append(f'The folder has changed since the last try: it had {hub.plural(redo["count"], "file")}, '
                              f'{hub.human_size(redo["size"])}, and has {found.count}, {hub.human_size(found.size)} '
                              f'now. {what}')


def _look_at_chosen(found: Found, paths: list[str]) -> None:
    found.entries, found.files, found.gone = found.fs.chosen_now(paths)
    if not found.files:
        raise Refused('There are no files there on the Hub any more.')
    if found.gone:
        found.cautions.append((f'No longer on the Hub and left out ({len(found.gone)} of the {len(paths)} chosen):',
                               found.gone))


def look_download(job: Job) -> Found:
    transfers.clear_after_crash(job)  # what could not be removed when the app started
    redo = job.redo
    found = Found(_fs(redo))
    _look_at_chosen(found, redo['paths'])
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
    others = {d: hub.file_state(row[0])[0] is not None for d, row in before.items() if d not in now}
    found.gone = sorted([*(d for d in now if now[d][1] is None), *(d for d, there in others.items() if not there)])
    if found.gone:
        # They stay on the list as they were: a drive can be back at the next Retry.
        found.kept = [[src, d, size, changed] for d in found.gone
                      for src, size, changed in [before.get(d) or (now[d][0], None, None)]]
        found.cautions.append((f'{hub.plural(len(found.gone), "file")} {"is" if len(found.gone) == 1 else "are"} gone from this computer '
                               f'and {"is" if len(found.gone) == 1 else "are"} left out:', found.gone))
    if redo['card'] and (unlisted := sorted(d for d, there in others.items() if there)):
        found.cautions.append((f'{hub.plural(len(unlisted), "file")} {"is" if len(unlisted) == 1 else "are"} no longer in the model card '
                               f'and {"is" if len(unlisted) == 1 else "are"} left out:', unlisted))
    left_out = set(redo['left_out'])
    if back := sorted(d for _, d in found.pairs if d in left_out):
        found.notes.append(f'{hub.plural(len(back), "file")} that the last try left out {"is" if len(back) == 1 else "are"} there again, e.g. "{back[0]}".')
    if changed := sorted(d for _, d in found.pairs if d in before and now[d][1:] != before[d][1:]):
        found.cautions.append(f'{hub.plural(len(changed), "file")} changed since the last try, e.g. "{changed[0]}". '
                              f'{"It is uploaded as it is" if len(changed) == 1 else "They are uploaded as they are"} now.')
    _note_pr(found, job)
    found.public = _public_note(redo['kind'], redo['repo_id'])
    return found


def look_push(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo))
    folder = resolve_push_folder(redo['local_dir'])
    files, found.size, found.digest = hub.push_state(folder)
    found.count = len(files)
    if not files:
        raise Refused(nothing_to_push_text(folder, False))
    found.pairs = [(folder, hub.join(redo['dest'], f)) for f in files]
    _note_changed(found, redo, 'It is pushed as it is now.')
    _note_replaced(found, found.fs, [dest for _, dest in found.pairs])
    _note_pr(found, job)
    found.public = _public_note(redo['kind'], redo['repo_id'])
    return found


def look_sync(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo), public=_public_note(redo['kind'], redo['repo_id']))
    found.plan_file = str(Path(tempfile.mkdtemp(prefix='rulz-hf-plan-')) / 'plan.jsonl')
    try:
        found.plan = found.fs.sync(redo['local_dir'], redo['remote'], 'up', False, redo['include'], redo['exclude'],
                                   found.plan_file)
        if any(op.action not in ('upload', 'skip') for op in found.plan.operations):
            raise Refused('This sync would now delete files. Open Sync and preview it again.')
        found.count, found.size, found.digest = hub.sync_state(found.plan)
        if not found.count:  # a drive that is off can leave an empty folder: nothing of it is in the bucket for sure
            which = ' that the patterns take' if redo['include'] or redo['exclude'] else ''
            raise Refused(f'There are no files{which} in "{redo["local_dir"]}" now. Is its drive connected?')
        _note_changed(found, redo, 'What is missing in the bucket is looked at as the folder is now.')
    except BaseException:
        found.clear()
        raise
    return found


def look_copy(job: Job) -> Found:
    redo = job.redo
    found = Found(_fs(redo))
    _look_at_chosen(found, redo['paths'])
    dest = hub.open_fs(redo['dest_kind'], redo['dest_id'], redo['dest_revision'])
    paths = found.fs.copy_targets(found.entries, found.files, redo['dest_kind'], redo['dest_folder'])
    if not paths:
        raise Refused('Only git\'s own .gitattributes is left there, which a bucket does not hold.')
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
        pinned = await run.io_bound(check_account, job)  # again: the question can have been open for long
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
                 success=success, changes=changes, redo=redo or job.redo, instead_of=job, pinned=pinned)


async def ask_download(client: Client, job: Job, found: Found) -> None:
    redo, target = job.redo, Path(job.redo['target'])
    if not found.files:  # the card stays: whether that is all is the user's to say
        more = f' {len(found.gone)} chosen are no longer on the Hub: {", ".join(found.gone)}.' if found.gone else ''
        ui.notify(f'Nothing left to download: what the Hub has of it is in {target}.{more}', type='info',
                  multi_line=True, timeout=10000, close_button=True)
        return
    if found.gone:
        size = hub.human_size(sum(f.size or 0 for f in found.files))
        if not await confirm('Retry this download?', f'From: {redo["repo_id"]}\n{hub.plural(len(found.files), "file")}, {size}\n'
                             f'To: {target}', ok_label='Download', warning=found.cautions):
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
    files = await run.io_bound(unfinished.files_of, found.pairs) + found.kept
    again = unfinished.make('upload', redo['kind'], redo['repo_id'], redo['revision'], files=files, message=message,
                            create_pr=create_pr, card=redo['card'], left_out=[row[1] for row in found.kept])
    await _start(client, job, _spec(redo, 'upload', pairs=found.pairs, message=message, create_pr=create_pr),
                 title=f'Upload {hub.plural(n, "file")} to {redo["repo_id"]}', redo=again,
                 success=f'Uploaded {hub.plural(n, "file")} to {redo["repo_id"]}', changes=(redo['kind'], redo['repo_id']))


async def ask_push(client: Client, job: Job, found: Found) -> None:
    redo, folder = job.redo, found.pairs[0][0]
    _title, text, label, color, _none = push_confirm_text(folder, len(found.pairs), found.size, redo['repo_id'],
                                                          redo['dest'], False)
    if redo['create_pr']:
        text += '\nAs a pull request'
    if found.replaced:
        one = len(found.replaced) == 1
        text += (f'\n{hub.plural(len(found.replaced), "file")} {"is" if one else "are"} there already. '
                 f'{"It is replaced if it differs:" if one else "Those that differ are replaced:"}')
    if not await confirm('Retry this push?', text, ok_label=label, ok_color=color, items=found.replaced,
                         warning=[found.public or '', *found.cautions]):
        return
    await _start(client, job, _spec(redo, 'push', local_dir=folder, dest=redo['dest'], message=redo['message'],
                                    mirror=False, create_pr=redo['create_pr']),
                 redo={**redo, **found.state()}, success='Folder pushed', changes=(redo['kind'], redo['repo_id']))


async def ask_sync(client: Client, job: Job, found: Found) -> None:
    redo, ok = job.redo, False
    try:
        if all(op.action == 'skip' for op in found.plan.operations):
            # The card stays. The preview compares sizes and dates: that is no proof that the bucket has every file.
            ui.notify(' '.join([f'The preview found nothing to upload from {redo["local_dir"]}.', *found.cautions]),
                      type='info', multi_line=True, timeout=10000, close_button=True)
            return
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[760px] max-w-[96vw] gap-3'):
            ui.label('Retry this sync?').classes('text-lg font-semibold')
            ui.label(f'From: {redo["local_dir"]}\nTo: {redo["repo_id"]} / {redo["remote"] or "(root)"}') \
                .classes('whitespace-pre-line')
            ops = show_plan(found.plan)
            if replaced := sum(op.reason != 'new file' for op in ops):
                warning_row(f'{hub.plural(replaced, "file")} {"is" if replaced == 1 else "are"} there already and '
                            f'{"is" if replaced == 1 else "are"} replaced. A bucket keeps no earlier '
                            'version.')
            for text in (found.public, *found.cautions):
                if text:
                    warning_row(text)
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                ui.button('Run sync', icon='sync', on_click=lambda: dialog.submit(True))
        ok = bool(await await_dialog(dialog))
    finally:
        if not ok:
            await run.io_bound(found.clear)
    if ok:
        await _start(client, job, _spec(redo, 'sync_up', plan_file=found.plan_file), success='Sync finished',
                     redo={**redo, **found.state()}, changes=(redo['kind'], redo['repo_id']), clear=found.clear)


async def ask_copy(client: Client, job: Job, found: Found) -> None:
    redo, room = job.redo, (0, '')
    kind, repo_id = redo['dest_kind'], redo['dest_id']
    size = hub.human_size(sum(f.size or 0 for f in found.files))
    text = (f'From: {redo["repo_id"]}\n{hub.plural(len(found.files), "file")}, {size}\n'
            f'To: {hub.KIND_LABEL[kind].lower()} {repo_id} / {redo["dest_folder"] or "(root)"}')
    if found.replaced:
        verb = 'is' if len(found.replaced) == 1 else 'are'
        text += f'\n{hub.plural(len(found.replaced), "file")} {verb} there already and {verb} replaced:'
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
