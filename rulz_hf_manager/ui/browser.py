"""File browser for a single repo (model / dataset / space) or bucket."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import logging
import posixpath
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

from nicegui import Client, app, events, run, ui
from nicegui.elements import markdown as nicegui_markdown

from .. import alerts, config, hub, safetensors_info, search, space, storage, transfers, unfinished, vast
from ..jobs import Job, manager
from ..platform_utils import disk_room, to_local_path, typed_local_path as _typed_local_path
from .common import (SIZE_FORMAT_JS, Caution, KeySelectTable, OnceGuard, await_dialog, browse_url, commit_fields,
                     confirm, delete_when_hidden, discard_dialog, esc_was_used, fmt_ago, fmt_date, frame, in_client,
                     name_error, notify_error, notify_ok, prompt, public_warning, refresh_repo, repo_privacy, run_job,
                     shows_repo, start_early, storage_url, warning_row)
from .pickers import pick_local, pick_remote_folder
from .repo_actions import delete_dialog, duplicate_dialog, rename_dialog, visibility_dialog
from .search_view import SearchView, amount, content, count_box, is_count
from .tensors import show_tensors
from .vast_page import add_to_basket, send_dialog


async def run_date_batches(batches: list, gate: asyncio.Semaphore, is_current, fetch, apply) -> dict:
    """Fetch the date batches, each one through ``gate`` (one gate per page, so quick folder changes cannot stack up
    more requests than it allows). ``is_current()`` is checked after getting a place and again before applying.
    Returns {'failed': bool, 'skipped': bool}; ``fetch`` is an async function of one batch."""
    outcome = {'failed': False, 'skipped': False}

    async def one(batch: list) -> None:
        async with gate:
            if not is_current():  # another folder (or a refresh) was opened while this batch waited
                outcome['skipped'] = True
                return
            try:
                dates = await fetch(batch)
            except Exception as e:  # noqa: BLE001  (the list is already there: missing dates are no error)
                log.info('No dates for a batch: %s', e)
                outcome['failed'] = True
                return
            if not is_current():
                outcome['skipped'] = True
                return
            apply(dates)

    await asyncio.gather(*(one(b) for b in batches))
    return outcome

TEXT_EXT = {'.md', '.txt', '.json', '.jsonl', '.yaml', '.yml', '.toml', '.py', '.js', '.ts', '.tsx', '.jsx', '.sh',
            '.cfg', '.ini', '.csv', '.tsv', '.html', '.css', '.xml', '.sql', '.gitattributes', '.gitignore',
            '.dockerfile', '.env', '.log', '.rst', '.jinja', '.j2', '.ipynb', '.tex', '.r', '.rs', '.go', '.java',
            '.c', '.h', '.cpp', '.hpp', '.license', '.conf', '.properties'}
TEXT_NAMES = {'readme', 'license', 'dockerfile', 'makefile', 'requirements.txt', '.gitattributes', '.gitignore',
              'notice', 'citation.cff', 'tokenizer.model.txt'}
IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.bmp', '.ico'}
LANGUAGE = {'.md': 'Markdown', '.json': 'JSON', '.jsonl': 'JSON', '.ipynb': 'JSON', '.yaml': 'YAML', '.yml': 'YAML',
            '.toml': 'TOML', '.py': 'Python', '.js': 'JavaScript', '.ts': 'TypeScript', '.tsx': 'TSX', '.jsx': 'JSX',
            '.sh': 'Shell', '.html': 'HTML', '.css': 'CSS', '.xml': 'XML', '.sql': 'SQL', '.dockerfile': 'Dockerfile'}
WEIGHT_EXT = {'.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.gguf', '.onnx', '.h5', '.msgpack', '.tflite',
              '.pb', '.mlmodel', '.npz', '.npy', '.model', '.ggml', '.engine', '.pkl', '.joblib', '.keras'}
TABLE_EXT = {'.parquet', '.csv', '.tsv', '.arrow', '.jsonl', '.feather', '.avro', '.orc', '.xlsx', '.lance'}
PREVIEW_LIMIT = 5 * 1024 * 1024
MOD_TIP_REPO = 'Date of the last commit that changed it. The Hub keeps no date for when a file was first added.'
MOD_TIP_BUCKET = "The file's own date (its last change before the upload), or else when it was uploaded"

log = logging.getLogger(__name__)

_temp_downloads: list[tuple[Path, float]] = []


def _sweep_downloads(now: float) -> None:
    # Remove entries individually so concurrent worker appends are never lost.
    for entry in _temp_downloads[:]:
        if now - entry[1] >= 6 * 60 * 60:
            hub.cleanup_temp(entry[0])
            for job in list(manager.jobs):  # a file that no tab has got: its card has nothing to save now
                if isinstance(job.result, tuple) and job.result[0] == entry[0]:
                    job.result = None
                    manager.bump()
            try:
                _temp_downloads.remove(entry)
            except ValueError:  # another sweep (a second download started meanwhile) removed it first
                pass


async def _sweep_downloads_off_loop(now: float) -> None:
    """``_sweep_downloads`` in a worker thread: deleting a GB-sized zip takes seconds, and not on the event loop."""
    try:
        await run.io_bound(_sweep_downloads, now)
    except Exception:  # noqa: BLE001  (a file in use: the next download sweeps again)
        log.info('Could not clear old downloads', exc_info=True)


class UpdateThrottle:
    """Push a table update at most every ``every`` seconds while changes arrive in quick succession; ``flush`` pushes
    the last one. A 10,000-row table is ~3 MB to send and ~0.1 s of JSON on the event loop per update."""

    def __init__(self, push, every: float = 0.5, clock=time.monotonic) -> None:
        self._push, self._every, self._clock = push, every, clock
        self._last = None
        self._dirty = False

    def mark(self) -> None:
        self._dirty = True
        if self._last is None or self._clock() - self._last >= self._every:
            self.flush()

    def flush(self) -> None:
        if self._dirty:
            self._dirty = False
            self._last = self._clock()
            self._push()


def _cleanup_temp_downloads() -> None:
    for p, _ in _temp_downloads:
        hub.cleanup_temp(p)


async def _sweep_old_temp() -> None:
    # Closing the console window kills the app before its shutdown hook runs, which used to leave the zips made
    # for browser downloads (often GBs) in the temp folder for good: clear what earlier runs left behind.
    await run.io_bound(hub.sweep_stale_temp)


async def _sweep_while_running() -> None:
    # In the tray the app runs for weeks: without this a zip nobody needs any more stayed until the next download
    # through the browser, or until the app was closed.
    if _temp_downloads:
        await _sweep_downloads_off_loop(time.time())


app.on_startup(_sweep_old_temp)
app.timer(30 * 60, _sweep_while_running, immediate=False)
app.on_shutdown(_cleanup_temp_downloads)


# A previewed README is somebody else's HTML. NiceGUI's sanitizer (DOMPurify) takes the scripts out, but left a <style>
# that restyled the app and a <form> that sent what was typed to another site; and an element could cover the whole
# window, also with Quasar's own classes. "contain" keeps everything inside the preview, whatever its position.
README_GUARD = '''<style>.rz-readme { contain: paint; overflow-x: auto; }</style>
<script type="module">
import DOMPurify from 'dompurify';
DOMPurify.setConfig({FORBID_TAGS: ['style', 'form']});
</script>'''
MARKDOWN_EXTRAS = ['fenced-code-blocks', 'tables']


def _render_markdown(text: str) -> bool:
    return len(text.encode('utf-8')) <= 200 * 1024


def _warm_markdown(text: str) -> None:
    """Convert in a worker thread into NiceGUI's cache, so ui.markdown finds it there instead of converting on the
    event loop. The call must match ui.markdown's own exactly: lru_cache keys ``extras=`` apart from a positional.
    A call that does not match converts the text twice and keeps both."""
    freeze = getattr(nicegui_markdown, '_freeze', None)
    if freeze:  # NiceGUI 4.2: the extras as a frozen mapping
        nicegui_markdown.prepare_content(text, freeze(dict.fromkeys(MARKDOWN_EXTRAS)))
    else:
        nicegui_markdown.prepare_content(text, extras=' '.join(MARKDOWN_EXTRAS))


def _suffix(name: str) -> str:
    name = name.lower()
    if name.startswith('.') and name.count('.') == 1:
        return name
    return '.' + name.rsplit('.', 1)[-1] if '.' in name else ''


def file_icon(name: str, is_dir: bool) -> str:
    if is_dir:
        return 'folder'
    s = _suffix(name)
    if s in WEIGHT_EXT:
        return 'memory'
    if s in {'.json', '.yaml', '.yml', '.toml', '.cfg', '.ini'}:
        return 'data_object'
    if s in {'.md', '.txt', '.rst'} or name.lower().startswith('readme'):
        return 'article'
    if s in {'.py', '.js', '.ts', '.sh', '.ipynb', '.rs', '.go', '.c', '.cpp', '.java'}:
        return 'code'
    if s in IMAGE_EXT:
        return 'image'
    if s in {'.mp3', '.wav', '.flac', '.ogg', '.m4a'}:
        return 'audio_file'
    if s in {'.mp4', '.mov', '.webm', '.mkv', '.avi'}:
        return 'movie'
    if s in TABLE_EXT:
        return 'table_view'
    if s in {'.zip', '.tar', '.gz', '.tgz', '.7z', '.xz', '.zst'}:
        return 'folder_zip'
    if s in {'.gitattributes', '.gitignore'}:
        return 'settings'
    if s == '.pdf':
        return 'picture_as_pdf'
    return 'insert_drive_file'  # not 'draft': Material Icons has no such glyph, the blank text spilled over the checkbox


def is_text_file(name: str) -> bool:
    lower = name.lower()
    return _suffix(lower) in TEXT_EXT or lower in TEXT_NAMES or lower.startswith('readme')


# ---------------------------------------------------------------- upload safety (decisions the page closure calls)

def _full_local_path(text: str) -> str:
    """The typed folder as a full, normalised path ("." and ".." collapsed the way the system reads them, see
    hub.full_path; no drive mappings resolved). Raises ValueError for an empty box or a path that is not a full one.
    Does not check that the folder exists."""
    return hub.full_path(_typed_local_path(text))


def _is_local_dir(local_dir: str) -> bool:
    try:
        return Path(local_dir).is_dir()
    except OSError as e:  # a permission or network error: is_dir() does not swallow every one
        raise ValueError(f'Could not open the local folder: {local_dir}') from e


def resolve_push_folder(text: str) -> Path:
    """The folder typed into "Push a whole folder", as a full path. Raises ValueError (plain message) when the box is
    empty, the path is not a full one, or the folder does not exist. An empty box once became Path(''): the app's
    own folder, which was then pushed (and with Mirror, the repo files not in it were deleted). Touches the disk
    (a network path can hang): call it off the event loop."""
    # Checked on the path as typed, then normalised: on Linux realpath reads "/data/missing/../models" as
    # /data/models, a folder the typed path does not open.
    local_dir = _typed_local_path(text)
    if not _is_local_dir(local_dir):
        raise ValueError(f'Local folder not found: {local_dir}')
    return Path(hub.full_path(local_dir))


def resolve_sync_folder(text: str, direction: str) -> str:
    """The local folder of a bucket Sync, as a full path (the string the sync is given). Going up the folder must
    exist; going down it may not exist yet (the sync creates it), but it must still be a full path: ".", ".." or "C:"
    once meant the app's own folder. Call it off the event loop."""
    if direction == 'up':
        return str(resolve_push_folder(text))
    return _full_local_path(text)


def check_still_current(before, now, dialog_open: bool) -> bool:
    """Whether a folder check that ran off the event loop still counts: the dialog is open and nothing changed while
    it ran (``before`` / ``now``: the typed text, or the Sync dialog's change counter). Otherwise its result is for a
    folder the box no longer shows, and it is dropped."""
    return dialog_open and before == now


def nothing_to_push_text(local_dir: Path, mirror: bool) -> str:
    """What the app says when a push would send no file. A Mirror push then stops too: it would only delete."""
    text = f'Nothing to push: {local_dir} has no files to upload.'
    if mirror:
        text += (' Mirror was not run, so nothing was deleted from the repo. To empty a repo folder, select its files '
                 'and use Delete.')
    return text


def push_confirm_text(local_dir: Path, count: int, size: int, repo_id: str, dest: str,
                      mirror: bool) -> tuple[str, str, str, str, str]:
    """(title, message, OK label, OK colour, warning) for the question asked before every push."""
    message = (f'From: {local_dir}\n{hub.plural(count, "file")}, {hub.human_size(size)}\n'
               f'To: {repo_id} / {dest or "(root)"}')
    if mirror:
        return ('Mirror the folder?', message, 'Mirror', 'warning',
                'Files in the repo folder that do not exist locally will be deleted, in a last commit once every '
                'upload has gone through.')
    return 'Push this folder?', message, 'Push', 'primary', ''


def model_card_pick(kind: str, paths: list) -> Path | None:
    """The RulZ AI Trainer card folder to offer as a model card, or None. Only in a model repo: in a Space the card's
    README would replace the README that holds the Space's settings. Elsewhere the pick is not looked at as a card
    at all, so a damaged card is uploaded normally (without its helper files) instead of being refused."""
    if kind != 'model':
        return None
    return hub.find_model_card(paths)


def overwrite_check_warning(check_failed: bool, is_bucket: bool) -> str | None:
    """The warning shown when the check for files that already exist failed: none of them are flagged then."""
    if not check_failed:
        return None
    text = 'Could not check which files already exist. Files with the same name will be overwritten.'
    return text + ' A bucket keeps no earlier version.' if is_bucket else text


def card_helpers_note(n: int) -> str:
    return f'Left out: {hub.plural(n, "model-card helper file")} (card.json and civitai.txt are never uploaded).'


async def confirm_upload(fs: hub.RemoteFS, pairs: list[tuple[str | Path, str]], source_label: str,
                         destination: str, public_note: str | None = None,
                         warnings: list[str] | None = None, notes: list[str] | None = None, *,
                         title: str = 'Upload', cautions: list[Caution] | None = None, message: str = '',
                         create_pr: bool = False) -> tuple[bool, str, bool]:
    """Show a summary of what will be uploaded. Returns (ok, commit message, create_pr).
    ``destination``: text for the Destination line: the folder the paths were made for, not the one open now.
    ``public_note``: the public-repo warning (see public_warning). ``warnings``: problems found in a model card; Upload
    stays disabled until "Upload anyway" is ticked. ``notes``: plain extra lines under the destination. ``cautions``:
    more warnings, with nothing to tick. ``message`` and ``create_pr``: what the boxes start with."""
    seen: set[str] = set()
    twice = sorted({d for _, d in pairs if d in seen or seen.add(d)})
    if twice:
        # Two picked files with the same name (a/model.bin and b/model.bin) would both go to one path, and one
        # of them would silently not be uploaded.
        notify_error(f'{hub.plural(len(twice), "file")} would be uploaded to the same place, e.g. "{twice[0]}". '
                     'Pick their folders instead, or upload them one at a time.')
        return False, '', False
    check_failed = False
    try:
        conflicts = await run.io_bound(fs.existing, [d for _, d in pairs])
    except Exception:  # noqa: BLE001  (the upload stays possible, but the dialog says nothing was checked)
        conflicts = set()
        check_failed = True
    overwrite_note = overwrite_check_warning(check_failed, fs.is_bucket)
    total = await run.io_bound(_local_total, [s for s, _ in pairs])  # thousands of stat calls: not on the loop
    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[620px] max-w-[95vw] gap-3'):
        ui.label(title).classes('text-lg font-semibold')
        ui.label(f'{hub.plural(len(pairs), "file")}, {hub.human_size(total)} from {source_label}')
        ui.label(f'Destination: {fs.repo_id} / {destination}').classes('rulz-mono text-sm')
        for note in notes or []:
            ui.label(note).classes('text-sm rulz-muted')
        anyway = None
        if warnings:
            with ui.column().classes('gap-1 rz-warn w-full'):
                for w in warnings:
                    with ui.row().classes('items-center gap-2 no-wrap'):
                        ui.icon('warning')
                        ui.label(w)
                ui.label('Fix the card in RulZ AI Trainer and write it again, then upload it.') \
                    .classes('text-sm')
            anyway = ui.checkbox('Upload anyway', value=False)
        for text in (public_note, *(cautions or [])):
            if text:
                warning_row(text)
        with ui.scroll_area().classes('max-h-48 w-full rz-box'):
            for _, d in pairs[:300]:
                with ui.row().classes('items-center gap-2 no-wrap'):
                    ui.icon('sync_problem' if d in conflicts else 'add', size='xs',
                            color='warning' if d in conflicts else 'positive')
                    ui.label(d).classes('rulz-mono text-sm')
            if len(pairs) > 300:
                ui.label(f'... and {len(pairs) - 300} more').classes('text-sm rulz-muted')
        if conflicts:
            warning_row(f'{hub.plural(len(conflicts), "file")} already '
                        f'{"exists" if len(conflicts) == 1 else "exist"} and will be overwritten.')
        if overwrite_note:
            warning_row(overwrite_note)
        msg, pr = commit_fields(fs, message or (f'Upload {len(pairs):,} files' if len(pairs) > 1 else
                                                f'Upload {pairs[0][1]}'))
        if pr:
            pr.value = create_pr
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
            go_btn = ui.button('Upload', icon='upload', on_click=lambda: dialog.submit(True))
            if anyway is not None:
                go_btn.bind_enabled_from(anyway, 'value')
    try:
        ok = await dialog
        message = (msg.value if msg else '') or 'Upload files'
        create_pr = bool(pr.value) if pr else False
    finally:
        discard_dialog(dialog)
    return bool(ok), message, create_pr


def show_plan(plan) -> list:
    """What a bucket sync will do, as chips and a table. Returns the operations that change something."""
    s = plan.summary()
    with ui.row().classes('gap-2'):
        for key, icon, color in (('uploads', 'upload', 'primary'), ('downloads', 'download', 'primary'),
                                 ('deletes', 'delete', 'negative'), ('skips', 'check', 'grey')):
            if s.get(key):
                ui.chip(f'{s[key]} {key}', icon=icon, color=color, text_color='white').props('dense')
        ui.chip(f'{hub.human_size(s.get("total_size", 0))} to transfer', icon='swap_vert') \
            .props('dense outline')
    ops = [op for op in plan.operations if op.action != 'skip']
    if ops:
        ui.table(columns=[
            {'name': 'action', 'label': 'Action', 'field': 'action', 'align': 'left'},
            {'name': 'path', 'label': 'Path', 'field': 'path', 'align': 'left'},
            {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', ':format': SIZE_FORMAT_JS},
            {'name': 'reason', 'label': 'Why', 'field': 'reason', 'align': 'left'},
        ], rows=[{'id': i, 'action': op.action, 'path': op.path, 'size': op.size, 'reason': op.reason}
                 for i, op in enumerate(ops)], row_key='id', pagination={'rowsPerPage': 8}) \
            .props('flat dense bordered').classes('w-full rulz-table')
    else:
        ui.label('Everything is already in sync.').classes('rz-ok')
    return ops


async def check_room(client: Client, title: str, folder: Path,
                     measure: Callable[[], space.Need]) -> tuple[bool, int, str]:
    """Before a download into ``folder``: (go on?, bytes it needs, drive). Asks when it looks too big for the drive.
    ``measure`` lists the files (off the loop). When that or reading the drive fails, the download goes on as before.
    Everything is drawn into the tab's page, not the caller's slot: that can be a dialog that is gone by then. When the
    page itself is gone (the user moved on meanwhile), what fits goes on; what does not is not started, and an alert
    says so."""
    def look() -> tuple[space.Need, space.Room] | None:
        room = disk_room(folder)
        return (measure(), room) if room else None

    notice = None
    if not client.is_deleted:
        with client.content:
            notice = ui.notification('Checking free space...', spinner=True, timeout=None)
    try:
        found = await run.io_bound(look)
    except Exception as e:  # noqa: BLE001  (the download itself reports what is wrong)
        log.info('Free space not checked: %s', e)
        found = None
    finally:
        if notice and not client.is_deleted:
            notice.dismiss()
    if not found:
        return True, 0, ''
    need, room = found
    others = space.still_needed(manager.jobs, room.volume)
    if space.short(need, room.free, others):
        if client.is_deleted:
            log.warning('Not started, not enough free space: %s', title)
            alerts.add('error', 'Not enough free space', f'Not started: {title}')
            return False, 0, ''
        with client.content:
            go_on = await confirm('Not enough free space', space.describe(need, folder, room.free, others),
                                  ok_label='Download anyway')
        if not go_on or client.is_deleted:
            return False, 0, ''
    return True, need.bytes, room.volume


def _refresh_after(changes: tuple[str, str] | None) -> dict:
    if not changes:
        return {}

    def refresh(job: Job) -> None:
        refresh_repo(*changes)
    return {'on_success': refresh, 'on_cancel': refresh}


def run_download(client: Client, room: tuple[int, str], title: str, fn: Callable, quiet: bool = False, **kw) -> None:
    """``run_job`` in the tab's page, with what the download still needs (``room``: bytes, drive) noted on the job, for
    the check before the next one. Without the page (it was left during the check) the job runs all the same, and so it
    does with ``quiet`` (one of many: a message for each would cover the page)."""
    if quiet or client.is_deleted:
        job = manager.submit(title, fn, **{k: v for k, v in kw.items() if k in (
            'icon', 'stoppable', 'dropped', 'redo', 'no_retry', 'instead_of', 'pinned')},
                             on_error=lambda job: in_client(client, lambda: notify_error(
                                 job.error, prefix=f'{title} failed: ')),
                             **_refresh_after(kw.get('changes')))
        if job:
            job.repo = kw.get('changes')
    else:
        with client.content:
            job = run_job(title, fn, **kw)
    if job:
        job.need_bytes, job.volume = room


def download_folder(kind: str, repo_id: str) -> Path:
    """Where the files of a repo go on this computer."""
    namespace, name = repo_id.split('/')
    return config.get().effective_download_dir() / f'{kind}s' / namespace / name


def download_to_folder(client: Client, room: tuple[int, str], fs: hub.RemoteFS, entries: list[hub.Entry],
                       target: Path, title: str, quiet: bool = False) -> None:
    """Start the job that downloads ``entries`` of a repo into ``target``. Its room was looked at before."""
    where = fs.kind, fs.repo_id, fs.revision
    what = transfers.make('download', *where, entries=entries, target=target)

    def work(job: Job) -> Path:
        transfers.run(what, job)
        return target
    run_download(client, room, title, work, quiet=quiet, icon='download', stoppable=True,
                 success=lambda job: f'Saved to {job.result}',
                 redo=unfinished.make('download', *where, paths=unfinished.paths_of(entries),
                                      target=str(target.absolute()), since=time.time()))


@ui.page('/browse/{kind}/{namespace}/{name}')
async def browse_page(kind: str, namespace: str, name: str, path: str = '', rev: str = '') -> None:
    if kind not in hub.KINDS:
        ui.navigate.to('/')
        return
    settings = config.get()
    repo_id = f'{unquote(namespace)}/{unquote(name)}'
    fs = hub.open_fs(kind, repo_id, rev or None)
    is_bucket = fs.is_bucket

    def spec(op: str, **args) -> dict:
        return transfers.make(op, kind, repo_id, rev or None, **args)

    def redo(op: str, **args) -> dict:  # the same for a Retry, which looks at everything anew
        return unfinished.make(op, kind, repo_id, fs.revision, **args)
    state: dict = {'folder': path.strip('/'), 'entries': {}, 'virtual': set(), 'summary': {}}
    try:
        settings.add_recent(kind, repo_id)
    except OSError:
        pass

    def current_url(folder: str | None = None) -> str:
        return browse_url(kind, repo_id, state['folder'] if folder is None else folder, fs.revision)

    ui.add_head_html(README_GUARD)
    with frame('browse', repo=(kind, repo_id)) as look:
        new = look.new
        if new:  # the new look: the way back to My Hub above the page's header
            with ui.link(target='/').classes('rz-back').props('aria-label="Back to My Hub"'):
                ui.icon('arrow_back')
                ui.label('My Hub')
        # ---------------------------------------------------------------- header card
        with ui.card().classes('rulz-card w-full p-4 gap-2' + (' rz-repo-head' if new else '')):
            # Wrapping row: on narrow windows the action buttons drop below the title instead of overlapping it.
            with ui.row().classes('w-full items-center gap-3'):
                with ui.row().classes('items-center gap-3 no-wrap min-w-0 flex-1').style('flex-basis: 320px'):
                    ui.icon(hub.KIND_ICON[kind], size='28px').classes('rz-kind-tile')
                    with ui.column().classes('gap-0 min-w-0 flex-1'):
                        ui.label(hub.KIND_LABEL[kind]).classes('text-xs uppercase rulz-muted tracking-wider')
                        with ui.row().classes('items-center gap-1 no-wrap min-w-0 w-full'):
                            ui.label(repo_id).classes('text-xl font-semibold ellipsis min-w-0').tooltip(repo_id)
                            ui.button(icon='content_copy', on_click=lambda: (ui.clipboard.write(repo_id),
                                                                               ui.notify('Copied id'))) \
                                .props('flat round dense size=sm aria-label="Copy id"').tooltip('Copy id')
                        badges = ui.row().classes('items-center gap-1')
                with ui.row().classes('items-center gap-1 no-wrap ml-auto rz-repo-actions'):
                    if not is_bucket:
                        branch_select = ui.select([fs.revision or 'main'], value=fs.revision or 'main',
                                                  label='Branch').props('outlined dense options-dense').classes('w-40')
                    fav = ui.button(icon='star' if settings.is_favorite(kind, repo_id) else 'star_outline',
                                    color=None).props('flat round aria-label="Favorite"').classes('rz-kind-icon').tooltip('Favorite')
                    fav.props['aria-pressed'] = 'true' if settings.is_favorite(kind, repo_id) else 'false'
                    ui.button('Open on HF', icon='open_in_new',
                              on_click=lambda: ui.navigate.to(hub.web_url(kind, repo_id, revision=fs.revision),
                                                              new_tab=True)).props('flat no-caps') \
                        .classes('whitespace-nowrap')
                    manage_btn = ui.button(icon='settings').props('flat round aria-label="Manage"').tooltip('Manage')
                with manage_btn:
                    with ui.menu().props('auto-close'):
                        ui.menu_item('Rename / transfer...', on_click=lambda: rename_dialog(
                            kind, repo_id, on_done=lambda new: ui.navigate.to(browse_url(kind, new))))
                        ui.menu_item('Change visibility (public / private)...', on_click=lambda: visibility_dialog(
                            kind, repo_id, bool(state['summary'].get('private')), on_done=lambda _: load_summary()))
                        if not is_bucket:
                            ui.menu_item('Create branch...', on_click=lambda: new_branch())
                            ui.menu_item('Duplicate...', on_click=lambda: duplicate_dialog(kind, repo_id))
                            storage_item = ui.menu_item('Storage report',
                                                        on_click=lambda: ui.navigate.to(storage_url(kind, repo_id)))
                            storage_item.set_visibility(False)  # until it is known whose repo this is
                        ui.separator()
                        ui.menu_item('Delete...', on_click=lambda: delete_dialog(
                            kind, repo_id, on_done=lambda: ui.navigate.to('/'))).classes('text-negative')

        def toggle_fav() -> None:
            added = settings.toggle_favorite(kind, repo_id)
            fav.props['aria-pressed'] = 'true' if added else 'false'
            fav.props(f'icon={"star" if added else "star_outline"}')
            ui.notify('Added to favorites' if added else 'Removed from favorites')
        fav.on_click(toggle_fav)

        # ---------------------------------------------------------------- tabs
        tabs = None
        if not is_bucket:
            with ui.tabs().props('dense align=left no-caps inline-label').classes('w-full rz-tabs') as tabs:
                ui.tab('files', 'Files', icon='folder')
                ui.tab('history', 'History', icon='history')
        panels = ui.tab_panels(tabs, value='files', animated=False).classes('w-full bg-transparent')
        with panels:
            with ui.tab_panel('files').classes('p-0 gap-3'):
                # ---------------------------------------------------------- toolbar
                with ui.card().classes('rulz-card w-full p-2 gap-2'):
                    with ui.row().classes('w-full items-center gap-1'):
                        with ui.button('Upload', icon='upload').props('unelevated no-caps') as upload_btn:
                            with ui.menu().props('auto-close'):
                                with ui.menu_item(on_click=lambda: upload_from_computer()):
                                    with ui.row().classes('items-center gap-3 no-wrap'):
                                        ui.icon('computer')
                                        with ui.column().classes('gap-0'):
                                            ui.label('Files or folders from this computer')
                                            ui.label('Best for big files: read straight from disk').classes(
                                                'text-xs rulz-muted')
                                with ui.menu_item(on_click=lambda: upload_from_browser()):
                                    with ui.row().classes('items-center gap-3 no-wrap'):
                                        ui.icon('file_upload')
                                        with ui.column().classes('gap-0'):
                                            ui.label('Drag & drop files')
                                            ui.label('Through the browser').classes('text-xs rulz-muted')
                                with ui.menu_item(on_click=lambda: sync_dialog()):
                                    with ui.row().classes('items-center gap-3 no-wrap'):
                                        ui.icon('sync')
                                        with ui.column().classes('gap-0'):
                                            ui.label('Sync a folder...' if is_bucket else 'Push a whole folder...')
                                            ui.label('Only changed files are transferred').classes(
                                                'text-xs rulz-muted')
                        folder_btn = ui.button('New folder', icon='create_new_folder', on_click=lambda: new_folder()) \
                            .props('flat no-caps')
                        toolbar_line = ui.separator().props('vertical').classes('mx-1')
                        with ui.button('Download', icon='download').props('flat no-caps') as dl_btn:
                            with ui.menu().props('auto-close'):
                                ui.menu_item('To my download folder', on_click=lambda: download_selected(False))
                                ui.menu_item('Through the browser (single file / zip)',
                                             on_click=lambda: download_selected(True))
                                sync_item = ui.menu_item('Sync bucket folder to this computer...',
                                                         on_click=lambda: sync_dialog('down')) if is_bucket else None
                        with ui.button('To vast.ai', icon='cloud_upload').props('flat no-caps') as vast_btn:
                            with ui.menu().props('auto-close'):
                                ui.menu_item('Send to my vast.ai instance...',
                                             on_click=lambda: send_dialog(vast_sources()))
                                ui.menu_item('Add to the vast.ai transfer list',
                                             on_click=lambda: add_to_basket(vast_sources()))
                        vast_btn.tooltip('Straight from Hugging Face to your vast.ai instance: the ticked files '
                                         'and folders, or everything here')
                        why_off: list = []  # (button, its tooltip): the reason shows while it cannot be pressed
                        rename_btn = ui.button('Rename', icon='drive_file_rename_outline',
                                               on_click=lambda: once.run('rename', rename_selected)) \
                            .props('flat no-caps')
                        move_btn = ui.button('Move', icon='drive_file_move',
                                             on_click=lambda: once.run('move', lambda: move_selected(False))) \
                            .props('flat no-caps')
                        copy_btn = ui.button('Copy', icon='file_copy',
                                             on_click=lambda: once.run('copy', lambda: move_selected(True))) \
                            .props('flat no-caps')
                        copy_to_btn = ui.button('Copy to...', icon='move_up', on_click=lambda: copy_to_dialog()) \
                            .props('flat no-caps').tooltip('Copy into another repo or bucket (server-side)')
                        delete_btn = ui.button('Delete', icon='delete_outline',
                                               on_click=lambda: once.run('delete', delete_selected)) \
                            .props('flat no-caps color=negative')
                        for b, why in ((rename_btn, 'Tick one file or folder to rename it'),
                                       (move_btn, 'Tick files or folders first'), (copy_btn, 'Tick files or folders first'),
                                       (delete_btn, 'Tick files or folders first')):
                            with b:
                                why_off.append((b, ui.tooltip(why)))
                        sel_count = None
                        if new:  # the new look: the actions on ticked files show only while files are ticked
                            with ui.element('div').classes('rz-sel-group') as sel_group:
                                sel_count = ui.label('').classes('rz-sel-count')
                            for b in (rename_btn, move_btn, copy_btn, copy_to_btn, delete_btn):
                                b.move(sel_group)
                            sel_group.set_visibility(False)
                        ui.space()
                        # debounce: a filter change sends the whole table (~3 MB for 10,000 rows): not on every key
                        filter_box = ui.input(placeholder='Filter...').classes('w-48') \
                            .props('dense outlined clearable debounce=250')
                        with filter_box.add_slot('prepend'):
                            ui.icon('filter_list')
                        with ui.row().classes('items-center gap-1 no-wrap'):
                            ui.button('Search all folders', icon='manage_search', on_click=lambda: results.search()) \
                                .classes('rz-search-all').props('flat no-caps aria-label="Search all folders"') \
                                .tooltip('Search all folders: looks for the text in the box in the open folder and '
                                         'everything below it (Enter does the same). * and ? work.')
                            ui.button(icon='refresh', on_click=lambda: results.search_again() if results.found
                                      else refresh()).props('flat round aria-label="Refresh"').tooltip('Refresh')
                    with ui.row().classes('w-full items-center gap-0 px-1 rulz-crumb no-wrap') as crumbs:
                        pass

                virtual_note = ui.row().classes('w-full items-center gap-2 no-wrap rz-banner info')
                with virtual_note:
                    ui.icon('info')
                    ui.label('This folder is new. It will appear on the Hub as soon as you upload files into it.')
                virtual_note.set_visibility(False)
                search_banner = ui.row().classes('w-full items-center gap-2 rz-banner info')

                # ---------------------------------------------------------- table
                columns = [
                    {'name': 'name', 'label': 'Name', 'field': 'name', 'align': 'left', 'sortable': True,
                     ':sort': '(a, b, rowA, rowB) => (rowB.is_dir - rowA.is_dir) || a.localeCompare(b, undefined, '
                              '{numeric: true, sensitivity: "base"})'},
                    {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True,
                     ':format': SIZE_FORMAT_JS},
                    {'name': 'modified', 'label': 'Updated', 'field': 'modified', 'align': 'left',
                     'sortable': True},
                    {'name': 'uploaded', 'label': 'Uploaded', 'field': 'uploaded', 'align': 'left',
                     'sortable': True},
                    {'name': 'actions', 'label': '', 'field': 'path', 'align': 'right'},
                ]
                table = KeySelectTable(columns=columns, rows=[], row_key='path', selection='multiple',
                                       pagination={'rowsPerPage': settings.page_size, 'sortBy': 'name'}) \
                    .props('flat bordered binary-state-sort :rows-per-page-options="[50,100,250,0]" '
                           'no-data-label="This folder is empty." loading-label="Loading..." '
                           'no-results-label="No file matches the filter."') \
                    .classes('w-full rulz-table')
                table.bind_filter_from(filter_box, 'value')
                table.add_slot('body-cell-name', r'''
                    <q-td :props="props">
                      <div class="row items-center no-wrap q-gutter-x-sm cursor-pointer rulz-name"
                           role="button" tabindex="0"
                           @keydown.enter="$event.currentTarget.click()" @keydown.space.prevent="$event.currentTarget.click()"
                           @click="$parent.$emit('open_entry', props.row)">
                        <q-icon :name="props.row.icon" size="20px"
                                :class="props.row.is_dir ? 'rz-ic-dir' : (props.row.icon === 'memory' ? 'rz-ic-weight' : 'rz-ic-file')"/>
                        <span v-if="props.row.n !== undefined" class="break-all min-w-[200px]"
                              style="white-space: normal"><span class="rulz-muted">{{
                          props.row.path.slice(0, props.row.path.lastIndexOf('/') + 1) }}</span>{{
                          props.row.path.slice(props.row.path.lastIndexOf('/') + 1) }}</span>
                        <span v-else :class="props.row.is_dir ? 'text-weight-medium' : ''">{{ props.row.name }}</span>
                        <q-badge v-if="props.row.storage" class="rz-badge" :label="props.row.storage"/>
                        <q-badge v-if="props.row.virtual" class="rz-badge rz-new" label="new"/>
                      </div>
                    </q-td>''')
                # The date itself, with "3 d ago" on hover. Sorting works on the text: it is YYYY-MM-DD HH:MM.
                table.add_slot('body-cell-modified', r'''
                    <q-td :props="props"><span :title="props.row.modified_ago">{{ props.row.modified }}</span></q-td>''')
                table.add_slot('body-cell-uploaded', r'''
                    <q-td :props="props"><span :title="props.row.uploaded_ago">{{ props.row.uploaded }}</span></q-td>''')
                table.add_slot('header-cell-modified', '<q-th :props="props">{{ props.col.label }}<q-tooltip>'
                               + (MOD_TIP_BUCKET if is_bucket else MOD_TIP_REPO) + '</q-tooltip></q-th>')
                table.add_slot('header-cell-uploaded', '<q-th :props="props">{{ props.col.label }}<q-tooltip>'
                               'When this version was uploaded to the bucket</q-tooltip></q-th>')
                table.add_slot('body-cell-actions', r'''
                    <q-td :props="props" auto-width>
                      <q-btn v-if="props.row.n !== undefined" flat dense round size="sm" icon="folder_open"
                             aria-label="Open folder"
                             @click.stop="$parent.$emit('row_action', {action: 'folder', row: props.row})">
                        <q-tooltip>Open folder</q-tooltip></q-btn>
                      <q-btn v-if="!props.row.is_dir && props.row.previewable" flat dense round size="sm" icon="visibility"
                             :aria-label="(props.row.name.toLowerCase().endsWith('.safetensors') ? 'Look inside ' : 'Preview ') + props.row.name"
                             @click.stop="$parent.$emit('row_action', {action: 'preview', row: props.row})">
                        <q-tooltip>{{ props.row.name.toLowerCase().endsWith('.safetensors') ? 'Look inside'
                                     : 'Preview / edit' }}</q-tooltip></q-btn>
                      <q-btn flat dense round size="sm" icon="drive_file_rename_outline"
                             :aria-label="'Rename ' + props.row.name"
                             @click.stop="$parent.$emit('row_action', {action: 'rename', row: props.row})">
                        <q-tooltip>Rename</q-tooltip></q-btn>
                      <q-btn flat dense round size="sm" icon="download"
                             :aria-label="'Download ' + props.row.name"
                             @click.stop="$parent.$emit('row_action', {action: 'download', row: props.row})">
                        <q-tooltip>Download to my download folder</q-tooltip></q-btn>
                      <q-btn flat dense round size="sm" icon="delete_outline" color="negative"
                             :aria-label="'Delete ' + props.row.name"
                             @click.stop="$parent.$emit('row_action', {action: 'delete', row: props.row})">
                        <q-tooltip>Delete</q-tooltip></q-btn>
                    </q-td>''')
                footer = ui.label().classes('text-xs rulz-muted px-2')

            if not is_bucket:
                with ui.tab_panel('history').classes('p-0'):
                    history_box = ui.column().classes('w-full')

    # ======================================================================== helpers
    def ticked_rows() -> list[dict]:
        return results.ticked() if results.found else table.selected

    def selected_entries() -> list[hub.Entry]:
        return [state['entries'][r['path']] for r in ticked_rows() if r['path'] in state['entries']]

    def vast_sources() -> list[vast.Source]:
        if results.found and not ticked_rows():  # nothing: no ticks mean the open folder only when that is shown
            return []
        return [vast_source()]

    def vast_source() -> vast.Source:
        picked = selected_entries()
        if picked:
            return vast.Source.from_entries(kind, repo_id, fs.revision, picked, base='' if results.found else None)
        folder = state['folder']
        if folder:
            return vast.Source(kind, repo_id, fs.revision, [folder], [folder])
        return vast.Source(kind, repo_id, fs.revision)

    def update_buttons() -> None:
        n = len(ticked_rows())
        # Of the results only ticked files can be acted on. What is for the open folder is not there: neither is Move or
        # Copy, which would put files of different folders into one.
        for el in (upload_btn, folder_btn, toolbar_line, sync_item, rename_btn, move_btn, copy_btn, copy_to_btn):
            if el is not None:
                el.set_visibility(not results.found)
        for b in (dl_btn, vast_btn):
            b.set_enabled(n > 0 or not results.found)
        delete_btn.set_text('Delete')
        if results.found:
            delete_btn.set_enabled(n > 0)
            what = f' {amount([r["size"] for r in ticked_rows()])}' if n else ''
            dl_btn.set_text(f'Download{what}')
            # The size only once: with three of them the new look's toolbar breaks into two rows, and the table jumps.
            delete_btn.set_text(f'Delete {n:,}' if n else 'Delete')
            vast_btn.set_text(f'Send {n:,} to vast.ai' if n else 'To vast.ai')
            if sel_count is not None:
                sel_group.set_visibility(n > 0)
                sel_count.set_text('')
            footer.text = results.toolbar()
            for b, tip in why_off:
                tip.set_visibility(not b.enabled)
            return
        vast_btn.set_text(f'To vast.ai ({n})' if n else ('To vast.ai (this folder)' if state['folder']
                                                          else 'To vast.ai (whole repo)'))
        for b in (move_btn, copy_btn, copy_to_btn, delete_btn):
            b.set_enabled(n > 0)
        rename_btn.set_enabled(n == 1)
        for b, tip in why_off:
            tip.set_visibility(not b.enabled)
        if sel_count is not None:
            sel_group.set_visibility(n > 0)
            sel_count.set_text(f'{n} ticked')
        dl_btn.set_text(f'Download ({n})' if n else 'Download all here')
        total = sum(r.get('size') or 0 for r in table.rows if not r['is_dir'])
        sel_size = sum(r.get('size') or 0 for r in table.selected if not r['is_dir'])
        nd = sum(1 for r in table.rows if r['is_dir'])
        nf = len(table.rows) - nd
        text = f'{hub.plural(nd, "folder")}, {hub.plural(nf, "file")}, {hub.human_size(total)} in this folder'
        if n:
            text += f'  |  {n} selected' + (f' ({hub.human_size(sel_size)})' if sel_size else '')
        footer.text = text

    table.on_select(lambda _: update_buttons())

    def render_crumbs() -> None:
        crumbs.clear()
        with crumbs:
            here = ui.button(repo_id.split('/')[-1], icon='home', on_click=lambda: navigate('')) \
                .props('flat dense no-caps size=sm')
            acc = ''
            for part in [p for p in state['folder'].split('/') if p]:
                acc = hub.join(acc, part)
                ui.icon('chevron_right', size='xs').classes('rulz-muted')
                here = ui.button(part, on_click=lambda a=acc: navigate(a)).props('flat dense no-caps size=sm')
            here.classes('rz-here')  # the folder that is open (FOCUS_AFTER_NAVIGATE)
            ui.space()
            ui.label(fs.uri(state['folder'])).classes('text-xs rulz-mono rulz-muted ellipsis')
            ui.button(icon='content_copy', on_click=lambda: (ui.clipboard.write(fs.uri(state['folder'])),
                                                               ui.notify('Copied hf:// path'))) \
                .props('flat round dense size=xs aria-label="Copy hf:// path"').tooltip('Copy hf:// path (works with the hf CLI and Python)')

    def to_row(e: hub.Entry, virtual: bool = False, modified: datetime | None = None) -> dict:
        modified = e.modified or modified
        storage = ''
        if not e.is_dir and not is_bucket:
            storage = 'Xet' if e.xet_hash else ('LFS' if e.lfs else '')
        return {
            'path': e.path, 'name': e.name, 'is_dir': e.is_dir, 'size': e.size, 'icon': file_icon(e.name, e.is_dir),
            'modified': fmt_date(modified), 'modified_ago': fmt_ago(modified),
            'uploaded': fmt_date(e.uploaded), 'uploaded_ago': fmt_ago(e.uploaded), 'storage': storage,
            'virtual': virtual,
            'previewable': is_text_file(e.name) or _suffix(e.name) in IMAGE_EXT | {'.safetensors'},
        }

    early: dict = {}  # what was asked as soon as the page was made: name -> (what, when, task)

    def ask_early(name: str, fn, *args) -> None:
        early[name] = (args, time.monotonic(), start_early(fn, *args))

    def asked(name: str, fn, *args):
        """The answer asked for with the page, once, when it is for the same thing and fresh; else ask now."""
        what, at, task = early.pop(name, (None, 0.0, None))
        return task if task and what == args and time.monotonic() - at < 10 else run.io_bound(fn, *args)

    async def refresh() -> None:
        if await results.takes_refresh():
            return
        folder = state['folder']
        state['listing'] = ticket = state.get('listing', 0) + 1
        table.set_loading(True)
        try:
            entries = await asked('entries', fs.list_dir, folder)
        except Exception as e:  # noqa: BLE001
            if state['listing'] != ticket:
                return
            if state.pop('keep_ticks', False) and state.get('entries_folder') == folder:
                table.set_loading(False)  # nobody asked for this look: the list stays as it is
                notify_error(e, prefix='Could not update the list: ')
                return
            entries = []
            missing = isinstance(e, (hub.hf_errors.EntryNotFoundError, hub.hf_errors.RemoteEntryNotFoundError))
            if not (missing and folder in state['virtual']):
                notify_error(e)
                if missing and folder:
                    table.set_loading(False)
                    await navigate(folder.rsplit('/', 1)[0] if '/' in folder else '')
                    return
        if state['listing'] != ticket:
            # A newer listing was asked for meanwhile (a quick click into another folder): showing this older,
            # slower one would put folder A's files under folder B's breadcrumbs, and act on the wrong folder.
            return
        many = None
        if len(entries) >= 1000:  # 50,000 rows take over half a second to make: not on the loop, every tab waits there
            known = {} if is_bucket else state.setdefault('dates', {}).get((fs.revision, folder), {})
            many = await run.io_bound(lambda: {e.path: to_row(e, modified=known.get(e.path)) for e in entries})
            if state['listing'] != ticket:
                return
        table.set_loading(False)
        # A "new" folder the Hub has by now is a normal one: kept as new, it came back as a ghost once it was deleted.
        state['virtual'] -= {e.path for e in entries if e.is_dir}
        if entries:
            parts = folder.split('/')
            state['virtual'] -= {'/'.join(parts[:i + 1]) for i in range(len(parts))}
        if not settings.show_hidden:
            entries = [e for e in entries if not e.name.startswith('.')]
        known = state.setdefault('dates', {}).get((fs.revision, folder), {}) if not is_bucket else {}
        for e in entries:  # dates already fetched for this folder stay while a refresh fetches them again
            if e.modified is None and e.path in known:
                e.modified = known[e.path]
        before = state['entries'] if state.pop('keep_ticks', False) else {}
        state['entries'], state['entries_folder'] = {e.path: e for e in entries}, folder
        rows = [many[e.path] for e in entries] if many is not None else [to_row(e) for e in entries]
        for v in sorted(state['virtual']):
            if posixpath.dirname(v) == folder:
                if v not in state['entries']:
                    ve = hub.Entry(v, True)
                    state['entries'][v] = ve
                    rows.append(to_row(ve, virtual=True))
        rows.sort(key=lambda r: (not r['is_dir'], r['name'].lower()))
        show_date_columns(rows)
        kept = {p for r in table.selected if (p := r['path']) in before and p in state['entries']
                and content(before[p]) == content(state['entries'][p])}
        table.update_rows(rows)  # (clears the ticks)
        table.selected[:] = [r for r in rows if r['path'] in kept]
        table.update()
        virtual_note.set_visibility(folder in state['virtual'] and not entries)
        update_buttons()
        if not is_bucket and settings.repo_dates and entries:
            await fill_dates(folder, ticket)

    def show_date_columns(rows: list[dict]) -> None:
        # A date column only when some row has that date: repos have no "Uploaded", and dates may still be loading.
        for col in table.columns:
            if col['name'] in ('modified', 'uploaded'):
                cls = '' if any(r.get(col['name']) for r in rows) else 'hidden'
                col['classes'] = col['headerClasses'] = cls

    async def fill_dates(folder: str, ticket: int) -> None:
        """Fill in each repo file's last-commit date after the list shows. The dates come 500 paths at a time, four
        calls at once (10x to 30x faster than listing the folder with dates); each batch shows as it arrives. When a
        batch fails, the slower folder listing fills in what is still missing."""
        paths = [r['path'] for r in table.rows if not r.get('virtual')][:hub.DATES_LIMIT]
        if not paths:
            return
        batches = [paths[i:i + hub.RepoFS.DATES_BATCH] for i in range(0, len(paths), hub.RepoFS.DATES_BATCH)]
        got: dict = {}
        gate = state.setdefault('dates_gate', asyncio.Semaphore(4))  # one for the page: every listing shares it
        # Each update sends the whole table (~3 MB for 10,000 rows): at most one every half second while batches
        # arrive, and a last one when they are all in (``push.flush()`` below). Changing a row or a column already
        # queues an update by itself, so the changes are made with that switched off.
        push = UpdateThrottle(table.update)
        quiet = getattr(table._props, 'suspend_updates', None) or contextlib.nullcontext

        def apply(dates: dict) -> None:
            got.update(dates)
            changed = False
            with quiet():
                for row in table.rows:
                    d = dates.get(row['path'])
                    if d:
                        shown = (fmt_date(d), fmt_ago(d))
                        if (row['modified'], row['modified_ago']) != shown:
                            row['modified'], row['modified_ago'] = shown
                            changed = True
                        entry = state['entries'].get(row['path'])
                        if entry:
                            entry.modified = d
                if changed:
                    show_date_columns(table.rows)
            if changed:  # a refresh mostly gets the dates it already shows
                push.mark()

        async def fetch(batch: list[str]) -> dict:
            return await run.io_bound(fs.paths_dates, batch)

        outcome = await run_date_batches(batches, gate, lambda: state['listing'] == ticket, fetch, apply)
        if state['listing'] == ticket:
            push.flush()  # the batches that arrived inside the last half second
        if state['listing'] != ticket or outcome['skipped']:
            return
        if outcome['failed']:
            try:
                rest = await run.io_bound(fs.last_commit_dates, folder, hub.DATES_LIMIT,
                                          lambda: state['listing'] != ticket)
            except Exception as e:  # noqa: BLE001
                log.info('No dates for %s: %s', folder, e)
                return
            if state['listing'] != ticket:
                return
            rest = {p: d for p, d in rest.items() if p not in got}
            got.update(rest)
            apply(rest)
            push.flush()
        if not got:
            return
        cache = state.setdefault('dates', {})
        cache[(fs.revision, folder)] = got
        while len(cache) > 50:
            cache.pop(next(iter(cache)))

    async def navigate(folder: str) -> None:
        results.leave()
        state['keep_ticks'] = False
        state['folder'] = folder.strip('/')
        table.selected.clear()
        filter_box.value = ''
        render_crumbs()
        ui.navigate.history.replace(current_url())
        await refresh()
        if not table.is_deleted:
            with table:
                ui.run_javascript(FOCUS_AFTER_NAVIGATE)

    def after_change(job: Job | None = None) -> None:
        results.repo_changed()
        # Called inside this tab's context: timers give each reload its own UI context. They are made in the table's
        # slot, not in the caller's: that can be a preview dialog, which is deleted (with its timers) when it closes.
        with table:
            ui.timer(0.05, refresh, once=True)
            ui.timer(0.3, load_summary, once=True)
            if not is_bucket:  # the change is a new commit
                loaded_history['ticket'] += 1
                loaded_history.update(done=False, loading=False)
                if panels.value == 'history':
                    ui.timer(0.05, show_history, once=True)

    def after_other_change(job: Job | None = None) -> None:
        """After a change that is no success of this tab: ticks stay, on files that are still the same."""
        state['keep_ticks'] = True
        after_change(job)

    def forget_new_marks(paths: list[str]) -> None:
        """These folders are gone from their place: a "new" mark on them or inside them is over."""
        state['virtual'] = {v for v in state['virtual']
                            if not any(v == p or v.startswith(p + '/') for p in paths)}

    results = SearchView(fs, state, table, filter_box, search_banner, to_row=to_row, dates=show_date_columns,
                         hidden=lambda: settings.show_hidden, changed=update_buttons, open_folder=navigate,
                         on_top=lambda: panels.value == 'files' and not esc_was_used(page_client))

    once = OnceGuard()  # a double click must open one preview / start one download
    page_client = ui.context.client  # for what runs on after the button's own dialog is gone

    async def open_entry(row: dict) -> None:
        if row['is_dir']:
            await navigate(row['path'])
        else:
            await preview(state['entries'][row['path']])

    table.on('open_entry', lambda e: open_entry(e.args))

    async def row_action(e: events.GenericEventArguments) -> None:
        action, row = e.args['action'], e.args['row']
        entry = state['entries'].get(row['path'])
        if not entry:
            return
        if action == 'preview':
            await preview(entry)
        elif action == 'folder':
            await navigate(entry.parent)
        elif action == 'rename':
            await once.run('rename', lambda: rename_entry(entry))
        elif action == 'download':
            if once.acquire(('download', entry.path), hold=1.5):
                await start_download([entry], via_browser=False)
        elif action == 'delete':
            await once.run('delete', lambda: delete_entries([entry]))
    table.on('row_action', row_action)

    # ======================================================================== summary / branches / history
    async def offer_storage() -> None:
        try:
            ident = await run.io_bound(hub.whoami)  # (the frame asks for it too: one request)
        except Exception:  # noqa: BLE001
            return
        if ident and not storage_item.is_deleted:
            storage_item.set_visibility(not storage.why_not(unquote(namespace), ident.namespaces))

    async def load_summary() -> None:
        # Several calls can overlap (the first load, then one after each change): only the newest one is shown.
        state['summary_ticket'] = ticket = state.get('summary_ticket', 0) + 1
        try:
            s = await asked('summary', hub.repo_summary, kind, repo_id)
        except Exception as e:  # noqa: BLE001
            if state['summary_ticket'] == ticket:
                notify_error(e)
            return
        if state['summary_ticket'] != ticket:
            return
        state['summary'] = s
        badges.clear()
        with badges:
            private = s.get('private')
            with ui.element('span').classes('rz-vis ' + ('private' if private else 'public')):
                ui.icon('lock' if private else 'public')
                ui.label('private' if private else 'public')
            if s.get('size') is not None:
                ui.chip(hub.human_size(s['size']), icon='sd_storage').props('dense square outline')
            if s.get('files') is not None:
                ui.chip(hub.plural(s['files'], 'file'), icon='description').props('dense square outline')
            if s.get('downloads') is not None:
                ui.chip(f'{s["downloads"]:,}', icon='download').props('dense square outline').tooltip('Downloads (30 days)')
            if s.get('likes'):
                ui.chip(f'{s["likes"]}', icon='favorite_border').props('dense square outline')
            if s.get('gated'):
                ui.chip({'auto': 'Gated: automatic approval', 'manual': 'Gated: manual approval'}.get(s['gated'], 'Gated'),
                        icon='how_to_reg').props('dense square outline')
            if s.get('created'):
                ui.chip(f'created {fmt_date(s["created"])[:10]}', icon='event').props('dense square outline') \
                    .tooltip(fmt_date(s['created']))
            if s.get('updated'):
                ui.chip(f'updated {fmt_ago(s["updated"])}', icon='update').props('dense square outline') \
                    .tooltip(fmt_date(s['updated']))

    async def load_branches() -> None:
        try:
            names = await asked('branches', fs.branches)
        except Exception:  # noqa: BLE001
            return
        current = fs.revision or 'main'
        if current not in names:
            names.append(current)
        branch_select.set_options(names, value=current)
        branch_select.on_value_change(lambda e: results.stop() or ui.navigate.to(browse_url(kind, repo_id, '', e.value
                                                                          if e.value != 'main' else None)))

    async def new_branch() -> None:
        name_ = await prompt('Create branch', 'Branch name', ok_label='Create',
                             hint=f'Starts from "{fs.revision or "main"}".')
        if not name_:
            return
        try:
            await run.io_bound(fs.create_branch, name_, fs.revision)
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return
        notify_ok(f'Branch "{name_}" created')
        ui.navigate.to(browse_url(kind, repo_id, '', name_))

    async def load_history() -> bool:
        """True when the commits are shown, False when loading failed (the error was notified) or a change made
        meanwhile asked for a newer list."""
        ticket = loaded_history['ticket']
        history_box.clear()
        with history_box:
            ui.spinner().classes('self-center my-6')
        try:
            commits = await run.io_bound(fs.history)
        except Exception as e:  # noqa: BLE001
            if ticket == loaded_history['ticket']:
                history_box.clear()
                notify_error(e)
            return False
        if ticket != loaded_history['ticket']:
            return False
        history_box.clear()
        base = hub.web_url(kind, repo_id)
        rows = [{**c, 'date_str': fmt_date(c['date']), 'ago': fmt_ago(c['date']), 'url': f'{base}/commit/{c["id"]}'}
                for c in commits]
        with history_box:
            t = ui.table(columns=[
                {'name': 'title', 'label': 'Commit', 'field': 'title', 'align': 'left'},
                {'name': 'authors', 'label': 'Author', 'field': 'authors', 'align': 'left'},
                {'name': 'ago', 'label': 'When', 'field': 'ago', 'align': 'left'},
                {'name': 'short', 'label': 'Id', 'field': 'short', 'align': 'left'},
            ], rows=rows, row_key='id', pagination={'rowsPerPage': 50}).props('flat bordered').classes('w-full rulz-table')
            t.add_slot('body-cell-short', r'''
                <q-td :props="props"><a :href="props.row.url" target="_blank" class="rulz-mono text-primary">
                  {{ props.row.short }}</a></q-td>''')
            t.add_slot('body-cell-ago', r'''<q-td :props="props"><span :title="props.row.date_str">
                {{ props.row.ago }}</span></q-td>''')
        return True

    if not is_bucket:
        loaded_history = {'done': False, 'loading': False, 'ticket': 0}

        async def show_history() -> None:
            if loaded_history['done'] or loaded_history['loading']:
                return
            ticket = loaded_history['ticket']
            loaded_history['loading'] = True
            done = False
            try:
                # Done only once it worked: after a failure the next visit to the tab tries again.
                done = await load_history()
            finally:
                if ticket == loaded_history['ticket']:  # else a change reset both for a newer load
                    loaded_history.update(done=done, loading=False)

        async def on_tab(e: events.ValueChangeEventArguments) -> None:
            if e.value == 'history':
                await show_history()
        panels.on_value_change(on_tab)

    # ======================================================================== folder ops
    async def new_folder() -> None:
        name_ = await prompt('New folder', 'Folder name', ok_label='Create',
                             hint='Tip: use "a/b/c" to create nested folders. Hub folders exist once they contain '
                                  'a file, so upload something into it next.',
                             validation=name_error)
        if not name_:
            return
        target = hub.join(state['folder'], name_)
        parts = target.split('/')
        for i in range(len(parts)):
            state['virtual'].add('/'.join(parts[:i + 1]))
        await navigate(target)

    # ======================================================================== upload
    async def ask_card_upload(card_pairs: list[tuple[Path, str]]) -> bool | None:
        """The picked files are a RulZ AI Trainer model card: offer to upload it as one. True = as a model card,
        False = upload the picked files normally, None = cancelled."""
        names = [d for _, d in card_pairs]
        images = [d for d in names if d.startswith('images/')]
        others = [d for d in names if d not in images and d != 'README.md']
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[560px] max-w-[95vw] gap-3'):
            ui.label('This is a RulZ AI Trainer model card').classes('text-lg font-semibold')
            ui.label('It can be uploaded as a model card, with exactly the files the card lists:')
            with ui.column().classes('gap-0 rz-box w-full'):
                if 'README.md' in names:
                    ui.label('README.md').classes('rulz-mono text-sm')
                for d in others:
                    ui.label(d).classes('rulz-mono text-sm')
                ui.label(hub.plural(len(images), 'image')).classes('rulz-mono text-sm')
            as_card = ui.checkbox('Upload as model card', value=True)
            ui.label('A model card goes to the repo root, not the folder you have open. Its README.md replaces '
                     'the README the repo has now.').classes('text-xs rulz-muted')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
                ui.button('Continue', icon='arrow_forward', on_click=lambda: dialog.submit(bool(as_card.value)))
        return await await_dialog(dialog)  # True / False = as card / normal upload; None = cancelled

    async def upload_from_computer() -> None:
        paths = await pick_local('any', 'Upload: choose files and folders')
        if not paths:
            return
        dest_folder = state['folder']
        card_dir = await run.io_bound(model_card_pick, kind, paths)  # model repos only
        pairs = None
        warnings: list[str] = []
        notes: list[str] = []
        if card_dir is not None:
            try:
                manifest = await run.io_bound(hub.read_card_manifest, card_dir)
            except ValueError as e:
                notify_error(f'This looks like a RulZ AI Trainer model card, but it cannot be uploaded: {e}')
                return
            card_pairs = hub.card_upload_pairs(card_dir, manifest)
            as_card = await ask_card_upload(card_pairs)
            if as_card is None:
                return
            if as_card:
                pairs = card_pairs
                warnings = await run.io_bound(hub.card_warnings, card_dir, manifest)
        dropped: list[str] = []
        if pairs is None:
            try:
                pairs = await run.io_bound(hub.local_items_to_uploads, paths, dest_folder)
            except Exception as e:  # noqa: BLE001  (a folder that cannot be read)
                notify_error(e)
                return
            # Whatever was picked: a model card's card.json and civitai.txt never leave this computer.
            pairs, dropped = await run.io_bound(hub.drop_card_helpers, pairs)
            if dropped:
                notes.append(card_helpers_note(len(dropped)))
            card_dir = None
        if not pairs:
            if dropped:
                ui.notify('Nothing to upload: only model-card helper files were picked, and those are never '
                          'uploaded.', type='warning')
            else:
                ui.notify('Nothing to upload (empty folders?)', type='warning')
            return
        if card_dir is not None:
            private = repo_privacy(state['summary'])
            if private is None:  # the summary did not load: ask once more rather than skip the warning
                try:
                    private = repo_privacy(await run.io_bound(hub.repo_summary, kind, repo_id))
                except Exception:  # noqa: BLE001  (still unknown: the dialog says so)
                    private = None
            ok, message, create_pr = await confirm_upload(
                fs, pairs, 'a model card', destination='(root) - the repo root, not the open folder',
                public_note=public_warning(private), warnings=warnings)
        else:
            ok, message, create_pr = await confirm_upload(fs, pairs, 'this computer',
                                                          destination=dest_folder or '(root)', notes=notes)
        if not ok:
            return
        what = spec('upload', pairs=pairs, message=message, create_pr=create_pr)
        files = await run.io_bound(unfinished.files_of, pairs)  # as they are now: a Retry says which ones changed
        run_download(page_client, (0, ''), f'Upload {hub.plural(len(pairs), "file")} to {repo_id}',  # (also when the page was left)
                     lambda job: transfers.run(what, job), stoppable=True, icon='upload',
                     success=f'Uploaded {hub.plural(len(pairs), "file")} to {repo_id}', after=after_change,
                     after_cancel=after_change,
                     redo=redo('upload', files=files, message=message, create_pr=create_pr,
                               card=str(card_dir.absolute()) if card_dir else None, left_out=[]))

    async def upload_from_browser() -> None:
        tmp = Path(tempfile.mkdtemp(prefix='rulz-hf-up-'))
        staged: dict[str, Path] = {}
        tally = UploadTally()
        dropped = itertools.count(1)
        dest_folder = state['folder']

        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[640px] max-w-[95vw] gap-3'):
            ui.label('Upload through the browser').classes('text-lg font-semibold')
            ui.label(f'Destination: {repo_id} / {dest_folder or "(root)"}').classes('rulz-mono text-sm')

            async def on_upload(e: events.UploadEventArguments) -> None:
                filename = Path(e.file.name).name or 'file'
                # A folder of its own for each: two files with the same name arrive side by side.
                target = tmp / str(next(dropped)) / filename
                tally.saving += 1
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    await e.file.save(target)
                finally:
                    tally.saving -= 1
                if dialog.is_deleted:  # Continue was pressed without this file: nothing left to update
                    return
                before = staged.get(filename)
                staged[filename] = target
                if before is not None:
                    ui.notify(f'Two files named "{filename}" were dropped: only the one that arrived last is '
                              'uploaded. Rename one of them, or upload them one at a time.', type='warning')
                    await run.io_bound(before.unlink, True)
                    if dialog.is_deleted:
                        return
                count.set_text(f'{hub.plural(len(staged), "file")} ready')
                go.set_enabled(True)

            async def continue_upload() -> None:
                n = tally.pending
                if n and not await confirm('Uploads in progress',
                                           f'{hub.plural(n, "file")} {"is" if n == 1 else "are"} still uploading. Continue without '
                                           f'{"it" if n == 1 else "them"}?'):
                    return
                dialog.submit(True)

            uploader = ui.upload(multiple=True, auto_upload=True, on_upload=on_upload,
                                 label='Drop files here or click +').props('flat bordered color=primary') \
                .classes('w-full rulz-drop')
            # NiceGUI's on_begin_upload fires when a request arrives and nothing tells it when one fails or is
            # aborted: count from the uploader's own client events instead.
            uploader.on('uploading', tally.uploading, args=[])
            uploader.on('uploaded', tally.settled, args=[])
            uploader.on('failed', tally.settled, args=[])
            uploader.on('finish', tally.finished, args=[])
            # Removing a file that is still uploading aborts its request, but QUploader then sends neither
            # 'uploaded' nor 'failed' (the file has left its list): count those from 'removed'.
            uploader.on('removed', lambda e: tally.removed(e.args),
                        js_handler='(files) => emit(files.filter(f => f.__status === "uploading").length)')
            ui.label('For very large files (several GB) or whole folders use "Files or folders from this computer" '
                     'instead: it reads directly from disk without copying through the browser.') \
                .classes('text-xs rulz-muted')
            with ui.row().classes('w-full items-center gap-2'):
                count = ui.label('No files yet').classes('text-sm rulz-muted')
                ui.space()
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                go = ui.button('Continue', icon='arrow_forward', on_click=continue_upload)
                go.disable()
        ok = await await_dialog(dialog)
        if not ok or not staged:
            await run.io_bound(shutil.rmtree, tmp, True)  # off the loop: the staged files can be gigabytes
            return
        # The browser gives no folder, so only the content says whether a card.json is a model card's helper file.
        helpers = await run.io_bound(hub.staged_card_helpers, list(staged.values()))
        pairs = [(p, hub.join(dest_folder, n)) for n, p in staged.items() if p not in helpers]
        if not pairs:
            await run.io_bound(shutil.rmtree, tmp, True)
            ui.notify('Nothing to upload: only model-card helper files were dropped, and those are never uploaded.',
                      type='warning')
            return
        ok, message, create_pr = await confirm_upload(fs, pairs, 'the browser', destination=dest_folder or '(root)',
                                                      notes=[card_helpers_note(len(helpers))] if helpers else None)
        if not ok:
            await run.io_bound(shutil.rmtree, tmp, True)
            return

        what = spec('upload', pairs=pairs, message=message, create_pr=create_pr)

        def clear() -> None:
            shutil.rmtree(tmp, ignore_errors=True)

        def work(job: Job) -> None:
            try:
                transfers.run(what, job)
            finally:
                clear()
        run_job(f'Upload {hub.plural(len(pairs), "file")} to {repo_id}', work, icon='upload', stoppable=True, dropped=clear,
                success=f'Uploaded {hub.plural(len(pairs), "file")}', after=after_change, after_cancel=after_change,
                no_retry='browser')

    # ======================================================================== sync
    async def sync_dialog(direction: str = 'up') -> None:
        if not is_bucket:
            await push_folder_dialog()
            return
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[760px] max-w-[96vw] gap-3'):
            ui.label('Sync folder with bucket').classes('text-lg font-semibold')
            ui.label('Like rsync: only new or changed files are transferred.').classes('text-sm rulz-muted')
            dir_toggle = ui.toggle({'up': 'This computer  >  bucket', 'down': 'Bucket  >  this computer'},
                                   value=direction).props('no-caps spread unelevated toggle-color=primary')
            with ui.row().classes('w-full items-center no-wrap gap-2'):
                local = ui.input('Local folder').props('outlined dense').classes('flex-1 rulz-mono')

                async def browse_local() -> None:
                    r = await pick_local('folder', 'Choose the local folder', local.value or None)
                    if r and not dialog.is_deleted:  # the sync dialog may have been closed while the picker was open
                        local.value = r[0]
                ui.button(icon='folder_open', on_click=browse_local) \
                    .props('flat round aria-label="Browse"').tooltip('Browse')
            remote = ui.input('Bucket folder', value=state['folder']).props('outlined dense prefix="/"') \
                .classes('w-full rulz-mono')
            with ui.row().classes('w-full gap-3'):
                include = ui.input('Include patterns', placeholder='*.safetensors, *.json') \
                    .props('outlined dense').classes('flex-1')
                exclude = ui.input('Exclude patterns', placeholder='*.tmp, logs/*').props('outlined dense').classes(
                    'flex-1')
            delete = ui.checkbox('Delete files at the destination that are not in the source (mirror)')
            result_box = ui.column().classes('w-full gap-1')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Close', on_click=lambda: dialog.submit(None)).props('flat')
                preview_btn = ui.button('Preview changes', icon='preview').props('outline')
                run_btn = ui.button('Run sync', icon='sync')
                run_btn.disable()

        plan_state: dict = {'file': None, 'ticket': 0, 'local': '', 'checking': False, 'need': space.Need()}

        def patterns(v: str | None) -> list[str]:
            return [p.strip() for p in (v or '').split(',') if p.strip()]

        def invalidate() -> None:
            plan_state['ticket'] += 1
            preview_btn.props(remove='loading')
            if plan_state['file']:
                shutil.rmtree(Path(plan_state['file']).parent, ignore_errors=True)
            plan_state['file'] = None
            run_btn.disable()
            result_box.clear()
        for el in (dir_toggle, local, remote, include, exclude, delete):
            el.on_value_change(invalidate)

        async def do_preview() -> None:
            if plan_state['checking']:  # a second click while the folder is checked
                return
            plan_state['checking'] = True
            # Taken before the check: any change to the dialog meanwhile (or closing it, which ends in invalidate())
            # moves the ticket, and then this result is for settings the dialog no longer shows.
            invalidate()
            ticket, direction = plan_state['ticket'], dir_toggle.value
            try:  # off the loop: an unreachable network path can hang for seconds
                local_dir = await run.io_bound(resolve_sync_folder, local.value or '', direction)
            except ValueError as e:
                if check_still_current(ticket, plan_state['ticket'], dialog.value):
                    notify_error(str(e))
                return
            finally:
                plan_state['checking'] = False
            if not check_still_current(ticket, plan_state['ticket'], dialog.value):
                return
            plan_state['local'] = local_dir  # Run uses this checked folder, not the box read again
            plan_file = str(Path(tempfile.mkdtemp(prefix='rulz-hf-plan-')) / 'plan.jsonl')
            preview_btn.props('loading')
            try:
                plan = await run.io_bound(fs.sync, local_dir, remote.value or '', direction, delete.value,
                                          patterns(include.value), patterns(exclude.value), plan_file)
            except Exception as e:  # noqa: BLE001
                shutil.rmtree(Path(plan_file).parent, ignore_errors=True)
                if ticket == plan_state['ticket']:
                    notify_error(e)
                return
            finally:
                if ticket == plan_state['ticket']:
                    preview_btn.props(remove='loading')
            if ticket != plan_state['ticket']:
                shutil.rmtree(Path(plan_file).parent, ignore_errors=True)
                return
            result_box.clear()
            with result_box:
                ops = show_plan(plan)
            plan_state['need'] = space.planned_need(ops)
            plan_state['there'] = hub.sync_state(plan) if direction == 'up' else None
            plan_state['file'] = plan_file if ops else None
            if not ops:
                shutil.rmtree(Path(plan_file).parent, ignore_errors=True)
            run_btn.set_enabled(bool(ops))

        async def do_run() -> None:
            plan_file = plan_state['file']
            if not plan_file or plan_state['checking']:
                return
            down = dir_toggle.value == 'down'
            local_dir = Path(plan_state['local'])  # the folder checked and planned in do_preview
            need_bytes, volume = 0, ''
            if down:
                ticket, need = plan_state['ticket'], plan_state['need']
                plan_state['checking'] = True
                try:
                    go_on, need_bytes, volume = await check_room(page_client, f'Sync {repo_id}', local_dir,
                                                                 lambda: need)
                finally:
                    plan_state['checking'] = False
                # The dialog stays open over the question: it may have been closed or changed meanwhile.
                if not go_on or not check_still_current(ticket, plan_state['ticket'], dialog.value):
                    return
            plan_state['file'] = None  # the job owns the plan from here
            if down or delete.value:
                again = {'no_retry': 'sync_down' if down else 'sync'}
            else:  # (the boxes still hold what the plan was made of: a change throws the plan away)
                count, size, digest = plan_state['there']
                again = {'redo': redo('sync_up', local_dir=plan_state['local'], remote=(remote.value or '').strip('/'),
                                      include=patterns(include.value), exclude=patterns(exclude.value), count=count,
                                      size=size, digest=digest)}
            dialog.submit(None)

            def clear() -> None:
                shutil.rmtree(Path(plan_file).parent, ignore_errors=True)

            def work(job: Job) -> Path | None:
                try:
                    if down:  # in this process, so it cannot be cancelled: the library writes the files in place itself
                        fs.sync('', '', 'up', False, None, None, apply_file=plan_file)
                    else:
                        transfers.run(spec('sync_up', plan_file=plan_file), job)
                finally:
                    clear()
                return local_dir if down else None
            run_download(page_client, (need_bytes, volume), f'Sync {repo_id}', work, icon='sync', stoppable=not down,
                         dropped=clear, success='Sync finished', after=after_change, after_cancel=after_change,
                         **again)
        preview_btn.on_click(do_preview)
        run_btn.on_click(do_run)
        try:
            await dialog
        finally:  # also when the wait is cancelled (the tab went away): the plan's temp folder goes either way
            try:
                invalidate()  # also moves the ticket: a check or preview still running drops its result
            finally:
                discard_dialog(dialog)

    async def push_folder_dialog() -> None:
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[680px] max-w-[95vw] gap-3'):
            ui.label('Push a whole folder').classes('text-lg font-semibold')
            ui.label('Uploads the contents of a local folder into the current repo folder (a big folder goes in '
                     'several commits). Unchanged large files are de-duplicated by the Hub, so re-pushing is fast, '
                     'and a push that broke off continues where it stopped.') \
                .classes('text-sm rulz-muted')
            with ui.row().classes('w-full items-center no-wrap gap-2'):
                local = ui.input('Local folder').props('outlined dense').classes('flex-1 rulz-mono')

                async def browse_local() -> None:
                    r = await pick_local('folder', 'Choose the folder to push', local.value or None)
                    if r and not dialog.is_deleted:  # the push dialog may have been closed while the picker was open
                        local.value = r[0]
                ui.button(icon='folder_open', on_click=browse_local) \
                    .props('flat round aria-label="Browse"').tooltip('Browse')
            remote = ui.input('Into repo folder', value=state['folder']).props('outlined dense prefix="/"') \
                .classes('w-full rulz-mono')
            mirror = ui.checkbox('Mirror: delete files in that repo folder that are not in the local folder')
            msg, pr = commit_fields(fs, 'Upload folder')
            if pr is not None and fs.revision not in (None, 'main'):
                # huggingface_hub refuses a pull request for a folder upload on any branch but main
                pr.value = False
                pr.set_visibility(False)
            chosen: dict = {'checking': False}

            async def push() -> None:
                if chosen['checking']:  # a second click while the folder is checked
                    return
                chosen['checking'] = True
                typed = local.value or ''
                try:  # checked here, so a wrong path leaves the dialog open to fix it; off the loop (network paths)
                    checked = await run.io_bound(resolve_push_folder, typed)
                except ValueError as e:
                    if check_still_current(typed, local.value or '', dialog.value):
                        notify_error(str(e))
                    return
                finally:
                    chosen['checking'] = False
                # Cancelled, or the box edited while the check ran: drop the result (pressing Push again checks anew).
                if not check_still_current(typed, local.value or '', dialog.value):
                    return
                chosen['dir'] = checked
                dialog.submit(True)
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                ui.button('Push', icon='upload', on_click=push) \
                    .bind_enabled_from(local, 'value', backward=lambda v: bool(to_local_path(v or '').strip()))
        try:
            go_on = bool(await dialog) and 'dir' in chosen
            if go_on:  # read before the dialog is deleted
                dest, message, create_pr, mirror_v = (remote.value or '').strip('/'), msg.value or 'Upload folder', \
                    bool(pr.value), bool(mirror.value)
        finally:
            discard_dialog(dialog)
        if not go_on:
            return
        local_dir = chosen['dir']
        n = ui.notification(f'Counting the files in {local_dir.name or local_dir}...', spinner=True, timeout=None)
        # Counted with the same ignore rules the push uses. Files added or changed after the count are not in it
        # (the job looks for model-card helper files again right before it uploads).
        try:
            files, size, digest = await run.io_bound(hub.push_state, local_dir)
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return
        finally:
            n.dismiss()
        if not files:
            ui.notify(nothing_to_push_text(local_dir, mirror_v), type='warning', multi_line=True)
            return
        title, text, ok_label, ok_color, warning = push_confirm_text(local_dir, len(files), size, repo_id, dest,
                                                                       mirror_v)
        if not await confirm(title, text, ok_label=ok_label, ok_color=ok_color, warning=warning):
            return
        what = spec('push', local_dir=local_dir, dest=dest, message=message, mirror=mirror_v, create_pr=create_pr)
        run_job(f'Push {local_dir.name or local_dir} to {repo_id}', lambda job: transfers.run(what, job),
                stoppable=True, icon='upload', success='Folder pushed', after=after_change, after_cancel=after_change,
                no_retry='mirror' if mirror_v else '',
                redo=None if mirror_v else redo('push', local_dir=str(local_dir), dest=dest, message=message,
                                                create_pr=create_pr, count=len(files), size=size, digest=digest))

    # ======================================================================== download
    async def start_download(entries: list[hub.Entry], via_browser: bool) -> None:
        if not entries:
            return
        key = ('check space', via_browser, *(e.path for e in entries))  # the check takes a moment: one per download
        await once.run(key, lambda: download_checked(list(entries), via_browser))

    async def download_checked(entries: list[hub.Entry], via_browser: bool) -> None:
        label = entries[0].name if len(entries) == 1 else f'{len(entries)} items'
        if via_browser:
            title = f'Prepare {label} for the browser'
            single = len(entries) == 1 and not entries[0].is_dir
            await _sweep_downloads_off_loop(time.time())  # before the check: old zips are GBs on the same drive
            go_on, need_bytes, volume = await check_room(
                page_client, title, Path(tempfile.gettempdir()),
                lambda: space.browser_need(fs.files_for_download(entries), single))
            if not go_on or page_client.is_deleted:  # (no page left to hand the file to)
                return

            what = spec('browser_zip', entries=entries)

            def work(job: Job):
                result = transfers.run(what, job)
                _temp_downloads.append((result[0], time.time()))
                return result

            run_download(page_client, (need_bytes, volume), title, work, icon='download', stoppable=True,
                         for_browser=True, no_retry='zip')
            return
        target = download_folder(kind, repo_id)
        measure = space.bucket_need if is_bucket else space.repo_need
        go_on, need_bytes, volume = await check_room(page_client, f'Download {label}', target,
                                                     lambda: measure(fs.files_for_download(entries), target))
        if go_on:
            download_to_folder(page_client, (need_bytes, volume), fs, entries, target, f'Download {label}')

    async def download_selected(via_browser: bool) -> None:
        if results.found and not ticked_rows():
            ui.notify('Tick the files first')
            return
        if not table.selected and state.get('entries_folder') != state['folder']:
            ui.notify('This folder is still loading')  # the entries are the previous folder's
            return
        entries = selected_entries() or [e for e in state['entries'].values() if e.raw is not None]
        if not entries:
            ui.notify('Nothing to download here')
            return
        await start_download(entries, via_browser)

    # ======================================================================== rename / move / copy
    async def rename_entry(entry: hub.Entry) -> None:
        new_name = await prompt(f'Rename {"folder" if entry.is_dir else "file"}', 'New name', entry.name,
                                ok_label='Rename', select_stem=not entry.is_dir,
                                hint='You can also type a path like "subfolder/new-name" to move it.',
                                validation=name_error)
        if not new_name or new_name == entry.name:
            return
        new_path = hub.join(entry.parent, new_name)
        await execute_moves([(entry, new_path)], copy=False, title=f'Rename {entry.name} to {new_name}')

    async def rename_selected() -> None:
        sel = selected_entries()
        if len(sel) == 1:
            await rename_entry(sel[0])

    async def move_selected(copy: bool) -> None:
        sel = selected_entries()
        if not sel:
            return
        dest = await pick_remote_folder(fs, state['folder'], f'{"Copy" if copy else "Move"} {hub.plural(len(sel), "item")} to...',
                                        disabled={e.path for e in sel if e.is_dir} if not copy else set())
        if dest is None:
            return
        pairs = [(e, hub.join(dest, e.name)) for e in sel]
        await execute_moves(pairs, copy=copy,
                            title=f'{"Copy" if copy else "Move"} {hub.plural(len(sel), "item")} to /{dest}')

    async def execute_moves(pairs: list[tuple[hub.Entry, str]], copy: bool, title: str) -> None:
        if any(e.raw is None for e, _ in pairs):
            notify_error('That folder is new and empty on the Hub; there is nothing to move yet.')
            return
        n = ui.notification('Planning...', spinner=True, timeout=None)
        try:
            plan = await run.io_bound(fs.plan_moves, pairs)
            conflicts = await run.io_bound(fs.existing, [d for _, d in plan])
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return
        finally:
            n.dismiss()
        if not plan:
            ui.notify('Nothing to do')
            return
        verb = 'Copy' if copy else 'Move'
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[640px] max-w-[95vw] gap-3'):
            ui.label(title).classes('text-lg font-semibold')
            ui.label(f'{hub.plural(len(plan), "file")} will be {"copied" if copy else "moved"}'
                     + (' server-side (no download / re-upload).' if is_bucket else ' in one commit.'))
            with ui.scroll_area().classes('max-h-56 w-full rz-box'):
                for f, d in plan[:300]:
                    with ui.row().classes('items-center gap-1 no-wrap text-sm rulz-mono'):
                        ui.label(f.path).classes('rulz-muted')
                        ui.icon('arrow_forward', size='xs')
                        ui.label(d).classes('rz-warn' if d in conflicts else '')
                if len(plan) > 300:
                    ui.label(f'... and {len(plan) - 300} more').classes('text-sm rulz-muted')
            if conflicts:
                with ui.row().classes('items-center gap-2 rz-warn no-wrap'):
                    ui.icon('warning')
                    ui.label(f'{hub.plural(len(conflicts), "destination file")} already '
                             f'{"exists" if len(conflicts) == 1 else "exist"} and will be overwritten.')
            msg, pr = commit_fields(fs, title)
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                ui.button(verb, icon='file_copy' if copy else 'drive_file_move', on_click=lambda: dialog.submit(True))
        try:
            go_on = bool(await dialog)
            message, create_pr = (msg.value if msg else '') or title, bool(pr.value) if pr else False
        finally:
            discard_dialog(dialog)
        if not go_on:
            return
        op = fs.copy if copy else fs.move

        def changed(job: Job) -> None:
            if not copy and not create_pr:
                forget_new_marks([e.path for e, _ in pairs if e.is_dir])
            after_change(job)
        run_job(title, lambda job: op(plan, message, create_pr), icon='drive_file_move',
                success=f'{verb} complete ({hub.plural(len(plan), "file")})', after=changed)

    async def copy_to_dialog() -> None:
        sel = selected_entries()
        if not sel or not once.acquire('copy_to'):
            return  # nothing chosen, or the dialog is already being prepared / open
        try:
            await copy_to_dialog_now(sel)
        finally:
            once.release('copy_to', hold=0.0)

    async def copy_to_dialog_now(sel: list[hub.Entry]) -> None:
        ident = None
        options: list[str] = []
        n = ui.notification('Loading your repos and buckets...', spinner=True, timeout=None)
        try:
            try:
                ident = await run.io_bound(hub.whoami)
            except Exception:  # noqa: BLE001
                pass
            if ident:
                try:
                    rows = await run.io_bound(hub.list_namespace, ident.name)
                    options = sorted(f'{r.kind}:{r.id}' for r in rows)
                except Exception:  # noqa: BLE001
                    options = []
        finally:
            n.dismiss()
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[620px] max-w-[95vw] gap-3'):
            ui.label(f'Copy {hub.plural(len(sel), "item")} to another repo or bucket').classes('text-lg font-semibold')
            ui.label('Copies run on the Hub servers (no download/upload) whenever possible. '
                     'Bucket -> repo copies go through this computer.').classes('text-sm rulz-muted')
            dest_kind = ui.toggle({k: hub.KIND_LABEL[k] for k in hub.KINDS}, value='bucket') \
                .props('no-caps spread unelevated toggle-color=primary')
            if options:
                quick = ui.select({o: f'{hub.KIND_LABEL[o.split(":")[0]]}:  {o.split(":", 1)[1]}' for o in options},
                                  label='Pick one of yours (optional)', with_input=True, clearable=True) \
                    .props('outlined dense options-dense').classes('w-full')
            dest_id = ui.input('Destination id (namespace/name)').props('outlined dense').classes('w-full rulz-mono')

            if options:
                def on_pick(e) -> None:
                    if e.value and ':' in str(e.value):
                        k, i = str(e.value).split(':', 1)
                        dest_kind.value = k
                        dest_id.value = i
                quick.on_value_change(on_pick)
            dest_folder = ui.input('Destination folder', value='').props('outlined dense prefix="/"') \
                .classes('w-full rulz-mono')
            dest_rev = ui.input('Branch', value='main').props('outlined dense').classes('w-40')
            dest_rev.bind_visibility_from(dest_kind, 'value', backward=lambda v: v != 'bucket')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                ui.button('Copy', icon='move_up', on_click=lambda: dialog.submit(True))
        try:
            go_on = bool(await dialog)
            target = str(dest_id.value or '').strip().strip('/')
            dk, folder_, drev = dest_kind.value, dest_folder.value or '', (dest_rev.value or None)
        finally:
            discard_dialog(dialog)
        if not go_on:
            return
        if not hub._ID_RE.match(target):
            notify_error('Enter a destination like "namespace/name".')
            return
        if dk == kind and target == repo_id:
            notify_error('Use "Copy" (not "Copy to...") to copy inside the same repo.')
            return
        n = ui.notification('Checking the destination...', spinner=True, timeout=None)
        failed = False
        try:
            conflicts = await run.io_bound(hub.copy_to_conflicts, fs, sel, dk, target, folder_, drev)
        except Exception:  # noqa: BLE001
            conflicts, failed = [], True
        finally:
            n.dismiss()
        if conflicts or failed:
            to_bucket = dk == 'bucket'
            warning = overwrite_check_warning(failed, to_bucket) or (
                f'{hub.plural(len(conflicts), "file")} already {"exists" if len(conflicts) == 1 else "exist"} there '
                'and will be overwritten.'
                + (' A bucket keeps no earlier version.' if to_bucket else ''))
            if not await confirm('Overwrite files?' if conflicts else 'Copy without the check?',
                                 f'To: {target} / {folder_.strip("/") or "(root)"}', ok_label='Copy',
                                 ok_color='warning', items=conflicts or None, warning=warning):
                return
        title, need_bytes, volume = f'Copy {hub.plural(len(sel), "item")} to {target}', 0, ''
        if is_bucket and dk != 'bucket':  # through the temp folder on this computer
            go_on, need_bytes, volume = await check_room(page_client, title, Path(tempfile.gettempdir()),
                                                         lambda: space.temp_need(fs.files_for_download(sel)))
            if not go_on:
                return
        what = spec('copy_to', entries=sel, dest_kind=dk, dest_id=target, dest_folder=folder_,
                    dest_revision=drev if dk != 'bucket' else None)
        run_download(page_client, (need_bytes, volume), title, lambda job: transfers.run(what, job), stoppable=True,
                     icon='move_up', success=f'Copied to {hub.KIND_LABEL[dk].lower()} {target}',
                     redo=redo('copy_to', paths=unfinished.paths_of(sel), dest_kind=dk, dest_id=target,
                               dest_folder=folder_.strip('/'), dest_revision=what['args']['dest_revision']))

    # ======================================================================== delete
    async def delete_entries(entries: list[hub.Entry]) -> None:
        if not entries:
            return
        virtual = [e for e in entries if e.raw is None and e.is_dir]
        for v in virtual:
            state['virtual'] = {p for p in state['virtual'] if p != v.path and not p.startswith(v.path + '/')}
        entries = [e for e in entries if e not in virtual]
        if not entries:
            await refresh()
            return
        items = [f'{e.path}/' if e.is_dir else e.path for e in entries]
        found, count = results.found, None  # found files may have changed since: then they stay
        with ui.dialog() as dialog, ui.card().classes('rulz-card w-[560px] max-w-[95vw] gap-3'):
            ui.label(f'Delete {hub.plural(len(entries), "file")}, {hub.human_size(sum(e.size or 0 for e in entries))}?' if found
                     else f'Delete {hub.plural(len(entries), "item")}?').classes('text-lg font-semibold')
            with ui.scroll_area().classes('max-h-48 w-full rz-box'):
                for it in items[:300]:
                    ui.label(it).classes('rulz-mono text-sm')
                if len(items) > 300:
                    ui.label(f'... and {len(items) - 300} more').classes('text-sm rulz-muted')
            if any(e.is_dir for e in entries):
                ui.label('Folders are deleted with everything inside them.').classes('text-sm rz-warn')
            if is_bucket:
                ui.label('Buckets have no history: deleted files cannot be recovered.').classes('text-sm rz-err')
            else:
                ui.label('Old versions stay in the git history of the repo.').classes('text-sm rulz-muted')
            msg, pr = commit_fields(fs, f'Delete {items[0]}' if len(items) == 1 else f'Delete {len(items)} items')
            if found:
                count = count_box(len(entries), is_bucket)
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
                yes = ui.button('Delete', icon='delete', color='negative', on_click=lambda: dialog.submit(True))
                if count is not None:
                    yes.bind_enabled_from(count, 'value', backward=lambda v: is_count(v, len(entries)))
        try:
            go_on = bool(await dialog)
            message, create_pr = (msg.value if msg else '') or 'Delete files', bool(pr.value) if pr else False
        finally:
            discard_dialog(dialog)
        if not go_on:
            return

        def deleted(job: Job) -> None:
            if not create_pr:
                forget_new_marks([e.path for e in entries if e.is_dir])
            if job and job.warning:
                ui.notify(job.warning, type='warning', multi_line=True, close_button=True, timeout=0)
            after_change(job)

        def delete_found(job: Job) -> str:
            text, job.warning = search.deleted_text(fs.delete_as_listed(entries, message, create_pr), create_pr)
            job.set(message=job.warning or text)
            return text
        run_job(f'Delete {hub.plural(len(entries), "item")} from {repo_id}', delete_found if found else
                lambda job: fs.delete(entries, message, create_pr), icon='delete',
                success=(lambda job: job.result) if found else 'Deleted', after=deleted,
                after_failed=after_other_change, changes=(kind, repo_id))  # (a bucket's files go in several requests)

    async def delete_selected() -> None:
        await delete_entries(selected_entries())

    # ======================================================================== preview / edit
    async def preview(entry: hub.Entry) -> None:
        if not once.acquire(('preview', entry.path)):
            return  # the same file is already opening
        try:
            await preview_now(entry)
        finally:
            once.release(('preview', entry.path))

    open_previews: set = set()  # what empties each preview that is open: a second one can open on top of the first

    def release_with(dialog: ui.dialog, release) -> None:
        """Empty a preview when it is closed, or when its tab is (see ``tab_closed``)."""
        def let_go() -> None:
            open_previews.discard(let_go)
            release()
        open_previews.add(let_go)
        delete_when_hidden(dialog, release=let_go)

    async def preview_now(entry: hub.Entry) -> None:
        suffix = _suffix(entry.name)
        image = suffix in IMAGE_EXT
        text = is_text_file(entry.name)
        # Only headers are read, however large the file is. A large model's index (DeepSeek-V3: 9 MB) is too large
        # for the text preview: it goes straight to the sum of its parts.
        if suffix == '.safetensors' or (safetensors_info.is_index(entry.name) and (entry.size or 0) > PREVIEW_LIMIT):
            async def download_weights() -> None:
                await start_download([entry], False)
            show_tensors(fs, entry.path, entry.size, release_with=release_with, download=download_weights)
            return
        if not image and not text:
            with ui.dialog() as d, ui.card().classes('rulz-card gap-3'):
                ui.label(entry.name).classes('text-lg font-semibold')
                ui.label(f'{hub.human_size(entry.size)}. No preview for this file type.')
                with ui.row().classes('justify-end w-full gap-2'):
                    ui.button('Close', on_click=d.close).props('flat')

                    async def download_it() -> None:
                        d.close()
                        await start_download([entry], False)
                    ui.button('Download', icon='download', on_click=download_it)
            delete_when_hidden(d)
            d.open()
            return
        if (entry.size or 0) > PREVIEW_LIMIT:
            notify_error(f'{entry.name} is {hub.human_size(entry.size)}; too large to preview. Download it instead.')
            return
        n = ui.notification(f'Loading {entry.name}...', spinner=True, timeout=None)
        try:
            if image:  # never saved from here, so nobody needs the commit it came from
                data, parent_sha = await run.io_bound(fs.read_bytes, entry.path), None
            else:
                data, parent_sha = await run.io_bound(_read_for_preview, fs, entry.path, entry)
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return
        finally:
            n.dismiss()
        if table.is_deleted:  # the tab was closed while the file loaded
            return

        # Made ready before the dialog is: once it has been drawn, a listener added to it draws it anew, and closing it
        # then leaves the keyboard focus on nothing instead of on what had opened it.
        if not image:
            content, encoding, newline = decode_text(data)
            dark = config.get().dark_mode != 'light'
            lang = LANGUAGE.get(suffix) or ('Markdown' if entry.name.lower().startswith('readme') else None)
            editor_state: dict = {'viewer': None, 'editor': None}
            markdown_text = _strip_front_matter(content) if lang == 'Markdown' else ''
            render_markdown = lang == 'Markdown' and _render_markdown(markdown_text)
            if render_markdown:
                await run.io_bound(_warm_markdown, markdown_text)
            # Indenting a few MB of JSON takes about a second: not on the event loop.
            shown = await run.io_bound(_pretty_json, content) if suffix == '.json' and not render_markdown else content
            if table.is_deleted:  # the tab was closed meanwhile
                return

        with ui.dialog() as dialog, \
                ui.card().classes('rulz-card w-[1100px] max-w-[96vw] h-[85vh] p-0 gap-0 column no-wrap'):
            with ui.row().classes('w-full items-center px-4 py-2 gap-2 no-wrap'):
                ui.icon(file_icon(entry.name, False), color='primary')
                ui.label(entry.path).classes('text-base font-medium rulz-mono ellipsis')
                ui.label(hub.human_size(entry.size)).classes('text-xs rulz-muted')
                ui.space()
                edit_btn = ui.button('Edit', icon='edit').props('flat no-caps')
                save_btn = ui.button('Save', icon='save').props('unelevated no-caps')
                save_btn.set_visibility(False)
                if safetensors_info.is_index(entry.name):
                    whole_btn = ui.button(icon='functions', on_click=lambda: show_tensors(
                        fs, entry.path, entry.size, release_with=release_with)).props('flat no-caps')
                    whole_btn.props['aria-label'] = 'Whole model'
                    with whole_btn:  # a narrow window has room for the icon only
                        ui.label('Whole model').classes('gt-xs q-ml-sm')
                        ui.tooltip('Add up all parts of this model')
                ui.button(icon='download', on_click=lambda: start_download([entry], True)) \
                    .props('flat round aria-label="Download through the browser"').tooltip('Download through the browser')
                close_btn = ui.button(icon='close').props('flat round aria-label="Close"').tooltip('Close')
            ui.separator()
            body = ui.column().classes('w-full flex-1 overflow-auto p-0 gap-0')
        if image:
            edit_btn.set_visibility(False)
            mime = 'image/svg+xml' if suffix == '.svg' else f'image/{suffix[1:].replace("jpg", "jpeg")}'
            with body:
                picture = ui.image(f'data:{mime};base64,{base64.b64encode(data).decode()}') \
                    .props('fit=contain').classes('w-full h-full')
            # Closing only hides a dialog: delete it after it has hidden, or every preview (an image is up to ~6.7 MB
            # of base64 text) stays in the tab until it closes.
            release_with(dialog, lambda: None if picture.is_deleted else picture.set_source(''))
            close_btn.on_click(dialog.close)
            dialog.open()
            return

        def show_view() -> None:
            body.clear()
            with body:
                if render_markdown:
                    with ui.column().classes('w-full p-6 max-w-[900px] mx-auto rz-readme'):
                        ui.markdown(markdown_text, extras=MARKDOWN_EXTRAS)
                else:
                    if lang == 'Markdown':
                        ui.label('Large Markdown file shown as plain text.').classes('text-sm rulz-muted')
                    viewer = ui.codemirror(shown, language=lang, theme='githubDark' if dark else 'githubLight',
                                           line_wrapping=True).classes('w-full h-full').style('min-height: 100%')
                    viewer.disable()
                    editor_state['viewer'] = viewer

        def release() -> None:
            """The preview is closed for good: let go of the file's text (see delete_when_hidden)."""
            nonlocal content, shown, markdown_text
            content = shown = markdown_text = ''
            for name in ('viewer', 'editor'):
                if (element := editor_state[name]) is not None and not element.is_deleted:
                    element.value = ''
                editor_state[name] = None  # save_now does nothing without an editor: the empty text is never saved

        def changed() -> bool:
            editor = editor_state['editor']
            return editor is not None and editor.value != content

        def keep_typed() -> None:
            """With typed changes, Esc and a click beside the preview do not close it: they ask (close_asked)."""
            dialog.props(**{'add' if changed() else 'remove': 'persistent'})

        async def close_asked() -> None:
            if not changed():
                dialog.close()
            elif not once.busy(('save', entry.path)):  # a save under way closes the preview itself when it is done
                await once.run(('discard', entry.path), ask_discard, grace=0)

        async def ask_discard() -> None:
            with table:  # not in the preview's own slot, which goes with it
                discard = await confirm('Discard your changes?', f'What you typed in {entry.name} is not saved.',
                                        ok_label='Discard', ok_color='negative', cancel_label='Keep editing',
                                        focus_cancel=True)
            await asyncio.sleep(SHAKE_SECONDS)  # until the question has gone: it would take the focus along with it
            if dialog.is_deleted:
                return
            if discard:
                dialog.close()
            elif (editor := editor_state['editor']) is not None:  # back to the typing
                with table:
                    ui.run_javascript(f'getHtmlElement({editor.id})?.querySelector(".cm-content")?.focus()')

        async def shaken() -> None:
            # Esc or a click beside a persistent dialog. Quasar shakes it and takes the focus back to it for a moment:
            # the question comes after that, or its "Keep editing" would lose the focus at once.
            await asyncio.sleep(SHAKE_SECONDS)
            await close_asked()

        def start_edit() -> None:
            if editor_state['viewer'] is not None:
                editor_state['viewer'].value = ''  # it is replaced by the editor: do not keep its copy
                editor_state['viewer'] = None
            body.clear()
            with body:
                editor_state['editor'] = ui.codemirror(content, language=lang,
                                                       theme='githubDark' if dark else 'githubLight',
                                                       line_wrapping=True, on_change=keep_typed) \
                    .classes('w-full h-full').style('min-height: 100%')
            edit_btn.set_visibility(False)
            save_btn.set_visibility(True)

        async def save() -> None:
            # A double click on Save must not commit twice (the second one fails with a 412 on the first's commit).
            await once.run(('save', entry.path), save_now)

        async def save_now() -> None:
            editor = editor_state['editor']
            if editor is None:
                return
            new_content = editor.value
            if new_content == content:
                ui.notify('No changes')
                return
            try:
                new_data = encode_text(new_content, encoding, newline)
            except UnicodeEncodeError as e:
                notify_error(f'This file is {encoding}, which cannot hold "{new_content[e.start:e.end]}". '
                             'Remove that character, or download, edit and upload the file.')
                return
            message = f'Update {entry.path}'
            create_pr = False
            if not is_bucket:
                with ui.dialog() as cd, ui.card().classes('rulz-card w-[520px] gap-3'):
                    ui.label('Save changes').classes('text-lg font-semibold')
                    m, p = commit_fields(fs, message)
                    if not parent_sha:
                        # The commit lookup failed when the file was opened: say so instead of saving unprotected.
                        ui.label('Could not check which commit this file was opened from, so this save cannot '
                                 'detect a change someone made on the Hub meanwhile and may overwrite it.') \
                            .classes('text-sm rz-err')
                    with ui.row().classes('w-full justify-end gap-2'):
                        ui.button('Cancel', on_click=lambda: cd.submit(False)).props('flat')
                        ui.button('Commit', icon='save', on_click=lambda: cd.submit(True))
                try:
                    go_on = bool(await cd)
                    message, create_pr = (m.value if m else '') or message, bool(p.value) if p else False
                finally:
                    discard_dialog(cd)
                if not go_on:
                    return
            if dialog.is_deleted:  # the preview was closed while the commit message was asked
                return
            save_btn.props('loading')
            try:
                # Repos: refuse to overwrite a commit made since this file was opened (buckets have no commits).
                await run.io_bound(fs.write_bytes, entry.path, new_data, message, create_pr,
                                   **({'parent_commit': parent_sha} if parent_sha and not is_bucket else {}))
            except Exception as e:  # noqa: BLE001
                with table:  # not in the preview's own slot: it may have been closed (and deleted) while saving
                    notify_error(e)
                return
            finally:
                if not dialog.is_deleted:  # closed while saving: nothing left to update
                    save_btn.props(remove='loading')
            with table:
                notify_ok('Opened a pull request with your changes' if create_pr else 'Saved')
            if not dialog.is_deleted:
                dialog.close()
            after_change()

        edit_btn.on_click(start_edit)
        save_btn.on_click(save)
        close_btn.on_click(close_asked)
        dialog.on('shake', shaken)
        show_view()
        release_with(dialog, release)
        dialog.open()

    def tab_closed() -> None:
        """The tab is gone for good: let go of the listing and of a preview left open. The page's functions and elements
        refer to each other, so Python frees them only at its next full garbage collection, maybe much later."""
        results.leave()
        state['listing'] = state.get('listing', 0) + 1  # a listing or dates still on their way are dropped
        early.clear()
        state['entries'] = {}  # not cleared in place: a job that was started keeps what it was given
        state['dates'] = {}
        table.selected.clear()
        table.rows.clear()
        for release in list(open_previews):
            release()
    ui.context.client.on_delete(tab_closed)
    shows_repo(kind, repo_id, after_other_change)

    # ======================================================================== initial load
    render_crumbs()

    # Asked for now, not when the browser has drawn the page and connected: the answers are mostly there by then.
    ask_early('entries', fs.list_dir, state['folder'])
    ask_early('summary', hub.repo_summary, kind, repo_id)
    if not is_bucket:
        ask_early('branches', fs.branches)

    # Separate timers: each runs concurrently with its own UI context.
    ui.timer(0.01, refresh, once=True)
    ui.timer(0.01, load_summary, once=True)
    if not is_bucket:
        ui.timer(0.01, load_branches, once=True)
        ui.timer(0.01, offer_storage, once=True)


SHAKE_SECONDS = 0.3  # how long Quasar's shake of a persistent dialog holds the focus


# Opening a folder draws the rows and the crumbs anew: when that took the focused element with it, the keyboard goes to
# the crumb of the folder now open, not to the start of the page.
FOCUS_AFTER_NAVIGATE = (
    'setTimeout(() => { const a = document.activeElement;'
    ' if (a && a !== document.body && a.isConnected) return;'
    ' document.querySelector(".rulz-crumb .rz-here")?.focus(); }, 150)')


def decode_text(data: bytes) -> tuple[str, str, str]:
    """Text for the editor, plus what saving needs to give the file back as it was: its encoding and line ending.
    The editor works with "\\n" only; a CRLF file saved as LF would turn the commit into a whole-file change."""
    try:
        text, encoding = data.decode('utf-8'), 'utf-8'
    except UnicodeDecodeError:
        text, encoding = data.decode('latin-1'), 'latin-1'
    crlf = text.count('\r\n')
    newline = '\r\n' if crlf and crlf >= text.count('\n') - crlf else '\n'  # mixed: whichever most lines use
    return text.replace('\r\n', '\n'), encoding, newline


def encode_text(text: str, encoding: str, newline: str) -> bytes:
    text = text.replace('\r\n', '\n')
    if newline != '\n':
        text = text.replace('\n', newline)
    return text.encode(encoding)


class UploadTally:
    """How many browser uploads Continue would leave behind: requests the browser still has open (counted from the
    uploader's own client events, so a failed or aborted request is not counted) plus files being saved to disk."""

    def __init__(self) -> None:
        self.sending = 0
        self.saving = 0

    @property
    def pending(self) -> int:
        return self.sending + self.saving

    def uploading(self) -> None:  # QUploader 'uploading': one request left the browser
        self.sending += 1

    def settled(self) -> None:  # QUploader 'uploaded' or 'failed': that request is over
        self.sending = max(0, self.sending - 1)

    def finished(self) -> None:  # QUploader 'finish': no request is open any more (also after a removed file)
        self.sending = 0

    def removed(self, n) -> None:  # QUploader 'removed': n of the removed files were still uploading (aborted)
        if isinstance(n, (list, tuple)):
            n = n[0] if n else 0
        self.sending = max(0, self.sending - int(n or 0))


def _pretty_json(text: str) -> str:
    """Indented JSON for the viewer (the text itself when it does not parse). A few MB take about a second."""
    try:
        out = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        out.encode('utf-8')  # half an emoji ("\\ud83d") cannot be sent to the page: show the file as it is written
        return out
    except ValueError:
        return text


def _read_for_preview(fs, path: str, entry: hub.Entry | None = None) -> tuple[bytes, str | None]:
    """The file's bytes and, for a repo, the commit they came from (the sha is taken first: when the branch moves
    meanwhile, the saved parent is older than the content and the Hub refuses the save, not overwrites). A small git file of
    a repo comes with its commit in one answer."""
    if entry is not None and hasattr(fs, 'read_with_sha') and (both := fs.read_with_sha(entry)):
        return both
    sha = None
    if getattr(fs, 'kind', 'bucket') != 'bucket':
        try:
            sha = fs.revision_sha()
        except Exception:  # noqa: BLE001  (no sha: save as before, without a parent check)
            sha = None
    return fs.read_bytes(path), sha


def _local_total(sources: list) -> int:
    total = 0
    for s in sources:
        if isinstance(s, (str, Path)):
            try:
                total += Path(s).stat().st_size
            except OSError:
                pass
    return total


def _strip_front_matter(text: str) -> str:
    """Model cards start with a YAML block; show it as a code block instead of a broken table."""
    if text.startswith('---'):
        end = text.find('\n---', 3)
        if end != -1:
            yaml_part = text[3:end].strip('\n')
            return f'```yaml\n{yaml_part}\n```\n' + text[end + 4:]
    return text
