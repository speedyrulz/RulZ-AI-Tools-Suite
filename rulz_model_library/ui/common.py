"""Shared formatting helpers, labels, and UI actions."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from datetime import datetime
from urllib.parse import quote
from typing import Any

from nicegui import run, ui

try:
    from .. import APP_NAME, __version__
except ImportError:
    APP_NAME = 'RulZ Model Library'
    __version__ = '0.1.0'


KIND_LABELS: dict[str, str] = {
    'lora': 'LoRA',
    'checkpoint': 'Checkpoint',
    'diffusion_model': 'Diffusion model',
    'vae': 'VAE',
    'text_encoder': 'Text encoder',
    'clip_vision': 'CLIP vision',
    'controlnet': 'ControlNet',
    'upscaler': 'Upscaler',
    'llm': 'LLM',
    'embedding': 'Embedding',
    'style_model': 'Style model',
    'model_patch': 'Model patch',
    'latent_upscaler': 'Latent upscaler',
    'audio_encoder': 'Audio encoder',
    'hypernetwork': 'Hypernetwork',
    'gligen': 'GLIGEN',
    'photomaker': 'PhotoMaker',
    'ipadapter': 'IP-Adapter',
    'other': 'Other',
}

HASH_STATE_LABELS: dict[str, str] = {
    'done': 'Hashed',
    'none': 'Not hashed',
    'queued': 'Queued',
    'hashing': 'Hashing',
    'stale': 'Stale',
    'error': 'Error',
}

FLAG_LABELS: dict[str, str] = {
    'damaged?': 'Damaged?',
    'changed on disk': 'Changed on disk',
    'copies differ': 'Copies differ',
    'hash mismatch': 'Hash mismatch',
    'unsafe pickle': 'Unsafe pickle',
    'duplicate': 'Duplicate',
}

FLAG_TONES: dict[str, str] = {
    'damaged?': 'rz-danger',
    'changed on disk': 'rz-danger',
    'hash mismatch': 'rz-danger',
    'unsafe pickle': 'rz-danger',
    'copies differ': 'rz-warn',
    'duplicate': 'rz-muted',
}


PAGE_SIZE = 100  # entries of a long list drawn at first, and added by each Show more


class Pages:
    """Draws a long list PAGE_SIZE entries at a time, with a Show more button under them: a list of thousands would
    freeze the page and send the browser tens of thousands of elements. The next entries are added below the drawn ones,
    so nothing scrolls away. Keep one per list: a redraw then shows as many entries as before."""

    def __init__(self) -> None:
        self.shown = PAGE_SIZE

    def draw(self, items: list[Any], draw_one: Callable[[Any], None]) -> None:
        """The first entries, drawn in the element that is open now."""
        for item in items[:self.shown]:
            draw_one(item)
        self._button(items, draw_one)

    def _button(self, items: list[Any], draw_one: Callable[[Any], None]) -> None:
        rest = len(items) - self.shown
        if rest <= 0:
            return
        box = ui.context.slot.parent

        def more() -> None:
            at = self.shown
            self.shown += PAGE_SIZE
            btn.delete()
            with box:
                for item in items[at:self.shown]:
                    draw_one(item)
                self._button(items, draw_one)

        btn = ui.button(f'Show more ({rest:,} not shown)', icon='expand_more', on_click=more, color=None) \
            .props('outline dense no-caps').classes('self-center')


def fmt_size(n: int | float | None) -> str:
    """Format a byte count using GB/MB with one decimal."""
    if n is None:
        return ''
    val = float(n)
    if val < 0:
        return '0 B'
    if val < 1024:
        return f'{int(val)} B'
    if val < 1024 ** 2:
        return f'{val / 1024:.1f} KB'
    if val < 1024 ** 3:
        return f'{val / (1024 ** 2):.1f} MB'
    if val < 1024 ** 4:
        return f'{val / (1024 ** 3):.1f} GB'
    return f'{val / (1024 ** 4):.1f} TB'


def fmt_date(ts: float | int | None) -> str:
    """Format a POSIX timestamp in local time."""
    if not ts:
        return ''
    try:
        return datetime.fromtimestamp(float(ts)).strftime('%Y-%m-%d %H:%M')
    except (OSError, OverflowError, ValueError):
        return ''


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, kind.replace('_', ' ').capitalize() if kind else 'Other')


def hash_state_label(state: str) -> str:
    return HASH_STATE_LABELS.get(state, state.capitalize() if state else 'Not hashed')


def flag_label(flag: str) -> str:
    return FLAG_LABELS.get(flag.lower(), flag.capitalize())


def flag_tone(flag: str) -> str:
    return FLAG_TONES.get(flag.lower(), 'rz-muted')


def hash_state_tone(state: str) -> str:
    if state == 'done':
        return 'rz-ok'
    if state in ('hashing', 'queued'):
        return 'rz-accent'
    if state in ('stale', 'error'):
        return 'rz-warn'
    return 'rz-muted'


def pickle_icon(pickle: Any) -> tuple[str, str]:
    """(tone class, tooltip) of the warning icon in the table for a record's pickle check; ('', '') = no icon.
    danger: red. warn (unusual references) and unknown (could not be fully checked): amber."""
    if not isinstance(pickle, dict) or pickle.get('state') != 'checked':
        return '', ''
    verdict = pickle.get('verdict')
    if verdict == 'danger':
        return 'rz-err', 'Unsafe pickle: this file can run code when it is loaded.'
    if verdict == 'warn':
        return 'rz-warn', 'Unusual code references in this pickle file: check where it came from.'
    if verdict == 'unknown':
        return 'rz-warn', 'This pickle file could not be fully checked.'
    return '', ''


def preview_url(key: str, n: int, rev: Any = 0) -> str:
    """Where the browser asks for the n-th picture of a file. Only the file's key is sent, never a path."""
    return f'/preview/{int(n)}?key={quote(key, safe="")}&r={int(rev or 0)}'


def copy_text(text: str, done: str = 'Copied.') -> None:
    """Copy text to the browser clipboard."""
    ui.run_javascript(f'navigator.clipboard.writeText({json.dumps(text)})')
    notify_ok(done)


def show_links(links: Any) -> None:
    """The download or search links of a missing model (workflows.missing_links), each opening in a new tab."""
    for link in links or []:
        ui.link(str(link.get('label') or ''), str(link.get('url') or ''), new_tab=True).classes('text-xs rz-link')


def notify_ok(message: str) -> None:
    ui.notify(message, type='positive')


def page_slot() -> Any:
    """Where a dialog is made: `with page_slot(), ui.dialog() as dlg`. NiceGUI deletes a dialog together with the
    element it was made in, and the clicked button is often in a list, a panel or another dialog that is redrawn or
    closed while the new dialog is open. The page's own layout lives as long as the page."""
    return ui.context.client.layout


def in_slot(element: Any) -> Any:
    """`with in_slot(box): notify_error(...)` in a background task, which has no page of its own to show it on."""
    return element if element is not None else contextlib.nullcontext()


def notify_error(message: str) -> None:
    ui.notify(message, type='negative', multi_line=True, close_button=True, timeout=8000)


async def copy_path(library: Any, key: str) -> None:
    """Copy a file's Windows/UNC path to the browser clipboard (the path is asked for off the event loop: it can wait
    while the Library starts up)."""
    try:
        text = await run.io_bound(library.windows_path, key)
    except Exception as exc:
        notify_error(f'Could not get path: {exc}')
        return
    if not text:
        notify_error('No path available for this file.')
        return
    ui.run_javascript(f'navigator.clipboard.writeText({json.dumps(text)})')
    notify_ok('Path copied to clipboard.')


async def open_in_explorer(library: Any, key: str) -> None:
    """Open Explorer at the file via Library.open_folder (off the event loop: it looks the path up first)."""
    try:
        await run.io_bound(library.open_folder, key)
    except Exception as exc:
        notify_error(f'Could not open folder: {exc}')
