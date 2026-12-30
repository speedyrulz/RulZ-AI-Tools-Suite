"""Shared formatting helpers, labels, and UI actions."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable
from datetime import datetime
from urllib.parse import quote
from typing import Any

from nicegui import background_tasks, run, ui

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
DEBOUNCE_SECONDS = 0.35  # typing stops for this long: then a search is applied, or a dialog plans again


class Pages:
    """Draws a long list PAGE_SIZE entries at a time, with a Show more button under them: a list of thousands would
    freeze the page and send the browser tens of thousands of elements. The next entries are added below the drawn ones,
    so nothing scrolls away. Keep one per list: a redraw then shows as many entries as before. `size`: another number of
    entries at a time, for big ones."""

    def __init__(self, size: int = PAGE_SIZE) -> None:
        self.size = self.shown = size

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
            self.shown += self.size
            btn.delete()
            with box:
                for item in items[at:self.shown]:
                    draw_one(item)
                self._button(items, draw_one)

        btn = ui.button(f'Show more ({rest:,} not shown)', icon='expand_more', on_click=more, color=None) \
            .props('outline dense no-caps').classes('self-center')


class TypedSearch:
    """A search box: what is typed is applied once the user stopped typing for DEBOUNCE_SECONDS (each keystroke starts
    the wait again, on the server). Enter and an emptied box apply at once."""

    def __init__(self, apply: Callable[[str], None]) -> None:
        self._apply = apply
        self._handle: Any = None  # the wait
        self.client: Any = None  # the page, for what is applied after the wait

    def typed(self, value: str | None) -> None:
        """The box changed."""
        self.cancel()
        text = (value or '').strip()
        if text:
            try:
                self._handle = asyncio.get_running_loop().call_later(DEBOUNCE_SECONDS, self._waited, text)
                return
            except RuntimeError:  # no event loop to wait on
                pass
        self._apply(text)

    def cancel(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None

    def _waited(self, text: str) -> None:
        self._handle = None
        with in_slot(self.client):
            self._apply(text)

    def enter(self, box: Any) -> None:
        """Enter in the box: apply what is typed without waiting."""
        self.cancel()
        self._apply(((box.value if box is not None else '') or '').strip())


class LongList:
    """Answers a click from the list of a big library without reading it on the event loop. While files are hashed,
    scanned or moved the list is out of date all the time, and the next look at it reads every record again: 1 to 2 s
    for 20,000 files, in which the whole app would stand still. A short list, or one that is up to date, is looked at
    right away. Never await inside the `with` of now(), recent() or fresh(): it is for all that runs on the event loop.
    (The status poll reads the list by itself: ModelLibraryPage._read_then_draw.)"""

    def __init__(self, library: Any) -> None:
        self.library = library
        self._waiting: list[Callable[[], Any]] = []  # what draw() draws when the read that runs is done

    def at_once(self) -> Any:
        """The `with` for the list as it is now. None: it is a long one that must be read first."""
        if not callable(getattr(self.library, 'records_to_read', None)):
            return contextlib.nullcontext()
        return None if self.library.records_to_read() else self.library.shown_from(self.library.read_records())

    def now(self) -> Any:
        """The `with` for what may be a moment old: the list as it was read last. None: a thread is reading it."""
        here = self.at_once()
        if here is None and (last := self.library.last_records()) is not None:
            here = self.library.shown_from(last)
        return here

    async def recent(self) -> Any:
        """`with await ...recent():` is now(), after the read that runs."""
        here = self.now()
        return here if here is not None else self.library.shown_from(await run.io_bound(self.library.recent_records))

    async def fresh(self) -> Any:
        """`with await ...fresh():` has the list as it is now: after the user's own change, and before an action."""
        here = self.at_once()
        return here if here is not None else self.library.shown_from(await run.io_bound(self.library.read_records))

    def draw(self, *parts: Callable[[], Any]) -> None:
        """Run what draws the answer to a click, from the list as it was read last (the poll draws what is new). While a
        thread reads the list the parts wait for that, those of a later click with them."""
        here = None if self._waiting else self.now()
        if here is None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:  # no event loop (a plain call): nothing to hold up
                here = contextlib.nullcontext()
        if here is not None:
            with here:
                for part in parts:
                    part()
            return
        first = not self._waiting
        self._waiting += [part for part in parts if part not in self._waiting]
        if first:
            background_tasks.create(self._draw_waiting(ui.context.client), name='draw-after-read')

    async def _draw_waiting(self, client: Any) -> None:
        try:
            here = await self.recent()
        finally:
            parts, self._waiting = self._waiting, []
        if client.is_deleted:
            return  # the page was closed meanwhile
        with client, here:
            for part in parts:
                part()

    def act(self, do: Callable[[], Any]) -> Any:
        """`do` acts on the list: it runs with the list as it is now. When that must be read first the answer is a
        coroutine, for the button that was pressed to wait for."""
        here = self.at_once()
        if here is not None:
            with here:
                return do()

        async def later() -> None:
            with await self.fresh():
                do()

        return later()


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


def name_dialog(dialog: Any, title: str) -> None:
    """What a screen reader says when the dialog opens (assigned, not a props string: a title can hold quotes)."""
    dialog.props['aria-label'] = title


# Tries for two seconds: the redraw may reach the browser after this does, and a closing dialog holds the focus.
_FOCUS_JS = """(()=>{const ids=%s;let n=0;const go=()=>{if(!document.querySelector('.q-dialog')){for(const id of ids){
const e=document.getElementById(id);if(!e)continue;
const t=e.matches('input,textarea,button,a,[tabindex]')?e:e.querySelector('input,textarea,button,[tabindex="0"]');
if(t&&!t.disabled&&t.getClientRects().length){t.focus();return}}}if(++n<40)setTimeout(go,50)};setTimeout(go,60)})()"""

# After a save that draws a control again: the new one gets the focus only when the focus was lost with the old one. By
# then the user may be typing somewhere else.
_REFOCUS_JS = """(()=>{const id='%s';let n=0;const go=()=>{const a=document.activeElement;
if(!document.querySelector('.q-dialog')&&(!a||a===document.body)){const e=document.getElementById(id);
const t=e&&(e.matches('input,textarea,button')?e:e.querySelector('input,textarea,button'));
if(t&&!t.disabled&&t.getClientRects().length){t.focus();return}}if(++n<40)setTimeout(go,50)};setTimeout(go,60)})()"""

# After a file action: the button that started it, or its whole row, is often gone once the list is drawn again. For
# ten seconds, focus that fell to the page goes to the first file of the open tab, or else to the tab's own button.
# A click ends the watch.
_KEEP_FOCUS_JS = """(()=>{window.rzKeepStop?.();let left=40;
const click=e=>{if(!e.target.closest('.q-dialog'))stop()};
const stop=()=>{clearInterval(timer);document.removeEventListener('pointerdown',click)};window.rzKeepStop=stop;
document.addEventListener('pointerdown',click);
const timer=setInterval(()=>{if(document.querySelector('.q-dialog'))return;const a=document.activeElement;
if(!a||a===document.body){const p=[...document.querySelectorAll('.q-tab-panel')].find(x=>x.getClientRects().length);
const seen=x=>x.getClientRects().length;const t=(p&&[...p.querySelectorAll('.rz-name-btn')].find(seen))
||[...document.querySelectorAll('.q-tab--active,.rz-view-tab.rz-current,.rz-place.rz-current')].find(seen);
if(t)t.focus({preventScroll:true})}
if(--left<=0)stop()},250)})()"""


def focus_element(*elements: Any) -> None:
    """Move the keyboard focus, after the user's own action, to the first of these that can be seen."""
    found = [e for e in elements if e is not None and not e.is_deleted]
    if found:
        found[0].client.run_javascript(_FOCUS_JS % [e.html_id for e in found])


def refocus_element(element: Any) -> None:
    """The control was drawn again: give it the focus back, unless the user has gone elsewhere since."""
    if element is not None and not element.is_deleted:
        element.client.run_javascript(_REFOCUS_JS % element.html_id)


def keep_focus() -> None:
    with contextlib.suppress(Exception):  # no page to speak to: the action itself has started
        ui.run_javascript(_KEEP_FOCUS_JS)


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
