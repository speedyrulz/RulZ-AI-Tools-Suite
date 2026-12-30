"""The RulZ look, shared with the other RulZ apps: black and red (dark, the default) or white and red (light).

The colors are CSS variables (--rz-*), defined for the dark look on :root and redefined for the light look on
body.body--light, the class Quasar puts on <body>. Everything else styles itself with those variables, so switching
the look is only Quasar's dark mode switching.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import app, run, ui

APP_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC = Path(__file__).resolve().parent.parent / 'static'
STATIC_URL = '/rulz-static'
ICON_URL = f'{STATIC_URL}/icon.png'
FAVICON = APP_ROOT / 'assets' / 'icon.png'
RED = '#ED000D'
RED_BRIGHT = '#FF2633'

CSS = r'''
:root {
  --rz-red: #ED000D; --rz-red-bright: #FF2633; --rz-red-soft: rgba(237, 0, 13, .13); --rz-red-line: rgba(237, 0, 13, .40);
  --rz-link: #ff5961;
  --rz-bg: #050505; --rz-surface: #0c0c0e; --rz-surface-2: #141417; --rz-hover: #1c1c21;
  --rz-border: #232328; --rz-border-strong: #34343b; --rz-hover-border: #34343b;
  --rz-text: #f2f2f3; --rz-text-2: #d4d4d8; --rz-heading: #f2f2f3; --rz-muted: #a3a3ab; --rz-faint: #82828c; --rz-label: #82828c;
  --rz-header-bg: #050505; --rz-field-bg: #0c0c0e; --rz-tooltip-bg: #141417; --rz-menu-bg: #141417;
  --rz-deep: #0a0a0c; --rz-code-bg: #141417; --rz-code: #ff6b72; --rz-scroll: #34343b; --rz-track: rgba(255, 255, 255, .08);
  --rz-ok: #4ade80; --rz-ok-text: #4ade80; --rz-warn: #fbbf24; --rz-warn-text: #fcd679; --rz-err-text: #ff8a8e;
  --rz-danger: #ff5a5f; --rz-danger-text: #ff8a8e; --rz-danger-bg: #3a0c0f; --rz-danger-border: #6b1418; --rz-danger-hover: #4a1014;
  --rz-shadow: 0 24px 64px rgba(0, 0, 0, .9);
  --q-primary: #ED000D; --q-positive: #4ade80; --q-warning: #fbbf24; --q-negative: #ff5a5f;
}
body.body--light {
  --rz-red-bright: #C8000B; --rz-red-soft: rgba(237, 0, 13, .08); --rz-red-line: rgba(237, 0, 13, .35);
  --rz-link: #d0000b;
  --rz-bg: #FFFFFF; --rz-surface: #F5F5F7; --rz-surface-2: #EBEBEF; --rz-hover: #e2e2e7;
  --rz-border: #D9D9DE; --rz-border-strong: #c4c4cb; --rz-hover-border: #c4c4cb;
  --rz-text: #111114; --rz-text-2: #2a2a30; --rz-heading: #111114; --rz-muted: #5F6068; --rz-faint: #68696f; --rz-label: #68696f;
  --rz-header-bg: #FFFFFF; --rz-field-bg: #F5F5F7; --rz-tooltip-bg: #F5F5F7; --rz-menu-bg: #EBEBEF;
  --rz-deep: #F5F5F7; --rz-code-bg: #EBEBEF; --rz-code: #C8000B; --rz-scroll: #c4c4cb; --rz-track: rgba(0, 0, 0, .08);
  --rz-ok: #15803d; --rz-ok-text: #15803d; --rz-warn: #a16207; --rz-warn-text: #8a5300; --rz-err-text: #b4000a;
  --rz-danger: #d4161c; --rz-danger-text: #b4000a; --rz-danger-bg: #fdecec; --rz-danger-border: #f5b8bb; --rz-danger-hover: #fbd8da;
  --rz-shadow: 0 24px 64px rgba(0, 0, 0, .18);
  --q-positive: #15803d; --q-warning: #a16207; --q-negative: #d4161c;
}
html { background: #050505; scrollbar-width: thin; scrollbar-color: var(--rz-border-strong) transparent; }
html:has(body.body--light) { background: #FFFFFF; }
body, .q-layout, .q-page-container { background: var(--rz-bg); }
body {
  color: var(--rz-text); -webkit-font-smoothing: antialiased; font-size: 14px;
  font-family: "Segoe UI Variable Text", "Segoe UI", Inter, system-ui, sans-serif;
}
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: var(--rz-border-strong); border-radius: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::selection { background: rgba(237, 0, 13, .40); }
:focus-visible { outline: 2px solid var(--rz-red); outline-offset: 2px; }

/* header */
.nicegui-header.rz-header {
  background: var(--rz-header-bg); color: var(--rz-text); border-bottom: 1px solid var(--rz-border);
  box-shadow: none; padding: 0;
}
.rz-header-row { width: 100%; max-width: 1480px; margin: 0 auto; padding: 8px 16px; min-height: 60px; }
.rz-brand { color: inherit; text-decoration: none; }
.rz-brand-icon { width: 28px; height: 28px; border-radius: 6px; display: block; flex-shrink: 0; }
.rz-brand-mark {
  width: 28px; height: 28px; border-radius: 6px; background: var(--rz-red); color: #FFFFFF;
  display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: 15px;
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif; flex-shrink: 0;
}
.rz-wordmark {
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
  letter-spacing: .18em; font-weight: 600; font-size: 11px; text-transform: uppercase;
  color: var(--rz-muted); line-height: 1.1; white-space: nowrap;
}
.rz-app-name {
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
  font-weight: 600; font-size: 15px; color: var(--rz-heading); line-height: 1.2; white-space: nowrap;
}
.q-btn.rz-icon-btn { color: var(--rz-muted); }
.q-btn.rz-icon-btn:hover { color: var(--rz-heading); }
.rz-search-input .q-field__control { background: var(--rz-field-bg); min-height: 36px; height: 36px; }
.rz-search-input .q-field__prepend .q-icon { color: var(--rz-muted); }

/* cards, dialogs, separators */
.q-card.rulz-card {
  background: var(--rz-surface); color: var(--rz-text); border: 1px solid var(--rz-border); border-radius: 12px;
  box-shadow: none;
}
.q-dialog .q-card.rulz-card { border-color: var(--rz-border-strong); box-shadow: var(--rz-shadow); }
.q-card.rulz-card.rz-subcard { background: var(--rz-surface-2); border-radius: 8px; }
.q-separator { background: var(--rz-border); }
.rz-page-title, .rz-title, .q-dialog .text-lg.font-semibold {
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}
.rz-page-title { font-size: 20px; font-weight: 600; color: var(--rz-heading); }
.rz-title { font-size: 15px; font-weight: 600; color: var(--rz-heading); }
.rz-sec-icon {
  color: var(--rz-red-bright); background: var(--rz-red-soft); border-radius: 8px; font-size: 18px;
  width: 32px; height: 32px; flex-shrink: 0;
}

/* tables */
.q-table__card { background: var(--rz-surface); color: var(--rz-text); border-radius: 12px; box-shadow: none; }
.q-table--bordered { border: 1px solid var(--rz-border); }
.q-table thead tr th {
  font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--rz-muted);
}
.q-table thead tr th, .q-table tbody td, .q-table__bottom, .q-table thead tr:last-child th { border-color: var(--rz-border); }
.q-table__bottom { color: var(--rz-muted); }
/* Quasar draws the hover as a layer over the cell: it must be translucent or it hides the text */
.q-table tbody tr:not(.q-tr--no-hover):hover > td:not(.q-td--no-hover):before { background: var(--rz-track); }
/* long file names wrap, so Run and Flags stay on screen next to the detail panel */
.rulz-table tbody td:first-child { white-space: normal; overflow-wrap: anywhere; min-width: 160px; max-width: 260px; }
.rulz-table tbody td:nth-child(5), .rulz-table tbody td:nth-child(7) { white-space: normal; }
.q-table tbody tr.selected > td:after, .q-table--dark tbody tr.selected > td:after { background: var(--rz-red-soft); }
.rulz-table tbody tr { cursor: pointer; }

/* filter chips & status badges */
.rz-chip {
  display: inline-flex; align-items: center; gap: 6px; height: 32px; padding: 0 10px; border-radius: 8px;
  border: 1px solid var(--rz-border-strong); background: var(--rz-surface); color: var(--rz-text-2);
  font-size: 13px; font-weight: 500; cursor: pointer; transition: border-color .12s, background .12s;
}
.rz-chip:hover { border-color: var(--rz-hover-border); background: var(--rz-hover); }
.rz-chip.rz-on { border-color: var(--rz-red); background: var(--rz-red-soft); color: var(--rz-heading); }

.rz-badge {
  display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600; line-height: 18px;
  padding: 1px 8px; border-radius: 6px; border: 1px solid var(--rz-border-strong); color: var(--rz-text-2);
  background: var(--rz-surface-2); white-space: nowrap;
}
.rz-badge.rz-ok { border-color: var(--rz-ok); color: var(--rz-ok-text); background: transparent; }
.rz-badge.rz-warn { border-color: var(--rz-warn); color: var(--rz-warn-text); background: transparent; }
.rz-badge.rz-danger { border-color: var(--rz-danger-border); color: var(--rz-danger-text); background: var(--rz-danger-bg); }
.rz-badge.rz-accent { border-color: var(--rz-red-line); color: var(--rz-red-bright); background: var(--rz-red-soft); }
.rz-badge.rz-muted { border-color: var(--rz-border); color: var(--rz-muted); background: transparent; }

/* form fields, buttons, tabs, menus */
.q-field--outlined .q-field__control { border-radius: 8px; background: var(--rz-field-bg); }
.q-field--outlined .q-field__control:before { border-color: var(--rz-border); }
.q-field__native::placeholder, .q-field__input::placeholder { color: var(--rz-faint); opacity: 1; }
.q-field__label { color: var(--rz-label); }
.q-field__native, .q-field__input, .q-field__prefix, .q-field__suffix { color: var(--rz-text); }
.q-field--dark .q-field__native, .q-field--dark .q-field__input { color: #f2f2f3; }
.q-btn { text-transform: none; font-weight: 500; letter-spacing: 0; border-radius: 8px; min-height: 36px; }
.q-btn.q-btn--dense { border-radius: 6px; min-height: 32px; }
.q-btn.q-btn--round { border-radius: 50%; }
.q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline) {
  box-shadow: 0 6px 20px -8px rgba(237, 0, 13, .8);
}
.q-btn.bg-primary.disabled, .q-btn.bg-primary:disabled { box-shadow: none; }
.q-btn.disabled, .q-btn:disabled { opacity: .45; }
.q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover { background: var(--rz-red-bright); }
.q-btn--outline.text-primary:before { border-color: var(--rz-red); }
.q-btn--outline.text-primary:hover { background: var(--rz-red-soft); }
.q-btn--flat.q-btn--round.text-primary .q-icon { color: var(--rz-muted); }
.q-btn--flat.q-btn--round.text-primary:hover .q-icon { color: var(--rz-heading); }
.q-toggle__label, .q-checkbox__label, .q-radio__label { color: var(--rz-text-2); }
.q-tooltip {
  background: var(--rz-tooltip-bg); border: 1px solid var(--rz-border-strong); color: var(--rz-text);
  font-size: 13px; max-width: 440px; line-height: 1.45;
}
.q-menu { background: var(--rz-menu-bg); border: 1px solid var(--rz-border); color: var(--rz-text); border-radius: 8px; }
.rz-tabs { border-bottom: 1px solid var(--rz-border); }
.rz-tabs .q-tab { color: var(--rz-muted); min-height: 44px; text-transform: none; }
.rz-tabs .q-tab__label { font-weight: 500; }
.rz-tabs .q-tab--active { color: var(--rz-heading); }
.rz-tabs .q-tab--active .q-tab__icon { color: var(--rz-red-bright); }
.rz-tabs .q-tab__indicator { background: var(--rz-red); height: 3px; border-radius: 3px 3px 0 0; }
.q-linear-progress { color: var(--rz-red); }
.q-linear-progress__track { background: var(--rz-track); opacity: 1; }

/* text helpers & layout */
.rulz-muted { color: var(--rz-muted); }
.rulz-faint { color: var(--rz-faint); }
.rz-warn { color: var(--rz-warn-text); }
.rz-ok { color: var(--rz-ok-text); }
.rz-err { color: var(--rz-err-text); }
.rulz-mono {
  font-family: "Cascadia Code", "Cascadia Mono", Consolas, ui-monospace, monospace;
}
.rz-box { border: 1px solid var(--rz-border); border-radius: 8px; background: var(--rz-deep); }
.rz-banner { border-radius: 8px; padding: 10px 14px; font-size: 13px; }
.rz-banner.info { background: var(--rz-surface); border: 1px solid var(--rz-border-strong); color: var(--rz-text-2); }
.rz-banner.info .q-icon { color: var(--rz-red-bright); }
.rz-banner.err { background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border); color: var(--rz-danger-text); }
.rz-banner.err .q-icon { color: var(--rz-danger); }
.rz-banner.warn { background: var(--rz-surface); border: 1px solid var(--rz-warn); color: var(--rz-warn-text); }
.rz-banner.warn .q-icon { color: var(--rz-warn); }
/* destructive buttons: danger fill, border and text (never the accent red, which is the one primary button) */
.q-btn.rz-danger-btn {
  background: var(--rz-danger-bg); color: var(--rz-danger-text); border: 1px solid var(--rz-danger-border);
}
.q-btn.rz-danger-btn:hover { background: var(--rz-danger-hover); }
.q-btn.rz-danger-btn .q-icon { color: var(--rz-danger-text); }
.rz-file-row { border-bottom: 1px solid var(--rz-border); }
.rz-file-row:last-child { border-bottom: none; }
.rz-link { color: var(--rz-link); text-decoration: none; }
.rz-link:hover { text-decoration: underline; }
.rz-meta-key { color: var(--rz-muted); font-size: 12px; word-break: break-word; }
.rz-meta-val { color: var(--rz-text); font-size: 12px; word-break: break-all; }

@layer theme {
  .rz-light-only { display: none !important; }
  body.body--light .rz-light-only { display: inline-flex !important; }
  body.body--light .rz-dark-only { display: none !important; }
  .q-btn--flat.text-primary { color: var(--rz-text-2) !important; }
  .q-btn--outline.text-primary, .q-btn--outline.text-primary .q-icon { color: var(--rz-link) !important; }
  .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover { background: var(--rz-red-bright) !important; }
}
'''

# 0.21.0: the Library table has a checkbox column first, so its widths are set by column name. The widths here are
# the old look's only (the new look sets its own in new/style.py); CSS above still sizes the other tables by position.
LIBRARY_TABLE_CSS = r'''
.rz-pick-bar { position: sticky; bottom: 8px; z-index: 5; }
/* Quasar's panel is a scroll box of its own (it never scrolls: the page does), which holds back everything sticky in it */
.q-panel.scroll:has(.rz-lib-table) { overflow: clip; }
body:not(.rz-new) .rz-lib-table tbody td:first-child { min-width: 0; max-width: none; white-space: nowrap; }
body:not(.rz-new) .rz-lib-table tbody td.rz-col-name {
  white-space: normal; overflow-wrap: anywhere; min-width: 160px; max-width: 260px;
}
body:not(.rz-new) .rz-lib-table tbody td.rz-col-size { white-space: nowrap; }
body:not(.rz-new) .rz-lib-table tbody td.rz-col-root_label,
body:not(.rz-new) .rz-lib-table tbody td.rz-col-run_display {
  white-space: normal;
}
/* the file's name: a button for the keyboard that looks like the text it was */
.rz-name-btn {
  background: none; border: 0; padding: 0; font: inherit; color: inherit; text-align: left; overflow-wrap: inherit;
  cursor: pointer; user-select: text;
}
'''

# Quasar's .no-outline (buttons, tick boxes, switches) has outline: 0 !important, so the ring of CSS never showed on
# them. Among !important rules the earliest cascade layer wins: 'theme', as at the end of CSS. A sheet of its own because
# CSS stays the one the old look had. --rz-zoom is the page size of the new look.
FOCUS_CSS = r'''
@layer theme {
  .no-outline:focus-visible {
    outline: calc(2px / var(--rz-zoom, 1)) solid var(--rz-red) !important;
    outline-offset: calc(2px / var(--rz-zoom, 1)) !important;
  }
  .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):focus-visible {
    outline-color: #FFFFFF !important; outline-offset: calc(-4px / var(--rz-zoom, 1)) !important;
  }
}
'''

# Audit of 30 December 2026. A sheet of its own, as FOCUS_CSS is: CSS stays the one the old look had. The first cascade
# layer ('theme') is what beats Quasar's own !important fills, and !important beats the colours app.colors() writes
# inline on <body>, which is why the light theme's --q-* values never applied.
FIXES_CSS = r'''
body.body--light { --q-positive: #15803d !important; --q-warning: #a16207 !important; --q-negative: #d4161c !important; }
@layer theme {
  /* toasts: white on the light green and red fills could not be read */
  .q-notification.bg-positive, .q-notification.bg-warning {
    background: var(--rz-surface-2) !important; color: var(--rz-text) !important;
    border: 1px solid var(--rz-border-strong) !important;
  }
  .q-notification.bg-negative {
    background: var(--rz-danger-bg) !important; color: var(--rz-danger-text) !important;
    border: 1px solid var(--rz-danger-border) !important;
  }
  .q-notification.bg-positive .q-notification__icon { color: var(--rz-ok) !important; }
  .q-notification.bg-warning .q-notification__icon { color: var(--rz-warn) !important; }
  .q-notification .q-btn { color: inherit !important; }
  .q-badge.bg-negative { background: var(--rz-danger-bg) !important; color: var(--rz-danger-text) !important; }
  /* dark: a red button gets darker under the pointer (white on the brighter red is 3.8:1) */
  body:not(.body--light) .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover { background: #cd010c !important; }
  .rz-tabs .q-tab--inactive { opacity: 1 !important; }
  /* new look: the picked theme is inverted, as the guide has a segmented control, not a second red button */
  body.rz-new .rz-theme-toggle .q-btn[aria-pressed="true"] { background: var(--rz-text) !important; color: var(--rz-bg) !important; }
}
@media (max-width: 1000px) {
  body:not(.rz-new) .rz-header-row { flex-wrap: wrap !important; }
  body:not(.rz-new) .rz-header-row .q-btn { white-space: nowrap; }
}
'''

_setup_done = False


def setup() -> None:
    """Once per process, before the first page: static files, brand colors and stylesheet."""
    global _setup_done
    if _setup_done:
        return
    if STATIC.is_dir():
        app.add_static_files(STATIC_URL, STATIC)
    app.colors(
        primary=RED,
        secondary='#141417',
        accent=RED_BRIGHT,
        dark='#0c0c0e',
        dark_page='#050505',
        positive='#4ade80',
        negative='#ff5a5f',
        info='#3F3F46',
        warning='#fbbf24',
    )
    ui.add_css(CSS, shared=True)
    ui.add_css(LIBRARY_TABLE_CSS, shared=True)
    ui.add_css(FOCUS_CSS, shared=True)
    ui.add_css(FIXES_CSS, shared=True)
    _setup_done = True


class PageLook:
    """Dark/light look of one browser tab, persisted through Library.settings().dark."""

    def __init__(self, library: Any) -> None:
        self._library = library
        initial_dark = bool(library.settings().dark)
        self.dark_mode = ui.dark_mode(initial_dark)
        self._listeners: list[Callable[[bool], None]] = []

    @property
    def dark(self) -> bool:
        return self.dark_mode.value is not False

    def on_change(self, fn: Callable[[bool], None]) -> None:
        self._listeners.append(fn)

    async def set_dark(self, dark: bool) -> None:
        self.dark_mode.set_value(dark)
        # one field, applied under the library's lock to the current settings (never edit the live object); saved off
        # the event loop: a locked settings.json is retried for over a second
        try:
            await run.io_bound(lambda: self._library.update_settings(dark=dark))
        except Exception as exc:  # the look still changes; only saving it failed
            try:
                ui.notify('Could not save the theme: %s' % exc, type='warning')
            except Exception:
                pass
        try:
            app.config.dark = dark
        except Exception:
            pass
        for fn in self._listeners:
            fn(dark)

    async def toggle(self) -> None:
        await self.set_dark(not self.dark)
