# Adapted from apps/RulZ-Huggingface-Manager/rulz_hf_manager/ui/theme.py
"""The RulZ look, shared with the other RulZ apps: black and red (dark, the default) or white and red (light).

Same token names and values as RulZ Huggingface Manager's NiceGUI theme (the RulZ AI Tools design guide): the colors
are CSS variables (--rz-*), defined for the dark look on :root and redefined for the light look on body.body--light,
the class Quasar puts on <body>. In the design guide's words: `bg` is --rz-bg, `panel` is --rz-surface, `panel-2` is
--rz-surface-2, `sunken` is --rz-deep, `accent` is --rz-red. Red is for action and state only.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nicegui import app, ui

from . import settings

STATIC = Path(__file__).resolve().parent / "static"
STATIC_URL = "/rulz-static"
LOGO_DARK = f"{STATIC_URL}/logo-dark.png"    # white lettering, for the dark look
LOGO_LIGHT = f"{STATIC_URL}/logo-light.png"  # black lettering, for the light look
RED = "#ED000D"
RED_BRIGHT = "#FF2633"

# The token values per look, for the places that cannot read a CSS variable (the loss chart). Same values as the CSS.
PALETTE = {
    "dark": {"accent": "#ED000D", "border": "#232328", "muted": "#a3a3ab", "faint": "#82828c", "text": "#f2f2f3",
             "surface": "#0c0c0e", "deep": "#0a0a0c"},
    "light": {"accent": "#ED000D", "border": "#D9D9DE", "muted": "#5F6068", "faint": "#68696f", "text": "#111114",
              "surface": "#F5F5F7", "deep": "#F5F5F7"},
}
# The design guide's chart colors for several series, always in this order. Red is never data.
PALETTE["dark"].update(chart_1="#338ced", chart_2="#e76624", chart_3="#00a888", chart_4="#9887ef", chart_5="#d28e05")
PALETTE["light"].update(chart_1="#257de0", chart_2="#f47230", chart_3="#00b894", chart_4="#6a4ce2", chart_5="#f2a600")

CSS = r'''
:root {
  --rz-red: #ED000D; --rz-red-bright: #FF2633; --rz-red-hover: #cd010c; --rz-red-soft: rgba(237, 0, 13, .13); --rz-red-line: rgba(237, 0, 13, .40);
  --rz-link: #ff5961;
  --rz-bg: #050505; --rz-surface: #0c0c0e; --rz-surface-2: #141417; --rz-hover: #1c1c21;
  --rz-border: #232328; --rz-border-strong: #34343b; --rz-hover-border: #34343b;
  --rz-text: #f2f2f3; --rz-text-2: #d4d4d8; --rz-heading: #f2f2f3; --rz-muted: #a3a3ab; --rz-faint: #82828c; --rz-label: #82828c;
  --rz-header-bg: #050505; --rz-field-bg: #0c0c0e; --rz-tooltip-bg: #141417; --rz-menu-bg: #141417;
  --rz-deep: #0a0a0c; --rz-code-bg: #141417; --rz-code: #ff6b72; --rz-scroll: #34343b; --rz-track: rgba(255, 255, 255, .08);
  --rz-ok: #4ade80; --rz-ok-text: #4ade80; --rz-warn: #fbbf24; --rz-warn-text: #fcd679; --rz-err-text: #ff8a8e;
  --rz-danger: #ff5a5f; --rz-danger-text: #ff8a8e; --rz-danger-bg: #3a0c0f; --rz-danger-border: #6b1418; --rz-danger-hover: #4a1014;
  --rz-file-icon: #82828c; --rz-weight-icon: #f2f2f3; --rz-shadow: 0 24px 64px rgba(0, 0, 0, .9);
  --q-primary: #ED000D; --q-positive: #4ade80; --q-warning: #fbbf24; --q-negative: #ff5a5f;
}
body.body--light {
  --rz-red-bright: #C8000B; --rz-red-hover: #C8000B; --rz-red-soft: rgba(237, 0, 13, .08); --rz-red-line: rgba(237, 0, 13, .35);
  --rz-link: #d0000b;
  --rz-bg: #FFFFFF; --rz-surface: #F5F5F7; --rz-surface-2: #EBEBEF; --rz-hover: #e2e2e7;
  --rz-border: #D9D9DE; --rz-border-strong: #c4c4cb; --rz-hover-border: #c4c4cb;
  --rz-text: #111114; --rz-text-2: #2a2a30; --rz-heading: #111114; --rz-muted: #5F6068; --rz-faint: #68696f; --rz-label: #68696f;
  --rz-header-bg: #FFFFFF; --rz-field-bg: #F5F5F7; --rz-tooltip-bg: #F5F5F7; --rz-menu-bg: #EBEBEF;
  --rz-deep: #F5F5F7; --rz-code-bg: #EBEBEF; --rz-code: #C8000B; --rz-scroll: #c4c4cb; --rz-track: rgba(0, 0, 0, .08);
  --rz-ok: #15803d; --rz-ok-text: #15803d; --rz-warn: #a16207; --rz-warn-text: #8a5300; --rz-err-text: #b4000a;
  --rz-danger: #d4161c; --rz-danger-text: #b4000a; --rz-danger-bg: #fdecec; --rz-danger-border: #f5b8bb; --rz-danger-hover: #fbd8da;
  --rz-file-icon: #68696f; --rz-weight-icon: #2a2a30; --rz-shadow: 0 24px 64px rgba(0, 0, 0, .18);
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

/* header: logo, page links, look switch (48 px bar) */
.nicegui-header.rz-header {
  background: var(--rz-header-bg); color: var(--rz-text); border-bottom: 1px solid var(--rz-border);
  box-shadow: none; padding: 0;
}
.rz-header-row { width: 100%; max-width: 1400px; margin: 0 auto; padding: 0 16px; min-height: 48px; height: 48px; }
.rz-brand { color: inherit; text-decoration: none; flex-shrink: 0; }
.rz-logo { height: 24px; width: auto; display: block; }
.rz-wordmark {
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
  letter-spacing: .2em; font-weight: 600; font-size: 13px; text-transform: uppercase;
  color: var(--rz-muted); padding-top: 1px; white-space: nowrap;
}
/* a narrow window: the page links need the room */
@media (max-width: 899px) { .rz-wordmark { display: none; } }
.q-btn.rz-nav-btn { color: var(--rz-muted); font-weight: 500; padding: 4px 12px; }
.q-btn.rz-nav-btn:hover { color: var(--rz-heading); }
.q-btn.rz-nav-btn.rz-on { color: var(--rz-heading); background: var(--rz-red-soft); }
.q-btn.rz-nav-btn.rz-on .q-icon { color: var(--rz-red-bright); }
.q-btn.rz-icon-btn { color: var(--rz-muted); }
.q-btn.rz-icon-btn:hover { color: var(--rz-heading); }
.rz-open-input .q-field__control { background: var(--rz-field-bg); }
.rz-open-input .q-field__prepend .q-icon { color: var(--rz-muted); }

/* cards, dialogs, drawer */
.q-card.rulz-card {
  background: var(--rz-surface); color: var(--rz-text); border: 1px solid var(--rz-border); border-radius: 12px;
  box-shadow: none;
}
.q-dialog .q-card.rulz-card { border-color: var(--rz-border-strong); box-shadow: var(--rz-shadow); }
.q-card.rulz-card.rz-welcome { background: var(--rz-red-soft); border-color: var(--rz-red-line); border-left: 4px solid var(--rz-red); }
.q-drawer { background: var(--rz-surface); color: var(--rz-text); }
.q-drawer--right.q-drawer--bordered { border-left: 1px solid var(--rz-border); }
.q-card.rulz-card.rz-job { background: var(--rz-surface-2); }
.q-separator { background: var(--rz-border); }
.rz-page-title, .rz-title, .q-dialog .text-lg.font-semibold {
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}
.rz-page-title { font-size: 22px; font-weight: 600; color: var(--rz-heading); }
.rz-title { font-size: 16px; font-weight: 600; color: var(--rz-heading); }
.q-dialog .text-lg.font-semibold { color: var(--rz-heading); }
.rz-sec-icon {
  color: var(--rz-red-bright); background: var(--rz-red-soft); border-radius: 10px; font-size: 20px;
  width: 36px; height: 36px; flex-shrink: 0;
}
.rz-kind-tile { color: var(--rz-red-bright); background: var(--rz-red-soft); border-radius: 12px; width: 52px; height: 52px; flex-shrink: 0; }

/* tables */
.q-table__card { background: var(--rz-surface); color: var(--rz-text); border-radius: 12px; box-shadow: none; }
.q-table--bordered { border: 1px solid var(--rz-border); }
.q-table thead tr th {
  font-weight: 600; font-size: 12px; color: var(--rz-muted);
}
.q-table thead tr th, .q-table tbody td, .q-table__bottom, .q-table thead tr:last-child th { border-color: var(--rz-border); }
.q-table__bottom { color: var(--rz-muted); }
.q-table tbody tr:not(.q-tr--no-hover):hover > td:not(.q-td--no-hover):before { background: var(--rz-hover); }
.q-table tbody tr.selected > td:after, .q-table--dark tbody tr.selected > td:after { background: var(--rz-red-soft); }
.rulz-table tbody tr { cursor: default; }
/* a table that fills a flex column and scrolls inside it (the local file picker) */
.rz-fill-table { min-height: 0; }
.rz-fill-table .q-table__middle { flex: 1 1 0; min-height: 0; }
/* an icon name the font lacks renders as wide blank text that spills over the row's checkbox: keep it in its box */
.rz-ic-file, .rz-ic-dir, .rz-ic-weight { overflow: hidden; }
.rulz-name:hover span { text-decoration: underline; text-decoration-color: var(--rz-red-bright); text-underline-offset: 3px; }

/* public / private pill, storage badges, chips */
.rz-vis {
  display: inline-flex; align-items: center; gap: 4px; font-size: 12px; font-weight: 600; line-height: 20px;
  padding: 0 9px 0 7px; border-radius: 999px; border: 1px solid var(--rz-border-strong); color: var(--rz-text-2);
  white-space: nowrap;
}
.rz-vis .q-icon { font-size: 14px; color: var(--rz-muted); }
.rz-vis.private { border-color: var(--rz-red-line); color: var(--rz-red-bright); background: var(--rz-red-soft); }
.rz-vis.private .q-icon { color: var(--rz-red-bright); }
.q-badge.rz-badge { background: transparent; border: 1px solid var(--rz-border-strong); color: var(--rz-muted); }
.q-badge.rz-badge.rz-new { border-color: var(--rz-red-line); color: var(--rz-red-bright); }
.q-chip--outline { border-color: var(--rz-border-strong); color: var(--rz-text-2); }
.q-chip--outline .q-chip__icon { color: var(--rz-muted); }
.q-chip.rz-shortcut:hover { border-color: var(--rz-red); }

/* form fields, buttons, toggles, tabs, menus */
.q-field--outlined .q-field__control { border-radius: 8px; background: var(--rz-field-bg); }
.q-field--outlined .q-field__control:before { border-color: var(--rz-border); }
.q-field__native::placeholder, .q-field__input::placeholder { color: var(--rz-faint); opacity: 1; }
.q-field__label { color: var(--rz-label); }
/* Quasar's own grey for the hint under a field is 4.47:1 on a light card; a validation message keeps its red */
.q-field:not(.q-field--error) .q-field__bottom { color: var(--rz-muted); }
.q-field--error .q-field__bottom { color: var(--rz-danger-text); }
.q-field__native, .q-field__input, .q-field__prefix, .q-field__suffix { color: var(--rz-text); }
.q-field--dark .q-field__native, .q-field--dark .q-field__input { color: #f2f2f3; }
.q-btn { text-transform: none; font-weight: 500; letter-spacing: 0; border-radius: 8px; }
.q-btn.q-btn--dense { border-radius: 6px; }
.q-btn.q-btn--round { border-radius: 50%; }
/* NiceGUI gives every button the primary color. Filled buttons stay red, with the launcher glow; flat ones get
   neutral text (in the layer block at the end), outline ones a red border and link text, danger ones the danger wash. */
.q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline) {
  box-shadow: 0 6px 20px -8px rgba(237, 0, 13, .8);
}
.q-btn-toggle .q-btn.bg-primary { box-shadow: none; }
.q-btn.bg-primary.disabled, .q-btn.bg-primary:disabled { box-shadow: none; }
.q-btn.disabled, .q-btn:disabled { opacity: .45; }
.q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover { background: var(--rz-red-hover); }
.q-btn-toggle .q-btn.bg-primary:hover { background: var(--rz-red); }
.q-btn.bg-negative {
  background: var(--rz-danger-bg); color: var(--rz-danger-text); border: 1px solid var(--rz-danger-border);
}
.q-btn.bg-negative:hover { background: var(--rz-danger-hover); }
.q-btn--flat.text-primary .q-icon { color: var(--rz-red-bright); }
.q-btn--outline.text-primary:before { border-color: var(--rz-red); }
.q-btn--outline.text-primary:hover { background: var(--rz-red-soft); }
.q-btn--outline.text-primary:hover:before { border-color: var(--rz-red); }
.q-btn--outline.text-negative:before { border-color: var(--rz-danger-border); }
.q-btn--flat.q-btn--round.text-primary .q-icon { color: var(--rz-muted); }
.q-btn--flat.q-btn--round.text-primary:hover .q-icon { color: var(--rz-heading); }
.q-btn-toggle { border: 1px solid var(--rz-border-strong); }
.q-btn-toggle .q-btn:not(.bg-primary) { color: var(--rz-text-2); }
.q-toggle__label, .q-checkbox__label, .q-radio__label { color: var(--rz-text-2); }
.q-tooltip {
  background: var(--rz-tooltip-bg); border: 1px solid var(--rz-border-strong); color: var(--rz-text);
  font-size: 13px; max-width: 440px; line-height: 1.45;
}
.q-menu { background: var(--rz-menu-bg); border: 1px solid var(--rz-border); color: var(--rz-text); border-radius: 8px; }
.rz-tabs { border-bottom: 1px solid var(--rz-border); }
.rz-tabs .q-tab { color: var(--rz-muted); min-height: 42px; }
.rz-tabs .q-tab__label { font-weight: 500; }
.rz-tabs .q-tab--active { color: var(--rz-heading); }
.rz-tabs .q-tab--inactive { opacity: 1; }
.rz-tabs .q-tab--active .q-tab__icon { color: var(--rz-red-bright); }
.rz-tabs .q-tab__indicator { background: var(--rz-red); height: 3px; border-radius: 3px 3px 0 0; }
.rulz-crumb .q-btn { color: var(--rz-text-2); }
.rulz-crumb .q-btn:last-child { color: var(--rz-heading); }
.q-linear-progress { color: var(--rz-red); }
.q-linear-progress__track { background: var(--rz-track); opacity: 1; }
.q-uploader { background: var(--rz-surface-2); border: 1px dashed var(--rz-border-strong); border-radius: 12px; box-shadow: none; }
.rulz-drop .q-uploader { width: 100%; }

/* text helpers */
.rulz-muted { color: var(--rz-muted); }
.rz-warn { color: var(--rz-warn-text); }
.rz-ok { color: var(--rz-ok-text); }
.rz-err { color: var(--rz-err-text); }
.rulz-mono, .nicegui-markdown code, .nicegui-markdown pre {
  font-family: "Cascadia Code", "Cascadia Mono", Consolas, ui-monospace, monospace;
}
.rz-box { border: 1px solid var(--rz-border); border-radius: 8px; background: var(--rz-deep); }
.rz-banner { border-radius: 10px; padding: 10px 14px; font-size: 13px; }
.rz-banner.info { background: var(--rz-surface); border: 1px solid var(--rz-border-strong); color: var(--rz-text-2); }
.rz-banner.info .q-icon { color: var(--rz-red-bright); }
.nicegui-markdown a, .rz-link { color: var(--rz-link); }
.nicegui-markdown code { background: var(--rz-code-bg); color: var(--rz-code); padding: 1px 6px; border-radius: 5px; }
.nicegui-markdown pre { background: var(--rz-deep); border: 1px solid var(--rz-border); border-radius: 10px; }
.nicegui-markdown pre code { background: transparent; color: var(--rz-text-2); padding: 0; }

/* Rules that must beat Quasar's own !important utilities (text-primary and the like). NiceGUI loads those into its
   last cascade layer, and among !important rules the earliest layer wins, so these go into the first one. */
@layer theme {
  /* Quasar puts .no-outline (outline: 0 !important, in its own layer) on these controls: the ring has to win here */
  .q-btn:focus-visible, .q-checkbox:focus-visible, .q-toggle:focus-visible, .q-radio:focus-visible {
    outline: 2px solid var(--rz-red) !important;
  }
  /* on a red fill the ring is white (a red ring would vanish into the button): inside the edge, so it shows on both looks */
  .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):focus-visible {
    outline: 2px solid #fff !important; outline-offset: -4px !important;
  }
  /* white (Quasar's text-white) cannot be read on the green or the light red of a message */
  .q-notification.bg-positive, .q-notification.bg-negative { color: #111114 !important; }
  .rz-light-only { display: none !important; }
  body.body--light .rz-light-only { display: inline-flex !important; }
  body.body--light .rz-dark-only { display: none !important; }
  .q-btn--flat.text-primary, .q-chip--outline.text-primary { color: var(--rz-text-2) !important; }
  .q-btn--outline.text-primary, .q-btn--outline.text-primary .q-icon { color: var(--rz-link) !important; }
  .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover { background: var(--rz-red-hover) !important; }
  .q-btn-toggle .q-btn.bg-primary:hover { background: var(--rz-red) !important; }
  .q-btn.bg-negative { background: var(--rz-danger-bg) !important; color: var(--rz-danger-text) !important; border: 1px solid var(--rz-danger-border) !important; }
  .q-btn.bg-negative .q-icon { color: var(--rz-danger-text) !important; }
  .q-btn.bg-negative:hover { background: var(--rz-danger-hover) !important; }
  .q-btn--flat.text-negative, .q-btn--outline.text-negative,
  .q-btn--flat.text-negative .q-icon, .q-btn--outline.text-negative .q-icon { color: var(--rz-danger-text) !important; }
  .rz-kind-icon, .rz-ic-dir { color: var(--rz-red-bright) !important; }
  .rz-ic-weight { color: var(--rz-weight-icon) !important; }
  .rz-ic-file { color: var(--rz-file-icon) !important; }
  .rz-ic-muted { color: var(--rz-muted) !important; }
}
'''

# What this app adds to the shared sheet: controls 32 / 36 / 44 px tall, the sunken log well, the status word + icon,
# the audio player (waveform in muted on panel, the played part in accent) and the page layout.
EXTRA_CSS = r'''
.q-btn { min-height: 36px; padding: 0 14px; }
.q-btn.q-btn--dense { min-height: 32px; padding: 0 10px; }
.q-btn.q-btn--round, .q-btn.q-btn--rectangle.q-btn--round { padding: 0; min-width: 32px; min-height: 32px; }
.q-field--outlined.q-field--dense:not(.q-textarea) .q-field__control { min-height: 36px; height: 36px; }
.q-field--outlined.q-field--dense:not(.q-textarea) .q-field__marginal { height: 36px; }
.q-select .q-field__native { min-height: 34px; }
.q-select.q-field--labeled .q-field__native { min-height: 20px; }
.rz-btn-lg { min-height: 44px; padding: 0 22px; }
.q-btn.rz-secondary:not(.q-btn--flat):not(.q-btn--outline) {
  background: var(--rz-surface-2); color: var(--rz-text); border: 1px solid var(--rz-border);
  box-shadow: none;
}
.q-btn.rz-secondary:not(.q-btn--flat):not(.q-btn--outline):hover { background: var(--rz-hover); }
.q-btn.rz-secondary .q-icon { color: var(--rz-muted); }
.rz-page { box-sizing: border-box; min-width: 0; width: 100%; max-width: 1100px; margin: 0 auto; padding: 20px 16px 48px; gap: 16px; }
.rz-card-title { font-size: 15px; font-weight: 600; color: var(--rz-heading); }
.rz-hint { font-size: 12px; color: var(--rz-muted); }
.rz-faint { color: var(--rz-faint); }
.rz-num { font-variant-numeric: tabular-nums; }
.rz-well {
  background: var(--rz-deep); border: 1px solid var(--rz-border); border-radius: 8px; padding: 10px 12px;
  font-family: "Cascadia Code", "Cascadia Mono", Consolas, ui-monospace, monospace; font-size: 12px; line-height: 1.5;
  color: var(--rz-text-2); white-space: pre-wrap; word-break: break-word;
}
.rz-status { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; font-size: 13px; white-space: nowrap; }
.rz-status.ok { color: var(--rz-ok-text); }
.rz-status.warn { color: var(--rz-warn-text); }
.rz-status.danger { color: var(--rz-danger-text); }
.rz-status.info { color: var(--rz-text-2); }
.rz-status.rz-wrap { white-space: normal; overflow-wrap: anywhere; }  /* a status with a whole message */
.rz-metric { min-width: 120px; flex: 1 1 120px; background: var(--rz-surface-2); border: 1px solid var(--rz-border);
  border-radius: 8px; padding: 8px 12px; }
.rz-metric .v { font-size: 16px; font-weight: 600; color: var(--rz-heading); font-variant-numeric: tabular-nums; }
.rz-metric .k { font-size: 12px; color: var(--rz-muted); }
.rz-song-head { display: grid; grid-template-columns: minmax(120px, 2fr) 56px minmax(80px, 3fr) 64px 96px 118px; gap: 12px;
  align-items: center; width: 100%; font-size: 13px; }
.rz-song-head > div { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rz-song-cols { font-size: 12px; color: var(--rz-muted); padding: 0 16px 0 52px; }
.q-expansion-item.rz-song { border: 1px solid var(--rz-border); border-radius: 8px; background: var(--rz-surface); }
.q-expansion-item.rz-song .q-item { min-height: 40px; }
.q-expansion-item.rz-song + .q-expansion-item.rz-song { margin-top: 6px; }
.rz-suggest { border: 1px dashed var(--rz-border-strong); border-radius: 8px; background: var(--rz-surface-2);
  padding: 8px 12px; width: 100%; }
.rz-suggest .rz-suggest-text { font-size: 13px; color: var(--rz-text-2); white-space: pre-wrap; word-break: break-word; }
.rz-song-flags { display: flex; flex-direction: column; gap: 2px; font-size: 12px; line-height: 1.3; }
.rz-song-flags .q-icon { font-size: 15px; }
.rz-step-card { background: var(--rz-surface-2); border: 1px solid var(--rz-border); border-radius: 8px; padding: 10px 12px; width: 100%; }

/* audio player: waveform in muted on panel, the played part in accent, buttons secondary, time in faint */
.rz-player { display: flex; align-items: center; gap: 8px; width: 100%; background: var(--rz-surface);
  border: 1px solid var(--rz-border); border-radius: 8px; padding: 6px 8px; }
.rz-player .rz-wave { position: relative; flex: 1 1 auto; height: 44px; min-width: 120px; cursor: pointer; }
.rz-player canvas { width: 100%; height: 100%; display: block; }
.rz-player .rz-time { color: var(--rz-faint); font-size: 12px; font-variant-numeric: tabular-nums; white-space: nowrap; min-width: 86px; text-align: right; }
.rz-player .q-btn { background: var(--rz-surface-2); border: 1px solid var(--rz-border); color: var(--rz-muted); }
.rz-player .q-btn:hover { color: var(--rz-heading); }
.rz-sample-name { font-size: 12px; color: var(--rz-text-2); min-width: 110px; }
.q-expansion-item .q-item__label { color: var(--rz-text); }
.q-expansion-item__container .q-item { color: var(--rz-text); }
.q-list--bordered { border-color: var(--rz-border); }
.q-item { color: var(--rz-text); }
.q-item--active { color: var(--rz-heading); }
.q-radio__inner--truthy, .q-toggle__inner--truthy { color: var(--rz-red); }
.q-checkbox__inner--truthy { color: var(--rz-red); }

/* a sample as the model sees it: trained parts have the design guide's ok-bg fill and an underline, the rest is muted,
   so the two differ without colour too */
:root { --rz-ok-bg: #143a24; }
body.body--light { --rz-ok-bg: #dcf5e4; }
.rz-sample-text { background: var(--rz-deep); padding: 12px 20px; overflow: auto; white-space: pre-wrap;
  overflow-wrap: anywhere; font-family: "Cascadia Code", "Cascadia Mono", Consolas, ui-monospace, monospace;
  font-size: 13px; line-height: 1.8; }
.rz-trained { background: var(--rz-ok-bg); color: var(--rz-text); text-decoration: underline;
  text-decoration-color: var(--rz-ok); text-decoration-thickness: 2px; text-underline-offset: 3px; }
.rz-untrained { color: var(--rz-muted); }
.rz-sample-text .rz-trained, .rz-sample-text .rz-untrained { display: inline; }
.rz-sample-text .rz-part { display: block; margin-bottom: 8px; padding-left: 8px; border-left: 3px solid var(--rz-ok); }
.q-table tbody td.rz-cell-wrap { white-space: normal; overflow-wrap: anywhere; }
'''


def setup() -> None:
    """Once per process, before the first page: the logo files, the brand colors and the stylesheet."""
    app.add_static_files(STATIC_URL, STATIC)
    app.colors(primary=RED, secondary="#141417", accent=RED_BRIGHT, dark="#0c0c0e", dark_page="#050505",
               positive="#4ade80", negative="#ff5a5f", info="#3F3F46", warning="#fbbf24")
    ui.add_css(CSS + EXTRA_CSS, shared=True)
    ui.add_head_html('<script>document.documentElement.lang = "en"</script>', shared=True)  # for screen readers


def saved_dark() -> bool:
    """Quasar's dark setting for the saved look (True for dark, the default)."""
    return settings.load().theme != "light"


def save_look(light: bool) -> None:
    current = settings.load(strict=True)  # OSError: a locked file must not be replaced by the defaults
    current.theme = "light" if light else "dark"
    settings.save(current)
    app.config.dark = not light  # pages opened from now on start in this look (no flash of the other one)


def button(text: str = "", *, icon: str | None = None, on_click: Callable | None = None, kind: str = "secondary",
           large: bool = False) -> ui.button:
    """A RulZ button. `primary` is the solid accent button (one per view); `secondary` has the panel-2 fill and a
    border hairline; `ghost` is flat. Sentence-case labels."""
    if kind == "primary":
        btn = ui.button(text, icon=icon, on_click=on_click).props("unelevated no-caps")
    elif kind == "ghost":
        btn = ui.button(text, icon=icon, on_click=on_click, color=None).props("flat no-caps").classes("rz-icon-btn")
    else:
        btn = ui.button(text, icon=icon, on_click=on_click, color=None).props("unelevated no-caps").classes("rz-secondary")
    if large:
        btn.classes("rz-btn-lg")
    return btn


def named(dialog: ui.dialog, title: ui.element) -> None:
    """Give a dialog the name a screen reader says when it opens: its title's words."""
    dialog.props(f"aria-labelledby={title.html_id}")


def focus_later(element: ui.element, selector: str = "") -> None:
    """Focus an element (or `selector` inside it) once it is drawn, after the focused control was removed."""
    ui.run_javascript(f"setTimeout(() => {{ if (document.activeElement === document.body) "
                      f"document.querySelector('#{element.html_id}{selector}')?.focus() }}, 200)")


def set_button_kind(btn: ui.button, kind: str) -> None:
    """Switch a button between the primary (solid accent) and the secondary look after it was made."""
    if kind == "primary":
        btn.props("color=primary").classes(remove="rz-secondary")
    else:
        btn.props(remove="color").classes(add="rz-secondary")


# The browser's own "leave this page?" question: Back, a reload or a closed tab would drop unsaved changes without a
# word. `window.rzUnsaved` says whether there are any. A lost connection clears it: after a server restart NiceGUI
# reloads the page by itself, and a question then would keep an unattended page waiting for an answer. The page sets
# it again when it reconnects.
UNSAVED_JS = """(() => {
  if (!window.rzGuard) {
    window.rzGuard = true;
    window.addEventListener("beforeunload", (e) => {
      if (window.rzUnsaved) { e.preventDefault(); e.returnValue = ""; }
    });
    window.socket?.on("disconnect", () => { window.rzUnsaved = false; });
  }
  window.rzUnsaved = %s;
})()"""


def set_unsaved(unsaved: bool) -> None:
    """Whether leaving this page by the browser's own ways asks first. The app's own links ask with `PageLook.leave`."""
    ui.run_javascript(UNSAVED_JS % ("true" if unsaved else "false"))


class PageLook:
    """The look of one browser tab: Quasar's dark mode, plus whoever wants to hear when it changes."""

    def __init__(self) -> None:
        self.dark = ui.dark_mode(saved_dark())
        self._listeners: list[Callable[[bool], None]] = []
        self.leave: Callable | None = None

    @property
    def light(self) -> bool:
        return self.dark.value is False

    @property
    def palette(self) -> dict[str, str]:
        return PALETTE["light" if self.light else "dark"]

    async def go(self, target: str) -> None:
        """Open another page. A page with unsaved changes sets `leave`, which asks first."""
        if self.leave is None or await self.leave():
            ui.navigate.to(target)

    def on_change(self, fn: Callable[[bool], None]) -> None:
        self._listeners.append(fn)

    def set(self, light: bool, save: bool = True) -> None:
        self.dark.set_value(not light)
        for fn in self._listeners:
            fn(light)
        if save:
            try:
                save_look(light)
            except OSError as e:
                ui.notify(f"The look could not be saved: {e}", type="negative", multi_line=True)

    def toggle(self) -> None:
        self.set(not self.light)
