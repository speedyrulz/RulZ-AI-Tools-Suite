"""The new look (0.12.0 preview): the RulZ design guide's comfortable density, its left rail and its page size.

Only a page in the new look loads this stylesheet, and every rule is scoped to body.rz-new, so the old look is
exactly what it was. The colours are not typed here: `variables()` reads them from the guide's tokens.json
(`ui/design/tokens.json`) and points the app's --rz-* names at the comfortable-* entries, so every part of the app
that styles itself with --rz-* takes the new colours. The rules below change sizes, radii and the frame.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

TOKENS = Path(__file__).resolve().parent.parent / 'design' / 'tokens.json'
ZOOM_KEY = 'rulz-model-library.zoom'  # the page size, kept per browser (localStorage), only when not 90
ZOOM_MIN, ZOOM_MAX, ZOOM_STEP, ZOOM_DEFAULT = 75, 110, 5, 90

# --rz-* name -> the guide's colour token that takes its place in the new look
COLOR_MAP: dict[str, str] = {
    'bg': 'comfortable-bg', 'header-bg': 'comfortable-bg', 'rail': 'comfortable-rail', 'deep': 'comfortable-rail',
    'surface': 'comfortable-panel', 'field-bg': 'comfortable-panel',
    'surface-2': 'comfortable-panel-2', 'menu-bg': 'comfortable-panel-2', 'tooltip-bg': 'comfortable-panel-2',
    'code-bg': 'comfortable-panel-2', 'hover': 'comfortable-hover',
    'border': 'comfortable-border', 'meter-track': 'comfortable-border',
    'border-strong': 'comfortable-border-strong', 'scroll': 'comfortable-border-strong',
    'hover-border': 'comfortable-muted',
    'text': 'comfortable-text', 'heading': 'comfortable-text', 'text-2': 'comfortable-body',
    'muted': 'comfortable-muted', 'label': 'comfortable-muted', 'faint': 'comfortable-faint',
    'red-soft': 'accent-soft', 'red-bright': 'accent-text', 'accent-text': 'accent-text', 'code': 'accent-text',
    'link': 'link', 'ok': 'ok', 'ok-text': 'ok-text', 'ok-bg': 'ok-bg',
    'warn': 'warn', 'warn-text': 'warn-text', 'warn-bg': 'warn-bg',
    'danger': 'danger', 'danger-text': 'danger-text', 'err-text': 'danger-text', 'danger-bg': 'danger-bg',
    'danger-border': 'danger-border', 'danger-hover': 'danger-hover',
    'accent-dis-bg': 'accent-disabled-bg', 'accent-dis-fg': 'accent-disabled-fg',
    'meter': 'chart-1', 'track': 'track',
}
SHADOW_MAP = {'shadow': 'shadow-dialog', 'shadow-menu': 'shadow-menu'}


@lru_cache(maxsize=1)
def tokens() -> dict[str, Any]:
    return json.loads(TOKENS.read_text(encoding='utf-8'))


def _colors() -> dict[str, dict[str, str]]:
    return {t['name']: t['value'] for t in tokens()['color']['tokens']}


def variables(theme: str) -> dict[str, str]:
    """The --rz-* values of the new look for 'dark' or 'light', from tokens.json."""
    colors = _colors()
    out = {name: colors[token][theme] for name, token in COLOR_MAP.items()}
    shadows = {t['name']: t['value'] for t in tokens()['shadow']['tokens']}
    for name, token in SHADOW_MAP.items():
        value = shadows[token]
        out[name] = value[theme] if isinstance(value, dict) else value
    out['shadow-glow'] = shadows['shadow-accent-glow']
    if theme == 'dark':  # the guide: on dark the primary button darkens to 86% accent over the page on hover
        out['red-hover'] = f"color-mix(in srgb, {colors['accent']['dark']} 86%, {colors['comfortable-bg']['dark']})"
    else:
        out['red-hover'] = colors['accent-hover']['light']
    return out


def _block(selector: str, values: dict[str, str]) -> str:
    body = ' '.join(f'--rz-{k}: {v};' for k, v in values.items())
    return f'{selector} {{ {body} }}\n'


def css() -> str:
    """The whole new-look stylesheet."""
    dark, light = variables('dark'), variables('light')
    head = (_block('body.rz-new', dark) + _block('body.rz-new.body--light', light)
            + f"html:has(body.rz-new) {{ background: {dark['bg']}; }}\n"
            + f"html:has(body.rz-new.body--light) {{ background: {light['bg']}; }}\n")
    return head + RULES


RULES = r'''
/* ---- type and base ---- */
body.rz-new {
  font-size: 16px; line-height: 24px; color: var(--rz-text);
  font-family: "Segoe UI Variable Text", "Segoe UI", Inter, system-ui, sans-serif;
}
body.rz-new .nicegui-content { padding: 0; gap: 0; }
body.rz-new :focus-visible {
  outline: calc(2px / var(--rz-zoom, 1)) solid var(--rz-red); outline-offset: calc(2px / var(--rz-zoom, 1));
}
body.rz-new .text-xs { font-size: 14px; line-height: 20px; }
body.rz-new .text-sm { font-size: 15px; line-height: 22px; }
body.rz-new .text-base { font-size: 16px; line-height: 24px; }
body.rz-new .text-lg { font-size: 22px; line-height: 30px; }
body.rz-new .rulz-mono { font-size: 14px; }
body.rz-new .rz-title { font-size: 20px; line-height: 28px; font-weight: 600; }
body.rz-new .q-dialog .text-lg.font-semibold { font-size: 22px; line-height: 30px; }
body.rz-new .rz-meta-key, body.rz-new .rz-meta-val { font-size: 14px; }
body.rz-new .rz-lucide { flex-shrink: 0; display: block; }
body.rz-new .rz-skip {
  position: fixed; left: 12px; top: -80px; z-index: 7000; padding: 10px 16px; border-radius: 10px;
  background: var(--rz-surface); color: var(--rz-text); border: 1px solid var(--rz-border-strong);
  text-decoration: none; font-weight: 600;
}
body.rz-new .rz-skip:focus { top: 12px; }

/* ---- controls ---- */
body.rz-new .q-btn {
  min-height: 48px; border-radius: 12px; font-size: 16px; font-weight: 600; padding: 0 18px; line-height: 24px;
}
body.rz-new .q-btn.q-btn--dense { min-height: 40px; border-radius: 10px; font-size: 15px; padding: 0 14px; }
/* Quasar's size= prop writes a small font size on the button itself: nothing is smaller than 15px here */
body.rz-new .q-btn[style*="font-size"] { font-size: 15px !important; }
body.rz-new .q-btn.q-btn--round { padding: 0; min-width: 48px; border-radius: 12px; }
body.rz-new .q-btn.q-btn--round.q-btn--dense { min-width: 40px; border-radius: 10px; }
body.rz-new .q-btn .q-icon { font-size: 20px; }
body.rz-new .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline) { box-shadow: var(--rz-shadow-glow); }
body.rz-new .q-btn.bg-primary.disabled, body.rz-new .q-btn.bg-primary:disabled {
  box-shadow: none; opacity: 1 !important; background: var(--rz-accent-dis-bg) !important;
  color: var(--rz-accent-dis-fg) !important;
}
body.rz-new .q-btn--outline:before { border-color: var(--rz-border-strong); }
body.rz-new .q-btn--outline { background: var(--rz-surface-2); }
body.rz-new .q-btn--outline:hover { background: var(--rz-hover); }
body.rz-new .q-btn.rz-icon-btn { color: var(--rz-muted); }
body.rz-new .q-btn.rz-icon-btn:hover { color: var(--rz-text); }
@layer theme {
  body.rz-new .q-btn.bg-primary:not(.q-btn--flat):not(.q-btn--outline):hover {
    background: var(--rz-red-hover) !important;
  }
  body.rz-new .q-btn--outline.text-primary, body.rz-new .q-btn--outline.text-primary .q-icon {
    color: var(--rz-text) !important;
  }
}
body.rz-new .q-field { font-size: 16px; }
body.rz-new .q-field:not(.q-textarea) .q-field__control,
body.rz-new .q-field:not(.q-textarea) .q-field__marginal { min-height: 48px; height: 48px; }
body.rz-new .q-field--outlined .q-field__control { border-radius: 12px; background: var(--rz-field-bg); }
body.rz-new .q-field--outlined .q-field__control:before { border-color: var(--rz-border-strong); }
body.rz-new .q-field--outlined:hover .q-field__control:before { border-color: var(--rz-muted); }
body.rz-new .q-field--outlined.q-field--focused .q-field__control:after { border-width: 2px; border-color: var(--rz-red); }
body.rz-new .q-field__label { font-size: 16px; }
/* a floated label is drawn at 7/8 size: 14px, the smallest text the guide allows */
body.rz-new .q-field.q-field--float .q-field__label { transform: translateY(-40%) scale(0.875); }
body.rz-new .q-field.q-field--dense.q-field--float .q-field__label { transform: translateY(-34%) scale(0.875); }
body.rz-new .q-field__bottom { font-size: 14px; }
body.rz-new .q-toggle__label, body.rz-new .q-checkbox__label, body.rz-new .q-radio__label { font-size: 16px; }
body.rz-new .q-btn-group, body.rz-new .q-btn-toggle { border-radius: 12px; }
body.rz-new .q-menu {
  border-radius: 12px; background: var(--rz-menu-bg); box-shadow: var(--rz-shadow-menu);
  border-color: var(--rz-border);
}
body.rz-new .q-menu .q-item { min-height: 48px; font-size: 16px; border-radius: 10px; }
body.rz-new .q-tooltip { font-size: 14px; line-height: 20px; border-radius: 10px; padding: 8px 12px; }
body.rz-new .q-card.rulz-card { border-radius: 16px; }
body.rz-new .q-card.rulz-card.rz-subcard { border-radius: 12px; }
body.rz-new .q-dialog .q-card.rulz-card { border-radius: 16px; box-shadow: var(--rz-shadow); }
body.rz-new .q-dialog__backdrop { backdrop-filter: blur(2px); }
body.rz-new .rz-chip {
  height: 40px; padding: 0 14px; border-radius: 9999px; font-size: 15px; gap: 8px;
  background: var(--rz-surface); border-color: var(--rz-border-strong);
}
body.rz-new .rz-chip.rz-on { background: var(--rz-red-soft); border-color: var(--rz-red); }
body.rz-new .rz-badge { font-size: 14px; line-height: 24px; padding: 0 10px; border-radius: 9999px; font-weight: 600; }
body.rz-new .q-badge { font-size: 14px; line-height: 20px; padding: 2px 8px; border-radius: 9999px; }
body.rz-new .rz-sec-icon { width: 48px; height: 48px; border-radius: 12px; font-size: 24px; }
body.rz-new .rz-banner { border-radius: 12px; padding: 14px 18px; font-size: 15px; }
body.rz-new .q-table__card { border-radius: 16px; }
body.rz-new .q-table thead tr th {
  font-size: 14px; text-transform: none; letter-spacing: 0; font-weight: 600; height: 48px;
}
body.rz-new .q-table tbody td { height: 52px; font-size: 15px; }
body.rz-new .q-table__bottom { font-size: 14px; min-height: 52px; }
body.rz-new .q-linear-progress__track { background: var(--rz-meter-track); }
body.rz-new .q-notifications__list--bottom.items-center { align-items: flex-end; padding-right: 16px; }
body.rz-new .q-notification { font-size: 15px; border-radius: 12px; }

/* ---- the frame: the rail, the page ---- */
body.rz-new .rz-rail {
  position: fixed; left: 0; top: 0; bottom: 0; width: 256px; z-index: 1000; overflow-y: auto;
  display: flex; flex-direction: column; gap: 6px; padding: 18px 14px 14px;
  background: var(--rz-rail); border-right: 1px solid var(--rz-border);
}
body.rz-new .rz-main { margin-left: 256px; padding: 28px 32px 56px; min-height: 100vh; min-width: 0; }
body.rz-new .rz-brand-row { display: flex; align-items: center; gap: 12px; padding: 2px 6px 16px; }
body.rz-new .rz-mark {
  width: 34px; height: 34px; border-radius: 9px; flex-shrink: 0; display: inline-flex; align-items: center;
  justify-content: center; background: var(--rz-red); color: #fff; font-weight: 700; font-size: 18px;
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}
body.rz-new img.rz-mark { background: none; object-fit: contain; }
body.rz-new .rz-brand-name { line-height: 1.15; min-width: 0; }
body.rz-new .rz-brand-name .rz-app {
  font-size: 18px; font-weight: 600; color: var(--rz-text); white-space: nowrap;
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}
body.rz-new .rz-places { display: flex; flex-direction: column; gap: 4px; }
body.rz-new .rz-place {
  position: relative; display: flex; align-items: center; gap: 14px; height: 52px; padding: 0 14px;
  border-radius: 12px; color: var(--rz-muted); font-size: 17px; line-height: 24px; cursor: pointer;
  background: transparent; border: 0; width: 100%; text-align: left; font-family: inherit;
}
body.rz-new .rz-place:hover { background: var(--rz-hover); color: var(--rz-text); }
body.rz-new .rz-place.rz-current { background: var(--rz-surface-2); color: var(--rz-text); font-weight: 600; }
body.rz-new .rz-place.rz-current::before {
  content: ''; position: absolute; left: 0; top: 12px; bottom: 12px; width: 3px; border-radius: 3px;
  background: var(--rz-red);
}
body.rz-new .rz-place .rz-lucide { width: 24px; height: 24px; }
body.rz-new .rz-place-name { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
body.rz-new .rz-count {
  min-width: 26px; height: 24px; padding: 0 8px; border-radius: 9999px; font-size: 14px; font-weight: 600;
  line-height: 24px; text-align: center; background: var(--rz-surface-2); color: var(--rz-text);
  border: 1px solid var(--rz-border-strong);
}
body.rz-new .rz-count.rz-danger { background: var(--rz-danger-bg); color: var(--rz-danger-text); border-color: var(--rz-danger-border); }
body.rz-new .rz-rail-fill { flex: 1; min-height: 12px; }
body.rz-new .rz-run-card {
  background: var(--rz-surface); border: 1px solid var(--rz-border); border-radius: 16px; padding: 12px 14px;
  display: flex; flex-direction: column; gap: 8px;
}
body.rz-new .rz-run-card .rz-run-title {
  font-size: 15px; font-weight: 600; color: var(--rz-text); cursor: pointer; overflow-wrap: anywhere;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}
body.rz-new .rz-run-card .rz-run-sub { font-size: 14px; color: var(--rz-muted); line-height: 20px; }
body.rz-new .rz-run-card .q-btn { min-height: 40px; padding: 0 12px; font-size: 15px; border-radius: 10px; }
body.rz-new .rz-run-ring { display: none; }
body.rz-new .rz-run-ring, body.rz-new .rz-top-ring {
  background: none; border: 0; padding: 2px; color: inherit; cursor: pointer; border-radius: 50%;
}
body.rz-new .rz-run-menu { padding: 14px 16px; min-width: 240px; max-width: min(340px, 90vw); }
body.rz-new .rz-run-menu .q-btn { min-height: 40px; padding: 0 12px; }
body.rz-new .rz-meters { display: flex; flex-direction: column; gap: 10px; padding: 6px 6px 4px; }
body.rz-new .rz-meter-row { display: flex; justify-content: space-between; gap: 8px; font-size: 14px; line-height: 20px; }
body.rz-new .rz-meter-row .rz-meter-name { color: var(--rz-text); font-weight: 600; }
body.rz-new .rz-meter-row .rz-meter-free { color: var(--rz-muted); white-space: nowrap; }
body.rz-new .rz-meter-bar { height: 6px; border-radius: 9999px; background: var(--rz-meter-track); overflow: hidden; margin-top: 4px; }
body.rz-new .rz-meter-bar > div { height: 100%; border-radius: 9999px; background: var(--rz-meter); }
body.rz-new .rz-meter-bar.rz-low > div { background: var(--rz-warn); }
body.rz-new .rz-rail-search { position: relative; }
body.rz-new .rz-rail-search .q-field__control { background: var(--rz-surface); }
body.rz-new .rz-kbd {
  font-size: 13px; line-height: 22px; padding: 0 6px; border-radius: 6px; color: var(--rz-muted);
  background: var(--rz-surface-2); border: 1px solid var(--rz-border); white-space: nowrap;
}
body.rz-new .rz-foot { display: flex; gap: 4px; padding-top: 6px; border-top: 1px solid var(--rz-border); }
body.rz-new .rz-foot .q-btn { min-width: 48px; min-height: 48px; padding: 0; border-radius: 10px; color: var(--rz-muted); }
body.rz-new .rz-foot .q-btn:hover, body.rz-new .rz-foot .q-btn.rz-current { color: var(--rz-text); background: var(--rz-hover); }
body.rz-new .rz-topbar { display: none; }
body.rz-new .rz-rail-tip { display: none; }

/* ---- page header, view tabs ---- */
body.rz-new .rz-page-head {
  width: 100%; display: flex; align-items: flex-start; justify-content: space-between; gap: 16px 24px; flex-wrap: wrap;
  margin-bottom: 20px;
}
body.rz-new .rz-page-head h1 {
  margin: 0; font-size: 34px; line-height: 1.2; font-weight: 700; letter-spacing: -0.02em; color: var(--rz-text);
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}
body.rz-new .rz-page-sub { font-size: 16px; line-height: 24px; color: var(--rz-muted); margin-top: 6px; }
body.rz-new .rz-head-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
body.rz-new .rz-view-tabs {
  align-self: flex-start; display: inline-flex; gap: 4px; padding: 4px; border-radius: 14px; background: var(--rz-surface);
  border: 1px solid var(--rz-border); margin-bottom: 20px; flex-wrap: wrap;
}
body.rz-new .rz-view-tab {
  display: inline-flex; align-items: center; gap: 10px; height: 44px; padding: 0 16px; border-radius: 10px;
  border: 0; background: transparent; color: var(--rz-muted); font: inherit; font-size: 16px; cursor: pointer;
}
body.rz-new .rz-view-tab:hover { background: var(--rz-hover); color: var(--rz-text); }
body.rz-new .rz-view-tab.rz-current { background: var(--rz-surface-2); color: var(--rz-text); font-weight: 600; }
body.rz-new .rz-notices { display: flex; flex-direction: column; gap: 10px; }
body.rz-new .rz-notices:not(:empty) { margin-bottom: 16px; }
body.rz-new .rz-result:not(.hidden) { margin-bottom: 16px; }
body.rz-new .rz-panels { background: transparent; }
body.rz-new .rz-panels > .q-panel > div > .q-tab-panel { padding: 0; }

/* ---- Library: the detail panel beside the table ---- */
body.rz-new .rz-lib-grid { display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 20px; align-items: start; }
body.rz-new .rz-lib-grid > * { grid-column: auto; }
body.rz-new .rz-detail {
  position: sticky; top: 16px; max-height: calc(100vh / var(--rz-zoom, 1) - 32px); overflow-y: auto; padding: 20px;
}
body.rz-new .rz-detail-close { display: none; }
/* the old look's widths are for 14px text: the name column wraps, the rest stays on one line */
body.rz-new .rulz-table:not(.rz-lib-table) tbody td:first-child { min-width: 0; max-width: none; width: 44px; }
body.rz-new .rulz-table:not(.rz-lib-table) tbody td:nth-child(2) {
  white-space: normal; overflow-wrap: anywhere; min-width: 200px; max-width: 320px;
}
body.rz-new .rulz-table:not(.rz-lib-table) tbody td:nth-child(5),
body.rz-new .rulz-table:not(.rz-lib-table) tbody td:nth-child(7) { white-space: nowrap; }
body.rz-new .rulz-table:not(.rz-lib-table) tbody td:nth-child(4) {
  white-space: normal; overflow-wrap: anywhere; max-width: 200px;
}
/* the Library table: the checkbox, then the columns by name */
body.rz-new .rz-lib-table tbody td:first-child { min-width: 0; max-width: none; width: 48px; }
body.rz-new .rz-lib-table thead th:first-child, body.rz-new .rz-lib-table tbody td:first-child {
  padding-left: 4px; padding-right: 0;
}
body.rz-new .rulz-table.rz-lib-table tbody td.rz-col-fav { width: 44px; }
body.rz-new .rulz-table.rz-lib-table tbody td.rz-col-name {
  white-space: normal; overflow-wrap: anywhere; min-width: 200px; max-width: 320px;
}
body.rz-new .rulz-table.rz-lib-table tbody td.rz-col-size,
body.rz-new .rulz-table.rz-lib-table tbody td.rz-col-root_label,
body.rz-new .rulz-table.rz-lib-table tbody td.rz-col-hash_display { white-space: nowrap; }
body.rz-new .rulz-table.rz-lib-table tbody td.rz-col-base_model {
  white-space: normal; overflow-wrap: anywhere; max-width: 200px;
}
/* a box that is easy to press: 40px to aim at, 22px drawn */
body.rz-new .rz-lib-table .q-checkbox--dense .q-checkbox__inner { width: 40px; min-width: 40px; height: 40px; }
body.rz-new .rz-lib-table .q-checkbox--dense .q-checkbox__bg {
  left: 9px; top: 9px; width: 22px; height: 22px; border-radius: 6px;
}
@media (max-width: 1455px) {
  body.rz-new .rz-lib-grid { grid-template-columns: minmax(0, 1fr) 340px; }
}

/* ---- Help: a side panel over the page ---- */
body.rz-new .rz-help {
  position: fixed; top: 0; right: 0; bottom: 0; width: min(480px, 100vw); z-index: 3000; overflow-y: auto;
  background: var(--rz-surface); border-left: 1px solid var(--rz-border); box-shadow: var(--rz-shadow);
  padding: 24px 28px 40px;
}
body.rz-new .rz-help h2 {
  margin: 0; font-size: 24px; line-height: 1.3; font-weight: 600;
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}
body.rz-new .rz-help h3 { margin: 22px 0 6px; font-size: 18px; line-height: 26px; font-weight: 600; }
body.rz-new .rz-help p, body.rz-new .rz-help li { font-size: 16px; line-height: 1.7; color: var(--rz-text-2); margin: 0 0 8px; }
body.rz-new .rz-help ul { padding-left: 20px; margin: 0; }

/* ---- Settings: the section tiles ---- */
body.rz-new .rz-set-tiles {
  width: 100%; max-width: 920px; display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px;
  margin-bottom: 24px;
}
body.rz-new .rz-set-tile {
  display: flex; align-items: center; gap: 12px; min-height: 58px; padding: 8px 14px; border-radius: 12px;
  background: var(--rz-surface); border: 1px solid var(--rz-border); color: var(--rz-text); font: inherit;
  font-size: 16px; font-weight: 600; cursor: pointer; text-align: left;
}
body.rz-new .rz-set-tile:hover { background: var(--rz-hover); border-color: var(--rz-border-strong); }
body.rz-new .rz-settings .q-card.rulz-card { padding: 24px; gap: 16px; scroll-margin-top: 16px; }
body.rz-new .rz-zoom-row { width: 100%; display: flex; align-items: center; gap: 16px; max-width: 560px; }
body.rz-new .nicegui-row:has(> .rz-sec-icon) { flex-wrap: nowrap; }
body.rz-new .rz-zoom-row .q-slider { flex: 1; }
body.rz-new .rz-zoom-value { min-width: 56px; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }

body.rz-new .rz-search-btn { display: none !important; }

/* ---- 700 to 1239px: the rail shows icons only ---- */
@media (max-width: 1239px) {
  body.rz-new .rz-rail { width: 72px; padding: 14px 10px; align-items: center; }
  body.rz-new .rz-main { margin-left: 72px; padding: 24px 24px 48px; }
  body.rz-new .rz-wide-only { display: none !important; }
  body.rz-new .rz-brand-row { padding: 2px 0 14px; }
  body.rz-new .rz-place { width: 52px; justify-content: center; padding: 0; }
  body.rz-new .rz-place .rz-count {
    position: absolute; top: 4px; right: 2px; min-width: 20px; height: 20px; line-height: 18px; padding: 0 5px;
    font-size: 12px;
  }
  body.rz-new .rz-rail-tip { display: block; }
  body.rz-new .rz-run-card { display: none !important; }
  body.rz-new .rz-run-ring { display: flex; justify-content: center; }
  body.rz-new .rz-foot { flex-direction: column; align-items: center; }
  body.rz-new .rz-search-btn { display: inline-flex !important; }
  body.rz-new .rz-lib-grid { grid-template-columns: minmax(0, 1fr); }
  body.rz-new .rz-detail {
    position: fixed; top: 0; right: 0; bottom: 0; width: min(440px, 100vw); max-height: none; z-index: 2500;
    border-radius: 16px 0 0 16px; box-shadow: var(--rz-shadow); transform: translateX(110%);
    transition: transform .18s ease-out;
  }
  body.rz-new .rz-detail.rz-open { transform: none; }
  body.rz-new .rz-detail-close { display: inline-flex; }
}
/* the search box opens next to the rail (the Search button or Ctrl+K) */
@media (min-width: 700px) and (max-width: 1239px) {
  body.rz-new.rz-search-open .rz-rail-search {
    display: block !important; position: fixed; left: 72px; bottom: 14px; width: 340px; z-index: 1002;
    padding: 10px 12px; background: var(--rz-rail); border: 1px solid var(--rz-border); border-radius: 0 12px 12px 0;
    box-shadow: var(--rz-shadow);
  }
}

/* ---- under 700px: a top bar and the places in a bottom bar ---- */
@media (max-width: 699px) {
  body.rz-new .rz-pick-bar { bottom: 64px; }  /* above the bar of places */
  body.rz-new .rz-topbar {
    display: flex; align-items: center; gap: 8px; position: fixed; top: 0; left: 0; right: 0; height: 48px;
    z-index: 1001; padding: 0 6px 0 12px; background: var(--rz-rail); border-bottom: 1px solid var(--rz-border);
  }
  body.rz-new .rz-topbar .rz-mark { width: 28px; height: 28px; font-size: 15px; }
  body.rz-new .rz-topbar .rz-app { font-size: 17px; font-weight: 600; flex: 1; white-space: nowrap; }
  body.rz-new .rz-topbar .q-btn { min-width: 44px; min-height: 44px; padding: 0; color: var(--rz-muted); }
  body.rz-new .rz-rail {
    top: auto; bottom: 0; width: 100%; height: 56px; padding: 0 4px; flex-direction: row; align-items: stretch;
    border-right: 0; border-top: 1px solid var(--rz-border); overflow: visible;
  }
  body.rz-new .rz-rail > :not(.rz-places):not(.rz-rail-search) { display: none !important; }
  body.rz-new .rz-places { flex-direction: row; width: 100%; gap: 0; }
  body.rz-new .rz-place {
    flex: 1; width: auto; height: 56px; flex-direction: column; justify-content: center; gap: 2px; padding: 0;
    border-radius: 0; font-size: 14px; line-height: 18px;
  }
  body.rz-new .rz-place .rz-lucide { width: 22px; height: 22px; }
  body.rz-new .rz-place.rz-current::before { left: 25%; right: 25%; top: 0; bottom: auto; width: auto; height: 3px; }
  body.rz-new .rz-place .rz-place-name { display: block !important; flex: none; font-size: 14px; }
  body.rz-new .rz-place .rz-count { top: 2px; right: calc(50% - 26px); }
  body.rz-new .rz-rail-tip { display: none; }
  body.rz-new .rz-rail-search {
    display: none; position: fixed; top: 48px; left: 0; right: 0; padding: 8px 12px; background: var(--rz-rail);
    border-bottom: 1px solid var(--rz-border);
  }
  body.rz-new.rz-search-open .rz-rail-search { display: block !important; }
  body.rz-new .rz-rail-search .rz-kbd { display: none; }
  body.rz-new .rz-main { max-width: 100%; margin-left: 0; padding: 64px 14px 76px; }
  body.rz-new.rz-search-open .rz-main { padding-top: 128px; }
  body.rz-new .rz-page-head h1 { font-size: 28px; }
  body.rz-new .rz-detail { width: 100vw; border-radius: 0; }
}
'''


def head_html() -> str:
    """Script for the page's <head>: the page size from this browser's localStorage, before the page is drawn, and
    Ctrl+K to the search box."""
    return f'''<script>
(function () {{
  var KEY = '{ZOOM_KEY}', MIN = {ZOOM_MIN}, MAX = {ZOOM_MAX}, STEP = {ZOOM_STEP}, DEF = {ZOOM_DEFAULT};
  function clamp(n) {{
    n = Math.round(Number(n) / STEP) * STEP;
    return (n >= MIN && n <= MAX) ? n : DEF;
  }}
  function apply(n) {{
    var root = document.documentElement;
    root.style.zoom = n / 100;
    root.style.setProperty('--rz-zoom', String(n / 100));
  }}
  var stored = null;
  try {{ stored = localStorage.getItem(KEY); }} catch (e) {{}}
  var size = clamp(stored === null ? DEF : stored);
  apply(size);
  document.documentElement.dataset.density = 'comfortable';
  window.rzGetZoom = function () {{ return size; }};
  window.rzSetZoom = function (n) {{
    size = clamp(n);
    try {{
      if (size === DEF) localStorage.removeItem(KEY); else localStorage.setItem(KEY, String(size));
    }} catch (e) {{}}
    apply(size);
    return size;
  }};
  document.addEventListener('keydown', function (e) {{
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === 'k' || e.key === 'K')) {{
      var box = document.querySelector('.rz-rail-search input');
      if (box) {{
        e.preventDefault();
        document.body.classList.add('rz-search-open');
        box.focus();
        box.select();
      }}
    }}
  }});
}})();
</script>'''
