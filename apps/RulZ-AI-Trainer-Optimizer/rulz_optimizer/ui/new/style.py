"""The new look (0.39.0 preview): the RulZ design guide's comfortable density, its left rail and its page size.

The old look's stylesheet (theme.CSS) is shared by every page. This one is added to every page too, because the page
switches looks in place (nothing is reloaded, so a recommendation or an open run stays): every rule is scoped to
body.rz-new, so the old look is exactly what it was while that class is off. The colours are not typed here:
`variables()` reads them from the guide's tokens.json (`ui/design/tokens.json`) and points the app's --rz-* names at
the comfortable-* entries, so every part of the app that styles itself with --rz-* takes the new colours. The rules
below change sizes, radii and the frame.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

TOKENS = Path(__file__).resolve().parent.parent / 'design' / 'tokens.json'
ZOOM_KEY = 'rulz-optimizer.zoom'  # the page size, kept per browser (localStorage), only when not 90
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
    'red-line': 'accent',
    **{f'tint-{tint}-{part}': f'tint-{tint}-{part}'
       for tint in ('blue', 'amber', 'orange', 'violet', 'teal', 'pink', 'neutral') for part in ('bg', 'fg')},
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
/* ---- which look's parts show ---- */
body:not(.rz-new) .rz-new-only { display: none !important; }
body.rz-new .rz-old-only { display: none !important; }
body.rz-new .q-page-container { padding-top: 0 !important; }
/* the panels are scroll containers of their own, which would switch off the sticky columns inside them */
body.rz-new .rz-page .q-tab-panels, body.rz-new .rz-page .q-panel, body.rz-new .rz-page .q-tab-panel { overflow: visible; }
body.rz-new .rz-page .q-tab-panel { padding-top: 0; }

/* ---- type and base ---- */
body.rz-new {
  font-size: 16px; line-height: 24px; color: var(--rz-text);
  font-family: "Segoe UI Variable Text", "Segoe UI", Inter, system-ui, sans-serif;
}
body.rz-new .rz-page { overflow-wrap: anywhere; }  /* long folder paths */
body.rz-new .rz-page .q-btn, body.rz-new .rz-page .rz-set-table:not(.rz-rows-table) { overflow-wrap: normal; }
body.rz-new .rz-page:focus { outline: none; }  /* the target of Skip to the page */
body.rz-new :focus-visible {
  outline: calc(2px / var(--rz-zoom, 1)) solid var(--rz-red); outline-offset: calc(2px / var(--rz-zoom, 1));
}
body.rz-new .text-xs { font-size: 14px; line-height: 20px; }
body.rz-new .text-sm { font-size: 15px; line-height: 22px; }
body.rz-new .text-base { font-size: 16px; line-height: 24px; }
body.rz-new .text-lg { font-size: 22px; line-height: 30px; }
body.rz-new .rulz-mono { font-size: 14px; }
body.rz-new .rz-title { font-size: 20px; line-height: 28px; font-weight: 600; }
body.rz-new .rz-tagline { font-size: 15px; line-height: 22px; }
body.rz-new .rz-dialog-title { font-size: 22px; line-height: 30px; }
body.rz-new .rz-pre { font-size: 14px; }
body.rz-new .rz-stat-value { font-size: 20px; line-height: 28px; }
body.rz-new .rz-stat-sub { font-size: 14px; }
body.rz-new .rz-lucide { flex-shrink: 0; display: block; }
body.rz-new .rz-skip {
  position: fixed; left: 12px; top: -80px; z-index: 7000; padding: 10px 16px; border-radius: 10px;
  background: var(--rz-surface); color: var(--rz-text); border: 1px solid var(--rz-border-strong);
  text-decoration: none; font-weight: 600;
}
body.rz-new .rz-skip:focus { top: 12px; }

/* ---- controls ---- */
body.rz-new .q-btn.rz-primary, body.rz-new .q-btn.rz-secondary, body.rz-new .q-btn.rz-ghost {
  min-height: 48px; padding: 0 18px; border-radius: 12px; font-size: 16px; font-weight: 600;
}
body.rz-new .q-btn.rz-sm { min-height: 40px; padding: 0 14px; border-radius: 10px; font-size: 15px; }
body.rz-new .q-btn.rz-primary .q-icon, body.rz-new .q-btn.rz-secondary .q-icon,
body.rz-new .q-btn.rz-ghost .q-icon { font-size: 20px; }
body.rz-new .q-btn.rz-sm .q-icon { font-size: 18px; }
body.rz-new .q-btn.rz-primary { box-shadow: var(--rz-shadow-glow); }
body.rz-new .q-btn.rz-primary:hover { background: var(--rz-red-hover); }
body.rz-new .q-btn.rz-primary.disabled, body.rz-new .q-btn.rz-primary:disabled {
  box-shadow: none; background: var(--rz-accent-dis-bg); color: var(--rz-accent-dis-fg);
}
body.rz-new .q-btn.rz-secondary { border-color: var(--rz-border-strong); }
body.rz-new .q-btn.q-btn--round.rz-icon-btn {
  width: 48px; height: 48px; min-width: 48px; min-height: 48px; border-radius: 12px;
}
body.rz-new .q-btn.rz-icon-btn .q-icon { font-size: 20px; }
body.rz-new .q-btn { font-size: 16px; }
body.rz-new .q-btn[style*="font-size"] { font-size: 15px !important; }
body.rz-new .q-btn-toggle { border-radius: 12px; }
body.rz-new .q-btn-toggle .q-btn { min-height: 48px; font-size: 16px; padding: 0 16px; }
/* a choice that changes the result: accent border on the soft red. Light or dark changes only the view: inverted.
   In the theme layer, as in theme.py: only there an !important rule beats Quasar's bg-primary. */
@layer theme {
  body.rz-new .q-btn-toggle .q-btn.bg-primary, body.rz-new .q-btn-toggle .q-btn.bg-primary:hover {
    background: var(--rz-red-soft) !important; color: var(--rz-text) !important;
    box-shadow: inset 0 0 0 2px var(--rz-red) !important;
  }
  body.rz-new .q-btn-toggle.rz-theme-toggle .q-btn.bg-primary,
  body.rz-new .q-btn-toggle.rz-theme-toggle .q-btn.bg-primary:hover {
    background: var(--rz-text) !important; color: var(--rz-bg) !important; box-shadow: none !important;
  }
}
body.rz-new .q-slider__text { font-size: 14px; }
body.rz-new .q-field { font-size: 16px; }
body.rz-new .q-field:not(.q-textarea) .q-field__control,
body.rz-new .q-field:not(.q-textarea) .q-field__marginal { min-height: 48px; height: 48px; }
body.rz-new .q-field--auto-height.q-field--labeled .q-field__control,
body.rz-new .q-field--auto-height.q-field--labeled .q-field__marginal { height: auto; min-height: 56px; }
body.rz-new .q-select.q-field--auto-height.q-field--labeled .q-field__control-container { padding-top: 0; }
body.rz-new .q-field--auto-height.q-field--labeled .q-field__native { padding-top: 22px; padding-bottom: 4px; }
/* a field of several lines: room for its label above the first one */
body.rz-new .q-textarea.q-field--labeled .q-field__control-container { padding-top: 24px; }
body.rz-new .q-textarea.q-field--labeled .q-field__native { padding-top: 2px; padding-bottom: 8px; line-height: 24px; }
body.rz-new .q-textarea.q-field--labeled .q-field__control { min-height: 58px; }
body.rz-new .q-textarea.q-field--labeled.q-field--float .q-field__label { top: 16px; transform: translateY(-50%) scale(0.875); }
body.rz-new .q-field--outlined .q-field__control { border-radius: 12px; background: var(--rz-field-bg); }
body.rz-new .q-field--outlined .q-field__control:before { border-color: var(--rz-border-strong); }
body.rz-new .q-field--outlined:hover .q-field__control:before { border-color: var(--rz-muted); }
body.rz-new .q-field--outlined.q-field--focused .q-field__control:after { border-width: 2px; border-color: var(--rz-red); }
body.rz-new .q-field__label { font-size: 16px; }
body.rz-new .q-field.q-field--float .q-field__label { transform: translateY(-40%) scale(0.875); }
body.rz-new .q-field.q-field--dense.q-field--float .q-field__label { transform: translateY(-34%) scale(0.875); }
body.rz-new .q-field.q-field--float .q-field__label { max-width: 112%; }
body.rz-new .q-select__selected-value { line-height: 24px; }
body.rz-new .q-field__bottom { font-size: 14px; }
body.rz-new .q-toggle__label, body.rz-new .q-checkbox__label, body.rz-new .q-radio__label { font-size: 16px; }
body.rz-new .q-menu {
  border-radius: 12px; background: var(--rz-menu-bg); box-shadow: var(--rz-shadow-menu); border-color: var(--rz-border);
}
body.rz-new .q-menu .q-item { min-height: 48px; font-size: 16px; border-radius: 10px; }
body.rz-new .q-tooltip { font-size: 14px; line-height: 20px; border-radius: 10px; padding: 8px 12px; }
body.rz-new .q-expansion-item .q-item { min-height: 48px; font-size: 16px; border-radius: 10px; }
body.rz-new .q-card.rulz-card { border-radius: 16px; padding: 20px 22px; gap: 16px; }
body.rz-new .q-dialog .q-card.rulz-card { border-radius: 16px; box-shadow: var(--rz-shadow); }
body.rz-new .q-dialog__backdrop { backdrop-filter: blur(2px); }
body.rz-new .rz-sec-icon {
  width: 48px; height: 48px; border-radius: 12px; font-size: 24px; display: inline-flex; align-items: center;
  justify-content: center; background: var(--rz-tint-neutral-bg); color: var(--rz-tint-neutral-fg);
}
body.rz-new .rz-sec-icon.rz-tint-blue { background: var(--rz-tint-blue-bg); color: var(--rz-tint-blue-fg); }
body.rz-new .rz-sec-icon.rz-tint-amber { background: var(--rz-tint-amber-bg); color: var(--rz-tint-amber-fg); }
body.rz-new .rz-sec-icon.rz-tint-orange { background: var(--rz-tint-orange-bg); color: var(--rz-tint-orange-fg); }
body.rz-new .rz-sec-icon.rz-tint-violet { background: var(--rz-tint-violet-bg); color: var(--rz-tint-violet-fg); }
body.rz-new .rz-sec-icon.rz-tint-teal { background: var(--rz-tint-teal-bg); color: var(--rz-tint-teal-fg); }
body.rz-new .rz-sec-icon.rz-tint-pink { background: var(--rz-tint-pink-bg); color: var(--rz-tint-pink-fg); }
body.rz-new .rz-sec-icon .rz-lucide { width: 24px; height: 24px; }
body.rz-new .rz-banner { border-radius: 12px; padding: 14px 18px; font-size: 15px; }
body.rz-new .rz-conf { font-size: 14px; line-height: 30px; padding: 0 12px 0 9px; gap: 6px; }
body.rz-new .rz-conf .q-icon { font-size: 16px; }
body.rz-new .rz-set-table { font-size: 16px; }
body.rz-new .rz-set-table th { font-size: 14px; padding: 12px 12px; }
body.rz-new .rz-set-table td { padding: 14px 12px; line-height: 24px; }
body.rz-new .rz-set-table td.src { font-size: 14px; line-height: 20px; }
/* the settings table: a wide card shows five columns, a narrower one puts the value under the name and the sources under
   the reason, a phone stacks them */
body.rz-new .rulz-card:has(.rz-rows-table) { container-type: inline-size; }
body.rz-new .rz-rows-table td { overflow-wrap: anywhere; }
@container (max-width: 1099px) {
  body.rz-new .rz-rows-table, body.rz-new .rz-rows-table tbody { display: block; }
  body.rz-new .rz-rows-table thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  body.rz-new .rz-rows-table tr {
    display: grid; grid-template: "key why conf" auto "val why conf" auto "val src src" 1fr / 220px minmax(0, 1fr) auto;
    gap: 4px 20px; padding: 14px 4px; border-bottom: 1px solid var(--rz-border);
  }
  body.rz-new .rz-rows-table td { padding: 0; border: 0; }
  body.rz-new .rz-rows-table td.key { grid-area: key; white-space: normal; }
  body.rz-new .rz-rows-table td.val { grid-area: val; }
  body.rz-new .rz-rows-table td.why { grid-area: why; }
  body.rz-new .rz-rows-table td.conf { grid-area: conf; }
  body.rz-new .rz-rows-table td.src { grid-area: src; }
}
@container (max-width: 619px) {
  body.rz-new .rz-rows-table tr {
    grid-template: "key conf" auto "val val" auto "why why" auto "src src" auto / minmax(0, 1fr) auto;
  }
}
body.rz-new .rz-probe-grid { gap: 12px; }
body.rz-new .rz-probe-grid img { height: 180px; border-radius: 12px; }
body.rz-new .q-notifications__list--bottom.items-center { align-items: flex-end; padding-right: 16px; }
body.rz-new .q-notification { font-size: 15px; border-radius: 12px; }
body.rz-new .q-linear-progress__track { background: var(--rz-meter-track); }

/* ---- the frame: the rail, the page ---- */
body.rz-new .rz-rail {
  position: fixed; left: 0; top: 0; bottom: 0; width: 256px; z-index: 1000; overflow-y: auto; overflow-x: hidden;
  display: flex; flex-direction: column; gap: 6px; padding: 18px 14px 14px;
  background: var(--rz-rail); border-right: 1px solid var(--rz-border);
}
body.rz-new .rz-page {
  max-width: none !important; margin: 0 0 0 256px !important; padding: 28px 32px 56px !important;
  min-height: 100vh; width: auto !important; align-self: stretch;
}
body.rz-new .rz-brand-row { display: flex; align-items: center; gap: 12px; padding: 2px 6px 16px; cursor: pointer; }
body.rz-new .rz-mark { width: 34px; height: 34px; border-radius: 9px; flex-shrink: 0; object-fit: contain; }
body.rz-new .rz-brand-name { line-height: 1.15; min-width: 0; }
body.rz-new .rz-app {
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
body.rz-new .rz-rail-fill { flex: 1; min-height: 12px; }
body.rz-new .rz-rail-label {
  font-size: 14px; line-height: 20px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  color: var(--rz-faint); padding: 16px 14px 4px;
}
body.rz-new .rz-pins { display: flex; flex-direction: column; gap: 2px; }
body.rz-new .rz-pin {
  display: flex; align-items: center; gap: 10px; min-height: 40px; padding: 0 14px; border-radius: 10px; width: 100%;
  color: var(--rz-muted); font: inherit; font-size: 15px; cursor: pointer; border: 0; background: transparent;
  text-align: left;
}
body.rz-new .rz-pin:hover { background: var(--rz-hover); color: var(--rz-text); }
body.rz-new .rz-pin.rz-current { background: var(--rz-surface-2); color: var(--rz-text); font-weight: 600; }
body.rz-new .rz-pin .rz-lucide { width: 16px; height: 16px; }
body.rz-new .rz-pin-name { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
body.rz-new .rz-run-card {
  background: var(--rz-surface); border: 1px solid var(--rz-border); border-radius: 16px; padding: 12px 14px;
  display: flex; flex-direction: column; gap: 8px; cursor: pointer; text-align: left; font: inherit; color: inherit;
  width: 100%;
}
body.rz-new .rz-run-card:hover { border-color: var(--rz-border-strong); }
body.rz-new .rz-run-title { font-size: 15px; font-weight: 600; color: var(--rz-text); overflow-wrap: anywhere; }
body.rz-new .rz-run-sub { font-size: 14px; color: var(--rz-muted); line-height: 20px; font-variant-numeric: tabular-nums; }
body.rz-new .rz-run-ring {
  display: none; cursor: pointer; border: 0; padding: 2px; background: transparent; border-radius: 9999px;
}
body.rz-new .rz-trainer {
  display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 12px; font-size: 14px;
  line-height: 20px; color: var(--rz-muted); cursor: pointer; border: 0; background: transparent; font-family: inherit;
  text-align: left; width: 100%;
}
body.rz-new .rz-trainer:hover { background: var(--rz-hover); color: var(--rz-text); }
body.rz-new .rz-dot { width: 10px; height: 10px; border-radius: 9999px; flex-shrink: 0; background: var(--rz-faint); }
body.rz-new .rz-dot.rz-ok-dot { background: var(--rz-ok); }
body.rz-new .rz-trainer-name { color: var(--rz-text); font-weight: 600; }
body.rz-new .rz-foot { display: flex; gap: 4px; padding-top: 6px; border-top: 1px solid var(--rz-border); }
body.rz-new .rz-foot .q-btn { min-width: 48px; min-height: 48px; padding: 0; border-radius: 10px; color: var(--rz-muted); }
body.rz-new .rz-foot .q-btn:hover, body.rz-new .rz-foot .q-btn.rz-current { color: var(--rz-text); background: var(--rz-hover); }
body.rz-new .rz-foot .q-btn__content, body.rz-new .rz-topbar .q-btn__content { line-height: 0; }
body.rz-new .rz-topbar { display: none; }
body.rz-new .rz-rail-tip { display: none; }

/* ---- page header, view tabs ---- */
body.rz-new .rz-page-head {
  width: 100%; display: flex; align-items: flex-start; justify-content: space-between; gap: 16px 24px; flex-wrap: wrap;
  margin-bottom: 8px;
}
body.rz-new .rz-head-left { display: flex; flex-direction: column; gap: 6px; min-width: 0; flex: 1 1 360px; }
body.rz-new .rz-page-head .rz-h1 {
  margin: 0; font-size: 34px; line-height: 1.2; font-weight: 700; letter-spacing: -0.02em; color: var(--rz-text);
  font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif; overflow-wrap: anywhere;
}
body.rz-new .rz-page-sub { font-size: 16px; line-height: 24px; color: var(--rz-muted); }
body.rz-new .rz-head-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
body.rz-new .rz-view-tabs {
  align-self: flex-start; display: inline-flex; gap: 10px; flex-wrap: wrap;
}
body.rz-new .rz-view-tab {
  display: inline-flex; align-items: center; gap: 10px; height: 48px; padding: 0 20px; border-radius: 9999px;
  border: 1px solid var(--rz-border); background: var(--rz-surface); color: var(--rz-text-2); font: inherit;
  font-size: 16px; font-weight: 600; cursor: pointer;
}
body.rz-new .rz-view-tab:hover { background: var(--rz-hover); color: var(--rz-text); }
body.rz-new .rz-view-tab.rz-current { background: var(--rz-text); border-color: var(--rz-text); color: var(--rz-bg); }
body.rz-new .rz-count {
  min-width: 26px; height: 24px; padding: 0 8px; border-radius: 9999px; font-size: 14px; font-weight: 600;
  line-height: 24px; text-align: center; background: var(--rz-surface-2); color: var(--rz-text);
  border: 1px solid var(--rz-border-strong);
}
body.rz-new .rz-empty {
  border: 1px dashed var(--rz-border-strong); border-radius: 16px; padding: 40px 32px; display: flex;
  flex-direction: column; gap: 8px; align-items: flex-start; background: transparent;
}
body.rz-new .rz-empty h2 { margin: 0; font-size: 22px; line-height: 30px; font-weight: 600; }
body.rz-new .rz-empty .rz-lucide { width: 32px; height: 32px; color: var(--rz-muted); }
body.rz-new .rz-zoom-row { width: 100%; display: flex; align-items: center; gap: 16px; max-width: 560px; }
body.rz-new .rz-zoom-row .q-slider { flex: 1; }
body.rz-new .rz-zoom-value { min-width: 56px; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
body.rz-new .rz-tiles { display: flex; flex-wrap: wrap; gap: 10px; }
body.rz-new .rz-tile {
  display: inline-flex; align-items: center; gap: 10px; height: 48px; padding: 0 16px; border-radius: 12px;
  border: 1px solid var(--rz-border); background: var(--rz-surface); color: var(--rz-text); font: inherit;
  font-size: 16px; cursor: pointer;
}
body.rz-new .rz-tile:hover { border-color: var(--rz-border-strong); background: var(--rz-hover); }
body.rz-new .rz-tile .rz-lucide { color: var(--rz-muted); }
/* a long text shows its first lines and a More button */
body.rz-new .rz-clamp { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 4; overflow: hidden; }
body.rz-new .q-btn.rz-more { margin: -8px 0 0 -14px; }
/* a tall dialog: its buttons stay in sight while the rest scrolls */
body.rz-new .rz-dialog-foot {
  position: sticky; bottom: -20px; margin-bottom: -20px; padding: 12px 0 20px; background: var(--rz-surface); z-index: 1;
}
body.rz-new .rz-anchor { scroll-margin-top: 24px; }

/* ---- Recommend: the inputs beside the results ---- */
@media (min-width: 1240px) {
  body.rz-new .rz-rec-grid {
    display: grid !important; grid-template-columns: 380px minmax(0, 1fr); gap: 24px; align-items: start;
  }
  body.rz-new .rz-rec-inputs { position: sticky; top: 24px; max-height: calc(100vh / var(--rz-zoom, 1) - 160px); overflow-y: auto; }
  body.rz-new .rz-rec-inputs .q-card.rulz-card { padding: 18px; }
  body.rz-new .rz-rec-inputs .max-w-xl, body.rz-new .rz-rec-inputs .max-w-3xl, body.rz-new .rz-rec-inputs .w-80,
  body.rz-new .rz-rec-inputs .w-60, body.rz-new .rz-rec-inputs .w-40 { max-width: 100%; width: 100%; }
}
@media (min-width: 1240px) and (max-width: 1455px) {
  body.rz-new .rz-rec-grid { grid-template-columns: 340px minmax(0, 1fr); }
}
body.rz-new .rz-rec-go { width: 100%; }
body.rz-new .rz-rec-go .q-btn { width: 100%; }
@media (min-width: 1240px) {  /* the one primary button stays in sight while the steps above it scroll */
  body.rz-new .rz-rec-go { position: sticky; bottom: 0; padding: 12px 0; background: var(--rz-bg); z-index: 1; }
}
body.rz-new .rz-rec-results { min-width: 0; }
body.rz-new .rz-rec-results > .nicegui-column:empty { display: none; }  /* no gap for a part with nothing in it */
body.rz-new .rz-rec-results > .rz-export { order: -1; }
body.rz-new .rz-step-no {
  width: 28px; height: 28px; border-radius: 9999px; display: inline-flex; align-items: center; justify-content: center;
  background: var(--rz-surface-2); color: var(--rz-text); font-weight: 700; font-size: 15px; flex-shrink: 0;
  border: 1px solid var(--rz-border-strong);
}

/* ---- Runs: view tabs and Find runs as a side panel ---- */
body.rz-new .rz-show-overview > .rz-v-samples, body.rz-new .rz-show-overview > .rz-v-fix,
body.rz-new .rz-show-samples > .rz-v-overview, body.rz-new .rz-show-samples > .rz-v-fix,
body.rz-new .rz-show-fix > .rz-v-overview, body.rz-new .rz-show-fix > .rz-v-samples { display: none !important; }
body.rz-new .rz-runs.rz-has-run > .rz-find {
  position: fixed; top: 0; right: 0; bottom: 0; width: min(480px, 100vw); z-index: 3000; overflow-y: auto;
  border-radius: 0; border-width: 0 0 0 1px; box-shadow: var(--rz-shadow); padding: 24px 28px 40px;
  display: none !important;
}
body.rz-new .rz-runs.rz-has-run.rz-find-open > .rz-find { display: flex !important; }
body.rz-new .rz-runs.rz-has-run > .rz-find .max-w-3xl { max-width: 100%; }
body.rz-new .rz-runs:not(.rz-has-run) .rz-find-close { display: none !important; }
body.rz-new .rz-runs:not(.rz-has-run) .rz-run-only { display: none !important; }
/* Your mark in the page header: a segmented control (the picked part inverted, not red: it changes no setting) */
body.rz-new .rz-mark-row {
  display: inline-flex; align-items: center; gap: 4px; padding: 4px; border-radius: 16px; background: var(--rz-surface);
  border: 1px solid var(--rz-border);
}
body.rz-new .rz-mark-row .q-btn.rz-secondary { border-color: transparent; background: transparent; }
body.rz-new .rz-mark-row .q-btn.rz-secondary:hover { background: var(--rz-hover); }
body.rz-new .rz-mark-row .q-btn.rz-secondary.rz-on { background: var(--rz-text); color: var(--rz-bg); }
body.rz-new .rz-mark-row .rz-mark-name { padding: 0 6px 0 12px; font-size: 15px; color: var(--rz-muted); }
body.rz-new .rz-mark-row .q-btn.rz-ghost { padding: 0 10px; }

/* ---- Knowledge: On this page ---- */
@media (min-width: 1456px) {
  body.rz-new .rz-know-grid { display: grid !important; grid-template-columns: minmax(0, 1fr) 260px; gap: 24px; align-items: start; }
  body.rz-new .rz-toc-col { position: sticky; top: 24px; }
}
@media (max-width: 1455px) { body.rz-new .rz-toc-col { display: none !important; } }
body.rz-new .rz-toc { display: flex; flex-direction: column; gap: 2px; padding-left: 12px; border-left: 1px solid var(--rz-border); }
body.rz-new .rz-toc-link {
  font-size: 15px; line-height: 22px; color: var(--rz-muted); text-decoration: none; padding: 6px 10px; border-radius: 8px;
}
body.rz-new .rz-toc-link:hover { color: var(--rz-text); background: var(--rz-hover); }

/* ---- 700 to 1239px: the rail shows icons only ---- */
@media (max-width: 1239px) {
  body.rz-new .rz-rail { width: 72px; padding: 14px 10px; align-items: center; }
  body.rz-new .rz-page { margin-left: 72px !important; padding: 24px 24px 48px !important; }
  body.rz-new .rz-wide-only { display: none !important; }
  body.rz-new .rz-brand-row { padding: 2px 0 14px; }
  body.rz-new .rz-place { width: 52px; justify-content: center; padding: 0; }
  body.rz-new .rz-rail-tip { display: block; }
  body.rz-new .rz-run-card { display: none !important; }
  body.rz-new .rz-run-ring { display: flex; justify-content: center; }
  body.rz-new .rz-trainer { justify-content: center; padding: 10px 0; }
  body.rz-new .rz-foot { flex-direction: column; align-items: center; }
}

/* ---- under 700px: a top bar and the places in a bottom bar ---- */
@media (max-width: 699px) {
  body.rz-new .rz-topbar {
    display: flex; align-items: center; gap: 8px; position: fixed; top: 0; left: 0; right: 0; height: 48px;
    z-index: 1001; padding: 0 6px 0 12px; background: var(--rz-rail); border-bottom: 1px solid var(--rz-border);
  }
  body.rz-new .rz-topbar .rz-mark { width: 28px; height: 28px; }
  body.rz-new .rz-topbar .rz-app { font-size: 17px; flex: 1; }
  body.rz-new .rz-topbar .q-btn { min-width: 44px; min-height: 44px; padding: 0; color: var(--rz-muted); }
  body.rz-new .rz-topbar .rz-run-ring { display: flex; }
  body.rz-new .rz-rail {
    top: auto; bottom: 0; width: 100%; height: 56px; padding: 0 4px; flex-direction: row; align-items: stretch;
    border-right: 0; border-top: 1px solid var(--rz-border); overflow: visible;
  }
  body.rz-new .rz-rail > :not(.rz-places) { display: none !important; }
  body.rz-new .rz-places { flex-direction: row; width: 100%; gap: 0; }
  body.rz-new .rz-place {
    flex: 1; width: auto; height: 56px; flex-direction: column; justify-content: center; gap: 2px; padding: 0;
    border-radius: 0; font-size: 14px; line-height: 18px;
  }
  body.rz-new .rz-place .rz-lucide { width: 22px; height: 22px; }
  body.rz-new .rz-place.rz-current::before { left: 25%; right: 25%; top: 0; bottom: auto; width: auto; height: 3px; }
  body.rz-new .rz-place .rz-place-name { display: block !important; flex: none; font-size: 14px; }
  body.rz-new .rz-rail-tip { display: none; }
  body.rz-new .rz-page { margin-left: 0 !important; padding: 64px 14px 76px !important; }
  body.rz-new .rz-page-head .rz-h1 { font-size: 24px; }
  body.rz-new .rz-mark-row .rz-mark-name { padding: 0 0 0 8px; white-space: nowrap; }
  body.rz-new .rz-mark-row .q-btn.rz-sm { padding: 0 8px; }
  body.rz-new .rz-mark-row .q-btn.rz-sm .q-icon { margin-right: 4px; }
  body.rz-new .rz-set-table:not(.rz-rows-table) { display: block; overflow-x: auto; }
}
'''


def head_html(new: bool) -> str:
    """Script for the page's <head>: the page size from this browser's localStorage, applied only in the new look and
    before the page is drawn, and `rzLook(on)` to switch looks in place."""
    return f'''<script>
(function () {{
  var KEY = '{ZOOM_KEY}', MIN = {ZOOM_MIN}, MAX = {ZOOM_MAX}, STEP = {ZOOM_STEP}, DEF = {ZOOM_DEFAULT};
  var on = {'true' if new else 'false'};
  function clamp(n) {{
    n = Math.round(Number(n) / STEP) * STEP;
    return (n >= MIN && n <= MAX) ? n : DEF;
  }}
  var stored = null;
  try {{ stored = localStorage.getItem(KEY); }} catch (e) {{}}
  var size = clamp(stored === null ? DEF : stored);
  function apply() {{
    var root = document.documentElement;
    root.style.zoom = on ? size / 100 : '';
    if (on) root.style.setProperty('--rz-zoom', String(size / 100)); else root.style.removeProperty('--rz-zoom');
    if (on) root.dataset.density = 'comfortable'; else delete root.dataset.density;
    if (document.body) document.body.classList.toggle('rz-new', on);
  }}
  apply();
  document.addEventListener('DOMContentLoaded', apply);
  function stops(el) {{
    return Array.prototype.filter.call(el.querySelectorAll('button, input, select, textarea, a[href], [tabindex]'),
      function (x) {{ return !x.disabled && x.tabIndex >= 0 && x.getClientRects().length > 0; }});
  }}
  window.rzTrap = function (el) {{  // a side panel: Tab goes round inside it for as long as it is a dialog
    if (!el || el.rzTrapped) return;
    el.rzTrapped = true;
    el.addEventListener('keydown', function (e) {{
      if (e.key !== 'Tab' || el.getAttribute('role') !== 'dialog') return;
      var all = stops(el), first = all[0], last = all[all.length - 1];
      if (!first) return;
      if (e.shiftKey && document.activeElement === first) {{ e.preventDefault(); last.focus(); }}
      else if (!e.shiftKey && document.activeElement === last) {{ e.preventDefault(); first.focus(); }}
    }});
  }};
  window.rzFocusLost = function (el) {{  // the control that had the focus went away: put it on el instead
    setTimeout(function () {{
      var now = document.activeElement;
      if (el && (!now || now === document.body || now.getClientRects().length === 0)) el.focus();
    }}, 400);
  }};
  window.rzLook = function (value) {{ on = !!value; apply(); }};
  window.rzGetZoom = function () {{ return size; }};
  window.rzSetZoom = function (n) {{
    size = clamp(n);
    try {{
      if (size === DEF) localStorage.removeItem(KEY); else localStorage.setItem(KEY, String(size));
    }} catch (e) {{}}
    apply();
    return size;
  }};
}})();
</script>'''
