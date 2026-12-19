"""The RulZ AI Tools look for this app: dark (default) and light, applied live.

Every value comes from the design guide's ``design/tokens.json``, read once when this module is
imported: colours, type styles, sizes, radii, spacing and the glow shadow. No colour is typed in
Python. Code asks the active palette (``colour(token)``) when it paints or styles, so
``apply(app, mode)`` restyles everything that is open. Sizes in the guide are pixels; Qt text
uses points at 0.75 (14 px = 10.5 pt).

Two looks (the guide's "Which look to use"): the compact look of 0.1, and the new comfortable
look, a preview until it becomes the default. ``set_look(new, page)`` points the plain names
(``bg``, ``control-md``, ``body`` ...) at the ``comfortable-*`` values, as the guide's
``data-density="comfortable"`` does, and scales every size by the page size (75% to 110%, 90%
until the user chooses another). Code keeps asking for the plain names; ``restyle(root)`` then
lays out and repaints what is open.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from string import Template

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QGuiApplication,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QGraphicsDropShadowEffect, QGridLayout, QLayout, QWidget

HERE = Path(__file__).resolve().parent
TOKENS_PATH = HERE / "design" / "tokens.json"
ASSETS = HERE / "assets"

DARK = "dark"
LIGHT = "light"
MODES = (DARK, LIGHT)
PX_TO_PT = 0.75

# Disabled states from the guide: 45% opacity, 40% for icon buttons and switches.
DISABLED_OPACITY = 0.45
DISABLED_OPACITY_ICON = 0.40


# -- the token table ------------------------------------------------------------------------
def _load_tokens() -> dict:
    with open(TOKENS_PATH, encoding="utf-8") as handle:
        return json.load(handle)


TOKENS = _load_tokens()


def _px(text: str) -> float:
    return float(str(text).strip().removesuffix("px"))


# name -> {"dark": value, "light": value}, values as written in the guide.
COLOR_TOKENS: dict[str, dict[str, str]] = {t["name"]: t["value"] for t in TOKENS["color"]["tokens"]}
RADIUS: dict[str, int] = {t["name"]: int(_px(t["value"])) for t in TOKENS["radius"]["tokens"]}
SIZE: dict[str, int] = {t["name"]: int(_px(t["value"])) for t in TOKENS["size"]["tokens"]}
SPACE: dict[str, float] = {t["name"]: _px(t["value"]) for t in TOKENS["spacing"]["tokens"]}
FAMILIES: dict[str, str] = TOKENS["type"]["families"]
TYPE_STYLES: dict[str, dict] = {
    style["name"]: {**style, "family": style.get("family", group["family"])}
    for group in TOKENS["type"]["groups"]
    for style in group["styles"]
}
SHADOWS: dict = {t["name"]: t["value"] for t in TOKENS["shadow"]["tokens"]}

CONTROL_SM, CONTROL_MD, CONTROL_LG = SIZE["control-sm"], SIZE["control-md"], SIZE["control-lg"]
TOPBAR_HEIGHT = SIZE["topbar"]
ICON_MD, ICON_SM, ICON_LG = SIZE["icon-md"], SIZE["icon-sm"], SIZE["icon-lg"]
RADIUS_SM, RADIUS_MD, RADIUS_LG = RADIUS["radius-sm"], RADIUS["radius-md"], RADIUS["radius-lg"]
RADIUS_XL, RADIUS_FULL = RADIUS["radius-xl"], RADIUS["radius-full"]
RADIUS_2XL = RADIUS["radius-2xl"]


def pt(px: float) -> float:
    return px * PX_TO_PT


# -- the two looks and the page size --------------------------------------------------------
# The guide's values as read, kept so a switch can always start from them.
_BASE_SIZE = dict(SIZE)
_BASE_RADIUS = dict(RADIUS)
_BASE_SPACE = dict(SPACE)
_BASE_TYPE = {name: dict(spec) for name, spec in TYPE_STYLES.items()}

# The compact style each plain type name becomes in the new look. Nothing is under 14 px there.
NEW_TYPE = {
    "page-title": "comfortable-section-title",
    "dialog-title": "comfortable-dialog-title",
    "md-h2": "comfortable-label",
    "card-title": "comfortable-label",
    "eyebrow": "comfortable-caption",
    "brand-label": "comfortable-brand-label",
    "body": "comfortable-body",
    "readme": "comfortable-readme",
    "ui": "comfortable-body",
    "button": "comfortable-button",
    "caption": "comfortable-caption",
    "badge": "comfortable-badge",
    "code": "comfortable-code",
    "kbd": "comfortable-kbd",
}

# The guide's page-size rule: a slider from 75% to 110% in 5% steps, 90% until chosen.
PAGE_MIN, PAGE_MAX, PAGE_STEP, PAGE_DEFAULT = 75, 110, 5, 90

NEW_LOOK = False  # True while the new (comfortable) look is in use
PAGE = PAGE_DEFAULT  # the new look's page size, in percent
SCALE = 1.0  # what every size is multiplied by: 1 in the old look, the page size in the new


def clean_page_size(value) -> int:
    """A page size the slider can show: a whole 5% step from 75 to 110 (90 for anything else)."""
    try:
        number = int(round(float(value) / PAGE_STEP)) * PAGE_STEP
    except (TypeError, ValueError, OverflowError):
        return PAGE_DEFAULT
    return min(PAGE_MAX, max(PAGE_MIN, number))


def px(value: float) -> int:
    """A size in guide pixels at the page size in use (unchanged in the old look)."""
    return round(value * SCALE)


def pick(old: float, new: float) -> int:
    """``old`` in the old look; ``new`` (guide pixels at 100%) at the page size in the new one."""
    return round(old) if not NEW_LOOK else round(new * SCALE)


def icon_size(old: int) -> int:
    """The icon size of the new look for one of the old look's (12 -> 16, 16 -> 20, 24 -> 24)."""
    if not NEW_LOOK:
        return old
    new = {12: 16, 14: 16, 16: 20, 20: 24, 24: 24}.get(old, old)
    return round(new * SCALE)


def set_look(new: bool, page: int | None = None) -> None:
    """Use the old or the new look, the new one at ``page`` percent. Call ``apply`` and
    ``restyle`` afterwards to show it in what is open."""
    global NEW_LOOK, PAGE, SCALE
    global CONTROL_SM, CONTROL_MD, CONTROL_LG, TOPBAR_HEIGHT, ICON_MD, ICON_SM, ICON_LG
    global RADIUS_SM, RADIUS_MD, RADIUS_LG, RADIUS_XL, RADIUS_FULL, RADIUS_2XL
    NEW_LOOK = bool(new)
    if page is not None:
        PAGE = clean_page_size(page)
    SCALE = PAGE / 100 if NEW_LOOK else 1.0

    def chosen(base: dict, name: str):
        if NEW_LOOK and f"comfortable-{name}" in base:
            return base[f"comfortable-{name}"]
        return base[name]

    SIZE.clear()
    SIZE.update({name: round(chosen(_BASE_SIZE, name) * SCALE) for name in _BASE_SIZE})
    RADIUS.clear()
    RADIUS.update({name: (value if value > 999 else round(chosen(_BASE_RADIUS, name) * SCALE))
                   for name, value in _BASE_RADIUS.items()})
    SPACE.clear()
    SPACE.update({name: value * SCALE for name, value in _BASE_SPACE.items()})
    TYPE_STYLES.clear()
    for name, spec in _BASE_TYPE.items():
        source = NEW_TYPE.get(name) if NEW_LOOK else None
        TYPE_STYLES[name] = dict(_BASE_TYPE[source]) if source in _BASE_TYPE else dict(spec)
    TYPE_STYLES.update({name: dict(spec) for name, spec in _BASE_TYPE.items() if name.startswith("comfortable-")})

    CONTROL_SM, CONTROL_MD, CONTROL_LG = SIZE["control-sm"], SIZE["control-md"], SIZE["control-lg"]
    TOPBAR_HEIGHT = SIZE["topbar"]
    ICON_MD, ICON_SM, ICON_LG = SIZE["icon-md"], SIZE["icon-sm"], SIZE["icon-lg"]
    RADIUS_SM, RADIUS_MD, RADIUS_LG = RADIUS["radius-sm"], RADIUS["radius-md"], RADIUS["radius-lg"]
    RADIUS_XL, RADIUS_FULL, RADIUS_2XL = RADIUS["radius-xl"], RADIUS["radius-full"], RADIUS["radius-2xl"]
    _use(_mode)


# -- sizes that follow a switch ---------------------------------------------------------------
# Layout margins and spacing are kept in guide pixels at 100% (a Qt property on the layout), so a
# look or page-size switch can set them again. ``adopt`` records what a layout was built with.
_BASE_PROP = "rulzBase"


def _scaled_px(value: float) -> int:
    return round(value * SCALE)


def adopt(root: QWidget) -> None:
    """Record the margins and spacing of every layout under ``root`` that has none recorded,
    as built at the scale in use now."""
    for layout in [root.layout(), *root.findChildren(QLayout)]:
        if layout is None or layout.property(_BASE_PROP) is not None:
            continue
        m = layout.contentsMargins()
        values = [m.left(), m.top(), m.right(), m.bottom()]
        if isinstance(layout, QGridLayout):
            values += [layout.horizontalSpacing(), layout.verticalSpacing()]
        else:
            values += [layout.spacing(), layout.spacing()]
        layout.setProperty(_BASE_PROP, [v / SCALE if v >= 0 else v for v in values])


def set_margins(layout: QLayout, left: float, top: float, right: float, bottom: float,
                spacing: float | None = None, vspacing: float | None = None) -> None:
    """Margins and spacing in guide pixels at 100%: set now at the page size, and again on a switch."""
    if spacing is None:
        spacing = layout.horizontalSpacing() / SCALE if isinstance(layout, QGridLayout) else layout.spacing() / SCALE
    if vspacing is None:
        vspacing = layout.verticalSpacing() / SCALE if isinstance(layout, QGridLayout) else spacing
    layout.setProperty(_BASE_PROP, [left, top, right, bottom, spacing, vspacing])
    _apply_base(layout)


def _apply_base(layout: QLayout) -> None:
    base = layout.property(_BASE_PROP)
    if not base:
        return
    left, top, right, bottom, spacing, vspacing = (float(v) for v in base)
    layout.setContentsMargins(_scaled_px(left), _scaled_px(top), _scaled_px(right), _scaled_px(bottom))
    if isinstance(layout, QGridLayout):
        if spacing >= 0:
            layout.setHorizontalSpacing(_scaled_px(spacing))
        if vspacing >= 0:
            layout.setVerticalSpacing(_scaled_px(vspacing))
    elif spacing >= 0:
        layout.setSpacing(_scaled_px(spacing))


def restyle(root: QWidget) -> None:
    """After ``set_look``: set every recorded layout again, then call each widget's ``restyle``
    hook (sizes and fonts) and its ``retheme`` hook (colours)."""
    for layout in [root.layout(), *root.findChildren(QLayout)]:
        if layout is not None:
            _apply_base(layout)
    for widget in [root, *root.findChildren(QWidget)]:
        hook = getattr(widget, "restyle", None)
        if callable(hook):
            hook()
    retheme(root)


# -- the active palette ---------------------------------------------------------------------
_mode = DARK
C: dict[str, str] = {}  # token name -> value as written in the guide, for the active mode


def _use(name: str) -> None:
    global _mode
    _mode = LIGHT if name == LIGHT else DARK
    C.clear()
    C.update({token: values[_mode] for token, values in COLOR_TOKENS.items()})
    if NEW_LOOK:  # the plain names point at the comfortable values
        for token, values in COLOR_TOKENS.items():
            if token.startswith("comfortable-"):
                C[token.removeprefix("comfortable-")] = values[_mode]


_use(DARK)


def mode() -> str:
    return _mode


def is_dark() -> bool:
    return _mode == DARK


def palette_for(name: str) -> dict[str, str]:
    key = LIGHT if name == LIGHT else DARK
    return {token: values[key] for token, values in COLOR_TOKENS.items()}


_RGBA = re.compile(r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)")


def qcolor(value: str) -> QColor:
    """A QColor from a token value (a hex colour, or the guide's rgba form)."""
    match = _RGBA.fullmatch(value.strip())
    if match:
        r, g, b, a = match.groups()
        return QColor(int(r), int(g), int(b), round(float(a) * 255))
    return QColor(value)


def colour(token: str) -> QColor:
    """The colour of a token in the active theme."""
    return qcolor(C[token])


def with_alpha(token: str, alpha: float) -> QColor:
    """A token's colour at part opacity (a derived tint, such as the 10% green of the ok badge)."""
    c = colour(token)
    c.setAlphaF(c.alphaF() * alpha)
    return c


def qss(value: str) -> str:
    """A token value as a style sheet colour (Qt wants the alpha as 0 to 255)."""
    match = _RGBA.fullmatch(value.strip())
    if match:
        r, g, b, a = match.groups()
        return f"rgba({r}, {g}, {b}, {round(float(a) * 255)})"
    return value


def faded(token: str, opacity: float = DISABLED_OPACITY) -> str:
    """A token at part opacity, as a style sheet colour."""
    c = with_alpha(token, opacity)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {c.alpha()})"


# -- fonts ----------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _installed_families() -> frozenset[str]:
    return frozenset(QFontDatabase.families())


def family(kind: str) -> str:
    """First installed family of the guide's list for ``sans``, ``display`` or ``mono``. The
    generic names at the end of the guide's lists (system-ui, ui-monospace) map to Qt's own."""
    installed = _installed_families()
    for part in FAMILIES[kind].split(","):
        name = part.strip().strip('"')
        if name in installed:
            return name
    if kind == "mono":
        return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()


def font(style: str, *, weight: int | None = None, size_px: float | None = None) -> QFont:
    """A QFont for a type style of the guide (``ui``, ``body``, ``card-title`` ...)."""
    spec = TYPE_STYLES[style]
    f = QFont(family(spec["family"]))
    size = (size_px if size_px is not None else _px(spec["fontSize"])) * SCALE
    f.setPointSizeF(pt(size))
    f.setWeight(QFont.Weight(weight if weight is not None else spec["fontWeight"]))
    spacing = spec.get("letterSpacing")
    if spacing and spacing.endswith("em"):
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(spacing[:-2]) * size)
    if spec["family"] == "mono":
        f.setStyleHint(QFont.StyleHint.Monospace)
    return f


# -- Lucide icons (lucide-react 0.544.0, ISC) -----------------------------------------------
# Outline icons on a 24 unit grid, drawn at the default 2 px stroke in the colour asked for.
ICONS: dict[str, str] = {
    "search": '<path d="m21 21-4.34-4.34"/><circle cx="11" cy="11" r="8"/>',
    "settings": (
        '<path d="M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 '
        "2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 "
        "2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 "
        '0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/>'
        '<path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/>'
        '<path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>'
    ),
    "moon": '<path d="M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 8.268c.344-.215.825-.004.803.401"/>',
    "folder-plus": (
        '<path d="M12 10v6"/><path d="M9 13h6"/>'
        '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>'
    ),
    "folder-open": (
        '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>'
    ),
    "folder": (
        '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>'
    ),
    "image": (
        '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/>'
        '<path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>'
    ),
    "image-plus": (
        '<path d="M16 5h6"/><path d="M19 2v6"/>'
        '<path d="M21 11.5V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7.5"/>'
        '<path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/><circle cx="9" cy="9" r="2"/>'
    ),
    "clipboard-paste": (
        '<path d="M11 14h10"/><path d="M16 4h2a2 2 0 0 1 2 2v1.344"/><path d="m17 18 4-4-4-4"/>'
        '<path d="M8 4H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 1.793-1.113"/>'
        '<rect x="8" y="2" width="8" height="4" rx="1"/>'
    ),
    "play": '<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',
    "square": '<rect width="18" height="18" x="3" y="3" rx="2"/>',
    "x": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "trash-2": (
        '<path d="M10 11v6"/><path d="M14 11v6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/>'
        '<path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>'
    ),
    "loader-2": '<path d="M21 12a9 9 0 1 1-6.219-8.56"/>',
    "alert-triangle": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
    ),
    "check-circle-2": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "cpu": (
        '<path d="M12 20v2"/><path d="M12 2v2"/><path d="M17 20v2"/><path d="M17 2v2"/>'
        '<path d="M2 12h2"/><path d="M2 17h2"/><path d="M2 7h2"/><path d="M20 12h2"/>'
        '<path d="M20 17h2"/><path d="M20 7h2"/><path d="M7 20v2"/><path d="M7 2v2"/>'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="8" y="8" width="8" height="8" rx="1"/>'
    ),
    "power": '<path d="M12 2v10"/><path d="M18.4 6.6a9 9 0 1 1-12.77.04"/>',
    "flip-horizontal-2": (
        '<path d="m3 7 5 5-5 5V7"/><path d="m21 7-5 5 5 5V7"/><path d="M12 20v2"/>'
        '<path d="M12 14v2"/><path d="M12 8v2"/><path d="M12 2v2"/>'
    ),
    "chevron-down": '<path d="m6 9 6 6 6-6"/>',
    "chevron-right": '<path d="m9 18 6-6-6-6"/>',
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "external-link": (
        '<path d="M15 3h6v6"/><path d="M10 14 21 3"/>'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
    ),
    "save": (
        '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/>'
        '<path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>'
    ),
    "minus": '<path d="M5 12h14"/>',
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
    "circle-help": '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
    "ellipsis": '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>',
    "arrow-left": '<path d="m12 19-7-7 7-7"/><path d="M19 12H5"/>',
    "refresh-cw": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/>'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>'
    ),
}


@lru_cache(maxsize=512)
def _pixmap(name: str, rgb: str, size: int, scale: int, stroke: float) -> QPixmap:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{rgb}" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def icon_pixmap(name: str, token: str = "muted", size: int = ICON_MD, stroke: float = 2.0) -> QPixmap:
    """A Lucide icon in the colour of a token (the active theme), ``size`` px square."""
    rgb = colour(token).name(QColor.NameFormat.HexRgb)
    return _pixmap(name, rgb, size, 2, stroke)


def icon(name: str, token: str = "muted", size: int = ICON_MD) -> QIcon:
    return QIcon(icon_pixmap(name, token, size))


def image_file(name: str, token: str, size: int) -> str:
    """A Lucide icon saved as a PNG in the temp folder, for style sheet ``image: url(...)``."""
    from PySide6.QtCore import QStandardPaths

    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)
    folder = Path(base) / "rulz-pose-and-body-match-ui"
    rgb = colour(token).name(QColor.NameFormat.HexRgb).lstrip("#")
    path = folder / f"{name}-{rgb}-{size}.png"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            icon_pixmap(name, token, size).save(str(path), "PNG")
    except OSError:
        pass
    return path.as_posix()


# -- logos ----------------------------------------------------------------------------------
def mark_file(mode_name: str | None = None) -> Path:
    """The R mark: white lower stroke on dark, black on light."""
    return ASSETS / ("mark-light.png" if (mode_name or _mode) == LIGHT else "mark.png")


def logo_file(mode_name: str | None = None) -> Path:
    """The full logo: white lettering on dark, black on light."""
    return ASSETS / ("logo-light.png" if (mode_name or _mode) == LIGHT else "logo.png")


def _scaled(path: Path, height: int, ratio: float = 2.0) -> QPixmap:
    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return pixmap
    pixmap = pixmap.scaledToHeight(round(height * ratio), Qt.TransformationMode.SmoothTransformation)
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def mark_pixmap(height: int = 24) -> QPixmap:
    return _scaled(mark_file(), height)


def logo_pixmap(height: int = 44) -> QPixmap:
    return _scaled(logo_file(), height)


def app_icon() -> QIcon:
    """The window and taskbar icon: the app's own suite icon (tile, red rim, glyph, R badge),
    drawn by tools/make_app_icons.py with every size rendered on its own."""
    return QIcon(str(ASSETS / "app-icon.ico"))


# -- shadows --------------------------------------------------------------------------------
_SHADOW = re.compile(
    r"(-?[\d.]+)(?:px)?\s+(-?[\d.]+)(?:px)?\s+(-?[\d.]+)(?:px)?\s+(?:-?[\d.]+(?:px)?\s+)?(rgba\([^)]*\))"
)


def glow_effect(parent=None) -> QGraphicsDropShadowEffect:
    """The red glow under a primary button (``shadow-accent-glow``). Qt's drop shadow has no
    spread, so the guide's -8px spread is dropped."""  # guide gap: spread not available in Qt
    match = _SHADOW.fullmatch(SHADOWS["shadow-accent-glow"].strip())
    x, y, blur, color = match.groups()
    effect = QGraphicsDropShadowEffect(parent)
    effect.setOffset(float(x), float(y))
    effect.setBlurRadius(float(blur))
    effect.setColor(qcolor(color))
    return effect


# -- palette --------------------------------------------------------------------------------
def make_palette() -> QPalette:
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, token in (
        (roles.Window, "bg"),
        (roles.WindowText, "text"),
        (roles.Base, "panel"),
        (roles.AlternateBase, "panel-2"),
        (roles.ToolTipBase, "panel-2"),
        (roles.ToolTipText, "text"),
        (roles.Text, "text"),
        (roles.PlaceholderText, "faint"),
        (roles.Button, "panel-2"),
        (roles.ButtonText, "text"),
        (roles.BrightText, "accent-fg"),
        (roles.Link, "link"),
        (roles.Highlight, "accent"),
        (roles.HighlightedText, "accent-fg"),
        (roles.Mid, "border"),
        (roles.Dark, "border-strong"),
    ):
        palette.setColor(role, colour(token))
    disabled = QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(disabled, role, with_alpha("text", DISABLED_OPACITY))
    return palette


# -- style sheet ----------------------------------------------------------------------------
# Only what the plain Qt widgets need (window, tooltips, menus, text fields, scroll bars). The
# RulZ controls in widgets.py paint themselves from the palette above.
NEW_RULES = Template("""QComboBox QAbstractItemView::item { min-height: ${combo_row}px; }
QWidget#rail { background: $rail_bg; border-right: 1px solid $border; }
QWidget#pageHeader { background: $bg; border-bottom: 1px solid $border; }
QFrame#sidePanel { background: $panel; border-left: 1px solid $border; }
QFrame#sidePanel QLabel { background: transparent; }
QWidget#sideBody { background: transparent; }
QFrame#toast { background: $panel_2; border: 1px solid $border_strong; border-radius: ${radius_xl}px; }
QFrame#toast QLabel { background: transparent; }
QFrame#hairline { background: $border; border: none; max-height: 1px; min-height: 1px; }
""")

_STYLE = Template(
    """
QMainWindow { background: $bg; }
QDialog { background: $panel; }
QToolTip { background: $panel_2; color: $text; border: 1px solid $border; border-radius: ${radius_lg}px;
           padding: ${tip_pad};${tip_font} }
QLabel { background: transparent; }

QLineEdit, QPlainTextEdit, QTextEdit { background: $panel; border: 1px solid $input_edge;
    border-radius: ${radius_lg}px; padding: 0 ${field_pad}px; min-height: ${control_md_inner}px;
    selection-background-color: $accent; selection-color: $accent_fg; }
QLineEdit:hover { border-color: $input_hover; }
QLineEdit:focus { border: 2px solid $accent; padding: 0 ${field_pad_focus}px; }
QLineEdit:disabled { color: $off_text; border-color: $off_border; }
QPlainTextEdit, QTextEdit { padding: 4px; }
QPlainTextEdit:focus, QTextEdit:focus { border: 1px solid $border_strong; }

QMenu { background: $panel_2; border: 1px solid $border; border-radius: ${radius_lg}px; padding: ${menu_pad}px; }
QMenu::item { padding: ${menu_item_pad}; border-radius: ${radius_md}px; }
QMenu::item:selected { background: $hover; }
QMenu::item:disabled { color: $off_text; }
QMenu::separator { height: 1px; background: $border; margin: 4px 8px; }

QSpinBox, QComboBox { background: $panel; border: 1px solid $input_edge; border-radius: ${radius_lg}px;
    color: $text; padding: 0 ${field_pad}px; min-height: ${control_md_inner}px; selection-background-color: $accent;
    selection-color: $accent_fg; }
QSpinBox::up-button, QSpinBox::down-button { width: 0; border: none; }
QSpinBox QLineEdit { background: transparent; border: none; padding: 0; min-height: 0; color: $text; }
QSpinBox:hover, QComboBox:hover { border-color: $input_hover; }
QSpinBox:focus, QComboBox:focus { border: 2px solid $accent; padding: 0 ${field_pad_focus}px; }
QSpinBox:disabled, QComboBox:disabled { color: $off_text; border-color: $off_border; }
QComboBox::drop-down { border: none; width: ${combo_arrow_box}px; }
QComboBox::down-arrow { image: url("$combo_down"); width: ${combo_arrow}px; height: ${combo_arrow}px; }
QComboBox QAbstractItemView { background: $panel_2; border: 1px solid $border; border-radius: ${radius_lg}px;
    padding: ${menu_pad}px; outline: 0; selection-background-color: $hover; selection-color: $text; }

QSlider::groove:horizontal { height: 6px; background: $track; border-radius: 3px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 3px; }
QSlider::handle:horizontal { background: $accent_fg; border: 2px solid $accent; width: ${thumb}px; height: ${thumb}px;
    margin: ${thumb_margin}px 0; border-radius: ${thumb_radius}px; }
QSlider::handle:horizontal:hover { border-color: $accent_hover; }
QSlider::handle:horizontal:focus { border-color: $text; }
QSlider::groove:horizontal:disabled { background: $off_border; }

QListView, QListWidget { background: transparent; border: none; outline: 0; color: $text; }
QTableWidget { background: $panel; alternate-background-color: $subtle; border: 1px solid $border;
    border-radius: ${radius_lg}px; gridline-color: $border; outline: 0; }
QTableWidget::item:selected { background: $accent_soft; color: $text; }
QTableWidget:focus { border: 1px solid $border_strong; }
QHeaderView::section { background: $panel_2; color: $muted; border: none; border-bottom: 1px solid $border;
    padding: 6px 10px; }
QWidget#sourceList { background: $panel; border: 1px solid $border; border-radius: ${radius_lg}px; }

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 12px; margin: 0; }
QScrollBar::handle:vertical { background: $border_strong; border-radius: 4px; min-height: 30px; margin: 2px; }
QScrollBar::handle:vertical:hover { background: $muted; }
QScrollBar:horizontal { background: transparent; height: 12px; margin: 0; }
QScrollBar::handle:horizontal { background: $border_strong; border-radius: 4px; min-width: 30px; margin: 2px; }
QScrollBar::handle:horizontal:hover { background: $muted; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QWidget#topBar { background: $bg; border-bottom: 1px solid $border; }
QWidget#topBar QLabel { background: transparent; }
QFrame#card { background: $panel; border: 1px solid $border; border-radius: ${radius_xl}px; }
QFrame#card QLabel { background: transparent; }
$new_rules"""
)


def stylesheet() -> str:
    values = {name.replace("-", "_"): qss(value) for name, value in C.items()}
    values.update({name.replace("-", "_"): px for name, px in RADIUS.items()})
    arrow = icon_size(14)
    thumb = pick(14, 16)  # plus the 2 px edge on each side: 18 px, 20 px in the new look
    values.update(
        off_text=faded("text"),
        off_border=faded("border"),
        control_md_inner=CONTROL_MD - 2,
        combo_down=image_file("chevron-down", "muted", arrow),
        combo_arrow=arrow,
        combo_arrow_box=pick(28, 36),
        combo_row=pick(0, 36),
        input_edge=qss(C["border-strong"] if NEW_LOOK else C["border"]),
        input_hover=qss(C["muted"] if NEW_LOOK else C["border-strong"]),
        field_pad=pick(10, 14),
        field_pad_focus=pick(10, 14) - 1,
        menu_pad=pick(4, 6),
        menu_item_pad=f"{pick(6, 10)}px {pick(24, 28)}px {pick(6, 10)}px {pick(10, 14)}px",
        tip_pad=f"{pick(4, 6)}px {pick(8, 10)}px",
        tip_font=f" font-size: {round(pt(px(14)), 2)}pt;" if NEW_LOOK else "",
        thumb=thumb,
        thumb_margin=-((thumb + 4 - 6) // 2),
        thumb_radius=(thumb + 4) // 2,
        rail_bg=qss(C.get("rail", C["bg"])),
    )
    values["new_rules"] = NEW_RULES.substitute(values) if NEW_LOOK else ""
    return _STYLE.substitute(values)


# -- applying -------------------------------------------------------------------------------
def _set_color_scheme(app: QGuiApplication, dark: bool) -> None:
    """The window title bar (and native dialogs) follow the app's theme, not the Windows setting."""
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)
    except (AttributeError, RuntimeError):
        pass


def retheme(root: QWidget) -> None:
    """Tell every widget under ``root`` (and ``root``) that the theme changed: widgets with a
    ``retheme`` method redraw what they cache, the rest repaint."""
    for widget in [root, *root.findChildren(QWidget)]:
        hook = getattr(widget, "retheme", None)
        if callable(hook):
            hook()
        widget.update()


def apply(app: QApplication, mode_name: str | None = None) -> None:
    """Apply a theme to the whole app. Call it again at run time to switch live."""
    _use(mode_name if mode_name in MODES else _mode)
    _set_color_scheme(app, _mode == DARK)
    app.setStyle("Fusion")
    app.setFont(font("ui", weight=400, size_px=_px(TYPE_STYLES["body"]["fontSize"])))
    app.setPalette(make_palette())
    app.setStyleSheet(stylesheet())
    for widget in app.topLevelWidgets():
        retheme(widget)
