"""The new look's colours, sizes, fonts, icons and stylesheet (2.4.0 preview).

Every value comes from the design guide's ``design/tokens.json``: the ``comfortable-*`` colours, sizes, radii and type
stand in for the plain names, as the guide's comfortable density does. Sizes are guide pixels at 100%, multiplied by
the page size (75% to 110%, 90% until the user chooses another); Qt text is in points at 0.75 (16px = 12pt). The old
look does not use this module: it keeps its own palette in ``theme.py``.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QStandardPaths, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

from ...config import PAGE_DEFAULT, clean_page_size
from ...theme import primary_hover

TOKENS_PATH = Path(__file__).resolve().parents[2] / "design" / "tokens.json"
PX_TO_PT = 0.75


def _px(text):
    return float(str(text).strip().removesuffix("px"))


TOKENS = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
COLOR = {t["name"]: t["value"] for t in TOKENS["color"]["tokens"]}
SIZE = {t["name"]: _px(t["value"]) for t in TOKENS["size"]["tokens"]}
RADIUS = {t["name"]: _px(t["value"]) for t in TOKENS["radius"]["tokens"]}
FAMILIES = TOKENS["type"]["families"]
TYPE = {s["name"]: {**s, "family": s.get("family", g["family"])} for g in TOKENS["type"]["groups"] for s in g["styles"]}

PAGE = PAGE_DEFAULT
SCALE = PAGE / 100


def set_page(percent):
    """The page size in percent (cleaned to a 5% step from 75 to 110)."""
    global PAGE, SCALE
    PAGE = clean_page_size(percent)
    SCALE = PAGE / 100


def px(value):
    """Guide pixels at the page size in use."""
    return round(value * SCALE)


def size(name):
    """A size token (``control-md``…) of the new look, at the page size."""
    return px(SIZE.get(f"comfortable-{name}", SIZE[name]))


def radius(name):
    return px(RADIUS.get(f"comfortable-{name}", RADIUS[name]))


# ---------------------------------------------------------------------------------------------------- colours
_RGBA = re.compile(r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)")


def colors(mode):
    """Token name -> value for ``mode`` ("dark" or "light"), the plain names pointing at the comfortable values."""
    key = "light" if mode == "light" else "dark"
    out = {name: value[key] for name, value in COLOR.items()}
    for name, value in COLOR.items():
        if name.startswith("comfortable-"):
            out[name.removeprefix("comfortable-")] = value[key]
    return out


def qcolor(value):
    m = _RGBA.fullmatch(value.strip())
    if m:
        r, g, b, a = m.groups()
        return QColor(int(r), int(g), int(b), round(float(a) * 255))
    return QColor(value)


def qss(value):
    """A token value as a stylesheet colour (Qt wants the alpha as 0 to 255)."""
    m = _RGBA.fullmatch(value.strip())
    if m:
        r, g, b, a = m.groups()
        return f"rgba({r}, {g}, {b}, {round(float(a) * 255)})"
    return value


def faded(value, opacity=0.45):
    c = qcolor(value)
    c.setAlphaF(c.alphaF() * opacity)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {c.alpha()})"


def legacy(mode):
    """The old palette's names (``RED``, ``CARD``…) in the new look's colours, for code that paints with them."""
    c = colors(mode)
    return dict(
        RED=c["accent"], RED_HOVER=c["accent-hover"], RED_DARK=c["accent-disabled-bg"], BG=c["bg"], PANEL=c["bg"],
        CARD=c["panel"], BASE=c["panel"], BORDER=c["border"], TEXT=c["text"], MUTED=c["muted"], STRONG=c["text"],
        BORDER_STRONG=c["border-strong"], HOVER=c["hover"], PRESSED=c["accent-hover"], SELECT=qss(c["accent-soft"]),
        ACCENT_TEXT=c["accent-text"], TRACK=qss(c["track"]), INDICATOR=c["border-strong"], SCROLL=c["border-strong"],
        DISABLED=faded(c["text"]), TB_DISABLED=faded(c["text"]), PRIMARY_DISABLED_TEXT=c["accent-disabled-fg"],
        LIGHT_ROLE=c["panel-2"], MIDLIGHT=c["hover"], DARK_ROLE=c["rail"],
        ARROW_UP="arrow_up_light.png" if mode == "light" else "arrow_up.png",
        ARROW_DOWN="arrow_down_light.png" if mode == "light" else "arrow_down.png",
        LOGO="logo_light.png" if mode == "light" else "logo_dark.png",
    )


# ---------------------------------------------------------------------------------------------------- fonts
@lru_cache(maxsize=None)
def _installed():
    return frozenset(QFontDatabase.families())


def family(kind):
    """The first installed family of the guide's list for ``sans``, ``display`` or ``mono``."""
    for part in FAMILIES[kind].split(","):
        name = part.strip().strip('"')
        if name in _installed():
            return name
    if kind == "mono":
        return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()


def font(style, weight=None):
    """A QFont for one of the guide's comfortable type styles (``body``, ``caption``, ``card-title``…)."""
    spec = TYPE.get(f"comfortable-{style}", TYPE.get(style))
    f = QFont(family(spec["family"]))
    f.setPointSizeF(_px(spec["fontSize"]) * SCALE * PX_TO_PT)
    f.setWeight(QFont.Weight(weight if weight is not None else spec["fontWeight"]))
    return f


def pt(style):
    """The point size of a type style at the page size, for the stylesheet."""
    spec = TYPE.get(f"comfortable-{style}", TYPE.get(style))
    return round(_px(spec["fontSize"]) * SCALE * PX_TO_PT, 2)


# ---------------------------------------------------------------------------------------------------- icons
# Lucide (lucide-react 0.544.0, ISC licence): outline icons on a 24 unit grid, drawn at a 2px stroke.
ICONS: dict[str, str] = {'image-plus': '<path d="M16 5h6"/><path d="M19 2v6"/><path d="M21 11.5V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 '
               '2-2h7.5"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/><circle cx="9" cy="9" r="2"/>',
 'folder-plus': '<path d="M12 10v6"/><path d="M9 13h6"/><path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 '
                '1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
 'folder-open': '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 '
                '1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
 'play': '<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',
 'square': '<rect width="18" height="18" x="3" y="3" rx="2"/>',
 'settings': '<path d="M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 '
             '2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 '
             '2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 '
             '6.051a2.34 2.34 0 0 0 3.319-1.915"/><circle cx="12" cy="12" r="3"/>',
 'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path '
        'd="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path '
        'd="m19.07 4.93-1.41 1.41"/>',
 'moon': '<path d="M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 '
         '8.268c.344-.215.825-.004.803.401"/>',
 'circle-help': '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 '
                '17h.01"/>',
 'x': '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
 'ellipsis': '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>',
 'chevron-down': '<path d="m6 9 6 6 6-6"/>',
 'chevron-left': '<path d="m15 18-6-6 6-6"/>',
 'chevron-right': '<path d="m9 18 6-6-6-6"/>',
 'undo-2': '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5a5.5 5.5 0 0 1-5.5 5.5H11"/>',
 'redo-2': '<path d="m15 14 5-5-5-5"/><path d="M20 9H9.5A5.5 5.5 0 0 0 4 14.5A5.5 5.5 0 0 0 9.5 20H13"/>',
 'tag': '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 '
        '2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/><circle cx="7.5" cy="7.5" r=".5"/>',
 'scroll-text': '<path d="M15 12h-5"/><path d="M15 8h-5"/><path d="M19 17V5a2 2 0 0 0-2-2H4"/><path d="M8 21h12a2 2 '
                '0 0 0 2-2v-1a1 1 0 0 0-1-1H11a1 1 0 0 0-1 1v1a2 2 0 1 1-4 0V5a2 2 0 1 0-4 0v2a1 1 0 0 0 1 1h3"/>',
 'activity': '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 '
             '0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
 'server': '<rect width="20" height="8" x="2" y="2" rx="2" ry="2"/><rect width="20" height="8" x="2" y="14" rx="2" '
           'ry="2"/><line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/>',
 'power': '<path d="M12 2v10"/><path d="M18.4 6.6a9 9 0 1 1-12.77.04"/>',
 'cloud-upload': '<path d="M12 13v8"/><path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path '
                 'd="m8 17 4-4 4 4"/>',
 'upload': '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
 'download': '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>',
 'search': '<path d="m21 21-4.34-4.34"/><circle cx="11" cy="11" r="8"/>',
 'check': '<path d="M20 6 9 17l-5-5"/>',
 'trash-2': '<path d="M10 11v6"/><path d="M14 11v6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M3 '
            '6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
 'copy': '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 '
         '2-2h10c1.1 0 2 .9 2 2"/>',
 'eye': '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 '
        '1-19.876 0"/><circle cx="12" cy="12" r="3"/>',
 'arrow-left': '<path d="m12 19-7-7 7-7"/><path d="M19 12H5"/>',
 'arrow-right': '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
 'save': '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 '
         '2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
 'sparkles': '<path d="M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 '
             '1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 '
             '0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z"/><path d="M20 '
             '2v4"/><path d="M22 4h-4"/><circle cx="4" cy="20" r="2"/>',
 'panel-left-close': '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/><path d="m16 15-3-3 3-3"/>',
 'panel-left-open': '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/><path d="m14 9 3 3-3 3"/>',
 'alert-triangle': '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 '
                   '9v4"/><path d="M12 17h.01"/>',
 'info': '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
 'refresh-cw': '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 '
               '12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
 'plus': '<path d="M5 12h14"/><path d="M12 5v14"/>',
 'minus': '<path d="M5 12h14"/>',
 'external-link': '<path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 '
                  '0 0 1 2-2h6"/>'}


@lru_cache(maxsize=512)
def _pixmap(name, rgb, side, ratio):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{rgb}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(side * ratio, side * ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p)
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def icon_pixmap(name, color, side):
    return _pixmap(name, qcolor(color).name(QColor.NameFormat.HexRgb), side, 2)


def icon(name, color, side=None):
    """A Lucide icon in ``color`` (a token value); ``side`` px square (the button icon size at the page size)."""
    return QIcon(icon_pixmap(name, color, side or size("icon-md")))


def image_file(name, color, side):
    """A Lucide icon saved as a PNG in the temp folder, for a stylesheet's ``image: url(...)``."""
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)) / "rulz-captioner-ui"
    rgb = qcolor(color).name(QColor.NameFormat.HexRgb).lstrip("#")
    path = folder / f"{name}-{rgb}-{side}.png"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            icon_pixmap(name, color, side).save(str(path), "PNG")
    except OSError:
        pass
    return path.as_posix()


def switch_file(mode, on, focus=False):
    """A switch (the guide's on/off control) as a PNG for ``QCheckBox#switch::indicator``: a pill with a knob, the
    accent when on, and a focus ring around it for keyboard focus."""
    c = colors(mode)
    w, h, ring = px(44), px(24), px(3)
    name = f"switch-{mode}-{'on' if on else 'off'}{'-focus' if focus else ''}-{w}x{h}.png"
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)) / "rulz-captioner-ui"
    path = folder / name
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            ratio = 2
            pm = QPixmap((w + 2 * ring) * ratio, (h + 2 * ring) * ratio)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.scale(ratio, ratio)
            if focus:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcolor(c["text"] if on else c["accent"]))
                p.drawRoundedRect(0, 0, w + 2 * ring, h + 2 * ring, (h + 2 * ring) / 2, (h + 2 * ring) / 2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(c["accent"] if on else c["track"]))
            if focus:  # a gap between the ring and the switch
                p.setBrush(qcolor(c["bg"]))
                p.drawRoundedRect(ring - 1, ring - 1, w + 2, h + 2, h / 2 + 1, h / 2 + 1)
                p.setBrush(qcolor(c["accent"] if on else c["track"]))
            p.drawRoundedRect(ring, ring, w, h, h / 2, h / 2)
            if not on:
                p.setPen(qcolor(c["border-strong"]))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(ring, ring, w, h, h / 2, h / 2)
            knob = h - px(6)
            x = ring + (w - knob - px(3) if on else px(3))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(c["accent-fg"] if on else c["muted"]))
            p.drawEllipse(x, ring + px(3), knob, knob)
            p.end()
            pm.save(str(path), "PNG")
    except OSError:
        pass
    return path.as_posix()


# ---------------------------------------------------------------------------------------------------- applying
def palette(mode):
    c = colors(mode)
    p = QPalette()
    roles = QPalette.ColorRole
    for role, name in ((roles.Window, "bg"), (roles.WindowText, "text"), (roles.Base, "panel"),
                       (roles.AlternateBase, "panel"), (roles.ToolTipBase, "panel-2"), (roles.ToolTipText, "text"),
                       (roles.Text, "text"), (roles.PlaceholderText, "faint"), (roles.Button, "panel-2"),
                       (roles.ButtonText, "text"), (roles.BrightText, "accent-fg"), (roles.Link, "link"),
                       (roles.Highlight, "accent"), (roles.HighlightedText, "accent-fg"), (roles.Mid, "border"),
                       (roles.Dark, "border-strong"), (roles.Light, "panel-2"), (roles.Midlight, "hover")):
        p.setColor(role, qcolor(c[name]))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, qcolor(faded(c["text"])))
    return p


def stylesheet(mode):
    c = {k.replace("-", "_"): qss(v) for k, v in colors(mode).items()}
    v = dict(c)
    v.update(
        off_text=faded(colors(mode)["text"]), off_border=faded(colors(mode)["border"]),
        sm=size("control-sm"), md=size("control-md"), lg=size("control-lg"),
        r_sm=radius("radius-sm"), r_md=radius("radius-md"), r_lg=radius("radius-lg"), r_xl=radius("radius-xl"),
        r_2xl=radius("radius-2xl"), pad=px(16), pad_sm=px(12), field_pad=px(14),
        body=pt("body"), caption=pt("caption"), button=pt("button"), hint=pt("hint"), badge=pt("badge"),
        title=pt("section-title"), card_title=pt("label"), dialog_title=pt("dialog-title"), code=pt("code"),
        mono=family("mono"), display=family("display"),
        check=image_file("check", colors(mode)["accent-fg"], px(16)),
        down=image_file("chevron-down", colors(mode)["muted"], px(16)),
        ind=px(16), menu_right=px(16) + px(16) + px(8),
        box=px(22), box_r=px(22) // 2, thumb=px(20), thumb_outer=px(20) + 4, thumb_margin=(px(20) - 2) // 2, thumb_r=(px(20) + 4) // 2,
        primary_hover=primary_hover(colors(mode)["accent-hover"]), chip_r=size("control-sm") // 2, menu_pad=px(6), item_v=px(10), item_h=px(14),
        scroll=px(12), rail_btn=px(44),
        sw_w=px(44) + 2 * px(3), sw_h=px(24) + 2 * px(3),
        sw_off=switch_file(mode, False), sw_on=switch_file(mode, True),
        sw_off_f=switch_file(mode, False, True), sw_on_f=switch_file(mode, True, True),
    )
    return _STYLE.format(**v)


_STYLE = """
QMainWindow, QWidget#page {{ background: {bg}; }}
QDialog {{ background: {panel}; }}
QWidget {{ font-size: {body}pt; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {panel_2}; color: {text}; border: 1px solid {border}; border-radius: {r_lg}px;
    padding: {pad_sm}px; font-size: {caption}pt; }}

QWidget#rail {{ background: {rail}; border-right: 1px solid {border}; }}
QWidget#pageHeader {{ background: {bg}; }}
QLabel#pageTitle {{ font-family: "{display}"; font-size: {title}pt; font-weight: 700; color: {text}; }}
QLabel#pageSub {{ font-size: {hint}pt; color: {muted}; }}
QLabel#pageNote {{ font-size: {hint}pt; color: {body}; }}
QLabel#cardTitle {{ font-size: {card_title}pt; font-weight: 600; color: {text}; }}
QLabel#section {{ font-size: {caption}pt; font-weight: 600; color: {muted}; }}
QLabel#hint {{ font-size: {caption}pt; color: {muted}; }}
QLabel#selCount {{ font-weight: 600; color: {text}; }}
QLabel#badge {{ background: {warn}; color: {bg}; border-radius: {r_sm}px; padding: 2px {pad_sm}px; font-size: {badge}pt;
    font-weight: 600; }}
QFrame#card {{ background: {panel}; border: 1px solid {border}; border-radius: {r_xl}px; }}
QFrame#selBar {{ background: {panel}; border: 1px solid {border_strong}; border-radius: {r_lg}px; }}
QFrame#sidePanel {{ background: {panel}; border-left: 1px solid {border}; }}
QLabel#sideTitle {{ font-size: {dialog_title}pt; font-weight: 600; color: {text}; }}
QWidget#sideBody, QWidget#cardBody {{ background: transparent; }}
QFrame#hairline {{ background: {border}; border: none; max-height: 1px; min-height: 1px; }}
QFrame#toast {{ background: {panel_2}; border: 1px solid {border_strong}; border-radius: {r_xl}px; }}

QPushButton {{ background: {panel_2}; color: {text}; border: 1px solid {border}; border-radius: {r_lg}px;
    min-height: {md}px; max-height: {md}px; padding: 0 {pad}px; font-size: {button}pt; font-weight: 600; }}
QPushButton:hover {{ background: {hover}; border-color: {border_strong}; }}
QPushButton:pressed {{ background: {border}; }}
QPushButton:focus {{ border: 2px solid {accent}; padding: 0 {pad}px; }}
QPushButton:disabled {{ color: {off_text}; border-color: {off_border}; }}
QPushButton::menu-indicator {{ image: url("{down}"); subcontrol-origin: padding; subcontrol-position: right center;
    width: {ind}px; height: {ind}px; right: {pad_sm}px; }}
QPushButton[menu="true"] {{ padding-right: {menu_right}px; }}
QPushButton#more {{ padding: 0; min-width: {md}px; max-width: {md}px; }}
QPushButton#more::menu-indicator {{ image: none; width: 0; height: 0; }}
QPushButton#primary, QPushButton:default {{ background: {accent}; border: 1px solid {accent}; color: {accent_fg}; }}
QPushButton#primary:hover, QPushButton:default:hover {{ background: {primary_hover}; border-color: {primary_hover}; }}
QPushButton#primary:focus, QPushButton:default:focus {{ border: 2px solid {text}; }}
QPushButton#primary:disabled, QPushButton:default:disabled {{ background: {accent_disabled_bg};
    border-color: {accent_disabled_bg}; color: {accent_disabled_fg}; }}
QPushButton#ghost {{ background: transparent; border-color: transparent; color: {body}; }}
QPushButton#ghost:hover {{ background: {hover}; }}
QPushButton#ghost:focus {{ border: 2px solid {accent}; }}
QPushButton#danger {{ background: {danger_bg}; border-color: {danger_border}; color: {danger_text}; }}
QPushButton#danger:hover {{ background: {danger_hover}; }}
QPushButton#danger:disabled {{ background: transparent; border-color: {off_border}; color: {off_text}; }}
QPushButton[size="sm"] {{ min-height: {sm}px; max-height: {sm}px; border-radius: {r_md}px; padding: 0 {pad_sm}px; }}
QPushButton#chip {{ background: transparent; color: {body}; border: 1px solid {border_strong}; border-radius: {chip_r}px;
    min-height: {sm}px; max-height: {sm}px; padding: 0 {pad}px; font-weight: 400; }}
QPushButton#chip:hover {{ background: {hover}; }}
QPushButton#chip:checked {{ background: {accent_soft}; border-color: {accent}; color: {accent_text}; font-weight: 600; }}
QPushButton#chip:focus {{ border: 2px solid {accent}; }}
QToolButton#railButton {{ background: transparent; border: none; border-radius: {r_lg}px;
    min-width: {rail_btn}px; max-width: {rail_btn}px; min-height: {rail_btn}px; max-height: {rail_btn}px; }}
QToolButton#railButton:hover {{ background: {panel_2}; }}
QToolButton#railButton:checked {{ background: {panel_2}; }}
QToolButton#railButton:focus {{ border: 2px solid {accent}; }}
QToolButton#iconButton {{ background: transparent; border: 1px solid transparent; border-radius: {r_lg}px;
    min-width: {md}px; min-height: {md}px; }}
QToolButton#iconButton:hover {{ background: {hover}; }}
QToolButton#iconButton:focus {{ border: 2px solid {accent}; }}
QToolButton#iconButton:disabled {{ background: transparent; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {panel}; color: {text}; border: 1px solid {border_strong};
    border-radius: {r_lg}px; min-height: {md}px; padding: 0 {field_pad}px; selection-background-color: {accent};
    selection-color: {accent_fg}; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {muted}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 2px solid {accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {off_text};
    border-color: {off_border}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QComboBox::drop-down {{ border: none; width: {lg}px; }}
QComboBox::down-arrow {{ image: url("{down}"); width: {pad}px; height: {pad}px; }}
QComboBox QAbstractItemView {{ background: {panel_2}; border: 1px solid {border}; border-radius: {r_lg}px;
    padding: {menu_pad}px; outline: 0; selection-background-color: {hover}; selection-color: {text}; }}
QPlainTextEdit, QTextEdit {{ background: {panel}; color: {text}; border: 1px solid {border_strong}; border-radius: {r_lg}px;
    padding: {menu_pad}px {pad_sm}px; selection-background-color: {accent}; selection-color: {accent_fg}; }}
QPlainTextEdit:focus, QTextEdit:focus {{ border: 2px solid {accent}; }}
QPlainTextEdit#log {{ background: {sunken}; font-family: "{mono}"; font-size: {code}pt; color: {body}; }}

QCheckBox, QRadioButton {{ spacing: {pad_sm}px; color: {text}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {off_text}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: {box}px; height: {box}px; border: 1px solid {border_strong};
    background: {panel}; }}
QCheckBox::indicator {{ border-radius: {r_sm}px; }}
QRadioButton::indicator {{ border-radius: {box_r}px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {muted}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{check}"); }}
QRadioButton::indicator:checked {{ background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
    stop:0 {accent_fg}, stop:0.32 {accent_fg}, stop:0.42 {accent}, stop:1 {accent}); border-color: {accent}; }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border: 2px solid {accent}; }}
QCheckBox::indicator:checked:focus {{ border: 2px solid {text}; }}
QCheckBox#switch::indicator {{ width: {sw_w}px; height: {sw_h}px; border: none; background: transparent;
    image: url("{sw_off}"); }}
QCheckBox#switch::indicator:checked {{ image: url("{sw_on}"); background: transparent; border: none; }}
QCheckBox#switch::indicator:focus {{ image: url("{sw_off_f}"); border: none; }}
QCheckBox#switch::indicator:checked:focus {{ image: url("{sw_on_f}"); border: none; }}

QMenu {{ background: {panel_2}; border: 1px solid {border}; border-radius: {r_lg}px; padding: {menu_pad}px; }}
QMenu::item {{ padding: {item_v}px {lg}px {item_v}px {item_h}px; border-radius: {r_md}px; color: {text}; }}
QMenu::item:selected {{ background: {hover}; }}
QMenu::item:disabled {{ color: {off_text}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: {menu_pad}px {pad_sm}px; }}

QSlider:horizontal {{ min-height: {thumb_outer}px; }}
QSlider::groove:horizontal {{ height: 6px; background: {track}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {accent_fg}; border: 2px solid {accent}; width: {thumb}px; height: {thumb}px;
    margin: -{thumb_margin}px 0; border-radius: {thumb_r}px; }}
QSlider::handle:horizontal:focus {{ border-color: {text}; }}

QProgressBar {{ background: {track}; border: none; border-radius: 8px; min-height: 16px; max-height: 16px;
    text-align: center; color: {text}; font-size: {caption}pt; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 8px; }}

QListView {{ background: transparent; border: none; outline: 0; }}
QTableView, QTableWidget, QTreeView {{ background: {panel}; alternate-background-color: {subtle}; border: 1px solid {border};
    border-radius: {r_lg}px; gridline-color: {border}; outline: 0; color: {text}; }}
QTableView::item:selected, QTableWidget::item:selected, QTreeView::item:selected {{ background: {accent_soft}; color: {text}; }}
QHeaderView::section {{ background: {panel_2}; color: {muted}; border: none; border-bottom: 1px solid {border};
    padding: {menu_pad}px {pad_sm}px; font-weight: 600; }}

QTabWidget::pane {{ border: 1px solid {border}; border-radius: {r_lg}px; top: -1px; }}
QTabBar::tab {{ background: transparent; padding: {item_v}px {pad}px; border: none; border-bottom: 2px solid transparent;
    color: {muted}; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; }}
QTabBar::tab:hover:!selected {{ color: {text}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: {scroll}px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {border_strong}; border-radius: 4px; min-height: 30px; margin: 2px; }}
QScrollBar::handle:vertical:hover {{ background: {muted}; }}
QScrollBar:horizontal {{ background: transparent; height: {scroll}px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {border_strong}; border-radius: 4px; min-width: 30px; margin: 2px; }}
QScrollBar::handle:horizontal:hover {{ background: {muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {border}; }}
"""


def apply(app, mode):
    """Apply the new look in ``mode`` to the whole app (the page size set by ``set_page``)."""
    app.setStyle("Fusion")
    f = QFont(family("sans"))
    f.setPointSizeF(pt("body"))
    app.setFont(f)
    app.setPalette(palette(mode))
    app.setStyleSheet(stylesheet(mode))
