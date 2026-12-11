"""The theme takes every value from design/tokens.json, for both themes."""

import json
import re
from pathlib import Path

import pytest

from posematch.ui import theme

UI_DIR = Path(theme.__file__).resolve().parent
TOKENS_FILE = UI_DIR / "design" / "tokens.json"
RGBA = re.compile(r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)")


def _guide_tokens():
    return json.loads(TOKENS_FILE.read_text(encoding="utf-8"))


def _rgba_of(value: str):
    """(r, g, b, a255) of a token value, written independently of theme.qcolor."""
    m = RGBA.fullmatch(value.strip())
    if m:
        return int(m[1]), int(m[2]), int(m[3]), round(float(m[4]) * 255)
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), 255


def _tuple(color):
    return color.red(), color.green(), color.blue(), color.alpha()


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_every_colour_equals_tokens_json(qapp, mode):
    theme.apply(qapp, mode)
    tokens = _guide_tokens()["color"]["tokens"]
    assert len(tokens) == len(theme.COLOR_TOKENS) >= 30
    for token in tokens:
        value = token["value"][mode]
        assert theme.C[token["name"]] == value
        assert _tuple(theme.colour(token["name"])) == _rgba_of(value), token["name"]


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_palette_and_stylesheet_use_token_values(qapp, mode):
    theme.apply(qapp, mode)
    palette = qapp.palette()
    from PySide6.QtGui import QPalette

    assert _tuple(palette.color(QPalette.ColorRole.Window)) == _rgba_of(theme.C["bg"])
    assert _tuple(palette.color(QPalette.ColorRole.Base)) == _rgba_of(theme.C["panel"])
    assert _tuple(palette.color(QPalette.ColorRole.Highlight)) == _rgba_of(theme.C["accent"])
    assert _tuple(palette.color(QPalette.ColorRole.WindowText)) == _rgba_of(theme.C["text"])

    sheet = qapp.styleSheet()
    # Every colour in the style sheet is a token value of this theme, or a token at 45% (disabled).
    allowed = {_rgba_of(v) for v in theme.C.values()}
    for token in ("text", "border"):
        c = theme.with_alpha(token, theme.DISABLED_OPACITY)
        allowed.add(_tuple(c))
    found = 0
    for m in re.finditer(r"#[0-9a-fA-F]{6}\b", sheet):
        found += 1
        assert _rgba_of(m.group(0)) in allowed, m.group(0)
    for m in RGBA.finditer(sheet):
        found += 1
        assert (int(m[1]), int(m[2]), int(m[3]), int(m[4])) in allowed, m.group(0)
    assert found > 10
    for token in ("bg", "panel", "panel-2", "border", "accent", "hover"):
        assert theme.qss(theme.C[token]) in sheet


def test_no_colour_literal_in_ui_python_files():
    hex_literal = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    rgb_literal = re.compile(r"\brgba?\(\s*[\d.]")
    files = sorted(UI_DIR.rglob("*.py"))
    assert len(files) >= 6
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not hex_literal.search(text), f"hex colour literal in {path.name}: {hex_literal.search(text)}"
        assert not rgb_literal.search(text), f"rgb literal in {path.name}"


def test_tokens_copy_matches_the_guide_if_present():
    # <suite repo>/apps/<this app>/tests/ui/test_ui_theme.py -> <suite repo>/_research/...
    parents = Path(__file__).resolve().parents
    guide = parents[4] / "_research" / "trainer-ui-mocks" / "guide" / "tokens.json" if len(parents) > 4 else None
    if guide is None or not guide.exists():
        pytest.skip("guide copy not on this PC")
    # Line endings aside: git on Windows (core.autocrlf) checks the copy out with CRLF.
    def unify(data: bytes) -> bytes:
        return data.replace(b"\r\n", b"\n")

    assert unify(guide.read_bytes()) == unify(TOKENS_FILE.read_bytes())


def test_sizes_radii_and_type_come_from_tokens():
    assert (theme.CONTROL_SM, theme.CONTROL_MD, theme.CONTROL_LG, theme.TOPBAR_HEIGHT) == (32, 36, 44, 48)
    assert (theme.RADIUS_SM, theme.RADIUS_MD, theme.RADIUS_LG, theme.RADIUS_XL) == (4, 6, 8, 12)
    assert theme.pt(14) == 10.5
    assert theme.font("body").pointSizeF() == 10.5
    assert theme.font("ui").pointSizeF() == 9.75
    assert theme.font("card-title").weight() == 600
    assert theme.font("md-h2").weight() == 650


def test_every_requested_icon_is_drawn(qapp):
    wanted = (
        "search settings sun moon folder-plus folder-open folder image image-plus clipboard-paste play "
        "square x check trash-2 loader-2 alert-triangle check-circle-2 info cpu power flip-horizontal-2 "
        "chevron-down chevron-right copy external-link save refresh-cw"
    ).split()
    for name in wanted:
        pm = theme.icon_pixmap(name, "text", 16)
        assert not pm.isNull()
        image = pm.toImage()
        # something was drawn
        assert any(image.pixelColor(x, y).alpha() > 0 for x in range(0, image.width(), 2) for y in range(0, image.height(), 2)), name


def test_icon_colour_follows_the_theme(qapp):
    theme.apply(qapp, "dark")
    dark = theme.icon_pixmap("check", "text", 16, stroke=3.0).toImage()
    theme.apply(qapp, "light")
    light = theme.icon_pixmap("check", "text", 16, stroke=3.0).toImage()
    d = max((dark.pixelColor(x, y) for x in range(32) for y in range(32)), key=lambda c: c.alpha())
    l = max((light.pixelColor(x, y) for x in range(32) for y in range(32)), key=lambda c: c.alpha())
    assert (d.red(), d.green(), d.blue()) == _rgba_of(theme.COLOR_TOKENS["text"]["dark"])[:3]
    assert (l.red(), l.green(), l.blue()) == _rgba_of(theme.COLOR_TOKENS["text"]["light"])[:3]


def test_logo_files_follow_the_theme():
    assert theme.mark_file("dark").name == "mark.png"
    assert theme.mark_file("light").name == "mark-light.png"
    assert theme.logo_file("dark").name == "logo.png"
    assert theme.logo_file("light").name == "logo-light.png"
    for mode in theme.MODES:
        assert theme.mark_file(mode).exists() and theme.logo_file(mode).exists()


def test_window_icon_is_the_suite_app_icon(qapp):
    assert (theme.ASSETS / "app-icon.ico").exists()
    icon = theme.app_icon()
    assert not icon.isNull()
    sizes = {(s.width(), s.height()) for s in icon.availableSizes()}
    assert {(16, 16), (32, 32), (256, 256)} <= sizes


def test_switching_theme_changes_the_active_palette(qapp):
    theme.apply(qapp, "dark")
    assert theme.mode() == "dark" and theme.is_dark()
    assert theme.C["bg"] == theme.COLOR_TOKENS["bg"]["dark"]
    theme.apply(qapp, "light")
    assert theme.mode() == "light" and not theme.is_dark()
    assert theme.C["bg"] == theme.COLOR_TOKENS["bg"]["light"]
    theme.apply(qapp, "nonsense")  # an unknown name keeps the current theme
    assert theme.mode() == "light"
