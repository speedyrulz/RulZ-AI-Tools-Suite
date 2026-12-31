"""The look points of 30 December 2026: the suite's colours on the page, with no blue left."""
import re
from pathlib import Path

PAGE = (Path(__file__).parents[1] / "static" / "index.html").read_text(encoding="utf-8")
STYLE = PAGE.split("<style>", 1)[1].split("</style>", 1)[0]


def rule(selector: str) -> str:
    return re.search(rf"^{re.escape(selector)} \{{([^}}]*)\}}", STYLE, re.M).group(1)


def test_the_colours_are_the_approved_ones():
    root = dict(re.findall(r"(--\w+):(#\w+)", rule(":root")))
    assert root == {"--bg": "#050505", "--panel": "#0c0c0e", "--line": "#232328", "--text": "#f2f2f3",
                    "--dim": "#a3a3ab", "--acc": "#ed000d", "--link": "#ff5961", "--ok": "#4ade80", "--warn": "#fbbf24",
                    "--err": "#ff8a8e"}


def test_no_blue_is_left():
    # every colour written in the file: blue is a colour whose blue part clearly leads
    for value in re.findall(r"(?<![&\w])#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", PAGE):
        full = value if len(value) == 6 else "".join(c * 2 for c in value)
        red, green, blue = (int(full[i:i + 2], 16) for i in (0, 2, 4))
        assert blue - max(red, green) <= 16, f"#{value}"
    assert not re.search(r"\b(rgba?|hsla?)\(", PAGE)


def test_buttons_fields_and_focus():
    assert "color:#fff" in rule("button")
    assert "background:#141417" in rule("button.sec")
    # a disabled primary button keeps a readable red; a secondary one stays dimmed
    assert "opacity:.5" in rule("button:disabled")
    disabled = rule("button:not(.sec):disabled")
    assert "background:#5c0a0f" in disabled and "color:#f0b4b7" in disabled and "opacity:1" in disabled
    field = rule("input[type=text], input[type=password], select")
    assert "background:#0c0c0e" in field and "border:1px solid var(--line)" in field
    assert "accent-color:#ed000d" in rule("input[type=checkbox]")
    assert "outline:2px solid var(--acc)" in rule(":focus-visible")
